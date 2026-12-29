# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Online-softmax tiling, epilogue/mHC fusion, dual-constraint occupancy, and Stream-K scheduling.

Execution & planning flow:
    tiled_online_softmax_attention             --> 1-pass (m, l, O_acc) rescaling (0 HBM score matrix)
    fused_residual_rmsnorm_int8                --> 1-pass residual + row-tile INT8 scales & byte count
    contract_terminal_hyper_connections_rmsnorm--> algebraic 1-pass S-stream column-mean + RMSNorm
    evaluate_cta_occupancy_and_waves           --> dual-constraint LDS & VGPR occupancy cliff model
    should_route_single_scan_unaligned_lmhead  --> M <= 64 non-4-aligned single-scan LM-head router
    plan_and_verify_stream_k_gemm              --> balanced MAC interval partition + partial fixup
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "DualConstraintOccupancyReport",
    "FusedNormQuantOutput",
    "StreamKScheduleSummary",
    "contract_terminal_hyper_connections_rmsnorm",
    "evaluate_cta_occupancy_and_waves",
    "fused_residual_rmsnorm_int8",
    "plan_and_verify_stream_k_gemm",
    "should_route_single_scan_unaligned_lmhead",
    "tiled_online_softmax_attention",
]


@dataclass(frozen=True, slots=True)
class FusedNormQuantOutput:
    """Outputs and HBM traffic comparison for fused ResidualAdd + RMSNorm + INT8 block quant."""

    residual_out: np.ndarray
    quant_int8: np.ndarray
    tile_scales_fp32: np.ndarray
    unfused_hbm_bytes: int
    fused_hbm_bytes: int


@dataclass(frozen=True, slots=True)
class DualConstraintOccupancyReport:
    """CTA residency per CU, concurrent device slots, and discrete execution waves."""

    ctas_per_cu: int
    concurrent_device_slots: int
    num_waves: int
    wave_efficiency: float


@dataclass(frozen=True, slots=True)
class StreamKScheduleSummary:
    """Comparison between data-parallel tile waves and persistent Stream-K decomposition."""

    num_tiles: int
    k_iters_per_tile: int
    dp_wave_cycles: float
    stream_k_cycles: float
    speedup_ratio: float
    max_abs_gemm_diff: float


def tiled_online_softmax_attention(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    *,
    kv_block_size: int = 32,
    causal_offset: int | None = None,
) -> np.ndarray:
    """Compute exact scaled dot-product attention via single-pass online normalizer rescaling."""
    s_q, d_head = query.shape
    l_kv = key.shape[0]
    scale = 1.0 / np.sqrt(float(d_head))

    row_max = np.full((s_q, 1), -np.inf, dtype=np.float64)
    row_sum = np.zeros((s_q, 1), dtype=np.float64)
    acc_out = np.zeros((s_q, value.shape[1]), dtype=np.float64)
    q_positions = np.arange(s_q, dtype=np.int64)[:, None]

    for start in range(0, l_kv, kv_block_size):
        end = min(start + kv_block_size, l_kv)
        scores = (query @ key[start:end].T) * scale
        if causal_offset is not None:
            k_positions = np.arange(start, end, dtype=np.int64)[None, :]
            scores = np.where(k_positions <= (causal_offset + q_positions), scores, -np.inf)

        block_max = np.max(scores, axis=1, keepdims=True)
        new_max = np.maximum(row_max, block_max)
        rescale_prev = np.where(np.isfinite(new_max), np.exp(row_max - new_max), 0.0)
        probs_block = np.where(np.isfinite(new_max), np.exp(scores - new_max), 0.0)

        row_sum = rescale_prev * row_sum + np.sum(probs_block, axis=1, keepdims=True)
        acc_out = rescale_prev * acc_out + probs_block @ value[start:end]
        row_max = new_max

    return acc_out / np.maximum(row_sum, 1e-30)


def fused_residual_rmsnorm_int8(
    proj_out: np.ndarray,
    residual_in: np.ndarray,
    gamma: np.ndarray,
    *,
    group_size: int = 128,
    eps: float = 1e-6,
) -> FusedNormQuantOutput:
    """Execute fused `R' = R + X`, `Y = RMSNorm(R', gamma)`, and `(1, group_size)` INT8 quant."""
    num_tokens, hidden_dim = proj_out.shape
    if hidden_dim % group_size != 0:
        raise ValueError(f"hidden_dim={hidden_dim} must be divisible by group_size={group_size}.")

    residual_out = residual_in + proj_out
    rms = np.sqrt(np.mean(residual_out * residual_out, axis=-1, keepdims=True) + eps)
    normed = (residual_out / rms) * gamma[None, :]

    grouped = normed.reshape(num_tokens, hidden_dim // group_size, group_size)
    scales = (np.max(np.abs(grouped), axis=-1) / 127.0).astype(np.float32)
    safe_scales = np.maximum(scales[..., None].astype(np.float64), 1e-12)
    q_int8 = np.clip(np.round(grouped / safe_scales), -127, 127).astype(np.int8)

    elem_count = num_tokens * hidden_dim
    scale_bytes = (elem_count // group_size) * 4
    unfused_bytes = elem_count * (6 + 4 + 3) + scale_bytes
    fused_bytes = elem_count * (4 + 2 + 1) + scale_bytes

    return FusedNormQuantOutput(
        residual_out=residual_out,
        quant_int8=q_int8.reshape(num_tokens, hidden_dim),
        tile_scales_fp32=scales,
        unfused_hbm_bytes=unfused_bytes,
        fused_hbm_bytes=fused_bytes,
    )


def contract_terminal_hyper_connections_rmsnorm(
    streams_msd: np.ndarray,
    branch_out_md: np.ndarray,
    h_res_ss: np.ndarray,
    h_post_s: np.ndarray,
    rms_gamma: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compare 3-step `H_res @ X + h_post * y -> mean -> RMSNorm` vs 1-pass column-mean contraction."""
    num_streams = h_res_ss.shape[0]
    mixed_3step = (
        np.einsum("ts,msd->mtd", h_res_ss, streams_msd)
        + h_post_s[None, :, None] * branch_out_md[:, None, :]
    )
    mean_3step = np.mean(mixed_3step, axis=1)
    rms_3step = np.sqrt(np.mean(mean_3step * mean_3step, axis=-1, keepdims=True) + eps)
    ref_out = (mean_3step / rms_3step) * rms_gamma[None, :]

    inv_s = 1.0 / float(num_streams)
    alpha_s = inv_s * np.sum(h_res_ss, axis=0)
    beta = inv_s * float(np.sum(h_post_s))
    merged_1pass = np.einsum("s,msd->md", alpha_s, streams_msd) + beta * branch_out_md
    rms_1pass = np.sqrt(np.mean(merged_1pass * merged_1pass, axis=-1, keepdims=True) + eps)
    fused_out = (merged_1pass / rms_1pass) * rms_gamma[None, :]
    return ref_out, fused_out


def evaluate_cta_occupancy_and_waves(
    grid_ctas: int,
    *,
    num_cus: int = 104,
    wavefront_lanes: int = 64,
    warps_per_cta: int = 4,
    lds_bytes_per_cta: int = 24_576,
    vgprs_per_thread: int = 160,
    max_threads_per_cu: int = 1024,
    max_lds_per_cu: int = 65_536,
    max_vgprs_per_cu: int = 131_072,
    max_vgprs_per_thread: int = 256,
) -> DualConstraintOccupancyReport:
    """Compute dual-constraint (LDS + VGPR) CTA occupancy and wave efficiency for `grid_ctas`."""
    if grid_ctas <= 0 or num_cus <= 0:
        raise ValueError("grid_ctas and num_cus must be positive.")
    if lds_bytes_per_cta > max_lds_per_cu or vgprs_per_thread > max_vgprs_per_thread:
        raise ValueError("CTA exceeds hardware per-CU LDS or per-thread VGPR ceiling.")
    threads = wavefront_lanes * warps_per_cta
    ctas_per_cu = min(
        max_threads_per_cu // threads,
        max_lds_per_cu // max(lds_bytes_per_cta, 1),
        max_vgprs_per_cu // max(threads * vgprs_per_thread, 1),
    )
    if ctas_per_cu <= 0:
        raise ValueError("CTA configuration cannot fit even 1 block per CU.")
    slots = num_cus * ctas_per_cu
    waves = math.ceil(grid_ctas / slots)
    return DualConstraintOccupancyReport(
        ctas_per_cu=ctas_per_cu,
        concurrent_device_slots=slots,
        num_waves=waves,
        wave_efficiency=float(grid_ctas) / float(waves * slots),
    )


def should_route_single_scan_unaligned_lmhead(
    num_rows: int,
    vocab_size: int,
    *,
    is_sharded_tp: bool = False,
    block_m_cap: int = 64,
) -> tuple[bool, int]:
    """Return `(use_single_scan_triton, weight_scan_passes)` for unsharded DP vocabulary GEMM."""
    if num_rows <= 0 or vocab_size <= 0 or block_m_cap <= 0:
        raise ValueError("num_rows, vocab_size, and block_m_cap must be positive.")
    weight_scans = math.ceil(num_rows / block_m_cap)
    use_custom = (
        (not is_sharded_tp)
        and vocab_size >= 65_536
        and 1 < num_rows <= block_m_cap
        and (num_rows % 4) != 0
        and weight_scans == 1
    )
    return use_custom, weight_scans


def plan_and_verify_stream_k_gemm(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    *,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    num_cus: int,
    ctas_per_cu: int = 1,
    fixup_cost_iters: float = 0.6,
) -> StreamKScheduleSummary:
    """Partition `A @ B` across `num_cus` persistent Stream-K workers and verify exact output."""
    m_dim, k_dim = a_mat.shape
    k_dim_b, n_dim = b_mat.shape
    if k_dim != k_dim_b:
        raise ValueError(f"Inner K mismatch: {k_dim} vs {k_dim_b}.")

    grid_m = (m_dim + tile_m - 1) // tile_m
    grid_n = (n_dim + tile_n - 1) // tile_n
    num_tiles = grid_m * grid_n
    k_iters = (k_dim + tile_k - 1) // tile_k
    total_units = num_tiles * k_iters

    dp_slots = num_cus * ctas_per_cu
    dp_waves = (num_tiles + dp_slots - 1) // dp_slots
    dp_cycles = float(dp_waves * k_iters)

    c_stream_k = np.zeros((m_dim, n_dim), dtype=np.float64)
    max_worker_cycles = 0.0

    for worker_id in range(num_cus):
        u_start = (worker_id * total_units) // num_cus
        u_end = ((worker_id + 1) * total_units) // num_cus
        if u_start >= u_end:
            continue

        worker_iters = u_end - u_start
        split_fixups = 0
        cursor = u_start
        while cursor < u_end:
            tile_idx = cursor // k_iters
            k_offset_idx = cursor % k_iters
            chunk_len = min(k_iters - k_offset_idx, u_end - cursor)
            if k_offset_idx > 0 or (k_offset_idx + chunk_len) < k_iters:
                split_fixups += 1

            tm = tile_idx // grid_n
            tn = tile_idx % grid_n
            m0, m1 = tm * tile_m, min((tm + 1) * tile_m, m_dim)
            n0, n1 = tn * tile_n, min((tn + 1) * tile_n, n_dim)
            k0 = k_offset_idx * tile_k
            k1 = min((k_offset_idx + chunk_len) * tile_k, k_dim)

            c_stream_k[m0:m1, n0:n1] += a_mat[m0:m1, k0:k1] @ b_mat[k0:k1, n0:n1]
            cursor += chunk_len

        max_worker_cycles = max(
            max_worker_cycles, float(worker_iters) + split_fixups * fixup_cost_iters
        )

    c_ref = a_mat @ b_mat
    max_diff = float(np.max(np.abs(c_stream_k - c_ref)))

    return StreamKScheduleSummary(
        num_tiles=num_tiles,
        k_iters_per_tile=k_iters,
        dp_wave_cycles=dp_cycles,
        stream_k_cycles=max_worker_cycles,
        speedup_ratio=dp_cycles / max(max_worker_cycles, 1e-12),
        max_abs_gemm_diff=max_diff,
    )
