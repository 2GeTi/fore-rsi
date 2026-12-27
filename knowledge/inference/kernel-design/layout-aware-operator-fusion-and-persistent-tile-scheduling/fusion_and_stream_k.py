# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Online-softmax tiling, fused Residual+RMSNorm+Quant accounting, and Stream-K work partitioning.

Execution & planning flow:
    tiled_online_softmax_attention --> 1-pass (m, l, O_acc) block rescaling (0 HBM score matrix)
    fused_residual_rmsnorm_int8    --> 1-pass residual update + row-tile INT8 scales & byte count
    plan_and_verify_stream_k_gemm  --> balanced MAC interval partition + exact partial-tile fixup
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "FusedNormQuantOutput",
    "StreamKScheduleSummary",
    "fused_residual_rmsnorm_int8",
    "plan_and_verify_stream_k_gemm",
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
