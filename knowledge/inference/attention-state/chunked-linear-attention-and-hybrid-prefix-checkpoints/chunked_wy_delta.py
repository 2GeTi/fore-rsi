# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Chunked WY linear-attention solver, asymmetric Ozaki+IEEE verifier, and compact rank-1 commit.

Execution flow:
    (Q, K, V, beta, decay) [L, d] --> chunked_wy_gated_delta_forward (C-wide Tensor-Core GEMMs)
    Speculative s_q=6 verify      --> asymmetric_wy_verify_and_compact_commit
                                        (3-term BF16 Ozaki H_0 @ P + native IEEE FP32 Z @ T
                                         + compact rank-1 post-verify state replay & 0xAAAB conv)
    Hardware residency audit      --> evaluate_occupancy_and_l2_spill_working_set
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "CheckpointStridePlan",
    "KernelResidencyReport",
    "Wy6FusionTradeoffReport",
    "asymmetric_wy_verify_and_compact_commit",
    "chunked_wy_gated_delta_forward",
    "compare_decoupled_vs_monolithic_wy6_fusion",
    "division_free_mod3_row_count",
    "evaluate_occupancy_and_l2_spill_working_set",
    "ozaki_bf16_split",
    "plan_hybrid_checkpoint_stride",
    "sequential_gated_delta_reference",
    "speculative_wy_verify_and_rollback",
]


@dataclass(frozen=True, slots=True)
class CheckpointStridePlan:
    """Optimal prefix-cache recurrent state checkpoint interval and TTFT/HBM savings."""

    stride_tokens: int
    checkpoints_per_session: int
    total_hbm_gib: float
    expected_tail_replay_ms: float
    ttft_speedup_over_no_cache: float


@dataclass(frozen=True, slots=True)
class KernelResidencyReport:
    """Hardware CTA occupancy per CU and active physical spill working-set residency."""

    resident_ctas_per_cu: int
    concurrent_ctas_chipwide: int
    active_spill_bytes: int
    fits_in_l2_cache: bool
    stage1_split_v_threshold: int


@dataclass(frozen=True, slots=True)
class Wy6FusionTradeoffReport:
    """Comparison of 2-stage decoupled WY6 versus 0-ULP monolithic 4-warp WY6 fusion."""

    decoupled_stage1_blocks_per_wave: int
    monolithic_blocks_per_wave: int
    barrier_inflation_ratio: float
    decoupled_wins_occupancy: bool


def compare_decoupled_vs_monolithic_wy6_fusion(
    *,
    num_compute_units: int = 104,
    decoupled_stage1_vgprs: int = 236,
    monolithic_4warp_vgprs: int = 240,
    decoupled_barriers: int = 21,
    monolithic_barriers: int = 123,
) -> Wy6FusionTradeoffReport:
    """Contrast 1-wavefront + 4-wavefront decoupled WY6 against 0-ULP 4-warp monolithic fusion."""
    stage1 = evaluate_occupancy_and_l2_spill_working_set(
        threads_per_cta=64,
        vgprs_per_thread=decoupled_stage1_vgprs,
        spill_bytes_per_thread=0,
        num_compute_units=num_compute_units,
    )
    monolithic = evaluate_occupancy_and_l2_spill_working_set(
        threads_per_cta=256,
        vgprs_per_thread=monolithic_4warp_vgprs,
        spill_bytes_per_thread=0,
        shared_mem_bytes_per_cta=17408,
        num_compute_units=num_compute_units,
    )
    ratio = float(monolithic_barriers) / float(max(1, decoupled_barriers))
    return Wy6FusionTradeoffReport(
        decoupled_stage1_blocks_per_wave=stage1.concurrent_ctas_chipwide,
        monolithic_blocks_per_wave=monolithic.concurrent_ctas_chipwide,
        barrier_inflation_ratio=ratio,
        decoupled_wins_occupancy=(
            stage1.concurrent_ctas_chipwide > monolithic.concurrent_ctas_chipwide
            and ratio > 5.0
        ),
    )


def ozaki_bf16_split(x_fp32: np.ndarray, *, num_terms: int = 3) -> tuple[np.ndarray, ...]:
    """Decompose an FP32 array into `num_terms` cascading IEEE round-to-nearest-even BF16 slices."""
    if num_terms < 1:
        raise ValueError("num_terms must be >= 1.")
    rem = np.ascontiguousarray(x_fp32, dtype=np.float32).copy()
    terms: list[np.ndarray] = []
    for _ in range(num_terms):
        u32 = rem.view(np.uint32)
        round_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        bf16_u32 = ((u32 + round_bias) >> np.uint32(16)) << np.uint32(16)
        slc = bf16_u32.view(np.float32)
        terms.append(slc)
        rem = rem - slc
    return tuple(terms)


def asymmetric_wy_verify_and_compact_commit(
    h0_bf16: np.ndarray,
    q_verify: np.ndarray,
    k_verify: np.ndarray,
    v_verify: np.ndarray,
    beta_verify: np.ndarray,
    log_decay_verify: np.ndarray,
    *,
    accepted_draft_count: int,
    ozaki_terms: int = 3,
    split_narrow_zt_to_bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run state-decoupled `H_0 @ P` (Ozaki BF16) + `Z @ T` (IEEE FP32) and compact rank-1 commit.

    Note: `h0_bf16` has transposed `[d_v, d_k]` layout (`H_0 = S_0^T`) matching hardware Matrix-Core
    verify kernels, returning `(outputs [s_q, d_v], committed_h [d_v, d_k], compact_staging_bytes)`.
    """
    sq, d_k = q_verify.shape
    d_v = v_verify.shape[1]
    if not (0 <= accepted_draft_count < sq):
        raise ValueError("accepted_draft_count must lie in [0, s_q - 1].")
    if h0_bf16.shape != (d_v, d_k):
        raise ValueError(f"Expected h0_bf16 shape {(d_v, d_k)}, got {h0_bf16.shape}.")

    h0_q = ozaki_bf16_split(h0_bf16, num_terms=1)[0]
    qf = q_verify.astype(np.float32)
    kf = k_verify.astype(np.float32)
    vf = v_verify.astype(np.float32)
    bf = beta_verify.astype(np.float32)
    gf = log_decay_verify.astype(np.float32)

    cum_g = np.cumsum(gf, dtype=np.float32)
    idx = np.arange(sq)
    diff_g = cum_g[:, None] - cum_g[None, :]
    gamma_tril = np.where(
        idx[:, None] >= idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0
    ).astype(np.float32)
    gamma_strict = np.where(
        idx[:, None] > idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0
    ).astype(np.float32)

    l_mat = (bf[:, None] * ((kf @ kf.T) * gamma_strict)).astype(np.float32)
    m_wy = np.linalg.solve(
        np.eye(sq, dtype=np.float32) + l_mat, np.eye(sq, dtype=np.float32)
    ).astype(np.float32)
    a_mat = ((qf @ kf.T) * gamma_tril).astype(np.float32)

    dec0 = np.exp(cum_g)[:, None].astype(np.float32)
    p_mat = np.concatenate([(kf * dec0).T, (qf * dec0).T], axis=1).astype(np.float32)
    y_mat = np.zeros((d_v, 2 * sq), dtype=np.float32)
    for p_slice in ozaki_bf16_split(p_mat, num_terms=ozaki_terms):
        y_mat = y_mat + (h0_q @ p_slice).astype(np.float32)

    # Upper-triangular closed-form coupling T so [U, O] = Z @ T:
    # For U = R @ (diag(beta) @ M_wy)^T where M_wy_scaled[s, j] = m_wy[s, j] * beta[j]:
    m_scaled = m_wy * bf[None, :]
    c_mat = a_mat @ m_scaled
    t_upper = np.zeros((2 * sq, 2 * sq), dtype=np.float32)
    t_upper[:sq, :sq] = m_scaled.T
    t_upper[:sq, sq:] = c_mat.T
    t_upper[sq:, sq:] = np.eye(sq, dtype=np.float32)

    z_mat = np.concatenate([vf.T - y_mat[:, :sq], y_mat[:, sq:]], axis=1).astype(np.float32)
    if split_narrow_zt_to_bf16:
        uo_mat = np.zeros((d_v, 2 * sq), dtype=np.float32)
        z_terms = ozaki_bf16_split(z_mat, num_terms=ozaki_terms)
        t_terms = ozaki_bf16_split(t_upper, num_terms=ozaki_terms)
        for i_z, z_slc in enumerate(z_terms):
            for i_t, t_slc in enumerate(t_terms):
                if i_z + i_t < ozaki_terms:
                    uo_mat = uo_mat + (z_slc @ t_slc).astype(np.float32)
    else:
        uo_mat = (z_mat @ t_upper).astype(np.float32)

    # Compact rank-1 staging: store (k_t [d_k], d_t [d_k], u_t [d_v]) in FP32 instead of s_q * d_v * d_k.
    compact_staging_bytes = sq * (2 * d_k + d_v) * 4
    h_commit = h0_q.copy()
    for t in range(accepted_draft_count + 1):
        step_decay = float(np.exp(gf[t]))
        u_t = uo_mat[:, t]
        h_commit = h_commit * step_decay + np.outer(u_t, kf[t])
    return uo_mat[:, sq:].T, h_commit, compact_staging_bytes


def division_free_mod3_row_count(conv_total_elems: int) -> int:
    """Compute exact `conv_total_elems // 3` for `W_conv - 1 == 3` via `(n * 0xAAAB) >> 17`."""
    if conv_total_elems < 0 or conv_total_elems >= 65536 or conv_total_elems % 3 != 0:
        raise ValueError("Require 0 <= conv_total_elems < 65536 divisible by 3.")
    return (conv_total_elems * 0xAAAB) >> 17


def evaluate_occupancy_and_l2_spill_working_set(
    *,
    threads_per_cta: int,
    vgprs_per_thread: int,
    spill_bytes_per_thread: int,
    shared_mem_bytes_per_cta: int = 0,
    num_compute_units: int = 104,
    vgprs_per_cu: int = 65536,
    shared_mem_per_cu: int = 65536,
    wavefront_size: int = 64,
    simd_units_per_cu: int = 4,
    max_waves_per_cu: int = 32,
    l2_cache_bytes: int = 8 * 1024 * 1024,
) -> KernelResidencyReport:
    """Compute resident CTAs/CU under SIMD sub-core VGPR partitioning and active L2 spill bytes."""
    waves_per_cta = max(1, threads_per_cta // wavefront_size)
    vgprs_per_simd = vgprs_per_cu // simd_units_per_cu
    waves_per_simd_by_reg = vgprs_per_simd // max(1, vgprs_per_thread * wavefront_size)
    total_waves_by_reg = min(max_waves_per_cu, waves_per_simd_by_reg * simd_units_per_cu)
    ctas_by_reg = total_waves_by_reg // waves_per_cta
    ctas_by_lds = (
        (shared_mem_per_cu // shared_mem_bytes_per_cta)
        if shared_mem_bytes_per_cta > 0
        else max_waves_per_cu
    )
    resident_ctas = max(1, min(ctas_by_reg, ctas_by_lds))
    active_threads = num_compute_units * resident_ctas * threads_per_cta
    active_spill = active_threads * max(0, spill_bytes_per_thread)
    split_v_gate = round(3.6923 * num_compute_units / 16.0) * 16
    return KernelResidencyReport(
        resident_ctas_per_cu=resident_ctas,
        concurrent_ctas_chipwide=num_compute_units * resident_ctas,
        active_spill_bytes=active_spill,
        fits_in_l2_cache=active_spill <= int(0.90 * l2_cache_bytes),
        stage1_split_v_threshold=split_v_gate,
    )


def chunked_wy_gated_delta_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    beta: np.ndarray,
    log_decay: np.ndarray,
    *,
    chunk_size: int = 16,
    init_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Parallel chunkwise WY execution turning left-multiplied delta updates into dense GEMMs."""
    seq_len, d_k = q.shape
    d_v = v.shape[1]
    state = (
        np.zeros((d_k, d_v), dtype=np.float64)
        if init_state is None
        else init_state.astype(np.float64).copy()
    )
    outputs = np.empty((seq_len, d_v), dtype=np.float64)

    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        c_len = end - start
        qc, kc, vc = q[start:end], k[start:end], v[start:end]
        bc, gc = beta[start:end], log_decay[start:end]

        cum_g = np.cumsum(gc)
        diff_g = cum_g[:, None] - cum_g[None, :]
        idx = np.arange(c_len)
        gamma_tril = np.where(idx[:, None] >= idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0)
        gamma_strict = np.where(idx[:, None] > idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0)

        l_mat = bc[:, None] * ((kc @ kc.T) * gamma_strict)
        t_wy = np.linalg.solve(np.eye(c_len, dtype=np.float64) + l_mat, np.eye(c_len))

        decay_from_zero = np.exp(cum_g)[:, None]
        w_wy = t_wy @ (bc[:, None] * (kc * decay_from_zero))
        u_wy = t_wy @ (bc[:, None] * vc)

        v_eff = u_wy - (w_wy @ state)
        qk_causal = (qc @ kc.T) * gamma_tril
        outputs[start:end] = ((qc * decay_from_zero) @ state) + (qk_causal @ v_eff)

        total_chunk_decay = math.exp(float(cum_g[-1]))
        tail_decay = np.exp(float(cum_g[-1]) - cum_g)[:, None]
        state = total_chunk_decay * state + ((kc * tail_decay).T @ v_eff)

    return outputs, state


def speculative_wy_verify_and_rollback(
    initial_state: np.ndarray,
    q_verify: np.ndarray,
    k_verify: np.ndarray,
    v_verify: np.ndarray,
    beta_verify: np.ndarray,
    log_decay_verify: np.ndarray,
    *,
    accepted_draft_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Verify `s_q = 1 + K` tokens in one WY pass, populate `s_q` ring slots, and rollback in O(1)."""
    sq, d_k = q_verify.shape
    d_v = v_verify.shape[1]
    if not (0 <= accepted_draft_count < sq):
        raise ValueError("accepted_draft_count must lie in [0, s_q - 1].")

    s0 = initial_state.astype(np.float64)
    cum_g = np.cumsum(log_decay_verify)
    diff_g = cum_g[:, None] - cum_g[None, :]
    idx = np.arange(sq)
    gamma_tril = np.where(idx[:, None] >= idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0)
    gamma_strict = np.where(idx[:, None] > idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0)

    l_mat = beta_verify[:, None] * ((k_verify @ k_verify.T) * gamma_strict)
    t_wy = np.linalg.solve(np.eye(sq, dtype=np.float64) + l_mat, np.eye(sq))

    decay_from_zero = np.exp(cum_g)[:, None]
    w_wy = t_wy @ (beta_verify[:, None] * (k_verify * decay_from_zero))
    u_wy = t_wy @ (beta_verify[:, None] * v_verify)
    v_eff = u_wy - (w_wy @ s0)

    qk_causal = (q_verify @ k_verify.T) * gamma_tril
    all_out = ((q_verify * decay_from_zero) @ s0) + (qk_causal @ v_eff)

    ring_slots = np.exp(cum_g)[:, None, None] * s0[None, :, :] + np.einsum(
        "rj,jk,jv->rkv", gamma_tril, k_verify, v_eff
    )
    assert ring_slots.shape == (sq, d_k, d_v)
    committed_state = ring_slots[accepted_draft_count].copy()
    return all_out, committed_state, ring_slots


def sequential_gated_delta_reference(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    beta: np.ndarray,
    log_decay: np.ndarray,
    *,
    init_state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact token-by-token left-multiplied update `S_t = g_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T`."""
    seq_len, d_k = q.shape
    d_v = v.shape[1]
    state = (
        np.zeros((d_k, d_v), dtype=np.float64)
        if init_state is None
        else init_state.astype(np.float64).copy()
    )
    outputs = np.empty((seq_len, d_v), dtype=np.float64)
    for t in range(seq_len):
        g = math.exp(float(log_decay[t]))
        b = float(beta[t])
        kt, vt = k[t], v[t]
        state *= g
        proj = kt @ state
        state = state - b * np.outer(kt, proj) + b * np.outer(kt, vt)
        outputs[t] = q[t] @ state
    return outputs, state


def plan_hybrid_checkpoint_stride(
    *,
    conv_tokens: int,
    active_cached_sessions: int,
    snapshot_mib: float,
    hbm_budget_gib: float,
    chunk_replay_ms_per_token: float,
    chunk_size: int = 64,
) -> CheckpointStridePlan:
    """Pick smallest chunk-aligned stride `J >= chunk_size` fitting `hbm_budget_gib`."""
    budget_mib = hbm_budget_gib * 1024.0
    chosen_stride = conv_tokens
    for mult in range(1, max(2, conv_tokens // chunk_size + 1)):
        stride = mult * chunk_size
        snaps_per_sess = conv_tokens // stride
        used_mib = float(active_cached_sessions * snaps_per_sess) * snapshot_mib
        if used_mib <= budget_mib:
            chosen_stride = stride
            break

    snaps = conv_tokens // chosen_stride
    total_gib = (float(active_cached_sessions * snaps) * snapshot_mib) / 1024.0
    tail_ms = 0.5 * float(chosen_stride) * chunk_replay_ms_per_token
    full_ms = float(conv_tokens) * chunk_replay_ms_per_token
    return CheckpointStridePlan(
        stride_tokens=chosen_stride,
        checkpoints_per_session=snaps,
        total_hbm_gib=total_gib,
        expected_tail_replay_ms=tail_ms,
        ttft_speedup_over_no_cache=full_ms / max(1e-6, tail_ms),
    )
