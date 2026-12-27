# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Chunked WY gated delta linear-attention equivalence, O(1) ring-buffer rollback, and stride plan.

Execution flow:
    (Q, K, V, beta, decay) [L, d] --> chunked_wy_gated_delta_forward (C-wide Tensor-Core GEMMs)
                                  --> bit-exact match vs sequential_gated_delta_reference (<1e-11)
    Speculative s_q=6 verify      --> single WY pass populates ring_slots[0..s_q-1]
                                  --> O(1) index rollback ring_slots[accepted_draft_count]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "CheckpointStridePlan",
    "chunked_wy_gated_delta_forward",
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
    """Verify `s_q = 1 + K` tokens in one WY pass, populate `s_q` ring slots, and rollback in O(1).

    Flow:
        solve s_q x s_q closed-form WY system once --> compute v_eff [s_q, d_v] & outputs [s_q, d_v]
          --> materialize all s_q post-token states into ring_slots [s_q, d_k, d_v] in one pass
          --> O(1) slot selection `committed_state = ring_slots[accepted_draft_count]`
    """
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

    # Populate all s_q ring-buffer state slots directly from v_eff in one vectorized contraction:
    # For slot r in 0..sq-1: S_{r+1} = exp(cum_g[r]) * S_0 + sum_{j<=r} exp(cum_g[r]-cum_g[j]) k_j v_eff_j^T
    ring_slots = (
        np.exp(cum_g)[:, None, None] * s0[None, :, :]
        + np.einsum("rj,jk,jv->rkv", gamma_tril, k_verify, v_eff)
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
