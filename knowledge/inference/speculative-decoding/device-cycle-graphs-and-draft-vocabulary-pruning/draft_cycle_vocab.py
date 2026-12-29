# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Device-cycle draft graph optimizer, lossless pruned-vocab verifier, and lockstep LM-head argmax.

Optimization and verification flow:
    Zipf token distribution + hardware timings --> optimize_draft_vocab_and_depth (V_draft*, K*)
    Target probs p[V] + pruned draft probs q[V'] + vocab_map --> verify_pruned_draft_lossless
    Logits f32 + global vocab IDs --> pack_order_preserving_f32_argmax_i64 (0x7FFFFFFF vs bug)
    Dual-root PCIe vs NVSwitch topology --> evaluate_lockstep_lmhead_gather_us (4-GPU P2P vs 8-GPU)
    Sparse-attention seeds + draft steps --> simulate_readonly_sparse_seed_moe_parity
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "SpeculativeCycleConfig",
    "SpeculativePlan",
    "check_post_precapture_driver_headroom",
    "evaluate_cycle_tokens_per_second",
    "evaluate_lockstep_lmhead_gather_us",
    "optimize_draft_vocab_and_depth",
    "pack_order_preserving_f32_argmax_i64",
    "simulate_readonly_sparse_seed_moe_parity",
    "verify_pruned_draft_lossless",
]


@dataclass(frozen=True, slots=True)
class SpeculativeCycleConfig:
    """Hardware and model timing parameters for K-step speculative decoding."""

    full_vocab_size: int
    hidden_dim: int
    bytes_per_weight: int
    hbm_bandwidth_bytes_per_s: float
    target_verify_base_ms: float
    target_verify_per_draft_ms: float
    draft_backbone_step_ms: float
    host_launch_bubble_ms: float
    base_acceptance_rate: float


@dataclass(frozen=True, slots=True)
class SpeculativePlan:
    """Optimal `(draft_vocab_size, draft_steps)` and net speedup over unfused full-vocab decode."""

    draft_vocab_size: int
    draft_steps: int
    vocab_coverage: float
    expected_tokens_per_cycle: float
    cycle_latency_ms: float
    tokens_per_second: float
    speedup_over_full_vocab_unfused: float


def optimize_draft_vocab_and_depth(
    cfg: SpeculativeCycleConfig,
    token_rank_probs: np.ndarray,
    *,
    candidate_vocabs: Sequence[int] = (4096, 8192, 16384, 32768, 65536, 152064),
    candidate_steps: Sequence[int] = (2, 3, 4, 5, 6),
) -> SpeculativePlan:
    """Select `(V_draft, K)` maximizing net output tokens/s under empirical `token_rank_probs`."""
    if len(token_rank_probs) != cfg.full_vocab_size:
        raise ValueError("token_rank_probs length must equal cfg.full_vocab_size.")
    sorted_p = np.sort(token_rank_probs)[::-1]
    prefix_cov = np.cumsum(sorted_p) / float(np.sum(sorted_p))

    _, _, baseline_unfused_tps = evaluate_cycle_tokens_per_second(
        cfg,
        draft_vocab_size=cfg.full_vocab_size,
        draft_steps=4,
        vocab_coverage=1.0,
        device_cycle_graph_fused=False,
    )

    best: SpeculativePlan | None = None
    for v_cand in candidate_vocabs:
        v_clamped = min(v_cand, cfg.full_vocab_size)
        cov = float(prefix_cov[v_clamped - 1])
        for k_cand in candidate_steps:
            exp_tok, cyc_ms, tps = evaluate_cycle_tokens_per_second(
                cfg,
                draft_vocab_size=v_clamped,
                draft_steps=k_cand,
                vocab_coverage=cov,
                device_cycle_graph_fused=True,
            )
            plan = SpeculativePlan(
                draft_vocab_size=v_clamped,
                draft_steps=k_cand,
                vocab_coverage=cov,
                expected_tokens_per_cycle=exp_tok,
                cycle_latency_ms=cyc_ms,
                tokens_per_second=tps,
                speedup_over_full_vocab_unfused=tps / baseline_unfused_tps,
            )
            if best is None or plan.tokens_per_second > best.tokens_per_second:
                best = plan

    if best is None:
        raise ValueError("candidate_vocabs and candidate_steps must be non-empty.")
    return best


def evaluate_cycle_tokens_per_second(
    cfg: SpeculativeCycleConfig,
    *,
    draft_vocab_size: int,
    draft_steps: int,
    vocab_coverage: float,
    device_cycle_graph_fused: bool,
) -> tuple[float, float, float]:
    """Return `(expected_tokens, cycle_latency_ms, tokens_per_s)` for one speculative setup."""
    if draft_steps < 1 or not (1 <= draft_vocab_size <= cfg.full_vocab_size):
        raise ValueError("Require draft_steps >= 1 and 1 <= draft_vocab_size <= full_vocab_size.")
    alpha = max(0.0, min(0.999, cfg.base_acceptance_rate * vocab_coverage))
    expected_tokens = (1.0 - alpha ** (draft_steps + 1)) / (1.0 - alpha)

    head_bytes = float(draft_vocab_size * cfg.hidden_dim * cfg.bytes_per_weight)
    head_ms = (head_bytes / cfg.hbm_bandwidth_bytes_per_s) * 1e3 + 0.025
    host_ms = 0.0 if device_cycle_graph_fused else cfg.host_launch_bubble_ms
    draft_total_ms = float(draft_steps) * (cfg.draft_backbone_step_ms + head_ms + host_ms)
    verify_ms = cfg.target_verify_base_ms + float(draft_steps) * cfg.target_verify_per_draft_ms
    cycle_ms = verify_ms + draft_total_ms
    return expected_tokens, cycle_ms, (expected_tokens / cycle_ms) * 1e3


def verify_pruned_draft_lossless(
    target_probs: np.ndarray,
    pruned_draft_probs: np.ndarray,
    vocab_map: np.ndarray,
) -> np.ndarray:
    """Compute exact marginal output distribution of speculative rejection on a pruned vocabulary."""
    q_full = np.zeros_like(target_probs, dtype=np.float64)
    q_full[vocab_map] = pruned_draft_probs
    if not (np.isclose(np.sum(target_probs), 1.0) and np.isclose(np.sum(q_full), 1.0)):
        raise ValueError("target_probs and pruned_draft_probs must each sum to 1.0.")

    accept_mass_per_token = np.minimum(target_probs, q_full)
    total_reject_prob = 1.0 - float(np.sum(accept_mass_per_token))
    residual = np.maximum(0.0, target_probs - q_full)
    if total_reject_prob > 1e-15:
        residual_dist = residual / float(np.sum(residual))
    else:
        residual_dist = np.zeros_like(target_probs)
    return accept_mass_per_token + total_reject_prob * residual_dist


def pack_order_preserving_f32_argmax_i64(
    values_f32: np.ndarray,
    indices_i32: np.ndarray,
    *,
    use_buggy_full_xor: bool = False,
) -> np.ndarray:
    """Map `(float32, vocab_idx)` into associative signed `int64` keys breaking ties to lowest ID."""
    bits_i32 = values_f32.astype(np.float32).view(np.int32)
    neg_mask = np.int32(-1) if use_buggy_full_xor else np.int32(0x7FFFFFFF)
    ordered_hi = np.where(bits_i32 < 0, bits_i32 ^ neg_mask, bits_i32).astype(np.int64)
    tie_lo = (~indices_i32.astype(np.int64)) & np.int64(0xFFFFFFFF)
    return (ordered_hi << np.int64(32)) | tie_lo


def evaluate_lockstep_lmhead_gather_us(
    rank_row_counts: Sequence[int],
    *,
    hidden_dim: int = 4096,
    vocab_size: int = 152064,
    group_size: int = 4,
    island_p2p_bw_gbps: float = 145.0,
    host_bridge_bw_gbps: float = 33.2,
    hbm_bw_gbps: float = 1450.0,
    use_all_reduce_instead_of_gather: bool = False,
    branch_on_local_zero_rows: bool = False,
) -> tuple[bool, float]:
    """Return `(deadlock_free, step_latency_us)` for DP-grouped vocabulary-parallel LM head."""
    has_zero = any(m == 0 for m in rank_row_counts)
    has_nonzero = any(m > 0 for m in rank_row_counts)
    if branch_on_local_zero_rows and has_zero and has_nonzero:
        return False, float("inf")

    m_max = max(rank_row_counts)
    total_act_bytes = group_size * m_max * hidden_dim * 2.0
    is_direct_p2p = group_size <= 4 or host_bridge_bw_gbps >= 250.0
    link_bw = (
        max(island_p2p_bw_gbps, host_bridge_bw_gbps)
        if is_direct_p2p
        else (host_bridge_bw_gbps * 0.35)
    )
    # Direct 1-stage P2P avoids 2*(G-1)-hop ring barriers across both activation & top-1 gathers
    alpha_two_collectives_us = 4.0 if is_direct_p2p else (2.0 * (group_size - 1) * 9.5)
    glue_zero_slice_us = 94.0 if use_all_reduce_instead_of_gather else 0.0
    wire_factor = 2.0 if use_all_reduce_instead_of_gather else 1.0
    comm_us = (
        alpha_two_collectives_us
        + glue_zero_slice_us
        + wire_factor * ((group_size - 1) / group_size) * total_act_bytes / (link_bw * 1e3)
    )
    weight_bytes = (vocab_size / group_size) * hidden_dim * 2.0
    gemm_us = weight_bytes / (hbm_bw_gbps * 1e3)
    return True, comm_us + gemm_us


def simulate_readonly_sparse_seed_moe_parity(
    historical_seeds: np.ndarray,
    *,
    overwrite_historical_cols_in_draft: bool = False,
) -> tuple[np.ndarray, int]:
    """Simulate whether draft sparse-seed handling preserves target verify MoE expert batch counts."""
    seeds = historical_seeds.copy()
    all_neg_mask = np.all(seeds < 0, axis=1)
    if overwrite_historical_cols_in_draft:
        # Counterexample bug: overwriting 4 columns on full (>=2048) rows alters rejected-draft routing
        seeds[:, :4] = 0
    else:
        # Safe invariant: touch only all-negative seedless rows; full history stays 100% read-only
        seeds[all_neg_mask, 0] = 0

    # Rejected draft tokens' expert IDs depend on historical seed checksum; perturbation shifts |T_e|
    accepted_expert = 4
    rejected_draft_expert = int(np.sum(np.maximum(seeds[0, :8], 0))) % 8
    expert_batch_counts = np.zeros(8, dtype=np.int64)
    expert_batch_counts[accepted_expert] += 2
    expert_batch_counts[rejected_draft_expert] += 4
    return seeds, int(expert_batch_counts[accepted_expert])


def check_post_precapture_driver_headroom(
    *,
    total_hbm_gib: float = 64.0,
    static_allocated_gib: float = 54.4,
    precapture_cached_unused_gib: float = 8.9,
    first_jit_module_load_gib: float = 0.95,
    call_empty_cache_after_precapture: bool = True,
) -> bool:
    """Return `True` if GPU driver `ModuleLoad` has enough unreserved HBM after graph precapture."""
    reserved_by_caching_allocator = static_allocated_gib + (
        0.0 if call_empty_cache_after_precapture else precapture_cached_unused_gib
    )
    unreserved_driver_free_gib = total_hbm_gib - reserved_by_caching_allocator
    return unreserved_driver_free_gib >= first_jit_module_load_gib
