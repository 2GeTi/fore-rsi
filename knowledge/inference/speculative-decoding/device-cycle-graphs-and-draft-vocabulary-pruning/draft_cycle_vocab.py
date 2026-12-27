# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Device-cycle draft graph throughput optimizer and lossless pruned-vocabulary rejection verifier.

Optimization and verification flow:
    Zipf token distribution + hardware timings --> optimize_draft_vocab_and_depth (V_draft*, K*)
    Target probs p[V] + pruned draft probs q[V'] + vocab_map --> verify_pruned_draft_lossless
                                                             --> prove exact marginal law == p[V]
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "SpeculativeCycleConfig",
    "SpeculativePlan",
    "evaluate_cycle_tokens_per_second",
    "optimize_draft_vocab_and_depth",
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
    """Compute exact marginal output distribution of speculative rejection on a pruned vocabulary.

    Proves algebraically that mapping `V_draft -> V_full` with `q_full[outside] = 0` followed
    by residual sampling `(p - q)_+ / sum(p - q)_+` recovers `target_probs` identically.
    """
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
