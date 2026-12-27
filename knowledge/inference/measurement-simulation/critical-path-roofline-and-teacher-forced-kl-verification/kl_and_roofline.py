# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Teacher-forced top-M+tail forward KL verifier and stage-separated prefill/decode Roofline model.

Verification flow:
    ref_logits [L, V] + cand_logits [L, V] --> audit_teacher_forced_kl
      --> top-M + lumped tail exact KL + margin-aware argmax check (spares 1e-5 BF16 ties,
          catches rank-2..K probability corruption that fools greedy string matching)
    ServingStageSpec                       --> attribute_prefill_decode_roofline
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "KlParityReport",
    "ServingRooflineReport",
    "ServingStageSpec",
    "attribute_prefill_decode_roofline",
    "audit_teacher_forced_kl",
]


@dataclass(frozen=True, slots=True)
class KlParityReport:
    """Teacher-forced forward KL and margin-aware argmax fidelity summary."""

    mean_kl_nats: float
    p99_kl_nats: float
    max_kl_nats: float
    raw_argmax_match_rate: float
    non_tie_argmax_match_rate: float
    passed_gate: bool


@dataclass(frozen=True, slots=True)
class ServingStageSpec:
    """Model and hardware parameters for stage-separated prefill vs decode Roofline bounds."""

    active_params: float
    touched_weight_bytes: float
    kv_bytes_per_seq: float
    num_layers: int
    attn_dim: int
    peak_flops_per_s: float
    hbm_bw_bytes_per_s: float
    non_overlapped_comm_ms: float


@dataclass(frozen=True, slots=True)
class ServingRooflineReport:
    """Physical floor latencies and utilization ratios separated across prefill and decode."""

    prefill_floor_ms: float
    prefill_utilization: float
    decode_floor_ms: float
    decode_utilization: float
    decode_bottleneck: str


def audit_teacher_forced_kl(
    reference_logits: np.ndarray,
    candidate_logits: np.ndarray,
    *,
    top_m: int = 64,
    mean_kl_limit: float = 5e-5,
    max_kl_limit: float = 1e-3,
    tie_margin_logits: float = 1e-2,
) -> KlParityReport:
    """Verify full-distribution parity on teacher-forced logits `[L, V]` via top-M + tail KL."""
    if reference_logits.shape != candidate_logits.shape or reference_logits.ndim != 2:
        raise ValueError("reference_logits and candidate_logits must share shape [L, V].")
    seq_len, vocab = reference_logits.shape
    m_eff = min(top_m, vocab)

    ref_logp = _log_softmax(reference_logits)
    cand_logp = _log_softmax(candidate_logits)

    top_idx = np.argpartition(ref_logp, -m_eff, axis=1)[:, -m_eff:]
    rows = np.arange(seq_len)[:, None]
    p_top_log = ref_logp[rows, top_idx]
    q_top_log = cand_logp[rows, top_idx]
    p_top = np.exp(p_top_log)
    q_top = np.exp(q_top_log)

    kl_top = np.sum(p_top * (p_top_log - q_top_log), axis=1)
    p_tail = np.clip(1.0 - np.sum(p_top, axis=1), 0.0, 1.0)
    q_tail = np.clip(1.0 - np.sum(q_top, axis=1), 1e-15, 1.0)
    tail_term = np.where(
        p_tail > 1e-14,
        p_tail * (np.log(np.maximum(p_tail, 1e-15)) - np.log(q_tail)),
        0.0,
    )
    kl_per_pos = np.maximum(0.0, kl_top + tail_term)

    ref_argmax = np.argmax(reference_logits, axis=1)
    cand_argmax = np.argmax(candidate_logits, axis=1)
    raw_match = float(np.mean(ref_argmax == cand_argmax))

    part2 = np.partition(reference_logits, -2, axis=1)
    margins = part2[:, -1] - part2[:, -2]
    clear_mask = margins > tie_margin_logits
    clear_match = (
        float(np.mean(ref_argmax[clear_mask] == cand_argmax[clear_mask]))
        if np.any(clear_mask)
        else 1.0
    )

    mean_kl = float(np.mean(kl_per_pos))
    p99_kl = float(np.percentile(kl_per_pos, 99.0))
    max_kl = float(np.max(kl_per_pos))
    passed = (mean_kl <= mean_kl_limit) and (max_kl <= max_kl_limit) and (clear_match >= 0.995)
    return KlParityReport(
        mean_kl_nats=mean_kl,
        p99_kl_nats=p99_kl,
        max_kl_nats=max_kl,
        raw_argmax_match_rate=raw_match,
        non_tie_argmax_match_rate=clear_match,
        passed_gate=passed,
    )


def attribute_prefill_decode_roofline(
    spec: ServingStageSpec,
    *,
    prompt_len: int,
    decode_batch: int,
    observed_prefill_ms: float,
    observed_decode_tpot_ms: float,
) -> ServingRooflineReport:
    """Compute separate prefill and decode hardware floors and primary decode bottleneck."""
    prefill_flops = 2.0 * spec.active_params * float(prompt_len) + 4.0 * float(
        spec.num_layers * spec.attn_dim
    ) * float(prompt_len**2)
    prefill_comp_ms = (prefill_flops / spec.peak_flops_per_s) * 1e3
    prefill_mem_ms = (spec.touched_weight_bytes / spec.hbm_bw_bytes_per_s) * 1e3
    prefill_floor = max(prefill_comp_ms, prefill_mem_ms) + spec.non_overlapped_comm_ms

    decode_flops = 2.0 * spec.active_params * float(decode_batch)
    decode_comp_ms = (decode_flops / spec.peak_flops_per_s) * 1e3
    decode_bytes = spec.touched_weight_bytes + float(decode_batch) * spec.kv_bytes_per_seq
    decode_mem_ms = (decode_bytes / spec.hbm_bw_bytes_per_s) * 1e3
    decode_floor = max(decode_comp_ms, decode_mem_ms) + spec.non_overlapped_comm_ms

    if spec.non_overlapped_comm_ms > max(decode_comp_ms, decode_mem_ms):
        bottleneck = "collective_communication_bound"
    elif decode_mem_ms >= decode_comp_ms:
        bottleneck = "hbm_bandwidth_bound"
    else:
        bottleneck = "tensor_core_compute_bound"

    return ServingRooflineReport(
        prefill_floor_ms=prefill_floor,
        prefill_utilization=min(1.0, prefill_floor / max(1e-9, observed_prefill_ms)),
        decode_floor_ms=decode_floor,
        decode_utilization=min(1.0, decode_floor / max(1e-9, observed_decode_tpot_ms)),
        decode_bottleneck=bottleneck,
    )


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    max_z = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_z
    return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
