# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""SLO-calibrated chunked-prefill budgeting, KV watermarks, anti-sawtooth pacing, and DP snapshots.

Simulation loop:
    Arrival queue --> watermark admission check: free_tokens >= prompt + (active + 1) * headroom
                  --> step token budget: solve max tile-aligned chunk c keeping T_step <= SLO_TPOT
                  --> hybrid forward step [B_dec decode + c prefill] --> commit KV or evict on OOM
    Disagg helper --> should_defer_partial_disagg_prefill + aggregate_dp_rank_load_snapshots
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "RequestSpec",
    "ScheduleMetrics",
    "aggregate_dp_rank_load_snapshots",
    "compute_dynamic_prefill_chunk",
    "should_defer_partial_disagg_prefill",
    "simulate_serving_schedule",
]


@dataclass(frozen=True, slots=True)
class RequestSpec:
    """Arrival timestamp, prompt token count, and target decode token length."""

    req_id: int
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class ScheduleMetrics:
    """End-to-end latency, SLO compliance, and preemption thrash counters."""

    policy_name: str
    total_wall_ms: float
    goodput_tok_per_s: float
    tpot_p50_ms: float
    tpot_p99_ms: float
    ttft_p50_ms: float
    preemption_evictions: int
    wasted_recompute_tokens: int


@dataclass(slots=True)
class _LiveSequence:
    spec: RequestSpec
    prefilled_tokens: int = 0
    decoded_tokens: int = 0
    first_token_ms: float | None = None
    last_decode_ms: float = 0.0


def should_defer_partial_disagg_prefill(
    ready_tokens: int,
    *,
    full_bucket_tokens: int = 18_432,
    gpu_inflight_batches: int,
    upstream_bootstrap_inflight: int,
    waited_ms: float,
    max_coalesce_ms: float = 1.2,
) -> bool:
    """Defer partial disaggregated prefill strictly behind active GPU work; flush in 0 ms when idle."""
    if ready_tokens >= full_bucket_tokens:
        return False
    if gpu_inflight_batches <= 0 and upstream_bootstrap_inflight <= 0:
        return False
    return gpu_inflight_batches > 0 and waited_ms < max_coalesce_ms


def aggregate_dp_rank_load_snapshots(
    messages: Sequence[tuple[int, int, int]],
    *,
    num_dp_ranks: int,
    use_conflate_single_slot: bool = False,
) -> tuple[int, ...]:
    """Aggregate `(rank, seq_no, running_reqs)` updates via lossless RCVHWM vs buggy CONFLATE=1."""
    if num_dp_ranks <= 0:
        raise ValueError("num_dp_ranks must be positive.")
    known_loads = [0] * num_dp_ranks
    latest_seq = [-1] * num_dp_ranks
    delivered = [messages[-1]] if (use_conflate_single_slot and messages) else list(messages)
    for rank, seq_no, running_reqs in delivered:
        if 0 <= rank < num_dp_ranks and seq_no > latest_seq[rank]:
            latest_seq[rank] = seq_no
            known_loads[rank] = running_reqs
    return tuple(known_loads)


def compute_dynamic_prefill_chunk(
    num_decode_seqs: int,
    total_decode_kv_tokens: int,
    prefill_offset_tokens: int,
    remaining_prefill_tokens: int,
    *,
    tpot_slo_ms: float = 28.0,
    tile_align: int = 64,
) -> int:
    """Select the largest tile-aligned prefill chunk keeping hybrid step latency within SLO."""
    if remaining_prefill_tokens <= 0:
        return 0
    best_chunk = 0
    max_try = min(remaining_prefill_tokens, 4096)
    candidates = list(range(tile_align, max_try + 1, tile_align))
    if remaining_prefill_tokens not in candidates and remaining_prefill_tokens <= max_try:
        candidates.append(remaining_prefill_tokens)

    for cand in sorted(candidates):
        est_ms = _estimate_hybrid_step_ms(
            num_decode_seqs, total_decode_kv_tokens, cand, prefill_offset_tokens
        )
        if est_ms <= 0.92 * tpot_slo_ms:
            best_chunk = cand
        else:
            break
    if best_chunk == 0:
        return min(remaining_prefill_tokens, tile_align)
    return best_chunk


def simulate_serving_schedule(
    requests: Sequence[RequestSpec],
    *,
    policy: str,
    kv_capacity_tokens: int = 40_960,
    tpot_slo_ms: float = 28.0,
    kv_headroom_tokens: int = 384,
) -> ScheduleMetrics:
    """Run discrete-event continuous batching across `unchunked`, `chunked_no_watermark`, or `sarathi_watermark`."""
    waiting = list(sorted(requests, key=lambda r: r.arrival_ms))
    active: list[_LiveSequence] = []
    completed = 0
    total_reqs = len(waiting)

    clock_ms = waiting[0].arrival_ms if waiting else 0.0
    used_kv = 0
    evictions = 0
    wasted_tokens = 0
    tpot_samples: list[float] = []
    ttft_samples: list[float] = []

    while completed < total_reqs:
        if not active and waiting and clock_ms < waiting[0].arrival_ms:
            clock_ms = waiting[0].arrival_ms

        while waiting and waiting[0].arrival_ms <= clock_ms:
            cand = waiting[0]
            headroom = (
                (len(active) + 1) * kv_headroom_tokens if policy == "sarathi_watermark" else 0
            )
            needed_now = (
                cand.prompt_tokens
                if policy != "chunked_no_watermark"
                else min(cand.prompt_tokens, 512)
            )
            if (kv_capacity_tokens - used_kv) >= (needed_now + headroom) or not active:
                waiting.pop(0)
                seq = _LiveSequence(spec=cand)
                if policy != "chunked_no_watermark":
                    used_kv += cand.prompt_tokens
                active.append(seq)
            else:
                break

        prefilling = [s for s in active if s.prefilled_tokens < s.spec.prompt_tokens]
        decoding = [s for s in active if s.prefilled_tokens >= s.spec.prompt_tokens]

        chunk_tokens = 0
        target_pre: _LiveSequence | None = prefilling[0] if prefilling else None

        if policy == "unchunked" and target_pre is not None:
            decoding_this_step: list[_LiveSequence] = []
            chunk_tokens = target_pre.spec.prompt_tokens - target_pre.prefilled_tokens
            extra_kv_needed = 0
        else:
            decoding_this_step = decoding
            if target_pre is not None:
                rem = target_pre.spec.prompt_tokens - target_pre.prefilled_tokens
                chunk_tokens = compute_dynamic_prefill_chunk(
                    len(decoding_this_step),
                    sum(s.prefilled_tokens + s.decoded_tokens for s in decoding_this_step),
                    target_pre.prefilled_tokens,
                    rem,
                    tpot_slo_ms=tpot_slo_ms,
                )
            extra_kv_needed = len(decoding_this_step) + (
                chunk_tokens if (policy == "chunked_no_watermark" and target_pre is not None) else 0
            )

        while used_kv + extra_kv_needed > kv_capacity_tokens and len(active) > 1:
            victim = active.pop()
            freed = (
                (victim.prefilled_tokens + victim.decoded_tokens)
                if policy == "chunked_no_watermark"
                else (victim.spec.prompt_tokens + victim.decoded_tokens)
            )
            used_kv -= freed
            evictions += 1
            wasted_tokens += victim.prefilled_tokens + victim.decoded_tokens
            waiting.insert(0, victim.spec)
            prefilling = [s for s in active if s.prefilled_tokens < s.spec.prompt_tokens]
            decoding_this_step = [s for s in active if s.prefilled_tokens >= s.spec.prompt_tokens]
            target_pre = prefilling[0] if prefilling else None
            if target_pre is None:
                chunk_tokens = 0
            extra_kv_needed = len(decoding_this_step) + (
                chunk_tokens if (policy == "chunked_no_watermark" and target_pre is not None) else 0
            )

        dec_kv_sum = sum(s.prefilled_tokens + s.decoded_tokens for s in decoding_this_step)
        pre_offset = target_pre.prefilled_tokens if target_pre is not None else 0
        step_ms = _estimate_hybrid_step_ms(
            len(decoding_this_step), dec_kv_sum, chunk_tokens, pre_offset
        )
        clock_ms += step_ms

        for seq in decoding_this_step:
            tpot_samples.append(clock_ms - seq.last_decode_ms)
            seq.last_decode_ms = clock_ms
            seq.decoded_tokens += 1
            used_kv += 1

        if target_pre is not None and chunk_tokens > 0:
            if policy == "chunked_no_watermark":
                used_kv += chunk_tokens
            target_pre.prefilled_tokens += chunk_tokens
            if target_pre.prefilled_tokens >= target_pre.spec.prompt_tokens:
                target_pre.first_token_ms = clock_ms
                target_pre.last_decode_ms = clock_ms
                ttft_samples.append(clock_ms - target_pre.spec.arrival_ms)

        still_active: list[_LiveSequence] = []
        for seq in active:
            if (
                seq.prefilled_tokens >= seq.spec.prompt_tokens
                and seq.decoded_tokens >= seq.spec.output_tokens
            ):
                released = (
                    (seq.prefilled_tokens + seq.decoded_tokens)
                    if policy == "chunked_no_watermark"
                    else (seq.spec.prompt_tokens + seq.decoded_tokens)
                )
                used_kv -= released
                completed += 1
            else:
                still_active.append(seq)
        active = still_active

    total_out_toks = sum(r.output_tokens for r in requests)
    wall_span_ms = max(clock_ms - (requests[0].arrival_ms if requests else 0.0), 1e-6)
    tpot_arr = np.array(tpot_samples, dtype=np.float64)
    ttft_arr = np.array(ttft_samples, dtype=np.float64)

    return ScheduleMetrics(
        policy_name=policy,
        total_wall_ms=wall_span_ms,
        goodput_tok_per_s=total_out_toks / (wall_span_ms / 1000.0),
        tpot_p50_ms=float(np.percentile(tpot_arr, 50)),
        tpot_p99_ms=float(np.percentile(tpot_arr, 99)),
        ttft_p50_ms=float(np.percentile(ttft_arr, 50)),
        preemption_evictions=evictions,
        wasted_recompute_tokens=wasted_tokens,
    )


def _estimate_hybrid_step_ms(
    num_decode: int,
    decode_kv_tokens: int,
    prefill_chunk: int,
    prefill_offset: int,
) -> float:
    fixed_and_weights_ms = 7.5
    decode_kv_ms = 0.00009 * float(decode_kv_tokens)
    total_tokens = num_decode + prefill_chunk
    compute_spill_ms = max(0.0, float(total_tokens - 160) * 0.032)
    prefill_attn_ms = 1.6e-6 * float(prefill_chunk) * float(prefill_offset + 0.5 * prefill_chunk)
    return fixed_and_weights_ms + decode_kv_ms + compute_spill_ms + prefill_attn_ms
