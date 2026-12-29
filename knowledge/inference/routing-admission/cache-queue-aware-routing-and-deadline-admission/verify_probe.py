# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for predicted-TTFT routing, sync load tracking, and priority admission."""

from __future__ import annotations

import time

import numpy as np
from predicted_ttft_router import (
    IngressRequest,
    audit_cumulative_vs_unchained_page_hashes,
    simulate_cluster_routing,
)


def _build_cumulative_page_hashes(
    prefix_id: int,
    num_prefix_pages: int,
    unique_seed: int,
    tail_pages: int,
) -> tuple[int, ...]:
    """Chain cumulative FNV-1a page hashes so prefix hits require contiguous prefix equality."""
    running = 1469598103934665603
    out: list[int] = []
    for p_idx in range(num_prefix_pages):
        running = ((running ^ (prefix_id * 1009 + p_idx + 1)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
        out.append(running)
    for t_idx in range(tail_pages):
        running = (
            (running ^ (unique_seed * 65537 + t_idx + 1)) * 1099511628211
        ) & 0x7FFFFFFFFFFFFFFF
        out.append(running)
    return tuple(out)


def run_probe() -> None:
    """Verify hot-prefix spillover, overload priority gate, cumulative hashes, and sync heartbeats."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(88)

    # Counterexample 1: unchained substring page hashes falsely match shared middle pages:
    chain_audit = audit_cumulative_vs_unchained_page_hashes(
        cached_prompt_pages=[10, 20, 30, 40, 50],
        incoming_prompt_pages=[99, 20, 30, 40, 50],
    )
    assert chain_audit.unchained_false_hit_pages == 4
    assert chain_audit.cumulative_false_hit_pages == 0

    # Workload 1: Multi-tenant skewed prefixes (58% flash-crowd hits Prefix 0):
    skew_reqs: list[IngressRequest] = []
    clock = 0.0
    for i in range(220):
        clock += float(rng.exponential(9.5))
        pref_id = 0 if rng.random() < 0.58 else int(rng.integers(1, 20))
        hashes = _build_cumulative_page_hashes(
            pref_id, num_prefix_pages=96, unique_seed=i + 1, tail_pages=8
        )
        skew_reqs.append(
            IngressRequest(req_id=i, arrival_ms=clock, page_hashes=hashes, ttft_slo_ms=340.0)
        )

    rr = simulate_cluster_routing(skew_reqs, policy="round_robin", num_replicas=8)
    sticky = simulate_cluster_routing(skew_reqs, policy="sticky_prefix", num_replicas=8)
    smart = simulate_cluster_routing(skew_reqs, policy="ttft_deadline", num_replicas=8)

    assert smart.cache_hit_token_ratio > rr.cache_hit_token_ratio * 1.15
    assert smart.slo_goodput_req_per_s > rr.slo_goodput_req_per_s * 1.25
    assert smart.slo_goodput_req_per_s > sticky.slo_goodput_req_per_s * 1.50

    # Counterexample 2: 500 ms stale heartbeat causes thundering-herd burst collapse vs sync load:
    herd_reqs: list[IngressRequest] = []
    for i in range(32):
        hashes = _build_cumulative_page_hashes(
            0, num_prefix_pages=64, unique_seed=i + 1, tail_pages=8
        )
        herd_reqs.append(
            IngressRequest(
                req_id=i, arrival_ms=float(i) * 0.2, page_hashes=hashes, ttft_slo_ms=400.0
            )
        )
    stale_hb = simulate_cluster_routing(
        herd_reqs, policy="ttft_stale_hb", num_replicas=8, heartbeat_interval_ms=500.0
    )
    sync_inflight = simulate_cluster_routing(herd_reqs, policy="ttft_no_admit", num_replicas=8)
    assert stale_hb.ttft_p95_admitted_ms > 2.5 * sync_inflight.ttft_p95_admitted_ms

    # Workload 2: 2.2x overload burst falsifying unbounded FIFO & checking warm continuation priority:
    burst_reqs: list[IngressRequest] = []
    clock_b = 0.0
    for i in range(360):
        clock_b += 3.2
        is_warm = (i % 5) == 0
        pref_id = (i % 8) if is_warm else (i + 500)
        hashes = _build_cumulative_page_hashes(
            pref_id, num_prefix_pages=48, unique_seed=i, tail_pages=16
        )
        burst_reqs.append(
            IngressRequest(
                req_id=i,
                arrival_ms=clock_b,
                page_hashes=hashes,
                ttft_slo_ms=350.0,
                is_warm_continuation=is_warm,
            )
        )

    fifo_overload = simulate_cluster_routing(burst_reqs, policy="ttft_no_admit", num_replicas=8)
    gated_overload = simulate_cluster_routing(burst_reqs, policy="ttft_deadline", num_replicas=8)

    assert fifo_overload.ttft_p95_admitted_ms > 1500.0
    assert gated_overload.ttft_p95_admitted_ms <= 368.0
    assert gated_overload.slo_goodput_req_per_s > fifo_overload.slo_goodput_req_per_s * 2.5
    assert gated_overload.warm_admitted_count >= 50

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 15_000.0
    print(
        f"PASS: skew goodput RR={rr.slo_goodput_req_per_s:.1f} Sticky={sticky.slo_goodput_req_per_s:.1f} "
        f"PredTTFT={smart.slo_goodput_req_per_s:.1f} req/s; stale-HB P95={stale_hb.ttft_p95_admitted_ms:.0f} "
        f"vs sync={sync_inflight.ttft_p95_admitted_ms:.0f} ms; overload FIFO={fifo_overload.slo_goodput_req_per_s:.1f} "
        f"vs DeadlineGate={gated_overload.slo_goodput_req_per_s:.1f} req/s in {elapsed_ms:.1f} ms"
    )


if __name__ == "__main__":
    run_probe()
