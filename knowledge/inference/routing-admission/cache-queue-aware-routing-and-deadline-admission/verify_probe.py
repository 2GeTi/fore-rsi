# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for predicted-TTFT cache-queue routing and early deadline admission."""

from __future__ import annotations

import time

import numpy as np
from predicted_ttft_router import IngressRequest, simulate_cluster_routing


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
    """Verify skewed hot-prefix spillover and 2.2x burst overload SLO goodput preservation."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(88)

    # Workload 1: Multi-tenant skewed prefixes (20 prefixes x 96 pages = 1920 pages > 384/replica,
    # fitting across 8 * 384 = 3072 cluster pages while 58% flash-crowd hits Prefix 0).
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

    # Workload 2: 2.2x overload burst falsifying unbounded FIFO queueing without admission gate.
    burst_reqs: list[IngressRequest] = []
    clock_b = 0.0
    for i in range(360):
        clock_b += 3.2
        hashes = _build_cumulative_page_hashes(
            i + 500, num_prefix_pages=48, unique_seed=i, tail_pages=16
        )
        burst_reqs.append(
            IngressRequest(req_id=i, arrival_ms=clock_b, page_hashes=hashes, ttft_slo_ms=350.0)
        )

    fifo_overload = simulate_cluster_routing(burst_reqs, policy="ttft_no_admit", num_replicas=8)
    gated_overload = simulate_cluster_routing(burst_reqs, policy="ttft_deadline", num_replicas=8)

    assert fifo_overload.ttft_p95_admitted_ms > 1500.0
    assert gated_overload.ttft_p95_admitted_ms <= 350.0
    assert gated_overload.slo_goodput_req_per_s > fifo_overload.slo_goodput_req_per_s * 2.5

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 15_000.0
    print(
        f"PASS: skew goodput RR={rr.slo_goodput_req_per_s:.1f} "
        f"Sticky={sticky.slo_goodput_req_per_s:.1f} "
        f"PredTTFT={smart.slo_goodput_req_per_s:.1f} req/s; overload "
        f"FIFO={fifo_overload.slo_goodput_req_per_s:.1f} vs "
        f"DeadlineGate={gated_overload.slo_goodput_req_per_s:.1f} req/s in {elapsed_ms:.1f} ms"
    )


if __name__ == "__main__":
    run_probe()
