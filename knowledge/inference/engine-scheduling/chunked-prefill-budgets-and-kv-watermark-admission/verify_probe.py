# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `sarathi_watermark.py`."""

from __future__ import annotations

import time

import numpy as np
from sarathi_watermark import (
    RequestSpec,
    aggregate_dp_rank_load_snapshots,
    should_defer_partial_disagg_prefill,
    simulate_serving_schedule,
)


def run_falsification_probe() -> None:
    """Verify chunked prefill, KV watermarks, anti-sawtooth pacing, and DP RCVHWM snapshots."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(73)

    stall_specs: list[RequestSpec] = []
    t_arr = 0.0
    for idx in range(24):
        t_arr += 260.0 if idx >= 6 else 5.0
        p_len = 9600 if (idx >= 6 and idx % 2 == 0) else 1024
        stall_specs.append(
            RequestSpec(req_id=idx, arrival_ms=t_arr, prompt_tokens=p_len, output_tokens=220)
        )
    m_unchunked = simulate_serving_schedule(
        stall_specs, policy="unchunked", kv_capacity_tokens=96_000
    )
    m_chunked_clean = simulate_serving_schedule(
        stall_specs, policy="sarathi_watermark", kv_capacity_tokens=96_000, kv_headroom_tokens=256
    )

    specs: list[RequestSpec] = []
    t_burst = 0.0
    for idx in range(28):
        t_burst += float(rng.exponential(14.0))
        p_len = int(rng.integers(1400, 2400))
        o_len = int(rng.integers(280, 420))
        specs.append(
            RequestSpec(req_id=idx, arrival_ms=t_burst, prompt_tokens=p_len, output_tokens=o_len)
        )
    m_thrash = simulate_serving_schedule(
        specs, policy="chunked_no_watermark", kv_capacity_tokens=28_000
    )
    m_sarathi = simulate_serving_schedule(
        specs, policy="sarathi_watermark", kv_capacity_tokens=28_000, kv_headroom_tokens=380
    )

    assert m_unchunked.tpot_p99_ms > 120.0 and m_chunked_clean.tpot_p99_ms <= 28.0
    assert m_thrash.preemption_evictions >= 5 and m_thrash.wasted_recompute_tokens > 8_000
    assert m_sarathi.tpot_p99_ms <= 28.0 and m_sarathi.preemption_evictions == 0
    assert m_sarathi.goodput_tok_per_s > m_thrash.goodput_tok_per_s * 1.15

    # Anti-sawtooth disaggregated prefill pacing: coalesces behind busy GPU, 0 ms delay when idle:
    assert should_defer_partial_disagg_prefill(
        6144, gpu_inflight_batches=1, upstream_bootstrap_inflight=3, waited_ms=0.4
    )
    assert not should_defer_partial_disagg_prefill(
        6144, gpu_inflight_batches=0, upstream_bootstrap_inflight=0, waited_ms=0.0
    )

    # Lossless RCVHWM DP load snapshot collection vs CONFLATE=1 15-of-16 rank drop counterexample:
    burst_msgs = [(r, 1, 8) for r in range(16)]
    dropped = aggregate_dp_rank_load_snapshots(
        burst_msgs, num_dp_ranks=16, use_conflate_single_slot=True
    )
    exact = aggregate_dp_rank_load_snapshots(
        burst_msgs, num_dp_ranks=16, use_conflate_single_slot=False
    )
    assert sum(1 for x in dropped if x == 0) == 15
    assert sum(exact) == 128

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 2000.0
    print(
        f"Chunked-prefill, watermark & pacing probe passed in {elapsed_ms:.1f} ms "
        f"(P99={m_unchunked.tpot_p99_ms:.1f}->{m_sarathi.tpot_p99_ms:.1f} ms, "
        f"evictions={m_thrash.preemption_evictions}->0, DP loads={sum(exact)}/128)"
    )


if __name__ == "__main__":
    run_falsification_probe()
