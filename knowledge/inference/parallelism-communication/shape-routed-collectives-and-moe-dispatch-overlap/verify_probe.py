# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `collectives_and_overlap.py`."""

from __future__ import annotations

import time

import numpy as np
from collectives_and_overlap import (
    CollectiveHardwareProfile,
    compute_tiered_graph_pool_hbm_bytes,
    evaluate_moe_overlap_step,
    evaluate_noncoop_dual_stream_cycle,
    execute_two_stage_ipc_allreduce,
    plan_p2p_island_push_pull_ctas,
    select_allreduce_protocol,
    simulate_lockfree_ext_mailbox_burst,
    simulate_reader_asymmetric_buffer_zeroing,
)


def run_falsification_probe() -> None:
    """Verify payload-routed P2P collectives, snoop-free islands, 47-call overlap, and pool reuse."""
    started = time.perf_counter()

    # 1) 8-rank 1-stage / 2-stage / ring crossover + TP=2 strict 1-stage dominance
    hw8 = CollectiveHardwareProfile(num_ranks=8)
    assert select_allreduce_protocol(32 * 1024, hw8) == "ipc_1stage"
    assert select_allreduce_protocol(512 * 1024, hw8) == "ipc_2stage"
    assert select_allreduce_protocol(8 * 1024 * 1024, hw8) == "ring_or_switch"

    hw2 = CollectiveHardwareProfile(num_ranks=2)
    for size in (16 * 1024, 256 * 1024, 1024 * 1024):
        assert select_allreduce_protocol(size, hw2) == "ipc_1stage"

    # 2) Exact 2-stage P2P Reduce-Scatter + All-Gather numerical parity
    rng = np.random.default_rng(77)
    rank_bufs = [rng.standard_normal((16, 64)) for _ in range(8)]
    expected = sum(rank_bufs)
    outputs = execute_two_stage_ipc_allreduce(rank_bufs)
    for out in outputs:
        assert np.allclose(out, expected, atol=1e-12)

    # 3) 3-regime snoop-free 4-GPU P2P island scaling (`1 / 8 / 8+26 / 8+52`) + 64-pull mailbox
    p_micro = plan_p2p_island_push_pull_ctas(4096)
    p_med = plan_p2p_island_push_pull_ctas(64 * 1024)
    p_split26 = plan_p2p_island_push_pull_ctas(192 * 1024)
    p_split52 = plan_p2p_island_push_pull_ctas(384 * 1024, is_reduce=True)
    p_snoop_bad = plan_p2p_island_push_pull_ctas(
        384 * 1024, is_reduce=True, oversubscribe_remote_push=True
    )
    assert (p_micro.remote_push_ctas, p_micro.local_pull_ctas) == (1, 1)
    assert (p_med.remote_push_ctas, p_med.local_pull_ctas) == (8, 8)
    assert (p_split26.remote_push_ctas, p_split26.local_pull_ctas) == (8, 26)
    assert (p_split52.remote_push_ctas, p_split52.local_pull_ctas) == (8, 52)
    assert p_split52.estimated_us < p_snoop_bad.estimated_us

    acc, fb = simulate_lockfree_ext_mailbox_burst(90, max_pd_pulls=64)
    assert acc == 64 and fb == 26  # Explicit safe fallback, 0 dropped pulls

    # Reader-asymmetric `buffers[0]` in-place zeroing vs dual-stream `buffers[1]` race guard:
    races_ok, barriers_ok = simulate_reader_asymmetric_buffer_zeroing(
        zero_buffers0_in_recv=True, zero_buffers1_in_recv=False
    )
    races_bad, _ = simulate_reader_asymmetric_buffer_zeroing(
        zero_buffers0_in_recv=True, zero_buffers1_in_recv=True
    )
    _, barriers_legacy = simulate_reader_asymmetric_buffer_zeroing(
        zero_buffers0_in_recv=False, zero_buffers1_in_recv=False
    )
    assert races_ok == 0 and barriers_ok == 0
    assert races_bad == 47 and barriers_legacy == 47

    # 4) Pre-quantized (1, 128) INT8 AllToAll overlap + exact 47-call/cycle non-coop CU budget
    x = rng.standard_normal((48, 2048))
    w_s = rng.standard_normal((2048, 2048)) * 0.02
    w_r = rng.standard_normal((2048, 2048)) * 0.02
    ovlp = evaluate_moe_overlap_step(x, w_s, w_r)
    assert ovlp.exposed_comm_reduction_frac > 0.45 and ovlp.rel_l2_output_error < 0.015

    opt_cycle = evaluate_noncoop_dual_stream_cycle(48)
    coop_bug = evaluate_noncoop_dual_stream_cycle(48, cooperative_flag_left_on=True)
    cta72_bug = evaluate_noncoop_dual_stream_cycle(48, force_constant_72_ctas=True)
    clean_bug = evaluate_noncoop_dual_stream_cycle(48, inplace_counter_zerofill=False)
    assert opt_cycle.moe_calls_per_cycle == 47  # 42 target + 5 draft, never 282
    assert opt_cycle.main_stream_available_cus >= 55 and opt_cycle.foreground_clean_kernels == 0
    assert (
        opt_cycle.cycle_moe_latency_ms
        < cta72_bug.cycle_moe_latency_ms
        < coop_bug.cycle_moe_latency_ms
    )
    assert clean_bug.foreground_clean_kernels == 94

    # 5) Tiered cross-stream CUDA Graph memory-pool reuse saves >3.5 GiB across 42 layers
    tiered_bytes = compute_tiered_graph_pool_hbm_bytes(record_stream_on_large_slab=False)
    bloated_bytes = compute_tiered_graph_pool_hbm_bytes(record_stream_on_large_slab=True)
    saved_gib = (bloated_bytes - tiered_bytes) / (1024.0**3)
    assert saved_gib > 3.5

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 2000.0
    print(
        f"Shape-routed P2P collectives & non-cooperative dual-stream MoE overlap probe passed "
        f"in {elapsed_ms:.1f} ms (47-call cycle={opt_cycle.cycle_moe_latency_ms:.2f} ms, "
        f"saved_pool={saved_gib:.2f} GiB)"
    )


if __name__ == "__main__":
    run_falsification_probe()
