# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `cp_prefill_and_late_binding.py`."""

from __future__ import annotations

import time

import numpy as np
from cp_prefill_and_late_binding import (
    PciDeviceEntry,
    build_island_interleaved_rank_order,
    discover_bmc_filtered_pcie_nic_map,
    evaluate_saturation_gated_war_coalescing,
    select_war_barrier_mode,
    simulate_double_buffered_replay_slots,
    simulate_island_interleaved_late_dispatch,
    simulate_pinned_ring_lifetime_safety,
    verify_cp_planar_permutation_invariance,
    verify_dual_state_prefill_parity,
)


def run_falsification_probe() -> None:
    """Verify planar CP equivariance, saturation-gated WAR, BMC NIC filter, and late dispatch."""
    started = time.perf_counter()
    rng = np.random.default_rng(2026)

    # 1) Interleaved CP8 row-permutation equivariance + >17 GB saved HBM traffic on 18,432 bucket
    x_seq = rng.standard_normal((128, 64)).astype(np.float64)
    w_up = rng.standard_normal((96, 64)).astype(np.float64) * 0.1
    w_down = rng.standard_normal((64, 96)).astype(np.float64) * 0.1
    err, _ = verify_cp_planar_permutation_invariance(x_seq, w_up, w_down, cp_size=8)
    assert err < 1e-13
    _, saved_bytes_18k = verify_cp_planar_permutation_invariance(
        np.zeros((18432, 4096), dtype=np.float32),
        np.zeros((16, 4096), dtype=np.float32),
        np.zeros((4096, 16), dtype=np.float32),
        cp_size=8,
    )
    assert saved_bytes_18k > 17_000_000_000

    # 2) Pre-bind_replay req_pool_indices[:bs] alignment vs non-zero slot corruption counterexample
    true_slots = [11, 14, 19, 23, 27, 31]
    aligned = simulate_double_buffered_replay_slots(
        true_slots, refresh_static_buffer_before_bind=True
    )
    buggy = simulate_double_buffered_replay_slots(
        true_slots, refresh_static_buffer_before_bind=False
    )
    assert aligned == true_slots
    assert buggy[4:] == [0, 0]

    # 3) Saturation-gated POST_REPLAY (>=15360) beats both always-UNKNOWN and ungated POST_REPLAY
    assert select_war_barrier_mode(18432) == "POST_REPLAY"
    assert select_war_barrier_mode(15360) == "POST_REPLAY"
    assert select_war_barrier_mode(12288) == "UNKNOWN"
    assert select_war_barrier_mode(6144) == "UNKNOWN"
    m_sync = evaluate_saturation_gated_war_coalescing(gate_mode="always_unknown")
    m_ungated = evaluate_saturation_gated_war_coalescing(gate_mode="always_post_replay")
    m_gated = evaluate_saturation_gated_war_coalescing(gate_mode="saturation_gated_15360")
    assert m_gated.saturated_bucket_ms < m_sync.saturated_bucket_ms
    assert m_gated.medium_load_wave_ms < m_ungated.medium_load_wave_ms

    # Dual-state parity audit: clean cold_start holds 3.3503 in both states, whereas warm
    # prefill_hit 27.2463 under hot_reload is explicitly flagged for cold_start confirmation:
    ok_cold, tag_cold = verify_dual_state_prefill_parity(
        cold_flush_k3_kl_max=3.3503,
        warm_prefill_hit_k3_kl_max=3.3503,
        evaluated_via_hot_reload=False,
    )
    ok_warm_hot, tag_warm_hot = verify_dual_state_prefill_parity(
        cold_flush_k3_kl_max=3.3503,
        warm_prefill_hit_k3_kl_max=27.2463,
        evaluated_via_hot_reload=True,
    )
    assert ok_cold and tag_cold == "cold_start_dual_state_parity"
    assert not ok_warm_hot and tag_warm_hot == "warm_hot_reload_spike_requires_cold_start_confirm"

    # 4) BMC VGA (0x1a03) filtering prevents off-by-1 cross-root GPU-to-NIC mis-binding
    bus = [
        PciDeviceEntry("0000:01:00.0", "root_bmc", 0x1A03, "vga_or_3d", "aspeed_bmc"),
        *[
            PciDeviceEntry(f"0000:03:0{i}.0", "root_a", 0x10DE, "vga_or_3d", f"gpu{i}")
            for i in range(4)
        ],
        PciDeviceEntry("0000:03:10.0", "root_a", 0x15B3, "rdma_nic", "mlx5_0"),
        PciDeviceEntry("0000:03:11.0", "root_a", 0x15B3, "rdma_nic", "mlx5_1"),
        *[
            PciDeviceEntry(f"0000:2d:0{i}.0", "root_b", 0x1002, "vga_or_3d", f"gpu{i + 4}")
            for i in range(4)
        ],
        PciDeviceEntry("0000:2d:10.0", "root_b", 0x15B3, "rdma_nic", "mlx5_2"),
        PciDeviceEntry("0000:2d:11.0", "root_b", 0x15B3, "rdma_nic", "mlx5_3"),
    ]
    clean_map = discover_bmc_filtered_pcie_nic_map(bus, filter_bmc_vga=True)
    unfiltered_map = discover_bmc_filtered_pcie_nic_map(bus, filter_bmc_vga=False)
    assert len(clean_map) == 8
    assert clean_map[3] == ("mlx5_0", "mlx5_1") and clean_map[4] == ("mlx5_2", "mlx5_3")
    assert unfiltered_map[0] == () and unfiltered_map[4] == ("mlx5_0", "mlx5_1")  # Off-by-1 bug!

    # 5) Island-interleaved late dispatch across square (16, 4) and non-square (8, 4) & (32, 4) topologies
    order_8_4 = build_island_interleaved_rank_order(num_ranks=8, island_size=4)
    assert order_8_4 == [0, 4, 1, 5, 2, 6, 3, 7]
    for step in range(0, 8, 2):
        assert (order_8_4[step] // 4) != (order_8_4[step + 1] // 4)

    order_32_4 = build_island_interleaved_rank_order(num_ranks=32, island_size=4)
    assert order_32_4[:8] == [0, 4, 8, 12, 16, 20, 24, 28]
    assert len({r // 4 for r in order_32_4[:8]}) == 8

    # Single 4-request burst: rotated linear stacks all 4 requests onto Island 0, whereas rotated
    # island-interleaved fans out 1 request per island on R_D in {16, 32} and 2 per island on R_D=8.
    linear_burst16 = simulate_island_interleaved_late_dispatch(
        4, num_ranks=16, island_size=4, interleave_islands=False, rotate_cursor=True
    )
    interleaved_burst16 = simulate_island_interleaved_late_dispatch(
        4, num_ranks=16, island_size=4, interleave_islands=True, rotate_cursor=True
    )
    assert list(linear_burst16.reshape(4, 4).sum(axis=1)) == [4, 0, 0, 0]
    assert list(interleaved_burst16.reshape(4, 4).sum(axis=1)) == [1, 1, 1, 1]

    interleaved_burst8 = simulate_island_interleaved_late_dispatch(
        4, num_ranks=8, island_size=4, interleave_islands=True, rotate_cursor=True
    )
    assert list(interleaved_burst8.reshape(2, 4).sum(axis=1)) == [2, 2]

    interleaved_burst32 = simulate_island_interleaved_late_dispatch(
        8,
        num_ranks=32,
        island_size=4,
        snapshot_staleness_burst=8,
        interleave_islands=True,
        rotate_cursor=True,
    )
    assert list(interleaved_burst32.reshape(8, 4).sum(axis=1)) == [1] * 8

    # Full 16-request wave: rotated island-interleaved achieves 1 req/rank vs 4x stacking without cursor
    even_loads = simulate_island_interleaved_late_dispatch(
        16, interleave_islands=True, rotate_cursor=True
    )
    skewed_loads = simulate_island_interleaved_late_dispatch(
        16, interleave_islands=False, rotate_cursor=False
    )
    assert int(np.max(even_loads)) == 1 and int(np.min(even_loads)) == 1
    assert int(np.max(skewed_loads)) == 4 and int(np.sum(skewed_loads == 0)) == 12

    assert (
        simulate_pinned_ring_lifetime_safety(300, ring_slots=64, direction="h2d_same_stream") == 0
    )
    assert (
        simulate_pinned_ring_lifetime_safety(300, ring_slots=64, direction="d2h_uncounted_views")
        > 0
    )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 2000.0
    print(
        f"CP planar prefill, saturation-gated replay & PCIe-affine late-binding probe passed "
        f"in {elapsed_ms:.1f} ms (saved={saved_bytes_18k / 1e9:.2f} GB, skew={int(np.max(even_loads))}/{int(np.max(skewed_loads))})"
    )


if __name__ == "__main__":
    run_falsification_probe()
