# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `draft_cycle_vocab.py`."""

from __future__ import annotations

import time

import numpy as np
from draft_cycle_vocab import (
    SpeculativeCycleConfig,
    check_post_precapture_driver_headroom,
    evaluate_cycle_tokens_per_second,
    evaluate_lockstep_lmhead_gather_us,
    optimize_draft_vocab_and_depth,
    pack_order_preserving_f32_argmax_i64,
    simulate_readonly_sparse_seed_moe_parity,
    verify_pruned_draft_lossless,
)


def run_falsification_probe() -> None:
    """Verify Zipf FR-Spec sweet spot, lossless residual law, int64 argmax, P2P LM-head, and seeds."""
    started = time.perf_counter()
    vocab = 152_064
    cfg = SpeculativeCycleConfig(
        full_vocab_size=vocab,
        hidden_dim=4096,
        bytes_per_weight=2,
        hbm_bandwidth_bytes_per_s=2.0e12,
        target_verify_base_ms=5.20,
        target_verify_per_draft_ms=0.18,
        draft_backbone_step_ms=0.22,
        host_launch_bubble_ms=0.14,
        base_acceptance_rate=0.82,
    )

    # 1) Zipf FR-Spec speedup sweet spot vs heavy-tail over-pruned 4K sign-flip regression
    ranks = np.arange(1, vocab + 1, dtype=np.float64)
    zipf_probs = (ranks ** (-1.16)) / float(np.sum(ranks ** (-1.16)))
    best_zipf = optimize_draft_vocab_and_depth(cfg, zipf_probs)
    assert best_zipf.draft_vocab_size < vocab
    assert best_zipf.speedup_over_full_vocab_unfused > 1.25

    flat_probs = (ranks ** (-0.42)) / float(np.sum(ranks ** (-0.42)))
    flat_cov = np.cumsum(flat_probs)
    _, _, tps_4k = evaluate_cycle_tokens_per_second(
        cfg,
        draft_vocab_size=4096,
        draft_steps=4,
        vocab_coverage=float(flat_cov[4095]),
        device_cycle_graph_fused=True,
    )
    _, _, tps_full = evaluate_cycle_tokens_per_second(
        cfg,
        draft_vocab_size=vocab,
        draft_steps=4,
        vocab_coverage=1.0,
        device_cycle_graph_fused=True,
    )
    assert tps_4k < tps_full

    # 2) Exact lossless marginal distribution recovery on arbitrary pruned vocabulary subset
    rng = np.random.default_rng(31415)
    p_target = rng.dirichlet(np.ones(256))
    vocab_map = rng.choice(256, size=48, replace=False)
    q_pruned = rng.dirichlet(np.ones(48))
    assert (
        np.max(np.abs(verify_pruned_draft_lossless(p_target, q_pruned, vocab_map) - p_target))
        < 1e-13
    )

    # 3) Order-preserving 0x7FFFFFFF signed int64 argmax vs 0xFFFFFFFF sign-bit-31 bug (-0.25 > 2.5)
    logits = np.array([-12.5, -0.25, -0.0, 0.0, 1.5, 2.5, 2.5, 9.75], dtype=np.float32)
    ids = np.array([100, 101, 102, 103, 104, 50, 12, 88], dtype=np.int32)
    keys_ok = pack_order_preserving_f32_argmax_i64(logits, ids, use_buggy_full_xor=False)
    assert keys_ok[0] < keys_ok[1] < keys_ok[4] < keys_ok[5] < keys_ok[6] < keys_ok[7]
    assert int(ids[int(np.argmax(keys_ok[:7]))]) == 12  # Tie at 2.5 broken to lowest token ID 12!

    keys_bug = pack_order_preserving_f32_argmax_i64(
        np.array([-0.25, 2.5], dtype=np.float32),
        np.array([10, 20], dtype=np.int32),
        use_buggy_full_xor=True,
    )
    assert (
        keys_bug[0] > keys_bug[1]
    )  # 0xFFFFFFFF clears sign bit 31 on -0.25, ranking -0.25 > +2.5!

    # 4) Lockstep 4-GPU P2P vs 8-GPU dual-root bridge (33.2 GB/s) & 8-GPU NVSwitch (400 GB/s) crossover
    ok_p2p, lat_p2p4 = evaluate_lockstep_lmhead_gather_us([6, 0, 6, 1], group_size=4)
    ok_deadlock, _ = evaluate_lockstep_lmhead_gather_us(
        [6, 0, 6, 1], group_size=4, branch_on_local_zero_rows=True
    )
    _, lat_bridge8_ar = evaluate_lockstep_lmhead_gather_us(
        [6, 0, 6, 1, 6, 6, 0, 6],
        group_size=8,
        host_bridge_bw_gbps=33.2,
        use_all_reduce_instead_of_gather=True,
    )
    _, lat_nvswitch8 = evaluate_lockstep_lmhead_gather_us(
        [6, 0, 6, 1, 6, 6, 0, 6], group_size=8, host_bridge_bw_gbps=400.0
    )
    assert ok_p2p and not ok_deadlock
    assert lat_p2p4 < lat_bridge8_ar  # Dual-root 33.2 GB/s PCIe bridge: G=4 direct P2P wins!
    assert lat_nvswitch8 < lat_p2p4  # Full-bisection 400 GB/s NVSwitch: G=8 weight halving wins!

    # 5) Read-only >=2048 sparse-seed MoE batch invariance + post-precapture empty_cache() headroom
    full_seeds = np.arange(1, 33, dtype=np.int32).reshape(2, 16)
    seeds_ro, moe_cnt_ro = simulate_readonly_sparse_seed_moe_parity(
        full_seeds, overwrite_historical_cols_in_draft=False
    )
    _, moe_cnt_bug = simulate_readonly_sparse_seed_moe_parity(
        full_seeds, overwrite_historical_cols_in_draft=True
    )
    assert np.array_equal(seeds_ro, full_seeds)
    assert (
        moe_cnt_ro != moe_cnt_bug
    )  # Rejected-draft seed overwrite perturbs accepted expert |T_e|!

    assert check_post_precapture_driver_headroom(call_empty_cache_after_precapture=True)
    assert not check_post_precapture_driver_headroom(call_empty_cache_after_precapture=False)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 2000.0
    print(
        f"Device-cycle draft graph, FR-Spec pruning & lockstep LM-head argmax probe passed "
        f"in {elapsed_ms:.1f} ms (Zipf speedup={best_zipf.speedup_over_full_vocab_unfused:.2f}x, "
        f"4-GPU P2P={lat_p2p4:.1f} us)"
    )


if __name__ == "__main__":
    run_falsification_probe()
