# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for multi-step device-cycle draft graphs and frequency vocabulary pruning."""

from __future__ import annotations

import time

import numpy as np
from draft_cycle_vocab import (
    SpeculativeCycleConfig,
    evaluate_cycle_tokens_per_second,
    optimize_draft_vocab_and_depth,
    verify_pruned_draft_lossless,
)


def run_probe() -> None:
    """Verify 32K/152K Zipf speedup, lossless marginal recovery, and heavy-tail sign flip."""
    started = time.perf_counter()

    # 1) Realistic 152K-vocab, d=4096 BF16 drafter on 2.0 TB/s effective HBM:
    cfg = SpeculativeCycleConfig(
        full_vocab_size=152_064,
        hidden_dim=4096,
        bytes_per_weight=2,
        hbm_bandwidth_bytes_per_s=2.0e12,
        target_verify_base_ms=5.2,
        target_verify_per_draft_ms=0.18,
        draft_backbone_step_ms=0.22,
        host_launch_bubble_ms=0.28,
        base_acceptance_rate=0.82,
    )
    ranks = np.arange(1, cfg.full_vocab_size + 1, dtype=np.float64)
    zipf_natural = ranks ** (-1.16)
    zipf_natural /= np.sum(zipf_natural)

    opt_plan = optimize_draft_vocab_and_depth(cfg, zipf_natural)
    assert opt_plan.draft_vocab_size in (16384, 32768)
    assert opt_plan.vocab_coverage > 0.92
    assert opt_plan.speedup_over_full_vocab_unfused > 1.30

    # 2) Exact algebraic distribution invariance check on arbitrary pruned subset (3 of 8 tokens):
    p_target = np.array([0.30, 0.22, 0.18, 0.12, 0.08, 0.05, 0.03, 0.02], dtype=np.float64)
    vocab_map = np.array([0, 2, 5], dtype=np.int64)
    q_pruned = np.array([0.55, 0.35, 0.10], dtype=np.float64)
    marginal = verify_pruned_draft_lossless(p_target, q_pruned, vocab_map)
    assert np.allclose(marginal, p_target, atol=1e-14)

    # 3) Falsification counterexample: flat heavy-tail workload (random hex UUIDs / rare code IDs
    # where top-4096 covers <30% of mass) makes aggressive V'=4096 pruning slower than full V.
    heavy_tail = ranks ** (-0.55)
    heavy_tail /= np.sum(heavy_tail)
    cov_4k = float(np.sum(heavy_tail[:4096]))
    _, _, tps_4k_bad = evaluate_cycle_tokens_per_second(
        cfg,
        draft_vocab_size=4096,
        draft_steps=4,
        vocab_coverage=cov_4k,
        device_cycle_graph_fused=True,
    )
    _, _, tps_full_fused = evaluate_cycle_tokens_per_second(
        cfg,
        draft_vocab_size=cfg.full_vocab_size,
        draft_steps=4,
        vocab_coverage=1.0,
        device_cycle_graph_fused=True,
    )
    assert cov_4k < 0.30
    assert tps_4k_bad < tps_full_fused

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 15_000.0
    print(
        f"PASS: optimal V_draft={opt_plan.draft_vocab_size}, K={opt_plan.draft_steps}, "
        f"speedup={opt_plan.speedup_over_full_vocab_unfused:.2f}x, "
        f"heavy_tail_4k={tps_4k_bad:.1f}<full={tps_full_fused:.1f} tok/s in {elapsed_ms:.1f} ms"
    )


if __name__ == "__main__":
    run_probe()
