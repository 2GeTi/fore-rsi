# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `moe_eplb.py`."""

from __future__ import annotations

import time

import numpy as np
from moe_eplb import (
    compute_grouped_gemm_tile_efficiency,
    evaluate_eplb_roofline_step_us,
    execute_replicated_moe_forward,
    loop_hoisted_biased_topk,
    quantize_swiglu_bf16_parity_int8,
    rebalance_moe_eplb,
)


def run_falsification_probe() -> None:
    """Verify tile efficiency, EPLB Roofline sign-flip, 0-ULP BF16-parity quant, and 2K+1 router."""
    started = time.perf_counter()
    rng = np.random.default_rng(64)

    # 1) Sparse vs dense Grouped-GEMM tile efficiency (incl. c=64 BM=64 vs BM=16 decode cliff)
    sparse_counts = rng.poisson(lam=3.5, size=32)
    eff_128 = compute_grouped_gemm_tile_efficiency(sparse_counts, tile_m=128)
    eff_16 = compute_grouped_gemm_tile_efficiency(sparse_counts, tile_m=16)
    assert eff_128.compute_useful_fraction < 0.05
    assert eff_16.compute_useful_fraction > 0.20

    # At c=64 (~10.7 tokens/active local expert), widening decode MoE tile to BM=64 wastes >80% rows:
    c64_counts = np.full(18, 11, dtype=np.int64)
    eff_c64_bm64 = compute_grouped_gemm_tile_efficiency(c64_counts, tile_m=64)
    eff_c64_bm16 = compute_grouped_gemm_tile_efficiency(c64_counts, tile_m=16)
    assert eff_c64_bm64.compute_useful_fraction < 0.18
    assert eff_c64_bm16.compute_useful_fraction > 0.65

    dense_counts = rng.poisson(lam=1024.0, size=32)
    eff_prefill = compute_grouped_gemm_tile_efficiency(dense_counts, tile_m=128)
    assert eff_prefill.compute_useful_fraction > 0.90

    # 2) EPLB straggler win on high-batch skewed traffic + exact forward parity
    skewed = np.full(64, 100.0, dtype=np.float64)
    skewed[16:20] = 1150.0
    plan = rebalance_moe_eplb(skewed, num_ranks=8, redundant_experts_per_rank=2)
    assert plan.static_max_over_mean > 3.2
    assert plan.balanced_max_over_mean < 1.15
    assert plan.straggler_speedup > 2.8

    toks = rng.standard_normal((24, 16))
    tk_ids = np.array([rng.choice(64, size=4, replace=False) for _ in range(24)])
    raw_w = rng.uniform(0.1, 1.0, size=(24, 4))
    tk_w = raw_w / np.sum(raw_w, axis=1, keepdims=True)
    mlps = rng.standard_normal((64, 16, 16)) * 0.25

    ref_out = np.zeros_like(toks)
    for i in range(24):
        for j in range(4):
            ref_out[i] += tk_w[i, j] * (toks[i] @ mlps[tk_ids[i, j]])
    eplb_out = execute_replicated_moe_forward(toks, tk_ids, tk_w, mlps, plan)
    assert np.allclose(ref_out, eplb_out, atol=1e-13)

    # 3) Counterexample: low-batch weight-bandwidth amplification (`m_e << M_ridge`) vs high-batch win
    probs = skewed / np.sum(skewed)
    high_batch_choices = rng.choice(64, size=(4096, 8), p=probs)
    high_cmp = evaluate_eplb_roofline_step_us(high_batch_choices, plan)
    assert high_cmp.net_speedup > 1.35

    # In sparse decode, 4 hot experts on rank 2 each receive 6 tokens while remaining ranks hold 5 active
    # experts each: replicating the 4 hot experts across other ranks leaves rank 2 reading its weight slabs
    # AND forces replica ranks to read extra weight slabs, regressing step latency (`net_speedup < 1.0`).
    low_choices: list[int] = [16, 17, 18, 19] * 6
    for r in range(8):
        if r != 2:
            for off in range(5):
                low_choices.append(r * 8 + off)
    low_cmp = evaluate_eplb_roofline_step_us(np.array(low_choices, dtype=np.int64), plan)
    assert low_cmp.replicated_max_touched_experts > low_cmp.static_max_touched_experts
    assert low_cmp.net_speedup < 1.0

    # 4) Fused SwiGLU + INT8 quantization: 0-ULP BF16 parity vs 1-LSB skip-BF16 flip & zero-row NaN
    gate = rng.uniform(-14.0, 14.0, size=(64, 512)).astype(np.float32)
    up = rng.uniform(-14.0, 14.0, size=(64, 512)).astype(np.float32)
    gate[-1] = 0.0
    up[-1] = 0.0  # Padded CUDA Graph zero row
    q_exact, s_exact = quantize_swiglu_bf16_parity_int8(gate, up)
    q_skip_bf16, _ = quantize_swiglu_bf16_parity_int8(gate, up, simulate_skip_bf16_round=True)
    _, s_unguarded = quantize_swiglu_bf16_parity_int8(gate, up, simulate_missing_zero_guard=True)

    assert np.all(q_exact[-1] == 0) and np.isfinite(s_exact[-1]) and s_exact[-1] > 0.0
    assert np.isnan(s_unguarded[-1])  # Missing 1e-10 clamp poisons padded zero rows with NaN
    max_lsb_drift = int(np.max(np.abs(q_exact.astype(np.int32) - q_skip_bf16.astype(np.int32))))
    assert max_lsb_drift >= 1  # Skipping intermediate BF16 truncation flips boundary INT8 codes

    # 5) Loop-hoisted 2K+1 router parity and M >= 2 * N_CU dual-row bias-sharing threshold
    r_logits = rng.standard_normal((240, 288)).astype(np.float32)
    r_bias = rng.uniform(-0.15, 0.15, size=288).astype(np.float32)
    ids_small, w_small, red_cnt, dual_small = loop_hoisted_biased_topk(
        r_logits[:48], r_bias, top_k=8, num_compute_units=104
    )
    _, _, _, dual_large = loop_hoisted_biased_topk(r_logits, r_bias, top_k=8, num_compute_units=104)
    assert red_cnt == 17 and (not dual_small) and dual_large
    assert np.allclose(np.sum(w_small, axis=-1), 1.0, atol=1e-6)
    assert ids_small.shape == (48, 8)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 2000.0
    print(
        f"MoE Grouped-GEMM, Roofline-EPLB & BF16-parity quant probe passed in {elapsed_ms:.1f} ms "
        f"(high-batch EPLB={high_cmp.net_speedup:.2f}x vs sparse={low_cmp.net_speedup:.2f}x, "
        f"skip-BF16 drift={max_lsb_drift} LSB, router={red_cnt} reductions)"
    )


if __name__ == "__main__":
    run_falsification_probe()
