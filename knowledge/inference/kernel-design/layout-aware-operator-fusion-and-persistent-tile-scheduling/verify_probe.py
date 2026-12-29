# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `fusion_and_stream_k.py`."""

from __future__ import annotations

import time

import numpy as np
from fusion_and_stream_k import (
    contract_terminal_hyper_connections_rmsnorm,
    evaluate_cta_occupancy_and_waves,
    fused_residual_rmsnorm_int8,
    plan_and_verify_stream_k_gemm,
    should_route_single_scan_unaligned_lmhead,
    tiled_online_softmax_attention,
)


def run_falsification_probe() -> None:
    """Verify online softmax, mHC fusion, LDS/VGPR occupancy cliffs, and Stream-K waves."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(29)

    q = rng.normal(0.0, 1.0, size=(6, 64))
    k = rng.normal(0.0, 1.0, size=(257, 64))
    v = rng.normal(0.0, 1.0, size=(257, 64))
    causal_base = 251
    out_online = tiled_online_softmax_attention(
        q, k, v, kv_block_size=32, causal_offset=causal_base
    )
    scores_ref = (q @ k.T) / np.sqrt(64.0)
    mask = np.arange(257)[None, :] <= (causal_base + np.arange(6)[:, None])
    scores_ref = np.where(mask, scores_ref, -np.inf)
    scores_shift = scores_ref - np.max(scores_ref, axis=1, keepdims=True)
    probs_ref = np.exp(scores_shift) / np.sum(np.exp(scores_shift), axis=1, keepdims=True)
    out_ref = probs_ref @ v
    assert float(np.max(np.abs(out_online - out_ref))) < 1e-12

    proj = rng.normal(0.0, 1.0, size=(64, 512))
    resid = rng.normal(0.0, 1.0, size=(64, 512))
    gamma = rng.uniform(0.8, 1.2, size=512)
    fused_res = fused_residual_rmsnorm_int8(proj, resid, gamma, group_size=128)
    byte_ratio = fused_res.fused_hbm_bytes / float(fused_res.unfused_hbm_bytes)
    assert byte_ratio < 0.55

    # Algebraic 4-stream Hyper-Connection terminal contraction + RMSNorm (<1e-13 parity)
    streams_4 = rng.normal(0.0, 1.0, size=(24, 4, 128))
    branch_y = rng.normal(0.0, 1.0, size=(24, 128))
    h_res = rng.normal(0.0, 0.5, size=(4, 4)) + np.eye(4)
    h_post = rng.uniform(0.2, 0.9, size=(4,))
    gamma_mhc = rng.uniform(0.8, 1.2, size=(128,))
    ref_mhc, fused_mhc = contract_terminal_hyper_connections_rmsnorm(
        streams_4, branch_y, h_res, h_post, gamma_mhc
    )
    assert float(np.max(np.abs(ref_mhc - fused_mhc))) < 1e-13

    # Dual-constraint LDS (49152 B -> 24576 B) & 8-warp VGPR clamping counterexample on 192 CTAs
    occ_48k = evaluate_cta_occupancy_and_waves(192, lds_bytes_per_cta=49_152, warps_per_cta=4)
    occ_24k = evaluate_cta_occupancy_and_waves(192, lds_bytes_per_cta=24_576, warps_per_cta=4)
    occ_8warp_vgpr = evaluate_cta_occupancy_and_waves(
        192, lds_bytes_per_cta=24_576, warps_per_cta=8, vgprs_per_thread=192
    )
    assert occ_48k.ctas_per_cu == 1 and occ_48k.num_waves == 2
    assert (
        occ_24k.ctas_per_cu == 2
        and occ_24k.concurrent_device_slots == 208
        and occ_24k.num_waves == 1
    )
    assert occ_8warp_vgpr.ctas_per_cu == 1 and occ_8warp_vgpr.num_waves == 2

    # Unsharded DP non-4-aligned single-scan LM-head routing vs M=66 2-pass weight re-scan cliff
    use_m6, scans_m6 = should_route_single_scan_unaligned_lmhead(6, 154_880)
    use_m8, _ = should_route_single_scan_unaligned_lmhead(8, 154_880)
    use_m66, scans_m66 = should_route_single_scan_unaligned_lmhead(66, 154_880)
    assert use_m6 and scans_m6 == 1
    assert not use_m8
    assert not use_m66 and scans_m66 == 2

    a_med = rng.normal(0.0, 0.5, size=(288, 1024))
    b_med = rng.normal(0.0, 0.5, size=(1024, 384))
    sk_cliff = plan_and_verify_stream_k_gemm(
        a_med, b_med, tile_m=32, tile_n=32, tile_k=32, num_cus=104, fixup_cost_iters=0.6
    )
    assert sk_cliff.num_tiles == 108 and sk_cliff.max_abs_gemm_diff < 1e-11
    assert sk_cliff.speedup_ratio > 1.75

    a_exact = rng.normal(0.0, 0.5, size=(416, 64))
    b_exact = rng.normal(0.0, 0.5, size=(64, 512))
    sk_aligned = plan_and_verify_stream_k_gemm(
        a_exact, b_exact, tile_m=32, tile_n=32, tile_k=32, num_cus=104, fixup_cost_iters=0.6
    )
    assert sk_aligned.num_tiles == 208 and sk_aligned.speedup_ratio <= 1.01

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Operator-fusion, dual-constraint occupancy & Stream-K probe passed in {elapsed_ms:.1f} ms "
        f"(mHC err<1e-13, waves {occ_48k.num_waves}->{occ_24k.num_waves}, "
        f"Stream-K 108/104={sk_cliff.speedup_ratio:.2f}x)"
    )


if __name__ == "__main__":
    run_falsification_probe()
