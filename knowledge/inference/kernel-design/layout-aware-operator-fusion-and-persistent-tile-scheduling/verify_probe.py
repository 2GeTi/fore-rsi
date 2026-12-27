# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `fusion_and_stream_k.py`."""

from __future__ import annotations

import time

import numpy as np
from fusion_and_stream_k import (
    fused_residual_rmsnorm_int8,
    plan_and_verify_stream_k_gemm,
    tiled_online_softmax_attention,
)


def run_falsification_probe() -> None:
    """Verify single-pass online softmax, fused HBM byte savings, and Stream-K wave cliff removal."""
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

    a_med = rng.normal(0.0, 0.5, size=(288, 1024))
    b_med = rng.normal(0.0, 0.5, size=(1024, 384))
    sk_cliff = plan_and_verify_stream_k_gemm(
        a_med, b_med, tile_m=32, tile_n=32, tile_k=32, num_cus=104, fixup_cost_iters=0.6
    )
    assert sk_cliff.num_tiles == 108
    assert sk_cliff.max_abs_gemm_diff < 1e-11
    assert sk_cliff.speedup_ratio > 1.75

    a_exact = rng.normal(0.0, 0.5, size=(416, 64))
    b_exact = rng.normal(0.0, 0.5, size=(64, 512))
    sk_aligned = plan_and_verify_stream_k_gemm(
        a_exact, b_exact, tile_m=32, tile_n=32, tile_k=32, num_cus=104, fixup_cost_iters=0.6
    )
    assert sk_aligned.num_tiles == 208
    assert sk_aligned.speedup_ratio <= 1.01

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Operator-fusion & Stream-K probe passed in {elapsed_ms:.1f} ms "
        f"(online_softmax err<1e-12, fused_bytes_ratio={byte_ratio:.3f}, "
        f"Stream-K 108/104 speedup={sk_cliff.speedup_ratio:.2f}x)"
    )


if __name__ == "__main__":
    run_falsification_probe()
