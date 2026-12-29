# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `chunked_wy_delta.py`."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
from chunked_wy_delta import (
    asymmetric_wy_verify_and_compact_commit,
    chunked_wy_gated_delta_forward,
    compare_decoupled_vs_monolithic_wy6_fusion,
    division_free_mod3_row_count,
    evaluate_occupancy_and_l2_spill_working_set,
    ozaki_bf16_split,
    plan_hybrid_checkpoint_stride,
    sequential_gated_delta_reference,
    speculative_wy_verify_and_rollback,
)


def run_falsification_probe() -> None:
    """Verify chunked WY, asymmetric 3-term Ozaki+IEEE vs 2-term cliff, occupancy, and L2 spill."""
    started = time.perf_counter()
    rng = np.random.default_rng(512)

    # 1) Chunkwise WY parity and O(1) ring-slot rollback
    seq_len, d_k, d_v = 77, 32, 32
    q = rng.standard_normal((seq_len, d_k))
    raw_k = rng.standard_normal((seq_len, d_k))
    k = raw_k / np.linalg.norm(raw_k, axis=1, keepdims=True)
    v = rng.standard_normal((seq_len, d_v))
    beta = rng.uniform(0.1, 1.6, size=seq_len)
    log_decay = rng.uniform(-0.15, -0.005, size=seq_len)
    s0 = rng.standard_normal((d_k, d_v)) * 0.3

    ref_out, ref_s = sequential_gated_delta_reference(q, k, v, beta, log_decay, init_state=s0)
    wy_out, wy_s = chunked_wy_gated_delta_forward(
        q, k, v, beta, log_decay, chunk_size=16, init_state=s0
    )
    assert np.allclose(ref_out, wy_out, atol=1e-11)
    assert np.allclose(ref_s, wy_s, atol=1e-11)

    ver_out, rolled_back_s, ring_slots = speculative_wy_verify_and_rollback(
        s0, q[:6], k[:6], v[:6], beta[:6], log_decay[:6], accepted_draft_count=2
    )
    assert np.allclose(ver_out, ref_out[:6], atol=1e-11)
    assert np.allclose(rolled_back_s, ring_slots[2], atol=1e-12)

    # 2) Asymmetric 3-term BF16 Ozaki H_0@P + IEEE FP32 Z@T vs 2-term BF16 truncation cliff
    beta_nonuniform = np.array([0.12, 1.58, 0.27, 1.44, 0.19, 1.63], dtype=np.float64)
    h0_bf16 = ozaki_bf16_split(s0.T.astype(np.float32) * 18.0, num_terms=1)[0]
    ref6_out, _ = sequential_gated_delta_reference(
        q[:6], k[:6], v[:6], beta_nonuniform, log_decay[:6], init_state=h0_bf16.T
    )
    _, ref4_s = sequential_gated_delta_reference(
        q[:4], k[:4], v[:4], beta_nonuniform[:4], log_decay[:4], init_state=h0_bf16.T
    )
    asym3_out, asym3_h, compact_bytes = asymmetric_wy_verify_and_compact_commit(
        h0_bf16,
        q[:6],
        k[:6],
        v[:6],
        beta_nonuniform,
        log_decay[:6],
        accepted_draft_count=3,
        ozaki_terms=3,
    )
    trunc1_out, _, _ = asymmetric_wy_verify_and_compact_commit(
        h0_bf16,
        q[:6],
        k[:6],
        v[:6],
        beta_nonuniform,
        log_decay[:6],
        accepted_draft_count=3,
        ozaki_terms=1,
        split_narrow_zt_to_bf16=True,
    )
    trunc2_out, _, _ = asymmetric_wy_verify_and_compact_commit(
        h0_bf16,
        q[:6],
        k[:6],
        v[:6],
        beta_nonuniform,
        log_decay[:6],
        accepted_draft_count=3,
        ozaki_terms=2,
        split_narrow_zt_to_bf16=True,
    )
    err_asym3 = float(np.max(np.abs(asym3_out - ref6_out)))
    err_trunc2 = float(np.max(np.abs(trunc2_out - ref6_out)))
    err_trunc1 = float(np.max(np.abs(trunc1_out - ref6_out)))
    err_h_commit = float(np.max(np.abs(asym3_h - ref4_s.T)))
    assert err_asym3 < 5e-5
    assert err_trunc2 > err_asym3 * 25.0
    assert err_trunc1 > 1e-2
    assert err_h_commit < 1e-5
    full_snapshots_bytes = 6 * d_v * d_k * 4
    assert compact_bytes < full_snapshots_bytes // 4

    # Directly execute the Section 4 embedded snippet from the companion Markdown card on non-uniform beta_t
    card_path = Path(__file__).resolve().parent.parent / (
        "chunked-linear-attention-and-hybrid-prefix-checkpoints.md"
    )
    py_blocks = re.findall(
        r"```python\n(.*?)```", card_path.read_text(encoding="utf-8"), flags=re.S
    )
    assert py_blocks, "Missing embedded Python code block in Section 4."
    md_ns: dict[str, object] = {}
    exec(py_blocks[0], md_ns)
    md_verify_fn = md_ns["asymmetric_wy_verify_and_compact_commit"]
    assert callable(md_verify_fn)
    for accepted in range(6):
        _, ref_step_s = sequential_gated_delta_reference(
            q[: accepted + 1],
            k[: accepted + 1],
            v[: accepted + 1],
            beta_nonuniform[: accepted + 1],
            log_decay[: accepted + 1],
            init_state=h0_bf16.T,
        )
        md_out, md_h_commit = md_verify_fn(
            h0_bf16,
            q[:6].astype(np.float32),
            k[:6].astype(np.float32),
            v[:6].astype(np.float32),
            beta_nonuniform.astype(np.float32),
            log_decay[:6].astype(np.float32),
            accepted_draft_count=accepted,
            ozaki_terms=3,
        )
        assert float(np.max(np.abs(md_out - ref6_out))) < 5e-5
        assert float(np.max(np.abs(md_h_commit - ref_step_s.T))) < 1e-5

    # 3) Division-free `W_conv - 1 == 3` row count identity
    for rows in (0, 128, 2048, 6144, 18432):
        assert division_free_mod3_row_count(rows * 3) == rows

    # 4) Occupancy & active-slot L2 spill counterexamples:
    # (a) 103 VGPRs @ 256 threads (shared-memory preload) -> 2 CTAs/CU (208 CTAs), whereas
    #     153 VGPRs (register-resident k/d) or 240 VGPRs (0-ULP 4-warp fused WY6) -> 1 CTA/CU (104 CTAs)
    occ_commit = evaluate_occupancy_and_l2_spill_working_set(
        threads_per_cta=256,
        vgprs_per_thread=103,
        spill_bytes_per_thread=0,
        shared_mem_bytes_per_cta=6144,
    )
    occ_reg_cliff = evaluate_occupancy_and_l2_spill_working_set(
        threads_per_cta=256,
        vgprs_per_thread=153,
        spill_bytes_per_thread=0,
        shared_mem_bytes_per_cta=3072,
    )
    occ_fused_bad = evaluate_occupancy_and_l2_spill_working_set(
        threads_per_cta=256,
        vgprs_per_thread=240,
        spill_bytes_per_thread=0,
        shared_mem_bytes_per_cta=17408,
    )
    assert occ_commit.resident_ctas_per_cu == 2 and occ_commit.concurrent_ctas_chipwide == 208
    assert occ_reg_cliff.resident_ctas_per_cu == 1 and occ_reg_cliff.concurrent_ctas_chipwide == 104
    assert occ_fused_bad.resident_ctas_per_cu == 1 and occ_fused_bad.concurrent_ctas_chipwide == 104
    assert occ_commit.stage1_split_v_threshold == 384

    fusion_cmp = compare_decoupled_vs_monolithic_wy6_fusion()
    assert fusion_cmp.decoupled_stage1_blocks_per_wave == 416
    assert fusion_cmp.monolithic_blocks_per_wave == 104
    assert fusion_cmp.barrier_inflation_ratio > 5.8
    assert fusion_cmp.decoupled_wins_occupancy

    # (b) Prefill 268 B/thread spill @ 1 CTA/CU fits inside 8 MiB L2 (6.80 MiB active working set)
    occ_prefill_spill = evaluate_occupancy_and_l2_spill_working_set(
        threads_per_cta=256, vgprs_per_thread=200, spill_bytes_per_thread=268
    )
    assert occ_prefill_spill.fits_in_l2_cache
    assert occ_prefill_spill.active_spill_bytes < 8 * 1024 * 1024

    # 5) Prefix checkpoint stride planner
    stride_plan = plan_hybrid_checkpoint_stride(
        conv_tokens=8192,
        active_cached_sessions=8,
        snapshot_mib=7.0,
        hbm_budget_gib=2.0,
        chunk_replay_ms_per_token=0.015,
    )
    assert stride_plan.total_hbm_gib <= 2.0 and stride_plan.ttft_speedup_over_no_cache > 20.0

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 2000.0
    print(
        f"Chunked-WY, asymmetric Ozaki+IEEE verify & compact-commit probe passed in {elapsed_ms:.1f} ms "
        f"(3-term+IEEE err={err_asym3:.2e} vs 2-term={err_trunc2:.2e}, "
        f"208 vs 104 CTAs, L2 spill={occ_prefill_spill.active_spill_bytes / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    run_falsification_probe()
