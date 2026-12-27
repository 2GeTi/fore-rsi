# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `pooled_mla_and_slot_guards.py`."""

from __future__ import annotations

import time

import numpy as np
from pooled_mla_and_slot_guards import (
    SafePagedKVPool,
    binary_search_valid_kpool_prefix,
    build_kpool_sparse_index_row,
    group_speculative_verify_queries,
    plan_static_flashmla_sched_meta,
    resolve_paged_kv_token_stride,
    shrink_post_kv_draft_activations,
)


def run_falsification_probe() -> None:
    """Verify s_q isolation, 1-layer shrink, KPool 75% sentinel law, N_CU splits, & slot-0 guard."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # 1) Counterexample: bs=6 1-token draft step vs bs=6 s_q=6 target_verify query grouping:
    draft_bs6_q = rng.normal(0.0, 1.0, size=(6, 1, 8, 16))
    buggy_q, buggy_rows = group_speculative_verify_queries(
        draft_bs6_q,
        batch_size=6,
        sq_steps=6,
        forward_mode="draft_extend",
        allow_naive_divisibility_bug=True,
    )
    assert buggy_rows == 1 and buggy_q.shape == (1, 6, 8, 16)

    safe_draft_q, safe_draft_rows = group_speculative_verify_queries(
        draft_bs6_q,
        batch_size=6,
        sq_steps=6,
        forward_mode="draft_extend",
    )
    assert safe_draft_rows == 6 and safe_draft_q.shape == (6, 1, 8, 16)

    verify_bs6_q = rng.normal(0.0, 1.0, size=(36, 1, 8, 16))
    grouped_verify_q, verify_rows = group_speculative_verify_queries(
        verify_bs6_q,
        batch_size=6,
        sq_steps=6,
        forward_mode="target_verify",
    )
    assert verify_rows == 6 and grouped_verify_q.shape == (6, 6, 8, 16)

    # 2) 1-layer MTP post-KV activation shrink (36 -> 6 rows) + multi-layer rejection guard:
    draft_hidden = np.arange(36 * 12, dtype=np.float64).reshape(36, 12)
    last_offsets = np.array([2, 0, 5, 3, 1, 4], dtype=np.int64)
    shrunk = shrink_post_kv_draft_activations(
        draft_hidden,
        last_offsets,
        batch_size=6,
        sq_steps=6,
        num_draft_layers=1,
    )
    assert shrunk.shape == (6, 12)
    assert np.array_equal(shrunk[2], draft_hidden[2 * 6 + 5])

    multi_layer_rejected = False
    try:
        shrink_post_kv_draft_activations(
            draft_hidden,
            last_offsets,
            batch_size=6,
            sq_steps=6,
            num_draft_layers=2,
        )
    except ValueError:
        multi_layer_rejected = True
    assert multi_layer_rejected

    # 3) KPool 2051 trailing -1 sentinel theorem: exactly 75% of lengths L in [2052, 2308) carry
    # trailing -1 sentinels (including L=3072), and binary search locates valid count in <= 12 steps:
    has_trailing_minus_one = 0
    span_lengths = range(2052, 2308)
    for seq_l in span_lengths:
        row = build_kpool_sparse_index_row(seq_l, sparse_token_budget=2048, kpool_factor=4)
        assert row.shape == (2051,)
        expected_valid = int(np.sum(row >= 0))
        if expected_valid < 2051:
            has_trailing_minus_one += 1
        found_valid, steps = binary_search_valid_kpool_prefix(row)
        assert found_valid == expected_valid
        assert steps <= 12
    assert has_trailing_minus_one == int(0.75 * len(span_lengths))
    row_3072 = build_kpool_sparse_index_row(3072)
    assert row_3072[-1] == -1

    # 4) N_CU-parameterized static FlashMLASchedMeta: preserves b_q=1 multi-split, switches to
    # NoSplit at b_q=12 (104 CUs) vs b_q=16 (132 CUs), and exposes dummy seq_len=1 truncation:
    sched_bq1 = plan_static_flashmla_sched_meta(
        1, sq_group=6, num_q_heads=64, num_compute_units=104
    )
    sched_bq12_104 = plan_static_flashmla_sched_meta(
        12, sq_group=6, num_q_heads=64, num_compute_units=104
    )
    sched_bq12_132 = plan_static_flashmla_sched_meta(
        12, sq_group=6, num_q_heads=64, num_compute_units=132
    )
    sched_bq16_132 = plan_static_flashmla_sched_meta(
        16, sq_group=6, num_q_heads=64, num_compute_units=132
    )
    sched_dummy1 = plan_static_flashmla_sched_meta(12, buggy_dummy_seq_len_one_capture=True)
    assert not sched_bq1.use_nosplit and sched_bq1.num_kv_splits_per_query >= 8
    assert sched_bq12_104.use_nosplit
    assert not sched_bq12_132.use_nosplit
    assert sched_bq16_132.use_nosplit
    assert (
        sched_dummy1.max_supported_seq_len == 64 and sched_bq12_104.max_supported_seq_len == 65536
    )

    # 5) 4D paged KV stride resolution: dim-0 stride is 64x too large; view(-1, D) gives exact D:
    paged_4d = np.zeros((16, 64, 1, 576), dtype=np.uint8)
    buggy_stride = resolve_paged_kv_token_stride(paged_4d, use_buggy_dim0_stride=True)
    exact_stride = resolve_paged_kv_token_stride(paged_4d)
    assert buggy_stride == 64 * 576
    assert exact_stride == 576

    # 6) Dual-entry physical slot-0 NaN guard under clamped `max(-1, 0) -> 0` hardware gather:
    live_locs = np.array([5, 6, 7, 0], dtype=np.int64)
    live_vals = np.array(
        [[1.0, 0.5, -0.5, 2.0], [0.2, -0.4, 1.1, 0.8], [-0.7, 1.3, 0.4, -0.2], [np.nan] * 4],
        dtype=np.float64,
    )
    query_vec = np.array([0.6, -0.3, 0.8, 0.5], dtype=np.float64)
    sparse_idx = np.array([5, 6, 7, -1, -1], dtype=np.int64)

    unguarded_pool = SafePagedKVPool(4, 4, 4, protect_slot_zero=False)
    unguarded_pool.set_kv_buffer_unquantized(live_locs, live_vals)
    corrupted_out = unguarded_pool.gather_clamped_masked_attention(query_vec, sparse_idx)
    assert np.all(np.isnan(corrupted_out))

    guarded_pool = SafePagedKVPool(4, 4, 4, protect_slot_zero=True)
    guarded_pool.fused_quantized_scatter(live_locs, live_vals)
    guarded_pool.set_kv_buffer_unquantized(live_locs, live_vals)
    clean_out = guarded_pool.gather_clamped_masked_attention(query_vec, sparse_idx)
    assert np.all(np.isfinite(clean_out))
    assert np.all(guarded_pool.buffer[0] == 0.0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Pooled-MLA, s_q-grouping & slot-0 probe passed in {elapsed_ms:.1f} ms "
        f"(KPool -1 sentinel ratio={has_trailing_minus_one}/{len(span_lengths)} [75.0%], "
        f"stride {buggy_stride}->576, slot-0 NaN blocked)"
    )


if __name__ == "__main__":
    run_falsification_probe()
