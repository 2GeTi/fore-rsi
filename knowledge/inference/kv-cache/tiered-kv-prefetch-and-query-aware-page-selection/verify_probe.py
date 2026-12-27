# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `radix_prefetch_quest.py`."""

from __future__ import annotations

import time

from radix_prefetch_quest import (
    RadixPrefixCache,
    audit_ancestor_lock_protection,
    evaluate_quest_vs_static_window,
    plan_pipelined_dram_kv_prefetch,
)


def run_falsification_probe() -> None:
    """Verify ancestor-locked RadixCache eviction, pinned DRAM prefetch, and Quest recall."""
    t0 = time.perf_counter()

    cache = RadixPrefixCache(page_size=4, max_cached_pages=8)
    sys_and_turn1 = list(range(1, 21))
    r1 = cache.match_and_lock_prefix(sys_and_turn1)
    assert r1.matched_tokens == 0
    assert r1.allocated_pages == 5

    branch_b = [*range(1, 13), *range(101, 109)]
    r2 = cache.match_and_lock_prefix(branch_b)
    assert r2.matched_tokens == 12
    assert r2.allocated_pages == 2
    assert cache.used_pages == 7

    cache.unlock_handle(r1.leaf_node_id)
    fresh = list(range(201, 213))
    r3 = cache.match_and_lock_prefix(fresh)
    assert r3.evicted_pages == 2
    assert cache.used_pages == 8

    r2_recheck = cache.match_and_lock_prefix(branch_b)
    assert r2_recheck.matched_tokens == 20

    # Counterexample 1: leaf-only locking corrupts shared ancestor pages vs ancestor propagation:
    lock_audit = audit_ancestor_lock_protection(shared_pages=3)
    assert lock_audit.buggy_leaf_only_corrupted_shared_pages == 3
    assert lock_audit.ancestor_locked_corrupted_shared_pages == 0

    # Pinned DRAM KV prefetch: MLA compressed KV (1152 B/tok/layer) over PCIe Gen5 hides cleanly:
    mla_prefetch = plan_pipelined_dram_kv_prefetch(
        hit_tokens=16384,
        num_layers=60,
        kv_bytes_per_token_per_layer=1152,
        active_layer_compute_ms=0.55,
        pcie_bw_bytes_per_s=52e9,
        pinned_host_memory=True,
    )
    assert mla_prefetch.use_dram_prefetch
    assert mla_prefetch.pipelined_total_ms < 0.25 * mla_prefetch.recompute_total_ms

    # Counterexample 2: pageable host memory (`pinned_host_memory=False`) stalls overlap by >2x:
    mla_pageable = plan_pipelined_dram_kv_prefetch(
        hit_tokens=16384,
        num_layers=60,
        kv_bytes_per_token_per_layer=1152,
        active_layer_compute_ms=0.55,
        pcie_bw_bytes_per_s=52e9,
        pinned_host_memory=False,
    )
    assert mla_pageable.pipelined_total_ms > 2.0 * mla_prefetch.pipelined_total_ms

    # Counterexample 3: uncompressed MHA KV (65536 B/tok/layer) over slow PCIe Gen3 (8 GB/s)
    # on a short 1024-token prefix takes much longer to DMA than recomputing on Tensor Cores:
    slow_pcie_mha = plan_pipelined_dram_kv_prefetch(
        hit_tokens=1024,
        num_layers=60,
        kv_bytes_per_token_per_layer=65536,
        active_layer_compute_ms=0.30,
        pcie_bw_bytes_per_s=8e9,
    )
    assert not slow_pcie_mha.use_dram_prefetch

    comp = evaluate_quest_vs_static_window(
        seq_len=1024, d_head=64, page_size=16, top_k_interior=4, needle_page=27
    )
    assert comp.needle_page_recalled
    assert comp.quest_kv_byte_fraction < 0.16
    assert comp.quest_rel_l2_error < 0.03
    assert comp.static_window_rel_l2_error > 0.85

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"RadixCache, DRAM-prefetch & Quest probe passed in {elapsed_ms:.1f} ms "
        f"(MLA pinned speedup={mla_prefetch.recompute_total_ms / mla_prefetch.pipelined_total_ms:.1f}x, "
        f"Quest err={comp.quest_rel_l2_error:.4f} vs static {comp.static_window_rel_l2_error:.3f})"
    )


if __name__ == "__main__":
    run_falsification_probe()
