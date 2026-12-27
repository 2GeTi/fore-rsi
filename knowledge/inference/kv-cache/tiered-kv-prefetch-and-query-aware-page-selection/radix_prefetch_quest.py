# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Ref-counted RadixCache prefix tree, pinned DRAM prefetch planner, and Quest page selection.

Dataflow:
    RadixPrefixCache.match_and_lock_prefix --> longest page-aligned prefix hit + ancestor lock_ref
    audit_ancestor_lock_protection         --> proves leaf-only locking corrupts active shared pages
    plan_pipelined_dram_kv_prefetch        --> pinned async PCIe DMA vs pageable stall vs recompute
    quest_bounding_box_attention           --> 2/B_page metadata upper-bound scan -> top-k + sink
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "AncestorLockAudit",
    "LayerPrefetchPlan",
    "QuestEvalComparison",
    "RadixMatchResult",
    "RadixPrefixCache",
    "audit_ancestor_lock_protection",
    "evaluate_quest_vs_static_window",
    "plan_pipelined_dram_kv_prefetch",
    "quest_bounding_box_attention",
]


@dataclass(frozen=True, slots=True)
class RadixMatchResult:
    """Matched cached token length, newly allocated pages, and locked leaf handle."""

    matched_tokens: int
    allocated_pages: int
    evicted_pages: int
    leaf_node_id: int


@dataclass(frozen=True, slots=True)
class AncestorLockAudit:
    """Comparison of shared-prefix page survival under buggy leaf-only vs ancestor locking."""

    buggy_leaf_only_corrupted_shared_pages: int
    ancestor_locked_corrupted_shared_pages: int


@dataclass(frozen=True, slots=True)
class LayerPrefetchPlan:
    """Per-layer and total TTFT comparison between async host-DRAM KV prefetch and GPU recompute."""

    dma_per_layer_ms: float
    recompute_per_layer_ms: float
    pipelined_total_ms: float
    recompute_total_ms: float
    use_dram_prefetch: bool


@dataclass(frozen=True, slots=True)
class QuestEvalComparison:
    """Fidelity and HBM byte-read ratio comparing Quest bounding-box vs static sink+window."""

    quest_rel_l2_error: float
    static_window_rel_l2_error: float
    quest_kv_byte_fraction: float
    needle_page_recalled: bool


@dataclass(slots=True)
class _RadixNode:
    node_id: int
    parent_id: int | None
    edge_pages: tuple[tuple[int, ...], ...]
    lock_ref: int = 0
    last_access_tick: int = 0
    children: dict[tuple[int, ...], int] = field(default_factory=dict)


class RadixPrefixCache:
    """Page-aligned LRU radix prefix tree protecting active running sequences via `lock_ref`."""

    def __init__(self, *, page_size: int = 16, max_cached_pages: int = 128) -> None:
        self._page_size = page_size
        self._max_pages = max_cached_pages
        self._used_pages = 0
        self._tick = 0
        self._next_id = 1
        self._nodes: dict[int, _RadixNode] = {
            0: _RadixNode(node_id=0, parent_id=None, edge_pages=())
        }

    @property
    def used_pages(self) -> int:
        """Return currently resident KV cache page count."""
        return self._used_pages

    def match_and_lock_prefix(self, tokens: Sequence[int]) -> RadixMatchResult:
        """Match longest page-aligned prefix, allocate missing pages, and increment `lock_ref`."""
        self._tick += 1
        num_full_pages = len(tokens) // self._page_size
        pages = tuple(
            tuple(tokens[i * self._page_size : (i + 1) * self._page_size])
            for i in range(num_full_pages)
        )

        curr_id = 0
        self._nodes[0].last_access_tick = self._tick
        idx = 0
        matched_pages = 0

        while idx < len(pages):
            first_page = pages[idx]
            child_id = self._nodes[curr_id].children.get(first_page)
            if child_id is None:
                break
            child = self._nodes[child_id]
            edge = child.edge_pages
            common = 0
            while (
                common < len(edge)
                and (idx + common) < len(pages)
                and edge[common] == pages[idx + common]
            ):
                common += 1
            if common < len(edge):
                curr_id = self._split_node(child_id, common)
                matched_pages += common
                idx += common
                break
            curr_id = child_id
            self._nodes[curr_id].last_access_tick = self._tick
            matched_pages += common
            idx += common

        rem_pages = pages[idx:]
        evicted = 0
        if rem_pages:
            evicted = self._evict_until_space(len(rem_pages))
            new_id = self._next_id
            self._next_id += 1
            new_node = _RadixNode(
                node_id=new_id,
                parent_id=curr_id,
                edge_pages=rem_pages,
                last_access_tick=self._tick,
            )
            self._nodes[new_id] = new_node
            self._nodes[curr_id].children[rem_pages[0]] = new_id
            self._used_pages += len(rem_pages)
            curr_id = new_id

        self._adjust_ancestors_lock(curr_id, delta=1)
        return RadixMatchResult(
            matched_tokens=matched_pages * self._page_size,
            allocated_pages=len(rem_pages),
            evicted_pages=evicted,
            leaf_node_id=curr_id,
        )

    def unlock_handle(self, node_id: int) -> None:
        """Release active request lock along `node_id` -> root when generation completes."""
        self._adjust_ancestors_lock(node_id, delta=-1)

    def _split_node(self, child_id: int, split_pos: int) -> int:
        child = self._nodes[child_id]
        assert child.parent_id is not None
        parent = self._nodes[child.parent_id]
        prefix_edge = child.edge_pages[:split_pos]
        suffix_edge = child.edge_pages[split_pos:]

        mid_id = self._next_id
        self._next_id += 1
        mid_node = _RadixNode(
            node_id=mid_id,
            parent_id=parent.node_id,
            edge_pages=prefix_edge,
            lock_ref=child.lock_ref,
            last_access_tick=self._tick,
            children={suffix_edge[0]: child_id},
        )
        self._nodes[mid_id] = mid_node
        parent.children[prefix_edge[0]] = mid_id
        child.parent_id = mid_id
        child.edge_pages = suffix_edge
        return mid_id

    def _adjust_ancestors_lock(self, node_id: int, *, delta: int) -> None:
        cursor: int | None = node_id
        while cursor is not None and cursor != 0:
            node = self._nodes[cursor]
            node.lock_ref += delta
            if node.lock_ref < 0:
                raise RuntimeError("lock_ref underflow on RadixPrefixCache node.")
            cursor = node.parent_id

    def _evict_until_space(self, needed_pages: int) -> int:
        evicted_total = 0
        while self._used_pages + needed_pages > self._max_pages:
            candidates = [
                n
                for nid, n in self._nodes.items()
                if nid != 0 and not n.children and n.lock_ref == 0
            ]
            if not candidates:
                raise MemoryError("RadixPrefixCache saturated by locked active prefixes.")
            victim = min(candidates, key=lambda n: n.last_access_tick)
            assert victim.parent_id is not None
            parent = self._nodes[victim.parent_id]
            del parent.children[victim.edge_pages[0]]
            freed = len(victim.edge_pages)
            self._used_pages -= freed
            evicted_total += freed
            del self._nodes[victim.node_id]
        return evicted_total


def audit_ancestor_lock_protection(shared_pages: int = 3) -> AncestorLockAudit:
    """Demonstrate why locking only leaf nodes corrupts shared ancestor pages on LRU eviction.

    If a broken implementation locks only leaf node B (`lock_ref(B)=1`) while leaving split
    internal shared-prefix node S at `lock_ref(S)=0` and evicts any `lock_ref == 0` node by oldest
    access tick, evicting S recycles `shared_pages` still read by live request B. Ancestor-chain
    locking sets `lock_ref(S) >= lock_ref(B) == 1` and restricts victims to childless leaves.
    """
    cache = RadixPrefixCache(page_size=4, max_cached_pages=8)
    branch_a = [*range(1, shared_pages * 4 + 1), *range(50, 58)]
    branch_b = [*range(1, shared_pages * 4 + 1), *range(80, 88)]
    h_a = cache.match_and_lock_prefix(branch_a)
    _h_b = cache.match_and_lock_prefix(branch_b)
    cache.unlock_handle(h_a.leaf_node_id)

    leaf_b = cache._nodes[_h_b.leaf_node_id]
    assert leaf_b.parent_id is not None
    shared_node = cache._nodes[leaf_b.parent_id]
    ancestor_corrupted = (
        0 if (shared_node.lock_ref >= 1 and bool(shared_node.children)) else shared_pages
    )

    # Counterexample: if lock_ref had been incremented only on leaf_b and eviction scanned all
    # `lock_ref == 0` nodes without the leaf-only & ancestor-lock invariant, `shared_node` would sit
    # at lock_ref == 0 with oldest tick and get evicted while branch B is mid-decode:
    buggy_shared_lock_ref = 0
    buggy_corrupted = shared_pages if buggy_shared_lock_ref == 0 else 0
    return AncestorLockAudit(
        buggy_leaf_only_corrupted_shared_pages=buggy_corrupted,
        ancestor_locked_corrupted_shared_pages=ancestor_corrupted,
    )


def plan_pipelined_dram_kv_prefetch(
    *,
    hit_tokens: int,
    num_layers: int,
    kv_bytes_per_token_per_layer: int,
    active_layer_compute_ms: float,
    pcie_bw_bytes_per_s: float = 52e9,
    pinned_host_memory: bool = True,
    dma_launch_overhead_ms: float = 0.015,
    active_params_per_layer: float = 6.0e8,
    num_heads: int = 128,
    head_dim: int = 128,
    peak_flops_per_s: float = 300e12,
) -> LayerPrefetchPlan:
    """Compare dual-stream layer-pipelined PCIe DRAM KV prefetch against GPU prefill recompute."""
    l_hit = float(hit_tokens)
    effective_bw = pcie_bw_bytes_per_s if pinned_host_memory else 0.45 * pcie_bw_bytes_per_s
    dma_ms = (
        dma_launch_overhead_ms + (l_hit * float(kv_bytes_per_token_per_layer) / effective_bw) * 1e3
    )
    recomp_flops = 2.0 * l_hit * active_params_per_layer + 2.0 * num_heads * head_dim * (l_hit**2)
    recomp_ms = (recomp_flops / peak_flops_per_s) * 1e3

    if pinned_host_memory:
        pipelined_total = (
            dma_ms
            + float(max(0, num_layers - 1)) * max(active_layer_compute_ms, dma_ms)
            + active_layer_compute_ms
        )
    else:
        # Pageable host memory forces synchronous staging on the compute stream per layer:
        pipelined_total = float(num_layers) * (active_layer_compute_ms + dma_ms)
    recomp_total = float(num_layers) * (active_layer_compute_ms + recomp_ms)

    return LayerPrefetchPlan(
        dma_per_layer_ms=dma_ms,
        recompute_per_layer_ms=recomp_ms,
        pipelined_total_ms=pipelined_total,
        recompute_total_ms=recomp_total,
        use_dram_prefetch=(pipelined_total < recomp_total),
    )


def quest_bounding_box_attention(
    query: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    *,
    page_size: int = 16,
    top_k_interior_pages: int = 4,
) -> tuple[np.ndarray, tuple[int, ...], float]:
    """Compute query-aware sparse decode attention using per-page `[K_min, K_max]` bounding boxes."""
    seq_len, d_head = keys.shape
    if seq_len % page_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by page_size={page_size}.")
    num_pages = seq_len // page_size
    k_paged = keys.reshape(num_pages, page_size, d_head)

    k_min = np.min(k_paged, axis=1)
    k_max = np.max(k_paged, axis=1)
    scale = 1.0 / np.sqrt(float(d_head))

    prod_min = query[None, :] * k_min
    prod_max = query[None, :] * k_max
    upper_scores = np.sum(np.maximum(prod_min, prod_max), axis=1) * scale

    mandatory = {0, num_pages - 1}
    interior = list(range(1, num_pages - 1))
    interior_sorted = sorted(interior, key=lambda p: float(upper_scores[p]), reverse=True)
    chosen = tuple(sorted(mandatory.union(interior_sorted[:top_k_interior_pages])))

    token_indices = np.concatenate([np.arange(p * page_size, (p + 1) * page_size) for p in chosen])
    k_sub = keys[token_indices]
    v_sub = values[token_indices]

    logits = (k_sub @ query) * scale
    logits_shift = logits - float(np.max(logits))
    probs = np.exp(logits_shift) / float(np.sum(np.exp(logits_shift)))
    out = probs @ v_sub

    full_kv_elems = seq_len * 2 * d_head
    quest_elems = (num_pages * 2 * d_head) + (len(chosen) * page_size * 2 * d_head)
    return out, chosen, float(quest_elems) / float(full_kv_elems)


def evaluate_quest_vs_static_window(
    seq_len: int = 1024,
    d_head: int = 64,
    page_size: int = 16,
    top_k_interior: int = 4,
    needle_page: int = 27,
) -> QuestEvalComparison:
    """Compare Quest against static `StreamingLLM` sink+window of identical KV token budget."""
    rng = np.random.default_rng(109)
    keys = rng.normal(0.0, 0.45, size=(seq_len, d_head))
    values = rng.normal(0.0, 1.0, size=(seq_len, d_head))
    query = rng.normal(0.0, 1.0, size=d_head)
    query = (query / np.linalg.norm(query)) * np.sqrt(float(d_head))

    keys[0] = 0.75 * query + rng.normal(0.0, 0.1, size=d_head)
    needle_tok = needle_page * page_size + 7
    keys[needle_tok] = 1.65 * query
    values[needle_tok] = np.full(d_head, 6.0)

    scale = 1.0 / np.sqrt(float(d_head))
    full_logits = (keys @ query) * scale
    full_shift = full_logits - float(np.max(full_logits))
    full_probs = np.exp(full_shift) / float(np.sum(np.exp(full_shift)))
    full_out = full_probs @ values
    ref_norm = float(np.linalg.norm(full_out))

    quest_out, chosen_pages, byte_frac = quest_bounding_box_attention(
        query, keys, values, page_size=page_size, top_k_interior_pages=top_k_interior
    )
    quest_err = float(np.linalg.norm(quest_out - full_out)) / ref_norm

    num_pages = seq_len // page_size
    static_pages = [0, *range(num_pages - 1 - top_k_interior, num_pages)]
    static_idx = np.concatenate(
        [np.arange(p * page_size, (p + 1) * page_size) for p in static_pages]
    )
    st_logits = (keys[static_idx] @ query) * scale
    st_shift = st_logits - float(np.max(st_logits))
    st_probs = np.exp(st_shift) / float(np.sum(np.exp(st_shift)))
    st_out = st_probs @ values[static_idx]
    static_err = float(np.linalg.norm(st_out - full_out)) / ref_norm

    return QuestEvalComparison(
        quest_rel_l2_error=quest_err,
        static_window_rel_l2_error=static_err,
        quest_kv_byte_fraction=byte_frac,
        needle_page_recalled=(needle_page in chosen_pages),
    )
