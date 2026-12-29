# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Speculative s_q query grouping, KPool 2051 sentinel schedules, N_CU splits, and slot-0 guards.

Safety & acceleration pipeline:
    group_speculative_verify_queries --> reshapes (B*s_q, 1, H_q, D) -> (B, s_q, H_q, D) ONLY in
                                         target_verify (blocks bs==s_q 1-token draft cross-bleed)
    shrink_post_kv_draft_activations --> slices s_q*B -> B after KV write iff num_draft_layers == 1
    build_kpool_sparse_index_row     --> proves 75% of L_seq > 2051 retain trailing -1 sentinels
    binary_search_valid_kpool_prefix --> O(log K_idx) 11-step boundary search for in-CTA schedule
    plan_static_flashmla_sched_meta  --> N_CU-gated NoSplit preserving b_q=1 tail splits
    resolve_paged_kv_token_stride    --> 4D [pages, page_size, 1, D] -> view(-1, D).stride(0) == D
    SafePagedKVPool                  --> boot-zeros slot 0 & blocks loc <= 0 across BOTH write paths
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "FlashMlaStaticSchedule",
    "SafePagedKVPool",
    "binary_search_valid_kpool_prefix",
    "build_kpool_sparse_index_row",
    "group_speculative_verify_queries",
    "plan_static_flashmla_sched_meta",
    "resolve_paged_kv_token_stride",
    "shrink_post_kv_draft_activations",
]


@dataclass(frozen=True, slots=True)
class FlashMlaStaticSchedule:
    """Length-decoupled static split schedule parameterized by device compute-unit saturation."""

    batch_queries: int
    head_blocks_per_query: int
    total_query_blocks: int
    cu_saturation_gate: int
    use_nosplit: bool
    num_kv_splits_per_query: int
    max_supported_seq_len: int


def group_speculative_verify_queries(
    queries: np.ndarray,
    *,
    batch_size: int,
    sq_steps: int,
    forward_mode: str,
    allow_naive_divisibility_bug: bool = False,
) -> tuple[np.ndarray, int]:
    """Group `(B * s_q, 1, H_q, D)` queries into `(B, s_q, H_q, D)` strictly in `target_verify`.

    Returns `(reshaped_queries, effective_batch_rows)` where `effective_batch_rows` must match the
    number of distinct request page-table rows (`batch_size`). When `allow_naive_divisibility_bug`
    is True, mimics the broken `total_rows % s_q == 0` heuristic that collapses `B = s_q` 1-token
    `draft` requests into 1 row and aliases requests 1..B-1 onto request 0's KV page table.
    """
    if queries.ndim != 4 or queries.shape[1] != 1:
        raise ValueError("Expected ungrouped query tensor of shape [total_rows, 1, H_q, D].")
    total_rows, _, h_q, d_head = queries.shape

    if allow_naive_divisibility_bug:
        should_group = sq_steps > 1 and (total_rows % sq_steps == 0)
    else:
        should_group = (
            forward_mode == "target_verify" and sq_steps > 1 and total_rows == batch_size * sq_steps
        )

    if should_group:
        grouped_b = total_rows // sq_steps
        return queries.reshape(grouped_b, sq_steps, h_q, d_head), grouped_b
    return queries, total_rows


def shrink_post_kv_draft_activations(
    hidden_states: np.ndarray,
    accepted_last_offsets: np.ndarray,
    *,
    batch_size: int,
    sq_steps: int,
    num_draft_layers: int,
) -> np.ndarray:
    """Slice `s_q * B` draft hidden states down to `B` post-KV rows iff `num_draft_layers == 1`."""
    if num_draft_layers != 1:
        raise ValueError(
            f"Post-KV s_q*B -> B early activation shrink requires num_draft_layers == 1 "
            f"(got {num_draft_layers}); multi-layer drafters need all s_q positions in layer 2."
        )
    if hidden_states.shape[0] != batch_size * sq_steps:
        raise ValueError("hidden_states row count must equal batch_size * sq_steps.")
    if accepted_last_offsets.shape != (batch_size,):
        raise ValueError("accepted_last_offsets must have shape [batch_size].")
    if np.any((accepted_last_offsets < 0) | (accepted_last_offsets >= sq_steps)):
        raise ValueError("accepted_last_offsets out of [0, sq_steps) bounds.")
    gather_rows = np.arange(batch_size, dtype=np.int64) * sq_steps + accepted_last_offsets
    return hidden_states[gather_rows]


def build_kpool_sparse_index_row(
    seq_len: int,
    *,
    sparse_token_budget: int = 2048,
    kpool_factor: int = 4,
) -> np.ndarray:
    """Construct a monotonic `[K_idx = 2051]` expanded sparse-MLA index row for causal `seq_len`.

    When `seq_len > sparse_token_budget`, selects `sparse_token_budget // kpool_factor` historical
    pooled blocks plus the active causal tail block `(seq_len - 1) // kpool_factor` (capped to
    `K_idx = sparse_token_budget + kpool_factor - 1`), emitting `-1` for future positions `>= seq_len`
    inside the partial tail block so `seq_len % 4 != 3` (75% of lengths) retain trailing `-1`s.
    """
    if kpool_factor <= 1:
        raise ValueError("kpool_factor must be >= 2 for pooled sparse-MLA indexing.")
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1.")

    k_idx = sparse_token_budget + kpool_factor - 1
    total_blocks = math.ceil(float(seq_len) / float(kpool_factor))
    max_blocks_needed = (sparse_token_budget // kpool_factor) + 1
    start_block = max(0, total_blocks - max_blocks_needed)

    valid_tokens: list[int] = []
    for blk in range(start_block, total_blocks):
        base_tok = blk * kpool_factor
        for offset in range(kpool_factor):
            tok = base_tok + offset
            if tok < seq_len:
                valid_tokens.append(tok)

    # Retain `sparse_token_budget` historical tokens from 512 pooled blocks plus `(seq_len % kpool_factor)`
    # straddling tail tokens in the 2051-wide buffer, so `seq_len % 4 != 3` (75% of lengths, including 3072)
    # retain 1..3 trailing `-1` sentinels:
    tail_straddle = seq_len % kpool_factor
    if seq_len > sparse_token_budget:
        keep_count = min(k_idx, sparse_token_budget + tail_straddle)
        kept = valid_tokens[-keep_count:]
    else:
        kept = valid_tokens[:k_idx]

    out = np.full(k_idx, -1, dtype=np.int32)
    out[: len(kept)] = np.asarray(kept, dtype=np.int32)
    return out


def binary_search_valid_kpool_prefix(index_row: np.ndarray) -> tuple[int, int]:
    """Return `(valid_token_count, search_steps)` on a monotonic `[K_idx]` row with `-1` tail."""
    lo = 0
    hi = int(index_row.shape[0])
    steps = 0
    while lo < hi:
        steps += 1
        mid = (lo + hi) // 2
        if int(index_row[mid]) >= 0:
            lo = mid + 1
        else:
            hi = mid
    return lo, steps


def plan_static_flashmla_sched_meta(
    batch_queries: int,
    *,
    sq_group: int = 6,
    num_q_heads: int = 64,
    head_tile: int = 64,
    num_compute_units: int = 104,
    max_context_len: int = 65536,
    buggy_dummy_seq_len_one_capture: bool = False,
    buggy_blanket_nosplit: bool = False,
) -> FlashMlaStaticSchedule:
    """Plan length-decoupled static `FlashMLASchedMeta` parameterized by `num_compute_units`."""
    if batch_queries < 1:
        raise ValueError("batch_queries must be >= 1.")
    m_blk = math.ceil(float(sq_group * num_q_heads) / float(head_tile))
    total_q_blocks = batch_queries * m_blk
    cu_gate = math.ceil(0.69 * float(num_compute_units))

    if buggy_dummy_seq_len_one_capture:
        return FlashMlaStaticSchedule(
            batch_queries=batch_queries,
            head_blocks_per_query=m_blk,
            total_query_blocks=total_q_blocks,
            cu_saturation_gate=cu_gate,
            use_nosplit=True,
            num_kv_splits_per_query=1,
            max_supported_seq_len=64,
        )

    use_nosplit = True if buggy_blanket_nosplit else (total_q_blocks >= cu_gate)
    splits = 1 if use_nosplit else max(2, num_compute_units // max(1, total_q_blocks))
    return FlashMlaStaticSchedule(
        batch_queries=batch_queries,
        head_blocks_per_query=m_blk,
        total_query_blocks=total_q_blocks,
        cu_saturation_gate=cu_gate,
        use_nosplit=use_nosplit,
        num_kv_splits_per_query=splits,
        max_supported_seq_len=max_context_len,
    )


def resolve_paged_kv_token_stride(
    paged_kv_buffer: np.ndarray,
    *,
    use_buggy_dim0_stride: bool = False,
) -> int:
    """Return per-token element stride from 4D `[num_pages, page_size, 1, D]` paged KV pool."""
    if paged_kv_buffer.ndim != 4:
        raise ValueError("Expected 4D paged KV tensor [num_pages, page_size, 1, head_dim].")
    item_bytes = paged_kv_buffer.itemsize
    if use_buggy_dim0_stride:
        return int(paged_kv_buffer.strides[0] // item_bytes)

    expected_token_bytes = paged_kv_buffer.strides[2] * paged_kv_buffer.shape[2]
    if paged_kv_buffer.strides[1] != expected_token_bytes:
        raise ValueError("Non-contiguous page_size dimension; cannot flatten token axis safely.")
    flat = paged_kv_buffer.reshape(-1, paged_kv_buffer.shape[-1])
    return int(flat.strides[0] // item_bytes)


class SafePagedKVPool:
    """Paged KV pool enforcing boot-time slot-0 zeroing and dual-entry `loc > 0` write protection."""

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        latent_dim: int,
        *,
        protect_slot_zero: bool = True,
    ) -> None:
        self._protect_slot_zero = protect_slot_zero
        self.buffer = np.full(
            (num_pages * page_size, latent_dim),
            np.nan,
            dtype=np.float64,
        )
        if self._protect_slot_zero:
            self.buffer[0, :] = 0.0

    def fused_quantized_scatter(self, loc: np.ndarray, latent_kv: np.ndarray) -> None:
        """Primary fused kernel scatter entry point (guards `loc > 0`)."""
        mask = (loc > 0) if self._protect_slot_zero else (loc >= 0)
        if np.any(mask):
            self.buffer[loc[mask]] = latent_kv[mask]

    def set_kv_buffer_unquantized(self, loc: np.ndarray, latent_kv: np.ndarray) -> None:
        """Fallback Python/warmup `set_kv_buffer` entry point (MUST ALSO guard `loc > 0`)."""
        mask = (loc > 0) if self._protect_slot_zero else (loc >= 0)
        if np.any(mask):
            self.buffer[loc[mask]] = latent_kv[mask]

    def gather_clamped_masked_attention(
        self,
        query: np.ndarray,
        sparse_indices: np.ndarray,
    ) -> np.ndarray:
        """Simulate hardware clamped gather `max(idx, 0)` followed by `-inf` softmax masking."""
        clamped_slots = np.maximum(sparse_indices, 0)
        gathered_kv = self.buffer[clamped_slots]
        raw_scores = gathered_kv @ query
        masked_scores = np.where(sparse_indices >= 0, raw_scores, -np.inf)
        max_s = float(np.max(masked_scores))
        probs = np.where(sparse_indices >= 0, np.exp(masked_scores - max_s), 0.0)
        probs /= float(np.sum(probs))
        # Hardware vector FMA multiplies `probs[:, None] * gathered_kv` across all lanes,
        # triggering IEEE-754 `0.0 * NaN == NaN` if slot 0 holds NaN!
        return np.sum(probs[:, None] * gathered_kv, axis=0)
