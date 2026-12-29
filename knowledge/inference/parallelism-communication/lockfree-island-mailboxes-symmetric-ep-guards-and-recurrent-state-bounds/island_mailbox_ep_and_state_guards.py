# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-island 3-fence P2P mailboxes, symmetric RDMA EP guards, and recurrent state bounds.

Distributed safety & memory invariants:
    audit_cross_island_p2p_mailbox_fences --> verifies pre-flag release, post-flag WC flush
                                              (blocks 4+4 island deadlock), & 1 post-spin L2 acquire
    audit_extended_admission_mailbox      --> reserve-before-clear across 1..65535 NT slots
                                              (blocks >64 burst & >512 static-table silent drops)
    audit_symmetric_low_latency_ep        --> phase-constant M_call across heterogeneous DP buckets
                                              + 5-tuple handle[3] 0-copy combine
    compute_ep_dispatch_capacity          --> ceil(max_reqs / attn_dp_size) + loud RuntimeError guard
    analyze_recurrent_state_pool_bounds   --> BF16 vs FP32 slot/KV capacity vs 4K..64K drift bound
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "AdmissionMailboxAudit",
    "CrossIslandFenceAudit",
    "RecurrentStatePoolReport",
    "SymmetricEpAudit",
    "analyze_recurrent_state_pool_bounds",
    "audit_cross_island_p2p_mailbox_fences",
    "audit_extended_admission_mailbox",
    "audit_symmetric_low_latency_ep",
    "compute_ep_dispatch_capacity",
    "resolve_user_scoped_build_lock_path",
]


@dataclass(frozen=True, slots=True)
class CrossIslandFenceAudit:
    """Visibility and deadlock outcome of a cross-island PCIe WC + non-coherent L2 P2P mailbox."""

    receiver_deadlocked_on_wc_buffer: bool
    receiver_read_stale_payload: bool
    pcie_spin_fence_storm_packets: int
    transfer_exact_and_live: bool


@dataclass(frozen=True, slots=True)
class AdmissionMailboxAudit:
    """Request survival vs silent drop counts across burst disaggregated handoff arrivals."""

    burst_arrivals: int
    static_512_clear_first_dropped: int
    extended_65535_reserve_first_dropped: int
    steps_to_drain_cleanly: int


@dataclass(frozen=True, slots=True)
class SymmetricEpAudit:
    """RDMA offset parity across heterogeneous DP batch buckets and 5-tuple zero-copy combine."""

    per_bucket_stride_corrupted_writes: int
    phase_constant_stride_corrupted_writes: int
    buggy_carrier_shape_zero_copy_bound: bool
    handle_index3_zero_copy_bound: bool


@dataclass(frozen=True, slots=True)
class RecurrentStatePoolReport:
    """HBM slot expansion, pure-decode KV savings, and 4K vs 64K relative BF16/FP32 state drift."""

    fp32_max_slots_per_gpu: int
    bf16_max_slots_per_gpu: int
    pure_decode_kv_hbm_saved_gib: float
    bf16_rel_rms_drift_4k: float
    bf16_rel_rms_drift_64k_weak_decay: float
    fp32_rel_rms_drift_64k_weak_decay: float
    recommend_fp32_at_64k: bool


def audit_cross_island_p2p_mailbox_fences(
    payload_words: tuple[int, ...] = (101, 202, 303, 404),
    *,
    emit_pre_flag_fence: bool = True,
    emit_post_flag_wc_flush_fence: bool = True,
    emit_single_post_spin_acquire_fence: bool = True,
    fence_inside_every_spin_iter: bool = False,
    lockstep_layer0_publish: bool = True,
    spin_iterations_before_arrival: int = 24,
) -> CrossIslandFenceAudit:
    """Model non-coherent L2 + outbound PCIe write-combining visibility across GPU islands."""
    stale_l2_line = (0, 0, 0, 0)
    wc_queue_payload = payload_words
    # Without pre-flag release fence or layer-0 main-stream lockstep publish, flag can overtake
    # half-staged payload bytes in peer global memory:
    global_visible_payload = (
        wc_queue_payload if (emit_pre_flag_fence and lockstep_layer0_publish) else stale_l2_line
    )
    # If producer CTA exits right after writing `seq_flag` without a post-flag system fence, the
    # 4-byte flag remains stranded inside the outbound PCIe WC buffer inside captured graphs:
    flag_flushed_across_root_complex = emit_post_flag_wc_flush_fence
    deadlocked = not flag_flushed_across_root_complex

    fence_packets = spin_iterations_before_arrival * (1 if fence_inside_every_spin_iter else 0) + (
        1 if emit_single_post_spin_acquire_fence else 0
    )
    has_acquire = emit_single_post_spin_acquire_fence or fence_inside_every_spin_iter
    observed_payload = global_visible_payload if (not deadlocked and has_acquire) else stale_l2_line
    stale_read = (not deadlocked) and (observed_payload != payload_words)
    return CrossIslandFenceAudit(
        receiver_deadlocked_on_wc_buffer=deadlocked,
        receiver_read_stale_payload=stale_read,
        pcie_spin_fence_storm_packets=fence_packets,
        transfer_exact_and_live=(not deadlocked and not stale_read and fence_packets <= 1),
    )


def audit_extended_admission_mailbox(
    burst_arrivals: int = 1200,
    *,
    max_pd_pulls_per_step: int = 64,
) -> AdmissionMailboxAudit:
    """Contrast buggy 512-slot clear-before-reserve mailbox vs 65535-slot reserve-before-clear."""
    if burst_arrivals < 1 or burst_arrivals >= 65535:
        raise ValueError("burst_arrivals must lie in [1, 65534].")

    # Buggy baseline: static 512-slot ring (wrapping overwrites live slots > 511) AND clearing
    # `pending[slot] = 0` before checking `pulled < max_pd_pulls_per_step` (orphaning > 64!):
    buggy_ring = np.zeros(512, dtype=np.int32)
    for req_idx in range(1, burst_arrivals + 1):
        buggy_ring[req_idx % 512] = req_idx
    buggy_admitted = 0
    pulled = 0
    for slot in range(512):
        if buggy_ring[slot] != 0:
            buggy_ring[slot] = 0
            if pulled < max_pd_pulls_per_step:
                buggy_admitted += 1
                pulled += 1
    buggy_dropped = burst_arrivals - buggy_admitted

    # Guarded extended non-temporal mailbox (slots 1..65535) with reserve-before-clear draining:
    ext_ring = np.zeros(65536, dtype=np.int32)
    for req_idx in range(1, burst_arrivals + 1):
        ext_ring[req_idx] = req_idx
    guarded_admitted = 0
    drain_steps = 0
    while np.any(ext_ring[1 : burst_arrivals + 1] != 0):
        drain_steps += 1
        step_pulls = 0
        for slot in range(1, burst_arrivals + 1):
            if ext_ring[slot] == 0:
                continue
            if step_pulls >= max_pd_pulls_per_step:
                break
            guarded_admitted += 1
            ext_ring[slot] = 0
            step_pulls += 1

    return AdmissionMailboxAudit(
        burst_arrivals=burst_arrivals,
        static_512_clear_first_dropped=buggy_dropped,
        extended_65535_reserve_first_dropped=(burst_arrivals - guarded_admitted),
        steps_to_drain_cleanly=drain_steps,
    )


def audit_symmetric_low_latency_ep(
    rank_bucket_batch_sizes: tuple[int, ...] = (1, 4, 12, 8, 2, 12, 6, 10),
    *,
    sq_verify: int = 6,
    phase_max_tokens_per_rank: int = 72,
    num_local_experts: int = 16,
    hidden_dim: int = 7168,
    packed_int8_carrier_bf16_cols: int = 3648,
    row_bytes: int = 7296,
) -> SymmetricEpAudit:
    """Verify RDMA offset alignment across skewed DP buckets and 5-tuple `handle[3]` zero-copy."""
    num_ep_ranks = len(rank_bucket_batch_sizes)

    def _rdma_offset(bank: int, sender: int, expert: int, m_arg: int) -> int:
        bank_bytes = num_local_experts * num_ep_ranks * m_arg * row_bytes
        return bank * bank_bytes + (expert * num_ep_ranks + sender) * m_arg * row_bytes

    per_bucket_mismatches = 0
    phase_const_mismatches = 0
    for bank in (0, 1):
        for sender, s_bs in enumerate(rank_bucket_batch_sizes):
            for r_bs in rank_bucket_batch_sizes:
                for expert in range(num_local_experts):
                    s_off_bug = _rdma_offset(bank, sender, expert, s_bs * sq_verify)
                    r_off_bug = _rdma_offset(bank, sender, expert, r_bs * sq_verify)
                    if s_off_bug != r_off_bug:
                        per_bucket_mismatches += 1

                    s_off_ok = _rdma_offset(bank, sender, expert, phase_max_tokens_per_rank)
                    r_off_ok = _rdma_offset(bank, sender, expert, phase_max_tokens_per_rank)
                    if s_off_ok != r_off_ok:
                        phase_const_mismatches += 1

    # 5-tuple dispatch handle: `(packed_recv_x, recv_count, rdma_handle, hidden_dim, layout_tag)`
    combine_out_cols = hidden_dim
    handle_5tuple = ("packed_carrier", "recv_count", "rdma_ptr", hidden_dim, "low_latency_int8")
    buggy_carrier_check = combine_out_cols == packed_int8_carrier_bf16_cols
    guarded_handle3_check = combine_out_cols == int(handle_5tuple[3])

    return SymmetricEpAudit(
        per_bucket_stride_corrupted_writes=per_bucket_mismatches,
        phase_constant_stride_corrupted_writes=phase_const_mismatches,
        buggy_carrier_shape_zero_copy_bound=buggy_carrier_check,
        handle_index3_zero_copy_bound=guarded_handle3_check,
    )


def compute_ep_dispatch_capacity(
    *,
    max_running_requests: int,
    attn_dp_size: int,
    ep_size: int,
    sq_steps: int,
    chunked_prefill_size: int,
    is_dedicated_pure_decode_no_prefill: bool,
    live_step_tokens_on_rank: int | None = None,
    use_buggy_ep_divisor: bool = False,
) -> int:
    """Compute `num_max_dispatch_tokens_per_rank` and enforce loud runtime capacity guard."""
    if attn_dp_size < 1 or ep_size < 1:
        raise ValueError("attn_dp_size and ep_size must be >= 1.")
    divisor = ep_size if use_buggy_ep_divisor else attn_dp_size
    per_rank_reqs = math.ceil(float(max_running_requests) / float(divisor))
    prefill_allowance = 0 if is_dedicated_pure_decode_no_prefill else max(0, chunked_prefill_size)
    allocated_max_tokens = max(per_rank_reqs * sq_steps, prefill_allowance)

    if live_step_tokens_on_rank is not None and live_step_tokens_on_rank > allocated_max_tokens:
        raise RuntimeError(
            f"Low-latency EP dispatch token overflow: live_step_tokens={live_step_tokens_on_rank} "
            f"exceeds allocated num_max_dispatch_tokens_per_rank={allocated_max_tokens} "
            f"(max_running_requests={max_running_requests}, attn_dp_size={attn_dp_size})."
        )
    return allocated_max_tokens


def analyze_recurrent_state_pool_bounds(
    *,
    state_pool_budget_bytes: int = 4_200_000_000,
    num_linear_layers: int = 45,
    num_heads: int = 96,
    key_dim: int = 128,
    val_dim: int = 128,
    unbounded_kv_pool_tokens: int = 295_000,
    max_seq_len: int = 4352,
    kv_bytes_per_token_all_layers: int = 58_000,
    disable_radix_on_pure_decode: bool = True,
    weak_decay_gamma: float = 0.9998,
) -> RecurrentStatePoolReport:
    """Evaluate BF16 vs FP32 hybrid recurrent state slot expansion, KV cap, and 4K vs 64K drift."""
    elems_per_slot = num_linear_layers * num_heads * key_dim * val_dim
    fp32_slot_bytes = elems_per_slot * 4
    bf16_slot_bytes = elems_per_slot * 2

    fp32_slots = max(1, state_pool_budget_bytes // fp32_slot_bytes)
    bf16_slots = max(1, state_pool_budget_bytes // bf16_slot_bytes)

    if disable_radix_on_pure_decode:
        capped_kv_tokens = min(unbounded_kv_pool_tokens, bf16_slots * max_seq_len)
        reclaimed_tokens = max(0, unbounded_kv_pool_tokens - capped_kv_tokens)
    else:
        reclaimed_tokens = 0
    saved_gib = (float(reclaimed_tokens) * float(kv_bytes_per_token_all_layers)) / float(1024**3)

    def _rel_rms_drift(eps_dtype: float, horizon: int, gamma: float) -> float:
        gain = math.sqrt(
            (1.0 - (gamma ** (2.0 * float(horizon)))) / max(1e-12, 1.0 - gamma * gamma)
        )
        return (eps_dtype / math.sqrt(12.0)) * gain

    eps_bf16 = 2.0**-7
    eps_fp32 = 2.0**-23
    # Typical moderate-decay 4K regime (gamma=0.985) vs weak-decay 64K memory channel (gamma=0.9998):
    bf16_4k = _rel_rms_drift(eps_bf16, 4096, 0.985)
    bf16_64k_weak = _rel_rms_drift(eps_bf16, 65536, weak_decay_gamma)
    fp32_64k_weak = _rel_rms_drift(eps_fp32, 65536, weak_decay_gamma)

    return RecurrentStatePoolReport(
        fp32_max_slots_per_gpu=fp32_slots,
        bf16_max_slots_per_gpu=bf16_slots,
        pure_decode_kv_hbm_saved_gib=saved_gib,
        bf16_rel_rms_drift_4k=bf16_4k,
        bf16_rel_rms_drift_64k_weak_decay=bf16_64k_weak,
        fp32_rel_rms_drift_64k_weak_decay=fp32_64k_weak,
        recommend_fp32_at_64k=(bf16_64k_weak > 0.05 and fp32_64k_weak < 1e-4),
    )


def resolve_user_scoped_build_lock_path(user_cache_dir: str, kernel_name: str) -> str:
    """Return per-user JIT build lock path avoiding multi-UID `/tmp/.build.lock` PermissionError."""
    clean_root = user_cache_dir.rstrip("/")
    if clean_root == "/tmp":
        raise ValueError("Refusing world-shared /tmp root for JIT build lock; pass user cache dir.")
    return f"{clean_root}/jit_locks/{kernel_name}.build.lock"
