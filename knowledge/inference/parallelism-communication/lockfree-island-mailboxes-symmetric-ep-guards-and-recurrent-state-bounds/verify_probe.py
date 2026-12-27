# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `island_mailbox_ep_and_state_guards.py`."""

from __future__ import annotations

import time

from island_mailbox_ep_and_state_guards import (
    analyze_recurrent_state_pool_bounds,
    audit_cross_island_p2p_mailbox_fences,
    audit_extended_admission_mailbox,
    audit_symmetric_low_latency_ep,
    compute_ep_dispatch_capacity,
    resolve_user_scoped_build_lock_path,
)


def run_falsification_probe() -> None:
    """Verify 3-fence P2P mailbox, 65535 reserve-before-clear, symmetric EP, & BF16/FP32 state."""
    t0 = time.perf_counter()

    # 1) Cross-island P2P mailbox: omitting post-flag WC flush deadlocks; omitting post-spin acquire
    # or layer-0 lockstep publish reads stale L2; spin-loop fencing causes 25-packet PCIe storm:
    wc_deadlock = audit_cross_island_p2p_mailbox_fences(emit_post_flag_wc_flush_fence=False)
    assert wc_deadlock.receiver_deadlocked_on_wc_buffer
    assert not wc_deadlock.transfer_exact_and_live

    stale_l2 = audit_cross_island_p2p_mailbox_fences(emit_single_post_spin_acquire_fence=False)
    assert stale_l2.receiver_read_stale_payload

    fence_storm = audit_cross_island_p2p_mailbox_fences(fence_inside_every_spin_iter=True)
    assert fence_storm.pcie_spin_fence_storm_packets >= 24
    assert not fence_storm.transfer_exact_and_live

    clean_p2p = audit_cross_island_p2p_mailbox_fences()
    assert clean_p2p.transfer_exact_and_live

    # 2) Extended 1..65535 reserve-before-clear admission vs buggy 512-slot clear-before-reserve:
    adm = audit_extended_admission_mailbox(burst_arrivals=1200, max_pd_pulls_per_step=64)
    assert adm.static_512_clear_first_dropped == 1136
    assert adm.extended_65535_reserve_first_dropped == 0
    assert adm.steps_to_drain_cleanly == 19

    # User-scoped JIT build lock rejects shared `/tmp`:
    rejected_tmp = False
    try:
        resolve_user_scoped_build_lock_path("/tmp", "p2p_allreduce")
    except ValueError:
        rejected_tmp = True
    assert rejected_tmp
    assert resolve_user_scoped_build_lock_path("~/.cache/sglang", "p2p").endswith(".build.lock")

    # 3) Symmetric LowLatencyLayout RDMA offsets & 5-tuple handle[3] zero-copy combine:
    ep_audit = audit_symmetric_low_latency_ep()
    assert ep_audit.per_bucket_stride_corrupted_writes > 1500
    assert ep_audit.phase_constant_stride_corrupted_writes == 0
    assert not ep_audit.buggy_carrier_shape_zero_copy_bound
    assert ep_audit.handle_index3_zero_copy_bound

    # 4) `per_ep_rank_max_reqs = ceil(max_reqs / attn_dp_size)` & loud runtime overflow exception:
    buggy_cap = compute_ep_dispatch_capacity(
        max_running_requests=96,
        attn_dp_size=8,
        ep_size=16,
        sq_steps=6,
        chunked_prefill_size=0,
        is_dedicated_pure_decode_no_prefill=True,
        use_buggy_ep_divisor=True,
    )
    safe_cap = compute_ep_dispatch_capacity(
        max_running_requests=96,
        attn_dp_size=8,
        ep_size=16,
        sq_steps=6,
        chunked_prefill_size=8192,
        is_dedicated_pure_decode_no_prefill=True,
    )
    colocated_cap = compute_ep_dispatch_capacity(
        max_running_requests=96,
        attn_dp_size=8,
        ep_size=16,
        sq_steps=6,
        chunked_prefill_size=8192,
        is_dedicated_pure_decode_no_prefill=False,
    )
    assert buggy_cap == 36 and safe_cap == 72 and colocated_cap == 8192

    caught_overflow = False
    try:
        compute_ep_dispatch_capacity(
            max_running_requests=192,
            attn_dp_size=16,
            ep_size=16,
            sq_steps=6,
            chunked_prefill_size=0,
            is_dedicated_pure_decode_no_prefill=True,
            live_step_tokens_on_rank=96,
        )
    except RuntimeError:
        caught_overflow = True
    assert caught_overflow

    # 5) BF16 vs FP32 hybrid recurrent state pool slot capacity, KV savings, & 64K horizon drift:
    state_rep = analyze_recurrent_state_pool_bounds()
    assert state_rep.bf16_max_slots_per_gpu >= 2 * state_rep.fp32_max_slots_per_gpu
    assert state_rep.pure_decode_kv_hbm_saved_gib > 8.5
    assert state_rep.bf16_rel_rms_drift_4k < 0.02
    assert state_rep.bf16_rel_rms_drift_64k_weak_decay > 0.10
    assert state_rep.fp32_rel_rms_drift_64k_weak_decay < 1e-5
    assert state_rep.recommend_fp32_at_64k

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Cross-island mailbox, symmetric-EP & recurrent-state probe passed in {elapsed_ms:.1f} ms "
        f"(1200-burst drops {adm.static_512_clear_first_dropped}->0, RDMA skew "
        f"{ep_audit.per_bucket_stride_corrupted_writes}->0, slots {state_rep.fp32_max_slots_per_gpu}->"
        f"{state_rep.bf16_max_slots_per_gpu}, 64K BF16 drift={state_rep.bf16_rel_rms_drift_64k_weak_decay:.3f})"
    )


if __name__ == "__main__":
    run_falsification_probe()
