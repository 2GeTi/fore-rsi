# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Planar CP row-permutation, saturation-gated double-buffered replay, and PCIe-affine late binding.

Verification flow:
    verify_cp_planar_permutation_invariance(...) --> 0-ULP planar FFN/linear projection + HBM savings
    simulate_double_buffered_replay_slots(...)   --> req_pool_indices[:bs] alignment vs slot-0 corruption
    evaluate_saturation_gated_war_coalescing(...)--> >=15360 POST_REPLAY overlap + <15360 batch coalescing
    discover_bmc_filtered_pcie_nic_map(...)      --> exclude 0x1a03/0x102b BMC VGA off-by-1 shift
    simulate_island_interleaved_late_dispatch(...)--> 0-bias 4-island fan-out vs linear head stacking
    simulate_pinned_ring_lifetime_safety(...)    --> safe stream-ordered H2D vs uncounted D2H wrap
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BMC_VGA_VENDORS",
    "PciDeviceEntry",
    "ReplayCoalescingMetrics",
    "build_island_interleaved_rank_order",
    "discover_bmc_filtered_pcie_nic_map",
    "evaluate_saturation_gated_war_coalescing",
    "select_war_barrier_mode",
    "simulate_double_buffered_replay_slots",
    "simulate_island_interleaved_late_dispatch",
    "simulate_pinned_ring_lifetime_safety",
    "verify_cp_planar_permutation_invariance",
    "verify_dual_state_prefill_parity",
]

BMC_VGA_VENDORS: frozenset[int] = frozenset({0x1A03, 0x102B})


@dataclass(frozen=True, slots=True)
class PciDeviceEntry:
    """PCI bus entry representing a display/GPU controller or RDMA network adapter."""

    bdf: str
    root_complex: str
    vendor_id: int
    device_kind: str  # "vga_or_3d" or "rdma_nic"
    name: str


@dataclass(frozen=True, slots=True)
class ReplayCoalescingMetrics:
    """Effective prefill service time across full-bucket overlap and partial-bucket coalescing."""

    saturated_bucket_ms: float
    medium_load_wave_ms: float
    partial_buckets_launched: int


def verify_cp_planar_permutation_invariance(
    x_seq: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    cp_size: int = 8,
    num_moe_layers: int = 42,
    num_dense_layers: int = 3,
    num_linear_attn_layers: int = 34,
) -> tuple[float, int]:
    """Verify `RS(FFN(P X)) == RS(P FFN(X))` and return `(max_abs_err, saved_hbm_bytes_per_bucket)`."""
    num_tokens, hidden_dim = x_seq.shape
    if num_tokens % cp_size != 0:
        raise ValueError("num_tokens must be divisible by cp_size.")
    m_local = num_tokens // cp_size
    planar_to_seq = np.array(
        [(t % cp_size) * m_local + (t // cp_size) for t in range(num_tokens)], dtype=np.int64
    )
    seq_to_planar = np.argsort(planar_to_seq)

    def _swiglu_ffn(mat: np.ndarray) -> np.ndarray:
        up = mat @ w_up.T
        act = up / (1.0 + np.exp(-up))
        return act @ w_down.T

    x_planar = x_seq[seq_to_planar]
    # Sequence-order path: unpack planar -> seq, run FFN, pack seq -> planar for ReduceScatter
    seq_ffn_planar = _swiglu_ffn(x_planar[planar_to_seq])[seq_to_planar]
    # Planar path: run token-wise FFN directly on rank-major planar buffer
    direct_planar = _swiglu_ffn(x_planar)
    max_err = float(np.max(np.abs(direct_planar - seq_ffn_planar)))

    ffn_bytes = num_moe_layers * (2 * (m_local + num_tokens) * hidden_dim) + num_dense_layers * (
        2 * (m_local + num_tokens) * (hidden_dim + 16)
    )
    linear_attn_bytes = num_linear_attn_layers * 2 * (num_tokens * hidden_dim * 2)
    return max_err, ffn_bytes + linear_attn_bytes


def select_war_barrier_mode(static_num_tokens: int, *, saturation_threshold: int = 15360) -> str:
    """Return `POST_REPLAY` on saturated buckets and `UNKNOWN` on partial buckets."""
    return "POST_REPLAY" if static_num_tokens >= saturation_threshold else "UNKNOWN"


def verify_dual_state_prefill_parity(
    *,
    cold_flush_k3_kl_max: float,
    warm_prefill_hit_k3_kl_max: float,
    baseline_k3_kl_max: float = 3.3503,
    tolerance: float = 0.05,
    evaluated_via_hot_reload: bool = False,
) -> tuple[bool, str]:
    """Require both `cold_flush` and `warm prefill_hit` parity; flag warm hot-reload spikes."""
    limit = baseline_k3_kl_max + tolerance
    cold_ok = cold_flush_k3_kl_max <= limit
    warm_ok = warm_prefill_hit_k3_kl_max <= limit
    if cold_ok and warm_ok:
        return True, "cold_start_dual_state_parity"
    if cold_ok and not warm_ok and evaluated_via_hot_reload:
        return False, "warm_hot_reload_spike_requires_cold_start_confirm"
    return False, "dual_state_parity_violation"


def simulate_double_buffered_replay_slots(
    batch_req_pool_indices: Sequence[int],
    *,
    max_bs: int = 8,
    refresh_static_buffer_before_bind: bool = True,
) -> list[int]:
    """Simulate static-buffer `req_pool_indices` read by replayed prefill CUDA Graph kernels."""
    static_req_slots = [0] * max_bs
    bs = len(batch_req_pool_indices)
    if refresh_static_buffer_before_bind:
        static_req_slots[:bs] = list(batch_req_pool_indices)
    else:
        # Bug counterexample: only initial 4 slots populated during capture warmup; slots 4..7 stay 0
        warmup_cap = min(4, bs)
        static_req_slots[:warmup_cap] = list(batch_req_pool_indices[:warmup_cap])
    return static_req_slots[:bs]


def evaluate_saturation_gated_war_coalescing(
    *,
    gate_mode: str,
    full_bucket_gpu_ms: float = 860.0,
    partial_6k_gpu_ms: float = 315.0,
    host_prep_ms: float = 6.34,
) -> ReplayCoalescingMetrics:
    """Compare synchronous `UNKNOWN`, ungated `POST_REPLAY`, and `>=15360` saturation-gated replay."""
    if gate_mode == "always_unknown":
        # Saturated bucket pays serial host_prep_ms; medium load coalesces 6 arrivals into 1 full bucket
        return ReplayCoalescingMetrics(
            saturated_bucket_ms=full_bucket_gpu_ms + host_prep_ms,
            medium_load_wave_ms=full_bucket_gpu_ms + host_prep_ms,
            partial_buckets_launched=1,
        )
    if gate_mode == "always_post_replay":
        # Saturated bucket hides host_prep_ms, but medium load dispatches 3 premature 6K partial buckets
        return ReplayCoalescingMetrics(
            saturated_bucket_ms=full_bucket_gpu_ms,
            medium_load_wave_ms=3.0 * partial_6k_gpu_ms,
            partial_buckets_launched=3,
        )
    if gate_mode == "saturation_gated_15360":
        # Saturated bucket hides host_prep_ms AND partial buckets keep UNKNOWN coalescing pace
        return ReplayCoalescingMetrics(
            saturated_bucket_ms=full_bucket_gpu_ms,
            medium_load_wave_ms=full_bucket_gpu_ms + host_prep_ms,
            partial_buckets_launched=1,
        )
    raise ValueError(f"Unsupported gate_mode: {gate_mode}")


def discover_bmc_filtered_pcie_nic_map(
    devices: Sequence[PciDeviceEntry],
    *,
    filter_bmc_vga: bool = True,
) -> dict[int, tuple[str, ...]]:
    """Map logical GPU index `0..G-1` to PCIe-root-local RDMA NIC names."""
    nics_by_root: dict[str, list[str]] = {}
    gpu_entries: list[PciDeviceEntry] = []
    for dev in devices:
        if dev.device_kind == "rdma_nic":
            nics_by_root.setdefault(dev.root_complex, []).append(dev.name)
        elif dev.device_kind == "vga_or_3d":
            if filter_bmc_vga and dev.vendor_id in BMC_VGA_VENDORS:
                continue
            gpu_entries.append(dev)
    return {
        gpu_idx: tuple(nics_by_root.get(entry.root_complex, ()))
        for gpu_idx, entry in enumerate(gpu_entries)
    }


def build_island_interleaved_rank_order(num_ranks: int = 16, island_size: int = 4) -> list[int]:
    """Interleave decode ranks across P2P islands `(0, 4, 8, 12, 1, 5, ...)`."""
    if num_ranks % island_size != 0:
        raise ValueError("num_ranks must be divisible by island_size.")
    num_islands = num_ranks // island_size
    return [(i % num_islands) * island_size + (i // num_islands) for i in range(num_ranks)]


def simulate_island_interleaved_late_dispatch(
    num_requests: int,
    *,
    num_ranks: int = 16,
    island_size: int = 4,
    snapshot_staleness_burst: int = 4,
    interleave_islands: bool = True,
    rotate_cursor: bool = True,
) -> np.ndarray:
    """Simulate burst dispatch over cached decode load snapshots without artificial rank offsets.

    Under identical min-load snapshot tie-breaking:
        - `rotate_cursor=False` scans `order[0..R_D-1]` from index 0 on every request, stacking an
          entire stale-snapshot burst onto a single rank.
        - `rotate_cursor=True, interleave_islands=False` rotates across linear `0..R_D-1` ranks,
          spreading a `G_island`-request burst across ranks yet concentrating 100% of that burst
          inside one P2P island (`{0, ..., G_island - 1}`).
        - `rotate_cursor=True, interleave_islands=True` rotates across `(i % N_islands) * G_island +
          (i // N_islands)`, fanning every burst evenly across distinct P2P islands and ranks.
    """
    loads = np.zeros(num_ranks, dtype=np.int64)
    order = (
        build_island_interleaved_rank_order(num_ranks, island_size)
        if interleave_islands
        else list(range(num_ranks))
    )
    cursor = 0
    req_idx = 0
    while req_idx < num_requests:
        snapshot = loads.copy()
        burst = min(snapshot_staleness_burst, num_requests - req_idx)
        for _ in range(burst):
            start = cursor if rotate_cursor else 0
            best_offset = min(
                range(num_ranks),
                key=lambda offset: int(snapshot[order[(start + offset) % num_ranks]]),
            )
            chosen_pos = (start + best_offset) % num_ranks
            chosen = order[chosen_pos]
            if rotate_cursor:
                cursor = (chosen_pos + 1) % num_ranks
            loads[chosen] += 1
            req_idx += 1
    return loads


def simulate_pinned_ring_lifetime_safety(
    num_copies: int,
    *,
    ring_slots: int = 64,
    direction: str,
) -> int:
    """Return count of corrupted unread consumer buffers under `ring_slots` uncounted cycling."""
    ring = [-1] * ring_slots
    unread_live_views: list[tuple[int, int]] = []
    corrupted = 0
    for step in range(num_copies):
        slot = step % ring_slots
        if direction == "h2d_same_stream":
            # GPU kernel on the exact same stream consumes slot before host reuses it post-step
            ring[slot] = step
        elif direction == "d2h_uncounted_views":
            # Python caller holds unread view across >ring_slots async D2H calls in one step
            for prev_slot, expected_val in unread_live_views:
                if prev_slot == slot and ring[prev_slot] == expected_val:
                    corrupted += 1
            ring[slot] = step
            unread_live_views.append((slot, step))
        else:
            raise ValueError(f"Unknown direction: {direction}")
    return corrupted
