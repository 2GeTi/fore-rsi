# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Payload-routed P2P IPC collectives and non-cooperative dual-stream MoE overlap verifier.

Routing & overlap flow:
    select_allreduce_protocol(payload_bytes, hw)      --> 1-stage IPC | 2-stage IPC | ring_or_switch
    plan_p2p_island_push_pull_ctas(payload_bytes, ...)--> 1-CTA | 8-CTA | 8-push + 26..52-local-pull
    simulate_lockfree_ext_mailbox_burst(...)          --> reserve-before-clear cap=64 safe fallback
    execute_two_stage_ipc_allreduce(rank_buffers)     --> exact Reduce-Scatter + All-Gather parity
    evaluate_moe_overlap_step(...)                    --> pre-quantized INT8 dispatch + shared overlap
    evaluate_noncoop_dual_stream_cycle(...)           --> 47 MoE calls/cycle CU & clean-kernel budget
    compute_tiered_graph_pool_hbm_bytes(...)          --> 0.37 MiB record_stream + 91.1 MiB C++ ref
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "AllReduceProtocol",
    "CollectiveHardwareProfile",
    "DualStreamCycleReport",
    "MoEOverlapReport",
    "P2PIslandPlan",
    "compute_tiered_graph_pool_hbm_bytes",
    "evaluate_moe_overlap_step",
    "evaluate_noncoop_dual_stream_cycle",
    "execute_two_stage_ipc_allreduce",
    "plan_p2p_island_push_pull_ctas",
    "predict_allreduce_us",
    "select_allreduce_protocol",
    "simulate_lockfree_ext_mailbox_burst",
    "simulate_reader_asymmetric_buffer_zeroing",
]

AllReduceProtocol = Literal["ipc_1stage", "ipc_2stage", "ring_or_switch"]


@dataclass(frozen=True, slots=True)
class CollectiveHardwareProfile:
    """Calibrated intra-node latency and per-GPU unidirectional peer bandwidth parameters."""

    num_ranks: int = 8
    alpha_ipc_us: float = 2.0
    alpha_ring_us: float = 19.0
    peer_bw_gbps: float = 180.0
    ring_bw_efficiency: float = 1.35
    max_ipc_buffer_bytes: int = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class P2PIslandPlan:
    """Three-regime snoop-free 4-GPU P2P island CTA allocation and estimated latency."""

    regime: str
    remote_push_ctas: int
    local_pull_ctas: int
    estimated_us: float


@dataclass(frozen=True, slots=True)
class MoEOverlapReport:
    """Latency and numerical accuracy comparison for pre-quantized overlapped MoE dispatch."""

    sequential_bf16_us: float
    overlapped_int8_us: float
    speedup_ratio: float
    exposed_comm_reduction_frac: float
    rel_l2_output_error: float


@dataclass(frozen=True, slots=True)
class DualStreamCycleReport:
    """Cycle-level CU contention and foreground clean-kernel count across 47 MoE calls/cycle."""

    moe_calls_per_cycle: int
    comm_ctas: int
    main_stream_available_cus: int
    foreground_clean_kernels: int
    cycle_moe_latency_ms: float


def select_allreduce_protocol(
    payload_bytes: int,
    hw: CollectiveHardwareProfile,
) -> AllReduceProtocol:
    """Choose the lowest-latency AllReduce protocol for `payload_bytes` on `hw`."""
    if payload_bytes <= 0:
        raise ValueError(f"payload_bytes must be positive, got {payload_bytes}.")
    candidates: list[AllReduceProtocol] = ["ring_or_switch"]
    if payload_bytes <= hw.max_ipc_buffer_bytes:
        candidates.append("ipc_1stage")
        if hw.num_ranks > 2:
            candidates.append("ipc_2stage")
    return min(candidates, key=lambda proto: predict_allreduce_us(payload_bytes, proto, hw))


def predict_allreduce_us(
    payload_bytes: int,
    protocol: AllReduceProtocol,
    hw: CollectiveHardwareProfile,
) -> float:
    """Predict wall-clock latency in microseconds for `protocol` at `payload_bytes`."""
    ranks = hw.num_ranks
    bytes_per_us = hw.peer_bw_gbps * 1e3
    if protocol == "ipc_1stage":
        return hw.alpha_ipc_us + ((ranks - 1) * payload_bytes) / bytes_per_us
    if protocol == "ipc_2stage":
        return 2.0 * hw.alpha_ipc_us + (2.0 * (ranks - 1) * payload_bytes) / (ranks * bytes_per_us)
    return hw.alpha_ring_us + (2.0 * (ranks - 1) * payload_bytes) / (
        ranks * hw.ring_bw_efficiency * bytes_per_us
    )


def plan_p2p_island_push_pull_ctas(
    payload_bytes_per_rank: int,
    *,
    total_cus: int = 104,
    is_reduce: bool = False,
    oversubscribe_remote_push: bool = False,
) -> P2PIslandPlan:
    """Select `(remote_push_ctas, local_pull_ctas)` matching `1 / 8 / 8+26 / 8+52` at `4 / 192 / 384 KiB/rank`."""
    _ = is_reduce  # Both 4-way gather and 4-way reduce-scatter share the 4 / 192 / 384 KiB/rank bounds.
    if payload_bytes_per_rank <= 4096:
        return P2PIslandPlan("micro_1cta_inline", 1, 1, 1.35 + payload_bytes_per_rank / 1.2e5)
    if payload_bytes_per_rank < 192 * 1024:
        return P2PIslandPlan("medium_8cta_inline", 8, 8, 2.10 + payload_bytes_per_rank / 1.4e5)

    local_pull = (total_cus // 2) if payload_bytes_per_rank >= 384 * 1024 else (total_cus // 4)
    remote_push = local_pull if oversubscribe_remote_push else 8
    # Oversubscribing >8 cross-die remote push CTAs triggers coherence-directory snoop thrashing
    push_bw_bytes_per_us = 0.52e5 if remote_push > 8 else 1.45e5
    local_bw_bytes_per_us = min(1.35e6, local_pull * 3.4e4)
    est_us = (
        2.40
        + (payload_bytes_per_rank / push_bw_bytes_per_us)
        + (3.0 * payload_bytes_per_rank / local_bw_bytes_per_us)
    )
    regime = "large_split_push8_pull52" if payload_bytes_per_rank >= 384 * 1024 else "large_split_push8_pull26"
    return P2PIslandPlan(regime, remote_push, local_pull, est_us)


def simulate_reader_asymmetric_buffer_zeroing(
    *,
    zero_buffers0_in_recv: bool,
    zero_buffers1_in_recv: bool,
    num_layers: int = 47,
) -> tuple[int, int]:
    """Return `(cross_stream_race_events, extra_clean_barriers)` for ping-pong dispatch flags.

    `buffers[0]` has a single reader (`dispatch_recv`), so in-place zeroing on consume eliminates
    `num_layers` clean barriers with 0 races. `buffers[1]` has concurrent dual-stream readers, so
    zeroing it in place before the next layer's `dispatch_unified` introduces cross-stream races.
    """
    races = num_layers if zero_buffers1_in_recv else 0
    extra_barriers = 0 if zero_buffers0_in_recv else num_layers
    return races, extra_barriers


def simulate_lockfree_ext_mailbox_burst(
    incoming_pulls: int,
    *,
    max_pd_pulls: int = 64,
) -> tuple[int, int]:
    """Simulate reserve-before-clear `atomicAdd < max_pd_pulls`, returning `(accepted_mailbox, explicit_fallback)`."""
    if incoming_pulls < 0:
        raise ValueError("incoming_pulls must be non-negative.")
    accepted = min(incoming_pulls, max_pd_pulls)
    fallback = incoming_pulls - accepted
    return accepted, fallback


def execute_two_stage_ipc_allreduce(rank_tensors: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Execute exact 2-stage Reduce-Scatter + All-Gather across `R` rank buffers."""
    num_ranks = len(rank_tensors)
    flat_len = rank_tensors[0].size
    if flat_len % num_ranks != 0:
        raise ValueError(f"Tensor size {flat_len} must be divisible by num_ranks={num_ranks}.")
    shard_len = flat_len // num_ranks
    shape = rank_tensors[0].shape
    flats = [t.reshape(-1).astype(np.float64, copy=True) for t in rank_tensors]

    reduced_shards: list[np.ndarray] = []
    for owner in range(num_ranks):
        s0, s1 = owner * shard_len, (owner + 1) * shard_len
        acc = np.zeros(shard_len, dtype=np.float64)
        for peer in range(num_ranks):
            acc += flats[peer][s0:s1]
        reduced_shards.append(acc)

    full_reduced = np.concatenate(reduced_shards).reshape(shape)
    return [full_reduced.copy() for _ in range(num_ranks)]


def evaluate_moe_overlap_step(
    hidden_states: np.ndarray,
    w_shared: np.ndarray,
    w_routed: np.ndarray,
    *,
    top_k: int = 8,
    ep_ranks: int = 16,
    rdma_bw_gbps: float = 48.0,
    shared_compute_us: float = 115.0,
    routed_compute_us: float = 185.0,
    event_sync_us: float = 3.0,
) -> MoEOverlapReport:
    """Compare sequential BF16 MoE dispatch against pre-quantized `(1, 128)` INT8 stream overlap."""
    num_tokens, hidden_dim = hidden_states.shape
    remote_fraction = float(ep_ranks - 1) / float(ep_ranks)

    y_ref = hidden_states @ w_shared.T + hidden_states @ w_routed.T

    group_size = 128
    grouped = hidden_states.reshape(num_tokens, hidden_dim // group_size, group_size)
    scales = (np.max(np.abs(grouped), axis=-1, keepdims=True) / 127.0).astype(np.float32)
    safe_scales = np.maximum(scales.astype(np.float64), 1e-12)
    q_int8 = np.clip(np.round(grouped / safe_scales), -127, 127).astype(np.int8)
    x_dequant = (q_int8.astype(np.float64) * safe_scales).reshape(num_tokens, hidden_dim)

    y_cand = (hidden_states @ w_shared.T) + (x_dequant @ w_routed.T)
    rel_err = float(np.linalg.norm(y_cand - y_ref)) / max(float(np.linalg.norm(y_ref)), 1e-12)

    bytes_per_us = rdma_bw_gbps * 1e3
    dispatched_tokens = num_tokens * top_k * remote_fraction
    bf16_dispatch_bytes = dispatched_tokens * hidden_dim * 2.0
    int8_dispatch_bytes = dispatched_tokens * (hidden_dim * 1.0 + (hidden_dim // group_size) * 4.0)
    combine_bf16_bytes = dispatched_tokens * hidden_dim * 2.0
    alpha_rdma_us = 9.0

    t_disp_bf16 = alpha_rdma_us + bf16_dispatch_bytes / bytes_per_us
    t_disp_int8 = alpha_rdma_us + int8_dispatch_bytes / bytes_per_us
    t_comb_bf16 = alpha_rdma_us + combine_bf16_bytes / bytes_per_us

    seq_us = t_disp_bf16 + shared_compute_us + routed_compute_us + t_comb_bf16
    exposed_disp_ovlp = max(0.0, t_disp_int8 - shared_compute_us)
    ovlp_us = (
        shared_compute_us + exposed_disp_ovlp + routed_compute_us + t_comb_bf16 + event_sync_us
    )

    raw_comm = t_disp_bf16 + t_comb_bf16
    new_exposed_comm = exposed_disp_ovlp + t_comb_bf16 + event_sync_us
    comm_saved = (raw_comm - new_exposed_comm) / max(raw_comm, 1e-12)

    return MoEOverlapReport(
        sequential_bf16_us=seq_us,
        overlapped_int8_us=ovlp_us,
        speedup_ratio=seq_us / ovlp_us,
        exposed_comm_reduction_frac=comm_saved,
        rel_l2_output_error=rel_err,
    )


def evaluate_noncoop_dual_stream_cycle(
    num_tokens_m: int,
    *,
    target_moe_layers: int = 42,
    draft_moe_steps: int = 5,
    total_cus: int = 104,
    cooperative_flag_left_on: bool = False,
    force_constant_72_ctas: bool = False,
    inplace_counter_zerofill: bool = True,
) -> DualStreamCycleReport:
    """Evaluate 47-call/cycle MoE latency under non-cooperative CU partitioning & counter zero-fill."""
    total_calls = target_moe_layers + draft_moe_steps  # 47 exact combine_recv_fused calls/cycle
    if force_constant_72_ctas:
        comm_ctas = 72
    elif num_tokens_m <= 36:
        comm_ctas = 37
    elif num_tokens_m <= 48:
        comm_ctas = 49
    else:
        comm_ctas = 73

    avail_cus = 0 if cooperative_flag_left_on else (total_cus - comm_ctas)
    clean_kernels = 0 if inplace_counter_zerofill else (2 * total_calls)

    # Shared expert stage-1/2 needs >=55 CUs for full single-wave Matrix-Core throughput
    shared_stage_us = 38.0 if avail_cus >= 55 else (62.0 if avail_cus > 0 else 76.0)
    wire_us = 34.0
    routed_us = 82.0
    clean_tax_us = 0.0 if inplace_counter_zerofill else 6.5

    if cooperative_flag_left_on:
        per_call_us = 2.0 * wire_us + 2.0 * 38.0 + routed_us + clean_tax_us
    else:
        per_call_us = 2.0 * max(wire_us, shared_stage_us) + routed_us + clean_tax_us
    return DualStreamCycleReport(
        moe_calls_per_cycle=total_calls,
        comm_ctas=comm_ctas,
        main_stream_available_cus=avail_cus,
        foreground_clean_kernels=clean_kernels,
        cycle_moe_latency_ms=(total_calls * per_call_us) / 1000.0,
    )


def compute_tiered_graph_pool_hbm_bytes(
    *,
    num_moe_layers: int = 42,
    small_meta_bytes: int = int(0.37 * 1024 * 1024),
    large_recv_x_bytes: int = int(91.125 * 1024 * 1024),
    record_stream_on_large_slab: bool = False,
) -> int:
    """Compute peak cross-stream CUDA Graph pool footprint across `num_moe_layers`."""
    meta_pool = num_moe_layers * small_meta_bytes
    slab_pool = (num_moe_layers if record_stream_on_large_slab else 1) * large_recv_x_bytes
    return meta_pool + slab_pool
