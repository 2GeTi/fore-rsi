# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Payload-routed 1-stage/2-stage/ring AllReduce selector and pre-quantized MoE overlap verifier.

Routing & overlap flow:
    select_allreduce_protocol(payload_bytes, hw)  --> 1-stage IPC | 2-stage IPC | ring_or_switch
    execute_two_stage_ipc_allreduce(rank_buffers) --> exact Reduce-Scatter + All-Gather verification
    evaluate_moe_overlap_step(...)                --> pre-quantized INT8 dispatch + dual-stream overlap
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "AllReduceProtocol",
    "CollectiveHardwareProfile",
    "MoEOverlapReport",
    "evaluate_moe_overlap_step",
    "execute_two_stage_ipc_allreduce",
    "predict_allreduce_us",
    "select_allreduce_protocol",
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
class MoEOverlapReport:
    """Latency and numerical accuracy comparison for pre-quantized overlapped MoE dispatch."""

    sequential_bf16_us: float
    overlapped_int8_us: float
    speedup_ratio: float
    exposed_comm_reduction_frac: float
    rel_l2_output_error: float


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
