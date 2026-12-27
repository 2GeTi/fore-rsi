# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""PD disaggregation capacity planner, layer-pipelined RDMA model, and full-shard handoff guards.

Planning flow:
    optimize_pd_cluster_split             --> enumerate (N_P, N_D) under G_total & 3-pipe balance
    compute_pipelined_handoff_ms          --> layer-by-layer RDMA overlap vs serial end-of-prefill
    closed_loop_disagg_throughput_ceiling --> prefill-fed token-flow conservation bound
    verify_all_shards_kv_handoff_barrier  --> block premature decode on partial or errored shards
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "PDClusterPlan",
    "PDWorkloadHardwareSpec",
    "closed_loop_disagg_throughput_ceiling",
    "compute_pipelined_handoff_ms",
    "optimize_pd_cluster_split",
    "verify_all_shards_kv_handoff_barrier",
]


@dataclass(frozen=True, slots=True)
class PDWorkloadHardwareSpec:
    """Cluster GPU budget, phase performance rates, KV byte footprint, and NIC topology."""

    total_gpus: int = 24
    gpus_per_prefill: int = 8
    gpus_per_decode: int = 16
    prompt_tokens: int = 8192
    output_tokens: int = 512
    num_layers: int = 60
    kv_bytes_per_token_per_layer: int = 1152
    prefill_ms_per_instance: float = 340.0
    decode_batch_per_instance: int = 96
    decode_tpot_ms: float = 14.5
    nics_per_8gpu_node: int = 4
    per_nic_gbps: float = 100.0
    nic_efficiency: float = 0.88
    colocated_goodput_req_per_s: float = 6.2


@dataclass(frozen=True, slots=True)
class PDClusterPlan:
    """Optimal integer `(n_prefill, n_decode)` allocation and bottleneck diagnostics."""

    n_prefill: int
    n_decode: int
    prefill_cap_req_s: float
    decode_cap_req_s: float
    rdma_cap_req_s: float
    system_goodput_req_s: float
    serial_handoff_ms: float
    pipelined_exposed_handoff_ms: float
    beats_colocated: bool


def optimize_pd_cluster_split(spec: PDWorkloadHardwareSpec) -> PDClusterPlan:
    """Find the throughput-maximizing `(N_P, N_D)` GPU partition and RDMA handoff tail."""
    best_plan: PDClusterPlan | None = None
    mu_p = 1000.0 / spec.prefill_ms_per_instance
    decode_tok_s_per_inst = float(spec.decode_batch_per_instance) * (1000.0 / spec.decode_tpot_ms)
    mu_d = decode_tok_s_per_inst / float(spec.output_tokens)

    kv_bytes_per_req = (
        float(spec.prompt_tokens)
        * float(spec.num_layers)
        * float(spec.kv_bytes_per_token_per_layer)
    )
    eff_bw_bytes_per_s_per_nic = (spec.per_nic_gbps * 1e9 / 8.0) * spec.nic_efficiency

    max_np = spec.total_gpus // spec.gpus_per_prefill
    for n_p in range(1, max_np + 1):
        rem_gpus = spec.total_gpus - n_p * spec.gpus_per_prefill
        n_d = rem_gpus // spec.gpus_per_decode
        if n_d <= 0:
            continue

        p_nics = n_p * (spec.gpus_per_prefill / 8.0) * spec.nics_per_8gpu_node
        d_nics = n_d * (spec.gpus_per_decode / 8.0) * spec.nics_per_8gpu_node
        bottleneck_nics = min(p_nics, d_nics)
        rdma_bw_cluster = bottleneck_nics * eff_bw_bytes_per_s_per_nic

        cap_p = n_p * mu_p
        cap_d = n_d * mu_d
        cap_rdma = rdma_bw_cluster / max(kv_bytes_per_req, 1.0)
        sys_cap = min(cap_p, cap_d, cap_rdma)

        per_p_inst_bw = (
            (spec.gpus_per_prefill / 8.0) * spec.nics_per_8gpu_node * eff_bw_bytes_per_s_per_nic
        )
        serial_ms, exposed_ms = compute_pipelined_handoff_ms(
            num_layers=spec.num_layers,
            prefill_total_ms=spec.prefill_ms_per_instance,
            kv_bytes_per_req=kv_bytes_per_req,
            striped_bw_bytes_per_s=per_p_inst_bw,
        )

        cand = PDClusterPlan(
            n_prefill=n_p,
            n_decode=n_d,
            prefill_cap_req_s=cap_p,
            decode_cap_req_s=cap_d,
            rdma_cap_req_s=cap_rdma,
            system_goodput_req_s=sys_cap,
            serial_handoff_ms=serial_ms,
            pipelined_exposed_handoff_ms=exposed_ms,
            beats_colocated=(sys_cap > spec.colocated_goodput_req_per_s),
        )
        if best_plan is None or cand.system_goodput_req_s > best_plan.system_goodput_req_s:
            best_plan = cand

    if best_plan is None:
        raise ValueError("total_gpus cannot fit even 1 prefill + 1 decode instance.")
    return best_plan


def compute_pipelined_handoff_ms(
    *,
    num_layers: int,
    prefill_total_ms: float,
    kv_bytes_per_req: float,
    striped_bw_bytes_per_s: float,
    doorbell_ctrl_ms: float = 0.45,
) -> tuple[float, float]:
    """Simulate exact layer-by-layer compute-to-RDMA timeline vs serial end-of-prefill copy."""
    layer_comp_ms = prefill_total_ms / float(num_layers)
    layer_xfer_ms = (kv_bytes_per_req / float(num_layers)) / (striped_bw_bytes_per_s / 1000.0)

    comp_done = np.arange(1, num_layers + 1, dtype=np.float64) * layer_comp_ms
    rdma_finish = 0.0
    for l_idx in range(num_layers):
        rdma_start = max(float(comp_done[l_idx]), rdma_finish)
        rdma_finish = rdma_start + layer_xfer_ms

    serial_ms = doorbell_ctrl_ms + num_layers * layer_xfer_ms
    exposed_ms = doorbell_ctrl_ms + max(0.0, rdma_finish - float(comp_done[-1]))
    return serial_ms, exposed_ms


def closed_loop_disagg_throughput_ceiling(
    *,
    num_requests: int,
    output_tokens_per_req: int,
    reqs_per_prefill_bucket: int,
    prefill_bucket_seconds: float,
    startup_and_drain_tail_seconds: float,
) -> float:
    """Return closed-loop output tok/s upper bound dictated by prefill supply conservation."""
    if num_requests <= 0 or reqs_per_prefill_bucket <= 0 or prefill_bucket_seconds <= 0.0:
        raise ValueError("Request counts and prefill bucket duration must be positive.")
    total_wall_s = (
        float(num_requests) / float(reqs_per_prefill_bucket)
    ) * prefill_bucket_seconds + max(0.0, startup_and_drain_tail_seconds)
    return float(num_requests * output_tokens_per_req) / total_wall_s


def verify_all_shards_kv_handoff_barrier(
    shard_return_codes: Sequence[int],
    *,
    required_dst_shards: int,
) -> str:
    """Enforce `KVPoll.Success` strictly after all striped KV/state shards finish with `ret == 0`."""
    if required_dst_shards <= 0:
        raise ValueError("required_dst_shards must be positive.")
    if any(code != 0 for code in shard_return_codes):
        return "Failed"
    if len(shard_return_codes) < required_dst_shards:
        return "Waiting"
    return "Success"
