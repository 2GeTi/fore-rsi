# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `pd_disaggregation.py`."""

from __future__ import annotations

import time

from pd_disaggregation import PDWorkloadHardwareSpec, optimize_pd_cluster_split


def run_falsification_probe() -> None:
    """Verify 2P1D vs 1P2D workload shifts, layer-pipelined RDMA hiding, and slow-TCP inversion."""
    t0 = time.perf_counter()

    mla_rdma_spec = PDWorkloadHardwareSpec(
        total_gpus=24,
        gpus_per_prefill=8,
        gpus_per_decode=8,
        prompt_tokens=16384,
        output_tokens=1024,
        prefill_ms_per_instance=420.0,
        decode_batch_per_instance=64,
        decode_tpot_ms=11.0,
        kv_bytes_per_token_per_layer=1152,
        nics_per_8gpu_node=4,
        per_nic_gbps=100.0,
        colocated_goodput_req_per_s=2.1,
    )
    plan_fast = optimize_pd_cluster_split(mla_rdma_spec)
    assert plan_fast.n_prefill == 2
    assert plan_fast.n_decode == 1
    assert plan_fast.beats_colocated
    assert plan_fast.serial_handoff_ms > 20.0
    assert plan_fast.pipelined_exposed_handoff_ms < 1.5

    long_decode_spec = PDWorkloadHardwareSpec(
        total_gpus=24,
        gpus_per_prefill=8,
        gpus_per_decode=8,
        prompt_tokens=8192,
        output_tokens=3600,
        prefill_ms_per_instance=210.0,
        decode_batch_per_instance=64,
        decode_tpot_ms=11.0,
        kv_bytes_per_token_per_layer=1152,
    )
    plan_1p2d = optimize_pd_cluster_split(long_decode_spec)
    assert plan_1p2d.n_prefill == 1
    assert plan_1p2d.n_decode == 2

    slow_tcp_mha = PDWorkloadHardwareSpec(
        total_gpus=16,
        gpus_per_prefill=8,
        gpus_per_decode=8,
        prompt_tokens=16384,
        output_tokens=256,
        kv_bytes_per_token_per_layer=16384,
        nics_per_8gpu_node=1,
        per_nic_gbps=10.0,
        colocated_goodput_req_per_s=2.5,
    )
    plan_slow = optimize_pd_cluster_split(slow_tcp_mha)
    assert not plan_slow.beats_colocated
    assert plan_slow.rdma_cap_req_s < 0.15

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"PD disaggregation probe passed in {elapsed_ms:.1f} ms "
        f"(2P1D={plan_fast.system_goodput_req_s:.2f} req/s, handoff "
        f"{plan_fast.serial_handoff_ms:.1f} -> {plan_fast.pipelined_exposed_handoff_ms:.2f} ms; "
        f"1P2D on long output; slow-TCP MHA falsified)"
    )


if __name__ == "__main__":
    run_falsification_probe()
