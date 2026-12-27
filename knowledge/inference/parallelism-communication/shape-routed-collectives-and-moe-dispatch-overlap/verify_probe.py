# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `collectives_and_overlap.py`."""

from __future__ import annotations

import time

import numpy as np
from collectives_and_overlap import (
    CollectiveHardwareProfile,
    evaluate_moe_overlap_step,
    execute_two_stage_ipc_allreduce,
    select_allreduce_protocol,
)


def run_falsification_probe() -> None:
    """Verify 1s/2s/ring crossovers, TP=2 2s exclusion, 2s exactness, and INT8 MoE overlap."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(53)
    hw8 = CollectiveHardwareProfile(num_ranks=8)

    assert select_allreduce_protocol(32 * 1024, hw8) == "ipc_1stage"
    assert select_allreduce_protocol(512 * 1024, hw8) == "ipc_2stage"
    assert select_allreduce_protocol(8 * 1024 * 1024, hw8) == "ring_or_switch"

    hw2 = CollectiveHardwareProfile(num_ranks=2)
    for size_kb in (16, 128, 1024, 2048):
        assert select_allreduce_protocol(size_kb * 1024, hw2) != "ipc_2stage"

    tensors = [rng.normal(0.0, 1.0, size=(16, 128)) for _ in range(8)]
    outs = execute_two_stage_ipc_allreduce(tensors)
    ref_sum = sum(tensors)
    for out in outs:
        assert float(np.max(np.abs(out - ref_sum))) < 1e-12

    x = rng.normal(0.0, 1.0, size=(64, 4096))
    w_sh = rng.normal(0.0, 1.0 / np.sqrt(4096.0), size=(1024, 4096))
    w_rt = rng.normal(0.0, 1.0 / np.sqrt(4096.0), size=(1024, 4096))
    rep = evaluate_moe_overlap_step(x, w_sh, w_rt)
    assert rep.speedup_ratio > 1.22
    assert rep.exposed_comm_reduction_frac > 0.45
    assert rep.rel_l2_output_error < 0.008

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Collectives & MoE-overlap probe passed in {elapsed_ms:.1f} ms "
        f"(32K->1s, 512K->2s, 8M->ring; MoE overlap speedup={rep.speedup_ratio:.2f}x, "
        f"comm_saved={rep.exposed_comm_reduction_frac:.1%})"
    )


if __name__ == "__main__":
    run_falsification_probe()
