# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `roofline_dag.py`."""

from __future__ import annotations

import time

import numpy as np
from roofline_dag import (
    ExecutionSpan,
    HardwareSpec,
    attribute_bottlenecks,
    dag_longest_path,
    interval_union_duration,
)


def run_falsification_probe() -> None:
    """Verify overlapped comm 0.0 ms E2E ceiling, compute saturation, and memory-bound ranking."""
    started = time.perf_counter()

    gpu = HardwareSpec("Accel-300T", peak_flops_per_s=300e12, mem_bandwidth_bytes_per_s=3.0e12)
    assert np.isclose(gpu.ridge_intensity, 100.0)

    spans = [
        ExecutionSpan("prep", 0.0, 0.0010, flops=20e9, bytes_moved=2.5e9, predecessors=()),
        ExecutionSpan(
            "dense_proj", 0.0010, 0.0050, flops=1110e9, bytes_moved=2.0e9, predecessors=("prep",)
        ),
        ExecutionSpan(
            "bg_all_to_all", 0.0010, 0.0048, flops=1e9, bytes_moved=4.0e9, predecessors=("prep",)
        ),
        ExecutionSpan(
            "unfused_norm_rope",
            0.0050,
            0.0086,
            flops=12e9,
            bytes_moved=2.4e9,
            predecessors=("dense_proj", "bg_all_to_all"),
        ),
    ]

    flat_sum_ms = sum(s.duration_s for s in spans) * 1e3
    union_busy_ms = interval_union_duration([(s.start_s, s.end_s) for s in spans]) * 1e3
    true_e2e_ms = dag_longest_path(spans) * 1e3
    assert np.isclose(flat_sum_ms, 12.4)
    assert np.isclose(union_busy_ms, 8.6)
    assert np.isclose(true_e2e_ms, 8.6)

    ranked = attribute_bottlenecks(gpu, spans)
    by_name = {r.name: r for r in ranked}
    assert by_name["bg_all_to_all"].flat_sum_share > 0.30
    assert by_name["bg_all_to_all"].exclusive_e2e_ceiling_ms == 0.0
    assert np.isclose(by_name["dense_proj"].exclusive_e2e_ceiling_ms, 0.2)
    assert by_name["dense_proj"].hardware_utilization > 0.90
    assert ranked[0].name == "unfused_norm_rope"
    assert ranked[0].regime == "memory_bandwidth_bound"
    assert ranked[0].realistic_e2e_gain_ms > 2.7

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Roofline & DAG probe passed in {elapsed_ms:.1f} ms "
        f"(top target={ranked[0].name}, realistic gain={ranked[0].realistic_e2e_gain_ms:.2f} ms)"
    )


if __name__ == "__main__":
    run_falsification_probe()
