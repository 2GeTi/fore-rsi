# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Roofline ceiling calculator and async DAG critical-path slack / interval-union analyzer.

Attribution flow:
    execution spans + DAG edges + (FLOPs, Bytes) --> Roofline floor & regime per span
                                                 --> dag_longest_path slack & realistic E2E gain
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ExecutionSpan",
    "HardwareSpec",
    "SpanAttribution",
    "attribute_bottlenecks",
    "dag_longest_path",
    "interval_union_duration",
]


@dataclass(frozen=True, slots=True)
class HardwareSpec:
    """Peak compute, sustained bandwidth, and kernel dispatch floor of target hardware."""

    name: str
    peak_flops_per_s: float
    mem_bandwidth_bytes_per_s: float
    launch_floor_s: float = 3.0e-6

    @property
    def ridge_intensity(self) -> float:
        """Return operational FLOP/byte ridge point `pi_peak / beta_mem`."""
        return self.peak_flops_per_s / self.mem_bandwidth_bytes_per_s


@dataclass(frozen=True, slots=True)
class ExecutionSpan:
    """Measured async trace span with operation counts and causal predecessor IDs."""

    name: str
    start_s: float
    end_s: float
    flops: float
    bytes_moved: float
    predecessors: tuple[str, ...] = ()

    @property
    def duration_s(self) -> float:
        """Return observed span wall duration in seconds."""
        return self.end_s - self.start_s


@dataclass(frozen=True, slots=True)
class SpanAttribution:
    """Combined Roofline and DAG critical-path headroom diagnosis for one span."""

    name: str
    duration_ms: float
    flat_sum_share: float
    exclusive_e2e_ceiling_ms: float
    roofline_floor_ms: float
    hardware_utilization: float
    regime: str
    realistic_e2e_gain_ms: float


def interval_union_duration(intervals: Sequence[tuple[float, float]]) -> float:
    """Compute exact union measure of potentially overlapping [start, end] intervals."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    total = 0.0
    cur_s, cur_e = ordered[0]
    for nxt_s, nxt_e in ordered[1:]:
        if nxt_s <= cur_e:
            cur_e = max(cur_e, nxt_e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = nxt_s, nxt_e
    total += cur_e - cur_s
    return total


def dag_longest_path(
    spans: Sequence[ExecutionSpan],
    *,
    override_durations: Mapping[str, float] | None = None,
) -> float:
    """Compute exact critical-path makespan across causal DAG dependencies."""
    by_name = {s.name: s for s in spans}
    memo: dict[str, float] = {}

    def finish_time(name: str) -> float:
        if name in memo:
            return memo[name]
        span = by_name[name]
        dur = (
            override_durations[name]
            if (override_durations and name in override_durations)
            else span.duration_s
        )
        pred_finish = max((finish_time(p) for p in span.predecessors), default=0.0)
        memo[name] = pred_finish + dur
        return memo[name]

    return max((finish_time(s.name) for s in spans), default=0.0)


def attribute_bottlenecks(
    hw: HardwareSpec,
    spans: Sequence[ExecutionSpan],
) -> list[SpanAttribution]:
    """Rank spans by realistic end-to-end gain combining DAG slack and Roofline physics."""
    base_e2e = dag_longest_path(spans)
    flat_sum = sum(s.duration_s for s in spans)
    results: list[SpanAttribution] = []

    for span in spans:
        t_comp = span.flops / hw.peak_flops_per_s
        t_mem = span.bytes_moved / hw.mem_bandwidth_bytes_per_s
        t_floor = max(t_comp, t_mem, hw.launch_floor_s)
        intensity = span.flops / max(1.0, span.bytes_moved)

        if max(t_comp, t_mem) <= 1.5 * hw.launch_floor_s:
            regime = "launch_latency_bound"
        elif intensity < hw.ridge_intensity:
            regime = "memory_bandwidth_bound"
        else:
            regime = "compute_alu_bound"

        util = min(1.0, t_floor / max(1e-12, span.duration_s))
        e2e_if_zero = dag_longest_path(spans, override_durations={span.name: 0.0})
        excl_ceiling = max(0.0, base_e2e - e2e_if_zero)
        e2e_at_roofline = dag_longest_path(
            spans,
            override_durations={span.name: min(span.duration_s, t_floor)},
        )
        realistic_gain = max(0.0, base_e2e - e2e_at_roofline)

        results.append(
            SpanAttribution(
                name=span.name,
                duration_ms=span.duration_s * 1e3,
                flat_sum_share=span.duration_s / max(1e-12, flat_sum),
                exclusive_e2e_ceiling_ms=excl_ceiling * 1e3,
                roofline_floor_ms=t_floor * 1e3,
                hardware_utilization=util,
                regime=regime,
                realistic_e2e_gain_ms=realistic_gain * 1e3,
            )
        )

    return sorted(
        results,
        key=lambda r: (r.realistic_e2e_gain_ms, r.exclusive_e2e_ceiling_ms),
        reverse=True,
    )
