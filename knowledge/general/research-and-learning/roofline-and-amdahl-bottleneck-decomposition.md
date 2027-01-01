<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Roofline Ceilings and Critical-Path Interval Unions Expose True Optimization Headroom

Summing per-operator kernel durations in an asynchronous or multi-stream system double-counts overlapped work and sends engineers chasing off-critical-path operators whose 2x speedup yields 0% end-to-end gain. Projecting each stage onto the hardware Roofline ceiling $\min(\pi_{\text{peak}}, \beta_{\text{mem}} \cdot I)$ and attributing end-to-end latency strictly along the critical-path DAG interval union bounds the exact maximum wall-clock speedup before implementation begins.

## Background and Motivation

Two attribution errors derail performance campaigns across compilers, databases, training loops, and inference engines. First, profilers often print a flat table sorting operators by cumulative GPU or CPU time across all threads and streams. When a 12 ms communication collective on stream B runs concurrently behind a 15 ms dense matrix multiplication on stream A, summing the flat table reports 27 ms of work and tempts an engineer to cut the 12 ms collective in half, only to watch wall-clock step latency stay frozen at 15 ms [2].

Second, even when an operator truly sits on the critical path, optimizing its instruction count when it already runs at 88% of peak HBM memory bandwidth yields near-zero speedup, whereas reducing bytes transferred or fusing an adjacent memory pass cuts latency immediately. Combining Williams, Waterman, and Patterson's Roofline bound [1] with Amdahl's and Graham's critical-path decomposition [3, 4] prevents both dead ends upfront.

## Applicability

Run Roofline and critical-path interval-union attribution before committing engineering time to any kernel, query, network, or compiler optimization:

```text
Trace intervals [t_start, t_end] + bytes/FLOPs --> DAG critical-path sink share f_crit
                                               --> Roofline headroom (1 - u_hw) --> Max net E2E gain
```

This analysis applies equally to multi-stream GPU execution, async asyncio/Tokio microservice DAGs, parallel build pipelines, and CPU vectorized loops. Only when a single synchronous thread executes every stage serially with zero background I/O or multi-stream overlap does flat operator-time summation match critical-path attribution.

## Principles and Analysis

### Hardware Roofline Bound and Ridge-Point Regime Classification

Let a processor supply effective peak compute throughput $\pi_{\text{peak}}$ (in FLOP/s or ops/s for the active instruction precision) and sustained memory or interconnect bandwidth $\beta_{\text{mem}}$ (in bytes/s). For an operator executing $W$ floating-point operations while transferring $Q$ non-cached bytes across the bottleneck memory hierarchy, define its operational arithmetic intensity $I = W / Q$ (FLOP/byte). The attainable throughput $P_{\text{max}}(I)$ and minimum physical execution time $T_{\text{floor}}(W, Q)$ satisfy [1]:

$$
P_{\text{max}}(I) = \min\left(\pi_{\text{peak}},\; \beta_{\text{mem}} \cdot I\right), \qquad T_{\text{floor}}(W, Q) = \max\left(\frac{W}{\pi_{\text{peak}}},\; \frac{Q}{\beta_{\text{mem}}} + T_{\text{launch}}\right)
$$

Here $T_{\text{launch}}$ captures fixed dispatch or synchronization latency when $W$ and $Q$ are tiny (latency-bound small batches). The hardware ridge point $I_{\text{ridge}} = \pi_{\text{peak}} / \beta_{\text{mem}}$ divides all kernels into three distinct physical regimes with non-interchangeable remedies:

| Regime Condition | Active Physical Bottleneck | Effective Levers | Futile Levers (Zero Gain) |
| --- | --- | --- | --- |
| $W, Q$ tiny ($T_{\text{obs}} \approx T_{\text{launch}}$) | Dispatch / barrier latency | Graph capture, batching, persistent loops | Vectorizing ALU instructions |
| $I < I_{\text{ridge}}$ | Memory or network bandwidth $\beta_{\text{mem}}$ | Kernel fusion, quantization, cache tiling (cut $Q$) | Higher-FLOP math tricks at fixed $Q$ |
| $I > I_{\text{ridge}}$ | Compute ALU / Tensor Core $\pi_{\text{peak}}$ | Lower-precision tensor instructions, algorithmic FLOP reduction (cut $W$) | Shrinking HBM reads alone |

Given observed operator duration $T_{\text{obs}}$, the hardware utilization ratio $u_{\text{hw}} = T_{\text{floor}}(W, Q) / T_{\text{obs}} \in (0, 1]$ bounds the maximum local speedup factor of that operator without changing $W$ or $Q$ to at most $1 / u_{\text{hw}}$.

### Critical-Path DAG Attribution Versus Overlapped Sum Illusion

Model one end-to-end request or iteration as a directed acyclic graph $G = (V, E)$ of execution spans, where vertex $v \in V$ starts at $s_v$, finishes at $e_v = s_v + d_v$, and edges $(u, v) \in E$ represent true causal dependencies (stream program order, CUDA events, futures/awaits, or lock handoffs) requiring $s_v \ge e_u$. The true end-to-end wall-clock latency $T_{\text{e2e}}$ equals the longest path in $G$ (or, for active device busy time vs idle bubbles, the measure of the interval union $\bigcup_{v \in V} [s_v, e_v]$):

$$
T_{\text{e2e}} = \max_{\text{path } \mathcal{P} \text{ in } G} \sum_{v \in \mathcal{P}} d_v \le \sum_{v \in V} d_v
$$

Crucially, shrinking vertex $v$'s duration from $d_v$ to $d_v - \Delta$ reduces $T_{\text{e2e}}$ strictly up to the slack $S_v$ of the second-longest parallel branch bypassing $v$. Specifically, let $L_{\text{with}}(v)$ denote the longest path through $v$ and $L_{\text{without}}(v)$ denote the longest path in $G \setminus \{v\}$ (or with $d_v \leftarrow 0$). Even a hypothetical optimization driving $d_v \to 0$ (100% local elimination) achieves an end-to-end wall-clock reduction capped strictly by the true critical-path exclusive sink share $f_{\text{excl}}(v)$:

$$
\Delta T_{\text{e2e}}^{\max}(v) = T_{\text{e2e}} - L_{\text{without}}(v), \qquad \text{Speedup}_{\text{e2e}}(v, \alpha) = \frac{T_{\text{e2e}}}{\max\left(L_{\text{without}}(v),\; L_{\text{with}}(v) - (1 - \frac{1}{\alpha}) d_v\right)}
$$

Whenever a parallel overlapped branch satisfies $L_{\text{without}}(v) = T_{\text{e2e}}$, vertex $v$ has zero exclusive critical-path share ($\Delta T_{\text{e2e}}^{\max}(v) = 0$) despite occupying tens of milliseconds in a flat profiler summary.

## Method and Implementation

The companion directory packages the combined Roofline regime classifier, interval-union busy-time calculator, and DAG longest-path slack analyzer in [roofline_dag.py](./roofline-and-amdahl-bottleneck-decomposition/roofline_dag.py) alongside its multi-stream overlap falsification probe in [verify_probe.py](./roofline-and-amdahl-bottleneck-decomposition/verify_probe.py). The core critical-path and Roofline floor calculations below bound the maximum realistic end-to-end gain of any candidate span [1, 2]:

```python
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ExecutionSpan:
    """Measured async trace span with operation counts and causal predecessor IDs."""

    name: str
    duration_s: float
    flops: float
    bytes_moved: float
    predecessors: tuple[str, ...] = ()


def roofline_floor_seconds(
    span: ExecutionSpan,
    *,
    peak_flops_per_s: float,
    mem_bandwidth_bytes_per_s: float,
    launch_floor_s: float = 3.0e-6,
) -> float:
    """Compute minimum physical duration `max(W / pi_peak, Q / beta_mem, T_launch)`."""
    return max(
        span.flops / peak_flops_per_s,
        span.bytes_moved / mem_bandwidth_bytes_per_s,
        launch_floor_s,
    )


def dag_longest_path(
    spans: Sequence[ExecutionSpan],
    *,
    override_durations: Mapping[str, float] | None = None,
) -> float:
    """Compute exact critical-path makespan across causal DAG dependencies."""
    by_name = {s.name: s for s in spans}
    memo: dict[str, float] = {}

    def finish(name: str) -> float:
        if name not in memo:
            sp = by_name[name]
            dur = (
                override_durations.get(name, sp.duration_s) if override_durations else sp.duration_s
            )
            memo[name] = max((finish(p) for p in sp.predecessors), default=0.0) + dur
        return memo[name]

    return max((finish(s.name) for s in spans), default=0.0)
```

Run the standalone falsification probe to confirm that an overlapped communication stream occupying 30.6% of flat profiler time has 0.0 ms end-to-end speedup ceiling, while ranking by DAG slack plus Roofline floor isolates the true 2.8 ms memory-bound target:

```bash
python3 knowledge/general/research-and-learning/roofline-and-amdahl-bottleneck-decomposition/verify_probe.py
```

## Experimental Setup

Williams, Waterman, and Patterson [1] validated the Roofline model across four multicore and accelerator architectures, while Curtsinger and Berger [2] demonstrated across C and C++ server applications such as SQLite, Memcached, and PARSEC through causal profiling (`Coz`) that flat profiler hot spots frequently sit off the critical path or run alongside parallel slack that absorbs local speedups.

### Baseline Credibility and Conditional Premises

Two physical measurement traps corrupt naive Roofline plots. First, quoting datasheet theoretical boost-clock TFLOP/s and theoretical pin bandwidth instead of running a 2-second empirical GEMM and triad micro-ceiling on the target machine overstates attainable ceilings by 15% to 35% under thermal power throttling or ECC/RAS overhead. Second, counting algorithmic tensor size instead of physical hardware memory traffic ignores L2 cache evictions and read-for-ownership writes, making a cache-thrashing kernel look spuriously low-bandwidth. Always calibrate $\pi_{\text{peak}}$ and $\beta_{\text{mem}}$ with a local saturating benchmark on the exact host first.

## Results and Boundaries

Joint DAG critical-path and Roofline attribution prevents wasted optimization cycles across three recurring systems illusions:

| Observed Profiler Pattern | Naive Flat-Table Decision | DAG + Roofline Verdict | Actual Wall-Clock Outcome |
| --- | --- | --- | --- |
| Overlapped 3.8 ms stream-B collective behind 4.0 ms stream-A GEMM | Optimize collective first (30.6% flat share) | $f_{\text{excl}} = 0.0$ ms (slack-masked) | 0.0% E2E gain unless stream-A shrinks too |
| Critical-path 4.0 ms GEMM at 92.5% Tensor-Core peak | Hand-tune GEMM tile schedule for days | $u_{\text{hw}} = 0.925$, max kernel gain $\le 7.5\%$ | $<0.2$ ms gain; requires quantization or pruning ($W \downarrow$) |
| Critical-path 3.6 ms unfused Norm + RoPE + Cast chain at 22% HBM | Overlooked behind larger GEMM row | $f_{\text{excl}} = 3.6$ ms, $u_{\text{hw}} = 0.22$ | Single fused pass saves 2.8 ms (-32.5% E2E) |

### Crossover When Algorithmic Data-Volume Reduction Breaks the Fixed-$Q$ Roofline

Remember that $T_{\text{floor}}(W, Q)$ bounds performance strictly while $(W, Q)$ stay fixed. Once an operator hits $u_{\text{hw}} > 0.85$ on the memory roof, local kernel tuning saturates, which is the exact signal to switch layers: fuse adjacent producers and consumers in registers so intermediate DRAM reads/writes $Q$ vanish, quantize weights/KV from BF16 to FP8/INT4 ($Q \leftarrow Q/2$ or $Q/4$), or prune redundant computation ($W \downarrow$).

## Pitfalls and Troubleshooting

### Confusing Sum of Kernel Times With Device Busy Time

Summing `cudaEventElapsedTime` across concurrent streams or summing thread CPU times across worker pools routinely exceeds wall-clock elapsed time (exceeding 100% apparent share). Always merge `[start, end]` intervals on each physical resource via `interval_union_duration` to measure true resource occupancy and idle bubble share.

### Optimizing One Branch of a Balanced Parallel Fork Alone

When branch A takes 4.0 ms and parallel branch B takes 3.8 ms, cutting branch A in half to 2.0 ms reduces end-to-end latency by only 0.2 ms (from 4.0 ms to 3.8 ms) because branch B immediately becomes the new critical path. Check `dag_longest_path` with `override_durations` upfront and co-design paired optimizations across near-tied parallel branches.

### Ignoring Tail-Tile Wave Quantization on Moderate Grids

A kernel launching 108 threadblocks onto a 104-CU/SM GPU at occupancy 1 block/CU executes wave 1 in full (104 blocks) and wave 2 at 3.8% utilization (4 blocks), doubling latency despite standard arithmetic intensity $I$. Check grid-to-SM wave divisibility (`ceil(N_blocks / (N_CU * occ))`) whenever $u_{\text{hw}} < 0.65$ on medium problem sizes.

### Reopening Off-Critical-Path Operators After Frontier Shifts

An operator with zero exclusive critical-path ceiling today (because a slower parallel branch masks it) becomes the new critical path tomorrow once the masking branch is shortened. Re-run `attribute_bottlenecks` on fresh trace intervals after every promoted milestone rather than freezing a static Day-1 bottleneck list.

## Related Work

Amdahl [3] established the serial-fraction speedup ceiling, Graham [4] bounded parallel list-scheduling makespans via critical-path length plus total work divided by processor count, Williams, Waterman, and Patterson [1] unified compute and bandwidth bounds into the visual Roofline model, and Curtsinger and Berger [2] introduced virtual-speedup causal profiling (`Coz`) to measure $\partial T_{\text{e2e}} / \partial d_v$ empirically in live multi-threaded binaries.

Within `knowledge/general/`, feed critical-path sink shares into external foraging prioritization via [epistemic-foraging-and-cross-disciplinary-domain-mastery](../research-and-learning/epistemic-foraging-and-cross-disciplinary-domain-mastery.md), use these ceilings as the $g_{\text{base}}$ feasibility gate inside [conditional-priors-and-falsification-probes](../research-and-learning/conditional-priors-and-falsification-probes.md), verify baseline profiler assumptions via [primary-source-triangulation-and-git-archaeology](../research-and-learning/primary-source-triangulation-and-git-archaeology.md), screen candidates sequentially with [anytime-valid-sequential-screening-and-proxy-calibration](../research-and-learning/anytime-valid-sequential-screening-and-proxy-calibration.md), and measure tail P99 impacts cleanly using [paired-variance-reduction-and-tail-sensitive-metrics](../validation-and-modeling/paired-variance-reduction-and-tail-sensitive-metrics.md).

## References

- [1] Samuel Williams, Andrew Waterman, and David Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," Communications of the ACM, Vol. 52, No. 4, pp. 65-76 (2009), Equation 1 attainable performance bound. [DOI: 10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)
- [2] Charlie Curtsinger and Emery D. Berger, "Coz: Finding Code that Counts with Causal Profiling," Proceedings of ACM SOSP, pp. 184-197 (2015). [DOI: 10.1145/2815400.2815409](https://doi.org/10.1145/2815400.2815409)
- [3] Gene M. Amdahl, "Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities," AFIPS Spring Joint Computer Conference, pp. 483-485 (1967). [DOI: 10.1145/1465482.1465560](https://doi.org/10.1145/1465482.1465560)
- [4] Ronald L. Graham, "Bounds on Multiprocessing Timing Anomalies," SIAM Journal on Applied Mathematics, Vol. 17, No. 2, pp. 416-429 (1969). [DOI: 10.1137/0117039](https://doi.org/10.1137/0117039)
