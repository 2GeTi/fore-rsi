<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Bound Operator and Memory-Traffic Headroom with Roofline Analysis

Before rewriting GPU kernels, fusing operators, or restructuring KV/state transfers, compare each stage's actual FLOPs and HBM/interconnect byte traffic against the accelerator's peak compute, peak bandwidth, and kernel-launch floor. Roofline analysis separates genuinely underutilized operators from stages already running near silicon saturation—while clarifying when concurrency shifts an operation from memory-bound to compute-bound.

## Motivation

Measured operator duration alone cannot tell whether a stage is slow because of poor implementation or because it already saturates hardware. A decode attention or recurrent-state kernel taking 40 us per layer may look expensive in a profiler trace, yet if it already streams KV/state bytes at 85% of peak HBM bandwidth, low-level tiling tweaks can recover at most a few percent unless an algorithmic or layout change reduces total bytes moved. Conversely, a small-batch MoE or projection kernel running at 12% of peak bandwidth and 5% of peak Tensor Core TFLOPS signals severe padding waste, uncoalesced loads, or launch overhead with large speedup potential.

Applying Roofline indiscriminately is equally misleading: end-to-end serving bottlenecks governed by scheduler queueing, prefix-cache hit rates, speculative draft acceptance probabilities, or host event-loop serialization are not determined by single-kernel FLOP/byte ratios and require queueing, hit-rate, or critical-path analysis instead.

## Principles and Analysis

For an accelerator with peak sustained throughput `P_peak` (FLOP/s), peak memory or link bandwidth `BW_peak` (Byte/s), and minimum launch/dispatch latency `t_launch`, an operation performing `W` FLOPs while transferring `Q` bytes across HBM (or an interconnect link) has arithmetic intensity `I = W / Q` (FLOP/Byte) and hardware ridge point `I_ridge = P_peak / BW_peak`:

```text
T_floor = max(t_launch, Q / BW_peak, W / P_peak)
```

Three regimes follow directly from `(W, Q, t_launch)`:

1. Launch- or latency-bound (`max(Q / BW_peak, W / P_peak) <= t_launch`): tiny elementwise, norm, RoPE, router, or metadata kernels at `C=1` pay `2–6 us` of dispatch/launch floor regardless of arithmetic speed; only multi-op fusion or CUDA Graph capture reduces wall time.
2. Bandwidth-bound (`I < I_ridge` and `Q / BW_peak > t_launch`): single-stream (`C=1`) weight-streaming GEMVs, paged KV reads, recurrent-state updates, and cross-GPU collectives are governed by `Q`. Speedups require reading/writing fewer bytes (eliminating intermediate HBM round-trips, compacting precision/scales, reusing registers/SRAM, or caching prefixes) or improving effective bandwidth utilization toward `BW_peak`.
3. Compute-bound (`I >= I_ridge` and `W / P_peak > t_launch`): prefill GEMMs, large-batch projections, and high-concurrency (`C=N`) verification batches are governed by `W` and Tensor Core utilization. Speedups require reducing wasted FLOPs (removing batch padding, bounding speculative draft depth at high concurrency, or skipping redundant tokens) or selecting higher-throughput MMA tile/precision paths.

## Method

1. Record hardware constants once for the active chip SKU: peak Tensor Core TFLOPS for the active dtype (`BF16`, `FP8`, `INT8`), peak HBM bandwidth (`GB/s`), inter-GPU NVLink/PCIe unidirectional bandwidth when multi-GPU is in scope, and `I_ridge = P_peak / BW_peak`.
2. For a target operator or fused stage at concrete shapes `(B, S, H, ...)`, count compulsory bytes `Q_min` (weights + active KV/recurrent state + input/output activations) vs actual implementation bytes `Q_impl` (including materialized temporaries, `.contiguous()` copies, FP32 logit casts, or routing permutation buffers), alongside active FLOPs `W`.
3. Measure steady-state latency `T_meas` on exact model shapes and compute achieved utilization (`(Q_min / T_meas) / BW_peak` in bandwidth-bound regimes, or `(W / T_meas) / P_peak` in compute-bound regimes). Prioritize stages with both a meaningful end-to-end time share and a large gap between `T_meas` and `T_floor` (or where `Q_impl >> Q_min`).
4. Check regime transitions across target concurrencies (`C=1` vs `C=N`): an optimization that trades extra FLOPs to save latency at `C=1` (such as speculative verification or redundant recomputation) flips into a throughput regression once `B` crosses `I_ridge` unless adapted dynamically by active batch size.

## Results and Boundaries

Roofline bounds apply to device kernels, cross-operator fusions, KV/state memory traffic, and collective communication when steady-state device execution is on the exposed critical path. They do not capture asynchronous overlap across independent streams (use [critical-path reconstruction](latency-critical-paths.md)), request arrival queueing and chunked-prefill head-of-line interference, cache eviction policies, or speculative acceptance rates—combine Roofline bounds for step cost with queueing or probabilistic models when a change spans both kernel execution and engine scheduling.

## References

- [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785): foundational arithmetic-intensity and ridge-point formulation.
- [NERSC Roofline Performance Model Guide](https://docs.nersc.gov/tools/performance/roofline/): empirical GPU HBM and Tensor Core ceiling calibration.
