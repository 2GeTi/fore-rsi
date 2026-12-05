<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Meta-Knowledge Index

## Bespoke Inference Specialization

- [Specialize Inference Code Across One Model, One Chip, and One Cluster State](specialization/bespoke-codesign-for-model-chip-and-cluster-state.md): Lock onto exact model dimensions, silicon roofline limits, and live cluster topology to strip general-purpose engine overhead and converge onto one customized inference codebase.

## Cross-Layer Inference Architecture

- [Design Inference Optimizations Across Kernels, Engine Scheduling, Routing, and Disaggregation](architecture/cross-layer-serving-and-disaggregation-design.md): Assign clear data, state, and control ownership across operator, engine, routing, disaggregation, and autoscaling layers, and verify that isolated stage speedups hold under full service load.

## Inference Ecosystem and Reference Sources

- [Navigate Authoritative Inference Engines, Kernel Libraries, Profilers, and Real Traces](research/inference-ecosystem-profiler-and-trace-sources.md): Locate upstream engine implementations, specialized attention/MoE/quantization kernels, vendor tuning manuals, low-overhead profilers, and realistic workload traces for the active bottleneck layer.

## Inference Profiling and Evaluation Integrity

- [Attribute Steady-State Regimes, Reuse Warm Servers, and Enforce Output Parity](evaluation/steady-state-attribution-warm-reuse-and-anti-gaming.md): Separate cold startup from steady-state prefill and decode, profile without breaking CUDA graphs, reuse persistent compiler caches and warm servers via cache flush, and verify output and accuracy parity against benchmark gaming.
