<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Compiler runtime

- [Hot-Rebind Live Serving Code by Hardware Binding Radius with Synchronized Multi-Graph Recapture](in-process-binding-radius-hot-reload.md): Classifying serving-engine edits by their hardware binding radius lets resident GPU workers update host-read scheduler policies in under 0.1 seconds and swap graphed Python or kernel callables in 1.5 to 5.6 seconds without reloading multi-hundred-gigabyte checkpoints. Synchronizing target and speculative device-graph recapture under copy-in Custom…
- [Align Static Device-Graph Batch Buckets to Traffic Quantiles and Share Graph Pool Lifetimes](workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md): Capturing CUDA, HIP, or MACA Graphs across dense linear batch sizes wastes gigabytes of HBM and tens of seconds of startup time, while coarse power-of-two buckets pad 35-request batches up to 64 and burn up to 45% extra matrix-engine compute. Optimizing bucket boundaries by dynamic programming over the empirical batch-size distribution, chaining buckets…
