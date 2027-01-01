<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Kernel design

- [Single-Pass Epilogue Fusion, Dual-Constraint Occupancy Staggering, and Persistent Stream-K Scheduling Eliminate HBM and Wave Cliffs](layout-aware-operator-fusion-and-persistent-tile-scheduling.md): Unfused normalization, multi-stream hyper-connection, and quantization chains bounce identical activation tensors back and forth across HBM, while exceeding half-CU shared-memory or register budgets and assigning output tiles statically across compute units trigger 2x wave serialization cliffs. Fusing memory-bound producer-consumer chains in registers…
