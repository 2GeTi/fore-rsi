<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Speculative decoding

- [Multi-Step Device-Cycle Draft Graphs, Vocabulary Pruning, and Lockstep LM-Head Gathers Cut Speculative Overhead](device-cycle-graphs-and-draft-vocabulary-pruning.md): Launching $K$ separate Python host steps, projecting hidden states across a 152,000-token vocabulary on every draft step, or triggering mid-traffic lazy graph captures and full-ring output reductions makes multi-step speculative drafting nearly as slow as target decoding. Unrolling $K$-step device-resident draft graphs with read-only sparse-attention seed…
- [Confidence-Pruned Draft Trees, MoE-Aware Width Scaling, and Fused Multi-Round Rejection Maximize Speculative Speedup](expected-speedup-adaptive-draft-trees-and-fused-rejection.md): Fixed-shape speculative draft trees waste verification compute on low-probability branches when context is deterministic and overflow both Tensor-Core ridge budgets and sparse-MoE unique-expert HBM reads as active batch size $B$ rises. Ranking candidate tree nodes by cumulative path confidence, tapering verification width $W^\star(B)$ dynamically against…
