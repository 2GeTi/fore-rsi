<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Confidence-Pruned Draft Trees, MoE Width Scaling, and Multi-Round Rejection

Companion runnable reference and sub-second falsification probe for [expected-speedup-adaptive-draft-trees-and-fused-rejection.md](../expected-speedup-adaptive-draft-trees-and-fused-rejection.md):

- [adaptive_draft_tree.py](./adaptive_draft_tree.py): Dynamic cumulative-confidence tree pruner (`select_dynamic_confidence_tree`), dense-ridge and sparse-MoE unique-expert-aware batch width optimizer (`optimal_batch_tree_budget`), multi-rank DP+EP lockstep fast-path vote auditor (`coordinate_dp_speculative_lockstep`), and exact multi-round sibling residual rejection verifier (`verify_multi_round_tree_lossless`).
- [verify_probe.py](./verify_probe.py): Sub-second CPU verification probe checking depth-vs-breadth confidence adaptation, high-batch dense taper to $W=1$, sparse-MoE $B=8$ narrow-chain crossover ($W^\star \le 5$ beating $W=24$), DP collective split-deadlock prevention on mixed greedy/non-greedy ranks, and $<10^{-14}$ multi-sibling residual distribution exactness.
