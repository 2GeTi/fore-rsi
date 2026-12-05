<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Screen Hypotheses with Fast Slices While Guarding Against Proxy Drift

When full task evaluation is expensive relative to implementing or formulating a hypothesis, validate new ideas in stages: start with a fast, representative slice or controlled probe (`reference` status) to catch crashes, regressions, and dead ends cheaply, then promote promising candidates in place (`advance_experiment`) to full task evaluation (`valid` status). Pair fast screening with explicit checks that the proxy workload preserves the governing mechanism so speed never comes at the expense of truth.

## Motivation

Long-horizon tasks often pair rapid idea generation with multi-minute or multi-hour evaluations—such as multi-concurrency serving benchmarks, multi-epoch training runs, or high-resolution physical simulations. Without staged screening, teams fall into one of two opposite traps. In the first trap, every unverified hypothesis or multi-parameter sweep is submitted straight to the full evaluation suite: syntax edge cases, numerical instabilities, and flawed mechanisms occupy shared GPUs or cluster nodes for half an hour apiece, starving sibling branches and shrinking the number of distinct ideas tested within the time budget. In the second trap, agents optimize a convenient micro-benchmark or tiny synthetic input in isolation, celebrate large proxy speedups, and only discover late—or fail to check at all—that full-scale contention, cache pressure, or accuracy degradation erases the gain on the real task.

Clear signals show when staged screening or fidelity discipline is missing: the experiment queue backs up behind unscreened full-suite runs or bundled parameter grids; cold environment setup, container rebuilds, or model reloads consume more wall-clock time than the timed measurement window itself; or branches cite exploratory `reference` numbers as final task wins without running comparable `valid` evaluations.

## Principles and Judgment

Staged evaluation maximizes expected verified progress per unit of compute. Most defective implementations and invalid hypotheses fail visibly on a single representative condition, a shorter steady-state window after warmup, or a standalone module harness costing a fraction of full evaluation time. Filtering out 70% of non-viable attempts in 30-90 seconds frees shared capacity so genuinely promising candidates receive full, rigorous validation quickly.

At the same time, a fast slice is an informative filter only when it preserves the active bottleneck and correctness invariants of the target regime (proxy fidelity):

- A single-kernel micro-benchmark tests compute and memory efficiency for exact production tensor shapes, but cannot capture end-to-end request scheduling, cache eviction, or multi-rank communication contention.
- A short-horizon training or solver run exposes gradient explosion, NaNs, and early convergence slope, but can favor overly aggressive step sizes that plateau or diverge later.

Keep the epistemic boundary strict: `reference` measurements decide whether an idea deserves promotion or falsification, whereas only `valid` measurements under the task's full comparable workload and quality constraints can justify formal condition adoption or whole-task stop conditions.

## Practice

1. Eliminate non-measurement overhead first: reuse native host virtual environments, persistent compiler/JIT caches, shared repository worktrees, and already-loaded warm services (resetting request or state caches between conditions when apples-to-apples) before cutting measurement fidelity.
2. For an unscreened mechanism, local algorithm change, or empirical sensitivity question, specify the smallest decisive `reference` check that exercises realistic shapes, distributions, and correctness checks—testing one clear hypothesis rather than a Cartesian grid of parameters.
3. Verify numerical parity, error rates, and quality invariants alongside speed or loss on the fast slice so broken shortcuts (such as silently dropped tokens, truncated iterations, or relaxed tolerances) are rejected immediately.
4. When a `reference` slice demonstrates a clear gain beyond noise, promote the same exploration item in place via `advance_experiment` (or combine compatible verified checkouts first) to run full `valid` evaluation against baseline `#0`. When a slice cleanly falsifies the mechanism, retire the branch and record why it failed without spending full-suite budget.

## Boundaries and Exceptions

Skip extra slice stages and run the full `valid` evaluation directly in three situations: when establishing root baseline `#0`; when the full evaluation itself already completes quickly (for example under one to two minutes on warm infrastructure); or when the hypothesized effect physically exists only at full scale—such as tail-latency queuing under peak concurrency, memory fragmentation over long sequences, distributed collective scaling across all ranks, or late-stage annealing behavior. Never treat a `reference` proxy improvement as proof of a final gain when scale-dependent contention or quality trade-offs remain untested.

## Examples and References

When testing a fused attention-projection kernel in a serving engine whose full three-workload benchmark takes 18 minutes, running a 45-second standalone parity and shape-matched latency check followed by a 2-minute single-concurrency slice catches shape-padding regressions in under 3 minutes; once the slice confirms a 19% throughput gain with identical outputs, advancing the node in place to the 18-minute `valid` suite confirms the task-wide improvement cleanly. Conversely, in a distributed PDE solver where communication overlap only activates across 8 ranks on large grids, testing on 1 rank with a tiny grid hides network contention entirely and must instead be screened on a short multi-rank step window at target grid dimensions.
