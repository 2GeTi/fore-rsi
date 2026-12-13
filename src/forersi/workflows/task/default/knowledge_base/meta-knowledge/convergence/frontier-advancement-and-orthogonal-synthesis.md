<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Advance Leading Frontier Nodes and Synthesize Orthogonal Gains

Structure parallel exploration as a cumulative directed acyclic graph (DAG) rather than disconnected single-step trials from baseline `#0`. Branch new directions from the strongest compatible `mature` node on the frontier, and proactively combine orthogonal `mature` improvements into unified child nodes so independent wins compound and hidden interactions surface early.

## Motivation

When multiple exploration groups work in parallel, the path of least resistance for each group is to fork cleanly from unmodified baseline `#0`, test one isolated idea, and repeat from `#0` on the next round. After ten explorations, the pool ends up as a flat star graph: branch `#2` gained 14% from scheduling, branch `#4` gained 11% from memory layout, branch `#6` gained 9% from kernel fusion, yet no single checkout delivers more than 14%. Worse, two wins measured separately against `#0` frequently interact once combined—sometimes multiplying super-linearly (for example, shrinking KV memory unlocks larger batch sizes for the scheduler), and other times cannibalizing the same slack or breaking an implicit invariant. Leaving compatible `mature` branches unmerged until the end of the budget forfeits compounding gains and hides integration conflicts when little time remains to resolve them.

Warning signs of frontier stagnation and anti-collision fragmentation are easy to spot in `report.md` and the lineage graph: multiple `mature` nodes sit on separate leaves while new proposals keep selecting `["0"]` as their sole parent; or parallel workgroups carve a single system into 8–9 tiny local submodules (including `<2%` peripheral paths like input parsing or formatting) solely to avoid touching active teammates' files rather than attacking dominant bottlenecks with distinct mechanisms and consolidating onto one trunk.

## Principles and Judgment

Once a `mature` node improves a dominant component, the system's bottleneck profile shifts. A stage that previously accounted for 20% of runtime on `#0` may account for 35% on top of a faster frontier parent, while an optimization that helped `#0` may become redundant on the frontier. Building directly on the leading `mature` checkout keeps bottleneck attribution current and ensures every new experiment tests marginal value on top of the best known state.

Parallel workgroups should orthogonalize by hypothesis, operating regime, or cohesive pipeline stage—never by slicing a codebase into tiny peripheral files:

- Multiple workgroups may attack the same dominant bottleneck (`f >= 20%`) simultaneously when testing genuinely distinct mechanisms, algorithmic trade-offs, or cross-stage designs; retreating to a `<2-3%` peripheral module just to avoid file overlap wastes compute and fragments the codebase.
- Default to the strongest compatible `mature` branch when investigating or optimizing a complementary stage.
- Bank verified component or architectural stepping stones (`adopted_conditions=[]`) into `mature` immediately when a branch builds a clean higher-ceiling subsystem, component solver, or fast-evaluation foundation before every sibling component is combined to surpass the composite global score—keeping its checkout alive in `workspaces/` without overwriting `best_value` so multi-parent synthesis can combine component breakthroughs cleanly.
- Consolidate compatible diverged `mature` branches (both metric leaders and `adopted_conditions=[]` foundation stepping stones) in a multi-parent synthesis (`parent_exploration_ids` listing all merged parents) promptly rather than letting isolated leaves multiply indefinitely.
- Return to baseline `#0` (or an earlier ancestor) only when cleanly isolating an alternative mechanism that directly conflicts with changes on the current frontier leader, or when diagnosing an unexpected regression introduced along a branch.

## Practice

1. Before proposing a new direction, inspect `report.md` (all nodes, parent lineages, and side-by-side measurements) and read the records and diffs of current `mature` branches to see which branch leads overall and whether compatible `mature` improvements remain unmerged.
2. When unmerged orthogonal `mature` nodes exist, prioritize a frontier synthesis proposal: name all contributing `mature` parents in `parent_exploration_ids`, inspect their code diffs for overlapping files, invariants, or configuration interactions, merge them cleanly into a fresh isolated workspace without mutating any parent checkout, and run local pre-flight checks before requesting evaluation.
3. Evaluate a synthesis node against both `#0` and its strongest parent across the target conditions so the report distinguishes genuine compounding from neutral overlap or negative interference.
4. If a synthesis underperforms its strongest parent, diagnose the interaction rather than discarding the combination blindly—often a single shared threshold, buffer size, or schedule budget needs recalibration once both mechanisms run together.

## Boundaries and Exceptions

Do not bundle unverified speculative tweaks into a frontier synthesis: combine already-evidenced `mature` branches first so any unexpected behavior is attributable to their interaction rather than untested new code. Likewise, do not force-merge branches that solve the exact same bottleneck through mutually exclusive designs (such as two competing replacement algorithms for the same solver step); compare competing alternatives cleanly first, adopt the superior one onto the frontier, and synthesize orthogonal improvements on top of it.

## Examples and References

In an optimization run where branch `#1` cuts request preparation overhead by 15% on the host and branch `#3` speeds up device attention kernels by 18%, neither branch alone reaches a +30% target stop condition, and host preparation actually becomes a tighter bottleneck once device kernels speed up. Synthesizing `["1", "3"]` into `#4` eliminates the host feed bottleneck unlocked by faster kernels and reaches +36% end-to-end throughput in one validation run. In multi-objective tasks (such as throughput versus accuracy or latency versus memory), keeping distinct Pareto-optimal `mature` nodes on the frontier lets synthesis combine a speed-improving branch with a quality-preserving calibration branch to dominate `#0` on both axes.
