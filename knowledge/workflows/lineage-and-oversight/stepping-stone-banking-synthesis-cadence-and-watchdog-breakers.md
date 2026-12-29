<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Pair Stepping-Stone Lineage Banking and Bounded Synthesis Cadence With Primary-Evidence Watchdog Circuit Breakers

Parallel optimization teams discard verified orthogonal breakthroughs whenever strict global-best gating retires winning branches anchored on slightly older parents, yet indiscriminate multi-parent mega-merges destroy causal attribution and propagate silent defects across the lineage. Promoting verified orthogonal wins uniformly into the mature frontier alongside global highs, merging them through bounded-fan-in syntheses, and patrolling primary artifacts with deterministic Watchdog circuit breakers compounds gains safely across long campaigns.

## Motivation

In any parallel optimization graph where multiple branches advance asynchronously, two opposing failure modes erode cumulative progress.

The first failure mode is parallel-trunk eviction. Suppose Branch A anchors on parent `#19` and achieves a verified 3% reduction in a sub-component latency or tail metric, while parallel Branch B finishes first and lifts global primary throughput by 5%. If the acceptance gate requires every newly settled node to beat the brand-new global leader B outright, Branch A is retired and discarded even though its improvement over parent 19 is orthogonal to B. Future seats then waste hours rediscovering or re-implementing the exact same mechanism from scratch.

The second failure mode is synthesis pollution and rubber-stamp drift. When teams react by merging seven to nine branches at once or approving candidates from summaries alone, a single hidden defect (such as a cached-state numerical drift or a subtle buffer alias) enters the mature frontier and silently poisons every downstream descendant. Recovering from polluted trunks requires independent oversight that reads raw artifacts directly and demotes defective ancestors at the root.

## Applicability

Apply this lineage-banking, synthesis-cadence, and circuit-breaker design to any evolutionary or multi-branch engineering workflow (such as `task-default`, `task-inference`, or custom search DAGs) across serving systems, ML model training, compiler pipelines, database engines, or scientific solvers:

```text
Orthogonal win on older parent --> Promote uniformly to mature (raw split data & caveats persisted)
Unabsorbed mature branches >= 2 --> Bounded synthesis (fan-in 2..5, <= M_max active merges)
Watchdog primary-artifact audit --> Circuit-break queue bloat, rubber-stamp drift, silent KL/metric
                                    pollution (demote upstream), and stale dead-end seats
```

- Tier 1 universal invariant core: decoupling global leaderboard maxima from mature lineage retention, bounding merge fan-in to preserve causal attribution, and enforcing primary-evidence upstream demotion when an ancestor poisons descendants hold across all domains and search algorithms.
- Tier 2 recalibrated parameters: tune maximum active merges $M_{\max}$ (default 1 to 2), minimum non-merge nodes between syntheses $k_{\text{merge}}$ (default 3), maximum merge fan-in $P_{\max}$ (typically 4 to 5), and Watchdog stale-seat compaction or dwell thresholds to match session duration and module coupling.
- Tier 3 runtime and harness constraints: in ForeRSI, every candidate that clears blind review's hard anti-hack, anti-overfitting, and truthfulness red lines promotes uniformly to `mature` in `ExplorationPool` [1] with full split measurements and blind-review `followup_notes` persisted to disk, while leaderboard highs read strictly from `mature` nodes' canonical `status="valid"` measurements. `SidecarWatchdogWorkflow` then executes pool repairs (demotion, invalidation, and quota adjustments) and seat steering via `submit_watchdog_audit` [2] without editing candidate source files or ghostwriting knowledge.

## Principles and Analysis

Separating global score maxima from mature lineage preservation turns an exploration tree from a brittle single-track hill climber into a Quality-Diversity illumination archive [3, 4].

### Unified Mature Retention for Orthogonal Breakthroughs

Let $G = (V, E)$ be the exploration lineage DAG, and let $S_c(v)$ denote the verified score of node $v$ on canonical condition $c$. Standard greedy acceptance promotes $v$ only if $S_c(v) > \max_{u \in V_{\text{mature}}} S_c(u)$ for at least one condition $c$. Unified mature retention instead promotes every blind-reviewed valuable node into `mature` without artificial leader-versus-stepping-stone labels:

1. Global high or orthogonal sub-module / sub-metric win verified against $v$'s own parent $p \in \text{parents}(v)$ in raw `artifacts/` after a parallel trunk moved the global frontier.
2. Verified correctness or evaluation-fidelity bug fix (triggering upstream recalibration if earlier ancestors were bug-inflated).
3. Clean reusable infrastructure, external-floor reproduction, net-subtractive decoupling, or first-generation higher-ceiling paradigm foundation proving clean activation in raw outputs.

Because canonical leaderboards and advancement slopes read directly from `mature` nodes' raw `status="valid"` measurements (ignoring fast-screen-only `reference` entries), promoting $v$ to `mature` adds zero risk of regressing the leaderboard while preserving full objective numbers, caveats, and a clean CoW parent checkout ready for the next bounded synthesis turn. Half-trained runs, failed local tweaks, and messy patches still retire strictly.

### Bounded Synthesis Cadence and Causal Attribution

Merging $k$ orthogonal parents introduces at most $\binom{k}{2}$ pairwise interaction surfaces. Keeping merge fan-in inside $2 \le k \le P_{\max}$ (with $P_{\max} \le 5$), capping active syntheses at $M_{\max} \le 2$, and separating synthesis waves by $k_{\text{merge}}$ non-merge frontier advances preserves clean causal attribution. If a 3-parent merge regresses accuracy or tail latency, binary bisection isolates the culprit in one step; if a 9-parent mega-merge with three bundled moonshots regresses, diagnosing the interaction costs more hardware time than the merge hoped to save.

### Four High-Signal Watchdog Circuit Breakers

An independent Level-0 Watchdog protects compute economy only when it inspects primary on-disk artifacts (`lineage.sqlite3`, raw `artifacts/`, blind-review transcripts, and live agent state files) rather than trusting author prose or alive-status heartbeats. Four circuit breakers capture the highest-leverage workflow failures [2, 5]:

| Circuit Breaker | Primary Artifact Signal | Root-Cause Intervention |
| --- | --- | --- |
| Queue saturation & covered merges | Queue depth exceeds capacity or queued merge parent set is a subset of a newer mature trunk | Supersede covered subset merges, rebalance slot quotas, or pause redundant synthesis seats |
| Rubber-stamp approval drift | Blind review approves in seconds without reading raw `artifacts/`, verifying `#0` diff, or checking workload conservation | Re-audit raw artifacts directly, demote invalid promotions, and steer review depth |
| Silent metric or tail-divergence pollution | Downstream merges sharing ancestor $u$ fail accuracy or spike tail KL (`k3_kl_max`), traced back to $u$'s raw `artifacts/` | Demote $u$ upstream via `repair_pool(demoted=[u])` so no future seat inherits the defect |
| Stale dead-end & zero-edit spin | Seat logs multiple compactions or long dwell with zero workspace diff or repeats a disproved mechanism | Preempt-steer or respawn seat onto the verified active frontier anchor |

## Method and Implementation

Encode unified mature retention criteria inside Checker blind review (`lead_checker_workflow.py` [1]), enforce active synthesis caps inside `TaskConstraints` [1], and run Watchdog audits strictly over raw artifacts [2].

The companion directory provides pinned ForeRSI coordinates in [code_refs.md](./stepping-stone-banking-synthesis-cadence-and-watchdog-breakers/code_refs.md) and a standalone falsification probe in [verify_probe.py](./stepping-stone-banking-synthesis-cadence-and-watchdog-breakers/verify_probe.py). The core decision engine below formalizes unified mature promotion, synthesis fan-in gating, and the four Watchdog circuit breakers:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PromotionKind = Literal["mature", "retire"]


@dataclass(frozen=True, slots=True)
class CandidateOutcome:
    """Verified primary-artifact outcome of a settled candidate node."""

    node_id: str
    parent_ids: tuple[str, ...]
    beats_global_leader: bool
    beats_own_parent_orthogonally: bool
    clean_correctness_or_infra: bool
    parity_and_hygiene_ok: bool
    tail_divergence: float
    raw_artifacts_verified: bool


@dataclass(frozen=True, slots=True)
class WatchdogAuditInput:
    """Primary-evidence telemetry checked by Watchdog on one periodic audit."""

    active_merges: int
    max_inflight_syntheses: int
    ancestor_tail_kl: dict[str, float]
    max_allowed_tail_kl: float
    checker_read_raw_artifacts: bool
    seat_compactions_without_edit: dict[str, int]


def classify_promotion(outcome: CandidateOutcome, *, max_fan_in: int = 5) -> PromotionKind:
    """Promote verified global highs and orthogonal breakthroughs uniformly to `mature`, else retire."""
    if not outcome.parity_and_hygiene_ok or not outcome.raw_artifacts_verified:
        return "retire"
    if len(outcome.parent_ids) > max_fan_in and not outcome.beats_global_leader:
        return "retire"
    if (
        outcome.beats_global_leader
        or outcome.beats_own_parent_orthogonally
        or outcome.clean_correctness_or_infra
    ):
        return "mature"
    return "retire"


def evaluate_watchdog_breakers(audit: WatchdogAuditInput) -> tuple[str, ...]:
    """Emit deterministic Level-0 circuit-breaker actions from primary evidence."""
    actions: list[str] = []
    if audit.active_merges > audit.max_inflight_syntheses:
        actions.append("supersede_excess_merges")
    if not audit.checker_read_raw_artifacts:
        actions.append("flag_rubber_stamp_review")
    for ancestor_id, tail_kl in sorted(audit.ancestor_tail_kl.items()):
        if tail_kl > audit.max_allowed_tail_kl:
            actions.append(f"demote_polluted_ancestor:{ancestor_id}")
    for seat_id, idle_compactions in sorted(audit.seat_compactions_without_edit.items()):
        if idle_compactions >= 2:
            actions.append(f"preempt_stale_seat:{seat_id}")
    return tuple(actions)
```

Execute the companion probe under `python3 -B` to verify stepping-stone preservation, mega-merge rejection, and all four Watchdog circuit breakers:

```bash
python3 -B knowledge/workflows/lineage-and-oversight/stepping-stone-banking-synthesis-cadence-and-watchdog-breakers/verify_probe.py
```

## Experimental Setup

Empirical lineage and Watchdog data come from the 61.9-hour three-stage 24-device disaggregated serving campaign covering 234 new non-baseline nodes (34 in Stage 1 alongside baseline node 0, 117 in Stage 2, and 83 in Stage 3) across three `lineage.sqlite3` databases and 247 published Watchdog review reports with 232 logged intervention records (4 reviews in Stage 1, 138 in Stage 2, and 105 in Stage 3). Every node promotion passed independent zero-context `sidecar-checker` review against raw benchmark JSONL logs, dual-state KL JSON receipts, and workspace diffs.

## Results and Boundaries

Stepping-stone banking and primary-evidence Watchdog circuit breakers proved directly responsible for compounding orthogonal gains across all three stages:

| Campaign Stage | Non-Leader Mature Branches | Absorbed Into Later Condition Leaders | Synthesis Outcome & Key Watchdog Circuit Breakers |
| --- | --- | --- | --- |
| Stage 1 (`34` new non-baseline nodes) | 4 non-baseline (`#3, #4, #6, #7`) | 3 / 4 formally absorbed (`#3, #4, #6 -> #9/#11/#12/#13`; `#7` had 0 mature children, 4-NIC setup reused in `#11`) | 11/17 multi-parent retired during early merge storm; Watchdog Review #1 falsified `#26` dead-branch code and set `min_quiet_seconds=360` |
| Stage 2 (`117` new nodes) | 5 (`#15, #54, #210, #217, #221`) | 2 / 5 directly (`#15 -> #47`, `#217 -> #232`) | Bounded merges achieved 11/14 mature; Review #14 repaired orphaned slot quota deadlock; Review #177 preempted 7-compaction subset-merge spin (`#211`) |
| Stage 3 (`83` new nodes) | 6 (`#20, #23, #27, #32, #34, #73`) | 6 / 6 (100% absorbed into `#31, #38, #43, #81`) | 2-to-5-parent syntheses drove final `+67.9% / +60.5% / +77.9%` leaders; Review #90 demoted `#22` after raw `prefill_hit` KL exposed `k3_kl_max=48.06` poisoning `#57` and `#59` |

Two primary incidents demonstrate why upstream circuit breakers beat downstream patching:

1. Root-cause ancestor demotion in Stage 3 Review 90: nodes 57 and 59 both regressed on GSM8K (28/30) despite touching disjoint files. Cross-checking raw `l0_kl_verify_prefill_hit.json` across ancestors 22, 43, 45, 57, and 59 revealed that mature stepping stone 22 carried a `prefill_hit` maximum KL tail of 48.06 compared with 3.35 on clean trunks 43 and 45. Calling `repair_pool(demoted=['22'])` cut off the contamination at its root in one step.
2. Compounding orthogonal branches in Stage 3: nodes 20, 23, 27, 32, 34, and 73 did not beat the global primary leader across all tiers on their own anchors, yet promoting all six into the mature lineage allowed clean 2-to-5-parent syntheses (nodes 31, 38, 43, and 81) to combine every verified win into the final +77.9% high-concurrency and +67.9% low-concurrency frontier.

### Cross-Domain Recalibration Boundaries

On small tasks with fewer than 10 total iterations or tightly coupled single-file scripts where orthogonal sub-modules do not exist, stepping-stone banking adds little value over a simple linear parent chain and `max_inflight_syntheses` should stay at `1`. When tasks span multiple independent subsystems (such as attention, routing, transport, and scheduling, or feature engineering, architecture, and post-processing), stepping-stone banking prevents 30% to 50% of valid breakthroughs from being lost to asynchronous trunk advances.

## Pitfalls and Troubleshooting

### Promoting Half-Baked Tweaks as Stepping Stones

Allowing unverified or noisy runs into the mature lineage turns the pool into a junk drawer that pollutes future syntheses, as node 22 demonstrated when its tail-KL defect slipped past initial review. Require 100% parity, clean workload conservation, and a verified net gain over the candidate's own parent before promoting any branch to `mature`.

### Bundling Untested Moonshots Inside a Multi-Parent Synthesis

Adding three unverified new optimizations on top of a four-parent merge makes it impossible to tell whether a regression came from a merge conflict or from the new moonshot. Keep trunk syntheses focused on clean convergence of already-verified mature parents (and archived diffs), reserving speculative new mechanisms for single-anchor child branches.

### Running Watchdog as a Status-Summary Narrator Instead of a Primary Auditor

A Watchdog that summarizes `record.md` claims without opening raw `artifacts/` or the lineage database cannot detect rubber-stamp approvals or silent tail-KL pollution. Bind every Watchdog intervention directly to inspected primary file paths and concrete measurements [2].

## Related Work

Stepping-stone retention builds directly on open-ended evolutionary search [3] and Quality-Diversity archives such as MAP-Elites [4], which preserve high-performing specialists across behavioral niches so recombination can escape local optima. Michael Nygard's software stability patterns [5] establish circuit breakers as fast-failing protective boundaries against cascading faults. Within ForeRSI's workflows package, connect this lineage and oversight law to three companion cards:

- Enforce the 80% single-anchor formation and quiet-window pacing that prevent merge storms and supervisory spend burn with [off-node-overhead-and-seat-formation-control](../orchestration/off-node-overhead-and-seat-formation-control.md).
- Pair Watchdog ancestor demotion with dual-state `flush` and `prefill_hit` parity receipts from [binding-radius-hot-reload-and-parity-hygiene](../verification/binding-radius-hot-reload-and-parity-hygiene.md).
- Ensure early-stopped multi-condition runs still preserve completed sub-metric evidence for stepping-stone banking with [adaptive-evaluation-ladders-and-affinity-queue-scheduling](../evaluation/adaptive-evaluation-ladders-and-affinity-queue-scheduling.md).

## References

- [1] ForeRSI Exploration Pool Lineage, Synthesis Cadence, and Blind Checker Verification (`ExplorationPool` and `SynthesisCadenceSummary`). [shiweijiezero/fore-rsi@4a5743a5 (pool.py)](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/pool.py); [lineage_queries.py](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/lineage_queries.py); [lead_checker_workflow.py](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/lead_checker_workflow.py)
- [2] ForeRSI Level-0 Watchdog Audit Tools and Pool Integrity Repair (`WatchdogDecision` and `submit_watchdog_audit`). [shiweijiezero/fore-rsi@4a5743a5 (tools.py)](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflows/sidecar/watchdog/tools.py); [watchdog_loop.py](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflows/sidecar/watchdog/watchdog_loop.py)
- [3] Joel Lehman and Kenneth O. Stanley, "Abandoning Objectives: Evolution Through the Search for Novelty Alone," Evolutionary Computation, Vol. 19, No. 2, pp. 189-223 (2011). [DOI: 10.1162/EVCO_a_00025](https://doi.org/10.1162/EVCO_a_00025)
- [4] Jean-Baptiste Mouret and Jeff Clune, "Illuminating search spaces by mapping elites" (MAP-Elites, 2015). [arXiv:1504.04909](https://arxiv.org/abs/1504.04909)
- [5] Michael T. Nygard, "Release It!: Design and Deploy Production-Ready Software," 2nd ed., Pragmatic Bookshelf (2018), Chapter 5 Stability Patterns (Circuit Breaker and Bulkhead). [pragprog.com/titles/mnee2/release-it-second-edition](https://pragprog.com/titles/mnee2/release-it-second-edition/)
