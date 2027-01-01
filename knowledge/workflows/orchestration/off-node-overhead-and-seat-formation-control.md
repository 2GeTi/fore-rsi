<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Bound Off-Node Orchestration Overhead and Multi-Seat Contention With Single-Anchor Formations

Long-running multi-agent optimization loops lose substantial compute when orchestration overhead, cold-start boot tax, evaluation queue starvation, and redundant multi-parent merge storms crowd out frontier exploration. Decomposing wall clock and spend explicitly while enforcing a single-anchor majority formation with a strict active-synthesis cap keeps scarce evaluation hardware saturated with non-redundant hypotheses.

## Background and Motivation

Autonomous research and systems optimization workflows routinely scale exploration seats faster than they scale evaluation hardware. When eight to twelve parallel agents share one exclusive benchmark cluster, four compounding losses degrade progress per unit cost.

First, off-node coordination spend grows invisibly across supervisory check-ins, queue triage, blind reviews, and stalled idle loops. Without explicit accounting that separates per-node build and experiment cost from shared orchestration cost, supervisory overhead can climb past 40% of total token spend before anyone notices.

Second, unrestricted multi-parent merging triggers a subset-supersession storm. As soon as three or four independent branches advance, multiple exploration seats race to merge overlapping subsets of the same parents. By the time the first super-merge finishes, every smaller subset merge queued behind it is already obsolete, burning both agent tokens and scarce hardware turns.

Third, ad-hoc restarts and uncoordinated queue arrivals alternate between hardware idle bubbles and backlog pile-ups. High boot overhead shrinks effective throughput on the evaluation unit, while bursts of unscreened submissions starve high-value frontier candidates in FIFO queues.

## Applicability

Apply this overhead accounting and seat-formation law whenever designing or steering a multi-seat exploration workflow backed by finite evaluation capacity across serving systems, compilers, machine learning training, scientific kernels, or database tuning:

```text
Session telemetry --> Decompose wall clock (active_eval + boot + bubble) & spend (node + off_node)
                  --> Enforce formation cap (merge seats <= M_max, single-anchor >= 80%)
                  --> Tune oversight cadence (T_quiet proportional to T_eval) & queue arrival rate
```

- Tier 1 universal invariant core: wall-clock conservation ($T_{\text{wall}} = T_{\text{eval}} + T_{\text{boot}} + T_{\text{bubble}}$), queue stability under finite service rate ($\lambda \le U \mu$), and quadratic subset-collision scaling among unconstrained concurrent merges hold across all hardware platforms, languages, and optimization domains.
- Tier 2 recalibrated parameters: calibrate the exploration seat count $N_{\text{exp}}$, active synthesis cap $M_{\max}$, minimum non-merge spacing $k_{\text{merge}}$, and supervisory quiet window $T_{\text{quiet}}$ using a sub-15-second run-history audit of median evaluation time $T_{\text{eval}}$, median boot time $T_{\text{boot}}$, and per-node coding turnaround $T_{\text{code}}$.
- Tier 3 runtime and harness constraints: exact token accounting splits and preemption hooks depend on the host workflow engine (`TaskConstraints` and `Watchdog` wakeups in ForeRSI [1, 2]). On single-seat runs or trivially fast benchmarks where $T_{\text{eval}} < 5\text{ seconds}$, merge storms do not form and single-slot serial execution avoids formation overhead entirely.

## Principles and Analysis

To control both hardware utilization and token economy across multi-hour campaigns, separate physical time accounting from multi-seat queueing dynamics. A workflow moves its frontier only during productive evaluation cycles and focused single-hypothesis builds; every second spent rebooting environments, auditing healthy queues, or merging covered parent subsets represents pure tax.

### Wall-Clock and Spend Conservation

Partition total active session wall clock $T_{\text{wall}}$ across three disjoint components: productive benchmark time $T_{\text{active\_eval}}$, environment startup or reload time $T_{\text{boot}}$, and idle hardware bubble time $T_{\text{bubble}}$ when evaluation units sit empty:

$$
\eta_{\text{hw}} = \frac{T_{\text{active\_eval}}}{T_{\text{wall}}}, \qquad \rho_{\text{boot}} = \frac{T_{\text{boot}}}{T_{\text{active\_eval}} + T_{\text{boot}}}
$$

Here $\eta_{\text{hw}} \in [0, 1]$ is productive hardware duty and $\rho_{\text{boot}}$ is the startup tax fraction inside scheduled evaluation runs. Symmetrically, partition total orchestration spend $C_{\text{total}}$ into node-attributed engineering cost $C_{\text{node}}$ and off-node coordination cost $C_{\text{off\_node}}$ (supervision, queue dispatch, blind review, and unattributed idle chatter):

$$
\rho_{\text{off}} = \frac{C_{\text{off\_node}}}{C_{\text{total}}}, \qquad \rho_{\text{oversight}} = \frac{C_{\text{oversight}}}{C_{\text{total}}}
$$

By Amdahl's law [3], shrinking $T_{\text{active\_eval}}$ through faster kernels or benchmarks raises $\rho_{\text{boot}}$ automatically unless $T_{\text{boot}}$ falls proportionally via warm reuse or in-process hot reloads. Likewise, waking supervisory seats on fixed short wall-clock timers while $T_{\text{eval}}$ lasts 10 to 20 minutes drives $\rho_{\text{oversight}}$ above 15% with zero new measurements to inspect. Setting the supervisory quiet window $T_{\text{quiet}}$ to a stable fraction of $T_{\text{eval}}$ (typically $0.4\,T_{\text{eval}}$ to $0.8\,T_{\text{eval}}$) and batching routine settlement triggers eliminates idle polling without delaying hard fault circuit breakers.

### Queue Stability and Single-Anchor Versus Merge Seat Formations

Model the evaluation cluster as $U$ parallel evaluation units with mean service time $T_{\text{svc}} = T_{\text{boot}} + T_{\text{active\_eval}}$ and service rate $\mu = 1 / T_{\text{svc}}$. Let $N_{\text{exp}}$ exploration seats produce ready candidates at mean per-seat rate $\lambda_1 = 1 / T_{\text{code}}$. By Little's Law [4], expected queue length $L_q$ diverges whenever total arrival rate $N_{\text{exp}} \lambda_1$ exceeds cluster capacity $U \mu$, whereas setting $N_{\text{exp}} \lambda_1 \ll U \mu$ starves hardware with bubbles. Keeping $N_{\text{exp}}$ inside the balanced band $[0.9\, U \mu / \lambda_1,\; 1.4\, U \mu / \lambda_1]$ paired with off-device preflight bouncing sustains near-100% hardware utilization without unbounded wait queues.

Within those $N_{\text{exp}}$ seats, allocate at most $M_{\max}$ active multi-parent synthesis seats and reserve the remaining $N_{\text{exp}} - M_{\max}$ seats for single-anchor exploration pinned to the strongest current trunk (or a distinct high-ceiling anchor). When $M$ seats attempt overlapping multi-parent merges simultaneously over a frontier of $F$ unabsorbed branches, the number of conflicting merge pairs grows as $\binom{M}{2}$, and the first promoted superset invalidates up to $M - 1$ queued subset merges. Bounding $M_{\max} \in \{1, 2\}$ with at least 80% single-anchor slots ($M_{\max} / N_{\text{exp}} \le 0.20$) and enforcing a non-merge spacing cadence $k_{\text{merge}}$ converts redundant merge races into additive frontier depth.

## Method and Implementation

Assign orchestration accounting and seat-formation enforcement to the workflow's scheduling and constraint boundary (`TaskConstraints` and `ExecutionEfficiencySummary` [1, 2]) rather than relying on informal team chat. Record `startup_load_seconds`, `eval_duration_seconds`, and per-role spend on every settled node so supervisors can audit $\rho_{\text{boot}}$, $\rho_{\text{off}}$, and merge contention deterministically.

The companion directory provides exact ForeRSI source coordinates in [code_refs.md](./off-node-overhead-and-seat-formation-control/code_refs.md) and a runnable sub-second falsification probe in [verify_probe.py](./off-node-overhead-and-seat-formation-control/verify_probe.py). The parameterized controller below diagnoses wall-clock tax, off-node spend drift, queue balance, and merge-storm risk across arbitrary workloads:

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class OrchestrationSnapshot:
    """Measured wall-clock, spend, and seat-formation counters for one window."""

    wall_seconds: float
    active_eval_seconds: float
    boot_seconds: float
    node_cost: float
    off_node_cost: float
    oversight_cost: float
    eval_units: int
    explorer_slots: int
    active_merge_slots: int
    median_code_seconds: float
    median_service_seconds: float


@dataclass(frozen=True, slots=True)
class FormationPrescription:
    """Actionable seat-formation and oversight cadence adjustments."""

    boot_tax_ratio: float
    off_node_spend_ratio: float
    oversight_spend_ratio: float
    arrival_to_service_ratio: float
    recommended_merge_cap: int
    recommended_quiet_seconds: int
    alerts: tuple[str, ...]


def audit_overhead_and_formation(
    snap: OrchestrationSnapshot,
    *,
    max_boot_tax: float = 0.20,
    max_off_node_ratio: float = 0.35,
    max_oversight_ratio: float = 0.12,
    max_merge_fraction: float = 0.20,
) -> FormationPrescription:
    """Compute overhead ratios, queue load balance, and safe merge-seat bounds."""
    if snap.wall_seconds <= 0 or snap.eval_units <= 0 or snap.explorer_slots <= 0:
        raise ValueError("wall_seconds, eval_units, and explorer_slots must be positive")
    eval_total = snap.active_eval_seconds + snap.boot_seconds
    boot_tax = (snap.boot_seconds / eval_total) if eval_total > 0 else 0.0
    total_cost = snap.node_cost + snap.off_node_cost
    off_ratio = (snap.off_node_cost / total_cost) if total_cost > 0 else 0.0
    oversight_ratio = (snap.oversight_cost / total_cost) if total_cost > 0 else 0.0
    load_ratio = (snap.explorer_slots / max(snap.median_code_seconds, 1.0)) / (
        snap.eval_units / max(snap.median_service_seconds, 1.0)
    )
    merge_cap = max(1, min(2, int(snap.explorer_slots * max_merge_fraction)))
    quiet_seconds = max(120, int(0.55 * snap.median_service_seconds))
    checks = (
        (boot_tax > max_boot_tax, "boot_tax_excessive"),
        (off_ratio > max_off_node_ratio, "off_node_overhead_high"),
        (oversight_ratio > max_oversight_ratio, "oversight_polling_excessive"),
        (snap.active_merge_slots > merge_cap, "merge_storm_risk"),
        (load_ratio < 0.75, "hardware_starvation_bubble"),
        (load_ratio > 1.80, "queue_saturation_backlog"),
    )
    return FormationPrescription(
        round(boot_tax, 4),
        round(off_ratio, 4),
        round(oversight_ratio, 4),
        round(load_ratio, 4),
        merge_cap,
        quiet_seconds,
        tuple(tag for tripped, tag in checks if tripped),
    )
```

Verify the formation law and its merge-storm, queue-starvation, and polling-burn counterexamples with zero bytecode residue:

```bash
python3 -B knowledge/workflows/orchestration/off-node-overhead-and-seat-formation-control/verify_probe.py
```

## Experimental Setup

Empirical measurements come from a 61.9-hour three-stage optimization campaign running `task-inference` (11.2 hours in Stage 1, 29.6 hours in Stage 2, and 21.1 hours in Stage 3) on one exclusive 3-node, 24-device disaggregated serving unit with an 8-device prefill node and a 16-device dual-node decode group (64 GiB HBM per device). The benchmark evaluated 1,792 requests across three concurrency tiers (32, 64, and 128) under strict accuracy and zero-truncation parity. Across the three stages, the team explored 234 new non-baseline candidate nodes (34 in Stage 1 alongside baseline node 0, 117 in Stage 2, and 83 in Stage 3) under identical hardware topology and workload definitions.

## Results and Boundaries

Primary database and session usage records across all three stages show how seat-formation discipline and quiet-window tuning directly shift yield and cost structure:

| Stage | Active Wall Time | Total Spend & Off-Node Share | Multi-Parent Outcome | Boot Tax & Mode Split | End-to-End Frontier Gain (`c32 / c64 / c128`) |
| --- | --- | --- | --- | --- | --- |
| Stage 1 | 11.2 h | $1,087.38 (38.5% off-node; 11.6% Watchdog) | 4 mature, 11 retired (9 superseded subset merges) | Full cold restarts across measured runs | +9.2% / +11.9% / +33.9% |
| Stage 2 | 29.6 h (15.0 h eval) | $3,215.30 (42.4% off-node; 10.5% Watchdog) | 11 mature, 3 retired (3 superseded) | 22.2% boot tax (2.26 h boot vs 7.90 h active eval; 0/51 new labeled hot) | +44.8% / +42.9% / +68.0% |
| Stage 3 | 21.1 h (10.2 h eval) | $2,630.52 (43.7% off-node; 8.2% Watchdog) | 10 mature, 10 retired (5 superseded) | 22.8% boot tax (2.09 h boot vs 7.09 h active eval; 9/56 new labeled hot) | +67.9% / +60.5% / +77.9% |

Three quantitative boundaries emerged directly from primary logs:

1. Bounding active merges prevented subset storms. In Stage 1, letting 17 of 35 nodes run as multi-parent merges produced 11 retired merges, 9 of which were superseded subset merges (nodes 14 through 21 and node 23) whose parent sets were already contained in a single super-merge. Switching in Stages 2 and 3 to an 80% single-anchor majority with at most 1 to 2 active merge seats raised Stage 2 multi-parent maturity conversion to 78.6% (11 of 14 settled merges) and kept single-anchor seats advancing orthogonal subsystems.
2. Quiet-window tuning cut supervision burn. Early in Stage 1, Watchdog spend reached 17.4% of cumulative session spend ($125.61 of $719.73) from frequent mid-coding check-ins. Raising `min_quiet_seconds` to 360 seconds and setting `settle_batch_size=2` brought Watchdog spend down to 10.5% in Stage 2 and 8.2% in Stage 3 without missing structural faults.
3. Off-node overhead remains stubborn unless idle agents sleep at zero tokens. Even with lower Watchdog share in Stage 3, total off-node shared overhead stayed near 43.7% because Experimenter orchestration ($258.44), Checker blind reviews ($107.65), Knowledge turns ($75.98), and rotation handoffs accumulate whenever manual LLM polling replaces deterministic queue execution.

### Cross-Domain Recalibration Boundaries

When migrating this law to fast-iteration domains such as compiler passes or tabular modeling where $T_{\text{svc}} < 60\text{ seconds}$, shrink $T_{\text{quiet}}$ proportionally and expand `explorer_slots` only if evaluation parallelism $U$ scales with it. When $U = 1$ and $T_{\text{svc}}$ exceeds 15 minutes, exceeding 8 to 10 active exploration seats guarantees chronic queue backlogs unless candidates retire cheaply via sub-15-second local probes before queueing.

## Pitfalls and Troubleshooting

### Confusing File-Conflict Avoidance With Mechanism Diversity

Forcing parallel single-anchor seats to edit disjoint peripheral files drives engineers away from the dominant 30% bottleneck into 1% edge files or encourages parallel duplicate modules. Deduplicate parallel seats by physical hypothesis and mechanism family rather than banning edits to the same hot module; resolve clean semantic overlaps during bounded synthesis turns.

### Waking Supervisors on High-Frequency Wall Timers

Polling an active session every 60 seconds during 12-minute evaluation runs burns supervisory tokens on empty status checks. Anchor `min_quiet_seconds` to at least half of one evaluation service interval and reserve immediate zero-delay wakeups strictly for hard circuit breakers such as stalled units, crashes, or queue exhaustion.

### Leaving Superseded Subset Merges in the Evaluation Queue

Once a broader synthesis or a newer frontier leader promotes, every queued subset merge whose parent set is already covered wastes a full evaluation slot if left to run. Retire covered subset merges automatically via `supersede_queued_ids` and archive their unique non-parent diffs for clean single-parent grafting.

## Related Work

Amdahl's Law [3] governs the rising boot-tax share as benchmark evaluation accelerates, Little's Law [4] bounds stable multi-seat arrival rates against finite evaluation units, and outer-loop overlay deployment boundaries [5] prevent redundant inner-session setup when iterating on workflow policies. Within ForeRSI's workflows package, combine this seat-formation law with three companion cards:

- Shrink the $T_{\text{boot}}$ term safely without breaking causal fidelity using [binding-radius-hot-reload-and-parity-hygiene](../verification/binding-radius-hot-reload-and-parity-hygiene.md).
- Schedule co-leased waves and early-stop degraded runs to cut $T_{\text{svc}}$ and $T_{\text{bubble}}$ using [adaptive-evaluation-ladders-and-affinity-queue-scheduling](../evaluation/adaptive-evaluation-ladders-and-affinity-queue-scheduling.md).
- Preserve orthogonal wins under single-anchor formations and tune Watchdog intervention triggers using [stepping-stone-banking-synthesis-cadence-and-watchdog-breakers](../lineage-and-oversight/stepping-stone-banking-synthesis-cadence-and-watchdog-breakers.md).

## References

- [1] ForeRSI Task Constraints and Multi-Parent Synthesis Cadence Controls (`TaskConstraints` and `SynthesisCadenceSummary`). [shiweijiezero/fore-rsi@4a5743a5 (task.py)](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/task.py); [lineage_queries.py](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/lineage_queries.py)
- [2] ForeRSI Execution Efficiency Accounting, Proportional Budget Pacing, and Watchdog Patrol Loop (`ExecutionEfficiencySummary`, `compute_proportional_pacing`, and `run_watchdog_loop`). [shiweijiezero/fore-rsi@06238944 (models.py)](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflow_runtimes/exploration_pool/models.py); [budget_pacing.py](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflow_runtimes/monitoring/budget_pacing.py); [watchdog_loop.py](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflows/sidecar/watchdog/watchdog_loop.py)
- [3] Gene M. Amdahl, "Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities," AFIPS Spring Joint Computer Conference, pp. 483-485 (1967). [DOI: 10.1145/1465482.1465560](https://doi.org/10.1145/1465482.1465560)
- [4] John D. C. Little, "A Proof for the Queuing Formula: L = lambda W," Operations Research, Vol. 9, No. 3, pp. 383-387 (1961). [DOI: 10.1287/opre.9.3.383](https://doi.org/10.1287/opre.9.3.383)
- [5] ForeRSI Live Overlay Deployment Boundaries for Outer-Loop Workflow Updates. [shiweijiezero/fore-rsi@4a5743a5 (live-overlay-resume-and-clean-relaunch-boundaries.md)](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/knowledge/workflows/lifecycle/live-overlay-resume-and-clean-relaunch-boundaries.md)
