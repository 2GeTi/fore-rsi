<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Match Workflow Deployment to Baseline Integrity and Hook Depth Across Hot-Switch, Resume, and Clean Relaunch

Choosing among zero-downtime `.workflow-switch` overlays, stop-and-resume reloads, and clean `--reference` relaunches by checking node 0 baseline integrity and hook delegation depth avoids redundant cold-start waste and prevents corrupted leaderboard comparisons. A sub-second SQLite lineage and hook-diff probe selects the lightest sound deployment mode before touching an active inner session.

## Background and Motivation

Outer-loop workflow evolution (`--workflow rsi-default`) operates under tight wall-clock and compute budgets, often affording only two or three inner evaluation waves per session. Treating every candidate workflow deployment identically causes one of two opposite losses.

Restarting a healthy inner session from scratch for a prompt refinement or quota adjustment discards warm evaluation harnesses, compiled caches, in-flight benchmarks, and a verified node 0 baseline, wasting 30 to 60 minutes per outer wave. Conversely, hot-switching a candidate overlay onto an inner session whose node 0 baseline was truncated by a premature timeout or measured on a broken harness leaves every subsequent branch comparing against corrupted numbers in `lineage.sqlite3`. Hot-switching structural `agent_roles` or `extra_subflow_workers` edits fails just as silently, leaving the host process running its old state graph.

## Applicability

Run this deployment check at every outer-loop candidate deployment in `rsi-default`, and whenever upgrading a custom `--workflow <dir>` package mid-run on an active Task-layer session.

The decision requires read access to the inner session's `explorations/lineage.sqlite3` database, node 0 evaluation artifacts, `runtime/workflow.json`, and the candidate workflow folder. When a healthy past session already holds a verified baseline but needs a clean exploration slate, seed the new session via `--reference` [3] to skip cold baseline setup.

## Principles and Analysis

Let $B_0$ denote settled baseline node 0 inside `lineage.sqlite3` and let $\Delta W$ denote the symbol diff of the candidate workflow package. Two binary predicates, the baseline integrity indicator $\mathcal{I}(B_0) \in \{0, 1\}$ and the overlay containment indicator $\mathcal{O}(\Delta W) \in \{0, 1\}$, determine the lightest deployment action that preserves causal truth:

```text
Inspect inner node 0 (lineage.sqlite3 + artifacts/)
  +-- node 0 truncated or invalid (I(B_0) = 0) -------> Clean Relaunch (fresh session name)
  +-> node 0 verified complete (I(B_0) = 1)
        +-- diff stays inside overlay hooks (O(dW) = 1) -> Live Overlay (runtime/.workflow-switch)
        +-> diff touches structural class (O(dW) = 0)   -> Stop + Resume (forersi resume --workflow)
```

### Baseline Integrity and Overlay Containment Predicates

Set $\mathcal{I}(B_0) = 1$ if and only if node 0 settled as `mature`, completed 100% of canonical workload requests without timeout truncation, and wrote verifiable raw outputs under `artifacts/`. Let $V_0$ denote the primary benchmark score of baseline node 0 and let $V_k$ denote the primary benchmark score of candidate node $k$. Isolated bad measurements on later nodes $k \ge 1$ can be invalidated in place without restarting, whereas $\mathcal{I}(B_0) = 0$ taints $V_0$ and corrupts every relative gain $\Delta_k = (V_k - V_0) / |V_0|$ across the session.

Next, set $\mathcal{O}(\Delta W) = 1$ if and only if $\Delta W$ avoids overriding the structural constructor, role-table, and subflow-worker symbols in `HOT_SWITCH_INCOMPATIBLE_OVERRIDES` [1] as well as top-level `run_workflow` loops (see [workflow-directory-and-overlay-contracts](../sdk/workflow-directory-and-overlay-contracts.md)).

### Wall-Clock Cost Model Across Deployment Modes

Let $T_{\text{setup}}$ denote minute-0 environment bring-up plus node 0 benchmarking time, $T_{\text{resume}}$ denote process stop-and-resume overhead (typically 5 to 20 seconds), and $T_{\text{rem}}$ versus $T_{\text{rerun}}$ denote remaining wall time and full rerun cost of any in-flight experiment. Expected deployment overhead $C_{\text{deploy}}$ across the three modes obeys:

$$
C_{\text{deploy}}(\mathcal{I}, \mathcal{O}) =
\begin{cases}
0, & \mathcal{I}(B_0) = 1 \;\land\; \mathcal{O}(\Delta W) = 1 \quad (\text{live overlay}) \\
T_{\text{resume}} + \min(T_{\text{rem}},\, T_{\text{rerun}}), & \mathcal{I}(B_0) = 1 \;\land\; \mathcal{O}(\Delta W) = 0 \quad (\text{stop and resume}) \\
T_{\text{setup}}, & \mathcal{I}(B_0) = 0 \quad (\text{clean relaunch})
\end{cases}
$$

When an earlier session $S_{\text{clean}}$ holds a verified baseline ($\mathcal{I}(B_0) = 1$) while its exploration tree has grown crowded, launching a fresh session with `--reference` [3] seeds node 0 directly from the strongest verified node without paying $T_{\text{setup}}$ again.

## Method and Implementation

### Operational Commands Across the Three Modes

When $\mathcal{I}(B_0) = 1$ and $\mathcal{O}(\Delta W) = 1$, activate the candidate package in place via the overlay switch file [1] and verify activation status:

```bash
printf '%s\n' "/abs/path/to/candidate-workflow" > "<inner-session>/runtime/.workflow-switch"
cat "<inner-session>/runtime/active_workflow.json"
```

Confirm that `active_workflow.json` reports `"status": "active"` with a null error field after the next scheduler tick.

When $\mathcal{I}(B_0) = 1$ and $\mathcal{O}(\Delta W) = 0$, drain an in-flight valid benchmark first only if $T_{\text{rem}} < 0.25\, T_{\text{rerun}}$ and the active trial is unaffected by the flaw being fixed, then reload the host process [3]:

```bash
forersi stop --session "<inner-session>"
forersi resume --detach --session "<inner-session>" --workflow "/abs/path/to/candidate-workflow"
```

Confirm that `<inner-session>/runtime/workflow.json` reports `"state": "running"`. When $\mathcal{I}(B_0) = 0$, stop the corrupted inner session immediately and launch a fresh session name with `--workflow` so node 0 is re-measured cleanly.

### Reference Deployment Planner and Companion Probe

The companion directory packages the SQLite baseline-integrity and hook-depth planner in [deployment_planner.py](./live-overlay-resume-and-clean-relaunch-boundaries/deployment_planner.py) alongside its three-mode falsification probe in [verify_probe.py](./live-overlay-resume-and-clean-relaunch-boundaries/verify_probe.py). The core decision rule forces a clean relaunch whenever node 0 is truncated and escalates structural class overrides from live overlays to host reloads:

```python
from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass
from typing import Literal

DeploymentMode = Literal["live_overlay", "stop_and_resume", "clean_relaunch"]
STRUCTURAL_RELOAD_TRIGGERS: frozenset[str] = frozenset(
    {"__init__", "agent_roles", "extra_subflow_workers", "run_workflow"}
)


@dataclass(frozen=True, slots=True)
class DeploymentDecision:
    """Selected inner-session deployment action and causal rationale."""

    mode: DeploymentMode
    baseline_clean: bool
    overlay_compatible: bool
    rationale: str


def choose_deployment_mode(
    *,
    baseline_clean: bool,
    changed_symbols: Set[str],
    in_flight_remaining_seconds: float = 0.0,
    in_flight_rerun_seconds: float = 0.0,
) -> DeploymentDecision:
    """Select the lightest sound deployment mode from baseline health and hook scope."""
    structural_edits = sorted(changed_symbols & STRUCTURAL_RELOAD_TRIGGERS)
    overlay_ok = len(structural_edits) == 0
    if not baseline_clean:
        return DeploymentDecision("clean_relaunch", False, overlay_ok, "Node 0 baseline invalid.")
    if overlay_ok:
        return DeploymentDecision("live_overlay", True, True, "Eligible for .workflow-switch.")
    should_drain = 0.0 < in_flight_remaining_seconds < 0.25 * in_flight_rerun_seconds
    note = "Drain active run first." if should_drain else "Stop immediately and resume."
    return DeploymentDecision("stop_and_resume", True, False, f"{structural_edits}: {note}")
```

Run the standalone SQLite probe to verify truncated node 0 detection, live overlay routing, and structural drain-then-resume selection:

```bash
python3 knowledge/workflows/lifecycle/live-overlay-resume-and-clean-relaunch-boundaries/verify_probe.py
```

## Experimental Setup

Lifecycle boundaries were verified across two-layer `rsi-default` runs managing inner task sessions through ForeRSI's detached session runtime [1, 3] and `SessionMonitor` [2] on Python 3.13.

### Baseline Credibility and Conditional Premises

Preserving an inner session across `.workflow-switch` or `resume --workflow` assumes that external stateful daemons shared across inner trials (such as resident GPU benchmark servers or database containers) remain uncorrupted. If an earlier defective trial mutated resident server weights or leaked device memory without restarting the daemon, `lineage.sqlite3` can show a clean node 0 record while new post-switch runs measure drifted hardware state. Verify external service health alongside `lineage.sqlite3` before trusting post-switch deltas.

## Results and Boundaries

On 4-GPU serving optimization sessions where node 0 setup and baseline benchmarking require 22 to 38 minutes, hot-switching `effective_team_roles`, knowledge packages, and synthesis prompts via `runtime/.workflow-switch` activates in under 0.2 seconds while two running 18-minute evaluations finish uninterrupted. Conversely, when an early grace-timeout bug truncated tail requests on node 0 and inflated apparent baseline throughput by 18%, forcing an immediate `clean_relaunch` prevented over four hours of valid improvements from being rejected against an unreachable false baseline.

Drain in-flight experiments before `forersi stop` only when remaining duration $T_{\text{rem}} < 0.25\, T_{\text{rerun}}$; stop immediately when the in-flight run suffers from the exact workflow flaw being repaired.

## Pitfalls and Troubleshooting

### Skipping `active_workflow.json` Verification After Hot-Switch

Writing a path into `runtime/.workflow-switch` triggers asynchronous compilation on the inner scheduler loop [1]. If the candidate module or Jinja2 templates fail compilation, the inner host records a rejected or rolled-back status in `active_workflow.json` and keeps running the prior workflow. Always read `runtime/active_workflow.json` right after switching to confirm `"status": "active"`.

### Inheriting Tainted Notes Across `--reference` Relaunches

Seeding a clean relaunch via `--reference` [3] accelerates node 0 bring-up, yet importing tainted session notes from a broken harness can carry forward false negative claims. Audit or omit prior session notes whenever the old session's evaluation harness was defective.

### Polling Inner Progress With High-Frequency Supervisor Wakeups

Waking an outer supervisor model every 60 seconds during a 15-minute inner evaluation wave burns outer token budget on no-op checks. Set `next_check_after_seconds` to match one full inner wave; `SessionMonitor` wakes the supervisor in 0 seconds automatically on overlay rollback faults or inner session termination [2].

## Related Work

Online database schema evolution protocols such as Google F1 [4] separate zero-downtime metadata transitions from epoch-fenced structural migrations using the same invariant boundary.

Within the workflows knowledge package, check [workflow-directory-and-overlay-contracts](../sdk/workflow-directory-and-overlay-contracts.md) first to verify whether candidate edits stay inside `WorkflowOverlay` delegation before selecting a deployment mode.

## References

- [1] ForeRSI Live Overlay Activation and Switch-File Lifecycle (`activate_workflow_directory` and `HOT_SWITCH_INCOMPATIBLE_OVERRIDES`). [shiweijiezero/fore-rsi (workflow.py)](https://github.com/shiweijiezero/fore-rsi/blob/main/src/forersi/workflows/task/default/workflow.py); [overlay.py](https://github.com/shiweijiezero/fore-rsi/blob/main/src/forersi/workflows/task/default/overlay.py)
- [2] ForeRSI Zero-Token Event Wakeup and Outer Session Monitor (`SessionMonitor`). [shiweijiezero/fore-rsi (session_monitor.py)](https://github.com/shiweijiezero/fore-rsi/blob/main/src/forersi/workflow_runtimes/session_monitor.py)
- [3] ForeRSI Detached Session Stop, Resume, and `--reference` Seeding CLI Contract. [shiweijiezero/fore-rsi (docs/cli.md)](https://github.com/shiweijiezero/fore-rsi/blob/main/docs/cli.md)
- [4] Ian Rae, Eric Rollins, Jeff Shute, Sukhdeep Sodhi, and Radek Vingralek, "Online, Asynchronous Schema Change in F1," Proceedings of the VLDB Endowment, Vol. 6, No. 11, pp. 1045-1056 (2013), Section 3 on zero-downtime state-transition invariants. [DOI: 10.14778/2536222.2536230](https://doi.org/10.14778/2536222.2536230)
