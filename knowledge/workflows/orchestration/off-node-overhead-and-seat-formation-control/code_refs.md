<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Off-Node Overhead and Seat-Formation Control

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Synthesis cadence and queue constraints | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/task.py) | `src/forersi/workflow_runtimes/exploration_pool/task.py` | `TaskConstraints`, `AgentTeam`, `ExperimentResources` |
| Active-merge and non-merge spacing summary | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/lineage_queries.py) | `src/forersi/workflow_runtimes/exploration_pool/lineage_queries.py` | `SynthesisCadenceSummary`, `UnabsorbedAdoptableNodes` |
| Execution efficiency and boot-tax ledger | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/models.py) | `src/forersi/workflow_runtimes/exploration_pool/models.py` | `ExecutionEfficiencySummary`, `SessionProgress` |
| Watchdog patrol loop and activity-spike wakeup orchestration | [shiweijiezero/fore-rsi@06238944](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflows/sidecar/watchdog/watchdog_loop.py) | `src/forersi/workflows/sidecar/watchdog/watchdog_loop.py` | `run_watchdog_loop`, `_wait_for_watchdog_patrol`, `_update_activity_and_detect_spike`, `consume_cross_process_watchdog_inbox` |
| Proportional budget pacing and oversight spend accounting | [shiweijiezero/fore-rsi@06238944](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflow_runtimes/monitoring/budget_pacing.py) | `src/forersi/workflow_runtimes/monitoring/budget_pacing.py` | `compute_proportional_pacing`, `compute_oversight_spend_breakdown`, `ProportionalPacingSnapshot`, `OversightSpendBreakdown` |

## Companion Verification Probe

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./verify_probe.py` | `audit_overhead_and_formation`, `simulate_merge_storm_waste`, `run_falsification_probe` | Verifies balanced single-anchor formation acceptance, detects >20% boot tax and >12% oversight polling drift, reproduces quadratic subset-supersession waste under uncapped merge storms, and flags both hardware starvation and queue saturation counterexamples |
