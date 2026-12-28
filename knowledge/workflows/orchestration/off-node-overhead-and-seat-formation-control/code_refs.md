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
| Watchdog quiet-horizon and queue-breaker tuning | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflows/sidecar/watchdog/wakeup_monitor.py) | `src/forersi/workflows/sidecar/watchdog/wakeup_monitor.py` | `derive_watchdog_checkin_horizon_seconds`, `cap_watchdog_checkin_horizon`, `_evaluate_queue_circuit_breakers` |

## Companion Verification Probe

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./verify_probe.py` | `audit_overhead_and_formation`, `simulate_merge_storm_waste`, `run_falsification_probe` | Verifies balanced single-anchor formation acceptance, detects >20% boot tax and >12% oversight polling drift, reproduces quadratic subset-supersession waste under uncapped merge storms, and flags both hardware starvation and queue saturation counterexamples |
