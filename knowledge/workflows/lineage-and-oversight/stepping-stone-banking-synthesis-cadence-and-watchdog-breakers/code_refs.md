<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Stepping-Stone Banking, Synthesis Cadence, and Watchdog Circuit Breakers

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Lineage pool, measurement invalidation, and node demotion | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/pool.py) | `src/forersi/workflow_runtimes/exploration_pool/pool.py` | `ExplorationPool`, `PoolChangeMonitor`, `invalidate_measurements` |
| Unabsorbed stepping-stone and synthesis-cadence queries | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/lineage_queries.py) | `src/forersi/workflow_runtimes/exploration_pool/lineage_queries.py` | `SynthesisCadenceSummary`, `UnabsorbedAdoptableNodes` |
| Blind Checker pool workflow and checkpoint orchestration | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/exploration_pool/lead_checker_workflow.py) | `src/forersi/workflow_runtimes/exploration_pool/lead_checker_workflow.py` | `LeadCheckerPoolWorkflow`, `LeadCheckerCheckpoint` |
| Watchdog decision schema, audit tool, and wakeup breakers | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflows/sidecar/watchdog/tools.py) | `src/forersi/workflows/sidecar/watchdog/tools.py` | `WatchdogDecision`, `AuditorAgent`, `submit_watchdog_audit`, `resolve_steerable_target_members` |

## Companion Verification Probe

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./verify_probe.py` | `classify_promotion`, `evaluate_watchdog_breakers`, `simulate_stepping_stone_compounding`, `run_falsification_probe` | Verifies orthogonal stepping-stone preservation under asynchronous parallel trunk advances, rejects unverified/mega-merge/rubber-stamp promotions, confirms upstream demotion stops descendant KL pollution, and tests all four Watchdog circuit breakers |
