<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Stigmergy Oversight, De-Poisoned Turn-1 Briefings, and Blind Verification

This guide defines how ForeRSI coordinates autonomous roles through shared on-disk truth (Stigmergy), zero-prose blind review, mid-turn preemption, and causal accountability.

## 1. Decentralized Stigmergy and Natural Single-Writer Ownership

- Never funnel concurrent worker slots or mid-turn recoveries through a centralized `Coordinator` approval queue. Workers coordinate asynchronously at zero lock cost by reading shared on-disk truth, where each artifact has one natural primary-contact author:
  1. `shared/operator_intent.md` & `shared/decision_ledger.md`: authored solely by `Coordinator`, expanding terse user remarks and implicit quality bars into a thorough, unambiguous task charter while reading `GlobalSituationSnapshot` in zero-blocking read-only mode.
  2. `shared/target_profile.md`: authored solely by the `Explorer` holding the `STUDY_PRIMARY` single-writer token (`cold_start`, `calibrate_baseline`, `restudy_impasse`); peer slots broadcast newly falsified assumptions via `send_team_message`.
  3. `shared/experiment_runbook.md` & `shared/` evaluation harnesses: authored solely by `Experimenter` during `STUDY_ENVIRONMENT` and host updates (or `PREPARE_BASELINE` `Explorer` when `Experimenter` is omitted).
  4. `explorations/<id>-<label>/record.md`: authored by the owning `ExplorerSlot`; `experiment_report.{json,md}` authored by the measuring `Experimenter`.
  5. `explorations/frontier_brief.md` & `report.md`: generated 100% deterministically by the host singleflight publisher from SQLite measurements and usage ledgers.
  6. `<session>/knowledge_base/`: proposed first-hand via optional `KnowledgeNote` when an `Explorer` concludes a verified `mature` breakthrough, checked in the same blind `sidecar-checker` turn at zero extra turn cost, and committed under the single `KnowledgeBase` lock. Heavy multi-session deduplication and external literature surveys run offline via `sidecar-knowledge`.

## 2. Mid-Turn Preemption vs De-Poisoned Respawn (`16-24 KB` `Turn1Briefing`)

- Keep continuous conversations for healthy stateful workers (`Explorer`, `Experimenter`), rotating at clean unit-of-work boundaries on physical context degradation via `Turn1Briefing(kind="boundary")`.
- Separate the two mid-turn control primitives strictly:
  1. `preempt_and_steer`: use ONLY when the worker's reasoning direction and code are healthy and an urgent objective fact (updated `operator_intent.md`, newly measured hardware limit, demoted parent node) must be injected in place without losing conversation context.
  2. `kick_and_respawn(KickDirective)`: use immediately (`<1s` process-tree kill, lossless transcript/token archiving, `attempts/attempt-<k>.patch` archive, clean parent checkout reset) when a worker skips primary study, piles glue wrappers, loops on repeated errors, or fails blind `Checker` review on direction/premise/bloat (Option A: retire falsified node `#k` intact and respawn fresh Turn 1 on `#k+1` from a clean state origin).
- Author rich `16-24 KB` four-section `Turn1Briefing` documents (Section A clarified stage goal, principles & objective defect phenomena; Section B verified code map, signatures & environment/probe commands; Section C predecessor `DeadEndAutopsy` without raw poisoned code; Section D historical invariants & acceptance checks). Never prescribe triple-backtick code patch recipes.

## 3. Zero-Prose Telemetry Header, Pure Priority-0 Watchdog, and Causal Rotation

- Feed `Checker`, `Watchdog`, and `rsi-default Supervisor` the deterministic `Zero-Prose Telemetry Header` (frontier vs `#0` deltas, cost-per-1% gain, raw `git diff --numstat`, raw exit codes, and `InFlightPulseMonitor` streaks) before any author narrative so reviewers never fall into sycophantic agreement.
- Keep `Watchdog` (`sidecar-watchdog`) strictly on zero-token sleep when runs are healthy—never wake on fixed periodic timers just to say `observe`. Wake `Watchdog` only on hard `InFlightPulseMonitor` anomalies, consecutive non-advancing node settlements, or urgent integrity alerts to enforce Priority-0 work logic directly via `<1s` `kick_and_respawn` or pool integrity repair.
- Reset `Checker` to zero context before every blind review (preferring cross-family models). Rotate `Watchdog` strictly on causal evidence—missed-interception joint accountability (when `Checker` rejects on `premise_or_bloat` a node `Watchdog` previously passed), `rsi-default` catching rubber-stamping or patch micromanagement, or physical context high-water mark—never on arbitrary round-count caps.
