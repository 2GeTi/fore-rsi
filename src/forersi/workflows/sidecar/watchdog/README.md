<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) is ForeRSI's anomaly-triggered oversight circuit breaker for live or saved sessions. During healthy runs, `Watchdog` sleeps at zero idle tokens and wakes on foundation file commits, mid-step tool-call churn or live workspace growth checkpoints, single-slot `report_no_viable_direction` parking or local self-retire streaks, hard in-flight anomalies, node settlements, or bounded adaptive check-in horizons to catch wrong-direction churn, premature give-ups, messy exploratory patchwork, hollow smoke probes, and corrupted measurements early.

Parent workflows (`task-default`, `task-inference`, `rsi-default`, `forersi-maintain`) attach `sidecar-watchdog` automatically under `<session>/subworkflows/sidecar-watchdog/` whenever `Watchdog` quota is allocated. Run `--workflow sidecar-watchdog` standalone with `--reference` to audit any live or saved session externally in read-only forensic mode.

## Launch and embedding

Inspect a live or saved session externally:

```bash
forersi --session watchdog-forensics \
  --workflow sidecar-watchdog \
  --reference sglang-round1
```

When attached in-process, `sidecar-watchdog` inherits the parent's `Watchdog` role quota, prompt overlays, and exhaustion state automatically. `Watchdog` keeps one continuous KV-cached conversation across wakeups and rotates only on causal missed-interception resets, outer replacements, or context-watermark handoffs.

## Inputs, visibility, and actions

- Inputs: Target session directory (attached parent or `--reference`), `shared/operator_intent.md` (falling back during pre-charter cold start to persisted raw task declarations under `runtime/task/revision_*.json`), `explorations/lineage.sqlite3`, candidate workspaces, `shared/` harnesses, raw `artifacts/`, and agent transcripts.
- Hierarchical layer visibility: Inside a single-layer task session (`task-default`, `task-inference`, `forersi-maintain`), `Watchdog` oversees task workers and cross-checks `Checker`-approved `mature` nodes against full source modules and raw `artifacts/` without seeing any outer Workflow layer. Inside `rsi-default`, an outer `Watchdog` oversees both the outer `Supervisor`/`Checker` and the managed inner task session.
- Outputs and interventions: Published audit reports under `watchdog/` (`published.json`) in both attached and standalone read-only `--reference` runs, plus live in-process interventions when attached to a parent workflow: objective `preempt_and_steer` factual updates to healthy in-flight roles, `<1s` `kick_and_respawn` clean Turn-1 handoff resets for drifted slots (`kick_disposition="preserve_node"` to snapshot a safety patch and continue an active candidate and its slot drafts in place, or `kick_disposition="reset_and_retire"` to archive and retire a falsified candidate), pool repairs (`invalidate_node_ids`, `demote_mature_node_ids`, or `role_quotas` rebalancing), and non-blocking escalations to the resident Coordinator when multiple branches stall on a shared charter, evaluation-budget, concurrency, or baseline constraint.

## Operating boundaries

- Oversight without ghostwriting: `Watchdog` never modifies workflow `.py`/`.j2` source files, never writes `shared/` runbooks or `knowledge_base/` articles, and never prescribes line-by-line code patch recipes inside steer or kick briefings.
- Causal accountability: If `Watchdog` passes a flawed node via `observe` that `Checker` subsequently rejects on `premise_or_bloat`, the host triggers a causal accountability reset so a fresh zero-corruption `Watchdog` takes over.
