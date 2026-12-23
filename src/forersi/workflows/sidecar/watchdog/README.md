<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) is ForeRSI's anomaly-triggered oversight circuit breaker for live or saved sessions. During healthy runs, `Watchdog` sleeps at zero idle tokens and programs its own routine wakeup contract via `WatchdogWakePolicy` (`wake_policy` on `submit_watchdog_audit`) alongside a non-bypassable host safety floor. Routine triggers cover foundation file commits, worker tool-call or `<= 120`-line micro-slice read churn, unprobed edits, live workspace growth, single-slot `report_no_viable_direction` parking, batched node settlements, and bounded check-in horizons (`next_check_after_seconds`, capped at 1800 seconds while work is live), while deterministic emergency circuit breakers always wake immediately.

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
- Outputs and interventions: Published review reports under `watchdog/` (`published.json`) in both attached and standalone read-only `--reference` runs, plus live in-process interventions when attached to a parent workflow: objective `preempt_and_steer` factual updates to healthy in-flight roles, `<1s` `kick_and_respawn` clean Turn-1 handoff resets for drifted slots (`kick_disposition="preserve_node"` to snapshot a safety patch and continue an active candidate and its slot drafts in place, or `kick_disposition="reset_and_retire"` to archive and retire a falsified candidate), pool repairs (`invalidate_node_ids`, `demote_mature_node_ids`, or `role_quotas` rebalancing), and non-blocking escalations to the resident Coordinator when multiple branches stall on a shared charter, evaluation-budget, concurrency, or baseline constraint.
- Self-controlled wakeup policy: On each audit, `Watchdog` can tune `wake_policy` (`min_quiet_seconds`, `snooze_members_until_step_change` for already-verified active turns, `focus_members` for newly steered slots, `settle_batch_size`, `wake_on_intent_update`, and pulse overrides `step_churn_tool_calls`, `max_turn_micro_slice_reads`, `min_unprobed_writes`, and `min_workspace_growth_added_lines`) while `Coordinator` turns and passive experiment-wait steps stay excluded from routine worker churn counts. Regardless of `wake_policy`, the host always wakes `Watchdog` immediately on direct `Coordinator.steer_watchdog` alerts, task revisions, causal resets, hard tool-error loops, multi-compaction degradation, pool or experiment blockers, frontier stall or self-retire streaks, and abnormal inner `Watchdog` stops.

## Operating boundaries

- Oversight without ghostwriting: `Watchdog` never modifies workflow `.py`/`.j2` source files, never writes `shared/` runbooks or `knowledge_base/` articles, and never prescribes line-by-line code patch recipes inside steer or kick briefings.
- Causal accountability: If `Watchdog` passes a flawed node via `observe` that `Checker` subsequently rejects on `premise_or_bloat`, the host triggers a causal accountability reset so a fresh zero-corruption `Watchdog` takes over.
