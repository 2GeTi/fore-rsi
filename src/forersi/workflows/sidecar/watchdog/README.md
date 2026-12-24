<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) is ForeRSI's anomaly-triggered Priority-0 technical architect and return-on-compute circuit breaker for live or saved sessions across algorithms, model training, systems and compiler engineering, and Web or interactive product development. During healthy runs, `Watchdog` sleeps at zero idle tokens, skips writing routine `observe` status essays, and programs its own routine wakeup contract via `WatchdogWakePolicy` (`wake_policy` on `submit_watchdog_audit`) above a non-bypassable host safety floor.

Parent workflows (`task-default`, `task-inference`, `rsi-default`, `forersi-maintain`) attach `sidecar-watchdog` automatically under `<session>/subworkflows/sidecar-watchdog/` whenever `Watchdog` quota is allocated. Run `--workflow sidecar-watchdog` standalone with `--reference` to inspect any live or saved session externally in read-only forensic mode.

## Launch and embedding

Inspect a live or saved session externally:

```bash
forersi --session watchdog-forensics \
  --workflow sidecar-watchdog \
  --reference my-session
```

When attached in-process, `sidecar-watchdog` inherits the parent's `Watchdog` role quota, prompt overlays (such as `auditor/system.j2` domain blocks), read-only custom inspection tools from `extra_role_tools`, and exhaustion state automatically, and participates in cross-subworkflow `list_team_members` and `send_team_message` (`watchdogs/watchdog-*`). `Watchdog` keeps one continuous KV-cached conversation across wakeups and rotates only on causal missed-interception resets, outer replacements, or context-watermark handoffs.

## Inputs, visibility, and actions

- Inputs and skill-to-artifact visibility: Target session directory (attached parent or `--reference`), `shared/operator_intent.md` (falling back during pre-charter cold start to persisted raw task declarations under `runtime/task/revision_*.json`), snapshotted `SKILL.md` playbooks under `runtime/skills/skills/` juxtaposed on Screen 1 against per-role mounted skills, on-disk `shared/` diagnostic and acceleration artifacts (`shared/findings.json`, hot-reload hooks, sublayer captures, and `MISSING` alerts), Screen-1 evaluation-queue backlog and hardware pipeline saturation (`queued_for_experiment` tier breakdown, oldest queued wait seconds, idle-hardware gap seconds, and estimated queue drain seconds), session `hot_reload` / `warm_reuse` / `cold_start` execution counts and load-vs-eval time share, `cache/{repos,literature}/` genuine external-grounding streaks, `explorations/lineage.sqlite3` (including live multi-parent synthesis cadence and subset-overlap detection), candidate workspaces, raw `artifacts/` (including rendered `1440px` desktop and `375px` mobile screenshots on UI tasks), and live transcripts.
- Full-lifecycle technical supervision: Inside a single-layer session (`task-default`, `task-inference`, `forersi-maintain`), `Watchdog` oversees workers (`Explorer`, `Experimenter`, `Maintainer`) across evaluation fidelity and `#0` fast-screen reference baseline alignment, primary external-floor and official-tutorial study (plus mid-run restudy on new sub-bottlenecks), dynamic bottleneck shifts and architectural subtraction, lossless sub-mechanism recovery from retired hybrid nodes, end-to-end evaluation turnaround and intra-node multi-round `screen` iteration, and balanced search-tree synthesis cadence (`<= 2` concurrent in-flight multi-parent merges spaced by `> 2` non-merge exploration nodes, with zero covered subset merges). Inside `rsi-default`, an outer `Watchdog` oversees both the outer `Supervisor`/`Checker` and the managed inner task session.
- Selective reports, interventions, and upstream graduation: On routine healthy `observe` check-ins, leaving `summary=""` and `corruption_self_and_peer_check=""` updates `checkpoint.json` heartbeat watermarks and `wake_policy` directly without writing a file to `watchdog/`. `Watchdog` publishes a Markdown report to `watchdog/` (`published.json`, plus `interventions.json` on active interventions) whenever it selectively fills `summary` for a milestone diagnosis, runs in standalone `--reference` forensic mode, or executes an intervention: direct `preempt_and_steer` tech-lead feedback, `<1s` `kick_and_respawn` clean Turn-1 resets (`kick_disposition="preserve_node"` or `"reset_and_retire"`), `ExplorationPool` repairs (`invalidate_node_ids`, `demote_mature_node_ids`, `role_quotas`), non-blocking `Coordinator` escalations (`intent_ambiguity_notice`), or verified workflow/harness bottleneck notes recorded into `shared/upstream_graduation.md` (`upstream_graduation_note`).
- Self-controlled wakeup policy: On each check-in, `Watchdog` tunes `wake_policy` (`min_quiet_seconds`, defaulting to `180` seconds, incremental `snooze_members_until_step_change` and `unsnooze_members`, `focus_members`, `settle_batch_size`, `wake_on_intent_update`, and pulse watermarks `step_churn_tool_calls`, `max_turn_micro_slice_reads`, `min_unprobed_writes`, and `min_workspace_growth_added_lines`). Context compactions honor `min_quiet_seconds` and active step snoozes unless paired with same-turn tool or unprobed-edit stalls (leaving clean high-water turn handoffs to automatic step-end seat rotation), while `Coordinator` turns, passive experiment-wait steps, and read-only evaluation/review roles (`Experimenter`, `Checker`, `Watchdog`, `Curator`) stay excluded from authoring workspace-growth and unprobed-edit counts. Cold-start `target_profile.md` and `experiment_runbook.md` notifications coalesce into `#0` settlement (`baseline_settled`), and the host always wakes `Watchdog` immediately on direct `Coordinator.steer_watchdog` alerts, causal resets, hard tool-error loops, idle hardware units while queued candidates wait (`idle_units_with_queued_experiments`), sustained evaluation-queue backlog pressure (`experiment_queue_backlog_pressure`, auto-lifting `Experimenter` step snoozes), held idle leases lacking an active foreground `exec` call during read churn (or dead detached PIDs), pool or experiment blockers, frontier stall or self-retire streaks, and abnormal inner `Watchdog` stops.

## Operating boundaries

- Oversight without ghostwriting: `Watchdog` never modifies workflow `.py`/`.j2` source files, never ghostwrites `shared/` runbooks or `knowledge_base/` articles, and never prescribes line-by-line code patch snippets inside steer or kick briefings.
- Causal accountability: If `Watchdog` passes a flawed node via `observe` that `Checker` subsequently rejects on `premise_or_bloat`, the host triggers a causal accountability reset so a fresh zero-corruption `Watchdog` takes over.
