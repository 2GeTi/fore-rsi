<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `rsi-default`

`RsiDefaultWorkflow` (`--workflow rsi-default`) is ForeRSI's default entry workflow when `--workflow` is omitted. On direct task runs, it pre-seeds and launches a managed inner task session (`task-default`, `task-inference`, or a custom workflow directory) with zero outer cold-start LLM tokens, then keeps outer supervision asleep at zero tokens while the inner session closes the target gap cleanly.

Use `rsi-default` when you want ForeRSI to evolve the task workflow itself alongside the target codebase, or when evolving a standalone workflow directory from saved `--reference` runs. Pass `--workflow task-default` or `--workflow task-inference` for a direct single-layer run with no outer supervisor.

## Launch and lifecycle

Start a new session with default two-layer supervision, or evolve a workflow explicitly from prior `--reference` runs:

```bash
forersi --session house-prices --task house-prices-cpu
```

```bash
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-throughput \
  --task tasks/rsi-default/rsi-inference.md
```

Run `forersi check` before a multi-hour run to verify both `rsi-default` and its coupled inner task workflow together, or add `--static-only` for a sub-second 0-token check. Stopping, pausing, or resuming the outer session (`forersi stop`, `forersi resume`, double `Ctrl+C`) cascades cleanly to managed inner sessions, while outer `Watchdog` remains optional via role quota allocation.

## Inner bootstrap and wakeup triggers

Unless `auto_launch_inner_session=false` selects offline `--reference` evolution or cold-start custom workflow authoring, the host validates inner model pricing, backend authentication, elastic-slot settings, and snapshotted skills plus knowledge slices on `inner_roles`, seeds baseline `#0`, and launches the managed inner session from `workflow.working_directory` under a 60-second startup check. If the inner launch fails to reach `RUNNING`, the host reaps the child process, cleans partial terminal and storage state, and falls back to `BOOTSTRAP_BASELINE`.

Once running, outer `Supervisor` and outer `Watchdog` sleep at zero tokens until one of these conditions wakes them:

- Workflow friction is recorded in `<inner>/shared/upstream_graduation.md` or cross-seat structural stalls repeat.
- An inner deterministic evaluator fault (`fault_reason`), stalled non-empty queue with zero active execution, zero-evaluation burn, recent rolling-window hardware starvation, zero-diff retirement churn, or frontier/landmark stagnation breaker (including trailing zero-hardware local retirements) trips. Deduplicated structural breakers bypass routine cooldown on baseline `#0` so live waste never sits unreviewed, while protecting a freshly hot-switched overlay during its unsettled first lap from pre-switch rolling churn.
- An active live-switch hypothesis reaches its verification horizon, `Supervisor`'s explicit `next_check_after_seconds` window arrives (persisting sleep baselines and inner watermarks across pause and resume cycles), routine anti-thrashing cooldown saturates smoothly from parallel team cycle time, or a physically scaled wave of settled nodes completes (contracting smoothly from `max(6, explorer_slots)` on fast tasks toward `2` on hour-scale nodes).

Every `watchdog_reflection_interval` supervision cycles (default 5, 0 to disable; synced across managed inner sessions), `Supervisor` pairs a live Physical Reality Audit (checking resource conservation, output conservation on raw artifacts and unseen samples plus recurrence of previously logged defects, and pipeline fidelity directly on the host) with a full-owner strategic reflection comparing target-gap closure velocity against the share of budget burned, stepping back to Step 0 to challenge evaluation proxies, filtering gates, execution parallelism, and overall paradigm whenever sustained spend yields a flat external-goal slope alongside primary bottlenecks, single-node gain magnitude, wave-over-wave turnaround acceleration, per-node cost efficiency, and combined supervision spend share. On every wakeup, `Supervisor` weighs the upside of a structural overlay backed by under-1 ms automatic `.workflow-switch` rollback against the opportunity cost of leaving baseline `#0` crawling in place, rather than treating tiny incremental ticks or a prior rejected candidate as a reason to stay asleep.

## Inputs and outputs

| Area | Location and contents |
| --- | --- |
| Inputs | `--task` file or Coordinator chat goal, optional read-only `--reference` sessions (`explorations/lineage.sqlite3`, diffs, `shared/`, and transcripts), and combined outer plus inner budgets |
| Candidate workflows | Outer supervision mounts `knowledge/workflows/` and produces self-contained candidate packages under `workspaces/<id>-<slug>/` (delta files, Jinja2 block overrides, optional `knowledge` declarations, and overlay cards) runnable standalone via `--workflow <dir>` |
| Live switch state | `<inner>/runtime/.workflow-switch`, immutable inner snapshots under `<inner>/runtime/overlay_versions/<seq>-<slug>-<sha12>/` (retaining up to 8 versions, fallback stack depth 3, with overlay-only skills and knowledge isolated in `.overlay_mounts/`), and `<inner>/runtime/active_workflow.json` with under-1 ms rollback on unhandled faults |
| Graduation and reports | `shared/upstream_graduation.md` (marking `ready_for_l3_graduation` once blind-verified non-`#0` mature deltas exist, or `host_gaps_only_unverified` / `baseline_only` otherwise) listing verified workflow files and host-layer gaps for `forersi-maintain`, plus `report.md` and `explorations/frontier_brief.md` |

## Operating boundaries

### Live hot-switch scope and `super()` compositionality

Writing a candidate directory to `<inner>/runtime/.workflow-switch` materializes an immutable inner-owned snapshot under `<inner>/runtime/overlay_versions/` and keeps active experiments and SQLite stores intact. Live overlays run only the 6 delegated class attributes (`workflow_name`, `prompts_dirs`, `skills`, `knowledge`, `knowledge_dirs`, `explorer_quota_cap`) and 9 delegated `TaskDefaultWorkflow` hooks (`compaction_reanchor_paths`, `handoff_sections`, `effective_team_roles`, `extra_role_tools`, `extra_prompt_context`, `validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission`) on an isolated stateless policy delegate.

Every overridden hook must compose via `super().<hook>(...)` (recursion-guarded during live `.workflow-switch` and required for standalone `--workflow <dir>` parity), avoid mutating `self.*` or disk state, and raise `WorkflowValidationError` for intentional submission rejections. Structural overrides outside that surface (`__init__`, `agent_roles`, `extra_subflow_workers`, `run_workflow`, `on_mature_promoted`) require `forersi stop` followed by `forersi resume --workflow <dir>` or a fresh inner session.

### Isolation, lazy outer knowledge, and combined budget ownership

Outer supervision treats `--reference` sessions as read-only and snapshots inner skills and knowledge into `<inner>/runtime/` before launching. Outer `sidecar-knowledge-live` starts lazily only once outer empirical candidates settle or prior outer knowledge state (`staging_state.json` or published cards) exists. A relocatable `runtime/parent_outer_session.json` pointer ties outer and inner spend into one non-blocking real-time budget ledger owned by the outer session, covering both total USD limits and one-shot `--pause-after-cost` review checkpoints (mirrored into coupled running inner sessions). Resident `Coordinator` audits final deliverables before session closeout.
