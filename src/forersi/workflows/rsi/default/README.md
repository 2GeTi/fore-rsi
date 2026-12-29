<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `rsi-default`

`RsiDefaultWorkflow` (`--workflow rsi-default`) is ForeRSI's default entry workflow when `--workflow` is omitted. On direct task runs, it pre-seeds and launches a managed inner task session (`task-default`, `task-inference`, or a custom workflow directory) with zero outer cold-start LLM tokens, then keeps outer supervision asleep at zero tokens while the inner session advances cleanly.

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
- An inner zero-evaluation burn or process-imbalance circuit breaker trips (inner spend or elapsed window reached with zero formal evaluations, excessive off-node spend share, or evaluation-hardware idle rate above 90%).
- An active live-switch hypothesis reaches its verification horizon, or a full wave of at least `max(6, active_explorer_slots)` settled nodes completes.

Every `watchdog_reflection_interval` supervision cycles (default 5, 0 to disable; synced across managed inner sessions), `Supervisor` runs a full-owner strategic reflection across primary bottlenecks, single-node gain magnitude, wave-over-wave turnaround acceleration, per-node cost efficiency, and combined supervision spend share.

## Inputs and outputs

| Area | Location and contents |
| --- | --- |
| Inputs | `--task` file or Coordinator chat goal, optional read-only `--reference` sessions (`explorations/lineage.sqlite3`, diffs, `shared/`, and transcripts), and combined outer plus inner budgets |
| Candidate workflows | Outer supervision mounts `knowledge/workflows/` and produces self-contained candidate packages under `workspaces/<id>-<slug>/` (delta files, Jinja2 block overrides, optional `knowledge` declarations, and overlay cards) runnable standalone via `--workflow <dir>` |
| Live switch state | `<inner>/runtime/.workflow-switch`, immutable inner snapshots under `<inner>/runtime/overlay_versions/<seq>-<slug>-<sha12>/` (retaining up to 8 versions, fallback stack depth 3, with overlay-only skills and knowledge isolated in `.overlay_mounts/`), and `<inner>/runtime/active_workflow.json` with under-1 ms rollback on unhandled faults |
| Graduation and reports | `shared/upstream_graduation.md` (marking `ready_for_l3_graduation` once blind-verified non-`#0` mature deltas exist, or `host_gaps_only_unverified` / `baseline_only` otherwise) listing verified workflow files and host-layer gaps for `forersi-maintain`, plus `report.md` and `explorations/frontier_brief.md` |

## Operating boundaries

- Live hot-switch scope: Writing a candidate directory to `<inner>/runtime/.workflow-switch` materializes an immutable inner-owned snapshot under `<inner>/runtime/overlay_versions/` and swaps delegated `TaskDefaultWorkflow` policy hooks, `prompts/`, `knowledge/`, and team quotas while keeping active experiments and SQLite stores intact. Overriding `__init__`, `agent_roles`, or `extra_subflow_workers` is rejected for live switching and requires `forersi stop` followed by `forersi resume --workflow <dir>` or a fresh inner session.
- Isolation, lazy outer knowledge, and combined budget ownership: Outer supervision treats `--reference` sessions as read-only, snapshots inner skills and knowledge into `<inner>/runtime/` before launching, and starts outer `sidecar-knowledge-live` lazily only once outer empirical candidates settle or prior outer knowledge state exists. A relocatable `runtime/parent_outer_session.json` pointer ties outer and inner spend into one real-time budget ledger owned by the outer session, covering both total USD limits and one-shot `--pause-after-cost` review checkpoints (mirrored into coupled running inner sessions). Resident `Coordinator` audits final deliverables before session closeout.
