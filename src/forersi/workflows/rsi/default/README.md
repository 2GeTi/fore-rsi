<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `rsi-default`

`RsiDefaultWorkflow` (`--workflow rsi-default`) is ForeRSI's default entry workflow when `--workflow` is omitted. On direct task co-evolution runs (unless `auto_launch_inner_session=false` selects offline `--reference` evolution or cold-start custom workflow authoring), the host validates inner model pricing, backend authentication, unauthorized elastic-slot switches, and snapshotted skills plus knowledge slices on `inner_roles`, seeds baseline `#0`, and launches the pre-seeded managed inner task session (`task-default`, `task-inference`, or a custom workflow directory) from `workflow.working_directory` under a 60-second startup check with zero outer cold-start or duplicate inner task-parsing LLM tokens. If the detached inner launch fails to reach `RUNNING`, the host reaps the child process, cleans any half-started terminal session, storage binding, and unlaunched `#0` baseline, and falls back cleanly to `BOOTSTRAP_BASELINE`. Once running, both outer `Supervisor` and outer `Watchdog` sleep at zero tokens while the inner session advances cleanly. Outer supervision wakes when `<inner>/shared/upstream_graduation.md` records workflow friction, cross-seat structural stalls repeat, an inner zero-evaluation burn or process-imbalance circuit breaker trips (inner spend or elapsed window reached with 0 formal evaluations, excessive off-node spend share, or evaluation-hardware idle rate `> 90%`), an active live-switch hypothesis reaches its verification horizon, or a full settled wave of at least 6 nodes completes. Every `constraints.watchdog_reflection_interval` supervision cycles (default 5, set to 0 to disable; dynamically adjustable through outer `Coordinator` revisions and synchronized across managed inner sessions), `Supervisor` steps back for a full-owner strategic reflection across primary bottlenecks, single-node breakthrough magnitude, wave-over-wave turnaround acceleration, per-node token/USD efficiency, and combined supervision spend share.

Use `rsi-default` when you want ForeRSI to improve the task workflow itself as well as the target codebase, or when evolving an existing workflow directory from saved `--reference` runs. Pass `--workflow task-default` or `--workflow task-inference` instead when you want a direct single-layer task run with no outer supervisor.

## Launch and lifecycle

Start a new session with default two-layer supervision, or launch explicitly against prior sessions to evolve a specific task workflow:

```bash
forersi --session house-prices --task house-prices-cpu
```

```bash
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-throughput \
  --task tasks/rsi-default/rsi-inference.md
```

Run `forersi check` before a multi-hour run to verify `rsi-default` static contracts and run a read-only source walkthrough covering both `rsi-default` and its coupled inner task workflow, or add `--static-only` for a sub-second 0-token check. Stopping, pausing, or resuming the outer session (`forersi stop`, `forersi resume`, `Ctrl+C` twice) cascades cleanly to managed inner sessions, while `Watchdog` remains optional via team quota allocation.

## Inputs and outputs

- Inputs: A `--task` specification (or interactive Coordinator goal) describing the inner task or workflow evolution target, optional read-only `--reference` sessions (`explorations/lineage.sqlite3`, candidate diffs, `shared/`, and `runtime/harnesses/` transcripts), and combined outer plus inner runtime/token/USD budgets.
- Candidate workflow directories: Outer supervision mounts `knowledge/workflows/` and produces self-contained candidate packages under `workspaces/<id>-<slug>/` (storing only modified delta files, Jinja2 block overrides, optional `knowledge` declarations, and highest-priority `knowledge/` overlay articles) runnable standalone via `forersi --workflow <dir>`.
- Live switch state: `<inner>/runtime/.workflow-switch` and `<inner>/runtime/active_workflow.json`, archiving prior snapshots under `<inner>/runtime/workflow_archive/` and rolling back unhandled hook or template faults in under 1 ms.
- Upstream handoff and reports: `shared/upstream_graduation.md` listing blind-verified mature workflow files and immutable host gaps for core promotion, alongside `report.md` and `explorations/exploration_map.md`.

## Operating boundaries

- Live hot-switch scope: Writing a candidate directory to `<inner>/runtime/.workflow-switch` swaps delegated `TaskDefaultWorkflow` policy hooks, `prompts/`, `knowledge/`, and team quotas while keeping active experiments and SQLite stores intact. Changing `agent_roles`, `run_workflow`, or custom subflow loops requires `forersi stop` followed by `forersi resume --workflow <dir>` or a fresh inner session.
- Isolation, pre-injection parity, and single-source budget guarantees: Outer supervision treats `--reference` sessions as strictly read-only, validates and snapshots inner skills and knowledge slices into `<inner>/runtime/` before publishing pre-seeded `revision_1.json` (inheriting outer cadence settings and binding the inner session only after `<inner>/runtime/workflow.json` reaches `RUNNING`), links a relocatable `runtime/parent_outer_session.json` pointer so outer and inner spend share one real-time budget ledger owned by the outer task revision, and audits final deliverables through the resident Coordinator before closing out the session.
