<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-default`

`TaskDefaultWorkflow` (`--workflow task-default`) is ForeRSI's general-purpose Task-layer workflow for software engineering, tabular modeling, algorithm competitions, systems optimization, and open-ended research. It coordinates parallel `Explorer` branches in isolated Git checkouts, schedules shared evaluation units (`experiment_resources.units` covering GPUs/NPUs, CPU clusters, benchmark servers, simulators, or hardware rigs) through `Experimenter`, verifies promotions blindly in fresh `Checker` contexts, and breaks drifted turns early with an anomaly-driven `Watchdog`.

Choose `--workflow task-default` when you want a direct single-layer task run without an outer `rsi-default` supervisor, or omit `--workflow` to let `rsi-default` manage `task-default` automatically as its inner workflow.

## Launch and customization

Launch a direct single-layer task run:

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

Verify contracts and rendered prompts before running:

```bash
forersi check --workflow task-default --task house-prices-cpu
```

To adapt the exploration loop for a specific domain without rebuilding worker pools from scratch, subclass `TaskDefaultWorkflow` in your own Python package to layer `prompts_dirs` (`{% extends "task-default/..." %}`), `knowledge_bases` (or package-local `knowledge_base_dirs`), `extra_prompt_context()`, `extra_role_tools()`, or submission validation hooks. You can also mount extra packages from `local/knowledge_bases/` or `knowledge_bases/` via `--knowledge-base` or `Coordinator` `submit_task`, and shard subsets per `Explorer` seat via `AgentAllocation.knowledge_bases`. See [Custom Workflows](../../../../../docs/workflows.md) for the complete SDK tutorial.

## Inputs and outputs

- Inputs: A `--task` file or Coordinator chat goal defining evaluation commands, fixed constraints, stop conditions, budgets, and team role counts, plus optional read-only `--reference` sessions for adopting a verified frontier node as `#0`, branching child explorations from prior snapshots, or importing `shared/` and `knowledge_base/` files.
- Workspaces and exploration store: Isolated candidate Git checkouts under `workspaces/<id>-<slug>/`, per-node records and `artifacts/` under `explorations/<id>-<slug>/`, `explorations/lineage.sqlite3`, and `explorations/frontier_brief.md`.
- Shared team artifacts: `shared/operator_intent.md`, `shared/target_profile.md`, `shared/research_corpus.md`, `shared/reference_landmarks.json`, `shared/experiment_runbook.md`, optional `shared/on_mature_promoted.py` post-promotion deliverable hook, and reusable `shared/` capability probes parameterized by workspace.
- Deliverables and reports: Mounted `knowledge_bases/task-default/` snapshots under `runtime/knowledge_bases/` paired with session-promoted `knowledge_base/` articles co-verified on `mature` breakthroughs, post-check global deliverables published by `on_mature_promoted`, `report.md`, and SVG/PNG progress charts in `report_assets/`.

## Operating boundaries

- Cold-start overlap, fast-track `screen -> full` promotion, and continuous idle infra: On multi-slot cold starts without `--reference`, `Explorer` slots overlap primary literature/repo study (`STUDY_PRIMARY`) with unmodified `#0` checkout bring-up (`PREPARE_BASELINE`) and parallel workspace exploration while `Experimenter` prepares `shared/experiment_runbook.md` and runs `#0` across leased evaluation units. When `Experimenter` verifies unmodified `#0` metrics and `shared/target_profile.md` is calibrated, `#0` promotes directly to `mature` (leaving `checker_name` unset so provenance stays honest), expanding up to `2x` base quota strictly on allocations where `--elastic-slots` is enabled. Queue ordering prioritizes `#0`, then `screen`-verified `full` promotion runs (including zero-edit direct promotions via `submit_next_action(..., action="advance_experiment", queue_full_directly=True)`), then `screen` runs ahead of unscreened bare `full` sweeps, while `Experimenter` owns evaluation turnaround without restricting `Explorer` architecture: compatible candidates reuse resident warm environments or live-reload hooks (`execution_mode` in `"hot_reload"` or `"warm_reuse"`), structural or launch-config overhauls chain back-to-back in zero-gap detached `"cold_start"` pipelines, and every run settles in seconds via `experiment_report.json` (`startup_load_seconds`, `active_eval_seconds`, `profile_paths`, and executed `experiment_commands`, with `experiment_report.md` optional). Whenever evaluation units and the queue sit idle in `AWAIT_QUEUE`, `Experimenter` audits concrete on-disk frontier gaps (`#0` screen reference baselines, mounted diagnostic outputs such as `shared/findings.json`, warm-reuse/live-reload harnesses, and stage-replay fixtures) and runs bounded single-focus infrastructure turns (yielding in `<1.5s` when candidates queue) until every applicable artifact exists on disk.
- Read-only immutability: Baseline `#0`, published `mature` checkouts, imported `--reference` sessions, and `shared_cache` assets stay unmodified in place; follow-up edits branch a new child node via `parent_exploration_ids`.
- Evaluation parity, reference calibration, and pause-safe leases: Candidate outputs write to `$ARTIFACTS_DIR` instead of Git checkouts or global deliverables before blind review, and built-in submission hooks enforce released hardware resources, non-empty per-node `artifacts/` outputs on `"valid"` measurements, and `"valid"`-backed `adopted_conditions` before persisting reports or promotions. When the team introduces multi-tier fast screens (`status="reference"`) after `#0` is already settled, `Experimenter` calibrates `#0` under the same reference condition via `record_baseline_reference_measurements` without altering `#0`'s `mature` status or `valid` metrics. Session pauses (`[|| Pause]` or budget/quota pauses) preserve healthy running background experiment leases in `checkpoint.json` so `forersi resume` picks up live PIDs and completed `artifacts/` seamlessly, whereas `forersi stop`, `forersi delete`, `kick_and_respawn`, and `invalidate` tear down local process trees and run `cleanup_command`. Condition-adopting mid-run promotions (and all promotions on tasks without scalar conditions) run `shared/on_mature_promoted.py` in the background so pure `adopted_conditions=[]` stepping stones never overwrite an active metric leader's deliverables, while terminal closeout holds final hook execution and `TaskStop` until the resident Coordinator verifies the on-disk deliverables against `shared/operator_intent.md`.
- Live hot-switch support: When managed by `rsi-default` or updated via `<session>/runtime/.workflow-switch`, `TaskDefaultWorkflow` swaps delegated hooks, `prompts/`, `knowledge_base/`, and quotas live with under-1 ms fault rollback while pinning in-flight nodes to their starting workflow.
