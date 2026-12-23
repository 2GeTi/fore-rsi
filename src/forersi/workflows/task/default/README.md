<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-default`

`TaskDefaultWorkflow` (`--workflow task-default`) is ForeRSI's general-purpose Task-layer workflow for software engineering, tabular modeling, algorithm competitions, and open-ended research. It coordinates parallel `Explorer` branches in isolated Git checkouts, schedules shared hardware evaluations through `Experimenter`, verifies promotions blindly in fresh `Checker` contexts, and breaks drifted turns early with an anomaly-driven `Watchdog`.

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

To adapt the exploration loop for a specific domain without rebuilding worker pools from scratch, subclass `TaskDefaultWorkflow` in your own Python package to layer `prompts_dirs` (`{% extends "task-default/..." %}`), `knowledge_base_dirs`, `extra_prompt_context()`, `extra_role_tools()`, or submission validation hooks. See [Custom Workflows](../../../../../docs/workflows.md) for the complete SDK tutorial.

## Inputs and outputs

- Inputs: A `--task` file or Coordinator chat goal defining evaluation commands, fixed constraints, stop conditions, budgets, and team role counts, plus optional read-only `--reference` sessions for adopting a verified frontier node as `#0`, branching child explorations from prior snapshots, or importing `shared/` and `knowledge_base/` files.
- Workspaces and exploration store: Isolated candidate Git checkouts under `workspaces/<id>-<slug>/`, per-node records and `artifacts/` under `explorations/<id>-<slug>/`, `explorations/lineage.sqlite3`, and `explorations/frontier_brief.md`.
- Shared team artifacts: `shared/operator_intent.md`, `shared/target_profile.md`, `shared/research_corpus.md`, `shared/reference_landmarks.json`, `shared/experiment_runbook.md`, optional `shared/on_mature_promoted.py` post-promotion deliverable hook, and reusable `shared/` capability probes parameterized by workspace.
- Deliverables and reports: Promoted `knowledge_base/` articles co-verified with `mature` breakthroughs, post-check global deliverables published by `on_mature_promoted`, `report.md`, and SVG/PNG progress charts in `report_assets/`.

## Operating boundaries

- Cold-start overlap and elastic slot parallelism: On multi-slot cold starts without `--reference`, `Explorer` slots overlap primary literature/repo study (`STUDY_PRIMARY`) with unmodified `#0` checkout bring-up (`PREPARE_BASELINE`) while `Experimenter` prepares `shared/experiment_runbook.md`, waiting for all three foundation pieces and `#0` profile calibration before opening Wave-1 `SELECT_DIRECTION` branches. During active exploration, single-writer mid-run restudies (`restudy_impasse` or `request_primary_study`) never freeze healthy peer `Explorer` slots, and one lookahead coding slot pipelines direction selection and implementation while hardware units are executing measurements.
- Read-only immutability: Baseline `#0`, published `mature` checkouts, imported `--reference` sessions, and `shared_cache` assets stay unmodified in place; follow-up edits branch a new child node via `parent_exploration_ids`.
- Evaluation parity, closeout audit, and cleanup: Candidate outputs write to `$ARTIFACTS_DIR` instead of Git checkouts or global deliverables before blind review, and built-in submission hooks enforce released hardware resources, non-empty per-node `artifacts/` outputs on `"valid"` measurements, and `"valid"`-backed `adopted_conditions` before persisting reports or promotions. Condition-adopting mid-run promotions (and all promotions on tasks without scalar conditions) run `shared/on_mature_promoted.py` in the background so pure `adopted_conditions=[]` stepping stones never overwrite an active metric leader's deliverables, while terminal closeout holds final hook execution and `TaskStop` until the resident Coordinator verifies the on-disk deliverables against `shared/operator_intent.md`. Valid measurements require full workload parity against `#0` with verified local and remote process cleanup (`track_experiment(..., cleanup_command=...)` and `release_interrupted_lease`).
- Live hot-switch support: When managed by `rsi-default` or updated via `<session>/runtime/.workflow-switch`, `TaskDefaultWorkflow` swaps delegated hooks, `prompts/`, `knowledge_base/`, and quotas live with under-1 ms fault rollback while pinning in-flight nodes to their starting workflow.
