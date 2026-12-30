<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-default`

`TaskDefaultWorkflow` (`--workflow task-default`) is ForeRSI's general-purpose Task-layer workflow for software engineering, tabular modeling, algorithm competitions, systems optimization, and open-ended research. Parallel `Explorer` branches develop candidates in isolated Git checkouts, one or more `Experimenter` seats run and monitor all evaluations with plain code under `runtime/eval/workers/<seat>/`, fresh `Checker` contexts verify promotions blindly, and an anomaly-driven `Watchdog` breaks drifted turns early.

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

To adapt the exploration loop for a specific domain without rebuilding worker pools from scratch, subclass `TaskDefaultWorkflow` in your own Python package to layer `prompts_dirs` (`{% extends "task-default/..." %}`), `knowledge` (or package-local `knowledge_dirs`), `extra_prompt_context()`, `extra_role_tools()`, or submission validation hooks. You can also mount extra packages from `local/knowledge/` or `knowledge/` via `--knowledge` or `Coordinator` `submit_task`, and shard `<pkg>` or `<pkg>/<category>` slices per `Explorer` seat via `AgentAllocation.knowledge`. See [Custom Workflows](../../../../../docs/workflows.md) for the complete SDK tutorial.

## Inputs and outputs

- Inputs: A `--task` file or Coordinator chat goal defining evaluation criteria, fixed constraints, stop conditions, budgets, and team role counts, plus optional read-only `--reference` session directories that Explorers and Experimenters can inspect directly for ideas, baselines, code patterns, or prior `knowledge/` cards.
- Session-root living briefs: `operator_intent.md`, `target_profile.md`, `reference_landmarks.json`, and `report.md` live directly at the session root, paired with `explorations/exploration_map.md` (with its SQLite-projected whole-tree causal overview table) and SVG/PNG progress charts in `report_assets/`.
- Workspaces and exploration store: Isolated candidate CoW checkouts under `workspaces/<id>-<slug>/` (pre-provisioned on `SELECT_DIRECTION` and automatically reclaimed after retirement exports `workspace.patch`), deterministic under-8-KB structured `record.md` summaries alongside `artifacts/` under `explorations/<id>-<slug>/`, and `explorations/lineage.sqlite3`.
- Evaluation workspaces and optional hidden holdouts: Each `Experimenter` owns `runtime/eval/workers/<seat>/` for its own plain scripts, logs, and optional `cleanup.sh`, reading peer worker directories freely without lock tables or DSL contracts. Overfitting-sensitive tasks place raw hidden test sets and per-item logs outside `<session>` under `<output-dir>/.private_eval/<session>/` (`private_eval_dir`, invisible to `Explorer`).
- Curated knowledge: Mounted `knowledge/general/` snapshots under `runtime/knowledge/` paired with session-curated 9-section `knowledge/` living-wiki articles maintained by `sidecar-knowledge-live` (`knowledge-1`) as sole writer (async post-`#0` opening pioneer pass, gentle periodic or message-driven wakes, private-draft atomic publishing with two-level hierarchical `index.md` -> `<category>/index.md` indexes and path/link checks, spot-checked asynchronously by `Watchdog`).

## Operating boundaries

- Greenfield and brownfield `#0` bootstrap: When baseline code already exists, `Experimenter` prepares `runtime/eval/workers/<seat>/` and evaluates `#0` while explorers calibrate bottlenecks in parallel. When the repository starts empty, `Experimenter` prepares `runtime/eval/workers/<seat>/` in parallel while `Explorer-1` builds a minimal runnable `#0` and iterates until `#0` succeeds, then sibling `Explorer` seats fan out.
- Plain-code `Experimenter` orchestration and objective facts: `Experimenter` sees the full queue via `list_experiment_queue()` and decides how to batch, run concurrently, tier fast screens ahead of full runs, or run ablations using plain scripts. Multiple `Experimenter` seats coordinate directly via `send_team_message`. `Experimenter` never decides promotion: it records pure objective `ExperimentResultRecord` facts (`candidate_id`, `label`, optional `metrics`, `checks`, `artifacts`, `summary`, `elapsed_seconds`, optional `hidden_detail_paths`) via `submit_result(...)` and wakes the corresponding `Explorer` immediately. Changing evaluation criteria simply introduces a new `label` paired with a `#0` baseline run under that label.
- Idle `$0` sleep, periodic self-watching, and pause safety: `Experimenter` sleeps at `$0` when the queue and background runs are empty. During long background jobs, it schedules periodic `wake_after_seconds` check-ins to inspect live logs and hardware directly, fixing hangs or early-stopping obvious duds immediately. Pausing a session (including `--pause-after-cost`) pauses LLM agents only without killing running background experiments or warm services; only explicit `stop` runs optional `runtime/eval/workers/<seat>/cleanup.sh` scripts and reaps local process groups.
- Read-only immutability, 5-step nonlinear graph, and `55%` rotation: Baseline `#0`, published `mature` checkouts, `--reference` sessions, and `SharedCache` stay unmodified in place; follow-up edits branch a new child node via `parent_exploration_ids` from any settled node (`#0`, current leader, historical node, multi-parent merge, or greenfield root). Explorers move freely across `STUDY <-> SELECT_DIRECTION <-> WORK <-> AWAIT_EXPERIMENT`, message `knowledge/knowledge-1` directly via `send_team_message(scope="member")` whenever primary evidence disproves a card, and route every exit (both accept and retire) through `WORK -> BLIND_CHECK` where independent `Checker` decides `SELECT_DIRECTION`, `WORK`, or `STUDY`. Stateful conversations stay alive through Compaction 1 (appending a plain-language tail reminder pointing to core anchors and the seat's filtered text transcript view paired with the complete raw transcript for selective multi-pass `read_file` without altering the cached prefix) and rotate onto `-2/-3` successor seats via `< 12 KB` briefings pointing to the latest 3 shifts' filtered text views, complete raw transcripts (`[Lstart-Lend]` pointers), and shift directory index (`handoffs/history.py`) only after two auto-compactions rebound to the `55%` context watermark.
- Live hot-switch support: When managed by `rsi-default` or updated via `<session>/runtime/.workflow-switch`, `TaskDefaultWorkflow` swaps delegated hooks, `prompts/`, `knowledge/`, and quotas live with under-1 ms fault rollback while pinning in-flight nodes to their starting workflow.
