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

To adapt the exploration loop for a specific domain without rebuilding worker pools from scratch, subclass `TaskDefaultWorkflow` in your own Python package to layer `prompts_dirs` (`{% extends "task-default/..." %}`), `knowledge` (or package-local `knowledge_dirs`), `extra_prompt_context()`, `extra_role_tools()`, or submission validation hooks. You can also mount extra packages from `local/knowledge/` or `knowledge/` via `--knowledge` or `Coordinator` `submit_task`, and shard `<pkg>` or `<pkg>/<category>` slices per `Explorer` seat via `AgentAllocation.knowledge`. See [Custom Workflows](../../../../../docs/workflows.md) for the complete SDK tutorial.

## Inputs and outputs

- Inputs: A `--task` file or Coordinator chat goal defining evaluation commands, fixed constraints, stop conditions, budgets, and team role counts, plus optional read-only `--reference` sessions for adopting a verified frontier node as `#0`, branching child explorations from prior snapshots, or importing reusable `shared/` probes and 9-section `knowledge/` cards.
- Workspaces and exploration store: Isolated candidate CoW checkouts under `workspaces/<id>-<slug>/` (pre-provisioned on `SELECT_DIRECTION` and automatically reclaimed after retirement exports `workspace.patch`), deterministic under-8-KB structured `record.md` summaries preserving full `causal_notes` alongside `artifacts/` under `explorations/<id>-<slug>/`, `explorations/lineage.sqlite3`, and `explorations/frontier_brief.md`.
- Shared team artifacts: `shared/operator_intent.md`, `shared/codebase_hotspots.md` (`< 4 KB` domain-neutral cross-language `Lstart-Lend` symbol map refreshed across baseline `#0`, `--reference` adoption, mature promotions, and Watchdog `mature` demotions), `shared/target_profile.md`, `shared/reference_landmarks.json`, `shared/experiment_runbook.md`, optional `shared/on_mature_promoted.py` post-promotion deliverable hook, and reusable `shared/` capability probes parameterized by workspace.
- Deliverables and reports: Mounted `knowledge/general/` snapshots under `runtime/knowledge/` paired with session-curated 9-section `knowledge/` living-wiki articles maintained by `sidecar-knowledge-live` (`knowledge-1`) as sole writer (async post-`#0` opening pioneer pass, gentle periodic or message-driven wakes, private-draft atomic publishing with two-level hierarchical `index.md` -> `<category>/index.md` indexes and path/link checks, spot-checked asynchronously by `Watchdog`), post-check global deliverables published by `on_mature_promoted`, `report.md`, and SVG/PNG progress charts in `report_assets/`.

## Operating boundaries

- Cold-start overlap and optional scoped `EvaluationLadder`: On multi-slot cold starts without `--reference` (or when `--reference` carries an uncalibrated shell `target_profile.md`), explorers calibrate primary bottlenecks in parallel with `#0` bring-up, and `sidecar-knowledge-live` runs one async post-`#0` pioneer pass before resting at zero tokens until a gentle periodic timer (with newly settled nodes) or a direct teammate/`Watchdog` message wakes it. Standard benchmark commands pass straight through to the 0-token `DeterministicEvalScheduler` with an optional multi-tier `EvaluationLadder` (single canonical rung when full runs are fast so `#0` never runs twice, or progressive micro-probe and scoped proxy rungs such as `invsqrt`, `dqi`, `prefill`, or `fold-0` feeding top-level `canonical` evaluation), sealing `shared/` scripts and reference files with OS read-only bits and SHA-256 digests, bouncing broken builds off-lease in `< 0.1 s`, ordering co-leased waves by resident topology affinity, and settling `experiment_report.json` in `< 5 s`.
- Read-only immutability: Baseline `#0`, published `mature` checkouts, imported `--reference` sessions, and `shared_cache` assets stay unmodified in place without unpacking repository trees into `shared/`; follow-up edits branch a new child node via `parent_exploration_ids`.
- Probe-first branches, stepping stones, and post-compaction `55%` rotation: `SELECT_DIRECTION` stays fast and lightweight so `Explorer` bounds theoretical headroom against `explorations/frontier_brief.md`, `shared/target_profile.md`, `shared/reference_landmarks.json`, and active sibling slots and claims its pre-provisioned isolated CoW checkout immediately without pre-registration probe loops. Whenever `shared/reference_landmarks.json` or sibling lower-bound disproofs expose a local asymptote, explorers pivot to replacing the dominant representation or algorithmic family rather than micro-tuning exhausted local stages. Inside `IMPLEMENT_AND_PROBE`, each branch runs an under-15-second lower-bound, call-chain, or bottleneck probe as Step 1 before heavy multi-file coding (retiring immediately on physical disproof), focuses on one cohesive mechanism rather than bundling safe wins with risky moonshots, and probes both target gain and non-target regression boundaries before queueing benchmarks (honoring explicit `expected_duration_seconds` estimates). Substantive local-probe falsifications retired without shared hardware runs count normally toward `impasse_restudy_streak`, external-reference lag, and Watchdog settled batches while unprobed draft cancellations are ignored; whenever a settled node disproves a knowledge card, explorers message `knowledge/knowledge-1` directly via `send_team_message(scope="member")` for immediate in-place revision or removal. Global condition-adopting `mature` promotions require aligned `canonical` formal measurements, while verified deterministic sub-mechanism wins, scoped-rung or orthogonal wins on older parents, verified bug repairs, reusable tooling, subtractive decoupling, and clean higher-ceiling foundations bank directly into `mature` (or `adopted_conditions=[]` stepping stones) before riskier child branches open. Conversations stay alive across uncompacted turns and after the first compaction (re-anchoring in-window via `_live_heritage.md`) and rotate onto `-2/-3` successor seats via `< 12 KB` single-source briefings (newest-first `handoffs/history.py` with full-generation TOC) only after two auto-compactions rebound to the `55%` context watermark at a clean boundary, while pauses keep healthy background benchmark PIDs intact.
- Live hot-switch support: When managed by `rsi-default` or updated via `<session>/runtime/.workflow-switch`, `TaskDefaultWorkflow` swaps delegated hooks, `prompts/`, `knowledge/`, and quotas live with under-1 ms fault rollback while pinning in-flight nodes to their starting workflow.
