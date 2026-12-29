<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-default`

`TaskDefaultWorkflow` (`--workflow task-default`) is ForeRSI's general-purpose Task-layer workflow for software engineering, tabular modeling, algorithm competitions, systems optimization, and open-ended research. It runs parallel `Explorer` branches in isolated Git worktrees, schedules shared evaluation units through `Experimenter`, verifies promotions in fresh zero-context `Checker` sessions, and breaks drifted turns early with `Watchdog`.

Choose `--workflow task-default` for a direct single-layer run without an outer `rsi-default` supervisor, or omit `--workflow` to let `rsi-default` launch and supervise `task-default` automatically.

## Launch and customization

Launch a direct single-layer task run:

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

Verify contracts and rendered prompts before starting:

```bash
forersi check --workflow task-default --task house-prices-cpu
```

To specialize the loop for a new domain without rebuilding worker pools, subclass `TaskDefaultWorkflow` and override prompt templates (`{% extends "task-default/..." %}`), mounted `knowledge` packages, `extra_prompt_context()`, `extra_role_tools()`, or submission hooks. You can also mount extra packages via `--knowledge` or `Coordinator` `submit_task` and shard `<pkg>` or `<pkg>/<category>` slices per `Explorer` seat via `AgentAllocation.knowledge`. See [Custom Workflows](../../../../../docs/workflows.md) for the full Python SDK guide.

## Inputs and outputs

| Area | Location and contents |
| --- | --- |
| Task and references | `--task` file or Coordinator chat goal (metrics, constraints, budgets, roles), plus optional read-only `--reference` sessions for `#0` adoption, branching, or importing probes and knowledge cards |
| Workspaces and pool | Isolated CoW checkouts under `workspaces/<id>-<slug>/` (reclaimed after retirement exports `workspace.patch`), structured `record.md` under 8 KB alongside raw `artifacts/` in `explorations/<id>-<slug>/`, `explorations/lineage.sqlite3`, and `explorations/frontier_brief.md` |
| Shared artifacts | `shared/operator_intent.md`, `shared/codebase_hotspots.md` (`< 4 KB` cross-language symbol map), `shared/target_profile.md`, `shared/reference_landmarks.json`, `shared/experiment_runbook.md`, optional `shared/on_mature_promoted.py`, and reusable `shared/` probes |
| Knowledge and reports | Read-only `knowledge/general/` snapshots under `runtime/knowledge/`, session-curated nine-section articles under `knowledge/` maintained by `sidecar-knowledge-live`, global deliverables from `on_mature_promoted`, `report.md`, and SVG/PNG charts in `report_assets/` |

## Operating boundaries

### Cold-start overlap and optional evaluation ladders

On multi-slot cold starts without `--reference` (or with an uncalibrated shell `target_profile.md`), explorers calibrate bottlenecks in parallel with `#0` bring-up. `sidecar-knowledge-live` runs one bounded post-`#0` opening scout and horizon-scaled batch curation (`2` to `max(6, explorer_slots)` when `knowledge_curation_interval` is omitted).

Standard benchmark commands pass straight to the 0-token `DeterministicEvalScheduler` with an optional multi-tier `EvaluationLadder`. Fast benchmarks run single-rung canonical evaluation directly so `#0` never runs twice, while expensive benchmarks pair micro-probes and scoped proxy screens (such as `invsqrt`, `dqi`, `prefill`, or `fold-0`) with top-level canonical runs. The scheduler validates contract commands statically against the 18 `FRSI_*` environment variables (including `FRSI_PRIVATE_EVAL_DIR` for blind/unseen holdout traces kept outside Explorer-visible `artifacts/`, exporting all 18 unconditionally into isolated cleanup runs), seals `shared/` scripts and reference or private holdout splits (`runtime/private_eval/splits/`) with OS read-only bits in `shared/` and SHA-256 digests, bounces broken builds off-lease in under 0.1 seconds, orders co-leased waves by resident topology affinity, and settles `experiment_report.json` in under 5 seconds. While evaluations run, idle `Experimenter` seats can concurrently audit host utilization, profile frontiers, answer peer operational mail, and smoke-test upgraded scripts in isolated staging (`runtime/eval_staging/`), acquiring the short write lock only when atomically applying `shared_file_updates` or updating `evaluation_contract`; direct oversight repair directives from `Coordinator` or `Watchdog` drain active waves gently before editing and re-sealing `shared/`.

### Probe-first branches, unified mature promotion, and seat rotation

Baseline `#0`, published `mature` checkouts, `--reference` sessions, and `shared_cache` assets stay read-only in place; follow-up edits branch a new child node via `parent_exploration_ids`.

- Fast scoping, Frontier CAS, and Step-1 falsification: `SELECT_DIRECTION` bounds theoretical headroom quickly and claims a pre-provisioned CoW checkout. Both `submit_exploration_item` and cross-direction `submit_exploration_update` enforce atomic Frontier CAS scoped to overlapping target scopes (with `scope="global"` or omitted targets matching all peers, explicit non-global `scope` isolating disjoint sub-benchmarks, and `condition` including `"default"` scoping single-benchmark edits), bouncing once only when a new peer shares the same normalized `mechanism_family` or shares a parent branch while either omits `mechanism_family`. Across proposals and downstream grounding audits, `external_refs` deduplicate by canonical paper or repository identity and accept read-only host paths explicitly whitelisted in `TaskConstraints.readonly_public_refs` (outside the session, sibling sessions, and launch working directory), while session-scoped `SharedCache` namespaces isolate primary-source coverage audits per session. Inside `IMPLEMENT_AND_PROBE`, each non-merge branch runs an under-15-second lower-bound or bottleneck probe as Step 1 before heavy coding and retires immediately on physical disproof. When `reference_landmarks.json` or lower-bound probes expose a local asymptote, explorers replace the dominant representation instead of micro-tuning exhausted stages.
- Local disproof accounting and unified mature promotion: Hardware-measured settlements drive `impasse_restudy_streak` (excluding zero-hardware local retirements, while consecutive unilateral self-retirements escalate separately via `measure_self_retire_escalation`). Substantive local-probe falsifications still count toward Watchdog stall checks and `sidecar-knowledge-live` batches, while unprobed draft cancellations are ignored. Any settled node disproving a cited knowledge card triggers an immediate asynchronous `sidecar-knowledge-live` repair pass. Published `<session>/knowledge/` cards override same-key mounted `<category>/<slug>.md` cards in `KnowledgeStore` and physically prune superseded copies, companion folders, and index entries from `runtime/knowledge/<pkg>/` (recording `shadowed_cards` in `manifest.json`). Every candidate that clears blind review's hard anti-hack, anti-overfitting, and truthfulness red lines and proves real empirical value promotes uniformly to `mature`, preserving full split measurements and `followup_notes` in `record.md` and `frontier_brief.md` while leaderboard highs track only `mature` nodes' canonical `status="valid"` measurements.
- Compaction and live hot-switch: Conversations stay warm across uncompacted turns and after the first compaction (re-anchoring in-window via `_live_heritage.md`), rotating onto `-2`/`-3` successor seats via `< 12 KB` briefings at a clean boundary once two auto-compactions rebound to 55% context or unconditionally after three or more compactions. Pausing keeps healthy background benchmark PIDs alive and replays interrupted `on_mature_promoted` hooks idempotently after `forersi resume`. Writing to `<session>/runtime/.workflow-switch` materializes immutable inner-owned snapshots under `<session>/runtime/overlay_versions/` (isolating overlay-only skills and knowledge in `.overlay_mounts/`), swapping delegated hooks, `prompts/`, `knowledge/`, and quotas live with under-1 ms rollback on faults while pinning in-flight nodes to their starting overlay.
