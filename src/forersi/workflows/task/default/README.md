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
- Workspaces and exploration store: Isolated candidate Git checkouts under `workspaces/<id>-<slug>/`, deterministic under-3-KB structured `record.md` summaries rendered by `ExplorationPool` alongside `artifacts/` under `explorations/<id>-<slug>/`, `explorations/lineage.sqlite3`, and `explorations/frontier_brief.md`.
- Shared team artifacts: `shared/operator_intent.md`, `shared/codebase_hotspots.md` (`< 4 KB` domain-neutral cross-language `Lstart-Lend` symbol map refreshed across baseline `#0`, `--reference` adoption, mature promotions, and Watchdog `mature` demotions), `shared/target_profile.md`, `shared/reference_landmarks.json`, `shared/experiment_runbook.md`, optional `shared/on_mature_promoted.py` post-promotion deliverable hook, and reusable `shared/` capability probes parameterized by workspace.
- Deliverables and reports: Mounted `knowledge/general/` snapshots under `runtime/knowledge/` paired with session-curated 9-section `knowledge/` articles authored in place by `sidecar-knowledge-live` (`knowledge-1`) on an adaptive `max(6, explorer_slots)` settled-node cadence (plus bounded non-blocking blind-spot scouting, passing deterministic 9-section, link, citation-range, and `< 15 s` `verify_probe.py` pre-checks in-turn before `sidecar-checker` blind verification), post-check global deliverables published by `on_mature_promoted`, `report.md`, and SVG/PNG progress charts in `report_assets/`.

## Operating boundaries

- Cold-start overlap and 0-token eval waves: On multi-slot cold starts without `--reference`, explorers overlap primary literature and repository study with unmodified `#0` bring-up while the experimenter prepares the runbook and measures the baseline. Once the experimenter registers a `DeterministicEvalContract`, ForeRSI seals `shared/` scripts and reference truth files with OS read-only bits and SHA-256 digests. Queued candidate batches run sub-second off-lease pre-checks so broken syntax or builds bounce immediately. Co-leased waves place live-reload and warm-reuse candidates on the resident topology ahead of clustered cold restarts, advancing hardware without gaps while settling each finished node's `experiment_report.json` in the background. The experimenter rests at zero idle tokens until an infrastructure fault, direct teammate request, or frontier funnel shift arises. On tasks without an exclusive resident service where fast screens finish in 60 seconds or less on free units, explorers run `evaluation_mode="screen"` in-process, inspect baseline deltas in the same call, and promote unchanged winners directly to formal evaluation in that turn. Winning candidates still complete full evaluation and cross-family blind review before reaching `mature`.
- Read-only immutability: Baseline `#0`, published `mature` checkouts, imported `--reference` sessions, and `shared_cache` assets stay unmodified in place; follow-up edits branch a new child node via `parent_exploration_ids`.
- Probe-first branches and stepping stones: Before locking in a non-merge direction, `Explorer` runs an under-15-second read-only feasibility check on the parent checkout to confirm target reachability or bottleneck share, skipping numeric pre-probes naturally on cold-start setup or pure architectural decoupling. Each branch focuses on one cohesive falsifiable mechanism rather than bundling unrelated tweaks, and probes both target-regime net gain and non-target regression boundaries before queueing benchmarks. Pre-run Explorer duration predictions remain separate from live lease estimates calibrated per evaluation and launch mode from historical startup and active-evaluation medians, and both `expected_value` targets and duration predictions reconcile against measured outcomes at settlement, blind review, and Watchdog check-ins. Orthogonal sub-module wins verified on older parents, verified bug repairs, reusable evaluation tooling, behavior-preserving subtractive decoupling, and clean higher-ceiling solver foundations promote directly to `mature` with empty `adopted_conditions` at zero extra full-sweep burn, remaining visible alongside reconstructible retired nodes in `starting_anchors` and `explorations/frontier_brief.md` until absorbed into the leading trunk. `Explorer` and `Experimenter` conversation windows combine vendor prefix-cache profiles with session-shared `(idle_gap_seconds, cache_read_ratio)` prefix-hit samples to keep lean warm windows alive across fast rounds or long-retention backends while recycling bloated or expiring pre-wait windows with uncapped 4D handoff archives under `runtime/`, and pauses keep healthy background benchmark PIDs intact until explicit termination or invalidation.
- Live hot-switch support: When managed by `rsi-default` or updated via `<session>/runtime/.workflow-switch`, `TaskDefaultWorkflow` swaps delegated hooks, `prompts/`, `knowledge/`, and quotas live with under-1 ms fault rollback while pinning in-flight nodes to their starting workflow.
