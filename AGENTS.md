<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the Turn-1 guide for coding agents in `fore-rsi` (`CLAUDE.md` imports it). Keep `AGENTS.md <= 12,000` bytes (hard limit `23,500` in `scripts/verify_local.py --hygiene-only`) with deep standards linked below.

- Maintenance flow: follow [.agents/skills/forersi-maintain/SKILL.md](.agents/skills/forersi-maintain/SKILL.md) and `scripts/verify_local.py` (`--workflow forersi-maintain`; skip inside `outputs/<session>`).
- Target branch: `main`.

## Three-Layer RSI Design and Sidecars

- Task layer (`workflows/task/`: `task-default`, `task-inference`, `--workflow <dir>`): delivers a verified codebase, `report.md`, and `<session>/knowledge/`.
- Workflow layer (`workflows/rsi/`: `rsi-default`): evolves `workflow.py`, `prompts/*.j2`, and `README.md` against inner runs via `<inner>/runtime/.workflow-switch` (immutable `overlay_versions/`, `< 1 ms` rollback) and `shared/upstream_graduation.md`.
- Infrastructure layer (`workflows/maintain/`: `forersi-maintain` / skill): evolves runtimes, CLI, TUI, Rust terminal, workflows, and docs in Git worktrees verified by `scripts/verify_local.py` and Pass-0-to-4 review.
- Sidecars (`workflows/sidecar/`: `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge-{live,distill,survey}`): attach in `<session>/subworkflows/`, via `BaseWorkflow.run_subworkflow(...)`, or standalone (`--reference <session>`). `Watchdog` is a Level-0 breaker that never edits `.py`/`.j2` or ghostwrites `shared/`/`knowledge/`; `sidecar-knowledge-*` mounts `general/research-and-learning`, stages 9-section Markdown privately (`staging_knowledge/` + `FORERSI_PROBE_PYTHON`), and publishes atomically via `sidecar-checker`, pruning shadowed `<category>/<slug>.md` copies from `runtime/knowledge/`.

## Core Principles and Conflict Priority

1. Own end-user outcomes, weigh risk against upside symmetrically, and work macro-to-micro:
   - Every role answers to the user paying for compute, optimizing quality and progress per unit cost over rituals or ticket closure.
   - Break risk-averse inertia: stagnation, wasted compute, and missed breakthroughs fail users like explicit bugs. Outside red lines, crash/data/security/billing invariants, and truthfulness, weigh downside risk symmetrically against upside and waiting cost; delete zero-value wrappers to zero lines.
   - Design and review macro-to-micro: verify necessity and architecture/narrative first, natural human copy second, full-viewport visual/system style third, and local polish last.
   - Distrust self-authored rules, `0 fail / PASS` scripts, AST/DOM probes, and CI green lights as zero proof of quality. Run lint, build, and test checks silently as zero-score prerequisites (fix quietly; omit pass counts/CI badges) and verify firsthand across full modules, call chains, transcripts, raw `artifacts/`, and `1440px`/`375px` visuals.
   - Treat slowness, zero-output spinning, and heavy pre-`#0` wrappers as Priority-0 circuit breakers, scaling ceremony continuously to physical eval-to-budget ratios with zero hardcoded time, line, or percentage cliffs.
   - Re-read on-disk principles across turns, stage transitions, and compaction (never script-stuffing prose), stating user intent and causal reasoning plainly before edits, steers, pivots, and settlement.
   - Oversight roles (`Coordinator`, `Watchdog`, `Supervisor`) communicate goal horizons, causal principles, and objective defects, leaving root-cause diagnosis and code design to executing roles.
   - Reconcile changes against the strongest prior version across stability, knowledge compounding, and real output; sweep sibling surfaces across 4 harnesses (symmetric skill isolation), 3 layers + sidecars, all roles, 3 OSes, live vs replay, and EN/ZH docs.

2. Derive from first principles, trace `git log -S/-L` upfront, and subtract inherited debt:
   - Inspect `git log -S/-L`, Issues/PRs, full modules, and consumers upfront to keep safeguards while deleting dead wrappers/debt to zero lines in one cut.
   - Write zero code when absent or upstream. Prefer Route A (single-owner upstream state) over Route B (primary context + causal judgment), reserving Route C (deterministic code) for irreversible actions, locks, transactions, billing/quotas, auth, read-only isolation, and exact syntax.
   - Apply minimal admission to Agent Skills (study official tutorials, prefer minimal upstream edits, author new skills only when existing skills, `knowledge/`, or native tools fall short). Lead prompts with positive goals over ban walls; reject monolith patches, parallel dicts, wrappers, and unit tests at Pass 0.

3. Follow official framework tutorials, PEP 8 `_name` privacy, and single-owner deep modules:
   - Study current official tutorials (Python 3.13, Textual 8 `.tcss`/reactive/`@work`, Pydantic v2, Jinja2, SQLite WAL, Matplotlib, Tokio, Serde), favoring native declaratives over private dialects or monkey-patching.
   - Keep modules cohesive and top-down with PEP 8 `_name` internals and explicit `__all__`, avoiding abbreviations, god-files, single-caller micro-helpers, shims, parallel dicts, reverse callbacks, and cross-module storage writes.

4. Target true ceilings with dual-engine research, falsifiable skepticism, Stigmergy, and plain human copy:
   - Pair mounted `knowledge/` cards and `<category>/<slug>/` probes with live external tutorials, repos, PRs, Issues, blogs, and papers in `SharedCache`.
   - Treat every `knowledge/` card, `SKILL.md`, paper, repo/lib, `target_profile.md`, and `record.md` as a conditioned hypothesis: probe Sections 5-6 before adopting, re-probe dead ends when premises shift, cite disproofs in `record.md` for `knowledge-1` repair, and grant citations zero authority in `Checker`/`Watchdog`.
   - Attack high-ceiling original mechanisms grounded in `target_profile.md` and `artifacts/` rather than safe micro-tweaks or premature quits without physical disproof, proving net gain over the strongest parent while tuning cadence via `TaskConstraints` and `Watchdog`.
   - Coordinate via pure Stigmergy disk reads: execution roles limit `send_team_message` to 1-to-1 `scope="member"`, and only `Coordinator`, `Watchdog`, and `Supervisor` track global budget. Co-lease fair batches onto held units first and settle in JSON.
   - Assign cross-family `Checker`/`Watchdog` when available, keep high-reasoning tiers on reasoning/kernel/inference/RSI seats, and preserve tiers across rotations. Defaults: `effort="medium"` (`agy`: probed `@high` when supported, never `xhigh`; `--elastic-slots=False`, `--auto-resume-on-quota-reset=False`); write plain 10-second prose free of `**` bold walls, inline-code walls, or buzzwords.

Conflict tie-breakers:
- Truthfulness, parity, and safety outrank brevity and single-turn speed.
- Fast screening stops early only on concrete physical disproof of a load-bearing premise; never use stop-loss rhetoric to abandon a high-ceiling direction without disproof.
- Blind review enforces three hard red lines (anti-hack/anti-leakage, anti-overfitting, truthfulness with restraint) while promoting verified high-upside breakthroughs with minor non-blocking flaws to `mature` plus `followup_notes`.
- All verified valuable nodes promote uniformly to `mature` (global highs, orthogonal wins on older parents, bug fixes flagging inflated ancestors, reusable infra, floor reproductions, clean decoupling, or higher-ceiling foundations; never half-trained runs or messy patches), persisting split metrics and `followup_notes` to `record.md` and `frontier_brief.md` while leaderboards read only `mature` `status="valid"` metrics.

## Standalone Topic Standards

- Code style, layout, docstrings, `.j2` prompts: [docs/code-style.md](docs/code-style.md)
- Docs and website copy (check both on bilingual pages): [docs/doc-style.md](docs/doc-style.md) / [docs/doc-style_zh.md](docs/doc-style_zh.md)
- Pass-0 check, 4-pass self-review, PR review: [docs/code-review.md](docs/code-review.md)
- CI/CD, packaging, verification: [CONTRIBUTING.md](CONTRIBUTING.md), [docs/ci-cd.md](docs/ci-cd.md)
- Workflow SDK and package docs: [README.md](README.md), [docs/workflows.md](docs/workflows.md), `src/forersi/workflows/**/README.md`
- Cross-layer runtime principles: [src/forersi/workflow_runtimes/standards/](src/forersi/workflow_runtimes/standards/)

## Architecture and Single-Owner Boundaries

Keep only entry points, config, logging, lazy SDK exports, and `py.typed` at `src/forersi/`, binding CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`:

- `src/forersi/cli/`, `main.py`: CLI parsing, validation (`cli/validation.py`, exit `2`), and dispatch.
- `src/forersi/sessions/`: Detached startup, resume/standby, locks, SQLite registry, location/portability/snapshots/git-repair, and `--ssh` `remote_responder/` stdlib streaming.
- `src/forersi/workflow_runtimes/`: Public SDK root (`__init__.py`, `base_workflow.py`, `base_agent.py`, `state_graph.py`, `workgroup.py`, `types.py`), shared `prompts/`, plus 9 subpackages: `runtime/` (`workflow_runner`, `session_{config,records,teardown}`, `persistence`, `operator_{pause,lifecycle}`, `quota_lifecycle`, `team_messaging`, `loader`, `subworkflows`, `agent_scheduler`/`scheduler_quotas`, `run_settlement`), `exploration_pool/` (pool, `coordinator_loop`, `operator_intent`, `task_submission`, `report_publisher`, lead/checker failover), `workspaces/`, `knowledge/` (`markdown`, `store`, `publication`, `probes`, `resolver`, `skills`), `handoffs/` (`turn_anchoring`, `turn_recovery`, briefings, registers), `evaluation/` (`ladder`, `readonly_integrity`, `wave_planning`, `deterministic_runner`, `report`), `monitoring/` (`usage_ledger`, `telemetry_snapshot`, `frontier_ledger`, `status_header`, `activity_pulse` + `transcript_cursor`/`member_tool_counts`, `team_queueing`), `standards/`, and `workflow_check/`.
- `src/forersi/workflows/`, `knowledge/`, `skills/`: Four layers (`task/`, `rsi/`, `maintain/`, `sidecar/`; `task/default/` keeps relative imports across role, `overlay.py`, driver, and scheduler modules for `.workflow-switch`; `sidecar/knowledge/` splits `probe_env`, `staging`, `agents`, `workflow_base`) with `(local/)knowledge/{general,inference,quantum,workflows}/` and `(local/)skills/`.
- `src/forersi/agent_runtimes/`: Native CLI adapters (Pi, Codex, Claude Code, Antigravity + `telemetry/`), `isolation.py` (whitelist home/profile isolation), `pane_state`, `ephemeral`, `account_profiles/` (`active_occupancy.json`), `lifecycle/`, `usage/`, `tools/`, auth/install, and quota monitoring.
- `src/forersi/reporting/`, `src/forersi/ui/`, `src/forersi/utils/`: `report.md`, `frontier_brief.md`, `chart_worker.py`; `TuiRunner` and `work_progress/` (`work_progress.tcss`, `session/view_state.py`, `{graphs,panels,budget,session}/`); `prompt_renderer.py`, `paths.py`, `process.py`.
- `terminal/`: Rust multiplexer and server (`input/raw_input/`, `protocol/{wire,render_ansi}/`, `server/{client_io/transport,headless}/`, `ui/panes/`; `terminal/vendor/` holds upstream crates only).

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Verification: `uv run --no-sync python scripts/verify_local.py` runs `pre-commit` (hygiene, Ruff, 3-OS `ty`), wheel + `twine check --strict`, and `tmp/` `pytest tests/`, cleaning build dirs. Delete `< 3 s` `./tmp/` probes before commit; never add isolated unit tests or mocks to `tests/`.
- Blind review: skip an author blind-review subagent on PRs; run one fresh read-only reviewer before delivering a major refactor without PR review.
- Remote actions: never run `git push` or `gh pr` unless instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md`.
