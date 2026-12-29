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
- Sidecars (`workflows/sidecar/`: `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge-{live,distill,survey}`): attach in `<session>/subworkflows/`, via `BaseWorkflow.run_subworkflow(...)`, or standalone (`--reference <session>`). `Watchdog` is a Level-0 circuit breaker that never edits `.py`/`.j2` or ghostwrites `shared/`/`knowledge/`; `sidecar-knowledge-*` mounts `general/research-and-learning`, stages 9-section Markdown privately (`staging_knowledge/` + `FORERSI_PROBE_PYTHON`), and publishes atomically via `sidecar-checker` with `<category>/<slug>.md` shadowing.

## Core Principles and Conflict Priority

1. Own end-user outcomes, weigh risk against upside symmetrically, and work macro-to-micro:
   - Every role (`Coordinator`, `Explorer`, `Experimenter`, `Checker`, `Watchdog`, `Knowledge`, `Supervisor`, `Maintainer`) answers to the user paying for compute, optimizing quality and progress per unit cost over rituals or ticket closure.
   - Break risk-averse inertia: mediocre stagnation, wasted compute, and missed breakthroughs fail the user like explicit errors. Outside irreversible red lines, crash/data/security/billing invariants, and truthfulness, weigh downside risk symmetrically against upside payoff and idle waiting cost; delete zero-value wrappers/layers to zero lines instead of keeping thin shims.
   - Design and review macro-to-micro: verify existence necessity and architecture/narrative first, natural human copy second, and full-viewport visual/system style third; polish minor details only after those pillars hold.
   - Distrust self-authored rules, `0 fail / PASS` scripts, AST/DOM probes, preflight passes, and CI green lights as zero proof of quality. Run syntax, lint, build, and test checks silently as zero-score prerequisites (fix failures quietly; omit pass counts or CI-green badges) and verify firsthand across full modules, call chains, transcripts, raw `artifacts/`, and `1440px`/`375px` visuals.
   - Treat slowness, zero-output spinning, and heavy pre-`#0` wrappers as Priority-0 circuit breakers, scaling ceremony continuously to physical eval-to-budget ratios with zero hardcoded time, line, or percentage cliffs.
   - Re-read on-disk principles periodically across turns, at stage transitions, and after compaction (never hard-stuffing full prose via scripts), explaining user intent and causal reasoning plainly in visible replies before editing, on steers, at pivots, and on settlement.
   - Oversight roles (`Coordinator`, `Watchdog`, `Supervisor`) communicate goal horizons, causal principles, and objective defects, leaving root-cause diagnosis and code design to executing roles.
   - Reconcile every evolution or code reduction against the prior strongest version across stability, knowledge compounding, and real output so nothing regresses; sweep sibling surfaces across 4 harnesses (symmetric session skill isolation), 3 layers + sidecars, all roles, 3 OSes, live vs replay, and paired EN/ZH docs.

2. Derive from first principles, trace `git log -S/-L` upfront, and subtract inherited debt:
   - Inspect `git log -S/-L`, Issues/PRs, full modules, and `rg` consumers upfront to keep physical safeguards while deleting dead wrappers and debt to zero lines in one cut.
   - Write zero code when absent or upstream. Prefer Route A (single-owner upstream state simplification) over Route B (primary context and causal judgment), reserving Route C (deterministic code) for irreversible external actions, locks, transactions, billing/quotas, auth, read-only isolation, and exact syntax.
   - Apply minimal admission to Agent Skills (study official tutorials first, prefer minimal edits to proven upstream skills, author new skills only when existing skills, `knowledge/` cards, or native tools fail to cover a recurring need). Lead prompts with positive expectations over ban walls, rejecting monolith patches, parallel mutable dicts, wrappers, and isolated unit tests at Pass 0.

3. Follow official framework tutorials, PEP 8 `_name` privacy, and single-owner deep modules:
   - Study current official tutorials (Python 3.13, Textual 8 `.tcss`/declaratives/`@work`, Pydantic v2, Jinja2 inheritance/macros, SQLite WAL, Matplotlib, Tokio, Serde), preferring native declaratives over private dialects or monkey-patching.
   - Keep modules cohesive and top-down with PEP 8 `_name` private internals and explicit `__all__` exports, avoiding abbreviations, god-files, single-caller micro-helpers, one-line shims, parallel dicts, reverse callbacks, and cross-module storage surgery.

4. Target true ceilings with dual-engine research, falsifiable skepticism, Stigmergy, and plain human copy:
   - Pair mounted `knowledge/` cards and `<category>/<slug>/` probes with live external tutorials, repos, PRs, Issues, blogs, and papers in `SharedCache`.
   - Treat every `knowledge/` card, `SKILL.md`, paper, repo/vendor library, `target_profile.md`, and `record.md` as a conditioned hypothesis: verify Sections 5-6 via a fast probe before adopting, re-probe old dead ends when premises shift, cite disproved paths + counter-evidence in `record.md` for `knowledge-1` repair, and grant zero automatic authority to citations in `Checker` or `Watchdog`.
   - Attack high-ceiling original mechanisms grounded in `target_profile.md`, diagnostics, and `artifacts/` rather than hiding in safe micro-tweaks or giving up early without physical disproof, proving reproducible net gain over the strongest parent while tuning cadence live via `TaskConstraints` and `Watchdog`.
   - Coordinate via pure Stigmergy disk reads: execution roles limit `send_team_message` to 1-to-1 `scope="member"`, and only `Coordinator`, `Watchdog`, and `Supervisor` track global budget. Co-lease fair batches onto held units first and settle in JSON.
   - Assign cross-family `Checker`/`Watchdog` when multiple families exist, keep high-reasoning tiers on reasoning/kernel/inference/RSI seats, and preserve assigned tiers across rotations. Keep defaults `effort="medium"` (`agy`: probed `@high` when supported, never `xhigh`; `--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), writing plain 10-second copy with zero `**` bold walls, inline-code walls, or buzzwords.

Conflict tie-breakers:
- Truthfulness, parity, and safety outrank brevity and single-turn speed.
- Fast screening stops early only on concrete physical disproof of a load-bearing premise; never use stop-loss rhetoric to abandon a high-ceiling direction without disproof.
- Blind review blocks real traps firmly while letting verified high-upside breakthroughs with minor non-blocking flaws promote with follow-up notes.
- Stepping-stone acceptance (`adopted_conditions=[]`) covers orthogonal sub-module/sub-metric wins on older parents verified in raw `artifacts/` after a sibling trunk promoted, verified `fix bug` repairs (flagging bug-inflated ancestors for `Watchdog` recalibration), reusable infra, clean external-floor reproductions, behavior-preserving decoupling, first-generation higher-ceiling paradigm foundations, or shifted-condition relative wins, never half-trained runs, failed tweaks, or messy patches.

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
- `src/forersi/sessions/`: Detached startup, resume/standby, locks, SQLite registry, location/portability/snapshots/git-repair, and `--ssh` streaming.
- `src/forersi/workflow_runtimes/`: Public SDK root (`__init__.py`, `base_workflow.py`, `base_agent.py`, `state_graph.py`, `workgroup.py`, `types.py`), shared `prompts/`, plus 9 subpackages: `runtime/` (runner, loader, subworkflows, scheduler, settlement), `exploration_pool/` (pool, `coordinator_loop`, `operator_intent`, `task_submission`, `report_publisher`, lead/checker failover), `workspaces/`, `knowledge/`, `handoffs/` (`turn_anchoring`, `turn_recovery`, briefings, registers), `evaluation/`, `monitoring/` (`usage_ledger`, `telemetry_snapshot`, `frontier_ledger`, `status_header`, `team_queueing`), `standards/`, and `workflow_check/`.
- `src/forersi/workflows/`, `knowledge/`, `skills/`: Four layers (`task/`, `rsi/`, `maintain/`, `sidecar/`; `task/default/` keeps relative imports across role, `overlay.py`, driver, and scheduler modules for `.workflow-switch`) with `(local/)knowledge/{general,inference,quantum,workflows}/` and `(local/)skills/`.
- `src/forersi/agent_runtimes/`: Native CLI adapters (Pi, Codex, Claude Code, Antigravity + `telemetry/`), `pane_state`, `ephemeral`, `account_profiles/` (with `active_occupancy.json`), `lifecycle/`, `usage/`, `tools/`, auth/install, and quota monitoring.
- `src/forersi/reporting/`, `src/forersi/ui/`, `src/forersi/utils/`: `report.md`, `frontier_brief.md`, `chart_worker.py`; `TuiRunner` and `work_progress/{graphs,panels,budget,session}/`; `prompt_renderer.py`, `paths.py`, `process.py`.
- `terminal/`: Rust terminal multiplexer and workspace server (`protocol/wire/`, `ui/panes/`; `terminal/vendor/` holds upstream crates only).

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Verification: `uv run --no-sync python scripts/verify_local.py` runs `pre-commit` (hygiene, Ruff, 3-OS `ty`), wheel + `twine check --strict`, and `tmp/` `pytest tests/`, cleaning build dirs. Delete `< 3 s` `./tmp/` probes before commit; never add isolated unit tests or mocks to `tests/`.
- Blind review: skip an author blind-review subagent on PRs; run one fresh read-only reviewer before delivering a major refactor without PR review.
- Remote actions: never run `git push` or `gh pr` unless instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md`.
