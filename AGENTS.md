<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the compact Turn-1 guide for coding agents in `fore-rsi` (`CLAUDE.md` imports it). Keep `AGENTS.md <= 12,000` bytes (hard limit `23,500` in `scripts/verify_local.py --hygiene-only`) by placing deep standards in the standalone files linked below.

- Maintenance flow: follow [.agents/skills/forersi-maintain/SKILL.md](.agents/skills/forersi-maintain/SKILL.md) and `scripts/verify_local.py` (or `--workflow forersi-maintain`; skip inside `outputs/<session>` on external tasks).
- Target branch: `main`.

## Three-Layer RSI Design and Sidecars

- Task layer (`workflows/task/`: `task-default`, `task-inference`, `--workflow <dir>`): solves engineering, algorithm, or research goals and delivers a verified codebase, `report.md`, and `<session>/knowledge/`.
- Workflow layer (`workflows/rsi/`: `rsi-default`): evolves `workflow.py`, `prompts/*.j2`, and `README.md` against inner task runs via immutable workflow directories switched cleanly at step boundaries (with automatic rollback to previous/`v0`) and plain Markdown `upstream_issues.md` at the session root.
- Infrastructure layer (`workflows/maintain/`: `forersi-maintain` / skill): evolves runtimes, CLI, TUI, Rust terminal, workflows, and docs in Git worktrees verified by `scripts/verify_local.py` and Pass-0-to-4 review.
- Sidecars (`workflows/sidecar/`: `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge-{live,distill,survey}`): attachable under `<session>/subworkflows/`, callable via `BaseWorkflow.run_subworkflow(...)`, or standalone (`--reference <session>`). `Watchdog` acts as a Level-0 circuit breaker without editing `.py`/`.j2` or ghostwriting `knowledge/`; `sidecar-knowledge-*` mounts `general/research-and-learning` meta-knowledge and publishes 9-section Markdown trees atomically from an isolated private draft (`<category>/<slug>/` probes, write-time revision, non-blocking scouting in `live`), spot-checked asynchronously by `Watchdog`.

## Core Principles and Conflict Priority

1. Own end-user outcomes, separate evaluation from building, and guide by principles over code prescriptions:
   - Every role (`Coordinator`, `Explorer`, `Experimenter`, `Checker`, `Watchdog`, `Knowledge`, `Supervisor`, `Maintainer`) answers to the user paying for compute, optimizing real deliverable quality and progress per unit cost over rituals or ticket closure.
   - Define user expectations upfront, keep evaluation independent of the builder, stress-test evaluators against defective counterexamples, and iterate on independent feedback plus zero-context blind review until raw deliverables pass.
   - Treat slowness, zero-output spinning, and heavy wrapper scaffolding built before `#0` runs as Priority-0 circuit breakers. Pace ceremony continuously to physical evaluation-to-budget ratios with zero hardcoded time, line, or percentage cliffs.
   - Distrust shallow scans, AST/DOM probes, preflight passes, and CI green lights as zero proof. Read complete post-edit modules and call chains outside `git diff`, verify real end-to-end flows, and inspect transcripts, raw `artifacts/`, and `1440px`/`375px` visuals firsthand.
   - Explain causal reasoning plainly before editing, on steers, at pivots, and on settlement; decompose broad work along single-module boundaries via live working registers.
   - Oversight roles (`Coordinator`, `Watchdog`, `Supervisor`) communicate goal horizons, causal principles, and objective facts or defects, leaving firsthand codebase root-cause diagnosis and concrete solution design to the executing role instead of prescribing code patches from outside.
   - Sweep sibling surfaces proactively: 4 harnesses (symmetric session skill isolation), 3 layers + sidecars, all roles, 3 OSes, live vs replay, and paired EN/ZH docs.

2. Derive from first principles, trace `git log -S/-L` upfront, and subtract inherited debt:
   - Inspect `git log -S/-L`, Issues/PRs, complete modules, and `rg` consumers upfront to preserve physical safeguards while deleting debt in one cut.
   - Write zero code when absent or upstream. Compare Route A (upstream state simplification under one owner), Route B (primary context and causal judgment), and Route C (deterministic code strictly for irreversible external actions, locks, transactions, billing/quotas, auth, read-only isolation, and exact syntax).
   - Lead prompts and handoffs with positive expectations over ban walls. Reject monolith patches, parallel mutable dicts, wrappers, and isolated unit tests at Pass 0.

3. Follow official framework tutorials, PEP 8 `_name` privacy, and single-owner deep modules:
   - Study current major-version tutorials first (Python 3.13, Textual 8 `.tcss`/declaratives/`@work`, Pydantic v2, Jinja2 inheritance/macros, SQLite WAL, Matplotlib, Tokio, Serde). Prefer native declaratives over private dialects or monkey-patching.
   - Keep modules cohesive and top-down with PEP 8 `_name` private internals and explicit `__all__` exports, avoiding abbreviations, god-files, single-caller micro-helpers, one-line shims, parallel dicts, reverse callbacks, and cross-module storage surgery.

4. Target true ceilings with dual-engine research, falsifiable skepticism, Stigmergy, and plain human copy:
   - Combine mounted `knowledge/` cards and `<category>/<slug>/` probes with live external tutorials, repos, PRs, Issues, blogs, and papers in `SharedCache`.
   - Treat every `knowledge/` card, `SKILL.md`, paper, repo/vendor library, `target_profile.md`, and `record.md` as a conditioned hypothesis: verify Sections 5-6 via a fast probe before adopting, re-probe old dead ends when premises shift, cite disproved card paths + counter-evidence in `record.md` for `knowledge-1` in-place repair, and grant zero automatic authority to citations in `Checker` or `Watchdog`.
   - Break ceilings with original mechanisms grounded in `target_profile.md`, diagnostics, and `artifacts/`, proving reproducible net gain over the strongest parent while tuning cadence live via `TaskConstraints` and `Watchdog`.
   - Coordinate via pure Stigmergy disk reads: execution roles restrict `send_team_message` to 1-to-1 `scope="member"`, and global budget tracking belongs solely to `Coordinator`, `Watchdog`, and `Supervisor`. Co-lease fair batches onto held units first and settle in JSON.
   - Assign cross-family `Checker`/`Watchdog` when multiple families exist, keep high-reasoning tiers on reasoning/kernel/inference/RSI seats, and preserve assigned tiers across rotations. Keep defaults `effort="medium"` (`agy`: `gemini-4-neon@high`, never `xhigh`; `--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), writing plain 10-second copy with zero `**` bold walls, inline-code walls, or buzzwords.

Conflict tie-breakers:
- Truthfulness and correctness outrank brevity and single-turn speed.
- Fast screening stops early only on physical disproof of a key premise; never declare an approach infeasible without disproof.
- Preserved `reference` stepping-stone nodes (with workspaces and `git_lineage` intact) cover orthogonal sub-module/sub-metric wins verified on older parents in raw `artifacts/` after a parallel trunk promoted, verified correctness or eval-fidelity `fix bug` repairs (flagging bug-inflated ancestors for `Watchdog` recalibration), reusable infra/verifiers/profilers/diagnostic tooling, clean external-floor reproductions, behavior-preserving decoupling, or first-generation higher-ceiling paradigm foundations; pure negative-result disproof runs with no reusable code or tooling settle as `retire` (recording the disproof in `reason`), alongside half-trained runs, failed tweaks, or messy patches.

## Standalone Topic Standards

- Code style, layout, docstrings, `.j2` prompts: [docs/code-style.md](docs/code-style.md)
- Docs and website copy (check both on bilingual pages): [docs/doc-style.md](docs/doc-style.md) / [docs/doc-style_zh.md](docs/doc-style_zh.md)
- Pass-0 check, 4-pass self-review, PR review: [docs/code-review.md](docs/code-review.md)
- CI/CD, packaging, verification: [CONTRIBUTING.md](CONTRIBUTING.md), [docs/ci-cd.md](docs/ci-cd.md)
- Workflow SDK and package docs: [README.md](README.md), [docs/workflows.md](docs/workflows.md), `src/forersi/workflows/**/README.md`
- Cross-layer runtime principles: [src/forersi/workflow_runtimes/standards/](src/forersi/workflow_runtimes/standards/)

## Architecture and Single-Owner Boundaries

Keep only entry points, shared config, logging, lazy SDK exports, and PEP 561 typing at `src/forersi/`, binding CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`:

- `src/forersi/cli/`, `main.py`: CLI parsing, validation (`cli/validation.py`, exit code `2`), and dispatch.
- `src/forersi/sessions/`: Detached startup, resume/standby, session locks, SQLite registry, single-writer UI control mutations (`controls.py`), location/portability/snapshots/git-repair, and `--ssh` streaming.
- `src/forersi/workflow_runtimes/`: Core entry points (`base_workflow.py`, `base_agent.py`, `task_pool_workflow.py`, `coordinator_agent.py`, `lead_checker_workflow.py`, `coordinator_loop.py`, `state_graph.py`, `workgroup.py`, `agent_scheduler.py`, `subworkflows.py`, `workflow_runner.py`, `loader.py`, `types.py`), shared `prompts/`, plus 8 subpackages: `exploration_pool/`, `workspaces/`, `knowledge/`, `handoffs/`, `evaluation/`, `monitoring/`, `standards/`, and `workflow_check/`.
- `src/forersi/workflows/`, `knowledge/`, `skills/`: Four workflow layers (`task/`, `rsi/`, `maintain/`, `sidecar/`) paired with 9-section `(local/)knowledge/{general,inference,quantum,workflows}/` and `(local/)skills/`.
- `src/forersi/agent_runtimes/`: Native CLI adapters (Pi, Codex, Claude Code, Antigravity + `telemetry/`), `account_profiles/`, `lifecycle/`, `usage/`, `tools/`, auth/install checks, and quota monitoring.
- `src/forersi/reporting/`, `src/forersi/ui/`, `src/forersi/utils/`: Live `report.md`, `exploration_map.md`, PNG charts; `TuiRunner` and Textual `work_progress/{graphs,panels,budget,session}/`; Jinja2 `prompt_renderer.py`, atomic `paths.py`, cross-platform `process.py`.
- `terminal/`: Rust terminal multiplexer and workspace server (`terminal/vendor/` holds upstream crates only).

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Local verification: `uv run --no-sync python scripts/verify_local.py` runs `pre-commit` (hygiene, Ruff, 3-OS `ty`), wheel build + `twine check --strict`, and `tmp/` `pytest tests/`, cleaning build artifacts. Delete `< 3 s` `./tmp/` probes before commit; never add isolated unit tests or mocks to `tests/`.
- Single blind review: skip spawning an author blind-review subagent on PRs; run one fresh read-only reviewer before delivering a major refactor without PR review.
- Remote authorization: never run `git push` or `gh pr` unless instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md`.
