<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the compact Turn-1 guide for coding agents working directly on ForeRSI (`CLAUDE.md` imports it directly). Keep `AGENTS.md` lean (`<= 12,000` bytes; hard limit `23,500` bytes checked by `scripts/verify_local.py --hygiene-only`) by placing deep topic standards in standalone files linked below.

- Default maintenance flow: Coding agents inside `fore-rsi` follow the 3-step workflow and `scripts/verify_local.py` checks via [.agents/skills/forersi-maintain/SKILL.md](.agents/skills/forersi-maintain/SKILL.md) or `forersi run --workflow forersi-maintain` (skip only inside `outputs/<session>` on an external task).
- Target branch: Active development targets `main`.

## Three-Layer RSI Design and General-Purpose Sidecars

ForeRSI separates improvement across three vertical layers and cross-cutting `sidecar-*` subworkflows:

- Task layer (`workflows/task/`: `--workflow task-default`, `task-inference`, or `--workflow <dir>`): Solves engineering, algorithm, or research goals and delivers a verified codebase, `report.md`, and session `knowledge_base/`.
- Workflow layer (`workflows/rsi/`: `--workflow rsi-default`): Evolves a workflow package (`workflow.py`, `prompts/*.j2`, `knowledge_base/`, `README.md`) against real task runs via `<inner>/runtime/.workflow-switch` (`runtime/workflow_archive/` `<1ms` fault rollback) and `shared/upstream_graduation.md`.
- Infrastructure layer (`workflows/maintain/`: `.agents/skills/forersi-maintain/SKILL.md` or `--workflow forersi-maintain`): Evolves ForeRSI runtimes, CLI, TUI, Rust terminal, built-in workflows/knowledge, and docs in isolated Git worktrees verified by `scripts/verify_local.py` and Pass-0-to-4 review.
- Sidecars (`workflows/sidecar/`: `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`): Attachable under `<session>/subworkflows/`, callable via `BaseWorkflow.run_subworkflow(...)`, or standalone (`--reference <session>`, optional on `sidecar-knowledge`). `Watchdog` acts as a Level-0 circuit breaker (kicking/respawning, mid-turn steering, invalidating measurements, or demoting flawed `mature` nodes) without editing workflow `.py`/`.j2` source or ghostwriting `shared/` / `knowledge_base/`; `rsi-default` evolves reusable workflow code and prompts.

## Core Principles and Conflict Priority

1. Care for the project as an owner answering solely to the real end user, generalize patterns proactively across sibling surfaces, and optimize long-term simplicity: every role (`Coordinator`, `Explorer`, `Experimenter`, `Checker`, `Watchdog`, `Supervisor`, `Maintainer`) serves the user paying for compute and relying on the product, optimizing deliverable quality, progress per unit cost, and net simplicity rather than surface ticket closure or checklist box-ticking. Polish code and bilingual docs together so pages read in 10 seconds with runnable commands. Reject passive whack-a-mole patching: whenever a single-point bug, bottleneck, winning mechanism, or disproof surfaces, abstract the problem class and sweep sibling surfaces across maintenance (cutting redundant narrow tools/round-trips, covering 4 harnesses, 3 workflow layers + sidecars, all roles, 3 OSes, live/replay views, `1440px`/`375px` originals, and EN/ZH docs), runtime ops (gateway queue balance, single-supervisor budget hygiene, CoW disk watermarks, and role-targeted reminders after hot-switches), and task exploration (extending wins across all isomorphic sublayers/stages and concurrency tiers, and generalizing disproofs across shared-premise variants). Inspect primary evidence (`git log -S/-L`, Issues/PRs, full modules, transcripts, `lineage.sqlite3`, and `artifacts/`) plus firsthand API probes rather than summaries or stale comments, passing file paths instead of excerpts.
2. Derive from first principles, guide with positive expectations, and subtract inherited debt while cherishing hard-won invariants: verify problem existence and causal layer first (zero added code when non-existent or upstream), assign state to one natural owner, and compare Route A (upstream state/ownership simplification so wrappers vanish), Route B (causal agent judgment over primary context), and Route C (deterministic code strictly at irreversible external actions, locks, persistence, billing/quotas, auth, read-only isolation, and exact syntax, stating the protected invariant). Lead requirements, prompts, and handoffs with positive expectations (whose problem is solved, what victory looks like, which shortcuts fake compliance, and budget pacing) instead of negative ban walls. Inspect the subsystem as a whole: reject at Pass 0 patches stacked onto bloated modules, parallel state dicts, or hand-rolled glue solved natively by the framework, and retroactively clean up historical one-sided special cases, missing symmetric surfaces, parallel wrappers, or isolated unit tests in a net subtraction while checking `git log -S/-L` so hard-won safeguards stay intact.
3. Study official framework tutorials first, follow PEP 8 `_name` private naming, and keep single-owner deep modules: study the current major version's official tutorial and ecosystem idioms (Python 3.13, Textual 8 `.tcss`/declaratives/`@work`, Pydantic v2, Jinja2 inheritance/macros, SQLite WAL, Matplotlib, Tokio, Serde, or domain stacks) before writing, refactoring, or reviewing code, preferring native declarative mechanisms over private dialects or monkey-patching private methods. Keep modules cohesive and top-down without cryptic abbreviations, god-files, shallow single-caller micro-helpers, 1-line forwarding wrappers, parallel mutable dicts, reverse host callbacks, or cross-module storage surgery, using PEP 8 `_name` for genuinely module-private helpers, constants, and internal state attributes so public `__all__` SDK exports stay distinct.
4. Target true ceilings with full-channel native research + original invention, pipelined evaluation, pure Stigmergy, firsthand visual inspection, and plain human copy: reuse 100% of native harness search and `bash`/`git`/`curl`/`gh`/file permissions (zero hand-rolled search wrappers) across tutorials/manuals, GitHub repos/PRs/Issues, engineer blogs/forums, and papers (`30+` leads screened, `12-20+` full texts/repos in `SharedCache`), then break ceilings via original mechanisms grounded in `shared/findings.json` and `artifacts/`, stating quantitative expected gains and ceilings upfront in candidate `description` and `expected_value`. Coordinate via pure Stigmergy disk reads with zero routine worker chat (`send_team_message` on execution roles allows only 1-to-1 `scope="member"`, and budget tracking belongs solely to `Coordinator`/`Watchdog`/`Supervisor`), batch-lease 2-5 evaluations per `Experimenter` with instant single-node `bounce`, `<5s` JSON settlement, and `CHECK_EXPERIMENTS` same-turn re-claim while `Watchdog` guards queue backlogs and seat rotations preserve model tiers. Keep continuous working conversations vs zero-context blind `Checker` reviews, inspect real `1440px`/`375px` images firsthand whenever visuals change, default role `effort="medium"` with opt-in quota switches (`--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), and write plain human copy readable in 10 seconds with zero `**` bold, zero inline-code capsule lists, and zero insider buzzwords.

Conflict tie-breakers:
- Truthfulness and correctness outrank brevity and single-turn speed.
- Fast screening stops early only on primary physical disproof of a key premise; never declare an approach infeasible without disproof.
- Stepping-stone acceptance (`adopted_conditions=[]`) covers verified reusable infrastructure, clean reproductions, behavior-preserving decoupling, converged distinct-paradigm or component foundations, or relative advances under shifted conditions, never half-trained runs, weak patches, or messy code.

## Standalone Topic Standards (Read When Relevant)

- Code quality, layout, naming, docstrings, `.j2` prompts: [docs/code-style.md](docs/code-style.md)
- Docs and website copy (read matching language guide; check counterpart on bilingual pages): [docs/doc-style.md](docs/doc-style.md) or [docs/doc-style_zh.md](docs/doc-style_zh.md)
- Pass-0 check, 4-pass self-review, PR review: [docs/code-review.md](docs/code-review.md)
- CI/CD, packaging, local verification: [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/ci-cd.md](docs/ci-cd.md)
- Workflow SDK and package docs: [README.md](README.md), [docs/workflows.md](docs/workflows.md), `src/forersi/workflows/**/README.md`
- Cross-layer principles (eval velocity, oversight/Watchdog, visual craft & copy): [src/forersi/workflows/principles/](src/forersi/workflows/principles/)

## Architecture and Single-Owner Boundaries

Keep only entry points, shared config, logging setup, lazy SDK exports, and PEP 561 typing metadata at `src/forersi/`, binding CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`:

- `src/forersi/cli/`, `main.py`: CLI parsing, boundary validation (`cli/validation.py`, exit code `2`), and command dispatch.
- `src/forersi/sessions/`: Detached host startup, resume/standby orchestration, session locks, SQLite registry, and `--ssh` streaming.
- `src/forersi/workflow_runtimes/`: AST discovery, hygiene (`hygiene.py`), static/sandbox checker (`workflow_check/`), declarative `StateGraph`, telemetry/Stigmergy snapshots, `Turn1Briefing` and `working_register.md` handoffs, scheduling, workgroups, subworkflows, zero-idle-token monitoring, CoW workspaces, `SharedCache`, and SQLite/Git lineage and knowledge stores. Keep zero workflow-specific or repo-specific policies here.
- `src/forersi/workflows/`: `principles/` (two-tier mechanistic principles), vertical layers `task/` (`task-default`, `task-inference`), `rsi/` (`rsi-default`), and `maintain/` (`forersi-maintain`), plus `sidecar/` (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`), each owning its `README.md`, `workflow.py`, declarative state/driver modules, `tools.py`, `prompts/`, and `knowledge_base/`.
- `src/forersi/agent_runtimes/`: Thin native CLI adapters (Pi, Codex, Claude Code, Antigravity), auth/install checks, usage/pricing, and loopback MCP (strictly for transactional state transitions, cross-workgroup wakeups, and shared store writes).
- `src/forersi/reporting/`, `src/forersi/ui/`, `src/forersi/utils/`: Live `report.md`, `frontier_brief.md`, and PNG charts; read-only `TuiRunner` and Textual viewers; Jinja2 `prompt_renderer.py`, atomic `paths.py`, and cross-platform `process.py`.
- `terminal/`: Built-in Rust terminal multiplexer and workspace server. Never place ForeRSI logic inside `terminal/vendor/`.

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Shared local verification: `uv run --no-sync python scripts/verify_local.py` runs `pre-commit` (repo hygiene, Ruff, 3-OS `ty`), clean-room wheel build + `twine check --strict`, and isolated `/tmp` `pytest tests/`, cleaning `dist/`, `build/`, `_site/`, and `*.egg-info`. Rely on that real wheel E2E suite plus full-module causal logic checks (deleting ephemeral `<3s` probes before commit); never add isolated unit tests, fake fixtures, or mocks to `tests/`, and reviewers/Checkers must never request unit tests and must prune added unit-test bloat.
- Single blind review: skip spawning an author blind-review subagent when opening a PR for independent review; run one fresh read-only reviewer (passing only the verbatim user goal, worktree path, `git_base`, and principle paths) only before delivering a major cross-module refactor directly without PR review.
- Remote authorization: never run `git push` or `gh pr` unless explicitly instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Validation`).
