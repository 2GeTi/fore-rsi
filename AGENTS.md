<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the compact Turn-1 guide for coding agents working directly on ForeRSI (`CLAUDE.md` imports it directly). Keep `AGENTS.md` lean (`<= 12,000` bytes; hard limit `23,500` bytes checked by `scripts/verify_local.py --hygiene-only`) by placing deep topic standards in standalone files linked below instead of duplicating prose here.

- Default Infrastructure-layer maintenance flow: Coding agents working directly inside `fore-rsi` follow the 3-step maintenance workflow and `scripts/verify_local.py` checks via [.agents/skills/forersi-maintain/SKILL.md](.agents/skills/forersi-maintain/SKILL.md) or `forersi run --workflow forersi-maintain` (skip only inside `outputs/<session>` on an external task).
- Target branch: Active development targets `main`.

## Three-Layer RSI Design and General-Purpose Sidecars

ForeRSI separates improvement across three vertical layers while providing cross-cutting `sidecar-*` subworkflows that any workflow or CLI user can invoke:

- Task layer (`workflows/task/`: `--workflow task-default`, `task-inference`, or custom `--workflow <dir>`): Solves a concrete engineering, algorithm, or research objective and delivers a verified codebase, `report.md`, and session `knowledge_base/`.
- Workflow layer (`workflows/rsi/`: `--workflow rsi-default`): Treats a workflow package (`workflow.py`, `prompts/*.j2`, built-in `knowledge_base/`, `README.md`) as code to diagnose and evolve against real task runs, owning `<inner>/runtime/.workflow-switch` (`runtime/workflow_archive/` with `<1ms` fault rollback) to produce reusable `--workflow <dir>` packages and `shared/upstream_graduation.md` handoffs.
- Infrastructure layer (`workflows/maintain/`: interactive `.agents/skills/forersi-maintain/SKILL.md` or `--workflow forersi-maintain`): Evolves ForeRSI's core runtimes, CLI, TUI, Rust terminal, built-in workflows/knowledge, and docs inside isolated Git worktrees verified by `scripts/verify_local.py` and Pass-0-to-4 review.
- General-purpose sidecar workflows (`workflows/sidecar/`: `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`): Attachable under `<session>/subworkflows/`, callable via `BaseWorkflow.run_subworkflow(...)`, or runnable standalone via `--workflow sidecar-*` (with `--reference <session>`, or without `--reference` for `sidecar-knowledge`).
- Watchdog (`sidecar-watchdog`) vs Workflow layer (`rsi-default`): Watchdog acts as an anomaly-triggered principle and Level-0 workflow-logic circuit breaker on one target session (kicking/respawning, mid-turn steering, invalidating measurements, or demoting flawed `mature` nodes) without modifying workflow `.py`/`.j2` source or ghostwriting `shared/` or `knowledge_base/`; `rsi-default` modifies reusable workflow code and prompts when workflow rules cause recurring bottlenecks.

## Core Principles and Conflict Priority

1. Care for the project as an owner answering solely to the real end user and long-term system health: every working, oversight, and review role serves the user paying for compute and relying on the product, optimizing real deliverable quality, progress per unit cost, and long-term net simplicity rather than surface ticket closure or checklist box-ticking. Polish code craft and reader-facing bilingual docs together in the same cut (walking full pages as a newcomer so explanations read in 10 seconds with runnable commands and zero concept lag). Expand terse prompts across implied sibling surfaces (lifecycle commands, live/dormant views, `--detach`, `--reference`, `.workflow-switch`, 4 harnesses, 3 OSes, and EN/ZH docs), inspect primary evidence (`git log -S/-L`, Issues/PRs, full modules, raw transcripts, `lineage.sqlite3`, and `artifacts/`) plus minimal-cost firsthand probes on external models and APIs rather than summaries or stale comments, and pass file paths instead of truncated excerpts.
2. Derive from first principles, guide with positive expectations, and subtract bloat while cherishing hard-won invariants: verify problem existence and causal layer first (keeping zero added code when non-existent or upstream), assign state to one natural owner, and compare Route A (upstream state/ownership simplification so wrappers vanish), Route B (causal agent judgment over primary context), and Route C (deterministic code strictly at irreversible external actions, locks, persistence, billing/quotas, auth, read-only isolation, and exact syntax, stating the protected invariant). Lead task charters, prompts, and handoffs with positive expectations (whose problem is solved, what genuine victory looks like, which low-resistance shortcuts only fake compliance, and healthy pacing against target and budget, using brief intent-and-shortcut restatements at drift-prone starts) instead of negative ban walls. Inspect the surrounding subsystem as a whole: reject at Pass 0 any patch stacked onto bloated modules, parallel state dicts, or hand-rolled glue that the framework solves natively, cleaning up inherited redundancy in the same cut while checking `git log -S/-L` so hard-won architectural strengths and physical safeguards are preserved intact.
3. Study official framework tutorials first, follow PEP 8 `_name` private naming, and keep single-owner deep modules: before writing, refactoring, or reviewing code, study the current major version's official tutorial, architecture guide, and flagship ecosystem idioms for the language and frameworks touched (Python 3.13, Textual 8 `.tcss`/declaratives/`@work`, Pydantic v2, Jinja2 template inheritance/macros, SQLite WAL, Matplotlib, Tokio, Serde, or task-domain stacks), preferring native declarative mechanisms over vague memory, private dialects, or monkey-patching private framework methods. Keep modules cohesive and top-down without cryptic abbreviations, god-files, shallow single-caller micro-helpers, 1-line forwarding wrappers, parallel mutable dicts, reverse host callbacks, or cross-module storage surgery, while using PEP 8 single-leading-underscore `_name` for genuinely module-private helpers, constants, and internal state attributes so public `__all__` SDK exports stay distinct.
4. Target true ceilings with real verification, firsthand visual inspection, and plain human copy: start from strong open-source floors, judge validity and generalization by underlying causal logic before empirical ceremony, keep continuous working conversations vs fresh cross-family blind `Checker` reviews (zero author cheat sheets), inspect real rendered `1440px` desktop and `375px` mobile images firsthand whenever UI, charts, or visual assets change, keep zero invented round/retry/calendar ceilings, keep quota-consuming switches opt-in (`--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), and write plain human copy readable in 10 seconds with zero `**` bold, zero inline-code capsule lists, and zero insider buzzwords.

Conflict tie-breakers:
- Truthfulness and correctness outrank brevity and single-turn speed.
- Fast screening stops early only on primary physical disproof of a key premise; never declare an approach infeasible without disproof.
- Stepping-stone acceptance (`adopted_conditions=[]`) covers verified reusable infrastructure, clean reproductions, behavior-preserving decoupling, converged distinct-paradigm or component foundations, or relative advances under shifted conditions, never half-trained runs, weak patches, or messy code.

## Standalone Topic Standards (Read by Path When Relevant)

- Code quality, layout, naming, docstrings, and `.j2` prompts: [docs/code-style.md](docs/code-style.md)
- Documentation and website copy (read the matching language guide before editing; check the counterpart when syncing bilingual pages): [docs/doc-style.md](docs/doc-style.md) or [docs/doc-style_zh.md](docs/doc-style_zh.md)
- First-principles Pass-0 check, 4-pass self-review, and PR review rules: [docs/code-review.md](docs/code-review.md)
- CI/CD, packaging manifests, and local verification: [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/ci-cd.md](docs/ci-cd.md)
- Custom workflow SDK and per-workflow package docs: [README.md](README.md), [docs/workflows.md](docs/workflows.md), and `src/forersi/workflows/**/README.md`
- Packaged cross-layer principles (eval velocity, oversight/Watchdog, visual craft & copy): [src/forersi/workflows/principles/](src/forersi/workflows/principles/)

## Architecture and Single-Owner Boundaries

Keep only entry points, shared config, logging setup, lazy SDK exports, and PEP 561 typing metadata at `src/forersi/`, binding CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`:

- `src/forersi/cli/`, `main.py`: CLI parsing, boundary validation (`cli/validation.py`, exit code `2`), and command dispatch.
- `src/forersi/sessions/`: Detached host startup and resume/standby orchestration, session locks and SQLite registry, and `--ssh` delta streaming.
- `src/forersi/workflow_runtimes/`: Workflow-neutral AST discovery, mechanical workflow hygiene (`hygiene.py`), static/sandbox contract checker (`workflow_check/`), declarative small-step `StateGraph`, telemetry and Stigmergy snapshots, `Turn1Briefing` and live `working_register.md` handoffs, agent scheduling, workgroups, subworkflows, zero-idle-token session monitoring, CoW workspace provisioning, `SharedCache`, and SQLite/Git lineage and knowledge stores. Never leak workflow-specific or repo-specific policies here.
- `src/forersi/workflows/`: `principles/` (single-source two-tier mechanistic principles), the three vertical layers `task/` (`task-default`, `task-inference`), `rsi/` (`rsi-default`), and `maintain/` (`forersi-maintain`), plus cross-cutting `sidecar/` (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`). Each workflow package maintains its own `README.md` alongside `workflow.py`, declarative state/driver modules, `tools.py`, `prompts/`, and `knowledge_base/`.
- `src/forersi/agent_runtimes/`: Thin native CLI adapters (Pi, Codex, Claude Code, Antigravity), auth/install checks, usage/pricing, and loopback MCP. Register MCP tools strictly for transactional state transitions, cross-workgroup wakeups, and shared store writes.
- `src/forersi/reporting/`, `src/forersi/ui/`, `src/forersi/utils/`: Live `report.md`, `frontier_brief.md`, and PNG charts; read-only `TuiRunner` and Textual viewers; Jinja2 `prompt_renderer.py`, atomic `paths.py`, and cross-platform `process.py`.
- `terminal/`: Built-in Rust terminal multiplexer and workspace server. Never place ForeRSI logic inside `terminal/vendor/`.

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Shared local verification (interactive skill and `--workflow forersi-maintain`): `uv run --no-sync python scripts/verify_local.py` runs `pre-commit` (repo hygiene, Ruff, and 3-OS `ty`), clean-room wheel build + `twine check --strict`, and isolated `/tmp` `pytest tests/`, cleaning `dist/`, `build/`, `_site/`, and `*.egg-info`. Verification relies on that real wheel end-to-end suite plus full-module call-chain causal logic checks (deleting ephemeral `<3s` probes before commit); never add isolated unit tests, fake fixtures, or mocks to `tests/`, and reviewers/Checkers must never request unit tests and must reject added unit-test bloat.
- Single blind review without duplication: skip spawning an author blind-review subagent when submitting a PR for independent review; run one fresh read-only reviewer (passing only the verbatim user goal, worktree path, `git_base`, and principle paths) only before delivering a major cross-module refactor directly without PR review.
- Remote authorization: never run `git push` or `gh pr` commands unless explicitly instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Validation`).
