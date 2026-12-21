<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the compact Turn-1 guide for coding agents working directly on ForeRSI (`CLAUDE.md` imports it directly). Keep `AGENTS.md` lean (`<= 12,000` bytes; hard limit `23,500` bytes checked by `scripts/verify_local.py --hygiene-only`) by placing deep topic standards in standalone files linked below instead of duplicating prose here.

- Default Infrastructure-layer maintenance flow: Any coding agent working directly inside the `fore-rsi` repository follows the same 3-step maintenance workflow and `scripts/verify_local.py` checks via [.agents/skills/forersi-maintain/SKILL.md](.agents/skills/forersi-maintain/SKILL.md) (`agy`, `codex`, `claude`, `pi`) or `forersi run --workflow forersi-maintain` (skip only when running inside `outputs/<session>` on an external task).
- Target branch: Active development targets `main`.

## Three-Layer RSI Design and General-Purpose Sidecars

ForeRSI separates improvement across three vertical layers while providing cross-cutting `sidecar-*` subworkflows that any workflow or CLI user can invoke:

- Task layer (`workflows/task/`: `--workflow task-default`, `task-inference`, or custom `--workflow <dir>`): Solves a concrete engineering, algorithm, or research objective and delivers a verified codebase, `report.md`, and session `knowledge_base/`.
- Workflow layer (`workflows/rsi/`: `--workflow rsi-default`): Treats a workflow package itself (`workflow.py`, `prompts/*.j2`, built-in `knowledge_base/`, `README.md`) as code to diagnose and evolve against real task runs, exclusively owning `<inner>/runtime/.workflow-switch` (with `runtime/workflow_archive/` and `<1ms` fault rollback) to produce reusable `--workflow <dir>` directories and `shared/upstream_graduation.md` handoffs.
- Infrastructure layer (`workflows/maintain/`: interactive `.agents/skills/forersi-maintain/SKILL.md` or `--workflow forersi-maintain`): Evolves ForeRSI's core runtimes, CLI, TUI, Rust terminal, built-in workflows/knowledge, and docs inside isolated Git worktrees verified by `scripts/verify_local.py` and Pass-0-to-4 review.
- General-purpose sidecar workflows (`workflows/sidecar/`: `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`): Reusable across all workflows and standalone CLI runs: attached under `<session>/subworkflows/`, called from any workflow via `BaseWorkflow.run_subworkflow(...)`, or run standalone via `--workflow sidecar-*` (with `--reference <session>`, or without `--reference` for `sidecar-knowledge`).
- Watchdog (`sidecar-watchdog`) vs Workflow layer (`rsi-default`): Watchdog acts as an anomaly-triggered principle & Level-0 workflow-logic circuit breaker on a single target session (`kick_and_respawn`, `preempt_and_steer`, `invalidate_measurements`, `demote_mature_nodes`) without modifying workflow `.py`/`.j2` source or ghostwriting `shared/` / `knowledge_base/`; Workflow layer (`rsi-default`) modifies reusable workflow code and prompts when the workflow rules themselves cause recurring bottlenecks.

## Core Principles and Conflict Priority

1. Act as long-term owner for unattended multi-day runs: expand terse user prompts across all implied sibling surfaces (`run`/`attach`/`standby`/`resume`/`--detach`/`--reference`/`.workflow-switch`, active/dormant views, 4 harnesses, 3 OSes, EN/ZH docs) and inspect primary evidence (`git log -S/-L`, Issues/PRs, full source modules, raw transcripts, `lineage.sqlite3`, `artifacts/`) rather than summaries. Pass file paths instead of truncated excerpts.
2. Derive from first principles before editing: verify problem existence and causal layer attribution first (keeping zero added code when a problem does not exist or belongs upstream), assign state to one natural owner, and compare Route A (upstream state/ownership simplification so wrappers vanish), Route B (causal agent judgment over primary context), and Route C (deterministic code strictly at locks, persistence, auth, and exact syntax). Reject Route C whenever Route A or B solves the root cause, and weigh benefits and unintended drawbacks across diverse user environments, resource budgets, concurrency modes, and task domains rather than patching single-case assumptions.
3. Maintain clean, single-owner code and subtract dead paths in one cut: keep modules cohesive and top-down without `_foo` helpers, cryptic abbreviations, god-files, single-caller fragments, 1-line forwarding wrappers, parallel mutable dicts, reverse host callbacks, or cross-module storage surgery.
4. Target true ceilings with real verification: start from strong open-source floors, judge validity and generalization by underlying causal logic before empirical ceremony, keep continuous working conversations vs fresh cross-family blind `Checker` reviews (zero author cheat sheets), keep zero invented round/retry/calendar ceilings, keep quota-consuming switches opt-in (`--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), and write plain human copy readable in 10 seconds with zero `**` bold, zero inline-code capsule lists, and zero insider buzzwords.

Conflict tie-breakers:
- Truthfulness and correctness outrank brevity and single-turn speed.
- Fast screening stops early only on primary physical disproof of a key premise; never declare an approach infeasible without disproof.
- Stepping-stone acceptance (`adopted_conditions=[]`) covers verified reusable infrastructure, clean reproductions, clean decoupling, or verified relative advances under shifted operating conditions, never weak patches or messy code.

## Standalone Topic Standards (Read by Path When Relevant)

- Code quality, layout, naming, docstrings, and `.j2` prompts: [docs/code-style.md](docs/code-style.md)
- Documentation and website copy (read the matching language guide before editing; check the counterpart only when syncing bilingual pages): [docs/doc-style.md](docs/doc-style.md) or [docs/doc-style_zh.md](docs/doc-style_zh.md)
- First-principles Pass-0 check, 4-pass self-review, and PR review rules: [docs/code-review.md](docs/code-review.md)
- CI/CD, packaging manifests, and local verification: [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/ci-cd.md](docs/ci-cd.md)
- Custom workflow SDK and per-workflow package docs: [README.md](README.md), [docs/workflows.md](docs/workflows.md), and `src/forersi/workflows/**/README.md`
- Packaged cross-layer principles (eval velocity, oversight/Watchdog, visual craft & copy): [src/forersi/workflows/principles/](src/forersi/workflows/principles/)

## Architecture and Single-Owner Boundaries

Keep only entry points, shared config, and PEP 561 typing metadata (`main.py`, `__main__.py`, `config.py`, `logging.py`, lazy `__init__.py`, `py.typed`) at `src/forersi/`, binding CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`:

- `src/forersi/cli/`, `main.py`: CLI parsing, boundary validation (`cli/validation.py`, exit code `2`), and command dispatch.
- `src/forersi/sessions/`: Detached host startup and resume/standby orchestration (`host.py`), session locks, SQLite bindings (`manager.py`), and `--ssh` delta streaming (`remote_responder.py`, `remote_mirror.py`, `remote_ssh.py`).
- `src/forersi/workflow_runtimes/`: Workflow-neutral AST discovery (`loader.py`), mechanical workflow hygiene (`hygiene.py`), zero-execution contract and cross-section checker (`workflow_check/`), declarative small-step `StateGraph` (`state_graph.py`), zero-prose telemetry & Stigmergy snapshots (`telemetry_header.py`), `InFlightPulseMonitor` (`inflight_pulse.py`), four-section `Turn1Briefing` (`turn1_briefing.py`), non-compressed live `working_register.md` (`working_register.py`), scheduling, workgroups, subworkflows, zero-idle-token `SessionMonitor`, `KnowledgeTreeDiff`, CoW provisioning, `SharedCache`, and stores (`BaseWorkflow`, `TaskPoolWorkflow`, `LeadCheckerPoolWorkflow`, `ResumableCycleSession`, `BaseCoordinatorAgent`, `WorkflowRunner`, `BaseAgent`, `AgentScheduler`, `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`). Never leak workflow-specific or repo-specific policies here.
- `src/forersi/workflows/`: `principles/` (single-source two-tier mechanistic principles), the three vertical layers `task/` (`task-default`, `task-inference`), `rsi/` (`rsi-default`), and `maintain/` (`forersi-maintain`), plus cross-cutting `sidecar/` (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`). Each workflow package maintains its own `README.md` alongside `workflow.py`, declarative state/driver modules, `tools.py`, `prompts/`, and `knowledge_base/`.
- `src/forersi/agent_runtimes/`: Thin native CLI adapters (`pi`, `codex`, `claude_code`, `antigravity`), auth/install checks, usage/pricing, and loopback MCP (`tool_mcp.py`, `tool_stdio.py`). Register MCP tools strictly for transactional state transitions, cross-workgroup wakeups, and shared store writes.
- `src/forersi/reporting/`, `src/forersi/ui/{tui,web}/`, `src/forersi/utils/`: Live `report.md` / `frontier_brief.md` / PNG charts; read-only `TuiRunner`, Textual `Work progress` & `workflow_check/` viewers, & sibling Web frontend; Jinja2 `prompt_renderer.py` (mounts `principles/` and `<workflow_name>/`), atomic `paths.py`, and cross-platform `process.py`.
- `terminal/`: Built-in Rust terminal multiplexer and workspace server. Never place ForeRSI logic inside `terminal/vendor/`.

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Shared local verification (interactive skill and `--workflow forersi-maintain`): `uv run --no-sync python scripts/verify_local.py` runs `uvx pre-commit run --all-files --show-diff-on-failure` (including repo hygiene, Ruff, and 3-OS `ty`), clean-room wheel build + `twine check --strict`, isolated `/tmp` `pytest tests/`, and deletes `dist/`, `build/`, `_site/`, and `*.egg-info`. Verification relies on the isolated wheel end-to-end lifecycle check in `scripts/verify_local.py` plus full-module/call-chain causal logic checks (with ephemeral real-data probes deleted before commit); never add isolated unit tests, fake-data fixtures, or internal mocks to `tests/`, and reviewers/Checkers must never request unit tests and must reject added unit-test bloat.
- Single blind review without duplication: skip spawning an author blind-review subagent when changes are submitted as a PR for an independent reviewer or standing PR maintainer; run one fresh read-only reviewer (passing only the verbatim user goal, repo/worktree path, `git_base`, and principle file paths) only before delivering a major cross-module refactor directly without independent PR review.
- Remote authorization: never run `git push` or `gh pr` commands unless explicitly instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Validation`).
