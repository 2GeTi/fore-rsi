<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the compact Turn-1 guide for coding agents working on ForeRSI (`CLAUDE.md` imports it). Keep `AGENTS.md <= 12,000` bytes (hard limit `23,500` bytes in `scripts/verify_local.py --hygiene-only`) by placing deep standards in standalone files linked below.

- Maintenance flow: Follow [.agents/skills/forersi-maintain/SKILL.md](.agents/skills/forersi-maintain/SKILL.md) and `scripts/verify_local.py` (or `--workflow forersi-maintain`; skip inside `outputs/<session>` on external tasks).
- Target branch: `main`.

## Three-Layer RSI Design and General-Purpose Sidecars

ForeRSI separates improvement across three vertical layers and reusable `sidecar-*` subworkflows:

- Task layer (`workflows/task/`: `task-default`, `task-inference`, or `--workflow <dir>`): Solves engineering, algorithm, or research goals and delivers a verified codebase, `report.md`, and session `knowledge/`.
- Workflow layer (`workflows/rsi/`: `rsi-default`): Evolves a workflow package (`workflow.py`, `prompts/*.j2`, `README.md`) against task runs via `<inner>/runtime/.workflow-switch` (`<1ms` fault rollback) and `shared/upstream_graduation.md`.
- Infrastructure layer (`workflows/maintain/`: `.agents/skills/forersi-maintain/SKILL.md` or `forersi-maintain`): Evolves runtimes, CLI, TUI, Rust terminal, workflows, and docs in Git worktrees verified by `scripts/verify_local.py` and Pass-0-to-4 review.
- Sidecars (`workflows/sidecar/`: `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge-{live,distill,survey}`): Attachable under `<session>/subworkflows/`, callable via `BaseWorkflow.run_subworkflow(...)`, or standalone (`--reference <session>`). `Watchdog` acts as a Level-0 circuit breaker (kicking/respawning, steering, invalidating runs, demoting flawed `mature` nodes, or `knowledge_scout_focus`) without editing `.py`/`.j2` or ghostwriting `shared/` / `knowledge/`; `sidecar-knowledge-*` mounts `general/research-and-learning` meta-knowledge by default and curates 9-section Markdown trees (`<category>/<slug>/` code, write-time revision, and non-blocking scouting in `live`) verified by `sidecar-checker`.

## Core Principles and Conflict Priority

1. Care for the project as an owner answering solely to the real end user, talk through principles in your own words before editing and at key pivots, and generalize patterns proactively: every role (`Coordinator`, `Explorer`, `Experimenter`, `Checker`, `Watchdog`, `Knowledge`, `Supervisor`, `Maintainer`) serves the user paying for compute, reasoning backwards from the end goal over rigid rituals to maximize quality, progress per cost, and net simplicity. Separate periodic full-doc re-reads from causal reasoning aloud: never parrot rules verbatim or run silent tool chains; before editing, on steers, at probe pivots, and when settling, explain in plain prose (matching task language) how our principles apply to full modules, transcripts, `rg` consumers, `git log -S/-L`, counterfactual domains, strongest-parent net gains, and raw `artifacts/` beyond `git diff`. Sweep sibling surfaces across maintenance (4 harnesses, 3 layers + sidecars, all roles, 3 OSes, live/replay, `1440px`/`375px` originals, EN/ZH docs), runtime ops (queue balance, oversight spend, CoW disk watermarks, post-switch reminders), and exploration (isomorphic stages and workload tiers).
2. Derive from first principles, trace `git log -S/-L` upfront, guide with positive expectations, and subtract inherited debt: inspect `git log -S/-L` and recent Issues/PRs upfront to separate physical safeguards and landed fixes from real debt, verify problem existence and causal layer (zero added code when absent or upstream), assign state to one natural owner, and compare Route A (upstream state simplification), Route B (causal agent judgment over primary context), and Route C (deterministic code strictly at irreversible external actions, locks, persistence, billing/quotas, auth, read-only isolation, and exact syntax, naming the invariant). Lead prompts and handoffs with positive expectations (whose problem is solved, what victory looks like, which shortcuts fake compliance, and budget pacing) over ban walls. Reject at Pass 0 patches on bloated modules, parallel state dicts, or hand-rolled glue, and delete historical special cases, missing symmetric surfaces, parallel wrappers, or isolated unit tests in a net subtraction while keeping safeguards intact.
3. Study official framework tutorials first, follow PEP 8 `_name` private naming, and keep single-owner deep modules: study the current major version's official tutorial and idioms (Python 3.13, Textual 8 `.tcss`/declaratives/`@work`, Pydantic v2, Jinja2 inheritance/macros, SQLite WAL, Matplotlib, Tokio, Serde, or domain stacks) before coding or reviewing, preferring native declaratives over private dialects or monkey-patching private methods. Keep modules cohesive and top-down without abbreviations, god-files, single-caller micro-helpers, 1-line shims, parallel mutable dicts, reverse host callbacks, or cross-module storage surgery, using PEP 8 `_name` for module-private helpers, constants, and internal state attributes so public `__all__` exports stay distinct.
4. Target true ceilings with dual-engine research + falsifiable skepticism, original invention, strongest-parent net evaluation, adaptive pipelined evaluation, pure Stigmergy, and plain human copy: orient via mounted `knowledge/` indexes (and runnable `<category>/<slug>/` code/probes) while sweeping external tutorials/manuals, GitHub repos/PRs/Issues, blogs/forums, and papers (`30+` leads screened, `12-20+` full texts/repos in `SharedCache`), treating every `knowledge/` card, `SKILL.md`, paper/repo, `target_profile.md`, and ancestor `record.md` as a conditioned hypothesis rather than dogma (verify Sections 5-6 against current hardware, versions, load, and parent sink share with a `<15s` probe before borrowing ideas; re-probe old dead ends whenever their failure premise changed; cite disproved card paths + counter-evidence in `record.md` for `knowledge-1` in-place repair; grant zero automatic authority to citations in `Checker` or `Watchdog`). Break ceilings via original whole-pipeline mechanisms within hard invariants grounded in `target_profile.md`, diagnostics, and `artifacts/`, stating quantitative expected net gains (`expected_value` on the target `screen`/`full` condition within measured sink shares) and ceilings upfront in `description` while tuning synthesis/restudy/knowledge cadence live via `TaskConstraints` and `Watchdog`. Coordinate via pure Stigmergy disk reads with zero routine worker chat (`send_team_message` on execution roles allows only 1-to-1 `scope="member"`, and budget tracking belongs solely to `Coordinator`/`Watchdog`/`Supervisor`), co-lease fair batches onto held units first (adapting the `shared/` funnel to `t_screen / t_full` & startup share, streaming multi-stage `artifacts/` zero-gap with milestone checks, `bounce` broken runs, settle in `<5s` JSON, and re-claim in `CHECK_EXPERIMENTS`) while `Watchdog` guards backlogs and seat rotations preserve model tiers without mid-node cross-family switches. Inspect real `1440px`/`375px` images firsthand whenever visuals change, default `effort="medium"` (`--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), and write plain human copy readable in 10 seconds with zero `**` bold, zero inline-code walls, and zero insider buzzwords.

Conflict tie-breakers:
- Truthfulness and correctness outrank brevity and single-turn speed.
- Fast screening stops early only on primary physical disproof of a key premise; never declare an approach infeasible without disproof.
- Stepping-stone acceptance (`adopted_conditions=[]`) covers orthogonal sub-module/sub-metric wins verified on an older parent in `artifacts/` after a parallel trunk promoted (zero extra full-sweep burn), verified correctness or eval-fidelity `fix bug` repairs (flagging bug-inflated ancestors for `Watchdog` recalibration), reusable infra, clean reproductions, behavior-preserving decoupling, first-generation higher-ceiling paradigm foundations, or shifted-condition wins, never half-trained runs, failed tweaks, or messy patches.

## Standalone Topic Standards (Read When Relevant)

- Code quality, layout, naming, docstrings, `.j2` prompts: [docs/code-style.md](docs/code-style.md)
- Docs & website copy (read matching language; check counterpart on bilingual pages): [docs/doc-style.md](docs/doc-style.md) / [docs/doc-style_zh.md](docs/doc-style_zh.md)
- Pass-0 check, 4-pass self-review, PR review: [docs/code-review.md](docs/code-review.md)
- CI/CD, packaging, verification: [CONTRIBUTING.md](CONTRIBUTING.md), [docs/ci-cd.md](docs/ci-cd.md)
- Workflow SDK & package docs: [README.md](README.md), [docs/workflows.md](docs/workflows.md), `src/forersi/workflows/**/README.md`
- Cross-layer principles (eval, Watchdog, UI/copy, code): [src/forersi/workflows/principles/](src/forersi/workflows/principles/)

## Architecture and Single-Owner Boundaries

Keep only entry points, shared config, logging, lazy SDK exports, and PEP 561 typing at `src/forersi/`, binding CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`:

- `src/forersi/cli/`, `main.py`: CLI parsing, validation (`cli/validation.py`, exit code `2`), and dispatch.
- `src/forersi/sessions/`: Detached startup, resume/standby, session locks, SQLite registry, and `--ssh` streaming.
- `src/forersi/workflow_runtimes/`: AST discovery, hygiene (`hygiene.py`), checker (`workflow_check/`), 5-tier `skills`/`knowledge` resolution & snapshots, `StateGraph`, Stigmergy snapshots, 4D `Turn1Briefing` (`seat_heritage.py`) and `runtime/registers/` handoffs, scheduling, workgroups, subworkflows, 0-token monitoring, CoW workspaces, `SharedCache`, and SQLite/Git stores (zero repo policy).
- `src/forersi/workflows/`, `knowledge/`, `skills/`: `principles/`, layers `task/` (`task-default`, `task-inference`), `rsi/` (`rsi-default`), `maintain/` (`forersi-maintain`), and `sidecar/` (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge-{live,distill,survey}`), each with `README.md`, `workflow.py`, state/drivers, `tools.py`, and `prompts/`; paired with 9-section `(local/)knowledge/{general,inference,quantum,workflows}/` (`--knowledge <pkg>[/<category>]`, vs `<session>/knowledge/`) and `(local/)skills/` (`--skill`).
- `src/forersi/agent_runtimes/`: Native CLI adapters (Pi, Codex, Claude Code, Antigravity), auth/install checks, usage/pricing, and loopback MCP (state transitions, cross-workgroup wakeups, store writes).
- `src/forersi/reporting/`, `src/forersi/ui/`, `src/forersi/utils/`: Live `report.md`, `frontier_brief.md`, PNG charts; `TuiRunner` and Textual viewers; Jinja2 `prompt_renderer.py`, atomic `paths.py`, cross-platform `process.py`.
- `terminal/`: Rust terminal multiplexer and workspace server (`terminal/vendor/` holds upstream crates only).

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Local verification: `uv run --no-sync python scripts/verify_local.py` runs `pre-commit` (hygiene, Ruff, 3-OS `ty`), wheel build + `twine check --strict`, and `tmp/` `pytest tests/`, cleaning `dist/`, `build/`, `_site/`, `*.egg-info`. Rely on that wheel E2E suite plus full-module checks (delete `<3s` `tmp/` probes before commit); never add isolated unit tests or mocks to `tests/`.
- Single blind review: skip spawning an author blind-review subagent on PRs; run one fresh read-only reviewer (passing verbatim user goal, worktree, `git_base`, and principle paths) before delivering a major refactor without PR review.
- Remote authorization: never run `git push` or `gh pr` unless instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md`.
