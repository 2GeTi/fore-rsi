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

1. Own real end-user outcomes, separate evaluation from implementation, treat slowness and over-engineering as circuit breakers, distrust shallow green lights, reason aloud before editing, and generalize proactively: every role (`Coordinator`, `Explorer`, `Experimenter`, `Checker`, `Watchdog`, `Knowledge`, `Supervisor`, `Maintainer`) answers to the user paying for compute, reasoning backwards from real end-user success over rituals or ticket closure. Define user expectations upfront, keep evaluation independent of the builder (`Experimenter`/`Checker`/`Watchdog` or a read-only pass, never builder self-checks), stress-test evaluators against defective counterexamples, and iterate on independent feedback plus zero-context blind review until raw deliverables pass. Treat slowness, zero-output spinning, and heavy wrapper scaffolding built before baseline `#0` runs as Priority-0 structural bottlenecks (`Watchdog`, `Supervisor`, and `Maintainer` intervene immediately instead of tolerating "alive with zero errors"), pacing ceremony continuously to physical evaluation-to-budget ratios without hardcoded time, line, or percentage cliffs. Split broad work along single-module boundaries via live working registers rather than rushing in one turn. Distrust shallow scans, AST/DOM probes, preflight, and CI green lights as zero proof: read complete post-edit modules and call chains outside `git diff`, verify on real end-to-end flows, and inspect transcripts, raw `artifacts/`, and `1440px`/`375px` visuals firsthand. Before editing, on steers, at pivots, and when settling, explain causal principles plainly across full modules, `rg` consumers, `git log -S/-L`, counterfactual domains, and strongest-parent net gains. Sweep sibling surfaces across 4 harnesses (symmetric session skill isolation), 3 layers + sidecars, all roles, 3 OSes, live/replay, and EN/ZH docs.
2. Derive from first principles, trace `git log -S/-L` upfront, guide with positive expectations, and subtract inherited debt: inspect `git log -S/-L` and recent Issues/PRs upfront to separate physical safeguards and landed fixes from debt, verify problem existence and causal layer (zero added code when absent or upstream), assign state to one natural owner, and compare Route A (upstream state simplification), Route B (causal agent judgment over primary context), and Route C (deterministic code strictly for irreversible external actions, locks, persistence, billing/quotas, auth, read-only isolation, and exact syntax). Lead prompts and handoffs with positive expectations over ban walls. Reject at Pass 0 patches on bloated modules, parallel state dicts, or hand-rolled glue, deleting special cases, wrappers, or isolated unit tests in a net subtraction while keeping safeguards intact.
3. Study official framework tutorials first, follow PEP 8 `_name` private naming, and keep single-owner deep modules: study current major-version tutorials and idioms (Python 3.13, Textual 8 `.tcss`/declaratives/`@work`, Pydantic v2, Jinja2 inheritance/macros, SQLite WAL, Matplotlib, Tokio, Serde, or domain stacks) before coding or reviewing, preferring native declaratives over private dialects or monkey-patching. Keep modules cohesive and top-down without abbreviations, god-files, single-caller micro-helpers, 1-line shims, parallel mutable dicts, reverse host callbacks, or cross-module storage surgery, using PEP 8 `_name` for private internals so `__all__` exports stay distinct.
4. Target true ceilings with dual-engine research + falsifiable skepticism, original invention, strongest-parent net evaluation, adaptive pipelined evaluation, pure Stigmergy, clean model-tier boundaries, and plain human copy: orient via mounted `knowledge/` indexes (and `<category>/<slug>/` code/probes) while sweeping external tutorials, repos/PRs/Issues, blogs, and papers in `SharedCache` proportionally to task horizon, treating every `knowledge/` card, `SKILL.md`, paper/repo, `target_profile.md`, and ancestor `record.md` as a conditioned hypothesis (verify Sections 5-6 against current hardware, versions, load, and parent sink share with a fast probe before borrowing; re-probe old dead ends when premises change; cite disproved card paths + counter-evidence in `record.md` for `knowledge-1` in-place repair; grant zero automatic authority to citations in `Checker` or `Watchdog`). Break ceilings via original mechanisms grounded in `target_profile.md`, diagnostics, and `artifacts/`, proving reproducible net gain over the strongest parent (never mistaking edited files or scripts for breakthroughs) while tuning cadence live via `TaskConstraints` and `Watchdog`. Coordinate via pure Stigmergy disk reads (`send_team_message` on execution roles allows only 1-to-1 `scope="member"`, and budget tracking belongs solely to `Coordinator`/`Watchdog`/`Supervisor`), co-lease fair batches onto held units first, settle in JSON, assign cross-family `Checker`/`Watchdog` when multiple families exist, keep high-reasoning model tiers on reasoning/kernel/inference/RSI roles, and preserve model tiers across seat rotations. Default `effort="medium"` (`agy`: `gemini-4-neon@high`, never `xhigh`; `--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), writing plain 10-second human copy with zero double-asterisk bold, inline-code walls, or buzzwords.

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
- Cross-layer principles (eval, Watchdog, UI/copy, code): [src/forersi/workflow_runtimes/standards/](src/forersi/workflow_runtimes/standards/)

## Architecture and Single-Owner Boundaries

Keep only entry points, shared config, logging, lazy SDK exports, and PEP 561 typing at `src/forersi/`, binding CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`:

- `src/forersi/cli/`, `main.py`: CLI parsing, validation (`cli/validation.py`, exit code `2`), and dispatch.
- `src/forersi/sessions/`: Detached startup, resume/standby, session locks, SQLite registry, location/portability/snapshots/git-repair, and `--ssh` streaming.
- `src/forersi/workflow_runtimes/`: Core entrypoints (`base_workflow.py`, `base_agent.py`, `coordinator_loop.py`, `state_graph.py`, `workgroup.py`, `agent_scheduler.py`, `subworkflows.py`, `workflow_runner.py`, `loader.py`, `types.py`), shared `prompts/`, plus 8 domain subpackages: `exploration_pool/`, `workspaces/`, `knowledge/`, `handoffs/`, `evaluation/`, `monitoring/`, `standards/`, and `workflow_check/`.
- `src/forersi/workflows/`, `knowledge/`, `skills/`: Purely the four workflow layers — `task/` (`task-default`, `task-inference`), `rsi/` (`rsi-default`), `maintain/` (`forersi-maintain`), and `sidecar/` (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge-{live,distill,survey}`) — paired with 9-section `(local/)knowledge/{general,inference,quantum,workflows}/` and `(local/)skills/`.
- `src/forersi/agent_runtimes/`: Native CLI adapters (Pi, Codex, Claude Code, Antigravity + `telemetry/`), `account_profiles/`, `lifecycle/`, `usage/`, `tools/`, auth/install checks, and quota monitoring.
- `src/forersi/reporting/`, `src/forersi/ui/`, `src/forersi/utils/`: Live `report.md`, `frontier_brief.md`, PNG charts; `TuiRunner` and Textual `work_progress/{graphs,panels,budget,session}/`; Jinja2 `prompt_renderer.py`, atomic `paths.py`, cross-platform `process.py`.
- `terminal/`: Rust terminal multiplexer and workspace server (`terminal/vendor/` holds upstream crates only).

## Local Verification and PR Authorization

- Editable CLI: `uv tool install --python 3.13 -e .` (`--reinstall` after `pyproject.toml`, `setup.py`, or `terminal/` edits).
- Local verification: `uv run --no-sync python scripts/verify_local.py` runs `pre-commit` (hygiene, Ruff, 3-OS `ty`), wheel build + `twine check --strict`, and `tmp/` `pytest tests/`, cleaning build artifacts. Rely on that wheel E2E suite plus full-module checks (delete `<3s` `./tmp/` probes before commit); never add isolated unit tests or mocks to `tests/`.
- Single blind review: skip spawning an author blind-review subagent on PRs; run one fresh read-only reviewer before delivering a major refactor without PR review.
- Remote authorization: never run `git push` or `gh pr` unless instructed. Use bracket titles (`[Feat] [Workflows] ...`, no `Co-Authored-By`) and `.github/PULL_REQUEST_TEMPLATE.md`.
