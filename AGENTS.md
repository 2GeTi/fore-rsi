<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the shared repository guide for coding agents working on ForeRSI; `CLAUDE.md` imports it directly.
When developing or modifying ForeRSI itself (its source code, workflows, terminal, scripts, or documentation), read
[CONTRIBUTING.md](CONTRIBUTING.md), [docs/code-style.md](docs/code-style.md), [docs/ci-cd.md](docs/ci-cd.md),
[README.md](README.md), and [docs/workflows.md](docs/workflows.md) before planning or editing. When running inside a
ForeRSI session as a workflow role (`Coordinator`, `Explorer`, `Checker`, `Experimenter`, `Watchdog`, or custom role)
executing an external task, follow your role prompt and task file directly without reading ForeRSI's own repository
docs or source code unless the task itself modifies ForeRSI. Active development targets the `main` branch.

## Core Principles

Act as an owner of ForeRSI across its three layers: Layer-1 task execution, Layer-2 workflow evolution on the same
runtime (treating a target workflow directory as `#0` and delivering `mature` workflow directories runnable via
`--workflow <dir>` or live hot-switch), and Layer-3 core infrastructure. Read prior history, CI failures, and saved
session postmortems upfront so past pitfalls are not repeated; think through how a strong human engineer or researcher
in each role actually works end to end before designing prompts/tools or supervising runs; and design top-down from
unified abstractions to concrete mechanisms, sweeping all symmetric paths and sibling states (`run`, `attach`,
`standby`, `resume`; running and dormant panes; horizontal and vertical controls) in one pass.

Keep runtime boundaries deterministic (isolation, atomic leases, persistence, budgets) while leaving research and
scheduling judgment to models: `Experimenter`s self-select from the full pending queue (claiming warm-compatible/high-value
runs or returning duplicate/falsified items) without static Python dispatch formulas; `Explorer`s are not rushed into
shallow tweaks; `Watchdog` has full authority to run diagnostic commands, search external literature/code, reject bad
queue items, rebalance role/model quotas, and set its own next wakeup (`next_review_after_seconds` /
`wake_after_settled_nodes`, refraining only from editing in-flight candidate checkouts); and outer-loop workflow
evolution assumes full inner runs are scarce (`1–3` runs).

When supervising live `outputs/` runs, never rely on exit-0 status, prose summaries, or 3-line `git diff` hunks—verify
three concrete things early before re-arming any background watcher:
- Evaluation commands and raw artifacts on `#0` and early nodes: candidate checkouts actually loaded, compilation/JIT
  ran outside timed windows, and no timeout truncation or destructive self-inflicted early-stop gates distorted results.
- Full modified/new files, untouched callers/consumers, and live transcripts: verify architectural boldness and
  whole-module rigor (exact capacity/shape math, `<30s` real-input positive-trigger probes, zero `try/except`
  error-swallowing fallbacks, and zero `0%`-hit guards).
- Hardware utilization (`experiment_unit_seconds / (elapsed_seconds * total_units)`) and progress against `#0`, the
  current best result per metric, and expected hardware/benchmark ceilings, recovering proven partial wins from retired
  branches rather than losing them or bundling unverified mega-merges.

Evaluate runtime, workflow, prompt, and verification decisions jointly across three axes:

- Effectiveness: prioritize root-cause mechanisms, sound attribution (separating idea, implementation, measurement, and
  environment faults), and cohesive synthesized deliverables over marginal tweaks.
- Efficiency (wall-clock gain rate and scaling): maximize substantive gain per unit wall-clock time (such as step-change
  improvements within a few hours) by compressing agent/experiment feedback loops across multiple tiers—analytical
  bounds and predictive/simulation pre-screening, in-process hot-reload and warm-service reuse, and progressive cascade
  screening before full evaluations—while scaling many-agent concurrency into orthogonal exploration and timely synthesis
  without shared-context bloat, duplicate collisions, or queue stalls.
- Cost: treat LLM tokens and experimental compute as scarce budgets—keep prompts and cross-turn contexts compact, read
  detailed records and transcripts on demand, preserve prompt-cache locality, and resolve analytically or
  offline-verifiable questions on saved artifacts and zero-hardware call-chain checks before spending live hardware time.

## Architecture and Ownership Boundaries

Trace the complete execution and cleanup path across owning modules before editing:

- `src/forersi/cli/`, `main.py`: CLI argument parsing, validation, and top-level command dispatch. Keep argument
  parsing separate from runtime execution.
- `src/forersi/sessions/`: Detached workflow host startup and resume/standby orchestration (`host.py`), per-session
  file locks, and SQLite-backed session storage bindings (`manager.py`: `list`, `stop`, `delete`).
- `src/forersi/workflow_runtimes/`: Workflow-neutral scheduling, workgroups, step tool tracking, shared reusable cache,
  and session stores (`BaseWorkflow`, `SharedCache`, `WorkflowRunner`, `BaseAgent`, `Workgroups`, `AgentScheduler`,
  `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`, `trajectory_digest`). Do not place
  workflow-specific prompts or role policies here.
- `src/forersi/rsi_workflows/`: Workflow discovery (`forersi.workflows` entry points, workflow directories containing
  `workflow.py`, `<file.py>[:ClassName]`, and `module:ClassName` targets) and built-in workflows (`DefaultWorkflow` in
  `rsi_workflows/default/`, `InferenceWorkflow` in `rsi_workflows/inference/`, and `DefaultMetaWorkflow` in
  `rsi_workflows/meta_default/`).
- `src/forersi/agent_runtimes/`: Thin adapters over native agent CLIs (`pi`, `codex`, `claude_code`, `antigravity`),
  authentication and installation checks, cross-harness token usage and model pricing (`usage.py`, `usage_store.py`,
  `pricing.py`, and per-adapter `<adapter>/usage.py`), and the loopback MCP tool host (`tool_mcp.py`, `tool_stdio.py`).
  Keep harness-specific flags, transcripts, and turn hooks inside each adapter.
- `src/forersi/reporting/`: Live `report.md` and `explorations/frontier_brief.md` rendering, baseline comparisons,
  and progress charts.
- `src/forersi/ui/tui/`: Terminal workspace orchestration (`TuiRunner`) and the Textual `Work progress` viewer.
  Viewers read session stores without mutating workflow state.
- `terminal/`: Built-in Rust terminal multiplexer and workspace server. `terminal/vendor/` holds vendored upstream
  crates and patches; do not place ForeRSI-specific logic in vendored trees.

## Code and Design Principles

- Design globally and verify strict necessity before adding any hook, state field, stage, or configuration surface.
  Give each lifecycle, resource, default, and state transition a single owner, keeping creation, publication, and
  teardown together unless ownership transfer is explicit in the API. Never implement via cumulative patch-stacking,
  runtime monkey-patches, wrapper shims, or appended prompt walls—neither in ForeRSI itself nor in candidate workspaces
  evolved during a workflow run; integrate changes cleanly into owning modules and delete superseded paths as you evolve.
- Keep `workflow_runtimes` workflow-neutral and `agent_runtimes` thin over native CLIs. Expose public SDK symbols
  lazily through `src/forersi/__init__.py`, delete superseded code, fields, or helpers with no consumer, and do not add
  legacy module, config, or protocol compatibility shims (bind CLI aliases `forersi`, `fore-rsi`, and `frsi` solely in
  `pyproject.toml`).
- Keep task workflows and workflow-evolving runs unified under one model, and keep runtime supervision orthogonal to
  workflow evolution: a meta-workflow is simply an ordinary workflow operating on a read-only workflow source directory
  as its `#0` codebase and producing `mature` candidate workflow directories (`workspaces/<id>-<name>/` containing
  `workflow.py`, optional sibling `.py` modules, `prompts/`, and `knowledge_base/`). Any candidate directory must run
  identically standalone via `--workflow <dir>` and when hot-switched onto a live session (preserving in-flight nodes on
  their starting snapshot and rolling back in `<1ms` on unhandled hook or template faults). `Watchdog` supervises
  faithful execution within the active session (branch nudges, synthesis/direction requests, and empirical
  `knowledge_base/` curation), whereas evolving a workflow directory upgrades working architecture
  (`effective_team_roles`, `explorer_quota_cap`), mechanisms (`validate_direction_submission`,
  `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission`, `extra_role_tools`,
  `effective_watchdog_interval_seconds`, sibling `.py` modules, `.j2` overlays, and `knowledge_base/`), and harness/turn
  mechanics (`harness`, `model`, `effort`, `max_subagents`, `role_conversation_reset_tokens`) without maintaining a
  parallel meta state machine or special manifest wrapper.
- Keep built-in role prompts grounded in first-principles reasoning rather than illustrative examples from discussion:
  never hard-code named optimization recipes, fixed trick catalogs, or a single analytical formula as exhaustive review
  or exploration criteria, as prescriptive examples anchor and narrow downstream agent creativity.
- Respect workflow SDK contracts: register every role in `BaseWorkflow.agent_roles`, accept
  `(self, agent_name, workgroup, agent_config, *, workflow)` in `BaseAgent` subclasses, and set `self.system_prompt`
  in `__init__` before the scheduler starts the native pane. Bind private tool dependencies with `register_agent_tool`
  and guard step submissions with `BaseAgent.require_tool_submission`.
- Validate inputs at the owning boundary (`cli/validation.py`, Pydantic submission models, or MCP tool handlers
  raising `ToolError`). Catch only errors the caller can handle; do not mask broken invariants with silent defaults.
- Use `from loguru import logger` configured via `logging.py` for Python diagnostics. Keep normal command outputs on
  stdout and usage errors on stderr.
- Keep cross-platform stdio, process, and packaging boundaries explicit: configure Python entry points and subprocess
  text pipes as UTF-8 (`configure_utf8_stdio()`, `encoding="utf-8"`) so piped CLI output and embedded TUI panes never
  fall back to legacy Windows codepages (`cp1252`/`cp936`) when `PYTHONUTF8` is unset; keep Windows hook/status-line
  commands quote-free, background control subprocesses windowless (`CREATE_NO_WINDOW`), and headless CLI trees bound to
  a Job Object; and keep `MANIFEST.in`, `[tool.setuptools.package-data]`, `setup.py` `data_files`, and CI path filters
  synchronized whenever adding templates, companion scripts, or compile-time Rust assets (`include_bytes!`, such as
  `docs/assets/*.png`).
- Keep only genuine top-level entry points and shared configuration (`main.py`, `__main__.py`, `config.py`,
  `logging.py`, `__init__.py`) at `src/forersi/`; group subsystem modules into cohesive subpackages (`cli/`,
  `sessions/`, `workflow_runtimes/`, `rsi_workflows/`, `agent_runtimes/`, `reporting/`, `ui/tui/`).
- Order every module and class from the primary flow downward: place state-owning classes and main entry/orchestration
  methods first so low-level helpers, SQL mappers, rollback routines, coordinate math, and auxiliary UI widgets never
  bury the core logic. Name functions and methods directly without leading underscores (`rollback_failed_launch`, not
  `_rollback_failed_launch`); express public surfaces through explicit `__all__` exports and module layout, reserving
  leading underscores for Python special methods (`__init__`, `__getattr__`) or required third-party framework hooks.
- Add the Apache-2.0 SPDX header to new first-party source and script files. Write clear English docstrings on every
  public function and stage-owning helper stating purpose, caller, outputs/side effects, and invariants—never strip
  substantive docstrings down to bare stubs. Include compact ASCII flow diagrams (`-->`, `+--`, `+->`) in the
  docstrings of multi-stage workflow, subflow, turn-loop, and session-lifecycle functions, and add brief `# Stage:` or
  invariant comments ahead of subtle phase transitions.

## Development Workflow

- Editable installation from the repository root uses `uv tool install --python 3.13 -e .`. Python edits under
  `src/forersi/` apply immediately; re-run `uv tool install --python 3.13 --reinstall -e .` after changing
  `pyproject.toml`, `setup.py`, or Rust files under `terminal/`.
- Each workflow run binds its `--session` name to `<output-dir>/<session>/` (default `./outputs/<session>/`) in the
  user session index while sharing reusable assets across sessions under `--cache-dir` (default `./cache/`). Stopped or
  completed sessions can be inspected via `forersi --session <name>` or resumed via `forersi resume --session <name>`;
  pick a fresh session name for isolated test runs and clean up temporary sessions with `forersi delete --session <name>`.
- Base branches and pull requests directly on `main` unless maintainers specify otherwise. External contributors use forks;
  when opening a PR in the main repository with maintainer write access, use one short-lived branch per PR (no bridge
  or refresh branches) and delete the head branch once merged or closed.
- Keep each PR focused on one responsibility, write Conventional Commit-style English commit messages and PR titles
  (`feat(scope): ...`, `fix(scope): ...`, `refactor(scope): ...`, `docs: ...`, `ci: ...`, `chore: ...`), and format PR
  descriptions with [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) or
  [.github/PULL_REQUEST_TEMPLATE_zh.md](.github/PULL_REQUEST_TEMPLATE_zh.md) (keeping `TLDR`, `Purpose`, and
  `Validation`, removing inapplicable sections, separating motivation from implementation details, and reporting only
  commands and environments that actually ran without raw log dumps). Never commit credentials, personal absolute
  paths, or local runtime outputs and caches (`outputs/`, `cache/`, `build/`, `dist/`).

## Documentation Principles

Write documentation for the final-state user or developer, organized with headings, clear paragraphs, lists, code
blocks, and tables. Do not use bold emphasis.

Give each document a single responsibility instead of piling caveats onto reference pages:

- `README.md` / `README_zh.md`: Project overview and one clean default Quick Start path.
- `docs/guide.md` / `docs/guide_zh.md`: Task authoring, workflow concepts, team tuning, and interpreting results.
- `docs/cli.md` / `docs/cli_zh.md`: Concise command, flag, and session lifecycle reference.
- `docs/workflows.md` / `docs/workflows_zh.md`: Workflow runtime architecture, `DefaultWorkflow`, and custom SDK guide.
- `CONTRIBUTING.md` / `CONTRIBUTING_zh.md`: Editable setup, package map, verification, distribution builds, and PRs.
- `docs/code-style.md` / `docs/code-style_zh.md`: Module layout, core-logic-first ordering, docstrings, ASCII flow
  diagrams, error handling, and documentation standards.
- `docs/ci-cd.md` / `docs/ci-cd_zh.md`: End-to-end session verification (`verify_e2e.py`), single-job CI check, and
  multi-platform wheel/sdist CD architecture.

Write direct, self-explanatory plain language and eliminate redundancy across conversations, documentation, prompts,
task files, comments, and PR descriptions:
- Never invent numbered slogans, insider shorthand, metaphorical labels, or academic buzzwords (such as
  "three-yardstick", "three-gate", "forensic x-ray", "isomorphic substrate", or "counterfactual replay") when plain
  everyday words state the exact meaning on first read.
- State each fact or rule once in its single owning section (linking rather than repeating it elsewhere), subtract
  overlapping clauses and nested parenthetical piles when editing so revisions get shorter and clearer rather than
  longer, and avoid defensive disclaimers or machine-like phrasing.
- Keep English and `_zh.md` files aligned in behavior, commands, flags, API names, and paths while writing natural,
  idiomatic prose in each language.

## Validation, Testing, and Two-Pass Review

Follow [docs/ci-cd.md](docs/ci-cd.md) for testing and CI/CD discipline: keep verification coarse-grained, necessary, and
concise. Compare sibling workflows and verification targets in the repository/monorepo before designing new automation.
Verify one unified end-to-end session lifecycle (`forersi` CLI, `forersi-terminal` workspace, loopback MCP,
`ExplorationPool`, `report.md`, `Work progress`, and teardown) rather than splitting into multiple synthetic sessions or
preflight file/symbol-existence checks. Keep routine CI on a single Linux job reusing warm caches (reserving multi-OS
matrices for release CD), never invoke paid external LLM APIs in automated tests or CI, never add micro-unit tests or
mocks, and do not add permanent CI jobs, matrices, or blocking merge checks without maintainer review. Before modifying
CI/CD, packaging, or cross-platform runtime paths—or cutting a release—check recent failed Actions runs
(`gh run list --status failure`) and prior Windows/macOS bugfix PRs so solved platform traps are not reintroduced, and
dry-run multi-platform builds via `release.yaml` (`workflow_dispatch`) before pushing an immutable `vX.Y.Z` tag on
`main`.

Before reporting completion or committing, perform two full review passes over the final diff:

1. Functional pass: Trace end-to-end startup, concurrency, cancellation, error handling, session cleanup, and
   producer-consumer contracts across Python, MCP tools, terminal panes, and documentation—explicitly auditing
   OS-invariant process/descriptor teardown order (such as snapshotting process trees before closing PTY/pipe master
   descriptors that deliver kernel `SIGHUP` and PID-1 reparenting), clean-room tool fallbacks when optional developer
   CLIs are absent from `PATH`, and UTF-8 / Windows `.cmd` / Job Object boundaries so cross-platform defects are
   prevented locally without relying on physical target machines.
2. Structural deletion and maintainability pass: Challenge unit and job counts first—collapse redundant workflows, CI
   jobs, stages, synthetic test sessions, or shell wrappers into the smallest cohesive implementation, eliminate paid
   API or unnecessary matrix spend, and check ownership boundaries, API minimalism, naming, docstrings, link accuracy,
   bilingual alignment, and repository hygiene.

Run the checks covering your changes locally before pushing or opening/updating a PR and report the actual results:

- `pre-commit run --all-files` (enforces 3-OS `Linux` + `macOS` + `Windows` `cargo clippy --tests` parity whenever `terminal/` changes)
- Clean-room packaged wheel verification matching CI (`uv build --wheel --out-dir dist && uvx twine check --strict dist/*.whl` followed by `cd /tmp && uv run --isolated --no-project --python 3.13 --with <repo>/dist/*.whl python -P <repo>/scripts/verify_e2e.py`, which strips ambient developer `PATH` entries inside the sandbox)
- `forersi --help` and `forersi --version`, plus end-to-end execution of any additional CLI commands, workflow loading paths, or session actions affected by the change

## Review Guidelines

When reviewing pull requests, treat violations of the following repository invariants as actionable review findings (skip vendored crates under `terminal/vendor/`):

- Architecture and dead code: Flag ForeRSI logic placed in `terminal/vendor/`, domain-specific policy placed in `workflow_runtimes/`, low-necessity hooks or patchwork flags, workflow-loading changes that break standalone-directory / live-switch symmetry or introduce parallel meta state machines, legacy compatibility shims, duplicated parsers/helpers, unused symbols or translation strings, and superseded code paths not deleted with their consumer.
- Ordering, naming, and headers: Flag helpers or auxiliary widgets placed above a module's primary class or entry point, leading-underscore names (`_foo`) on functions/methods/classes/globals, missing Apache-2.0 SPDX headers on new first-party files, and PR/chat history left in comments or docstrings.
- Prompts, docs, and tests: Flag coined buzzwords, numbered slogans, insider shorthand, or opaque metaphors where plain everyday language states the exact meaning; duplicated explanations or nested parenthetical walls stuffed into existing sentences; repetitive or multi-thousand-character run-on prompt blocks; prompt/context changes that unnecessarily inflate token spend or route analytically/offline-resolvable checks onto expensive live experiments; bold emphasis (`**...**`) in Markdown docs; user-visible doc edits missing their paired `*_zh.md` / English update; and micro-unit tests, mocks, or paid external API calls in automated tests/CI.
