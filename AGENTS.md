<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Agent Guide

`AGENTS.md` is the shared repository guide for coding agents working on ForeRSI; `CLAUDE.md` imports it directly.

- When developing or modifying ForeRSI itself (its source code, workflows, terminal, scripts, or documentation), read [CONTRIBUTING.md](CONTRIBUTING.md), [docs/code-style.md](docs/code-style.md), [docs/ci-cd.md](docs/ci-cd.md), [README.md](README.md), and [docs/workflows.md](docs/workflows.md) before planning or editing.
- When running inside a ForeRSI session as a workflow role (`Coordinator`, `Explorer`, `Checker`, `Experimenter`, `Watchdog`, `Supervisor`, or custom role) executing an external task, follow your role prompt and task file directly without reading ForeRSI's own repository docs or source code unless the task itself modifies ForeRSI.
- Active development targets the `main` branch.

## Core Principles

Act as an owner of ForeRSI across its three layers: Layer-1 task execution, Layer-2 workflow evolution on the same runtime (treating a target workflow directory as `#0` and delivering `mature` workflow directories runnable via `--workflow <dir>` or live hot-switch), and Layer-3 core infrastructure. Read prior history, CI failures, and saved session postmortems upfront so past pitfalls are not repeated.

### Four-Step Iteration Loop

Before editing code, revising prompts, or launching expensive runs, iterate in four steps rather than patching symptoms or piling up rigid rules:

1. Audit full primary records first: inspect complete raw agent transcripts (never relying on `report.md` summaries first or tail-only lines), primary timelines, per-role/node cost breakdowns, and runtime code end to end to expose why breakthroughs stay incremental and where minutes, turns, and tokens leak.
2. Define a high-velocity, low-cost ideal working state from minute 0 to delivery:
   - Survey and adopt the strongest permissible open-source code, packages, upstream branches/PRs, published model/drafter artifacts, and community solutions as your starting floor—never working in isolation on `#0`'s initial setup and never treating community SOTA as your ceiling, since the only real ceiling is the irreducible physical and mathematical floor of the problem.
   - Challenge legacy compromises in existing systems to design original algorithms, data/state representations, execution architectures, or faster experimentation setups. Isolate one clear thesis per branch without silently downgrading in-node to shallow tweaks, and route standardized `"reference"` fast screens and `"valid"` benchmarks asynchronously to `Experimenter`.
   - Require the lead `Experimenter` at minute 0 (`study_framework`) to execute and debug host locks, warm-reuse/probe tools, and progressive light-to-heavy evaluation flows live end to end before Wave 1 begins.
   - Coordinate across `global`, `workgroup`, and `member` message scopes without polluting blind `Checker` audits, and preserve one continuous warm conversation across the lifetime of every stateful working role (`Explorer`, `Experimenter`, `Watchdog`, `Supervisor`).
   - Unify `mature` (`publish=true`) across all roles as any verified, clean, inheritable milestone checkout—whether it sets a new `"valid"` metric record (`adopted_conditions=[...]`) or lands a verified component/architectural foundation or reusable `shared/` turnaround upgrade (`adopted_conditions=[]`, keeping its checkout alive for multi-parent synthesis without overwriting `best_value`)—paired with strict `Checker` bounce (`approved=false`) on fixable regressions, silent fallbacks, or scratch clutter. Merge complementary `mature` leaves promptly and require `Checker` across Layer 1 and Layer 2 to perform quantitative causal verification plus forward logical prediction across unseen boundaries, merge interactions, and full-timeline dynamics.
3. Enforce the three-way ownership split:
   - Fix deterministic mechanics in workflow/runtime code: in-place survival across transient network/API blips without marking agents `FAILED` or wiping memory, continuous working-role sessions without cross-node resets or destructive scope stashes, event-driven process-exit wakeups without short polling loops, and non-throttling queue capacities. Sweep all symmetric paths (`run`, `attach`, `standby`, `resume`; running and dormant panes; horizontal and vertical controls) in one pass rather than adding word/line/retry caps or script kill thresholds.
   - Keep prompts strictly principle-level: state timeless invariant boundaries and driving objectives rather than hard-coding one incident's tactics, disguised synonym menus, magic numbers, or partial-reading shortcuts. Place domain ecosystem and companion-tool references in `knowledge_base/`, and verify every general prompt rule transfers unchanged to an unrelated task domain.
   - Empower autonomous workflow self-repair: when runs hit environment noise, sluggish evaluation loops, repeated faults, idle polling, or conservative stagnation, roles (`Experimenter`, `Explorer`, `Watchdog`) must upgrade shared `shared/` infrastructure, bottleneck profiles, and team quotas/queues on the fly.
4. Adversarially forward-simulate before shipping: ask what perverse or conservative incentives appear if agents follow the design literally and what gap still blocks fast iterations toward theoretical limits, subtracting stacked rules against primary evidence before execution.

### Runtime Boundaries and Live Supervision

Keep runtime invariants deterministic (isolation, atomic leases, persistence, budgets) while leaving research and scheduling judgment to models:

- `Experimenter`s assess pre-run expected frontier gains, prune low-ceiling or duplicate queue items, and self-select from the pending queue without static Python dispatch formulas.
- `Watchdog` treats `task_file` as the sole hard constraint boundary (never inventing extra route bans or declaring open sub-goals closed), runs full-arc diagnostics and external primary literature/code searches, rejects bad queue items, rebalances role/model quotas, curates `<session>/knowledge_base/` directly on disk, and schedules its own next wakeup (`next_review_after_seconds` / `wake_after_settled_nodes`, refraining only from editing in-flight candidate checkouts).
- Outer-loop workflow evolution assumes full inner runs are scarce (`1–3` runs).

When supervising live `outputs/` runs—or operating as Layer-2 `rsi-default` (`Supervisor` + `Checker`)—act as a skeptical technical lead:

- Outcome-first skepticism and zero preset target caps: never set or honor an artificial numeric whole-task target cap on `#0`; push continuously toward hardware and theoretical limits. Diagnose low-yield parameter spinning or unfixed evaluation drag immediately rather than continuing to observe.
- Evaluation ruler skepticism and zero survivorship-bias pollution: treat benchmark scripts, timeouts, drain grace periods, log regexes, and free-VRAM cutoffs on `#0` and early nodes as suspect code. Require completed request/sample/token parity vs `#0` for `status="valid"` (reserving `"reference"` strictly for intentional fast screens) so truncated canonical runs are recorded or invalidated via `invalidate_measurements` as `status="failed"` (`value=None`) and never pollute `best_value` or `best_reference_value`; if an inner session's `ExplorationPool` is already poisoned by a broken `#0` ruler, stop it after landing the workflow fix and relaunch cleanly.
- Single-component ablation, shared tooling, and resource balance: verify cheap offline checks and single-component A/B benchmarks before long evaluations; standardize diagnostic probes, parity verifiers, fixtures, and server/eval harnesses as capability-named, `--workspace`-parameterized `shared/` modules and `shared_cache` assets; bank verified metric wins and `adopted_conditions=[]` stepping stones into `mature` promptly; scope negative findings strictly to tested assumptions; balance `Explorer`-to-`Experimenter` quotas against hardware utilization (`experiment_unit_seconds / (elapsed_seconds * total_units)`); and never reduce Layer-2 evolution to static AST/regex linters.

### Effectiveness, Efficiency, and Cost

Evaluate runtime, workflow, prompt, and verification decisions jointly across three axes:

- Effectiveness: prioritize root-cause mechanisms, sound attribution (separating idea, implementation, measurement, and environment faults), and cohesive synthesized deliverables over marginal tweaks.
- Efficiency: maximize substantive gain per wall-clock hour via layered pre-screening (analytical bounds, predictive/trace replay, warm in-process reuse, progressive canary-to-full cascades) and orthogonal multi-agent concurrency without queue stalls or duplicate collisions.
- Cost (tokens, compute, and local disk): treat LLM tokens, experimental compute, and local SSD space as scarce budgets. Keep prompts and cross-turn contexts compact, read transcripts and records on demand, preserve prompt-cache locality, and drive `Watchdog` (`3600s` default) and outer `Supervisor` (`1800s` default) oversight via event-driven milestone/anomaly wakeups that skip zero-change ticks at zero LLM cost. Resolve offline-verifiable questions before spending hardware time. Provision workspaces via copy-on-write clones (`APFS clonefile` / Linux `reflink`) or shared Git object stores without duplicating bulky repos or weights into per-node checkouts, archive diffs to `workspace.patch` and reclaim inactive checkouts promptly, keep Rust dev/test debug profiles lean, and clean transient `debug`, cross-compile, and scratch trees immediately after verification.

## Architecture and Ownership Boundaries

Trace the complete execution and cleanup path across owning modules before editing:

- `src/forersi/cli/`, `main.py`: CLI argument parsing, validation, and top-level command dispatch. Keep argument parsing separate from runtime execution.
- `src/forersi/sessions/`: Detached workflow host startup and resume/standby orchestration (`host.py`), per-session file locks, and SQLite-backed session storage bindings (`manager.py`: `list`, `stop`, `delete`).
- `src/forersi/workflow_runtimes/`: Workflow-neutral discovery and loading (`loader.py`: AST-based discovery of self-declared `workflow_name` classes under `src/forersi/workflows/`, `forersi.workflows` entry points, workflow directories containing `workflow.py`, `<file.py>[:ClassName]`, and `module:ClassName` targets), scheduling, workgroups, step tool tracking, subworkflow bindings, zero-idle-token session monitoring, knowledge-tree diffs, CoW workspace provisioning, shared cache, and session stores (`BaseWorkflow`, `TaskPoolWorkflow`, `LeadCheckerPoolWorkflow`, `BaseCoordinatorAgent`, `SharedCache`, `SubworkflowBinding`, `SubworkflowResult`, `SessionMonitor`, `SessionSnapshot`, `KnowledgeTreeDiff`, `WorkflowRunner`, `BaseAgent`, `Workgroups`, `AgentScheduler`, `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`). Do not place workflow-specific prompts or role policies here.
- `src/forersi/workflows/`: Built-in workflows partitioned into three orthogonal categories, each self-declaring its `workflow_name`:
  - `workflows/task/`: problem-solving task workflows (`TaskDefaultWorkflow`, `--workflow task-default`, in `workflows/task/default/`; `TaskInferenceWorkflow`, `--workflow task-inference`, in `workflows/task/inference/`).
  - `workflows/rsi/`: outer-loop workflow evolution (`RsiDefaultWorkflow`, `--workflow rsi-default`, in `workflows/rsi/default/`).
  - `workflows/sidecar/`: companion subworkflows runnable both attached under `<session>/subworkflows/<name>/` and standalone via `--workflow <name> --reference <session>` (`SidecarCheckerWorkflow`, `--workflow sidecar-checker`; `SidecarWatchdogWorkflow`, `--workflow sidecar-watchdog`; `SidecarKnowledgeWorkflow`, `--workflow sidecar-knowledge`).
- `src/forersi/agent_runtimes/`: Thin adapters over native agent CLIs (`pi`, `codex`, `claude_code`, `antigravity`), authentication and installation checks, cross-harness token usage and model pricing (`usage.py`, `usage_store.py`, `pricing.py`, `<adapter>/usage.py`), and the loopback MCP tool host (`tool_mcp.py`, `tool_stdio.py`). Keep harness-specific flags, transcripts, and turn hooks inside each adapter.
- `src/forersi/reporting/`: Live `report.md` and `explorations/frontier_brief.md` rendering, baseline comparisons, and progress charts.
- `src/forersi/ui/tui/`: Terminal workspace orchestration (`TuiRunner`) and the Textual `Work progress` viewer. Viewers read session stores without mutating workflow state.
- `src/forersi/utils/`: Cross-cutting utilities including layered Jinja2 prompt mounting (`prompt_renderer.py`) and cross-platform process lifecycle helpers (`process.py`).
- `terminal/`: Built-in Rust terminal multiplexer and workspace server. `terminal/vendor/` holds vendored upstream crates and patches; never place ForeRSI-specific logic in vendored trees.

## Code and Design Principles

### End-to-End Structure and Minimalism

- Design execution flows and module ownership upfront across Layer 1, Layer 2, and Layer 3: map data, state, and control flow from entry to completion before coding, give every lifecycle and state transition a single owner, and never stack monkey-patches, wrapper shims, flat monolithic files, or appended prompt walls. Enforce structural elegance during independent `Checker` reviews across Layer 1 (`publish=true`) and Layer 2 (`promote_candidate` / `finish`).
- Reject low-utility scaffolding: being wired into call sites, `__all__`, and tests only proves reachability, not value. Walk through execution top-down and delete static preflight suites, mock template renderers, regex/threshold digest layers, custom revision stores, and duplicated lifecycle plumbing for errors that real execution surfaces immediately or for context agents read directly from primary files.
- Check historical rationale before editing: inspect `git log` (`-L` / `-S`), prior PRs, and saved session records before modifying or deleting code so real runtime, platform, CLI, entitlement, numerical, storage, and TUI invariants remain protected.
- Keep boundaries clean and shim-free: keep `workflow_runtimes` workflow-neutral and `agent_runtimes` thin over native CLIs; expose public SDK symbols lazily via `src/forersi/__init__.py`; delete superseded symbols with no consumer; and bind CLI aliases (`forersi`, `fore-rsi`, `frsi`) solely in `pyproject.toml`.

### Workflow Packages, Hot-Switching, and Minimal MCP Surface

- Partition workflow packages cleanly from a blank slate: place multi-role workflow code under `agents/<role>/{agent.py,tools.py}`, `subflows/` (separating worker-pool scheduling/failover such as `explorer_pool.py` and `experimenter_pool.py` from domain business flows), `prompts/`, and `knowledge_base/`, with each workflow class self-declaring `workflow_name` for automatic `loader.py` discovery.
- Preserve standalone and hot-switch symmetry: `RsiDefaultWorkflow` (`Coordinator`, `Supervisor`, `Checker`) treats a read-only workflow directory as `#0` and produces `mature` candidate directories (`workspaces/<id>-<name>/`) that run identically via `--workflow <dir>` and via live hot-switch (archiving prior workflows under `runtime/workflow_archive/`, keeping in-flight nodes on their starting snapshot, and rolling back in `<1ms` on hook or template faults). When continuing from `--reference`, seed `#0` directly from the strongest verified node (reconstructing reclaimed checkouts from `workspace.patch` and skipping redundant `#0` re-benchmarking). Keep companion `sidecar-watchdog` focused on active-session `observe` reports/nudges and blind-`Checker`-verified `intervene` actions while workflow-directory evolution upgrades roles, validation hooks, `.py`/`.j2` modules, `knowledge_base/`, and harness/model settings without a parallel state machine.
- Keep MCP tools minimal: agents already have native Bash, file tools, and Python. Register MCP tools only for transactional workflow state transitions, cross-workgroup wakeups, and shared SQLite/JSON store writes—never wrap CLI commands, `runtime/.workflow-switch` control files, `knowledge_base/` Markdown edits, file copies, or log inspection in MCP tools.

### Role Prompts, SDK Contracts, and Code Style

- Author coherent, backend-agnostic role prompts: never append contradictory exception clauses to the end of a prompt—rewrite the owning contract once consistently across collaborating roles (`Explorer`, `Checker`, `Experimenter`, `Watchdog`, `Supervisor`) and delete superseded text. Keep durable role identity, file layout, and hard state contracts in prompt-cached `system.j2`, and re-anchor the 2–3 governing timeless principles in plain sentences at the submission boundary of each `<step>.j2` prompt. Pass primary file paths backed by a scope-filtered 1-line `<session>/shared/` index rather than truncated inline excerpts, preserve continuous working-role conversations (`AgentTransientTurnError` in-place recovery and `pending_tool_refresh` reconnects; `reset_conversation()` only for blind `Checker` audits), and never hard-code harness filenames, target-engine endpoints, or named optimization recipes into general prompts or cross-harness helpers.
- Follow workflow SDK, validation, and logging contracts: register roles in `BaseWorkflow.agent_roles`, accept `(self, agent_name, workgroup, agent_config, *, workflow)` in `BaseAgent` subclasses, set `self.system_prompt` in `__init__`, pre-declare single-submission schemas in `BaseAgent.step_models`, and guard multi-call role tools with `register_agent_tool` and `BaseAgent.require_tool_submission`. Validate inputs at owning boundaries (`cli/validation.py`, Pydantic models, MCP handlers raising `ToolError`) without masking broken invariants via silent defaults. Use `from loguru import logger` via `logging.py`; write normal command output to stdout and usage errors to stderr.
- Keep cross-platform and packaging invariants explicit: enforce UTF-8 stdio and subprocess pipes (`configure_utf8_stdio()`, `encoding="utf-8"`), keep Windows hook commands quote-free with windowless background subprocesses (`CREATE_NO_WINDOW`) and Job Object binding, and synchronize `MANIFEST.in`, `[tool.setuptools.package-data]`, `setup.py` `data_files`, and CI path filters whenever adding templates, scripts, or compile-time Rust assets (`include_bytes!`).
- Organize modules top-down with clear naming and docstrings: keep only top-level entry points and shared config (`main.py`, `__main__.py`, `config.py`, `logging.py`, `__init__.py`) at `src/forersi/`; place state-owning classes and main orchestration flows at the top of each module ahead of helpers; name functions and methods without leading underscores (using `__all__` for public exports and reserving leading underscores for Python special methods or third-party framework hooks); add the Apache-2.0 SPDX header to new first-party source and script files; and write clear English docstrings with compact ASCII flow diagrams (`-->`, `+--`, `+->`) on multi-stage lifecycle and workflow functions.

## Development Workflow

- Editable setup: install from the repository root with `uv tool install --python 3.13 -e .`. Python edits under `src/forersi/` take effect immediately; re-run `uv tool install --python 3.13 --reinstall -e .` after changing `pyproject.toml`, `setup.py`, or Rust files under `terminal/`.
- Session lifecycle: each run binds `--session <name>` to `<output-dir>/<session>/` (default `./outputs/<session>/`) while sharing reusable assets under `--cache-dir` (default `./cache/`). Inspect stopped sessions via `forersi --session <name>`, resume via `forersi resume --session <name>`, and remove temporary test sessions via `forersi delete --session <name>`.
- Branches, commits, and pull requests: branch directly from `main` using one short-lived branch per PR and delete the head branch once merged. Use Conventional Commit titles (`feat(scope): ...`, `fix(scope): ...`, `refactor(scope): ...`, `docs: ...`, `ci: ...`, `chore: ...`) and format PR bodies with [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md) or [.github/PULL_REQUEST_TEMPLATE_zh.md](.github/PULL_REQUEST_TEMPLATE_zh.md) (`TLDR`, `Purpose`, `Validation` with actual commands run). Never commit credentials, personal absolute paths, or local runtime directories (`outputs/`, `cache/`, `build/`, `dist/`).

## Documentation Principles

Write documentation for the final-state user or developer using headings, clear paragraphs, lists, code blocks, and tables. Do not use bold emphasis.

Give each document a single responsibility:

- `README.md` / `README_zh.md`: Project overview and one clean default Quick Start path.
- `docs/guide.md` / `docs/guide_zh.md`: Task authoring, workflow concepts, team tuning, and result interpretation.
- `docs/cli.md` / `docs/cli_zh.md`: Concise command, flag, and session lifecycle reference.
- `docs/workflows.md` / `docs/workflows_zh.md`: Workflow runtime architecture, built-in task/RSI/sidecar workflows, and custom SDK guide.
- `tasks/*.md` / `tasks/*_zh.md`: Human-readable task templates stating only task goals, evaluation rules, resource/time budgets, team sizing, and runnable commands—free of built-in default echoes, internal schema keys, MCP tool/stage names, or short-interval polling overrides.
- `CONTRIBUTING.md` / `CONTRIBUTING_zh.md`: Editable setup, package map, verification, distribution builds, and PRs.
- `docs/code-style.md` / `docs/code-style_zh.md`: Module layout, top-down ordering, docstrings, ASCII flow diagrams, error handling, and documentation standards.
- `docs/ci-cd.md` / `docs/ci-cd_zh.md`: Unified end-to-end verification (`verify_e2e.py`), single-job Linux CI, and multi-platform release CD.

Keep prose direct, readable, and native in every language:

- Lead human-facing titles, summaries, node proposals/reports, and knowledge entries in plain everyday words stating what is slow or broken, what changed, and why it helps—explaining domain terms briefly on first mention and placing low-level symbols in technical subsections below.
- Never invent numbered slogans, insider shorthand, or metaphorical buzzwords when direct everyday words state the exact meaning.
- State each fact or rule once in its single owning section, keep internal implementation details out of top-level `README`s, and subtract overlapping clauses and nested parentheses on every edit so text gets shorter and clearer.
- Write English and `_zh.md` files natively in each language rather than translating sentence by sentence: keep behavior, commands, flags, API names, and paths aligned while writing `_zh.md` in natural, idiomatic Chinese short sentences without English-syntax translationese.

## Validation, Testing, and Two-Pass Review

Follow [docs/ci-cd.md](docs/ci-cd.md): verify one unified end-to-end session lifecycle (`forersi` CLI, `forersi-terminal` workspace, loopback MCP, `ExplorationPool`, `report.md`, `Work progress`, and teardown) on a single warm-cached Linux CI job without synthetic test-session splits, static file/symbol preflights, mocks, micro-unit tests, or paid external LLM API calls. Check recent failed CI runs (`gh run list --status failure`) and prior platform PRs before touching CI/CD, packaging, or OS boundaries, and dry-run multi-platform builds via `release.yaml` (`workflow_dispatch`) before pushing an immutable `vX.Y.Z` tag.

Before reporting completion or committing, execute two full review passes across complete owning modules (never relying on diff-only reading or directory-filtered searches):

1. Functional, schema, and cold-branch pass: read complete owning modules, Pydantic/dataclass schemas across state transitions (`--reference` `#0` promotion, multi-stage iteration, live hot-switch), and repo-wide callers across code, prompts, tasks, and docs (`rg` from the repo root). Trace cold threshold branches, `except`/`finally` rollbacks, dict `.keys()` vs `.values()` iterations, concurrent file rotations, cross-platform teardown order, clean-room fallbacks, and UTF-8 / Windows `.cmd` / Job Object boundaries, backed by 3-OS `uvx ty check` (`darwin`, `linux`, `win32`).
2. Outcome, structural deletion, and maintainability pass: walk through execution top-down to confirm every module and branch solves a real bottleneck; verify `git log` and PR history on modified or deleted paths so solved platform, harness, storage, and TUI invariants hold; collapse duplicated plumbing, workflows, stages, or wrappers into one clean owner; and check API minimalism, naming, docstrings, links, clean `README`s, bilingual alignment, and disk/repo hygiene.

Always pass local static checks, affected Rust tests, and full local end-to-end verification to green before pushing commits or opening/updating a PR (never using remote CI for trial-and-error pushes or triggering avoidable failure notifications), and report actual results:

- `pre-commit run --all-files` (Ruff lint/format, 3-OS `ty check`, and 3-OS `cargo clippy --tests` parity)
- Clean-room packaged wheel verification matching CI (`uv build --wheel --out-dir dist && uvx twine check --strict dist/*.whl` followed by `cd /tmp && uv run --isolated --no-project --python 3.13 --with <repo>/dist/*.whl python -P <repo>/scripts/verify_e2e.py`)
- `forersi --help` and `forersi --version`, plus end-to-end runs of any CLI commands, workflow loaders, or session actions affected by the change

## Review Guidelines

When reviewing pull requests, treat violations of the following invariants as actionable findings (skip vendored crates under `terminal/vendor/`):

- Architecture and boundaries: ForeRSI logic placed inside `terminal/vendor/`; workflow-specific policy or field names leaked into `workflow_runtimes/` or `agent_runtimes/`; worker-pool scheduling coupled into domain subflows; scattered flat files in multi-role workflow packages; hardcoded workflow discovery tables instead of self-declared `workflow_name` classes under `workflows/{task,rsi,sidecar}/`; broken standalone-directory vs live-switch symmetry; parallel state machines; or legacy compatibility shims.
- Minimalism and historical invariants: redundant MCP wrappers around native Bash/Python/file operations; low-payoff static preflight, digest, or revision scaffolding; edits or deletions that break solved platform, harness, storage, or TUI invariants; duplicated parsers/helpers; unused symbols or i18n keys; or superseded paths left behind.
- Prompts, conversations, and storage economy: truncated inline file/diff excerpts instead of primary file paths; mid-work conversation wipes on stateful working roles instead of native auto-compaction and in-place reconnects; harness/engine-specific names hard-coded in general prompts; non-CoW full workspace copies where CoW/worktrees apply; or un-reclaimed bulky build/session artifacts.
- Cross-platform, packaging, and docs: non-UTF-8 text pipes, fragile Windows quoting, visible background console windows, unsynchronized package data manifests or CI path filters, missing SPDX headers or multi-stage ASCII flow diagrams, bold emphasis in docs, internal dumps in `README` or `tasks/`, translationese in `_zh.md`, or missing bilingual doc parity.
