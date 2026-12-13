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
session postmortems upfront so past pitfalls are not repeated. Before editing code, revising prompts, or launching expensive runs, iterate in four explicit steps rather than patching
symptoms, adding prompt slogans, or piling up rigid rules:
1. Audit actual working logic, iteration density, time-to-breakthrough, and spend from complete primary records first:
   always inspect full raw agent transcripts (tracing complete working arcs—never relying on secondary `report.md`
   summaries first or restricting inspection to tail lines), primary timelines, per-role/per-node cost breakdowns, and
   runtime code end to end to see why breakthroughs stay conservative and where wall-clock minutes, turns, and tokens
   leak (such as gratuitous conversation resets forcing repeated codebase re-reads, short-interval polling loops, or
   routing every idea straight into slow cold-boot full evaluations).
2. Define a wide-horizon, high-velocity, low-cost ideal working state from minute 0 to delivery: make full use of the
   open community ecosystem wherever task rules allow—actively surveying, adopting, and building directly on top of the
   strongest available open-source code, packages, upstream branches/PRs, published model/data artifacts, and public
   solutions as your starting floor (never working in isolation on `#0`'s initial setup, and never treating community
   SOTA as your ceiling, since the only true ceiling is the irreducible physical and mathematical floor of the problem).
   Once standing on the best usable community advances, challenge the compromises and legacy assumptions that existing
   papers and community systems still accept, and within fixed task invariants and authorized resources design original
   algorithms, data/state representations, execution architectures, or faster experimentation setups (isolating one clear
   thesis per branch, keeping implementation faithful to that thesis rather than silently downgrading in-node to unrelated
   local tweaks, and routing standardized `"reference"` screens and `"valid"` benchmarks asynchronously to `Experimenter`);
   require the lead `Experimenter` at minute 0 (`study_framework`) to execute and debug host locks, warm-reuse/probe
   tools, and progressive light-to-heavy evaluation flows live end to end before Wave 1 begins so high-upside ideas fail
   cheap in seconds while competitive breakthroughs and syntheses enter full canonical benchmarks seamlessly; coordinate
   across `global`, `workgroup`, and `member` message scopes without polluting independent `Checker` blind audits;
   preserve one continuous warm conversation across the lifetime of every stateful working role (`Explorer`,
   `Experimenter`, `Watchdog`, `Supervisor`—never resetting working-role context on unadopted streaks); unify `mature`
   (`publish=true`) once across all roles as any verified, clean, inheritable milestone checkout—whether it sets a new
   `"valid"` metric record (`adopted_conditions=[...]`) or lands a verified component/architectural stepping stone on a
   higher-ceiling foundation or reusable `shared/` turnaround upgrade (`adopted_conditions=[]`, keeping its checkout
   alive for multi-parent synthesis without overwriting `best_value`)—paired with strict `Checker` bounce
   (`approved=false`) on any fixable self-inflicted regression, silent fallback, or scratch clutter; merge complementary
   `mature` leaves promptly into one clean trunk; and require `Checker` across Layer 1 and Layer 2 to perform
   quantitative causal verification plus forward logical prediction across unseen boundary states, merge interactions,
   and full-timeline workflow dynamics.
3. Enforce the three-way ownership split—fix deterministic mechanics in workflow code, keep prompts strictly
   principle-level, and empower autonomous workflow self-repair:
   - Fix deterministic runtime defects directly in workflow/runtime code (in-place survival across transient network/API
     blips without marking agents `FAILED` or destroying their instances and memory, continuous `Explorer` sessions
     without cross-node resets or destructive scope stashes, event-driven process-exit wakeups without hardcoded
     short-interval polling loops, and non-throttling queue capacities) rather than adding word/line caps, forced
     early-second deadlines, brittle script kill thresholds, or retry-count bans; sweep all symmetric paths and sibling
     states (`run`, `attach`, `standby`, `resume`; running and dormant panes; horizontal and vertical controls) in one
     pass.
   - Keep prompts focused on timeless, task- and model-independent working paradigms—stating clear invariant boundaries
     and driving objectives rather than hard-coding one incident's tactics, disguising a concrete example as a list of
     generalized synonyms or sub-direction menus, or prescribing magic numbers and partial-reading shortcuts (placing
     domain ecosystem and companion-tool references in `knowledge_base/`, and verifying every general prompt rule passes
     an unchanged transfer test into an unrelated task domain).
   - Empower autonomous workflow fault-tolerance and closed-loop self-healing: when runs encounter environment noise,
     sluggish evaluation funnels, repeated faults, idle polling, or conservative stagnation, roles (`Experimenter`,
     `Explorer`, `Watchdog`) must diagnose and upgrade shared `shared/` infrastructure, bottleneck profiles, and team
     quotas/queues on the fly so the workflow heals and accelerates itself during execution.
4. Stress-test your own proposed design via adversarial forward simulation before shipping or running: explicitly ask
   "What new failure modes or conservative incentives happen if agents follow this design literally?" and "Are these
   changes genuinely sufficient to sustain fast, high-value iterations toward the problem's theoretical limits at low
   cost, or what gap still remains?"—subtracting stacked rules and closing remaining gaps against primary evidence before
   execution.

Keep runtime boundaries deterministic (isolation, atomic leases, persistence, budgets) while leaving research and
scheduling judgment to models: `Experimenter`s independently assess pre-run expected frontier gains, prune low-ceiling
or duplicate items, and self-select from the pending queue without static Python dispatch formulas; `Explorer`s stay
faithful to one cohesive thesis per node without being rushed into shallow tweaks; `Watchdog` treats `task_file` as the
sole hard constraint boundary (never inventing extra route bans or declaring open sub-goals closed), runs full-arc
diagnostics and external primary literature/code searches rather than tail-only message peeks, rejects bad queue items,
rebalances role/model quotas, curates `<session>/knowledge_base/` directly on disk, and sets its own next wakeup
(`next_review_after_seconds` / `wake_after_settled_nodes`, refraining only from editing in-flight candidate checkouts);
and outer-loop workflow evolution assumes full inner runs are scarce (`1–3` runs).

When supervising live `outputs/` runs—or operating as Layer-2 `rsi-default` (`Supervisor` + `Checker`) without a human
operator—act as a skeptical technical lead rather than a passive status reporter or mechanical checklist checker:
- Outcome-first skepticism and zero preset target caps: never set or honor an artificial numeric whole-task `Expected
  target` cap on `#0`—every run pushes continuously toward physical hardware/theoretical limits. Judge progress by real
  value (improving target metrics, landing a verified faster or cleaner codebase foundation or shared fast-screening
  harness, or ruling out a plausible route with clear quantitative evidence) rather than mechanical node counts; when
  branches genuinely spin in low-yield parameter tweaks or leave obvious evaluation/execution drag unfixed, diagnose
  root causes immediately rather than "continuing to observe."
- Evaluation ruler skepticism and zero survivorship-bias pollution: read benchmark commands, task invocations, wrapper
  and readiness scripts, and raw per-sample artifacts on `#0` and early nodes as suspect code rather than unquestionable
  axioms—questioning every non-fixed timeout, drain grace period, log regex, and free-VRAM cutoff. Require completed
  request/sample/token parity vs `#0` for `status="valid"` (reserving `"reference"` strictly for clean intentional
  fast-screen conditions) so truncated canonical runs—which inflate latency/interactivity percentiles via survivorship
  bias of cancelled heavy work—are recorded or invalidated via `invalidate_measurements` as `status="failed"`
  (`value=None`) and never pollute `best_value` or `best_reference_value`; if an active inner session's
  `ExplorationPool` is already poisoned by a broken `#0` ruler, stop it after landing the workflow fix and relaunch
  cleanly.
- Atomic component ablation, standardized `shared/` tooling, scoped negative bounds, and monotonic `mature` stepping
  stones: verify cheap offline checks and standalone single-component A/B benchmarks run before long evaluations (never
  bundling un-ablated multi-change diffs or falsified `retired` mechanisms, and standardizing diagnostic probes, parity
  verifiers, fixtures, and server/eval harnesses as capability-named, `--workspace`-parameterized `shared/` modules and
  `shared_cache` assets rather than duplicating throwaway per-node scripts), bank verified metric wins
  (`adopted_conditions=[...]`) and verified higher-ceiling component/architectural or `shared/` stepping stones
  (`adopted_conditions=[]`) into `mature` immediately before synthesis, scope negative findings strictly to the tested
  formulation or design assumptions rather than declaring open sub-problems impossible, balance
  `Explorer`-to-`Experimenter` quotas/spend against physical hardware
  (`experiment_unit_seconds / (elapsed_seconds * total_units)`), and never reduce Layer-2 workflow evolution to piling
  up static workspace AST/regex linters.

Evaluate runtime, workflow, prompt, and verification decisions jointly across three axes:

- Effectiveness: prioritize root-cause mechanisms, sound attribution (separating idea, implementation, measurement, and
  environment faults), and cohesive synthesized deliverables over marginal tweaks.
- Efficiency (wall-clock gain rate and scaling): maximize substantive gain per unit wall-clock time (such as step-change
  improvements within a few hours) by compressing agent/experiment feedback loops across multiple tiers—analytical
  bounds and predictive/simulation pre-screening, in-process hot-reload and warm-service reuse, and progressive cascade
  screening before full evaluations—while scaling many-agent concurrency into orthogonal exploration and timely synthesis
  without shared-context bloat, duplicate collisions, or queue stalls.
- Cost: treat LLM tokens and experimental compute as scarce budgets—keep prompts and cross-turn contexts compact, read
  detailed records and transcripts on demand, preserve prompt-cache locality, drive `Watchdog` and outer `Supervisor`
  oversight via event-driven milestone/anomaly wakeups with coarse half-hour-to-hour fallback ceilings (`3600s` inner
  default, `1800s` outer default, skipping zero-change ticks with zero LLM calls rather than few-minute polling loops),
  and resolve analytically or offline-verifiable questions on saved artifacts and zero-hardware call-chain checks before
  spending live hardware time.

## Architecture and Ownership Boundaries

Trace the complete execution and cleanup path across owning modules before editing:

- `src/forersi/cli/`, `main.py`: CLI argument parsing, validation, and top-level command dispatch. Keep argument
  parsing separate from runtime execution.
- `src/forersi/sessions/`: Detached workflow host startup and resume/standby orchestration (`host.py`), per-session
  file locks, and SQLite-backed session storage bindings (`manager.py`: `list`, `stop`, `delete`).
- `src/forersi/workflow_runtimes/`: Workflow-neutral discovery and loading (`loader.py`: AST-based discovery of
  self-declared `workflow_name` classes under `src/forersi/workflows/`, `forersi.workflows` entry points, workflow
  directories containing `workflow.py`, `<file.py>[:ClassName]`, and `module:ClassName` targets), scheduling,
  workgroups, step tool tracking, subworkflow bindings, zero-idle-token session monitoring, knowledge-tree diffs, shared
  reusable cache, and session stores (`BaseWorkflow`, `TaskPoolWorkflow`, `LeadCheckerPoolWorkflow`,
  `BaseCoordinatorAgent`, `SharedCache`, `SubworkflowBinding`, `SubworkflowResult`, `SessionMonitor`, `SessionSnapshot`,
  `KnowledgeTreeDiff`, `WorkflowRunner`, `BaseAgent`, `Workgroups`, `AgentScheduler`, `Task`, `ExplorationPool`,
  `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`). Do not place workflow-specific prompts or role policies here.
- `src/forersi/workflows/`: Built-in workflows partitioned from a blank slate into three orthogonal categories, each
  self-declaring its `workflow_name`:
  - `workflows/task/`: concrete problem-solving task workflows (`TaskDefaultWorkflow`, `--workflow task-default`, in
    `workflows/task/default/`; `TaskInferenceWorkflow`, `--workflow task-inference`, in `workflows/task/inference/`).
  - `workflows/rsi/`: outer-loop workflow evolution (`RsiDefaultWorkflow`, `--workflow rsi-default`, in
    `workflows/rsi/default/`).
  - `workflows/sidecar/`: reusable companion subworkflows runnable both attached under `<session>/subworkflows/<name>/`
    and standalone via `--workflow <name> --reference <session>` (`SidecarCheckerWorkflow`, `--workflow sidecar-checker`,
    in `workflows/sidecar/checker/`; `SidecarWatchdogWorkflow`, `--workflow sidecar-watchdog`, in
    `workflows/sidecar/watchdog/`; `SidecarKnowledgeWorkflow`, `--workflow sidecar-knowledge`, in
    `workflows/sidecar/knowledge/`).
- `src/forersi/agent_runtimes/`: Thin adapters over native agent CLIs (`pi`, `codex`, `claude_code`, `antigravity`),
  authentication and installation checks, cross-harness token usage and model pricing (`usage.py`, `usage_store.py`,
  `pricing.py`, and per-adapter `<adapter>/usage.py`), and the loopback MCP tool host (`tool_mcp.py`, `tool_stdio.py`).
  Keep harness-specific flags, transcripts, and turn hooks inside each adapter.
- `src/forersi/reporting/`: Live `report.md` and `explorations/frontier_brief.md` rendering, baseline comparisons,
  and progress charts.
- `src/forersi/ui/tui/`: Terminal workspace orchestration (`TuiRunner`) and the Textual `Work progress` viewer.
  Viewers read session stores without mutating workflow state.
- `src/forersi/utils/`: Cross-cutting runtime utilities including layered Jinja2 prompt mounting across built-in
  workflow namespaces (`prompt_renderer.py`) and cross-platform process lifecycle helpers (`process.py`).
- `terminal/`: Built-in Rust terminal multiplexer and workspace server. `terminal/vendor/` holds vendored upstream
  crates and patches; do not place ForeRSI-specific logic in vendored trees.

## Code and Design Principles

- Design the end-to-end execution process and module boundaries upfront—applying the exact same architectural elegance
  bar across Layer-1 task codebases, Layer-2 RSI workflow candidates, and Layer-3 ForeRSI infrastructure: before
  writing or editing code or prompts, map out how data, state, and control flow from entry to completion, give every
  lifecycle, resource, default, and state transition a single clear owner, and verify strict necessity before adding any
  hook, state field, stage, tool, or configuration surface. Never rush straight into reactive code edits, monolithic
  flat files, cumulative patch-stacking, runtime monkey-patches, wrapper shims, or appended prompt walls—neither in
  ForeRSI itself, nor in candidate workflows authored by `Supervisor`, nor in task workspaces authored by `Explorer`;
  integrate changes cleanly into cohesive owning modules, delete superseded paths as you evolve, and enforce process
  clarity and structural elegance during independent `Checker` reviews across both Layer 1 (`publish=true`) and Layer 2
  (`promote_candidate` / `finish`).
- Reject low-utility, over-specialized, high-maintenance scaffolding—and never equate "has callers or tests" with
  "worth keeping": being wired into call sites, `__all__`, and test suites only proves code executes, not that it adds
  real value. Review cleanliness by walking through the end-to-end execution logic top-down rather than relying on
  mechanical dead-symbol scans: ask what concrete problem each module, hook, state field, check, or persisted artifact
  solves, and verify it earns its maintenance cost with clear, general payoff on task quality, iteration speed, or
  token/compute cost. Do not keep or build bespoke static preflight suites, mock template renderers, heuristic
  regex/threshold digest layers, custom revision stores, workflow-specific sidecar files, or duplicated lifecycle
  plumbing for errors that real execution already surfaces immediately or for context agents read directly from primary
  files.
- Check historical rationale before modifying existing code: before editing, refactoring, replacing, or deleting
  existing code, inspect `git log` (`-L` / `-S`), prior pull requests, and saved session records to understand why the
  current code was written that way and what concrete failure scenario or constraint it addressed. Preserve real
  runtime, platform, CLI-capability, entitlement, numerical, storage, and TUI invariants (or fold them into a cleaner
  owning boundary) so solved bugs are never reintroduced, while removing scaffolding whose failure mode is speculative
  or already handled cleanly by real execution.
- Keep `workflow_runtimes` workflow-neutral and `agent_runtimes` thin over native CLIs. Expose public SDK symbols
  lazily through `src/forersi/__init__.py`, delete superseded code, fields, or helpers with no consumer, and do not add
  legacy module, config, or protocol compatibility shims (bind CLI aliases `forersi`, `fore-rsi`, and `frsi` solely in
  `pyproject.toml`).
- Design directory topology, workflow categories, and reusable capabilities from a blank slate rather than anchoring on
  legacy central packages: when decomposing or adding a reusable capability (such as companion `Checker` verification,
  `Watchdog` supervision, or `Knowledge` curation), step back to zero, partition top-level orthogonal categories cleanly
  (`src/forersi/workflows/{task,rsi,sidecar}/`), let each workflow class self-declare its own `workflow_name` discovered
  automatically by `loader.py` (never maintaining hardcoded name-to-module tables), and give each responsibility a single
  authoritative owner—deleting superseded embedded role loops instead of leaving bridge glue or dual parallel state
  machines behind. `RsiDefaultWorkflow` (`--workflow rsi-default` in `workflows/rsi/default/`) is an ordinary 3-role
  workflow (`Coordinator`, `Supervisor`, `Checker`) operating on a read-only workflow source directory as its `#0`
  codebase and producing `mature` candidate workflow directories (`workspaces/<id>-<name>/` containing `workflow.py`,
  optional `agents/` / `subflows/` / sibling `.py` modules, `prompts/`, and `knowledge_base/`). Organize multi-role
  workflow packages cleanly into `agents/<role>/{agent.py,tools.py}`, `subflows/` (separating worker-pool
  scheduling/failover such as `explorer_pool.py` / `experimenter_pool.py` from domain business flows), `prompts/`, and
  `knowledge_base/` rather than scattering flat files across the workflow root. Any
  candidate workflow directory must run identically standalone via `--workflow <dir>` and when hot-switched onto a live
  session (archiving the prior inner workflow under `runtime/workflow_archive/`, preserving in-flight nodes on their
  starting snapshot, and rolling back in `<1ms` on unhandled hook or template faults). When starting or continuing a
  task from prior sessions (`--reference`), seed `#0` directly from the strongest verified node (reconstructing
  reclaimed checkouts from `workspace.patch` when needed and skipping redundant `#0` re-benchmarking) rather than
  restarting from scratch. Companion `sidecar-watchdog` supervises faithful execution within the active inner session
  (1-turn `observe` reports/nudges or blind-`Checker`-verified `intervene` knowledge/measurement/quota actions), whereas iterating a workflow directory
  upgrades working architecture (`effective_team_roles`, `explorer_quota_cap`), mechanisms
  (`validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`,
  `validate_conclusion_submission`, `extra_role_tools`, `effective_watchdog_interval_seconds`, sibling `.py` modules,
  `.j2` overlays, and `knowledge_base/`), and harness/turn mechanics (`harness`, `model`, `effort`, `max_subagents`)
  without maintaining a parallel state machine or manifest wrapper.
- Keep MCP tools minimal: agents already have native Bash execution, file read/write/edit, and Python invocation.
  Register MCP tools only for transactional workflow state transitions, cross-workgroup wakeups, and shared SQLite/JSON
  session store writes—never add MCP wrappers around CLI commands (`forersi run --detach`, `forersi stop`,
  `forersi resume`), control files (`runtime/.workflow-switch`), Markdown `knowledge_base/` file and `index.md` edits,
  workspace file copies, local preflight scripts, or log/source inspection that agents can run directly with native
  file tools, Bash, or Python.
- Design role prompts from a blank slate with single-concept coherence, clean `system` vs `<step>` division,
  decision-point principle anchoring, and zero backend/incident coupling:
  when writing or revising prompts, code, or docs, never patch a behavior by appending an exception clause to the back
  of a prompt while leaving contradictory absolute phrasing in the front or in sibling roles (`Explorer` vs `Checker` vs
  `Watchdog`)—after checking historical rationale, step back to zero, rewrite the owning concept once as a single
  self-consistent contract across all collaborating roles, and delete superseded phrasing. Place durable role identity,
  session file layout, and hard state contracts once in the prompt-cached `system.j2` charter (short plain sentences,
  zero magic timing thresholds or `DO NOT` walls), and right at the decision/submission boundary of each `<step>.j2`
  prompt, re-anchor the few timeless, task-independent working principles governing that exact decision in 2–3 plain
  sentences (making full use of the community ecosystem as a launchpad and pushing beyond it toward physical or
  mathematical limits, banking both metric breakthroughs and `adopted_conditions=[]` architectural/component/turnaround
  stepping stones cleanly into `mature`, rapid layered falsification & warm reuse before heavy runs, scoped negative
  attribution separating conditional formulation limits from true physical floors, complete primary-evidence inspection &
  forward logical prediction, and autonomous workflow self-repair)—defining boundaries and motivation rather than
  enumerating sub-direction menus or disguised synonym lists of a single case, keeping domain ecosystem and companion
  script details inside `knowledge_base/`, and checking that every general rule transfers unchanged to an unrelated task
  domain.
  Pass primary file paths directly in prompts (backed by a scope-filtered 1-line `<session>/shared/` file index across
  `global`, `workgroup`, and `member` channels) rather than inlining
  truncated file or diff excerpts or forking raw transcripts, and preserve one continuous auto-compacted conversation
  across the full lifetime of every stateful working role (`Explorer`, `Experimenter`, `Watchdog`, `Supervisor`—recovering
  `AgentTransientTurnError` in place without destroying the member, never emptying active context on scope snapshots or
  unadopted node streaks, reconnecting in place on `pending_tool_refresh`, and reserving `reset_conversation()` strictly
  for independent blind `Checker` audits). Never hard-code one harness's file name (such as `agy`'s `transcript.jsonl`
  vs `pi`/`codex`/`claude` JSONL layouts), one target engine's endpoint/flag (such as SGLang's `/flush_cache`), or named
  optimization recipes into general prompts, cross-harness runtime helpers, or shared docs.
- Respect workflow SDK contracts: register every role in `BaseWorkflow.agent_roles`, accept
  `(self, agent_name, workgroup, agent_config, *, workflow)` in `BaseAgent` subclasses, and set `self.system_prompt`
  in `__init__` before the scheduler starts the native pane. Pre-declare single-submission step schemas in
  `BaseAgent.step_models` (`await self.ask(prompt, Model, validate=...)`) and bind multi-call role tools with
  `register_agent_tool` guarded by `BaseAgent.require_tool_submission`.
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
  `sessions/`, `workflow_runtimes/`, `workflows/`, `agent_runtimes/`, `reporting/`, `ui/tui/`, `utils/`).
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
- `docs/workflows.md` / `docs/workflows_zh.md`: Workflow runtime architecture, `TaskDefaultWorkflow`, companion sidecar subworkflows, and custom SDK guide.
- `tasks/*.md` / `tasks/*_zh.md`: Crisp, human-readable task templates stating only task-specific goals, evaluation rules, resource/time budgets, team sizes, and launch/evaluation commands—free of built-in default echoes, internal JSON schema keys, MCP tool/stage names, language boilerplate, or short-interval polling overrides.
- `CONTRIBUTING.md` / `CONTRIBUTING_zh.md`: Editable setup, package map, verification, distribution builds, and PRs.
- `docs/code-style.md` / `docs/code-style_zh.md`: Module layout, core-logic-first ordering, docstrings, ASCII flow
  diagrams, error handling, and documentation standards.
- `docs/ci-cd.md` / `docs/ci-cd_zh.md`: End-to-end session verification (`verify_e2e.py`), single-job CI check, and
  multi-platform wheel/sdist CD architecture.

Write direct, self-explanatory plain language and eliminate redundancy across conversations, documentation, prompts,
task files, node proposals/reports, knowledge-base entries, comments, and PR descriptions:
- Write human-facing titles, summaries, proposals, reports, and knowledge entries so an intelligent reader without deep
  specialist background understands them immediately: lead in plain everyday words with what is currently slow or broken,
  what is being changed, and why it helps, explaining necessary domain terms briefly on first mention and placing exact
  code symbols and low-level parameters in technical subsections below rather than packing acronym piles into titles or
  opening sentences.
- Never invent numbered slogans, insider shorthand, metaphorical labels, or academic buzzwords (such as
  "three-yardstick", "three-gate", "forensic x-ray", "isomorphic substrate", or "counterfactual replay") when plain
  everyday words state the exact meaning on first read.
- State each fact or rule once in its single owning section (linking rather than repeating it elsewhere), keep internal
  function/hook/control-file details out of top-level `README` overviews, subtract overlapping clauses and nested
  parenthetical piles when editing so revisions get shorter and clearer rather than longer, and avoid defensive
  disclaimers or machine-like phrasing.
- Author native prose directly in each language rather than translating sentence by sentence: keep English and `_zh.md`
  files aligned in behavior, commands, flags, API names, and paths, while writing `_zh.md` directly in natural,
  idiomatic native Chinese short sentences—never literal English-syntax translationese ("翻译腔"), front-loaded modifier
  chains, or superfluous English glosses in parentheses.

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

Before reporting completion or committing, read and verify code across four dimensions—never relying on diff-only reading,
directory-filtered searches, or 1-node happy-path checks—and perform two full review passes over the final diff:

1. Functional, schema, and cold-branch pass: Read complete owning modules, exact Pydantic/dataclass/class schemas
   (verifying what every field means across state transitions such as `--reference` `#0` promotion, multi-stage
   iteration, and live overlay switch), and unfiltered repo-wide callers across code, prompts, tasks, and docs (`rg`
   from the repo root without omitting top-level files). Explicitly trace cold threshold guards (`if settled >= 2`),
   `except`/`finally` rollback paths, dict `.keys()` vs `.values()` iterations, concurrent file rotations, OS-invariant
   process/descriptor teardown order, clean-room tool fallbacks, and UTF-8 / Windows `.cmd` / Job Object boundaries,
   backing code reading with cross-platform static type checking (`uvx ty check` across `darwin`, `linux`, and `win32`).
2. Outcome, structural deletion, and maintainability pass: Walk through the end-to-end execution logic top-down (never
   equating "is called/tested" or "zero unused symbols" with meaningful code) to confirm every module and branch solves
   a real bottleneck rather than adding over-specialized preflight, digest, or wrapper ceremony; verify `git log` and PR
   history for every modified or deleted path so real platform, harness, storage, and TUI invariants remain intact;
   collapse duplicated lifecycle plumbing, workflows, CI jobs, stages, synthetic test sessions, or shell wrappers into
   one clean owner; eliminate paid API or unnecessary matrix spend; and check ownership boundaries, API minimalism,
   naming, docstrings, link accuracy, clean top-level `README`s free of internal implementation dumps, bilingual
   alignment, and repository hygiene.

Run the checks covering your changes locally before pushing or opening/updating a PR and report the actual results:

- `pre-commit run --all-files` (enforces Ruff lint, 3-OS `darwin` + `linux` + `win32` `ty check`, and 3-OS `Linux` + `macOS` + `Windows` `cargo clippy --tests` parity)
- Clean-room packaged wheel verification matching CI (`uv build --wheel --out-dir dist && uvx twine check --strict dist/*.whl` followed by `cd /tmp && uv run --isolated --no-project --python 3.13 --with <repo>/dist/*.whl python -P <repo>/scripts/verify_e2e.py`, which strips ambient developer `PATH` entries inside the sandbox)
- `forersi --help` and `forersi --version`, plus end-to-end execution of any additional CLI commands, workflow loading paths, or session actions affected by the change

## Review Guidelines

When reviewing pull requests, treat violations of the following repository invariants as actionable review findings (skip vendored crates under `terminal/vendor/`):

- Architecture and dead code: Flag ForeRSI logic placed in `terminal/vendor/`, domain-specific policy or workflow field names placed in `workflow_runtimes/` or `agent_runtimes/`, redundant MCP wrapper tools around operations agents can run directly via native Bash/Python/file tools, over-specialized high-maintenance preflight/digest/archival scaffolding with low runtime payoff, truncated inline file/diff excerpts pasted into prompts instead of primary file paths, forced mid-work token-threshold conversation wipes instead of native CLI auto-compaction and conversation-preserving tool reconnects, worker-pool scheduling coupled into domain subflows, edits or deletions that break historical platform/harness/storage/TUI invariants without preserving them at a clean boundary, flat scattered files inside multi-role workflow packages, hardcoded workflow discovery tables or mixed `meta`/`evolve` naming instead of self-declared `workflow_name` classes under `workflows/{task,rsi,sidecar}/`, low-necessity hooks or patchwork flags, workflow-loading changes that break standalone-directory / live-switch symmetry or introduce parallel state machines, legacy compatibility shims, duplicated parsers/helpers, unused symbols or translation strings, and superseded code paths not deleted with their consumer.
- Ordering, naming, and headers: Flag helpers or auxiliary widgets placed above a module's primary class or entry point, leading-underscore names (`_foo`) on functions/methods/classes/globals, missing Apache-2.0 SPDX headers on new first-party files, and PR/chat history left in comments or docstrings.
- Prompts, docs, and tests: Flag coined buzzwords, numbered slogans, insider shorthand, or opaque metaphors where plain everyday language states the exact meaning; stiff literal English-to-Chinese translationese ("翻译腔", front-loaded modifier chains, or gratuitous English parenthetical glosses) in `*_zh.md` instead of natural native Chinese; internal implementation details stuffed into `README` overviews; duplicated explanations or nested parenthetical walls stuffed into existing sentences; repetitive or multi-thousand-character run-on prompt blocks; prompt/context changes that unnecessarily inflate token spend or route analytically/offline-resolvable checks onto expensive live experiments; bold emphasis (`**...**`) in Markdown docs; user-visible doc edits missing their paired `*_zh.md` / English update; and micro-unit tests, mocks, or paid external API calls in automated tests/CI.
