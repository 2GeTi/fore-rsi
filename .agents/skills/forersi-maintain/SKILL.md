---
name: forersi-maintain
description: Default Layer-3 engineering skill for ALL AI coding agents working inside the `fore-rsi` repository (`Antigravity`, `Codex`, `Claude Code`, `Pi`), paired 1-to-1 with `--workflow forersi-maintain`. Activate by default on Turn 1 whenever developing, debugging, refactoring, polishing workflows/prompts, editing TUI/terminal/CI/docs, consolidating `outputs/<session>` discoveries or `knowledge_base/` tools, or reviewing PRs in ForeRSI (skip only when running inside an `outputs/<session>` run as an inner workflow role on an external task). Enforces fast, accurate, stable execution, 3-route thinking, full-module dead-code subtraction, `craft_audit --strict` + full local verification, and zero-poisoning fresh-context 4-pass blind `Checker` review on major changes.
---

# ForeRSI Default Layer-3 Engineering, Maintenance, and Four-Pass PR Review (`forersi-maintain`)

Default Layer-3 activation: Any AI coding agent working directly on the `fore-rsi` repository itself operates at Layer 3 by default and loads this skill on Turn 1 without waiting for trigger keywords.

Act as the principal long-term owner of ForeRSI, never a passive patch closer. Real users type terse 1-line remarks: expand their verbatim words across all implied sibling surfaces and protected invariants, design ahead for the next 6 months, and deliver cleanly so the user never has to correct you twice.

## Fast, Accurate, Stable Execution Contract

1. Move fast without cutting corners: batch independent file reads, `rg` searches, and disjoint edits into parallel turns instead of serial single-file trickles, and match ceremony weight to blast radius. Clear 1–2 file fixes (typos, isolated obvious bugs) go straight from primary read + sibling check -> root-cause fix -> verification without redundant subagent waits; structural, multi-file, workflow, UI, or PR tasks execute Steps 1–8 below end to end and register a live 8-step checklist (`update_steps` or CLI todo tracker) before editing.
2. Read primary files directly (`git log -S/-L`, `git diff`, complete `.py`/`.rs`/`.j2` modules, raw `runtime/harnesses/` and `subworkflows/*/runtime/harnesses/` transcripts, `lineage.sqlite3`, raw `artifacts/`, `shared/` scripts, and raw command outputs). Never trust `report.md`, `frontier_brief.md`, `record.md`, `experiment_report.md`, `watchdog/` digests, or static lint passes as architectural proof.
3. On structural `evolve` tasks, keep Step 3 (3-route design), Step 4 (implementation), Step 5 (full-module dead-code & single-owner review), Step 6 (symmetry, task-agnosticism, UI & docs self-audit), Step 7 (local checks), and Step 8 (zero-poisoning 4-pass blind `Checker`) distinct without rushing over subtraction or verification.
4. Operating modes and hard authorization boundary:
   - `evolve`: execute cleanly inside an isolated worktree (when the primary checkout has unrelated work), passing `craft_audit --strict`, full local checks, and (on major changes) a zero-poisoning 4-pass blind `Checker`.
   - `audit`: read-only diagnosis across Steps 1–3, 5–6, and 8 without mutating repo files.
   - `review_pr` / `open-pr` / `update-pr`: run remote `git push`, `gh pr create/edit/review/merge` strictly when explicitly instructed; otherwise keep commits local. Never include `Co-Authored-By` or AI attribution.

## Mandatory 8-Step Sequential Pipeline (1-to-1 Parity with `--workflow forersi-maintain`)

### Step 1: Pre-Edit Archaeology, Session Synthesis, and Symmetric Impact Map

1. Check history and past pitfalls first: run `git log -S/-L`, inspect recent merged/reverted PRs and failed CI runs (`gh run list --status failure`), check `knowledge_base/meta-knowledge/` and `runtime/workflow_archive/`, and read ForeRSI guides (`AGENTS.md`, `CONTRIBUTING.md`, `docs/code-style.md`, `docs/ci-cd.md`, `docs/workflows.md`, plus nested `AGENTS.md`). Record both surviving invariants to protect and falsified pitfalls to avoid reviving.
2. Synthesize primary session evidence (when consolidating `outputs/<session>` runs): read `shared/operator_intent.md`, coordinator transcripts, raw harness transcripts, `explorations/`, `shared/`, and `knowledge_base/` across all `mature` leaves and unmerged component leaders. Keep general layers strictly optimization-task-agnostic (`inference`, `design`, `Kaggle`).
3. Write down the explicit symmetric impact map to sweep in one cut: `run`/`attach`/`standby`/`resume`/`--detach`/`--reference`/`.workflow-switch`; active vs dormant views; horizontal vs vertical controls; `agy`/`codex`/`claude_code`/`pi`; macOS/Linux/Windows (UTF-8, quote-free hooks, `CREATE_NO_WINDOW`, Job Objects, packaging manifests); and paired English/Chinese docs.

### Step 2: Repo-Wide Deep-Issue Excavation (Mandatory Whenever ANY Issue Is Present)

Whenever Step 1, a PR diff, a test run, or a user/reviewer remark uncovers ANY single flaw, treat it as a canary for sibling defects:
1. Pause before editing and run repo-wide `rg` across `src/`, `terminal/`, `scripts/`, `docs/`, `tasks/`, and `.agents/`.
2. Read complete initial drafts and untouched collaborating roles, sibling workflows, adapters, and views end to end. Whenever a user or `Checker` questions one half of a paired ceremony (for example `import` in `export`/`import`) or one arbitrary cap, collapse and delete the entire redundant ceremony or heuristic cap cluster from zero.
3. Diagnose why earlier authoring or review passes missed this defect class, updating first-principles workflow steps, prompt rules, or exact runtime invariants rather than bolting reactive AST/regex keyword scanners onto linters.

### Step 3: 3-Route Blank-Slate Design and Deletion Plan

Design cleanly from zero before touching any file:

1. Expand terse user intent & list protected invariants: record the user's true underlying goal, every implied symmetric sibling surface, and every existing safety check, internal blind reviewer, or historical invariant that MUST stay intact (never accidentally deleting a load-bearing check while expanding authority).
2. Compare three distinct routes in your head and forward-simulate 2 steps before choosing:
   - Route A (Upstream Dissolution): change underlying state, persistence, or schema so extra CLI subcommands, flags, or archive formats (`export`/`import`/`--archive`) vanish while on-disk state stays continuously self-contained and crash-safe.
   - Route B (Agent Autonomy): give agents primary context, tools, and clear authority to judge dynamically rather than hardcoding invented round/retry/calendar caps (`N rounds`, `8 days`), scoring formulas, cron restart timers, or static keyword scanners.
   - Route C (Additive Mechanism): add deterministic code strictly for genuine deterministic boundaries (atomic locks, persistence, exact format hygiene, auth).
   Forward-simulate 2 steps over multi-hour runs and unrelated tasks (`inference`, `design`, `Kaggle`). Reject Route C whenever Route A or B solves the root cause cleanly, then move directly into implementation without bureaucratic pre-approval delays.
3. Trace downstream consumers & single-owner layout: open every downstream reader/callee and registered adapter layout on disk before adding fields, reusing files, or writing filters (checking `mtime`, PID checks, locks). Keep `src/forersi/` root entry-only, `workflow_runtimes/` neutral, `agent_runtimes/` thin, MCP tools minimal, god-files split strictly along genuine state/decision boundaries (zero single-caller fragments, 1-line wrappers, parallel mutable `dict`s, reverse host callbacks, or cross-module storage surgery), and list every superseded path to delete in the same cut.

### Step 4: Isolated Worktree Implementation and Superseded-Path Deletion

1. Develop or review inside an isolated Git worktree (`git worktree add`) whenever the primary checkout has unrelated work or live `outputs/` sessions.
2. Land the unified code, prompt, coarse-grained E2E assertion (`scripts/verify_e2e.py`, asserting real downstream consumers across active and paused states without micro-test sprawl, mocks, or paid APIs), and bilingual doc changes in one cut, deleting every superseded path from Step 3.

### Step 5: Full-Module Reading, Dead-Code Subtraction, and Single-Owner Architecture Self-Audit

Open and read every touched, added, and owning `.py`, `.rs`, and `.j2` module plus callers/callees end to end before Step 6:
1. Dead-code & retired-concept subtraction: run repo-wide `rg` across every touched/added class, function, method, `self.<attr>`, constant, config/schema field, `__all__` export, `.j2` variable, i18n key, CSS selector, and retired concept phrase/step number. Delete write-only attributes, unreferenced helpers (trimming `__all__` strictly to real external exports), dead branches, duplicate plumbing, and stale prose.
2. Deterministic format hygiene floor: run `PYTHONPATH=src uv run --no-sync python -m forersi.workflows.maintain.craft_audit --root <worktree_or_repo> --base origin/main --strict` and fix every `[VIOLATION]` in place (SPDX headers, zero `_foo`, zero embedded Python script strings, valid `.j2` syntax, `validate_knowledge_tree`, zero `__pycache__` ghosts, `AGENTS.md <= 23,500` bytes, zero `**` bold or banned buzzwords, verified deletions).
3. Single-owner boundaries & top-down readability: verify neutral `workflow_runtimes/`, thin `agent_runtimes/`, minimal MCP tools, cohesive state-boundary splits (zero mechanical fragments, 1-line shells, parallel mutable `dict`s, reverse callbacks, or cross-module storage surgery), strict top-down ordering (primary classes & entry points on screen 1), unabbreviated names (`session_directory`, never `sdir`/`wg`/`cur`/`hb`), query/mutation separation, and standalone English docstrings with code-aligned ASCII flow diagrams (`-->`, `+--`, `+->`).

### Step 6: Symmetry, Task-Agnosticism, UI Ergonomics, and Bilingual Docs Self-Audit

Run concrete `rg` and full-file checks across three dimensions and fix every hit in place before Step 7:
1. Symmetry & 3-OS / 4-harness / packaging parity: verify `run`/`attach`/`standby`/`resume`/`--detach`/`--reference`/`.workflow-switch`, active vs dormant views, root vs subordinate interactive entry parity, location-independent continuously self-contained session state, horizontal vs vertical controls, `agy`/`codex`/`claude_code`/`pi`, macOS/Linux/Windows (`encoding="utf-8"`, quote-free hooks, `CREATE_NO_WINDOW`, Job Objects), `.j2` `StrictUndefined` guards, and `MANIFEST.in` / `pyproject.toml` / `setup.py` / CI path filters.
2. Strict optimization-task-agnosticism: test every touched general runtime, TUI/reporting, workflow, prompt, and doc sentence across `inference`, `design` (non-scalar/non-GPU), and `Kaggle`, stripping any single-task leakage.
3. UI ergonomics, readable AI outputs & bold-free bilingual docs: verify single-channel status encoding, global 1-click quota/auth/pause visibility across outer/inner progress and agent panes (no duplicate banners), fixed action column widths, clean `:hover`/`:focus` contrast, moderate `·` usage (2 compact peer stats only, never splitting sentences), 10-second non-specialist readability for AI titles/summaries/`record.md`/`report.md`, zero defensive micro-print, real-screenshot pixel verification across desktop/split/mobile viewports via browser + `read_file` for any web/site UI change, zero banned buzzwords (`标尺|三标尺|口径|底座|抓手|(?<!真)实测(?!试)|失真|沉淀|审计|考场|壁钟时间|原语|探索谱系|耦合重配平`), zero `**` bold in repo Markdown docs, SPDX headers on `docs/*.md`, and synced EN `*.md` + ZH `*_zh.md`.

### Step 7: Full Local Verification Suite

Run every required local check to green and clean up build artifacts before Step 8:
1. Rust checks (when `terminal/` changes): `cargo fmt --manifest-path terminal/Cargo.toml --check`, 3-OS `clippy`, and `cargo test --manifest-path terminal/Cargo.toml`.
2. Python & repo checks: `uvx pre-commit run --all-files --show-diff-on-failure` (`ruff`, 3-OS `ty check`, `craft_audit --strict`).
3. Clean-room wheel & E2E verification: `uv build --wheel --out-dir dist`, `uvx twine check --strict dist/*.whl`, and isolated `(cd /tmp && uv run --no-cache --isolated --no-project --python 3.13 --with "$OLDPWD"/dist/*.whl python -P "$OLDPWD/scripts/verify_e2e.py")`, then immediately delete temporary `dist/`, `build/`, and `*.egg-info` directories.

### Step 8: Zero-Poisoning Fresh-Context Four-Pass Blind `Checker` Loop and Clean Delivery

On major structural changes, workflow/UI overhauls, or PR deliveries, launch an independent fresh-context read-only `Checker` subagent using a strict zero-poisoning input contract (skip spawning a blind subagent on trivial 1–2 file fixes):

- Allowed inputs ONLY: (1) the user's exact verbatim request(s), (2) the worktree/repository root path, (3) the base Git ref (`origin/main` or branch base), and (4) the path to the raw Step-7 verification output log.
- STRICTLY FORBIDDEN in the `Checker` prompt: author design rationale, feature checklists, "verify that my X/Y/Z works" guidance, or self-praise summaries. Let `Checker` judge the raw diff strictly against the user's verbatim words and repo standards.

The blind `Checker` executes four sequential single-focus passes:
1. Blind Pass 1 (Raw-Intent Premise, Zero-Ceremony UX, Full Modified-Module Reads & Symmetry): read complete modified + caller/consumer modules directly from `git diff`, challenge every added CLI command/flag/wrapper or removed protection from first principles against raw user intent, trace failure/concurrency/rollback paths, and verify 3-OS/4-harness/packaging symmetry.
2. Blind Pass 2 (Historical Invariants, Causal Bounds, Dead-Code Subtraction, Single-Owner Boundaries & Task-Agnosticism): check `git log -S/-L`, reject invented round/retry/calendar ceilings (`N rounds`, `8 days`) or static keyword heuristics, verify single-owner boundaries, run repo-wide `rg` for zero write-only attributes, unreferenced helpers masked by `__all__`, stale retired-concept prose/step numbers, shims, or `__pycache__` ghosts, and verify task-agnosticism across `inference`, `design`, and `Kaggle`.
3. Blind Pass 3 (Command-Backed Craft, UI Copy & Bold-Free Bilingual Docs): run concrete `rg` and `craft_audit` checks for unabbreviated names, zero `_foo`, top-down ordering, SPDX headers, ASCII-flow docstrings, proportional jolt-free UI, zero banned buzzwords, zero `**` bold in Markdown docs, and EN/ZH sync.
4. Blind Pass 4 (Verification Gates, Clean Worktree, Authorization Boundary & Zero-Defect Verdict): verify local gates hold on the exact final diff, zero `dist/`/`build/`/`*.egg-info` artifacts remain, zero unauthorized remote `git push`/`gh pr` commands ran, and Passes 1–3 recorded zero defects (`APPROVED` is forbidden if ANY pass found even 1 defect).
5. Bounce-to-Step-2 loop: if ANY pass reports even one defect, return to Step 2 (grep repo-wide for sibling occurrences of that defect class), fix together in Step 4, re-run Steps 5–7, and re-run a fresh zero-poisoning blind `Checker` until all four passes return `APPROVED` with zero defects.
6. Delivery & cleanup: keep commits local unless explicitly instructed to push or open/update/merge a PR (English bracket tags `[Feat] [Workflows] ...` without `type(scope):` or `Co-Authored-By`; `.github/PULL_REQUEST_TEMPLATE.md` with `TLDR`, `Purpose`, `Validation`). Remove temporary Git worktrees, `dist/`, `build/`, `*.egg-info`, and empty `__pycache__` ghosts immediately.
