---
name: forersi-maintain
description: Default interactive Infrastructure-layer workflow for coding agents in fore-rsi (agy, codex, claude, pi), sharing scripts/verify_local.py and review standards with --workflow forersi-maintain. Activate on Turn 1 for ForeRSI runtime, workflow, prompt, TUI, terminal, CI, doc, or PR tasks; skip inside outputs/<session> runs on external tasks.
---

# ForeRSI Infrastructure-Layer Maintenance

Root `AGENTS.md` is already loaded in every `fore-rsi` session; do not duplicate its architecture or principle rules in new prose. Pair this runbook with only the topic standard matching your task:

- Python, Rust, and `.j2` prompts: [docs/code-style.md](../../../docs/code-style.md)
- Reader-facing docs (load matching language; check both on bilingual edits): [docs/doc-style.md](../../../docs/doc-style.md) or [docs/doc-style_zh.md](../../../docs/doc-style_zh.md)
- Pass 0 to Pass 4 self-review and PR review: [docs/code-review.md](../../../docs/code-review.md)
- Cross-layer workflow principles: [src/forersi/workflow_runtimes/standards/](../../../src/forersi/workflow_runtimes/standards/)

## Shared 3-Step Maintenance Loop

### 1. Question existence necessity, trace `git log -S/-L`, and study official tutorials

1. Start from zero-based necessity: ask whether a wrapper, check script, or module can be deleted entirely to zero lines before simplifying it. Inspect `git log -S/-L`, recent Issues/PRs, complete target modules (`<= 800` lines read in full in parallel, never micro-sliced), and all `rg` callers/consumers before diagnosing or editing so deliberate physical safeguards stay intact while inherited debt is deleted in one cut.
2. Consult the current major version's official tutorial and native idioms for the touched stack (Python 3.13, Textual 8 `.tcss`/`reactive`/`@work`, Pydantic v2, Jinja2 inheritance/macros, SQLite WAL, Matplotlib, Tokio, Serde), apply minimal admission to skills (reuse proven upstream skills with minimal edits first; avoid creating new skills unless strictly needed), and test external model or CLI assumptions with a minimal live request rather than trusting stale comments.
3. Re-read on-disk principles periodically across turns and at stage transitions without reciting rules mechanically. Explain user intent, causal diagnosis, and macro-to-micro design trade-offs plainly in visible chat (matching the task language) before editing files, testing any generic runtime or workflow change against a counterfactual domain (such as a pure CPU compiler, database, or Web task) so single-task terms or magic thresholds never leak in.

### 2. Implement in an isolated worktree, probe on real data in `<3 s`, and polish bilingual docs

1. Develop inside an isolated Git worktree and maintain an in-place live working register (`.git/forersi_register.md` interactively or `runtime/registers/<member>.md` inside `--workflow forersi-maintain`), updating stale numbers without truncating active user intents or pitfalls. When running inside `--workflow forersi-maintain`, invoke the step exit MCP tool in the same turn as your prose report.
2. Follow PEP 8 `_name` for module-private internals paired with explicit `__all__` public contracts, avoid cross-module `_private` imports and orphan bytecode, guide roles via positive causal expectations over negative ban walls, and update paired EN/ZH reader docs in the same turn.
3. Verify behavior with `<3 s` real-data probes under `./tmp/` (mounting real session stores, transcripts, subprocesses, or `1440px`/`375px` rendered screenshots) and delete `./tmp/` probes before committing. Never add isolated unit tests, fake fixtures, `read_text()` regex assertions, or mocks to `tests/`.
4. Run fast pulse checks between milestones and full local verification once slices finish:

```bash
uv run --no-sync python scripts/verify_local.py --pulse
uv run --no-sync python scripts/verify_local.py
```

### 3. Run macro-to-micro Pass 0 to Pass 4 self-review outside `git diff`

1. Never trust custom rule checks, `0 fail / PASS` green lights, or CI exit codes as proof of quality because self-authored rules pass easily without equaling real end-user quality. Handle syntax, formatting, lint, build, and test checks silently as zero-score prerequisites (fix any failure before speaking; once green, omit pass counts, CI-green banners, or zero-violation trophies from summaries, registers, and PR descriptions). Use `git diff` strictly to list touched paths, then inspect complete post-edit modules, callers, rendered prompts, full doc chapters, and raw `1440px`/`375px` visuals firsthand from macro to micro (existence necessity and overall architecture first, natural human copy second, full-viewport visual/system style third, minor local polish last) against [docs/code-review.md](../../../docs/code-review.md).
2. Reconcile the new version against the prior strongest baseline across stability, knowledge compounding, and real deliverable output so nothing regresses. Confirm 100% of user goals are closed (zero "future work" deferrals), active E2E baseline checks in `tests/` remain unweakened with zero added unit-test bloat, and temporary build artifacts (`dist/`, `build/`, `_site/`, `*.egg-info`) are clean.
3. Never run `git push` or `gh pr` unless explicitly instructed. When authorized, follow `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Design`, `Validation`) with bracket titles (`[Feat] [Workflows] ...`) and zero `Co-Authored-By` trailers, stating the upstream root cause, single state owner, core flow and trade-offs, and deleted legacy paths under `Design`. Skip spawning a duplicate blind-review subagent when opening a PR; run one fresh read-only blind reviewer only before delivering a major cross-module refactor directly without PR review.
