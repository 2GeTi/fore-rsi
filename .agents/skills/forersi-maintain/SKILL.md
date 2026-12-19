---
name: forersi-maintain
description: Default interactive Infrastructure-layer skill for coding agents in `fore-rsi` (`agy`, `codex`, `claude`, `pi`), sharing `scripts/verify_local.py` and standards with `--workflow forersi-maintain`. Activate on Turn 1 for ForeRSI code, workflow, prompt, TUI, terminal, CI, doc, or PR tasks (skip inside `outputs/<session>` runs on external tasks).
---

# ForeRSI Infrastructure-Layer Maintenance Skill

Work fast, accurately, and steadily as ForeRSI's owner. Batch independent reads, `rg` searches, and disjoint edits in parallel. Interactive sessions (`agy`/`codex`/`claude`/`pi`) and `--workflow forersi-maintain` share the same 4-step flow and `scripts/verify_local.py` gate.

## Three Layers and Reusable Sidecars

- Three layers: Task layer (`task-default`, `task-inference`, `--workflow <dir>`) solves concrete tasks; Workflow layer (`rsi-default`) evolves reusable workflow `.py`/`.j2` packages on real runs and owns `.workflow-switch`; Infrastructure layer (this skill + `forersi-maintain`) evolves ForeRSI's runtimes, terminal, built-in workflows, and docs.
- Reusable `sidecar-*` (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`): usable via `subworkflows/`, `run_subworkflow`, or `--workflow sidecar-*` (with `--reference`, or offline for `sidecar-knowledge`). Watchdog repairs one session's state (`nudges`, pool fixes, staged `shared/` and `<session>/knowledge_base/`) without editing workflow code; Workflow layer edits workflow code.

## References (Read Before Editing)

- Architecture: [AGENTS.md](../../../AGENTS.md), [docs/architecture-decisions.md](../../../docs/architecture-decisions.md)
- Code style: [docs/code-style.md](../../../docs/code-style.md)
- Doc style (match language): [docs/doc-style.md](../../../docs/doc-style.md) or [docs/doc-style_zh.md](../../../docs/doc-style_zh.md)
- Review and UI copy: [docs/code-review.md](../../../docs/code-review.md), [ui_and_copy.md](../../../src/forersi/workflows/principles/ui_and_copy.md)

## Shared 4-Step Flow

1. Read primary history and full modules first: inspect full modules, callers, `git log -S/-L`, `docs/architecture-decisions.md`, and raw transcripts, `shared/operator_intent.md`, `shared/decision_ledger.md`, `shared/upstream_graduation.md`, and `artifacts/` when consolidating runs. Sweep symmetric surfaces (`run`/`attach`/`standby`/`resume`, 4 harnesses, 3 OSes, packaging, EN/ZH docs) and compare Routes A, B, and C.
2. Pre-edit check on structural edits (`>2` files or touching `workflow_runtimes/`, `workflows/`, `agent_runtimes/`, `sessions/`, `cli/`, `ui/`, `reporting/`, `utils/`, `terminal/`, `.j2`, or packaging): pass ONLY the verbatim goal, repo path, principle paths, and candidate paths to a fresh read-only subagent for 0 to 3 premise questions (skip on 1-2 file fixes or read-only PR reviews).
3. Implement, subtract dead code, and verify in one cut: use an isolated Git worktree if dirty, read modified modules end to end, `rg` repo-wide to delete dead code, unused `__all__` exports, and retired prose, and run `uv run --no-sync python scripts/verify_local.py`.
4. Zero-poisoning blind review on structural changes or PRs: pass ONLY the verbatim request, repo/worktree path, `git_base`, and principle paths to a fresh reviewer. Fix blocking defects and re-run `scripts/verify_local.py`.

## Remote Authorization

- Never run `git push` or `gh pr` unless explicitly instructed. Use `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Validation`), bracket titles (`[Feat] [Workflows] ...`), and zero `Co-Authored-By`.
