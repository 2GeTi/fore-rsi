---
name: forersi-maintain
description: Default interactive Infrastructure-layer skill for coding agents in `fore-rsi` (`agy`, `codex`, `claude`, `pi`), sharing `scripts/verify_local.py` and standards with `--workflow forersi-maintain`. Activate on Turn 1 for ForeRSI code, workflow, prompt, TUI, terminal, CI, doc, or PR tasks (skip inside `outputs/<session>` runs on external tasks).
---

# ForeRSI Infrastructure-Layer Maintenance Skill

Work fast, accurately, and steadily as ForeRSI's owner. Batch independent reads, `rg` searches, and disjoint edits in parallel. Interactive sessions (`agy`/`codex`/`claude`/`pi`) and `--workflow forersi-maintain` share the same 3-step flow and `scripts/verify_local.py` checks.

## Three Layers and Reusable Sidecars

- Three layers: Task layer (`task-default`, `task-inference`, `--workflow <dir>`) solves concrete tasks; Workflow layer (`rsi-default`) evolves reusable workflow `.py`/`.j2` packages on real runs and owns `.workflow-switch`; Infrastructure layer (this skill + `forersi-maintain`) evolves ForeRSI's runtimes, terminal, built-in workflows, and docs.
- Reusable `sidecar-*` (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`): usable via `subworkflows/`, `run_subworkflow`, or `--workflow sidecar-*` (with `--reference`, or offline for `sidecar-knowledge`). Watchdog acts as an anomaly-triggered principle and Level-0 work-logic circuit breaker on a single session (`kick_and_respawn`, `preempt_and_steer`, pool measurement repairs) without editing workflow source or ghostwriting `shared/` / `knowledge_base/`; Workflow layer edits workflow code.

## References (Read When Relevant)

- Architecture: [AGENTS.md](../../../AGENTS.md) and each workflow's `src/forersi/workflows/**/README.md`
- Code style: [docs/code-style.md](../../../docs/code-style.md)
- Doc style (read only the language you edit): [docs/doc-style.md](../../../docs/doc-style.md) or [docs/doc-style_zh.md](../../../docs/doc-style_zh.md)
- Review and UI copy: [docs/code-review.md](../../../docs/code-review.md), [ui_and_copy.md](../../../src/forersi/workflows/principles/ui_and_copy.md)

## Shared 3-Step Flow

1. Read primary history and full modules first: inspect full modules, callers, `git log -S/-L`, GitHub Issues/PRs, and (when consolidating runs) raw transcripts, `shared/`, and `artifacts/`. Sweep symmetric surfaces (`run`/`attach`/`standby`/`resume`, 4 harnesses, 3 OSes, packaging, EN/ZH docs) and compare Routes A, B, and C directly without spawning a pre-edit subagent.
2. Implement, subtract dead code, and verify in one cut: use an isolated Git worktree when the main checkout is shared or dirty, read modified modules end to end, run `rg` repo-wide to delete dead code, unused `__all__` exports, and retired prose, and run `uv run --no-sync python scripts/verify_local.py`.
3. Self-review without duplicate blind subagents: audit your full `git diff` across Pass 0 to Pass 4 ([docs/code-review.md](../../../docs/code-review.md)). Skip spawning an author blind-review subagent when submitting via a PR for an independent reviewer or standing PR maintainer; run one fresh read-only blind reviewer (passing only the verbatim request, repo/worktree path, `git_base`, and principle paths) only before delivering a major cross-module refactor directly without independent PR review.

## Remote Authorization

- Never run `git push` or `gh pr` unless explicitly instructed. Use `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Validation`), bracket titles (`[Feat] [Workflows] ...`), and zero `Co-Authored-By`.
