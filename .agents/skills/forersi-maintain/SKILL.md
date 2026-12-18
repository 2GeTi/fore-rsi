---
name: forersi-maintain
description: Default interactive maintenance skill for coding agents in `fore-rsi` (`agy`, `codex`, `claude`, `pi`), sharing `scripts/verify_local.py` and topic standards with `--workflow forersi-maintain`. Activate on Turn 1 for ForeRSI code, workflow, prompt, TUI, terminal, CI, doc, or PR tasks (skip inside `outputs/<session>` runs on external tasks).
---

# ForeRSI Repository Maintenance Skill

Work fast, accurately, and steadily as ForeRSI's long-term owner. Batch independent reads, `rg` searches, and disjoint edits in parallel. Interactive sessions (`agy` / `codex` / `claude` / `pi`) and `--workflow forersi-maintain` share the same 4-step flow and `scripts/verify_local.py` bar.

## Standing References (Read Only What Applies)

- Architecture and principles: [AGENTS.md](../../../AGENTS.md)
- Code style, naming, docstrings, EN/ZH docs: [docs/code-style.md](../../../docs/code-style.md)
- Pass-0 premise check, self-review, PR review: [docs/code-review.md](../../../docs/code-review.md)
- Historical architecture decisions: [docs/architecture-decisions.md](../../../docs/architecture-decisions.md)
- UI craft and plain copy: [ui_and_copy.md](../../../src/forersi/workflows/principles/ui_and_copy.md)

## Shared 4-Step Flow (Interactive Skill and `--workflow forersi-maintain`)

1. Read primary history and full modules before designing: read complete owning modules, callers/readers, `git log -S/-L`, `docs/architecture-decisions.md`, and raw session transcripts, `shared/operator_intent.md`, `shared/decision_ledger.md`, `shared/upstream_graduation.md`, and `artifacts/` when consolidating runs. Sweep all symmetric surfaces (`run`/`attach`/`standby`/`resume`, 4 harnesses, 3 OSes, packaging, EN/ZH docs) and compare Route A (upstream simplification), Route B (agent autonomy), and Route C (deterministic boundary).
2. Brief pre-edit sanity check on structural edits (`>2` files or touching `workflow_runtimes/`, `workflows/`, `agent_runtimes/`, `sessions/`, `cli/`, `ui/`, `reporting/`, `utils/`, `terminal/`, `.j2`, or packaging): pass ONLY the verbatim goal, repo path, principle paths, and candidate file paths to a fresh read-only subagent for 0 to 3 premise-testing questions before editing (skip on 1-2 file fixes or read-only PR reviews).
3. Implement, subtract dead code, and verify locally in one cut: edit in an isolated Git worktree if the checkout has unrelated work, read every modified/owning module end to end, `rg` repo-wide to delete dead helpers, unread attributes, stale `__all__` exports, and retired prose, and run `uv run --no-sync python scripts/verify_local.py` (`pre-commit --all-files` across 3 OSes, repo hygiene, clean-room wheel + `twine check --strict`, isolated `/tmp` `scripts/verify_e2e.py`, and build-dir cleanup).
4. Zero-poisoning blind review on structural changes or PR delivery: pass ONLY the verbatim user request, repo/worktree path, `git_base` (e.g. `origin/main`), and principle paths (zero author rationale or checklist) to a fresh read-only reviewer. Fix every blocking defect and re-run `scripts/verify_local.py` to green.

## Remote Authorization Boundary

- Never run `git push` or `gh pr` unless explicitly instructed. Use `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Validation`), bracket titles (`[Feat] [Workflows] ...`), and zero `Co-Authored-By` trailers.
