<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `forersi-maintain`

`ForersiMaintainWorkflow` (`--workflow forersi-maintain`) evolves ForeRSI's own runtimes, CLI, TUI, built-in terminal, built-in workflows, knowledge packages, and documentation inside isolated Git worktrees. Mounting `knowledge/workflows/`, it drives `Maintainer` through causal design, slice-by-slice implementation, fast real-data probes, and two-pass fresh blind `Checker` verification, sharing `scripts/verify_local.py` and review standards with [.agents/skills/forersi-maintain/SKILL.md](../../../../../.agents/skills/forersi-maintain/SKILL.md).

Use `forersi-maintain` for autonomous repository maintenance, pull-request reviews, or folding blind-verified `rsi-default` improvements (`shared/upstream_graduation.md`) back into ForeRSI.

## Launch and modes

Run against the repository root or reference an upstream `rsi-default` session to graduate verified workflow upgrades:

```bash
forersi --session consolidate-runtime \
  --workflow forersi-maintain \
  --reference rsi-inference
```

Depending on the task goal, `forersi-maintain` runs in three modes:

- `evolve`: Isolated Git worktree implementation with slice plans and blind `Checker` verification. If `Maintainer` freezes a `major_structural` plan while `Watchdog` quota is 0, the workflow activates `Watchdog` automatically at quota 1.
- `audit`: Read-only architecture and session trajectory audits.
- `review_pr`: Independent pull-request review inside a fresh isolated worktree.

## Inputs and outputs

- Inputs: Maintenance or review goal from `--task` or Coordinator chat, target repository root, optional read-only `--reference` sessions (automatically granting read access to sibling managed inner sessions of referenced `rsi-default` runs for L2-to-L3 graduation), and an explicit remote-PR authorization flag (off by default).
- Candidate worktrees and slice plans: Isolated Git worktrees under `workspaces/` tracked in `explorations/lineage.sqlite3`, paired with `shared/codebase_hotspots.md` (`< 4 KB` cross-language symbol map refreshed across worktree creation, promotion, and retirement) and per-cycle slice plans under `runtime/workflow/`.
- Blind reviews and reports: Maintainer audit reports and Watchdog oversight reviews under `watchdog/`, two-pass `Checker` verdicts stored on `ExplorationPool` records, clean-boundary slice handoff briefings, resident Coordinator pre-closeout verification, and `report.md`.

## Operating boundaries

- Local-only by default: Remote `git push` and `gh pr` commands stay blocked unless the operator enables `allow_remote_pr_actions` explicitly through `Coordinator`.
- Verification discipline: Changes must pass `uv run --no-sync python scripts/verify_local.py` (3-OS `pre-commit`, clean-room wheel build, `twine check --strict`, and isolated `pytest tests/`, with optional `--remote` parallel offload) with zero leftover build directories before settlement, without adding isolated unit tests or internal mocks to `tests/`.
- Task-agnostic core boundary: Core runtimes (`workflow_runtimes/`, `agent_runtimes/`, `ui/`, `terminal/`) and general workflows stay free of single-task assumptions or domain-specific constants.
