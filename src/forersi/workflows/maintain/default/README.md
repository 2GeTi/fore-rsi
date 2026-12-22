<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `forersi-maintain`

`ForersiMaintainWorkflow` (`--workflow forersi-maintain`) evolves ForeRSI's own core runtimes, CLI, TUI, built-in terminal, built-in workflows, and documentation inside isolated Git worktrees. It drives `Maintainer` through causal design, slice-by-slice implementation, fast real-data capability probes, and two-pass fresh blind `Checker` verification, sharing the same verification script and conventions as [.agents/skills/forersi-maintain/SKILL.md](../../../../../.agents/skills/forersi-maintain/SKILL.md).

Use `forersi-maintain` for autonomous repository maintenance, PR reviews, or folding verified `rsi-default` improvements (`shared/upstream_graduation.md`) back into the ForeRSI codebase.

## Launch and modes

Run against the repository root or reference an upstream `rsi-default` session to graduate verified workflow upgrades:

```bash
forersi --session consolidate-runtime \
  --workflow forersi-maintain \
  --reference rsi-inference
```

Depending on the task goal, `forersi-maintain` supports isolated worktree evolution (`evolve`), read-only architecture and session audits (`audit`), and independent pull-request reviews (`review_pr`). `Watchdog` oversight can be allocated in the team specification at startup, and activates automatically with `quota: 1` whenever `Maintainer` freezes a `major_structural` plan in `evolve` mode while `Watchdog` is `0`.

## Inputs and outputs

- Inputs: Maintenance or review goal (`--task` or Coordinator chat), target repository root, optional `--reference` sessions (`shared/upstream_graduation.md`, decision ledgers, raw transcripts), and an explicit `allow_remote_pr_actions` flag (defaults to `false`).
- Candidate worktrees and slice plans: Isolated Git worktrees under `workspaces/<id>-<slug>/` tracked in `explorations/lineage.sqlite3`, paired with cycle design plans and slice checklists under `runtime/workflow/`.
- Blind review and verification outputs: Two-pass `Checker` audit reports saved under `watchdog/`, pre-closeout deliverable verification by the resident Coordinator before `TaskStop`, clean-boundary relay briefings across slices when context usage grows, and `report.md`.

## Operating boundaries

- Local-only by default: Remote `git push` and `gh pr` commands remain blocked unless `allow_remote_pr_actions` is explicitly enabled by the operator through Coordinator.
- Verification discipline: Changes must pass `uv run --no-sync python scripts/verify_local.py` (`pre-commit` across 3 OSes, clean-room wheel build, `twine check --strict`, and isolated `pytest tests/`) with zero leftover `dist/`, `build/`, `_site/`, or `*.egg-info` directories before settlement, without adding isolated unit tests or internal mocks to `tests/`.
- Task-agnostic core boundary: Core runtimes (`workflow_runtimes/`, `agent_runtimes/`, `ui/`, `terminal/`) and general workflows must remain free of single-task assumptions or domain-specific constants.
