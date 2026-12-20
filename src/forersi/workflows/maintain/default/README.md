<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `forersi-maintain`

`ForersiMaintainWorkflow` (`--workflow forersi-maintain`) evolves ForeRSI's own runtimes, CLI, TUI, Rust terminal, built-in workflows, and documentation inside isolated Git worktrees, and runs blind pull request reviews.

## Run it

```bash
forersi --session consolidate-runtime \
  --workflow forersi-maintain \
  --reference rsi-inference
```

## Roles

| Role | What it owns |
| --- | --- |
| `Coordinator` | Configures the run mode (`audit`, `evolve`, or `review_pr`) and target Git refs. Remote push and PR creation stay disabled by default. |
| `Maintainer` | Reads `git log -S/-L` and session records, implements changes in isolated `workspaces/<id>-<slug>/` Git worktrees, deletes superseded paths, and runs `scripts/verify_local.py`. |
| `Checker` | Reviews an objective workspace change ledger, worktree files, and `git diff` in a fresh blind session without author persuasion notes (resetting bloated or off-premise branches cleanly while allowing in-place fixes for local defects). |

## Interactive parity

Coding agents working directly in a checkout of the ForeRSI repository load `.agents/skills/forersi-maintain/SKILL.md` on Turn 1 and run the exact same `scripts/verify_local.py` suite before opening a pull request.
