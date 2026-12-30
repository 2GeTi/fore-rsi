<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `forersi-maintain`

`ForersiMaintainWorkflow` (`--workflow forersi-maintain`) is ForeRSI's Layer-3 Infrastructure maintenance workflow.

## Core flow

1. Read `upstream_issues.md` (and legacy `upstream_graduation.md` on older `--reference` sessions) alongside repository source and `git log -S/-L` to verify real platform bugs firsthand, pruning fixed or falsified items from writable `upstream_issues.md`.
2. Allocate an isolated Git worktree under `workspaces/<id>-<slug>/` via `create_maintenance_candidate`, implement the Pass-0 net-subtractive fix cleanly (zero new isolated unit tests or mocks in `tests/`), and verify with `uv run --no-sync python scripts/verify_local.py`.
3. Submit for zero-history cross-family blind `Checker` verification (`BLIND_CHECK`), where the host computes the worktree git fingerprint before and after review and rejects promotion immediately if the worktree mutates during review.
4. Remote `git push` and `gh pr` commands remain blocked by default (`allow_remote_pr_actions=false`) unless explicitly authorized through `CoordinatorAgent.authorize_remote_pr_actions`.
