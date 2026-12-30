<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `rsi-default`

`RsiDefaultWorkflow` (`--workflow rsi-default`) is ForeRSI's Layer-2 workflow supervision and evolution layer.

## Core design

- Immutable workflow versions and clean-boundary switching: Both cold-start domain derivation (such as `auto research -> v1/`) and live evolution (`v1 -> v2/`) write standalone immutable workflow directories under `workspaces/<id>-<slug>/`. Before switching, the host verifies Python syntax, module import, and Jinja2 template parsing, cooperatively pauses the inner session at a clean step boundary (never killing running background experiments or using `.stop-<pid>` force-kills), and reloads the inner session on the new directory. Startup or mid-run faults roll back automatically to the previous healthy version while logging the failure reason in `runtime/workflow_archive/history.jsonl` and `runtime/active_workflow.json`. Switching to `#0` rolls back cleanly to `v0` anytime evolution gets messy.
- Single combined spend ledger and symmetric pause-after-cost: Outer and managed inner sessions share one combined budget ledger owned by the outer `TaskRevision`. Private `--pause-after-cost` pauses both layers symmetrically without exposing the threshold to in-session agents or leaving stale `operator_pause.json` locks.
- Pause-safe timers and zero idle bloat: Sleep timers track `task.elapsed_seconds` across pauses (`#70`), wake gently on timer or settled inner waves without 10 Hz polling or swinging cooldown formulas, run zero idle outer knowledge sidecars, and place outer `Supervisor` under the same unified `Watchdog` oversight.
- Strict three-layer ownership: Single-seat hiccups belong to `Watchdog`, recurring cross-node workflow flaws belong to `rsi-default`, and verified platform/runtime bugs are logged into plain Markdown `upstream_issues.md` at the session root for Layer-3 `forersi-maintain` rather than patched around in workflows.
- Zero-history blind Checker: Reviews candidates against clean `v0` (`#0`) using First-Screen Physical Inversion (raw files and inner trajectories first, author claims last) and verifies `proposed_measurements` (`#107`).
