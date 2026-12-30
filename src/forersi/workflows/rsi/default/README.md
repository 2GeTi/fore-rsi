<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `rsi-default`

`RsiDefaultWorkflow` (`--workflow rsi-default`) is ForeRSI's default Layer-2 workflow. It supervises an inner Task-layer session (`task-default`, `task-inference`, or a custom workflow) and evolves immutable workflow versions when recurring process bottlenecks appear.

## Quick start

Start a fresh two-layer run (launches an inner task session automatically):

```bash
forersi --session my-run --task path/to/task.md
```

Attach a fresh Layer-2 supervisor onto an existing mid-run Layer-1 session without restarting it:

```bash
forersi run --workflow rsi-default \
  --session my-outer-v2 \
  --attach-inner existing-inner-session
```

## How it works

1. **Supervise and evolve**: `Supervisor` sleeps at zero tokens while the inner session runs healthy. When timer or wave triggers fire, it inspects raw inner trajectories and artifacts firsthand, either leaving healthy runs untouched (`observe`) or writing a clean immutable workflow directory under `workspaces/<id>-<slug>/`.
2. **Safe switching and rollback**: Before switching the inner session, the host checks Python syntax, imports, and Jinja2 templates, pauses the inner session cleanly at a step boundary without killing running background evaluations, and rolls back automatically to the previous version on startup or mid-run faults. Switching to `#0` restores `v0` anytime.
3. **Blind verification**: A zero-context `Checker` compares each candidate workflow against `v0` using raw files and inner evidence before promotion.

## Decoupling and ownership

- **Single-owner handoff**: `<inner>/runtime/parent_outer_session.json` is the single source of truth for outer ownership. When a stopped prior outer session is replaced via `--attach-inner`, the old outer session stops claiming budget, UI ownership, or stop/delete cascades for that inner session; live outer sessions cannot be hijacked.
- **Unified budget and Watchdog**: Outer and managed inner sessions share one combined budget and symmetric `--pause-after-cost` ledger (anchored above pre-existing inner spend when adopting a mid-run session), supervised by one unified `Watchdog`.
- **Three-layer boundary**: Single-seat hiccups belong to `Watchdog`, recurring workflow flaws belong to `rsi-default`, and verified platform bugs go to root `upstream_issues.md` for Layer-3 `forersi-maintain`.
