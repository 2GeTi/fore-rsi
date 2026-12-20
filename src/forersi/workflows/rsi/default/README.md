<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `rsi-default`

`RsiDefaultWorkflow` (`--workflow rsi-default`) treats a task workflow package itself as the `#0` codebase to improve.

Instead of patching a single task's live files, `rsi-default` reads transcripts and lineage metrics from real task sessions and edits candidate workflow directories (`workflow.py`, prompt templates, and built-in knowledge articles). It then validates whether those workflow changes speed up inner task breakthroughs.

## Run it

Evolve a workflow from a completed or running session, then pass any promoted `mature` workflow directory directly to `--workflow` on new tasks:

```bash
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-default/rsi-inference.md

forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --task tasks/inference/sglang-throughput.md
```

## Roles

| Role | What it owns |
| --- | --- |
| `Coordinator` | Sets workflow-evolution goals, tracked inner sessions, and budgets. |
| `Supervisor` | Runs a two-step supervision cycle over raw inner transcripts and timing data, maintains delta-only candidate workflow directories within `#0` prompt budgets, and triggers live hot-switches. |
| `Checker` | Reviews an objective workspace change ledger, candidate workflow code, and inner-session results in a fresh blind session (resetting bloated or off-premise candidates cleanly while allowing in-place fixes for local defects). |

## How it interacts with inner sessions

`SessionMonitor` watches tracked inner sessions on disk at zero idle token cost, waking Supervisor only when an inner node settles, a Watchdog repair lands, or a process faults.

Unless a physical blocker halts the inner session, the active workflow settles at least one non-baseline inner node before Supervisor switches in a new candidate via `<inner>/runtime/.workflow-switch`. ForeRSI archives the previous workflow automatically and rolls back in under a millisecond if a new template or hook fails to load.

`sidecar-watchdog` and `rsi-default` stay strictly separate. Watchdog repairs one session's live `shared/` scripts or queue under current rules, whereas `rsi-default` evolves reusable workflow code and refreshes core runtime requests in `shared/upstream_graduation.md`.
