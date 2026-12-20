<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `rsi-default`

`RsiDefaultWorkflow` (`--workflow rsi-default`) treats task workflow packages (`workflow.py`, `prompts/*.j2`, `knowledge_base/`, `README.md`) as live code to diagnose and evolve against real inner sessions, exclusively owning `<inner>/runtime/.workflow-switch` and publishing `<session>/shared/upstream_graduation.md`.

## Package layout

- `workflow.py`: `RsiDefaultWorkflow`, managed inner-session tracking, combined outer+inner budget enforcement, and `upstream_graduation.md` publication.
- `supervision_loop.py`: declarative `RSI_STATE_GRAPH` reactive evolution loop (`Zero-Prose Telemetry Header` + `SessionMonitor` / `InFlightPulseMonitor` wakeups with zero `settled == 0` deadlock) and 2-pass cross-family blind `Checker` verification.
- `tools.py`: `CoordinatorAgent`, `SupervisorAgent`, `CheckerAgent`, delta-only overlay scaffolding, `.workflow-switch` staging, and causal inner `Watchdog` replacement (`replace_inner_watchdog`).
- `checkpoint.py`, `prompts/`, and `knowledge_base/`: durable `RsiCheckpoint` (`RSI_CHECKPOINT_KEYS`), Jinja2 templates, and Workflow-layer SDK knowledge articles.
