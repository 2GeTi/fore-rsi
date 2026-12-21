<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) is a zero-idle-token oversight circuit breaker for live or saved sessions. `Watchdog` maintains a continuous KV-cached conversation (rotating only on causal accountability resets, outer replacements, or context-watermark handoffs) across adaptive check-in horizons and immediate physical anomaly wakes, auditing both itself and every visible participant: Layer-1 `Watchdog` checks Layer-1 workers and `Checker`-approved `mature` nodes without seeing Layer 2, while a Layer-2 `Watchdog` sees both Layer 2 (`Supervisor`, outer `Checker`) and the managed Layer-1 session (`Explorer`/`Experimenter`, inner `Watchdog`, inner `Checker`). It steers healthy in-flight turns with objective facts, restarts drifted turns with clean four-section Turn-1 briefings, and repairs invalid pool measurements without editing workflow source or ghostwriting `knowledge_base/`.

## Run it

```bash
forersi --session watchdog-forensics \
  --workflow sidecar-watchdog \
  --reference sglang-round1
```

## Package layout

| Path | Responsibility |
| --- | --- |
| `workflow.py` | `SidecarWatchdogWorkflow` binding target-session directories, access scopes, and inherited parent prompt overlays |
| `attach.py` | In-process attachment helper mounting `<session>/subworkflows/sidecar-watchdog/` whenever `Watchdog` quota is active |
| `watchdog_loop.py` | `Watchdog` and `Coordinator` roles, dual-race anomaly and horizon wakeups, sub-second steer/kick execution, causal Watchdog rotation, and report publishing |
| `checkpoint.py` | Durable checkpoint schema storing adaptive check-in timestamps, expected physical deltas, and observed node watermarks |
| `prompts/` | Jinja2 templates for Priority-0 work-logic diagnosis and expectation reconciliation |
