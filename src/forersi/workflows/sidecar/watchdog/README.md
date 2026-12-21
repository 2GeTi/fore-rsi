<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) is a zero-idle-token oversight circuit breaker for live or saved sessions. `Watchdog` keeps a continuous KV-cached conversation across adaptive check-in horizons and physical anomaly wakes (rotating only on causal accountability resets, outer replacements, or context-watermark handoffs) to audit itself and every visible role: a single-layer task Watchdog monitors task workers and Checker-approved mature nodes without seeing any outer Workflow layer, whereas an outer `rsi-default` Watchdog sees both the outer Supervisor/Checker pair and the managed inner task session. It steers healthy in-flight turns with objective facts, restarts drifted turns with clean four-section Turn-1 briefings, and repairs invalid pool measurements without editing workflow source or ghostwriting `shared/` or `knowledge_base/`.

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
