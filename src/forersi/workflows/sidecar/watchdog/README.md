<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) acts as a zero-idle-token Priority-0 work-logic circuit-breaker over live or saved sessions without fixed-interval polling or file-ghostwriting bloat.

## Package layout

- `workflow.py`: `SidecarWatchdogWorkflow` binding target-session directories and overlay prompts.
- `attach.py`: `run_attached_watchdog_sidecar` mounting `<session>/subworkflows/sidecar-watchdog/` whenever `Watchdog` quota is active.
- `watchdog_loop.py`: `AuditorAgent`, `InFlightPulseMonitor` anomaly-only wakeups, `<1s` decentralized `kick_and_respawn` / `preempt_and_steer`, and purely causal missed-interception self-rotation.
- `checkpoint.py` and `prompts/`: durable checkpointing and overridable Jinja2 templates.

## Standalone usage

```bash
forersi --session watchdog-forensics \
  --workflow sidecar-watchdog \
  --reference sglang-round1
```
