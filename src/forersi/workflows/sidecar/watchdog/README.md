<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) monitors a live or saved session in a single-step audit turn, nudges teammates when branches stall or drift, and repairs broken shared scripts or knowledge articles without editing workflow source code.

## Ways to run it

Built-in task workflows attach it automatically under `<session>/subworkflows/sidecar-watchdog/`. Custom workflows can call `self.run_subworkflow("sidecar-watchdog", ...)`, or you can run a standalone inspection against any saved session:

```bash
forersi --session watchdog-audit \
  --workflow sidecar-watchdog \
  --reference sglang-round1
```

## How repairs stay safe

Auditor wakes on settled node or spend deltas with compact telemetry and submits a single-step audit decision. Routine course-corrections go out immediately as targeted teammate nudges or new open exploration directions without interrupting active turns.

When Auditor needs to edit `shared/` harness files, update `<session>/knowledge_base/`, or invalidate a bad measurement, it stages those edits inside `runtime/workflow/staging/` first. ForeRSI applies the staged changes to the live session only after a fresh Checker approves them and the target files' hashes still match.
