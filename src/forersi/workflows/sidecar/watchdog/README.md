<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) is ForeRSI's resident technical architect supervising every role in a session, including explorers, experimenters, checkers, coordinators, knowledge writers, and outer supervisors on two-layer runs.

## Quick start

Inspect a live or saved session standalone with `--reference`:

```bash
forersi --session watchdog-forensics \
  --workflow sidecar-watchdog \
  --reference my-session
```

## Patrol lifecycle

- Opening check after `#0`: When attached in-process, `Watchdog` sleeps at zero token cost until `#0` finishes its first run. It then checks baseline authenticity, `runtime/eval/workers/`, and `.private_eval/<session>/` holdout isolation.
- Quiet routine patrols: Afterward, it wakes on self-scheduled intervals (`next_check_after_seconds`) with gentle bounded idle backoff across consecutive clean patrols, resetting immediately on any intervention, activity spike, or explicit wakeup (`0s` for urgent signals and operator steering), and skips writing routine reports while work stays healthy. Every N-th check-in runs a strategic reflection and self-audit.
- Continuous context: `Watchdog` keeps one continuous KV-cached conversation across wakeups and hands off concise shift transcript pointers across post-2-compaction 55% context rotations and model-quota failovers.

## Oversight actions

`Watchdog` submits interventions through `submit_watchdog_audit`:

| Action | Behavior |
| --- | --- |
| `messages` | Sends direct notes to any seat (`urgent=false` queues at the next step boundary; `urgent=true` interrupts mid-turn for emergencies only) |
| `invalidate_nodes` / `restore_node_ids` | Invalidates cheating, fake-artifact, or bug-inflated nodes reversibly with firsthand evidence, or restores proven false positives |
| `restart_seats` | Resets stuck or looping seats cleanly |
| `role_quotas` | Sets `quota=0` to halt low-ROI sidecars or repair broken capacity without shrinking `Explorer` concurrency to micromanage frontline seats |
| `max_concurrent_direction_selections` | Adjusts concurrent `SELECT_DIRECTION` claims dynamically (default `2`) when branches collide or run cleanly in parallel |
| `upstream_graduation_note` | Logs verified ForeRSI platform bugs or gaps to `upstream_issues.md` |
| `pause_session_reason` | Pauses the session cleanly without killing running background experiments and alerts the human operator on severe anomalies |
