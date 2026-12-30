<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) is ForeRSI's resident technical architect and truth-seeker supervising every role in a session, including `Explorer`, `Experimenter`, `Checker`, `Coordinator`, `Knowledge`, outer `Supervisor` on two-layer runs, and `Watchdog` itself.

## Launch and embedding

Inspect a live or saved session standalone using `--reference`:

```bash
forersi --session watchdog-forensics \
  --workflow sidecar-watchdog \
  --reference my-session
```

When attached in-process, `sidecar-watchdog` sleeps at zero idle tokens until `#0` produces its first result (running an immediate opening reality check on baseline authenticity, `runtime/eval/workers/`, and `.private_eval/<session>/` holdout isolation), then patrols gently on self-scheduled intervals (`next_check_after_seconds`) without publishing routine peace-day reports when work is healthy. Every N-th check-in runs a periodic strategic reflection and Watchdog self-audit. `Watchdog` keeps one continuous KV-cached conversation across wakeups and hands off the latest 3 shifts' filtered text views paired with complete raw transcripts plus shift index (`workflow/heritage/<workgroup>--<seat_base>_index.md`) across post-2-compaction `55%` context-watermark rotations and model-quota failovers (`-1..-k`).

## Minimal action set (`submit_watchdog_audit`)

- `messages`: send direct, shell-free human notes to any seat across all roles (`urgent=false` queues at the next step boundary; `urgent=true` interrupts mid-turn only for emergencies).
- `invalidate_nodes` / `restore_node_ids`: invalidate cheating, fake-artifact, or bug-inflated nodes with firsthand evidence saved reversibly so false positives can be undone cleanly.
- `restart_seats`: reset stuck or looping seats cleanly.
- `role_quotas`: set `quota=0` to halt low-ROI sidecars or repair broken capacity (never shrink `Explorer` concurrency to micromanage frontline formations).
- `upstream_graduation_note`: log verified platform bugs or gaps to `upstream_issues.md`.
- `pause_session_reason`: pause the session cleanly (without killing running background experiments) and alert the human operator on severe anomalies.
