<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) is ForeRSI's anomaly-triggered technical architect and return-on-compute circuit breaker for live or saved sessions across algorithms, model training, systems engineering, and interactive products. During healthy runs, `Watchdog` sleeps at zero idle tokens, skips writing routine `observe` status essays, and programs its own wakeup policy via `WatchdogWakePolicy` above a non-bypassable host safety floor.

Parent workflows (`task-default`, `task-inference`, `rsi-default`, and `forersi-maintain`) initialize `<session>/subworkflows/sidecar-watchdog/` at zero tokens once a task publishes with active `Watchdog` quota. `watchdog-1` stays asleep in the left sidebar without starting an LLM CLI process until an anomaly or scheduled check-in wakes it; setting `Watchdog` quota to 0 stops the sidecar and reclaims unused subworkflow state. Run `--workflow sidecar-watchdog` standalone with `--reference` to inspect any session externally in read-only forensic mode.

## Launch and embedding

Inspect a live or saved session externally:

```bash
forersi --session watchdog-forensics \
  --workflow sidecar-watchdog \
  --reference my-session
```

When attached in-process, `sidecar-watchdog` inherits the parent's `Watchdog` quota, prompt overlays, read-only `extra_role_tools`, and exhaustion state, and participates in cross-subworkflow `send_team_message` (`watchdogs/watchdog-*`). `Watchdog` keeps one continuous KV-cached conversation across wakeups, maintaining a working register under `runtime/registers/` (archiving and clearing its scratchpad automatically at shift rotations and periodic strategic reflections so the file stays bounded) and persisting heritage files under `runtime/workflow/heritage/` (per-shift `<workgroup>--<seat_base>/shift_<NN>_<gen>.md` records of final step conclusions and structured submissions, a compact `<= 8 KB` `..._lineage_heritage.md` cross-generation TOC, and first-compaction `..._live_heritage.md` re-anchors). It rotates at a clean boundary once two auto-compactions rebound to 55% context or unconditionally after three or more compactions, and resets cleanly on causal missed-interception accountability or outer replacement.

## Two-gear rhythm, visibility, and actions

`Watchdog` separates routine incremental circuit-breaker checks from periodic full-owner strategic reflection controlled by `watchdog_reflection_interval` (default 5 check-ins; 0 disables periodic reflection). `Coordinator` can set or adjust this interval on any task revision, and `Watchdog` can tune it live until a newer revision supersedes it. Routine check-ins (`1..N-1`) inspect newly changed files, queue and idle-unit breakers, and prior intervention follow-through, returning healthy turns to `normal` quiet posture without writing redundant files. Every N-th check-in runs a strategic reflection backed by Screen-1 node velocity, cost ROI, and a Watchdog self-utilization ledger (Watchdog spend share, average wakeup interval, `tight` posture ratio, and intervention landing rate).

`Watchdog` reads `shared/operator_intent.md`, seat working registers, candidate workspaces, `explorations/lineage.sqlite3`, raw `artifacts/`, private evaluation outputs under `runtime/private_eval/`, and live transcripts, and performs a live Physical Reality Audit via native read-only host tools across resource conservation, output conservation (including unseen samples and recurrence checks on previously logged defects), and pipeline fidelity (including Check-in #1 verification that blind/unseen holdout inputs, labels, and per-item traces stay out of Explorer-readable `shared/` and `artifacts/`). Its Screen-1 physical telemetry opens with a zero-prose Global Input-Output Structural Ledger (in-node including `#0` versus off-node spend share, zero-diff retired spend, evaluation-hardware busy rate, trailing zero-hardware local self-retirements vs free units, primary-source reading share, and planned versus abnormal rotations), a one-line Runtime Health Pulse (KV-cache cold-read cliffs, account-pool quota lag, and long-running `Experimenter` study turns), explicit deterministic evaluator faults, quarantined leases, and stalled zero-execution queues inside `EvaluationLadder queue & hardware pipeline`, and advance-lag signals inside `Node velocity & ROI` alongside mounted skills and knowledge slices, actual transcript reads, category-deduplicated wake triggers, 1-line folded previously reviewed settled nodes, idle-hardware step duration and micro-slice alerts, turnaround ratios, expected net gains over the strongest parent, and unabsorbed mature branches.

| Action or policy surface | Mechanism on `submit_watchdog_audit` | Effect on the target session |
| --- | --- | --- |
| Healthy check-in | `observe` with empty `summary` | Updates heartbeat watermarks, step snoozes, and `normal` quiet `wake_policy` without writing files to `watchdog/` |
| Course correction | `queue_steer` or `preempt_steer` | Queues step-boundary guidance into a live or waiting seat's inbox (resolving rotated generations automatically), or interrupts an active turn in under 1.5 seconds when immediate waste is imminent |
| Clean context reset | `kick_respawn` | Terminates a drifted turn, archives spend, and relaunches a clean Turn-1 briefing (`preserve_node` or `reset_and_retire`) |
| Pool and cadence repair | `repair_pool` and cadence fields | Invalidates flawed measurements, demotes bug-inflated `mature` nodes, adjusts role quotas, tunes synthesis, restudy, knowledge, and `watchdog_reflection_interval` cadences, flushes `sidecar-knowledge-live` (`flush_knowledge_curation`), or requests blind-spot scouting (`knowledge_scout_focus`) |
| Upstream escalation | `intent_ambiguity_notice` or `upstream_graduation_note` | Alerts `Coordinator` on charter ambiguities or records recurring workflow bottlenecks to `shared/upstream_graduation.md` |

On each check-in, `Watchdog` sets top-level `horizon_mode` (defaulting to `normal` posture) alongside nested `wake_policy` (defaulting to a 180-second quiet window, a 64-call turn churn stride doubled to 128 on clean zero-micro-slice turns and halved when units sit 100% idle on an empty queue during unprobed or micro-sliced Explorer turns, a 3-node frontier stall threshold, and a 90,000-token zero-probe threshold). The host zero-token monitor excludes read-only directory listings (`ls`, `find`, `tree`, `stat`, `du`) from micro-slice counts and carries cumulative turn counts across steers and rotations. It anchors idle-hardware Explorer grind strictly on exogenous `eval_duration_p50_sec` until hardware leaves the all-idle empty-queue state, resamples pulses and pool state after applying Watchdog decisions, and enforces non-bypassable wakes on hard tool-error loops, idle hardware units with queued runs, sustained queue backlogs, held leases without active processes, and pool blockers.

## Operating boundaries

- Oversight without ghostwriting: `Watchdog` never edits workflow `.py` or `.j2` files, never ghostwrites `shared/` runbooks or `knowledge/` articles, and never acts as a second mentor prescribing specific paper IDs, algorithm micro-parameters, code patch recipes, or shell/probe command recipes inside steer or kick briefings.
- Causal accountability and active escalation: If `Watchdog` passes a flawed node via `observe` that `Checker` subsequently rejects on `premise_or_bloat`, the host triggers a causal accountability reset so a fresh `Watchdog` takes over. When deterministic evaluator faults, stalled queues, or unread prior `queue_steer` notes persist across check-ins, `Watchdog` inspects live host state and escalates decisively (`preempt_steer`, `kick_respawn`, waking `Experimenter`, or escalating `Coordinator`) instead of repeating passive `observe` or stacking duplicate `queue_steer` notes.
