<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-watchdog`

`SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog`) is ForeRSI's anomaly-triggered Priority-0 technical architect and return-on-compute circuit breaker for live or saved sessions across algorithms, model training, systems and compiler engineering, and Web or interactive product development. During healthy runs, `Watchdog` sleeps at zero idle tokens, skips writing routine `observe` status essays, and programs its own routine wakeup contract via `WatchdogWakePolicy` (`wake_policy` on `submit_watchdog_audit`) above a non-bypassable host safety floor.

Parent workflows (`task-default`, `task-inference`, `rsi-default`, and `forersi-maintain`) initialize `<session>/subworkflows/sidecar-watchdog/` at zero tokens as soon as a task is published with active `Watchdog` quota. `watchdog-1` appears as sleeping in the left sidebar without starting any LLM CLI process until an anomaly or scheduled check-in wakes it. Setting `Watchdog` quota to 0 stops the attached sidecar and reclaims any unused subworkflow directory. Run `--workflow sidecar-watchdog` standalone with `--reference` to inspect any live or saved session externally in read-only forensic mode.

## Launch and embedding

Inspect a live or saved session externally:

```bash
forersi --session watchdog-forensics \
  --workflow sidecar-watchdog \
  --reference my-session
```

When attached in-process, `sidecar-watchdog` inherits the parent's `Watchdog` role quota, prompt overlays (such as domain supervision blocks), read-only custom inspection tools from `extra_role_tools`, and exhaustion state automatically, and participates in cross-subworkflow `send_team_message` (`watchdogs/watchdog-*`). `Watchdog` keeps one continuous KV-cached conversation across wakeups, maintaining a seat-persistent working register under `runtime/registers/` and preserving uncapped `<seat>_shift_heritage.md` and cumulative `<seat_base>_lineage_heritage.md` files across both context-watermark rotations and model-quota failovers (`-1..-k`), while resetting cleanly on causal missed-interception accountability and outer replacements.

## Two-gear rhythm, visibility, and actions

`Watchdog` separates routine incremental circuit-breaker checks from periodic full-owner strategic reflection governed by `constraints.watchdog_reflection_interval` (default 5 check-ins; set to 0 to disable periodic reflection). `Coordinator` can set or adjust `watchdog_reflection_interval` at startup or on any later task revision, and `Watchdog` can fine-tune it live until a newer explicit revision supersedes it. Routine check-ins (`1..N-1`) inspect only newly changed files, queue and idle-unit circuit breakers, and prior intervention follow-through, snoozing verified healthy turns into `normal` quiet posture without writing redundant status files. Every N-th check-in (`#5`, `#10`, ...) runs a full-owner strategic reflection backed by Screen-1 node velocity/token-ROI telemetry and a Watchdog self-utilization ledger (Watchdog cumulative spend share, recent average wakeup interval, `tight` posture ratio, and intervention landing rate) to review unclosed primary bottlenecks, single-node breakthrough magnitude, wave-over-wave node turnaround acceleration, per-node token/USD efficiency, search-tree diversity, and upstream root-cause unblocking.

`Watchdog` reads `shared/operator_intent.md`, seat working registers under `runtime/registers/`, candidate workspaces, `explorations/lineage.sqlite3`, raw `artifacts/`, and live transcripts. Its Screen-1 physical telemetry header opens with a zero-prose Global Input-Output Structural Ledger (in-node including `#0` versus off-node spend share, zero-diff retired spend, true evaluation-hardware busy rate and queue backlog, external primary-source reading share, and planned versus abnormal seat rotations) plus a one-line Runtime Health Pulse (KV-cache cold-read cliffs, account-pool quota lag, and long-running `Experimenter` study turns), alongside mounted skills and knowledge slices, actual transcript reads, category-deduplicated wake triggers, 1-line folded previously reviewed settled nodes, symmetric idle-hardware Explorer step duration and micro-slice read alerts when free units sit with an empty queue, turnaround ratios, candidate expected net gains over their strongest parent, and unabsorbed stepping stones, rotating its own conversation only after two auto-compactions rebound to the `55%` context watermark.

| Action or policy surface | Mechanism on `submit_watchdog_audit` | Effect on the target session |
| --- | --- | --- |
| Healthy check-in | `observe` with empty `summary` | Updates heartbeat watermarks, step snoozes, and `normal` quiet `wake_policy` without writing status files to `watchdog/` |
| Course correction | `queue_steer` or `preempt_steer` | Queues step-boundary guidance into any live or 0-token waiting seat's inbox (resolving rotated seat generations automatically), or interrupts an active running turn in under 1.5 s when immediate waste is imminent |
| Clean context reset | `kick_respawn` | Terminates a drifted turn, archives spend, and relaunches a clean Turn-1 briefing (`preserve_node` or `reset_and_retire`) |
| Pool and cadence repair | `repair_pool` and cadence fields | Invalidates flawed measurements, demotes bug-inflated `mature` nodes, adjusts role quotas, tunes synthesis, restudy, knowledge, and `watchdog_reflection_interval` cadences, flushes `sidecar-knowledge-live` (`flush_knowledge_curation`), or requests non-blocking blind-spot scouting (`knowledge_scout_focus`) |
| Upstream escalation | `intent_ambiguity_notice` or `upstream_graduation_note` | Alerts `Coordinator` on charter ambiguities or records recurring workflow bottlenecks to `shared/upstream_graduation.md` |

On each check-in, `Watchdog` programs its own `wake_policy` (defaulting to `normal` posture, a 180-second minimum quiet window, 64-call single-turn churn stride doubled to 128 on clean zero-micro-slice full-block turns and halved when 100% of evaluation units sit idle with an empty queue during unprobed or micro-sliced Explorer turns, 3-node frontier stall threshold, and 90,000-token zero-probe threshold), while the host zero-token monitor enforces non-bypassable circuit-breaker wakes on hard tool-error loops, idle hardware units with runnable queued runs, sustained queue backlog pressure, held leases without active processes, and pool blockers.

## Operating boundaries

- Oversight without ghostwriting: `Watchdog` never modifies workflow `.py`/`.j2` source files, never ghostwrites `shared/` runbooks or `knowledge/` articles, and never prescribes line-by-line code patch snippets inside steer or kick briefings.
- Causal accountability: If `Watchdog` passes a flawed node via `observe` that `Checker` subsequently rejects on `premise_or_bloat`, the host triggers a causal accountability reset so a fresh zero-corruption `Watchdog` takes over.
