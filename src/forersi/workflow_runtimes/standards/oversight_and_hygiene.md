<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Stigmergy Oversight, Principle-Based Guidance, and Layered Supervision

This guide defines how ForeRSI coordinates autonomous roles through on-disk truth (Stigmergy), clean single-owner directories, healthy seat rotations, and layered continuous oversight.

## 1. Principle-Based Guidance Over Off-Site Code Prescriptions

Across every layer (`Coordinator`, `Watchdog`, `rsi-default` `Supervisor`, and `forersi-maintain` `Coordinator`), oversight roles and executing roles (`Explorer`, `Experimenter`, `Maintainer`, `Knowledge`) keep a strict causal division of labor:

- Communicate goal horizon, causal principles, and objective evidence: clarify what genuine end-user victory looks like, name which underlying principle or physical invariant is violated, and cite concrete on-disk facts, raw `artifacts/` defects, counterexamples, or bottlenecks.
- Leave firsthand root-cause excavation and concrete solution design to the executing role: the seat working inside the codebase owns reading full modules and call chains, tracing `git log -S/-L`, and designing the cleanest fix or mechanism.
- Never prescribe line-level code patches, magic parameter numbers, or micromanaged edit recipes from outside the codebase. Steering notes, `Turn1Briefing` handoffs, and escalation replies must free executing roles to think from first principles rather than turning them into typists following an off-site script.
- Keep `Checker` completely blind: never feed author persuasion, defensive rationalizations, or leading hints into blind verification turns.

## 2. Pure Decentralized Stigmergy and Single-Owner Artifacts

Roles coordinate asynchronously by reading session-root briefs and role-owned files on disk with zero routine team chat. Execution and knowledge roles (`Explorer`, `Experimenter`, `Maintainer`, `Knowledge`) restrict `send_team_message` strictly to 1-to-1 `scope="member"` (`target="<workgroup>/<member>"`) for concrete blockers or multi-seat `Experimenter` batch coordination. `request_exploration_direction` and routine charter revisions update disk files read at step boundaries, and an active `Watchdog` suppresses routine `Coordinator` double-wakes.

Each artifact has one natural owner:

| Artifact on disk | Single owner | Responsibility and key invariants |
| --- | --- | --- |
| `<session>/operator_intent.md` | `Coordinator` | One deduplicated active charter replaced in place by `submit_task` (history archived in `runtime/task/revision_*.json`). Preserves uncovered verbatim `--task` clauses, expands terse requests across victory criteria, hard safety/quota boundaries (`effort="medium"`, `agy` `gemini-4-neon@high` never `xhigh`, `--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), primary paths and fast probes, fake-compliance traps, and governing principles. Reads `GlobalSituationSnapshot` read-only without interrupting workers. |
| `<session>/target_profile.md` | `Explorer` (`STUDY`, lock-free) | Session-wide bottleneck profile and calibrated external floors. Any `Explorer` can enter `STUDY` without global write locks, coordinate research angles directly with peers, pull primary sources into `cache/{literature,repos}/`, and record newly disproved premises in `record.md`. |
| `<session>/runtime/eval/workers/<seat>/` | Each `Experimenter` seat | Seat-private evaluation scripts, logs, and optional `cleanup.sh` written in plain code with zero lock tables or evaluation DSL. All `Experimenter` seats read peer worker directories freely and coordinate batches or hardware via `send_team_message`. `Coordinator` mounts evaluation/profiling skills onto `Experimenter` and shards domain skills and `<pkg>`/`<pkg>/<category>` knowledge slices across `Explorer` seats. |
| `<session>/runtime/private_eval/` | `Experimenter` (blind holdout tasks only) | Physically outside `workspaces/`, holding raw hidden questions, ground truth, and per-item logs (`hidden_detail_paths`) visible solely to `Experimenter`, `Checker`, and `Watchdog`. Aggregate and per-domain `metrics`, `checks`, `elapsed_seconds`, and high-level `summary` are shared openly with `Explorer`. |
| `explorations/<id>-<slug>/record.md` and `lineage.sqlite3` | `ExplorationPool` / `Experimenter` | Deterministically rendered `<8 KB` single-source node record from structured submission fields (`knowledge_refs`, `external_refs`, `probe_command`, `probe_summary`, `target_metrics`, `causal_notes`, `reusable_contributions`), paired with objective `ExperimentResultRecord` entries written by `submit_result(...)` without promotion verdicts. |
| `explorations/exploration_map.md`, `<session>/report.md` | Host singleflight publisher | Deterministic live whole-tree causal overview table and session report reflecting verified `lineage.sqlite3` measurements and Checker conclusions. |
| `<session>/knowledge/` (or explicit 5-tier target) | `knowledge-1` (`sidecar-knowledge-*`) | Sole writer mounting `general/research-and-learning` meta-knowledge by default. In `live`, runs an async opening pioneer pass once `#0` settles, then wakes on a gentle timer (when new nodes settle) or direct teammate/`Watchdog` messages, actively scouts external blind spots, and sends 1-to-1 colleague tips when discovering high-leverage leads or shared pitfalls. Edits inside a private draft workspace (`runtime/workflow/draft/`), rebuilds two-level hierarchical indexes (`index.md` -> `<category>/index.md`), checks path safety and link existence, and publishes atomically while clearing stale shadows; `Watchdog` spot-checks asynchronously against primary evidence. |

## 3. Continuous Conversations, Preemption, Pause Safety, and Post-Compaction `55%` Rotation

- Keep stateful workers (`Explorer`, `Experimenter`, `Knowledge`, `Watchdog`, `Supervisor`) in continuous KV-cached conversations through uncompacted turns and Compaction 1. Whenever same-window compaction increments without reaching the rotation watermark, append a plain-language tail reminder pointing to the seat's raw full-conversation transcript and core anchor files so the agent re-reads the complete firsthand context from start to finish without modifying the cached system prefix.
- Rotate onto `-2/-3` successor seats only after two auto-compactions rebound to the `55%` context watermark at a clean step boundary (never on TTL expiry), decoupling shift rotation and transient faults from candidate non-adoption while keeping active nodes, uncommitted worktrees, and in-flight experiments bound to the logical seat name. `<12 KB` single-source briefings preserve prefix bytes and point successors directly at the latest 3 shifts' lossless raw transcript files, the shift directory index (`workflow/heritage/<workgroup>--<seat_base>_index.md`), persistent `runtime/registers/<seat>.md` (with its protected bottom scratchpad archived only on `kick_and_respawn`), and live on-disk anchors (`<session>/operator_intent.md`, `explorations/exploration_map.md`).
- Use `queue_steer` by default so guidance lands at the next clean step boundary. Reserve `preempt_and_steer` strictly for urgent mid-turn stop-loss (preserving the live session without re-injecting `Turn1Briefing`). Use `kick_and_respawn(KickDirective)` with a four-section `Turn1Briefing` (zero code patches) when reasoning degrades.
- Pause vs stop: `--pause-after-cost` and manual pauses stop LLM turns only without killing running background experiments or warm services; only explicit `stop` or session termination runs optional `runtime/eval/workers/<seat>/cleanup.sh` scripts and reaps local process groups.
- Execution, knowledge, and blind-review roles focus 100% on verified technical facts, applicability premises, and probe/evaluation velocity without reciting dollar spend (`Coordinator`, `Watchdog`, and `Supervisor` own global budget pacing).
- Separate same-node incremental cleanup from blank-slate decomposition stepping stones (`adopted_conditions=[]` on a fresh zero-compaction node when `--reference` monolith clutter blocks progress).

## 4. Dual-Engine Watchdog Lens and Layered Supervision

- Screen-1 zero-prose structural ledger: `Watchdog` and outer `rsi-default` open every review with objective on-disk numbers before any worker prose.
    - Covers the Global Input-Output Structural Ledger (in-node vs off-node spend, true hardware busy/idle rate and queue backlog, external primary-source share, planned vs abnormal rotations), `#0` vs landmarks, idle-hardware Explorer grind alerts, candidate expected-gain ambition, unabsorbed stepping stones, turnaround ratios, genuine `knowledge/` + `SKILL.md` reads, and `git diff --numstat`.
    - Outer `rsi-default` wakes immediately on inner zero-eval burn, disproportionate off-node spend, or severe hardware-idle imbalance.
- Priority-0 slowness and wrapper-bloat circuit breaker: treat slowness, zero-output spinning, and heavy wrapper scaffolding built before `#0` runs end to end as structural failure alarms rather than tolerating "alive with zero errors". Scale oversight, research depth, and curation cadence continuously to the task's physical runtime-to-budget ratio.
- Two-gear Watchdog rhythm (`sidecar-watchdog`, continuous KV-cached session):
    1. Incremental circuit-breaker check-ins (`1..N-1`): inspect newly changed files and raw `artifacts/`, apply stop-loss on active waste, and snooze healthy `(step, item_ids)` turns with `horizon_mode="normal"` and `summary=""` (writing zero redundant `watchdog/*.md` files while still speaking causal reasoning plainly in visible prose).
    2. Full-owner strategic reflection (every `watchdog_reflection_interval` check-ins, default `5`, `0` off, live-tunable by `Coordinator` and `Watchdog`): audit ceiling distance, wave-over-wave turnaround acceleration, token/USD ROI, Watchdog's own spend/wakeup ratio, and shared upstream bottlenecks.
- Core Watchdog audit pillars:
    1. Evaluation independence and fidelity: confirm `Experimenter` runs stay independent of builders, withstand defective counterexamples, preserve `#0` parity per `label`, enforce physical `runtime/private_eval/` isolation without leaking per-item hidden errors to `Explorer`, and trigger `repair_pool` when a `fix bug` repair exposes bug-inflated ancestors.
    2. Dual-engine research and universal falsifiable skepticism: verify roles open full 9-section `<category>/<slug>.md` cards and `<category>/<slug>/` probes alongside live external `cache/{repos,literature}/` sources. Catch both blind authority copying (skipping `<5-15s` probes on current setup) and timid dead-end avoidance (when the original failure premise no longer holds). Tune cadence live or dispatch `flush_knowledge_curation=True` / `knowledge_scout_focus="..."` when breakthroughs, disproofs, or uncovered bottlenecks warrant it.
    3. Lineage hygiene and layer boundaries: protect `adopted_conditions=[]` stepping stones, cross-family blind review, high-reasoning model tiers across rotations, and strict visibility boundaries across Layer 1 (`Watchdog`, `Checker`) and Layer 2 (`rsi-default Supervisor`, outer `Watchdog`).
