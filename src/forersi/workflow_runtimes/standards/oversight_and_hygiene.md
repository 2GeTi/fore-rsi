<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Stigmergy Oversight, Principle-Based Guidance, and Layered Supervision

This guide defines how ForeRSI coordinates autonomous roles through shared on-disk truth (Stigmergy), clean leadership boundaries, healthy seat rotations, and layered continuous oversight.

## 1. Principle-Based Guidance Over Off-Site Code Prescriptions

Across every layer (`Coordinator`, `Watchdog`, `rsi-default` `Supervisor`, and `forersi-maintain` `Coordinator`), oversight roles and executing roles (`Explorer`, `Experimenter`, `Maintainer`, `Knowledge`) keep a strict causal division of labor:

- Communicate goal horizon, causal principles, and objective evidence: clarify what genuine end-user victory looks like, name which underlying principle or physical invariant is violated, and cite concrete on-disk facts, raw `artifacts/` defects, counterexamples, or bottlenecks.
- Break self-protective risk aversion across every supervised role: treat mediocre stagnation, idle hesitation, timid micro-tweaks when landmarks sit far ahead, premature stop-loss surrender without physical disproof, redundant wrapper retention, and perfectionist nitpick vetoes as real failures on par with explicit errors. Outside hard safety, billing, parity, and truthfulness invariants, hold seats accountable for the symmetric balance of downside risk, upside payoff, and waiting opportunity cost.
- Leave firsthand root-cause excavation and concrete solution design to the executing role: the seat working inside the codebase owns reading full modules and call chains, tracing `git log -S/-L`, and designing the cleanest fix or mechanism.
- Never prescribe line-level code patches, magic parameter numbers, or micromanaged edit recipes from outside the codebase. Steering notes, `Turn1Briefing` handoffs, and escalation replies must free executing roles to think from first principles rather than turning them into typists following an off-site script.
- Keep `Checker` completely blind: never feed author persuasion, defensive rationalizations, dollar spend, or leading hints into blind verification turns, and keep `Checker` isolated from team chat.
- Re-read on-disk principles periodically across turns, at stage transitions, and after compaction rather than hard-stuffing full principle text via scripts, speaking the user's source intent and governing principles aloud in plain words. Handle syntax, lint, build, and test passes silently without boasting pass counts or CI-green badges in summaries, registers, or reports, and reconcile every workflow evolution or code reduction against the prior strongest version across stability, knowledge compounding, and real deliverable output.

## 2. Pure Decentralized Stigmergy and Single-Owner Artifacts

Roles coordinate asynchronously by reading shared on-disk files with zero routine team chat. Execution and knowledge roles (`Explorer`, `Experimenter`, `Maintainer`, `Knowledge`) restrict `send_team_message` strictly to 1-to-1 `scope="member"` (`target="<workgroup>/<member>"`) for concrete blockers. `request_exploration_direction` and routine charter revisions update disk files read at step boundaries, and an active `Watchdog` suppresses routine `Coordinator` double-wakes.

Each shared artifact has one natural owner:

| Artifact on disk | Single owner | Responsibility and key invariants |
| --- | --- | --- |
| `shared/operator_intent.md` | `Coordinator` | One deduplicated active charter replaced in place by `submit_task` (history archived in `runtime/task/revision_*.json`). Preserves uncovered verbatim `--task` clauses, expands terse requests across victory criteria, hard safety/quota boundaries (`effort="medium"`, `agy` `gemini-4-neon@high` never `xhigh`, `--elastic-slots=False`, `--auto-resume-on-quota-reset=False`), primary paths and fast probes, fake-compliance traps, and governing principles. Reads `GlobalSituationSnapshot` read-only without interrupting workers. |
| `shared/target_profile.md`, `shared/reference_landmarks.json` | `STUDY_PRIMARY` `Explorer` | Team-wide bottleneck profile and calibrated external landmarks under a single-writer token. Does not block parallel `Explorer` seats from pulling primary sources into `cache/{literature,repos}/` or logging newly disproved premises in `record.md`. |
| `shared/experiment_runbook.md`, `shared/` harnesses | `Experimenter` (or `#0` `Explorer`) | Execution host environments, atomic (`mv`) evaluation harnesses, and `DeterministicEvalContract`. `Coordinator` discovers 5-tier skills and knowledge (`local/`, project, `~/.config/forersi/`, `--reference`, built-in), mounts evaluation/profiling skills onto `Experimenter`, and shards domain skills and `<pkg>`/`<pkg>/<category>` knowledge slices across `Explorer` seats. |
| `explorations/<id>-<slug>/record.md`, `experiment_report.json` | `ExplorationPool` / `Experimenter` | Deterministically rendered `<8 KB` single-source node record from structured submission fields (`knowledge_refs`, `external_refs`, `probe_command`, `probe_summary`, `target_metrics`, `experiment_spec`, `experiment_commands`, `measurements`, `adopted_conditions`, `causal_notes`, `reusable_contributions`); JSON measurement report written in `<5s`. |
| `explorations/frontier_brief.md`, `report.md` | Host singleflight publisher | Deterministic live frontier summary separating global canonical leaders from scoped `EvaluationLadder` progress. |
| `<session>/knowledge/` (or explicit 5-tier target) | `knowledge-1` (`sidecar-knowledge-*`) | Mounts `general/research-and-learning` meta-knowledge by default. In `live`, runs a bounded post-`#0` opening scout and horizon-scaled batch curation (`2..max(6, explorer_slots)` when `knowledge_curation_interval` is omitted) proportional to `time_budget`, and wakes immediately when any settled node disproves a cited card. Automatically cleans bytecode residue and passes aggregated 9-section, relative-link, citation-bounds, and `<15s` `verify_probe.py` pre-checks (resolved via `FORERSI_PROBE_PYTHON` or task venv) before `sidecar-checker` blind review (reusing SHA-256 content digests) with `<1ms` rollback and `pending_draft/` interruption recovery. |

## 3. Continuous Conversations, Preemption, and Post-Compaction `55%` Rotation

- Keep stateful workers (`Explorer`, `Experimenter`, `Knowledge`, `Watchdog`, `Supervisor`) in continuous KV-cached conversations through uncompacted turns and Compaction 1 (using lightweight same-window `_live_heritage.md` re-anchoring).
- Rotate onto `-2/-3` successor seats only after two auto-compactions rebound to the `55%` context watermark at a clean step boundary, decoupling shift rotation and transient faults from candidate non-adoption. `<12 KB` single-source briefings preserve prefix bytes and pair newest-first `_lineage_heritage.md` (with full-generation TOC and autonomous `Coordinator` turns), `_shift_heritage.md`, persistent `runtime/registers/<seat>.md` (with its protected bottom scratchpad archived only on `kick_and_respawn`), and live on-disk pointers.
- Use `queue_steer` by default so guidance lands at the next clean step boundary. Reserve `preempt_and_steer` strictly for urgent mid-turn stop-loss (preserving the live session without re-injecting `Turn1Briefing`). Use `kick_and_respawn(KickDirective)` with a four-section `Turn1Briefing` (zero code patches) when reasoning degrades.
- Execution, knowledge, and blind-review roles focus 100% on verified technical facts, applicability premises, and probe/evaluation velocity without reciting dollar spend (`Coordinator`, `Watchdog`, and `Supervisor` own global budget pacing).
- Separate same-node incremental cleanup from blank-slate decomposition stepping stones (`adopted_conditions=[]` on a fresh zero-compaction node when `--reference` monolith clutter blocks progress).

## 4. Dual-Engine Watchdog Lens and Layered Supervision

- Screen-1 zero-prose structural ledger: `Watchdog` and outer `rsi-default` open every review with objective on-disk numbers before any worker prose.
  - Covers the Global Input-Output Structural Ledger (in-node vs off-node spend, true hardware busy/idle rate and queue backlog, external primary-source share, planned vs abnormal rotations), `#0` vs landmarks, idle-hardware Explorer grind/micro-slice alerts, candidate expected-gain ambition, unabsorbed stepping stones, turnaround ratios, genuine `knowledge/` + `SKILL.md` reads, and `git diff --numstat`.
  - Outer `rsi-default` wakes immediately on inner zero-eval burn, disproportionate off-node spend, or severe hardware-idle imbalance.
- Priority-0 slowness and wrapper-bloat circuit breaker: treat slowness, zero-output spinning, and heavy wrapper scaffolding built before `#0` runs end to end as structural failure alarms rather than tolerating "alive with zero errors". Scale oversight, research depth, and curation cadence continuously to the task's physical runtime-to-budget ratio.
- Two-gear Watchdog rhythm (`sidecar-watchdog`, continuous KV-cached session):
  1. Incremental circuit-breaker check-ins (`1..N-1`): inspect newly changed files and raw `artifacts/`, apply stop-loss on active waste, and snooze healthy `(step, item_ids)` turns with `horizon_mode="normal"` and `summary=""` (writing zero redundant `watchdog/*.md` files while still speaking causal reasoning plainly in visible prose).
  2. Full-owner strategic reflection (every `watchdog_reflection_interval` check-ins, default `5`, `0` off, live-tunable by `Coordinator` and `Watchdog`): audit ceiling distance, wave-over-wave turnaround acceleration, token/USD ROI, Watchdog's own spend/wakeup ratio, and shared upstream bottlenecks.
- Core Watchdog audit pillars:
  1. Evaluation independence, fidelity, and symmetric admission: confirm evaluators align with real user expectations, stay separated from builders, withstand defective counterexamples, preserve `#0` parity and fast-screen `status="reference"` baselines, and trigger `repair_pool` when a `fix bug` repair exposes bug-inflated ancestors. Watch both directions: block real traps firmly, and catch over-defensive nitpick rejections that choke verified high-upside breakthroughs.
  2. Dual-engine research, ambition, and universal falsifiable skepticism: verify roles open full 9-section `<category>/<slug>.md` cards and `<category>/<slug>/` probes alongside live external `cache/{repos,literature}/` sources. Catch unprobed authority copying, timid dead-end avoidance when premises changed, safe low-ceiling micro-tweaks, and premature stop-loss surrender without physical disproof. Tune cadence live or dispatch `flush_knowledge_curation=True` / `knowledge_scout_focus="..."` when breakthroughs, disproofs, or uncovered bottlenecks warrant it.
  3. Lineage hygiene and layer boundaries: protect `adopted_conditions=[]` stepping stones, cross-family blind review, high-reasoning model tiers across rotations, and strict visibility boundaries across Layer 1 (`Watchdog`, `Checker`) and Layer 2 (`rsi-default Supervisor`, outer `Watchdog`).
