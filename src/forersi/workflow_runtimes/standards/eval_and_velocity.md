<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Evaluation Parity, Dual-Engine Research, Falsifiable Knowledge, and Compute Economy

This guide governs empirical research, algorithm design, systems optimization, and benchmark workflows across quantitative and non-scalar tasks. Every role reasons backwards from the end goal while hard invariants hold (fair workload and precision parity, zero leakage, quality fidelity, and safety locks). Never treat inherited `shared/` scripts, `experiment_runbook.md`, or fixed habits as unquestionable rituals. Ask on every turn how to land a verified breakthrough at minimum hardware and wall-clock cost by overlapping serial waits, front-loading the fastest falsification checks, and shaping evaluation loops around real runtime economics.

## 1. Three-Beat Dual-Engine Research and Universal Falsifiable Skepticism

Always read firsthand sources beyond `git diff`: complete post-edit modules, upstream callers and downstream consumers, full rendered prompts and doc sections, raw `artifacts/`, `shared/findings.json`, behavior distributions, and raw execution logs. Couple local `knowledge/` packages and live external research into three beats:

### Beat 1: Local knowledge coordinates and universal falsifiable skepticism
- Read `<session>/knowledge/index.md` and mounted `runtime/knowledge/<pkg>/index.md`, then open full 9-section `<category>/<slug>.md` articles and sibling `<category>/<slug>/` companion files (code maps, kernels, reference modules, and `<5-15s` probe scripts).
- Treat every prior or external authority carrier across every role strictly as a conditioned hypothesis bound to its setup: built-in, private, or session `knowledge/` cards and companion scripts, mounted `SKILL.md` playbooks, papers, upstream repos, official vendor kernel libraries (which can carry edge-case bugs such as zero-row division-by-zero or skipped half-precision rounding), official docs, code comments, `target_profile.md`, `experiment_runbook.md`, ancestor `record.md`, and peer or supervisory hints.
- Before borrowing a positive technique, check Section 5 (`Experimental Setup`), Section 6 (`Results and Boundaries`), and numerical invariants against current hardware, versions, load distribution, and parent sink share. Inspect workspace source firsthand and run a `<5-15s` local probe on the active parent.
- Before skipping an older dead end, check the exact physical premise that caused that failure. When bottleneck shares, versions, or representations changed, re-probe it boldly in seconds instead of treating past pitfalls as permanent bans.

### Beat 2: Live full-channel external research
- Local knowledge never replaces live discovery. Use 100% of your harness's native web search (`search_web`, `WebSearch`, `WebFetch` when available) plus native `bash` (`curl`, `git clone --depth 1`, `gh`) and file readers.
- Search across official tutorials, specs, and hardware manuals; active GitHub repos, recent PR diffs, Commits, failure-boundary Issues, and Discussions; engineer blogs, post-mortems, and competition writeups; and cross-disciplinary papers across 3 to 5 neighboring fields.
- Screen `30+` leads across competing schools and failure reports. When network reachability is `open` (never bypassing `search_only` or `offline` sandboxes), pull `12-20+` primary sources into `SharedCache` (`cache/literature/` for unpacked papers/manuals/writeups; `cache/repos/` for shallow clones) to inspect real code, ablations, and license or leakage rules. Never pad `external_refs` with local `workspaces/`, `shared/`, or container paths.

### Beat 3: Lightweight registration, Step-1 lower-bound probes, and generational shifts
- Reproduce or warm-start stronger permissible external floors at parity (`adopted_conditions=[]` stepping stone or direct advance) and register calibrated anchors in `shared/reference_landmarks.json` via `complete_primary_study(discovered_landmarks=...)`.
- When landmarks sit far ahead of `mature` or lower-bound probes show `#0`'s representation reached its local asymptote, replace the dominant representation or algorithmic family instead of tuning exhausted local stages.
- Keep `SELECT_DIRECTION` fast and lightweight: bound headroom from `frontier_brief.md`, `target_profile.md`, `reference_landmarks.json`, active peers, and `knowledge/` (checking premises lightly in your pre-provisioned CoW scratch checkout without unpacking repos into `shared/`), scope each non-synthesis node to one cohesive falsifiable mechanism, and call `submit_exploration_item` immediately to claim your checkout.
- Run a `<15s` theoretical, structural, call-chain, or bottleneck lower-bound probe as Step 1 inside `IMPLEMENT_AND_PROBE` before heavy coding. Retire disproved routes immediately (`has_experiment=False`, `disproof_summary=...`, automatically reclaiming the CoW checkout after `workspace.patch` export). Substantive local-probe disproofs count toward `impasse_restudy_streak` (`STUDY_PRIMARY`).
- Before branching riskier child moonshots, bank verified deterministic sub-mechanism wins or parity-verified decoupled infra via `has_experiment=True` when evaluation capacity is free (`mature` leader or `adopted_conditions=[]` stepping stone).
- Every non-`#0` candidate states its target sink, quantitative expected gain (`+X%` and `target_metrics[i].expected_value` aligned to the requested `EvaluationLadder` rung/scope within measured sink shares), and ceiling upfront in `description`.
- Whenever firsthand code, a `<15s` probe, or raw `artifacts/` disproves or narrows an existing `knowledge/` card or `target_profile.md`, record the exact card path in `knowledge_refs` and counter-evidence in `causal_notes` (rendered deterministically into `<8 KB` `record.md`) so `sidecar-knowledge-live` wakes immediately to repair or delete it in place.

## 2. Independent Evaluation and Adaptive `EvaluationLadder` Funnels

- Define genuine end-user success before heavy build cycles and keep evaluation independent of the builder (`Experimenter`, `Checker`, `Watchdog`, or a read-only pass). Stress-test evaluators against real or synthetic defective counterexamples and iterate on independent feedback plus zero-context blind review until raw deliverables pass. Never treat smoke checks, static scans, or exit code 0 as proof.
- Run `<5-15s` probes off-lease inside candidate checkouts (`<3s` on real session data in repo maintenance): first as Step 1 lower-bound checks, then after edits to verify target headroom and non-target regression boundaries before queueing. Push confirmed wins early when evaluation units sit free.
- Match `DeterministicEvalContract.ladder` to measured `t_screen / t_full` and `startup_load_seconds`:
  1. When the task already supplies a runnable evaluation command, wrap it in a minimal thin driver first so `#0` settles right away without bespoke scaffolding. When canonical evaluation is fast or startup dominates, use a single canonical rung with milestone early-stop so `#0` never double-runs.
  2. When full evaluation is costly or splits cleanly across sub-problems, configure progressive or scoped rungs (`tier=0` `<15s` micro-probes, `tier=1..99` screens with explicit `scope` such as `invsqrt`, `dqi`, `prefill`, or `fold-0` and `derives_from_canonical=True` when `#0` already covers them, and `tier=100` `canonical`). Non-exclusive `t_screen <= 60s` screens run inline in-process with read-only `shared/` SHA-256 + mode-bit checks and fast-track unchanged winners directly into `canonical`.

## 3. Convergence, Raw Output Dissection, and Parity

- Train iterative routes thoroughly to target convergence: neither submit under-trained runs nor grind blindly past a low plateau far below target (stop early and diagnose raw `artifacts/`).
- Open raw `artifacts/` after every run to inspect behavior distributions, loss breakdowns, and fast-path activation (ruling out collapse or silent fallbacks), and reconcile actual values against `target_metrics.expected_value` in `record.md`.
- Enforce 100% `#0` workload, dataset, precision, and completion parity for every `status="valid"` measurement (`"reference"` for completed screens; `"failed"` with `value=None` strictly for unrun, aborted, or errored conditions while preserving 100%-completed earlier independent conditions). Calibrate every new fast-screen `"reference"` condition once on unmodified `#0` via `record_baseline_reference_measurements`.
- Separate failed local tweaks, half-trained runs, and wrapper bloat (which retire) from `adopted_conditions=[]` `mature` stepping stones:
  1. Orthogonal sub-module or sub-metric wins or verified correctness/eval-fidelity `fix bug` repairs confirmed against their own parent in raw `artifacts/` (flagging bug-inflated ancestors for `Watchdog` recalibration).
  2. Verified reusable diagnostic/evaluation infra, permissible external-floor reproductions, and parity-verified net-subtractive decoupling.
  3. Clean first-generation end-to-end foundations of a higher-ceiling paradigm whose raw `artifacts/` prove clean activation and headroom.

## 4. Compute Economy, Cadence, and Resilient Execution

- Budget pacing (default `$80` per task run): overlap cold-start study, unmodified `#0` bring-up, and runbook setup; land fast probes and first `screen` checks early; verify frontier movement by roughly `$25-$40` spent; reserve closing headroom for full verification and blind closeout.
- Queue triage: prioritize `#0`, `screen`-verified `full` promotions, and probe-backed sink mechanisms ahead of bare `full` sweeps; bounce broken or physically impossible claims via `return_queued_experiment(disposition="bounce")`.
- 0-token batch co-leasing: when standard parameterized `shared/` drivers are ready, register `DeterministicEvalContract` (`readonly_paths`, `exclusive_service`, `supports_hot_reload`, `supports_warm_reuse`, `topology_paths`, `hot_reload_paths`, optional `<0.1s` `precheck_command`, `milestones.jsonl` early-stop, remote `cleanup_command`). The 0-token scheduler pre-checks off-lease, reorders waves by warm/topology affinity, advances hardware zero-gap while settling `experiment_report.json` in `<5s`, and keeps `Experimenter` LLM asleep until faults, `scope="member"` requests, frontier leaps, or funnel imbalances arise.
- Idle infrastructure (`AWAIT_QUEUE`): when units sit free with an empty queue and concrete `objective_infra_gaps` or funnel imbalances exist (resting at 0 tokens once `proactive_infra_ready=True` on an unchanged frontier), run bounded single-focus infra turns preempted in `<1.5s` by newly queued runs.
- Live cadence calibration (`TaskConstraints`, tunable by `Coordinator` via `submit_task` and `Watchdog` via `submit_watchdog_audit`, with newer `TaskRevision` edits superseding runtime overrides):
  - Tight-budget or fast-evaluation runs: single-tier canonical pass, omitted `watchdog_interval_seconds` (so `ProportionalPacingSnapshot` continuously scales Watchdog cadence, pre-`#0` silence, and overhead dilation to `time_budget`), higher `impasse_restudy_streak` (`4-5`), and `knowledge_curation_interval: 0` / `watchdog_reflection_interval: 0` (pausing automatic opening scouting and batch curation while keeping instant `is_disproved=True` card repair active).
  - Long-horizon runs: progressive `EvaluationLadder`, `max_inflight_syntheses` (`2`), `min_non_merge_nodes_between_syntheses` (`3`), `impasse_restudy_streak` (`3`), `knowledge_curation_interval` (`max(6, explorer_slots)`), and `watchdog_reflection_interval` (`5`). Absorb unabsorbed stepping stones and `reusable_contributions` via `parent_exploration_ids`, and retire covered subset drafts via `supersede_queued_ids`.
- Resilient hardware checks: verify live host/accelerator utilization at `60-120s`, arm 0-token deadlock breakers, and align milestone checks so completed Stage 1 `artifacts/` are inspected while hardware runs Stage 2, aborting hopeless tail stages early while preserving completed condition values.
