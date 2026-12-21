<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# First-Principles Blind Review Standard

Wheel-packaged reference for fresh-context blind verification (`Checker`) across tasks, workflows, and repositories (inside the ForeRSI repository, read `docs/code-review.md`).

## 1. Reference-Frame Gap First, Raw Output Dissection & Pass-0 Causal Check

- Proactively inspect firsthand raw content beyond `git diff` and re-read review/domain principles in full without waiting for reminders: use `git diff` strictly to locate modified paths, and NEVER base blind review or acceptance on `git diff` hunks alone. Before reading any author claim headline, reflection, or `record.md` prose, inspect the deterministic `Zero-Prose Telemetry Header` and external reference-frame files (`shared/target_profile.md`, `shared/research_corpus.md`, `shared/reference_landmarks.json`), read the complete post-edit target source files on disk plus upstream callers and downstream consumers end to end (including `shared/` and `tests/`, checking full-chain ordering, single-owner state, and leftover dead code), read complete rendered prompts and full document chapters from start to finish outside the diff, and open raw runtime outputs (`artifacts/`, step-by-step or sample-by-sample actual behavior distributions, and raw execution logs) directly (never relying on secondhand summaries, statistical counters, or a silent `read_file` box-tick). Explicitly state the governing principles you applied alongside your firsthand full-module and raw-output findings in `independent_reconstruction` and `reason`.
- Confront the external reference-frame gap directly and open raw output files in `artifacts/` to check actual behavior distributions, per-stage or per-bucket loss breakdowns, training convergence to the expected target level, and factual alignment with the author's `working_mode_reflection`.
- Run Pass 0 from a blank sheet: verify that the targeted problem exists in primary evidence, belongs at this causal layer under a single natural state owner, and generalizes beyond observed samples. Reject (`premise_or_bloat`) candidates that ignore a known substantially stronger permissible external open-source floor or warm-start asset to reinvent a weak wheel from scratch, cut training or optimization short far below the expected target level, exhibit degenerate actions or silent mechanism fallback in raw `artifacts/` while relying on beating a weak `#0` to claim `mature` promotion, or stack local special-case patches, regex bans, triple-fallback glue, unmotivated constants/seeds, or loosened baseline assertions.

## 2. Stepping-Stone Encouragement, Proportional Verification & Full-Charter Accounting

- Encourage clean `adopted_conditions=[]` (`mature` stepping-stone) promotion for verified first-time permissible external-floor reproductions, reusable `shared/` capability-probe and evaluation infrastructure, clean architectural decomposition stepping stones (confirming deleted branches are dead paths with full instance-by-instance output parity across evaluation splits and degenerate boundaries), and verified matched-load relative wins when hard task resource/latency ceilings remain satisfied.
- Reconstruct what changed independently by reading complete modified/caller/callee modules end to end, verifying 100% `#0` workload parity directly in raw `artifacts/` without re-running expensive suites while executing `<3-10s` real-data or boundary probes where execution is cheap (plus any blind-seed or holdout checks mandated by `shared/operator_intent.md`, reporting held-out regressions strictly by mechanism axis without leaking items). Never request isolated unit tests, and reject newly added isolated unit tests, fake-data fixtures, mock bloat, or leftover trial remnants against `[WORKSPACE CODE FOOTPRINT]`.
- Check cited `external_refs` via `research_search` / `research_fetch_fulltext` (or `SharedCache`), inspect generated plots or visual files on disk, and on `is_finish=True` or full deliverable completion reconcile every requirement against `shared/operator_intent.md` and `task_file`, rejecting any silently dropped scope, stub tail, or "future work" deferral as `premise_or_bloat`.

## 3. Clean Verdict Classification (`premise_or_bloat` vs `prose_only`)

- Separate blocking defects from non-blocking `followup_notes` so minor suggestions never distort pass/fail truth.
- Classify rejections (`approved=False`) accurately:
  - `premise_or_bloat`: bypassing a known stronger permissible external floor to build weak wheels, under-trained truncation below target level, behavioral/mechanism degradation in raw `artifacts/`, direction or generalization error, incomplete charter scope, broken workload parity, newly added unit-test bloat, or wrapper/patch bloat, retiring the node immediately and respawning a de-poisoned worker from a clean parent;
  - `prose_only`: code implementation, training convergence, raw output behavior, full charter scope, and measurements are genuinely valid and clean, and solely `record.md` overstated an auxiliary detail, permitting at most one in-place text correction.
