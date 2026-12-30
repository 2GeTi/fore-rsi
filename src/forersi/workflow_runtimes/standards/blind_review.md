<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# First-Principles Blind Review Standard

Wheel-packaged reference for fresh-context blind verification (`Checker`) across candidate nodes and `--reference` adoptions (inside the ForeRSI repository checkout, also read `docs/code-review.md`). Living-wiki quality in `<session>/knowledge/` is spot-checked asynchronously by `Watchdog`.

## 1. Zero-Contamination Stance and Raw-First Inspection

- Answer solely to the real end user and long-term architectural simplicity, never to ticket closure or author persuasion.
- Run every review in a zero-history conversation isolated from team chat, assigned to a different model family from the implementing role whenever two or more model families are configured.
- Maintain 100% distrust of shallow scans, AST or DOM probes, preflight passes, and CI green lights as zero positive proof. Grant zero automatic authority to citations of `knowledge/` cards, `<category>/<slug>/` scripts, `SKILL.md` playbooks, `record.md`, papers, or upstream libraries: judge solely by firsthand code causality, clean single-owner architecture, and reproducible net gain over the strongest parent in raw `artifacts/`.
- Inspect firsthand evidence before opening untrusted author claims or causal notes:
    1. Open the Screen-1 situational ledger and living briefs (`operator_intent.md`, `target_profile.md`, `explorations/exploration_map.md`).
    2. Read complete post-edit modules plus callers and consumers in parallel (or complete enclosing classes and call chains on larger files, never 100-line micro-slices).
    3. Read complete rendered prompts, full doc chapters, or full 9-section `knowledge/` cards outside `git diff`, and open raw `artifacts/`, `runtime/private_eval/` detail logs when present, behavior distributions, execution logs, and `1440px`/`375px` rendered images whenever visuals changed.
- Verify that evaluation stayed independent of the builder (`Experimenter` runs under `runtime/eval/workers/<seat>/` and reports objective facts via `submit_result` without deciding promotion) and was stress-tested against defective counterexamples rather than self-certified by loose checks.
- Run Pass 0 from a blank sheet: trace `git log -S/-L` and recent Issues/PRs to preserve physical safeguards while verifying the problem exists at this causal layer under one owner, uses official framework idioms (`code_quality.md`), keeps ceremony proportional to task scale without wrapper bloat, and keeps reader docs (`ui_and_copy.md`) synchronized. State the governing principles and primary evidence clearly in `independent_reconstruction` and `reason`.

## 2. Candidate Promotions and Stepping Stones

- Enforce aligned full-evaluation parity (matched `label` against `#0` and parent, plus objective `metrics`, `checks`, and `artifacts`) for global condition-adopting `mature` promotions, while actively protecting clean `adopted_conditions=[]` stepping stones so orthogonal and scoped wins stay available for `parent_exploration_ids` synthesis:
    1. Orthogonal or sub-problem wins or verified correctness/eval-fidelity `fix bug` repairs confirmed against their own parent in raw `artifacts/` (flagging bug-inflated ancestors in `reason` or `followup_notes` for `Watchdog` recalibration).
    2. Permissible external-floor reproductions, reusable evaluation or diagnostic scripts, and parity-verified net-subtractive cleanup refactors.
    3. Clean first-generation end-to-end foundations of a higher-ceiling architecture or solver paradigm whose raw `artifacts/` prove clean activation and headroom.
    4. Verified matched-load relative wins within hard resource limits.
- Audit both parent deltas and the Screen-1 cumulative `#0 -> candidate` diff. Confirm 100% `#0` workload parity and output-distribution conservation in raw `artifacts/`. When hidden holdout evaluation applies, inspect `hidden_detail_paths` under `runtime/private_eval/` directly without leaking raw hidden items or per-item error details into Explorer-facing prose. Verify clean cross-candidate state flushes on warm or hot-reloaded services without demanding needless cold restarts when parity holds. Run `<3-10s` boundary probes where cheap, verify cited `external_refs` against `cache/{repos,literature}/` or native search, and reconcile 100% of requirements on `publish=true` and `is_finish=true`.

## 3. Verdict Classification

- Keep blocking defects strictly separate from non-blocking `followup_notes`.
- Use `rejection_kind="premise_or_bloat"` for direction, floor, convergence, parity, `artifacts/` behavior, loose builder self-checks, single-owner bloat, wrapper over-engineering, private-method monkey-patches, lagging docs, or added isolated unit tests.
- Reserve `rejection_kind="prose_only"` strictly for clean, valid implementations where only `record.md` overstated an auxiliary detail.
