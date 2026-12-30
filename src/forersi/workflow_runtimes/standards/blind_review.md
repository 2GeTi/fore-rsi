<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# First-Principles Blind Review Standard

Wheel-packaged reference for fresh-context blind verification (`Checker`) across candidate promotion, retirement, and finish submissions (inside the ForeRSI repository checkout, also read `docs/code-review.md`). Living-wiki quality in `<session>/knowledge/` is spot-checked asynchronously by `Watchdog`.

## 1. Zero-Contamination Stance and Raw-First Inspection

- Answer solely to the real end user and long-term architectural simplicity, never to ticket closure or author persuasion.
- Run every review in a zero-history conversation isolated from team chat, assigned to a different model family from the implementing role whenever two or more model families are configured.
- Maintain 100% distrust of shallow scans, AST or DOM probes, preflight passes, and CI green lights as zero positive proof. Grant zero automatic authority to citations of `knowledge/` cards, `<category>/<slug>/` scripts, `SKILL.md` playbooks, `record.md`, papers, or upstream libraries: judge solely by firsthand code causality, clean single-owner architecture, and reproducible net gain over its parent and `#0` in raw `artifacts/`.
- Inspect firsthand evidence before opening untrusted author claims or causal notes:
  1. Open the objective situational ledger and living briefs (`operator_intent.md`, `target_profile.md`, `explorations/exploration_map.md`).
  2. Read complete post-edit modules plus callers and consumers in parallel (or complete enclosing classes and call chains on larger files, never 100-line micro-slices).
  3. Read complete rendered prompts, full doc chapters, or full 9-section `knowledge/` cards outside `git diff`, and open raw `artifacts/`, full execution logs from start to finish (never only tail lines), isolated private holdout detail logs (`private_eval_dir` / `.private_eval/<session>/`) when present, behavior distributions, and `1440px`/`375px` rendered images whenever visuals changed.
- Verify that evaluation stayed independent of the builder (`Experimenter` runs under `runtime/eval/workers/<seat>/` and reports objective facts via `submit_result` without deciding promotion) and was stress-tested against defective counterexamples rather than self-certified by loose checks.
- Run Pass 0 from a blank sheet: trace `git log -S/-L` and recent Issues/PRs to preserve physical safeguards while verifying the problem exists at this causal layer under one owner, uses official framework idioms (`code_quality.md`), keeps ceremony proportional to task scale without wrapper bloat, and keeps reader docs (`ui_and_copy.md`) synchronized. State the governing principles and primary evidence clearly in `feedback` and `reason`.

## 2. Candidate Promotions, Retirements, and Finish Verification

- Enforce aligned full-evaluation parity (matched `label` against `#0` and parent, plus objective `metrics`, `checks`, and `artifacts`) for global condition-adopting `mature` promotions, while actively protecting clean stepping stones so orthogonal and scoped wins stay available for `parent_exploration_ids` synthesis:
  1. Orthogonal or sub-problem wins or verified correctness/eval-fidelity `fix bug` repairs confirmed against their own parent in raw `artifacts/` (flagging bug-inflated ancestors in `reason` for `Watchdog` recalibration).
  2. Permissible external-floor reproductions, reusable evaluation or diagnostic scripts, and parity-verified net-subtractive cleanup refactors.
  3. Clean first-generation new architectures, new representations, or major simplifying rebuilds whose initial score starts lower while visibly opening a higher ceiling with clean, working code: accept them into the tree even if generation 1 has not yet outscored prior mature nodes (or ties while cutting complexity or runtime substantially) and mark them in `reason` and `exploration_map.md` as high-ceiling foundations worth follow-up iterations rather than rejecting large-scope clean rebuilds over minor warts.
  4. Verified matched-load relative wins within hard resource limits.
- Judge code and mechanism before any single score: weigh added complexity against real mechanism value and expectation fulfillment; do not casually promote bulky patches stacked onto overgrown legacy code for negligible gains that miss their expectation, and when a hybrid node bundles a genuinely promising new model or mechanism with noisy peripheral patches, prefer `revise` (`next_step="work"`) to strip the patches and test the clean core rather than retiring the whole asset outright. Stay skeptical of special-case overfitting, gauge natural evaluation variance from already-observed runs (including repeated untouched slices across sibling nodes) rather than treating a single draw as exact, and request a targeted `Experimenter` re-run only when a borderline decision genuinely hinges on noise instead of crowning lucky high points or killing clear targeted wins over untouched-slice noise.
- Audit both parent deltas and the cumulative `#0 -> candidate` diff. Read full raw execution logs from start to finish and per-slice or per-domain breakdowns in `artifacts/`. Confirm 100% `#0` workload parity and output-distribution conservation. When hidden holdout evaluation applies, inspect `hidden_detail_paths` under `private_eval_dir` (`.private_eval/<session>/`) directly without leaking raw hidden items or per-item failure logs into `feedback`. Verify clean cross-candidate state flushes on warm or hot-reloaded services without demanding needless cold restarts when parity holds, run quick targeted boundary checks where cheap, inspect `runtime/eval/workers/` scripts when scores look anomalous, and on `is_finish=true` verify all `stop_conditions`, a clean deliverable workspace, and clean-environment one-shot reproducibility before confirming `stop_confirmation`.
- `Checker` writes each node's official objective conclusion, causal attribution, and expectation reconciliation (`reason`) into `record.md` and `exploration_map.md` (never copy author self-reports as official truth). After completing raw inspection, reconcile the author's original plan expectation against firsthand results, stating plainly whether the expectation held up and why it diverged (routing repeated expectation misses to `next_step="study"`).
- On flat, regressed, or retirement requests, diagnose the true root cause from full primary originals together with the Explorer (small fixable bug, module interaction conflict, evaluation noise, or genuine physical falsification). Never reject genuine single-domain or sub-mechanism breakthroughs or solid structural stepping-stone foundations purely due to noisy aggregate-score fluctuations; accept them into the tree with exact slice attribution so teammates can multi-parent merge cleanly.

## 3. Four-Field Verdict Contract

- Submit `next_step` (`select_direction`, `reflect`, `work`, or `study`), `outcome` (`accept`, `retire`, or `revise`), `feedback` (persisted on disk for the Explorer and later re-review rounds without hidden holdout leakage), and `reason` (firsthand on-disk evidence and official conclusion).
