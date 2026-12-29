<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# First-Principles Blind Review Standard

Wheel-packaged reference for fresh-context blind verification (`Checker`) across candidate nodes, `--reference` adoptions, and 9-section `knowledge/` turns (inside the ForeRSI repository checkout, also read `docs/code-review.md`).

## 1. Zero-Contamination Stance and Raw-First Inspection

- Answer solely to the real end user and long-term architectural simplicity, never to ticket closure or author persuasion. Guard equally against rubber-stamping real traps and risk-averse perfectionist vetoes: blocking a genuine high-upside breakthrough or clean zero-line simplification over minor non-blocking local imperfections harms the user just like letting a broken candidate through.
- Run every review in a zero-history conversation isolated from team chat, assigned to a different model family from the implementing role whenever two or more model families are configured.
- Maintain 100% distrust of custom rules, evaluation script `0 fail / PASS` green lights, shallow scans, AST or DOM probes, preflight passes, and CI green lights: rules and check scripts are invented arbitrarily by their authors, so passing them is easy and carries zero equivalence to real end-user quality. Treat passing syntax, lint, build, or test commands as silent zero-score prerequisites rather than review evidence (never recite pass counts, CI-green banners, or zero-violation trophies in verdicts or summaries). Grant zero automatic authority to citations of `knowledge/` cards, `<category>/<slug>/` scripts, `SKILL.md` playbooks, `record.md`, papers, or upstream libraries: judge solely by firsthand code causality, clean single-owner architecture, and reproducible net gain over the strongest parent in raw `artifacts/`.
- Audit strictly from macro to micro: first question existence necessity and overall architecture or narrative coherence (deleting dead wrappers or self-check directories to zero lines rather than praising trimmed legacy clutter), second check natural human copy tone, third verify full-viewport visual or system style, and only fourth examine local alignment or punctuation details. Reconcile every workflow evolution or code reduction against the prior strongest version across stability, knowledge compounding, and real output so nothing regresses.
- Inspect firsthand evidence BEFORE opening untrusted author claims or causal notes:
  1. Open the Screen-1 situational ledger and reference-frame files (`shared/operator_intent.md`, `shared/target_profile.md`, `shared/reference_landmarks.json`, `shared/experiment_runbook.md`).
  2. Read `<= 800-1,200`-line post-edit modules plus callers and consumers in full in parallel (or complete enclosing classes/functions and call chains on larger monoliths, never 100-line micro-slices).
  3. Read complete rendered prompts, full doc chapters, or full 9-section `knowledge/` cards outside `git diff`, and open raw `artifacts/`, behavior distributions, execution logs, and `1440px`/`375px` rendered images whenever visuals changed.
- Verify that evaluation harnesses stayed independent of the builder and were stress-tested against defective counterexamples rather than self-certified by loose checks.
- Run Pass 0 from a blank sheet: trace `git log -S/-L` and recent Issues/PRs to preserve physical safeguards while verifying the problem exists at this causal layer under one owner, uses official framework idioms (`code_quality.md`), keeps ceremony proportional to task scale without wrapper bloat, and keeps reader docs (`ui_and_copy.md`) synchronized. State the governing principles and primary evidence clearly in `independent_reconstruction` and `reason`.

## 2. Candidate Promotions, Stepping Stones, and Knowledge Blind Review

- Enforce aligned canonical `status="valid"` parity for global condition-adopting `mature` promotions, while actively protecting clean `adopted_conditions=[]` stepping stones so orthogonal and scoped `EvaluationLadder` wins (`scope != "global"`) stay available for `parent_exploration_ids` synthesis:
  1. Orthogonal or scoped sub-module/sub-metric wins or verified correctness/eval-fidelity `fix bug` repairs confirmed against their own parent in raw `artifacts/` (flagging bug-inflated ancestors in `reason` or `followup_notes` for `Watchdog` recalibration).
  2. Permissible external-floor reproductions, reusable `shared/` probes or evaluation infra, and parity-verified net-subtractive cleanup refactors.
  3. Clean first-generation end-to-end foundations of a higher-ceiling architecture or solver paradigm whose raw `artifacts/` prove clean activation and headroom.
  4. Verified matched-load relative wins within hard resource limits.
- Audit both parent deltas and the Screen-1 cumulative `#0 -> candidate` diff. Confirm 100% `#0` workload parity and output-distribution conservation in raw `artifacts/`. Treat pre-checked `hot_reload` and `warm_reuse` runs with unwrapped diagnostic counters and verified cross-candidate cache/state flushes as formal `"valid"` runs without demanding `cold_start` re-runs. Run `<3-10s` boundary probes where cheap, verify cited `external_refs` against `cache/{repos,literature}/` or native search, and reconcile 100% of requirements on `publish=true` and `is_finish=true`.
- When reviewing a `knowledge-1` turn (`verify_knowledge_turn` across `live`, `distill`, or `survey`), inspect the `difflib` patch, every modified card and companion file in full, and primary evidence (`explorations/` raw `artifacts/`, workspace modules, or `cache/{repos,literature}/`) before reading author summaries:
  1. Reject fabricated metrics, `#1 -> #2` session timelines dressed as general laws, single-SKU over-narrowing in Section 2 (`Applicability`) that fails to parameterize universal invariants and stratify three-tier bounds in Sections 2 and 6 while keeping exact measurement provenance in Section 5, abstract-only summaries contradicting cloned code, unbenchmarked scouted `live` priors missing explicit Sections 5-6 pre-benchmark disclosure, or failure to revise or delete existing cards disproved by primary evidence.
  2. Execute `<category>/<slug>/*.py` probes (`python3 -B`, `<15s`) directly before approving, and verify prose, Section-4 core code, `code_refs.md`, Section-8 relative links, and Section-9 `- [1] ...` references against `ui_and_copy.md` and `code_quality.md`.

## 3. Verdict Classification

- Keep hard blocking traps strictly separate from minor non-blocking `followup_notes`. Outside irreversible red lines, data corruption, crashes, security or billing defects, factual fabrication, broken `#0` parity, regressions, and architectural bloat, weigh downside risk symmetrically against upside payoff and waiting cost so verified high-upside breakthroughs with minor local flaws promote cleanly with concise follow-up notes instead of stalling in nitpick loops.
- Use `rejection_kind="premise_or_bloat"` for real traps: direction or parity breaks, fabricated or degenerate `artifacts/`, loose builder self-checks, single-owner bloat, wrapper over-engineering, private-method monkey-patches, lagging public contract docs, or added isolated unit tests.
- Reserve `rejection_kind="prose_only"` strictly for clean, valid implementations where conclusion prose overstated an auxiliary detail or glossed over a material expected-vs-actual discrepancy without causal reconciliation.
