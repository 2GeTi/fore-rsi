<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Distill Verified Findings and Falsified Hypotheses into Reusable Knowledge

Separate raw per-round working logs from curated, topic-organized knowledge. Keep transient hypotheses, command outputs, and host-specific runbooks in their session working files, while distilling verified domain mechanisms, diagnosed negative results, and recurring team process lessons into `<session>/knowledge_base/` so parallel branches, human reviewers, and outer-loop RSI evolution can read and reuse them directly.

## Motivation

During a multi-hour run with parallel workgroups, crucial insights get buried fast. Sibling workgroups forked from an early baseline snapshot do not share each other's subsequent conversation histories: if workgroup 2 spends forty minutes proving that a tempting approximation violates numerical stability above sequence length 16K, and leaves that explanation buried halfway down `explorations/5-approx-test/record.md`, workgroup 4 or a later run can easily waste another round rediscovering the exact same trap. Similarly, when the Watchdog spots the team repeatedly restarting heavy services cold between conditions or misreading partial slice metrics, a one-off chat nudge fixes the current turn, but newly spawned or resumed agents lack a clean reference unless the underlying lesson is distilled.

Conversely, treating a knowledge base as an unfiltered diary destroys its value just as quickly: dumping unverified hunches, raw benchmark tables, machine-specific `/tmp` paths, or chronological `item-7-notes.md` files creates clutter that neither humans nor agents trust or finish reading.

## Principles and Judgment

Effective knowledge curation rests on two separations:

1. Separate domain `knowledge` from process `meta-knowledge`. Domain `knowledge` explains how the target system, model, algorithm, or phenomenon behaves—what works, what fails, why, and under what conditions (primarily distilled by Explorers and Experimenters). Process `meta-knowledge` explains how the team should investigate, design experiments, verify claims, and coordinate effectively (primarily distilled by the Watchdog from cross-branch patterns, and by researchers when an experimental method proves decisive).
2. Separate raw session traces from portable topic entries. Per-item `record.md` files, `watchdog/<member>-review-<n>.md` snapshots, and `runtime/workflow/experiment_runbook.md` own chronological execution details and local host bindings. `<session>/knowledge_base/` owns self-contained, topic-indexed articles written clearly enough that a human or future workflow unfamiliar with the session transcript can understand the motivation, causal reasoning, method, and boundaries on first read.

## Practice

1. Check the existing `index.md` under `<session>/knowledge_base/knowledge/` and `meta-knowledge/` before writing. Organize files by durable topic (`<category>/<target-and-mechanism>.md`), updating and refining an existing entry when new experiments sharpen its scope rather than creating chronological duplicates.
2. Record a `knowledge` entry when an exploration concludes with either a verified positive mechanism, an empirical law/bottleneck discovery, or a cleanly diagnosed negative result (falsification). Write a detailed `Motivation` grounded in a concrete scenario and tension, explain the causal mechanism in `Principles and Analysis` (especially why a plausible negative idea failed), describe the `Method` and reproduction prerequisites without hardcoding private host credentials or ephemeral scratch paths, state quantitative `Results and Boundaries`, and cite the supporting exploration records or code revisions in `References`.
3. Record or update a `meta-knowledge` entry when Watchdog audits (or cross-round reviews) reveal a recurring bottleneck, evaluation-fidelity trap, or high-leverage research/collaboration practice backed by concrete evidence in transcripts and pool records. Detail the real-world pitfall and its observable warning signs in `Motivation`, state clear decision criteria in `Principles and Judgment`, give executable steps in `Practice`, note `Boundaries and Exceptions` so heuristics do not harden into blind gates, and cite concrete session cases in `Examples and References`.
4. After writing or updating `<session>/knowledge_base/<kind>/<category>/<slug>.md` in the same language as the task, register it with `record_knowledge_entry` so `index.md` and `report.md` stay synchronized atomically.

## Boundaries and Exceptions

Do not write a knowledge entry for aborted runs, broken command syntax, inconclusive noisy measurements, or unverified speculation—leave those in the exploration item's `record.md`. Do not copy host-specific SSH aliases, port assignments, or temporary directory paths from `experiment_runbook.md` into `knowledge_base/` entries; keep entries portable so humans or outer-loop RSI reviews can promote valuable session entries straight into built-in workflow baselines without scrubbing private environment state.

## Examples and References

When an Explorer tests dynamic batch coalescing, observes a 24% latency reduction at concurrency 32, and also discovers that coalescing windows above 4 ms degrade single-stream interactivity, recording `request-scheduling/bounded-window-batch-coalescing.md` under `knowledge/` gives sibling synthesis branches both the mechanism and the exact 4 ms boundary. Meanwhile, when the Watchdog observes two branches burning 60% of GPU time recompiling kernels from scratch because per-worktree build directories shadowed the shared compiler cache, distilling `evaluation/shared-compiler-cache-across-worktrees.md` under `meta-knowledge/` stops later workgroups from repeating the mistake and provides a ready-made candidate lesson for outer-loop review.
