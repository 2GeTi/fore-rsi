<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Distill Verified Findings and Falsified Hypotheses into Reusable Knowledge

Separate raw per-round working logs from curated, topic-organized knowledge. Keep transient hypotheses, command outputs, and host-specific runbooks in their session working files, while distilling verified domain mechanisms, diagnosed negative results, and recurring team process lessons into `<session>/knowledge_base/` so parallel branches, human reviewers, and outer-loop RSI evolution can read and reuse them directly.

## Motivation

During a multi-hour run with parallel Explorers, crucial insights get buried fast. Parallel Explorers run in independent continuous conversations and do not see each other's internal transcripts: if Explorer 2 spends forty minutes proving that a tempting approximation violates numerical stability above sequence length 16K, and leaves that explanation buried halfway down `explorations/5-approx-test/record.md`, Explorer 4 or a later run can easily waste another round rediscovering the exact same trap. Similarly, when the Watchdog spots the team repeatedly restarting heavy services cold between conditions or misreading partial slice metrics, a one-off chat nudge fixes the current turn, but newly spawned or resumed agents lack a clean reference unless the underlying lesson is distilled.

Conversely, treating a knowledge base as an unfiltered diary destroys its value just as quickly: dumping unverified hunches, raw benchmark tables, machine-specific `/tmp` paths, or chronological `item-7-notes.md` files creates clutter that neither humans nor agents trust or finish reading.

## Principles and Judgment

Effective knowledge curation rests on two separations:

1. Separate domain `knowledge` from process `meta-knowledge`. Domain `knowledge` explains how the target system, model, algorithm, or phenomenon behaves: what works, what fails, why, and under what conditions (primarily distilled by Explorers and Experimenters). Process `meta-knowledge` explains how the team should investigate, design experiments, verify claims, and coordinate effectively (primarily distilled by the Watchdog from cross-branch patterns, and by researchers when an experimental method proves decisive).
2. Separate raw session traces from portable topic entries, and scope negative findings strictly to their tested assumptions. Per-item `record.md` files, `watchdog/<member>-review-<n>.md` snapshots, and `shared/experiment_runbook.md` own chronological execution details, routine single-attempt falsifications, and local host bindings. `<session>/knowledge_base/` owns self-contained, topic-indexed articles covering durable cross-branch mechanisms or rigorously scoped bounds, always distinguishing true physical or mathematical floors of the problem from conditional limits of one specific formulation, representation, or design (naming which assumption blocked it and what structural change breaks that assumption, never declaring an open sub-problem "closed" from one approach's failure).

## Practice

1. Check the existing `index.md` under `<session>/knowledge_base/knowledge/` and `meta-knowledge/` before writing. Organize files by durable topic (`<category>/<target-and-mechanism>.md`), updating and merging into an existing entry when new experiments sharpen its scope rather than creating chronological duplicates.
2. Write or update a `knowledge` entry directly on disk when an exploration establishes a reusable positive mechanism, an empirical scaling law/bottleneck discovery, or a cross-branch conditional boundary. Write a detailed `Motivation` grounded in a concrete scenario and tension, explain the causal mechanism and governing assumptions in `Principles and Analysis`, describe the `Method` and reproduction prerequisites without hardcoding private host credentials or ephemeral scratch paths, state quantitative `Results and Boundaries` (including what breaks a local ceiling), and cite the supporting exploration records or code revisions in `References`.
3. Curate `knowledge` and `meta-knowledge` entries directly on disk under `<session>/knowledge_base/` during Watchdog audits (`action='intervene'` with `modified_paths` -> blind `Checker` verification) when cross-branch evidence reveals a recurring process bottleneck, evaluation-fidelity trap, or redundant/overstated negative entries that are acting as an echo chamber. Merge overlapping notes into one canonical article and remove superseded `<category>/<slug>.md` files (along with any companion `<category>/<slug>/` directory and `index.md` bullet) directly inside `<session>/knowledge_base/`.
4. Keep `<session>/knowledge_base/<kind>/index.md` synchronized with `<category>/<slug>.md` files in the same language as the task using `- [Title](<category>/<slug>.md): <one-sentence summary>` bullets grouped under `## <Category>` headings so `report.md`, `frontier_brief.md`, and `Work progress` stay clean and scannable.

## Boundaries and Exceptions

Do not write a knowledge entry for aborted runs, broken command syntax, inconclusive noisy measurements, or unverified speculation; leave those in the exploration item's `record.md`. Do not copy host-specific SSH aliases, port assignments, or temporary directory paths from `experiment_runbook.md` into `knowledge_base/` entries; keep entries portable so humans or outer-loop RSI reviews can promote valuable session entries straight into built-in workflow baselines without scrubbing private environment state.

## Examples and References

When an Explorer tests dynamic batch coalescing, observes a 24% latency reduction at concurrency 32, and also discovers that coalescing windows above 4 ms degrade single-stream interactivity, recording `request-scheduling/bounded-window-batch-coalescing.md` under `knowledge/` gives sibling synthesis branches both the mechanism and the exact 4 ms boundary. Meanwhile, when the Watchdog observes two branches burning 60% of GPU time recompiling kernels from scratch because per-worktree build directories shadowed the shared compiler cache, distilling `evaluation/shared-compiler-cache-across-worktrees.md` under `meta-knowledge/` stops later workgroups from repeating the mistake and provides a ready-made candidate lesson for outer-loop review.
