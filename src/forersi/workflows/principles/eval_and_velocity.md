<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Evaluation Parity, Systematic Learning, and Compute Economy

This guide governs empirical research, algorithm design, systems optimization, and benchmark workflows across GPU, CPU, scientific simulation, machine learning, and non-scalar design tasks.

## 1. Systematic Primary-Source Learning (Floor vs Ceiling)

- Distrust pretraining priors: models default to average textbook wrappers unless grounded in primary sources. Before proposing mechanisms, inspect complete upstream repositories, official kernel/algorithm implementations, merged PR diffs, and primary paper derivations and ablation tables directly.
- Never rely on web-search snippet summaries or thin tutorial notebooks: when network access is open, shallow-clone reusable upstream repositories atomically into `SharedCache.repos_dir` (temp sibling `.<repo>.tmp-<pid>` renamed on completion); when restricted, fetch complete raw source files, `.diff` views, and HTML papers via read-only web tools, checking license and data-leakage rules upfront.
- Treat community SOTA as your starting floor rather than your ceiling: identify what compromises general-purpose frameworks make and calculate the physical headroom remaining toward hardware Roofline or information-theoretic bounds.

## 2. Falsifiable Bottleneck Modeling and `<5-15s` Discriminating Probes

- Build a seconds-level discriminating probe before any long run: before spending minutes or GPU-hours on a full benchmark matrix, construct a deterministic `<5-15s` local probe or micro-harness in `shared/` (or the workspace) that isolates the dominant bottleneck and correlates directly with the real target objective.
- Treat `shared/target_profile.md` as a live falsifiable scientific model owned by the `STUDY_PRIMARY` single-writer token:
  1. `cold_start`: decompose latency, error, or objective loss against theoretical bounds before Wave 1;
  2. `calibrate_baseline`: immediately calibrate predicted hotspot shares against `#0` raw `artifacts/` once baseline settles;
  3. `restudy_impasse`: whenever consecutive branches stall or a core premise is disproved, deliberately route back into `STUDY_PRIMARY` to read primary literature and refactor the problem representation instead of blindly sweeping hyperparameters.
- Never grade yourself with malleable assertions: verify every mechanism against external ground-truth data, exact `#0` invariants, and independent `Experimenter` runs rather than self-authored tautological checks.

## 3. Measurement Integrity and Prediction-Error Reconciliation

- Enforce 100% workload, dataset, precision-contract, and completion parity against `#0` for every `status="valid"` measurement; record fast partial screens as `status="reference"` and truncated, errored, or invariant-breaking runs as `status="failed"` with `value=None`.
- Reconcile pre-run predictions against raw `artifacts/` at every `CONCLUDE_EXPLORATION` step: compare `target_metrics.expected_value` and predicted intermediate counters/observables against actual measurements, stating plainly which causal assumption held or broke.
- Give discriminating probes, clean reproductions of stronger permissible open-source baselines, and reusable evaluation/decoupling infrastructure first-class priority via `adopted_conditions=[]` stepping stones, and synthesize winning orthogonal `mature` branches promptly onto a combined frontier.

## 4. Elastic Compute Economy and Zero-Contention Execution

- Keep cold-start foundation work (`#0`, `target_profile.md`, `experiment_runbook.md`) on a single elite worker so parallel slots never pay four copies of codebase-reading tuition; scale out parallel explorers dynamically only when orthogonal hypotheses, free `ExperimentResources.units`, and remaining budgets align, and scale back down as soon as hardware queues saturate or routes converge.
- Reuse warm processes, compiled kernel caches, shared datasets in `SharedCache`, and copy-on-write Git worktrees; terminate full process trees on cleanup so orphan processes never leak VRAM or CPU cores across runs.
