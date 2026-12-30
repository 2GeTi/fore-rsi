<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Workflows Knowledge Index

## Evaluation

- [Shape Evaluation Ladders and Affinity-Clustered Early-Stop Queues From Startup-to-Sweep Cost Ratios](evaluation/adaptive-evaluation-ladders-and-affinity-queue-scheduling.md): Forcing a rigid two-pass `screen` then `full` evaluation funnel wastes scarce hardware whenever environment startup is expensive or the screen consumes more than half of a full sweep, while FIFO queue dispatch breaks resident warm clusters and runs degraded candidates to bitter completion. Choosing between two-pass ladders and single-pass progressive…

## Lifecycle

- [Match Workflow Deployment to Baseline Integrity and Hook Depth Across Hot-Switch, Resume, and Clean Relaunch](lifecycle/live-overlay-resume-and-clean-relaunch-boundaries.md): Choosing among zero-downtime `.workflow-switch` overlays, stop-and-resume reloads, and clean `--reference` relaunches by checking node 0 baseline integrity and hook delegation depth avoids redundant cold-start waste and prevents corrupted leaderboard comparisons. A sub-second SQLite lineage and hook-diff probe selects the lightest sound deployment mode…

## Lineage and oversight

- [Pair Stepping-Stone Lineage Banking and Bounded Synthesis Cadence With Primary-Evidence Watchdog Circuit Breakers](lineage-and-oversight/stepping-stone-banking-synthesis-cadence-and-watchdog-breakers.md): Parallel optimization teams discard verified orthogonal breakthroughs whenever strict global-best gating retires winning branches anchored on slightly older parents, yet indiscriminate multi-parent mega-merges destroy causal attribution and propagate silent defects across the lineage. Banking orthogonal wins as `adopted_conditions=[]` mature stepping…

## Orchestration

- [Bound Off-Node Orchestration Overhead and Multi-Seat Contention With Single-Anchor Formations](orchestration/off-node-overhead-and-seat-formation-control.md): Long-running multi-agent optimization loops lose substantial compute when orchestration overhead, cold-start boot tax, evaluation queue starvation, and redundant multi-parent merge storms crowd out frontier exploration. Decomposing wall clock and spend explicitly while enforcing a single-anchor majority formation with a strict active-synthesis cap keeps…

## Sdk

- [Package Candidate Workflows for Both Standalone Launch and Sub-Millisecond Live Overlays](sdk/workflow-directory-and-overlay-contracts.md): Structuring every candidate workflow directory as a self-contained Python package with block-inherited Jinja2 templates and `TaskDefaultWorkflow` hook overrides guarantees identical behavior across standalone CLI launches and live `WorkflowOverlay` hot-switches. Separating `WorkflowValidationError` submission rejections from unhandled runtime defects…

## Verification

- [Enforce Binding-Radius Routing, Resident State Flushes, and Conservation Gates for Clean Hot-Reload Evaluation](verification/binding-radius-hot-reload-and-parity-hygiene.md): Warm process reuse and in-process hot reloads cut evaluation startup latency by 5x to 10x, yet unguarded hot swaps silently corrupt scores through stale caches, leaked instrumentation wrappers, mutated process flags, or untested cold-only code paths. Pairing sub-second binding-radius classification with explicit multi-endpoint flush receipts, dual-state…
