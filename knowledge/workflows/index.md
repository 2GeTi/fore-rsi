<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Workflows Knowledge Index

## Lifecycle

- [Match Workflow Deployment to Baseline Integrity and Hook Depth Across Hot-Switch, Resume, and Clean Relaunch](lifecycle/live-overlay-resume-and-clean-relaunch-boundaries.md): Choosing among zero-downtime `.workflow-switch` overlays, stop-and-resume reloads, and clean `--reference` relaunches by checking node 0 baseline integrity and hook delegation depth avoids redundant cold-start waste and prevents corrupted leaderboard comparisons. A sub-second SQLite lineage and hook-diff probe selects the lightest sound deployment mode…

## Sdk

- [Package Candidate Workflows for Both Standalone Launch and Sub-Millisecond Live Overlays](sdk/workflow-directory-and-overlay-contracts.md): Structuring every candidate workflow directory as a self-contained Python package with block-inherited Jinja2 templates and `TaskDefaultWorkflow` hook overrides guarantees identical behavior across standalone CLI launches and live `WorkflowOverlay` hot-switches. Separating `WorkflowValidationError` submission rejections from unhandled runtime defects…
