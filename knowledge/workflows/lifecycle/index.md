<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Lifecycle

- [Match Workflow Deployment to Baseline Integrity and Hook Depth Across Hot-Switch, Resume, and Clean Relaunch](live-overlay-resume-and-clean-relaunch-boundaries.md): Choosing among zero-downtime `.workflow-switch` overlays, stop-and-resume reloads, and clean `--reference` relaunches by checking node 0 baseline integrity and hook delegation depth avoids redundant cold-start waste and prevents corrupted leaderboard comparisons. A sub-second SQLite lineage and hook-diff probe selects the lightest sound deployment mode…
