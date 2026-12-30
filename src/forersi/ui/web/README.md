<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI WebUI Package Boundary

`src/forersi/ui/web/` is the sibling Web frontend package alongside `src/forersi/ui/tui/`.

## Ownership and data-flow contract

- Read-only projections: Renders session lineage graphs, progress charts, transcripts, and cost summaries strictly from `forersi.reporting` and saved session artifacts without importing `forersi.workflows`.
- Single-writer control routing: Routes pause, resume, stop, budget extension, and account-allocation actions exclusively through `forersi.sessions` APIs without mutating `runtime/workflow.json`, `lineage.sqlite3`, or native CLI credential files directly.
