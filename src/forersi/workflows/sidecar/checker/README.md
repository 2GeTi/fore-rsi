<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-checker`

`SidecarCheckerWorkflow` (`--workflow sidecar-checker`) provides zero-history, cross-family blind verification for candidate promotions, branch retirement requests, and task completion checks. Backlog items fan out across concurrent `Checker` seats while idle seats sleep at zero token cost.

## Quick start

Audit candidates from a saved session standalone with `--reference`:

```bash
forersi --session verify-round1 \
  --workflow sidecar-checker \
  --reference my-session
```

When attached to a parent workflow, active prompt overlays pass down automatically with fast template-fault rollback. Sidecar exceptions stay isolated and self-heal so a checker fault never crashes the parent session.

## Verification rules

- Raw evidence before claims: `Checker` defines what healthy work or genuine falsification looks like first. It then inspects full source modules, raw logs, `artifacts/`, diffs against `#0` and parent nodes, evaluation scripts, and isolated `.private_eval/<session>/` holdouts before opening author claims.
- Quality and reproducibility gates: It blocks special-case overfitting, sends noise-band jumps back for `Experimenter` re-run confirmation, preserves clean architectural foundations and reusable reference assets with intact workspaces, and requires a clean workspace with one-shot reproducibility before supplying `stop_confirmation`.
- Consistent re-reviews: Prior rounds from `review_history/node-<id>.jsonl` appear only after `Checker` finishes inspecting current raw code and artifacts, keeping review standards consistent across judges.

## Four-field verdict

Every candidate receives a structured `PublicationVerdict`:

| Field | Values and role |
| --- | --- |
| `next_step` | Routes the explorer to `select_direction`, `reflect`, `work`, or `study` |
| `outcome` | Settles the node as `mature`, `reference`, `retire`, or returns `revise` |
| `feedback` | Persists actionable review notes to disk without leaking hidden holdout items or per-item failure logs |
| `reason` | Records the node's official objective conclusion and expectation check in `record.md` and `exploration_map.md` |
