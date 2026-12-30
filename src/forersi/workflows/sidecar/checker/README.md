<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-checker`

`SidecarCheckerWorkflow` (`--workflow sidecar-checker`) provides zero-history, cross-family blind verification over candidate promotions, branch retirement requests, and whole-task finish checks. Backlog submissions fan out cleanly across concurrent `Checker` seats while sleeping at zero idle tokens when no review is active.

## Launch and embedding

Audit candidates from a saved session standalone using `--reference`:

```bash
forersi --session verify-round1 \
  --workflow sidecar-checker \
  --reference my-session
```

When attached via `AttachedCheckerSidecar`, parent workflows pass active prompt overlays down automatically with under-1 ms template fault rollback. Sidecar exceptions are 100% isolated and self-healed so a Checker fault never crashes the parent session.

## Verification contract

- Screen-1 physical inversion and mechanism-first review: Checker first establishes what healthy work or genuine falsification looks like, then inspects full source modules, full raw execution logs and `artifacts/`, `#0` and parent diffs, `runtime/eval/workers/` (when scores look anomalous), and `.private_eval/<session>/` (`private_eval_dir`, when present) before opening untrusted author claims. It blocks special-case overfitting, returns noise-band lucky jumps for `Experimenter` re-run confirmation, protects clean first-generation higher-ceiling architectures or simplifying rebuilds as foundations for follow-up iterations, and verifies a clean workspace plus clean-environment one-shot reproducibility on `is_finish=true`.
- Four-field verdict (`PublicationVerdict`): every candidate receives `next_step` (`select_direction`, `work`, or `study`), `outcome` (`accept`, `retire`, or `revise`), `feedback` (durably persisted to disk without leaking hidden holdout items or per-item failure logs), and `reason` (the node's official objective conclusion and expectation reconciliation written to `record.md` and `exploration_map.md`).
- Consistent re-reviews: persisted `review_history/node-<id>.jsonl` rounds are shown to the next Checker only after it finishes inspecting current raw code and artifacts, preventing contradictory standards across judges.
