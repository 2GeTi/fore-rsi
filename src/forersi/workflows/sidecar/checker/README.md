<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-checker`

`SidecarCheckerWorkflow` (`--workflow sidecar-checker`) provides fresh-context blind verification over baselines, `--reference` node imports, candidate branch promotions, co-submitted `knowledge_base/` entries, and whole-task stop conditions. Each check runs in a zero-history conversation backed by an objective physical telemetry header and an isolated checkout snapshot so the reviewer checks raw diffs, workload parity, and output artifacts independently of author persuasion.

Task workflows (`task-default`, `task-inference`, and custom `TaskDefaultWorkflow` subclasses) mount `sidecar-checker` automatically during normal runs. Run `--workflow sidecar-checker` standalone when you want an independent verification pass over an existing saved session.

## Launch and embedding

Audit candidates from a saved session standalone using `--reference`:

```bash
forersi --session verify-round1 \
  --workflow sidecar-checker \
  --reference sglang-round1
```

Custom Python workflows built on `BaseWorkflow` can also attach `AttachedCheckerSidecar` or invoke `self.run_subworkflow("sidecar-checker", ...)`. Parent workflows pass `prompts_dirs` overlays down automatically so domain-customized `checker/` templates apply and roll back in under 1 ms on template faults.

## Inputs and outputs

- Inputs: Target session from an attached parent or `--reference` directory containing candidate checkouts, shared charters and runbooks, and raw `artifacts/`. Standalone runs verify specific `#<id>` candidates named in `--task` or live steering notes; otherwise they audit unsettled pending confirmations and promoted mature nodes in fresh-context batches.
- Isolated verification snapshots: Temporary read-only checkouts created under `workspaces/` during standalone or attached checks so live candidate directories stay untouched.
- Verdicts and reports: Structured pass or reject decisions reconciling actual measurements against pre-run condition-aligned `expected_value`, approving condition-adopting `"valid"` advances as well as verified `adopted_conditions=[]` `mature` foundations (correctness or evaluation-fidelity `fix bug` repairs, external-floor reproductions, reusable evaluation/diagnostic infrastructure, behavior-preserving net-subtractive decoupling, and clean first-generation foundations of higher-ceiling solver paradigms verified in raw `artifacts/`), and distinguishing `prose_only` wording fixes from `premise_or_bloat` rejections that retire failed same-approach tweaks, half-trained runs, or wrapper bloat, plus published standalone verification reports under `watchdog/`.

## Operating boundaries

- Zero-history isolation: Checker starts every review from zero prior conversation context, omits team-messaging tools, and excludes `runtime/harnesses/` transcripts and derived overview reports from its system prompt so working-team channels stay physically isolated. It inspects primary files before author claims and prefers a different model family from the authoring workers whenever available.
- Unattended probe guard: Each blind verification turn runs under a 30-minute unattended wall-clock guard that terminates any hung probe subprocess tree, archives usage, and releases the verification slot cleanly.
- Read-only reviewer role: `sidecar-checker` verifies deliverables and `KnowledgeNoteProposal` grounding, but never edits candidate workspaces or writes directly into `shared/` runbooks.
