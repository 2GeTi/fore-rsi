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
- Isolated verification snapshots and physical Screen-1 coordinates: Temporary read-only checkouts created under `workspaces/` alongside Screen-1 parent checkout paths, exact changed-file paths with line counts and modified spans, and raw `artifacts/` file inventories so the reviewer inspects complete modules and raw outputs directly on Turn 1 without shell discovery hunts.
- Verdicts and reports: Structured pass or reject decisions reconciling actual measurements against pre-run condition-aligned `expected_value`, approving condition-adopting `"valid"` advances as well as verified `adopted_conditions=[]` `mature` foundations (correctness or evaluation-fidelity `fix bug` repairs, external-floor reproductions, reusable evaluation/diagnostic infrastructure, behavior-preserving net-subtractive decoupling, and clean first-generation foundations of higher-ceiling solver paradigms verified in raw `artifacts/`), and distinguishing `prose_only` wording fixes from `premise_or_bloat` rejections that retire failed same-approach tweaks, half-trained runs, or wrapper bloat, plus published standalone verification reports under `watchdog/`.

## Operating boundaries

- Zero-history request isolation and on-demand parallel scaling: Each blind check binds an immutable request context and starts a brand-new conversation UUID with zero team-messaging tools and zero access to `runtime/harnesses/` transcripts or derived overview reports. When attached to multi-seat exploration pools, `sidecar-checker` scales dormant on-demand `Checker` slots concurrently (sleeping at zero tokens when idle) so simultaneous `pending_confirmation` candidates verify in parallel without sharing conversation state, and prefers a different model family from the authoring worker whenever available.
- Single-member fault isolation and probe guard: Each blind verification turn runs under a 30-minute unattended wall-clock guard; if a single `Checker` conversation misses its exit tool or hits a conversation-local turn fault, `sidecar-checker` archives 100% of its transcript and token spend, retires the faulted seat, and retries once in a fresh blank-slate `Checker` conversation rather than crashing sibling workers in the parent session.
- Read-only reviewer role: `sidecar-checker` verifies deliverables and `KnowledgeNoteProposal` grounding, but never edits candidate workspaces or writes directly into `shared/` runbooks.
