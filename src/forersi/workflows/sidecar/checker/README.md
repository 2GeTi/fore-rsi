<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-checker`

`SidecarCheckerWorkflow` (`--workflow sidecar-checker`) provides fresh-context blind verification over baselines, `--reference` node imports, candidate branch promotions, and whole-task stop conditions. Each check runs in a zero-history conversation backed by an objective physical telemetry header and an isolated checkout snapshot so the reviewer checks raw diffs, workload parity, and output artifacts independently of author persuasion.

Task workflows (`task-default`, `task-inference`, and custom `TaskDefaultWorkflow` subclasses) initialize `subworkflows/sidecar-checker/` at zero tokens as soon as the task is published with active `Checker` quota. `checker-1` appears as sleeping in the left sidebar without starting any LLM CLI process until a blind review is requested, and setting optional `Checker` quota to 0 stops the sidecar and reclaims any unused subworkflow directory. Run `--workflow sidecar-checker` standalone when you want an independent verification pass over an existing saved session.

## Launch and embedding

Audit candidates from a saved session standalone using `--reference`:

```bash
forersi --session verify-round1 \
  --workflow sidecar-checker \
  --reference sglang-round1
```

When launched interactively without `--reference`, `Coordinator` binds and validates the target directory via `submit_task(target_session=...)`; if no target session containing `explorations/lineage.sqlite3` is configured yet, `sidecar-checker` pauses resumably and notifies `Coordinator` instead of concluding zero verification turns. Custom Python workflows built on `BaseWorkflow` can also attach `AttachedCheckerSidecar` or invoke `self.run_subworkflow("sidecar-checker", ...)`. Parent workflows pass `prompts_dirs` overlays down automatically so domain-customized `checker/` templates apply and roll back in under 1 ms on template faults.

## Inputs and outputs

- Inputs: Target session from an attached parent, `--reference` directory, or `submit_task(target_session=...)` containing candidate checkouts, session-root living briefs (`operator_intent.md`, `target_profile.md`, `explorations/exploration_map.md`), `lineage.sqlite3` objective `ExperimentResultRecord` entries, raw `artifacts/`, and any optional `runtime/private_eval/` detail logs referenced by `hidden_detail_paths`. Standalone runs verify specific `#<id>` candidates named in `--task` or live steering notes; otherwise they audit unsettled pending confirmations and promoted mature nodes across parallel fresh-context batches up to active `Checker` quota. Live `steer_checker` focus directives persist across zero-history blind resets and clear cached pre-steer batch verdicts so paused or steered runs re-verify against the updated checks.
- Isolated verification snapshots and physical Screen-1 coordinates: Temporary read-only checkouts created under `workspaces/` (covering `#0` baseline calibration as well as `#1+` derived candidates) alongside Screen-1 parent checkout paths, exact changed-file paths with line counts and modified spans, and raw `artifacts/` file inventories so the reviewer inspects complete modules and raw outputs directly on Turn 1 without shell discovery hunts.
- Verdicts, timers, and reports: Structured pass or reject decisions comparing objective `ExperimentResultRecord` facts (`metrics`, `checks`, `artifacts`, `summary`) against `#0`, parent nodes, and pre-run expectations while tracking queue-wait duration separately from active blind-review execution time. `Checker` requires aligned full-evaluation parity for global condition-adopting `mature` promotions, approves verified `adopted_conditions=[]` stepping stones (including orthogonal or sub-problem wins, `fix bug` repairs, external-floor reproductions, reusable tooling, subtractive decoupling, and clean higher-ceiling foundations), distinguishes `prose_only` edits from `premise_or_bloat` rejections, and writes standalone verification reports under `watchdog/`.

## Operating boundaries

- Zero-history request isolation and on-demand parallel scaling: Each blind check binds an immutable request context and starts a brand-new conversation UUID with zero team-messaging tools and zero access to `runtime/harnesses/` transcripts or derived overview reports. When attached to multi-seat exploration pools, `sidecar-checker` scales dormant on-demand `Checker` slots concurrently (sleeping at zero tokens when idle) so simultaneous `pending_confirmation` candidates verify in parallel without sharing conversation state, and prefers a different model family from the authoring worker whenever available.
- Hidden-holdout boundary and probe guard: When auditing overfitting-sensitive tasks, `Checker` may read `hidden_detail_paths` inside `runtime/private_eval/` directly to verify evaluation integrity, while never leaking raw hidden items or per-item error details into Explorer-visible rejection prose. Each blind verification turn runs under a 30-minute unattended wall-clock guard; if a single `Checker` conversation misses its exit tool or hits a conversation-local turn fault, `sidecar-checker` archives 100% of its transcript and token spend, retires the faulted seat, and retries once in a fresh blank-slate `Checker` conversation rather than crashing sibling workers in the parent session.
- Read-only reviewer role: `sidecar-checker` verifies candidate deliverables and `--reference` imports, never edits candidate workspaces, `runtime/eval/workers/`, or `knowledge/` packages (living-wiki spot-checks are handled asynchronously by `sidecar-watchdog`).
