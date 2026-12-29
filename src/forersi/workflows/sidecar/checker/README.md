<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-checker`

`SidecarCheckerWorkflow` (`--workflow sidecar-checker`) runs fresh-context blind verification over baselines, `--reference` imports, candidate branch promotions, nine-section `knowledge/` turns from `sidecar-knowledge-{live,distill,survey}`, and whole-task stop conditions. Each check starts a zero-history conversation backed by an objective physical telemetry header and an isolated checkout snapshot so the reviewer checks raw diffs, workload parity, and output artifacts independently of author persuasion.

Task workflows (`task-default`, `task-inference`, and custom `TaskDefaultWorkflow` subclasses) initialize `subworkflows/sidecar-checker/` at zero tokens once a task publishes with active `Checker` quota. `checker-1` stays asleep in the left sidebar without starting an LLM CLI process until a review is requested; setting `Checker` quota to 0 stops the sidecar and reclaims unused subworkflow state. Run `--workflow sidecar-checker` standalone to verify an existing saved session.

## Launch and embedding

Verify candidates from a saved session standalone using `--reference`:

```bash
forersi --session verify-round1 \
  --workflow sidecar-checker \
  --reference sglang-round1
```

When launched interactively without `--reference`, `Coordinator` binds and validates the target directory via `submit_task(target_session=...)`. If no target session with `explorations/lineage.sqlite3` is configured yet, `sidecar-checker` pauses resumably and notifies `Coordinator` instead of exiting with zero reviews. Custom workflows built on `BaseWorkflow` can attach `AttachedCheckerSidecar` or call `self.run_subworkflow("sidecar-checker", ...)`; parent `prompts_dirs` overlays apply automatically and roll back in under 1 ms on template faults.

## Inputs and outputs

- Target scope and live steering: Reads the attached parent session, `--reference` directory, or `submit_task(target_session=...)` target. Standalone runs verify specific `#<id>` candidates named in `--task` or steering notes, or audit unsettled pending confirmations and promoted mature nodes across parallel fresh-context batches. `steer_checker` directives persist across blind resets and clear cached pre-steer verdicts so steered runs re-verify against updated checks.
- Isolated snapshots and Screen-1 coordinates: Creates temporary read-only checkouts under `workspaces/` (covering `#0` baseline calibration and derived candidates) alongside Screen-1 parent paths, changed-file line spans, raw `artifacts/` inventories, and any non-empty per-node private evaluation outputs under `runtime/private_eval/<id>/` so the reviewer inspects complete modules and outputs on Turn 1 without shell hunts.
- Verdicts and reports: Records pass or reject decisions around three non-negotiable hard red lines (anti-hack and anti-leakage, anti-overfitting, and truthfulness with restraint) while comparing measured artifacts against pre-run `expected_value` targets and tracking queue-wait separately from active review time. Promotes all verified valuable nodes uniformly to `mature` (global highs, scoped or orthogonal wins, verified bug fixes, external-floor reproductions, reusable tooling, subtractive decoupling, and clean higher-ceiling foundations) with full split metrics and `followup_notes` persisted to `record.md` and `frontier_brief.md`, runs `< 15 s` probes on `knowledge/` reviews, distinguishes `prose_only` edits from `premise_or_bloat` rejections, and writes standalone reports under `watchdog/`.

## Operating boundaries

- Zero-history isolation and on-demand scaling: Each blind review binds an immutable request context and starts a fresh conversation UUID with zero team-messaging tools and no access to `runtime/harnesses/` transcripts or derived overview reports. Attached multi-seat runs scale dormant `Checker` slots on demand (sleeping at zero tokens when idle, and waking pool waiters immediately on quota or exhaustion sync) so simultaneous candidates verify in parallel, preferring a different model family from the author whenever available.
- Single-member fault isolation: Each unattended review runs under a 30-minute wall-clock guard. If a `Checker` conversation misses its exit tool or hits a turn fault, `sidecar-checker` archives 100% of its transcript and spend, retires the faulted seat, and retries once in a clean conversation rather than crashing sibling workers.
- Read-only reviewer boundary: `sidecar-checker` reviews candidate deliverables and staged `knowledge-1` file additions, edits, and deletions (`submit_knowledge_check`, enforcing deterministic pre-checks across both whole-batch and per-card `approved_cards` approvals, persisting verdicts immediately to avoid duplicate re-reviews after resume, delinking deferred cross-references on partial publish, and rejecting node-ID diaries, append-only bloat, or contradictory subsets). For optional `< 15 s` probes, `checker-1` shells receive single-source task Python (`FORERSI_PROBE_PYTHON`, prioritizing non-baseline `mature` checkouts ahead of `#0`), `PYTHONPATH`, and `LD_LIBRARY_PATH`, scrub temporary Python bytecode caches after probe runs, and never edit candidate workspaces, `shared/` runbooks, or `knowledge/` packages.
