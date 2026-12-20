<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Oversight, Blind Verification, and Knowledge Hygiene

This reference defines how ForeRSI separates working memory, blind verification, Watchdog oversight, and cross-layer workflow ownership.

## Working Continuity vs Fresh Blind Verification

- Keep continuous conversations across active units of work for stateful working roles (`Explorer`, `Experimenter`, `Watchdog`, `Supervisor`, `Maintainer`, `Curator`) so multi-node context and prompt caches survive transient errors and initial auto-compaction. Deliver urgent factual updates mid-turn via `BaseAgent.preempt_and_steer()` when reasoning remains healthy, terminate and clean-reset poisoned mid-turn runs via `BaseAgent.kick_and_respawn()` (recorded in `kick_respawns`), and rotate degraded conversations at settled boundaries via `BaseAgent.rotate_conversation_if_needed()` (recorded in `planned_context_rotations`), passing a structured `<= 24 KB` four-section Turn-1 briefing on disk so `stateful_role_resets` flags only unexpected bare resets.
- Reset `Checker` conversations before every blind verification and Socratic challenge, preferring a distinct flagship model family from the author whenever diverse quotas are configured.
- Enforce real information asymmetry on every final blind review: omit author persuasion summaries, `record.md` claims, and upstream praise summaries so `Checker` reconstructs the change independently from raw task rules, diffs, workspaces, and primary logs.
- Separate `blocking_defects` (any item blocks approval) from `followup_notes` (non-blocking improvements permitted alongside approval) so reviewers never suppress minor observations out of fear of triggering a full rework loop.

## Watchdog Oversight, Staging, and Cross-Layer Ownership

- Cover the core oversight dimensions without routine bloat:
  1. Task rules, `operator_intent.md`, baseline/workload parity, and `Checker` depth.
  2. Active role health: `Explorer` stalls or costly zero-measurement self-retirements; `Experimenter` queue starvation or unverified host/runbook setup; `Checker` fast rubber-stamp drift.
  3. Portfolio balance, deep-work protection, multi-parent synthesis, and on-demand external SOTA/ceiling checks (Wave-1 launch or plateaus, skipped during urgent crash/stall incidents).
  4. Resource/disk hygiene, role quotas, and single-writer `<session>/knowledge_base/` curation.
- Stage file edits strictly in isolation: Watchdog (`sidecar-watchdog`, usable attached inside a session, called via `run_subworkflow`, or run standalone via `--reference <session>`) writes edits to `shared/` and `<session>/knowledge_base/` inside `<sidecar>/runtime/workflow/staging/review-<N>/` and commits them atomically with conflict checks only after blind `Checker` approves; candidate `workspaces/` belong to the target session's working roles.
- Keep team messaging open to everyone (`Explorer`, `Experimenter`, `Coordinator`, `Watchdog`), while keeping `<session>/knowledge_base/` single-writer under Watchdog during live runs; cross-session or external SOTA curation runs through general-purpose `sidecar-knowledge`.
- Separate single-session Watchdog repairs from Workflow-layer evolution (`rsi-default`) and Infrastructure-layer maintenance (`forersi-maintain`): Watchdog repairs one target session's live state under its current workflow rules (teammate nudges, pool repairs, staged `shared/` and `<session>/knowledge_base/`) without editing workflow `.py`/`.j2` code, whereas the Workflow layer (`rsi-default`) modifies reusable workflow code and prompts and exclusively owns `<inner>/runtime/.workflow-switch`.
