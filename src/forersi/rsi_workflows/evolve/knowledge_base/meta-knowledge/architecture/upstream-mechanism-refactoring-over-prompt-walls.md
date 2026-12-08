<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Refactor Upstream Mechanisms Instead of Stacking Downstream Prompt Prohibitions

When a Layer-1 workflow exhibits recurring defects, fix the upstream mechanism, ownership boundary, or missing fast capability that produced the behavior rather than appending downstream `DO NOT` prompt walls, post-hoc gates, or rigid heuristic scoring formulas. Cohesive upstream refactoring improves agent reasoning while keeping resident system prompts compact.

## Motivation

The most common failure mode in automated prompt and workflow iteration is reactive patch stacking. After observing an inner agent swallow an exception, hardcode a narrow workaround, or mis-prioritize an experiment queue, a naive meta-agent appends a new paragraph of prohibitions (`CRITICAL RULE 14: NEVER DO X`) or adds a rigid Python dispatch formula to force queue ordering. Over three or four iterations, resident system prompts balloon by thousands of tokens, competing instructions contradict one another, prompt-cache efficiency degrades, and downstream models become timid rule-checkers paralyzed by edge-case checklists while the underlying structural gap remains untouched.

## Principles and Judgment

Every recurring inner-session failure traces back to one of four upstream causes:
1. Missing fast feedback capability or tool boundary (agents guess or use full benchmarks as debuggers because no lightweight pre-check or reusable runbook contract exists);
2. Misaligned role topology, quota ratio, or conversation reset cadence (for example, `Experimenter` quota below concurrent hardware units, or bloated cross-round transcripts anchoring stale assumptions);
3. Ambiguous or example-anchored role guidance that buries first-principles objectives under illustrative recipes;
4. Misplaced responsibility between deterministic Python code (which should own state safety, lease exclusivity, resource accounting, and `<5s` preflight checks) and model judgment (which should own open-ended research directions, menu-based experiment selection, and multi-metric trade-offs).

Apply a strict deletion test on every candidate workflow edit: whenever a mechanism is upgraded or generalized, delete the superseded prose, redundant checks, or ad-hoc rules it replaces so `resident_prompt_delta_chars` in `preflight_workflow_directory` stays near zero or negative.

## Practice

1. Abstract concrete inner failures up to their structural mechanism class before editing `prompts/*.j2` or `workflow.py`—never copy a single incident's variable names or narrow trick catalog into resident prompts as universal rules.
2. Consult internal history (`knowledge_base/`, node records, `shared/workflow_profile.md`) and external state of the art (papers and mature open-source tools), trace live upstream callers and downstream consumers (impact analysis), and reuse existing ForeRSI hooks/stores or battle-tested open-source utilities instead of reinventing custom parsers or parallel state machines.
3. Expose deterministic safety and fast pre-screening through clean hooks (`validate_*_submission`, `extra_role_tools`, `effective_team_roles`, `role_conversation_reset_tokens`) while preserving model autonomy over direction invention and `Experimenter` menu self-selection, and consolidate duplicated helpers across sibling modules into one authoritative source.
4. Run `preflight_workflow_directory` (with `replay_session_path` when historical trajectories exist) against `#0` on every candidate to verify `ruff`/syntax safety, `StrictUndefined` template rendering, `per_role_prompt_deltas`, and `historical_replay` hook compatibility before `submit_workflow_candidate` archives `archive/rev-<k>/` + `workspace.patch` and wakes `Supervisor` for `review_workflow_candidate`.

## Boundaries and Exceptions

Concise domain invariants that genuinely apply to every node in a specialized workflow (such as numerical accuracy tolerances or zero-fallback kernel contracts) belong in clean, first-principles prose or `knowledge_base/` entries read on demand. Avoid moving large reference tables into resident `system.j2` templates when indexing them under `knowledge_base/` provides full detail at zero idle prompt cost.

## Examples and References

When inner `Experimenter` turns repeatedly serialize across four independent accelerators, adding prompt exhortations telling `Experimenter` to "work faster" accomplishes nothing; aligning `Experimenter` quota `1:1` with `experiment_resources.units` in `effective_team_roles` and preserving warm-instance menu selection eliminates the idle-hardware bubble structurally in a few lines of code.
