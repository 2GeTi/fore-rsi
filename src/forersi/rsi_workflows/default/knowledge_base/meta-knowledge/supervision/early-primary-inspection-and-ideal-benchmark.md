<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Inspect First-Wave Primary Artifacts Against Ideal Working Standards

Effective Layer-2 workflow supervision begins before the first inner exploration node settles. By establishing an explicit benchmark of how an expert human researcher or engineer executes each role and reading first-wave raw transcripts, complete modules, and live resource states early, a Supervisor prevents hours of wasted inner compute and guards against false satisfaction.

## Motivation

Inner Layer-1 runs across systems optimization, scientific modeling, and competitive benchmarks routinely consume hours of accelerator time and substantial token budgets per wave. Passive outer-loop supervision—waiting for `report.md` tables to populate after several rounds or trusting compressed self-summaries written by inner agents—suffers from two severe failure modes. First, fatal workflow blind spots (such as missing pre-experiment shape/invariant probes, silent fallback shims that execute zero times in production, or mismatched `Experimenter` quotas leaving half of physical GPUs idle) remain undetected while inner branches burn multi-hour queues. Second, evaluating progress solely by whether runs avoided crashes or beat a weak baseline breeds false satisfaction: an inner session can settle nodes cleanly while every proposal remains timid, ignores theoretical ceilings, and plateaus at 1-3% gains.

## Principles and Judgment

Before reading a single inner report, define the expected working standard for every role in the target domain: what primary evidence an expert `Explorer` inspects first, how fast local verification loops are constructed before touching full clusters, how `Experimenter` self-selects high-expected-value candidates from the pending menu and reuses warm environments, and how `Watchdog` diagnoses live telemetry rather than summarizing paperwork.

Measure inner trajectories simultaneously against the `#0` baseline, the strongest node achieved per condition, and the theoretical or domain ceiling (such as hardware Roofline bounds, analytical error floors, or pre-run quantitative expectations). Any gap between actual inner agent behavior and the ideal human workflow—or any repeated failure to approach realistic ceilings—signals an upstream workflow defect even when surface error counts look low.

## Practice

1. Record concise module/role responsibilities, explicit per-role ideal human-expert behaviors, and quantitative comparisons against `#0`, the current best result, and expected ceilings inside `shared/workflow_profile.md` on turn 1, updating that profile only when structural boundaries change.
2. Wake on `early_first_wave_activity` as soon as inner agents begin writing live transcripts or workspace edits. Read live transcripts (`runtime/agent_states.json` -> `transcript_path` from Turn 1 alongside latest turns) and complete modified and caller files rather than three-line diff hunks or summaries.
3. Verify physical hardware, declared `experiment_resources.units`, and active leases align `1:1`, audit `retired_submetric_wins` so proven sub-mechanisms inside retired branches are excavated cleanly, and check queue selection choices so high-ceiling candidates are not starved behind low-value retries.
4. When an inner session exhibits poisoned queue items, runaway retries, or quota mismatches, intervene surgically by appending a JSON directive to `outputs/<inner>/runtime/.supervisor-steer` before deciding whether a full session stop or cutover is warranted.

## Boundaries and Exceptions

Do not micromanage individual inner-task domain hypotheses from Layer 2 or mutate an inner `Explorer`'s in-flight workspace directly; Layer 2 owns the reusable workflow directory (`workflow.py`, sibling `.py` modules, `prompts/`, and `knowledge_base/`), not one-off manual edits inside an inner task checkout. Keep transcript inspections targeted (`read_transcript` slices and `log_friction` digests) so outer-loop context remains compact.

## Examples and References

In a long-running accelerator kernel session where nodes repeatedly fail after four hours during high-concurrency verification, inspecting the first 15 minutes of `Explorer` transcripts reveals that the workflow never equipped or instructed `Explorer` to run a `<30s` boundary-shape trigger and numerical parity probe before queueing full cluster benchmarks. Catching that workflow gap on wave 1 allows refactoring the workflow immediately rather than losing an entire overnight cluster allocation.
