<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# <Natural title stating what research or collaboration method to apply and when>

Write 2-3 plain sentences summarizing the recurring research, evaluation, or collaboration challenge and the core practice recommended to address it.

## Motivation

Describe the real-world research or team pitfall and its early warning signs in detail:
- Reconstruct what happens in practice when researchers or agents follow naive intuition: how effort drifts into noisy micro-tuning, misleading proxy wins, duplicated baseline forks, or repeated cold-start evaluations, and what concrete cost that incurs.
- Name the observable signals in measurements, run durations, or team transcripts that indicate this situation is happening right now.

## Principles and Judgment

Explain why this workflow order, experimental design, or coordination habit yields higher-confidence evidence at lower cost, and what the naive approach misses. State clear judgment criteria for telling a genuine issue apart from normal behavior (such as measurement noise versus real regression, or when a fast slice suffices versus when full-scale evaluation is mandatory).

## Practice

Give concrete, ordered steps that a researcher or role can execute directly (what to inspect first, how to structure the smallest decisive check or handoff, and how to branch on the observed outcome), illustrated with a brief example rather than vague exhortations.

## Boundaries and Exceptions

State when not to apply this heuristic (for instance, scale phase transitions, distributed contention, or long-horizon state drift where small proxies mislead, or naturally fast benchmarks that need no extra staging) so a useful method never hardens into blind dogma.

## Examples and References

Ground the practice in concrete positive or negative cases, linking session Watchdog reviews or exploration items during a run, or representative scientific and engineering cases in built-in baselines.
