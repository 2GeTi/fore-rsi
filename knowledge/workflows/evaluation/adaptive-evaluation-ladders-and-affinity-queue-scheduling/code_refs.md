<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Adaptive Evaluation Ladders and Affinity Queue Scheduling

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Evaluation ladder, co-lease contract, and wave planning | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/evaluation/ladder.py) | `src/forersi/workflow_runtimes/evaluation/ladder.py` | `EvaluationRung`, `EvaluationLadder`, `DeterministicEvalContract`, `WaveCandidateDescriptor`, `PlannedWaveRun` |
| Milestone polling and partial-receipt early-stop writer | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/evaluation/ladder.py) | `src/forersi/workflow_runtimes/evaluation/ladder.py` | `_poll_milestones_file`, `_write_early_stopped_report`, `_is_non_destructive_candidate_bounce` |
| Anytime-valid betting martingale early-stop CLI | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/skills/inference/fast-screen-and-kl-verify/scripts/fast_eval_gates.py) | `skills/inference/fast-screen-and-kl-verify/scripts/fast_eval_gates.py` | `BettingConfidenceSequence`, `evaluate_paired_stream` |
| Condition comparison and metric normalization | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/evaluation/metrics.py) | `src/forersi/workflow_runtimes/evaluation/metrics.py` | Metric normalization and condition ranking utilities |

## Companion Verification Probe

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./verify_probe.py` | `select_ladder_strategy`, `order_wave_by_affinity`, `evaluate_progressive_milestones`, `run_falsification_probe` | Proves two-pass screening wins under low `T_screen / T_full` and loses decisively under high boot/screen ratios, verifies peer-clustered wave ordering cuts total cold boots strictly below FIFO order, and checks progressive early-stop preservation of completed tiers vs premature-abort prevention |
