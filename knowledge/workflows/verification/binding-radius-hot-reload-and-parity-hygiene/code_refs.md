<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Binding-Radius Hot Reload and Parity Hygiene

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| AST hot-rebind transaction, dead-symbol check, and state guard | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/skills/inference/hot-reload-live-server/scripts/ast_hot_rebind.py) | `skills/inference/hot-reload-live-server/scripts/ast_hot_rebind.py` | `HotRebindTransaction`, `ProcessStateGuard`, `ColdRestartRequiredError`, `compile_incremental_diff` |
| Dual-state flush and prefill-hit numerical verifier | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/skills/inference/fast-screen-and-kl-verify/scripts/fast_eval_gates.py) | `skills/inference/fast-screen-and-kl-verify/scripts/fast_eval_gates.py` | `calibrate_golden_reference`, `verify_candidate_fidelity`, `flush_engine_cache` |
| Evaluation result records, `artifacts/` validation, and `private_eval_dir` isolation | [shiweijiezero/fore-rsi@06238944](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflow_runtimes/evaluation/report.py) | `src/forersi/workflow_runtimes/evaluation/report.py` | `ExperimentResultRecord`, `private_eval_directory_for_session`, `is_private_eval_path` |
| `Experimenter` submission and private holdout path verification | [shiweijiezero/fore-rsi@06238944](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflows/task/default/experimenter_driver.py) | `src/forersi/workflows/task/default/experimenter_driver.py`, `src/forersi/workflows/task/default/tools.py` | `ExperimenterDriver`, `private_eval_dir`, `submit_result` |
| Live workflow overlay contract (parallel Layer-2 boundary) | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/knowledge/workflows/sdk/workflow-directory-and-overlay-contracts.md) | `knowledge/workflows/sdk/workflow-directory-and-overlay-contracts.md` | `WorkflowOverlay`, `HOT_SWITCH_INCOMPATIBLE_OVERRIDES` |

## Companion Verification Probe

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./verify_probe.py` | `classify_binding_radius`, `should_fallback_to_cold_start`, `audit_warm_evaluation_hygiene`, `run_falsification_probe` | Verifies warm/hot/cold binding-radius routing across Python, C++/CUDA, `__init__`, and daemon edits; rejects deterministic code-defect cold-start teardowns; catches process-state drift, attached wrappers, missing flush receipts, `flush`-pass/`prefill_hit`-fail corruption, output truncation, and skipped `#0` cumulative diff audits |
