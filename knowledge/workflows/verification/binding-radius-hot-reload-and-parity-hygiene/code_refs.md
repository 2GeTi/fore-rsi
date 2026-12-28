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
| Evaluation contract, topology keys, and read-only sealing | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/src/forersi/workflow_runtimes/evaluation/ladder.py) | `src/forersi/workflow_runtimes/evaluation/ladder.py` | `DeterministicEvalContract`, `seal_readonly_integrity_manifest`, `_inspect_workspace_changes_and_topology` |
| Live workflow overlay contract (parallel Layer-2 boundary) | [shiweijiezero/fore-rsi@4a5743a5](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/knowledge/workflows/sdk/workflow-directory-and-overlay-contracts.md) | `knowledge/workflows/sdk/workflow-directory-and-overlay-contracts.md` | `WorkflowOverlay`, `HOT_SWITCH_INCOMPATIBLE_OVERRIDES` |

## Companion Verification Probe

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./verify_probe.py` | `classify_binding_radius`, `should_fallback_to_cold_start`, `audit_warm_evaluation_hygiene`, `run_falsification_probe` | Verifies warm/hot/cold binding-radius routing across Python, C++/CUDA, `__init__`, and daemon edits; rejects deterministic code-defect cold-start teardowns; catches process-state drift, attached wrappers, missing flush receipts, `flush`-pass/`prefill_hit`-fail corruption, output truncation, and skipped `#0` cumulative diff audits |
