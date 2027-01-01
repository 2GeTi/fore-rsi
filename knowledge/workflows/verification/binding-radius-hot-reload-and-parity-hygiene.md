<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Enforce Binding-Radius Routing, Resident State Flushes, and Conservation Gates for Clean Hot-Reload Evaluation

Warm process reuse and in-process hot reloads cut evaluation startup latency by 5x to 10x, yet unguarded hot swaps silently corrupt scores through stale caches, leaked instrumentation wrappers, mutated process flags, or untested cold-only code paths. Pairing sub-second binding-radius classification with explicit multi-endpoint flush receipts, dual-state numerical checks, output workload conservation, and cumulative baseline diff audits makes warm-reused runs causally indistinguishable from cold restarts.

## Background and Motivation

Evaluating candidates on stateful long-lived systems (such as distributed inference clusters, database engines, JIT compilers, or large training workers) faces a sharp tension between turnaround speed and causal cleanliness.

Cold-restarting a large multi-node service for every candidate consumes 20% to 35% of total evaluation wall clock in weight loading, communicator setup, and graph capture. When teams disable hot reload globally out of caution (for example, hardcoding a force-cold flag in batch wrappers), they forfeit hours of hardware time even when 90% of candidate edits modify pure runtime logic.

Conversely, careless warm reuse invalidates leaderboards in subtle ways. Leftover prefix or page caches inflate throughput on repeated benchmark runs; Python call-count wrappers left attached during timed sweeps distort latency; un-rebound instance-level callable caches silently execute stale parent code; and multi-hop lineages accumulate dead files or disabled guardrails that pass single-parent diffs while drifting far from baseline `#0`.

## Applicability

Use this verification-hygiene contract in any workflow that supports warm reuse or `hot_reload` evaluation alongside `cold_start`, across serving engines, database servers, persistent simulator workers, or resident compiler daemons:

```text
Candidate diff --> Offline <0.2s binding-radius precheck (warm_reuse / hot_reload / cold_start)
               --> ProcessStateGuard + dead-symbol check + unwrap_counters() before timed sweep
               --> Multi-endpoint flush receipt + dual-state parity + workload conservation + #0 diff
```

- Tier 1 universal invariant core: binding-radius partitioning by object lifetime, zero-wrapper timed sweeps, explicit pre-tier cache flushing, dual-state flushed and cached-state parity checks, exact workload conservation, and cumulative baseline diff auditing hold across all stateful runtimes and hardware vendors.
- Tier 2 recalibrated parameters: recalibrate the cold-only module allowlist, numeric parity noise floor $(\epsilon_{\text{mean}}, \epsilon_{p95})$, tail divergence cap $\tau_{k3}$, and post-flush drain retry window on each target codebase and workload via a baseline calibration run.
- Tier 3 runtime and environment constraints: Python AST incremental rebinding in `ast_hot_rebind.py` [1] compiles changed top-level definitions atomically; production serving harnesses further extend it to scan live instance attribute dictionaries for cached callable handles and route persistent daemon loops and native compiled extensions to `cold_start`. Stateless CLI benchmarks with sub-second startup need only workload conservation and cumulative baseline diff audits.

## Principles and Analysis

Warm evaluation preserves full causal equivalence to a fresh cold restart if and only if the candidate executes the exact target code inside an identical baseline process state $\Sigma_0$ over an identical uncached workload $W_0$. Every failure mode in hot-reloaded benchmarking violates one of four formal invariants.

### Binding-Radius Classification and Non-Destructive Defect Bouncing

Partition every candidate diff $\Delta C$ relative to the live resident process into three modes using an offline static classifier $\mathcal{R}(\Delta C)$ executed before touching shared hardware:

1. `warm_reuse`: content tree digest and launch arguments match the resident process verbatim (`0 s` startup).
2. `hot_reload`: launch arguments match, zero native binaries or startup-only allocator/communicator modules changed, and every modified module compiles cleanly into incremental AST patches without altering `__init__` buffer layouts or persistent daemon loops.
3. `cold_start`: CLI flags, communicator topology, static memory pools, native extensions, or daemon loop frames changed, routing directly to a clean cold boot without paying a wasted hot-reload fallback.

When a `hot_reload` precheck passes statically yet fails during live apply with a deterministic candidate code defect (such as syntax, name, attribute, type, or device out-of-memory errors), the harness must roll back the transaction and bounce the candidate immediately without tearing down the healthy resident server. Blindly falling back to `cold_start` on a deterministic code bug destroys the warm cluster only to crash again two minutes later.

### Process State Guards, Zero-Wrapper Timing, and Dual-State Flush Parity

Let $\Sigma_0 = (\text{flags}_0, \text{params}_0, \text{path}_0)$ record the resident worker's numerical precision flags, determinism modes, active stream handle, model parameter pointer and shape layout, and import search path before applying a hot transaction [1]. A warm run is clean only when four runtime conditions hold simultaneously:

1. Zero state drift: $\Sigma_{\text{after}} = \Sigma_0$ across flags, parameter pointers, and rollback restoration (`active_transactions == 0` after teardown).
2. Active execution without timing tax: invocation counters (`dead_symbols` [1]) confirm every rebound callable executes during a short functional probe so stale cached references cannot mask dead edits, and the harness strips those counter wrappers before timed benchmarking starts so timed runs incur zero instrumentation overhead.
3. Verified multi-endpoint flush and dual-state fidelity: every stateful component (such as prefill worker, decode worker, and router) returns a confirmed flush receipt before each timed condition, retrying briefly while asynchronous transport acknowledgments drain. Numerical verification runs under both `flush` (cold prefix) and `prefill_hit` (warmed state) modes [2] so recurrent state or prefix-cache restoration bugs cannot hide behind flushed-only checks.
4. Workload conservation and cumulative `#0` audit: every timed condition conserves 100% of baseline request count $N_{\text{ref}}$, zero failures, zero truncated outputs ($L_{\text{out}} = L_{\text{ref}}$), and passes a cumulative `#0 -> candidate` file manifest check so dead modules or silently weakened guardrails cannot accumulate across multi-parent hops.

## Method and Implementation

Enforce the full hygiene pipeline inside the plain-code evaluation harness (persisting primary evidence under `artifacts/` and isolated `private_eval_dir` via `ExperimentResultRecord` and `submit_result` [3], paired with `ProcessStateGuard` [1] and dual-state fidelity verification [2]) rather than asking individual agents to remember manual checklist items.

The companion directory provides exact ForeRSI and harness coordinates in [code_refs.md](./binding-radius-hot-reload-and-parity-hygiene/code_refs.md) and a standalone sub-second falsification probe in [verify_probe.py](./binding-radius-hot-reload-and-parity-hygiene/verify_probe.py). The parameterized gate below audits binding-radius routing, resident state integrity, flush parity, workload conservation, and `#0` cumulative diff hygiene:

```python
from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass
from typing import Literal

ExecutionMode = Literal["warm_reuse", "hot_reload", "cold_start"]
COLD_ONLY_EXTENSIONS: frozenset[str] = frozenset({".cu", ".cuh", ".cpp", ".cc", ".so", ".rs"})


@dataclass(frozen=True, slots=True)
class WarmEvalEvidence:
    """Primary runtime receipts collected around one warm or hot-reloaded benchmark run."""

    changed_paths: frozenset[str]
    touched_init_or_daemon: bool
    cli_args_match: bool
    state_drift_items: tuple[str, ...]
    counters_unwrapped: bool
    dead_symbols: tuple[str, ...]
    flushed_endpoints: frozenset[str]
    required_endpoints: frozenset[str]
    flush_kl_ok: bool
    cached_state_kl_ok: bool
    completed_requests: int
    expected_requests: int
    truncated_outputs: int
    cumulative_diff_audited: bool


def classify_binding_radius(
    *,
    changed_paths: Set[str],
    touched_init_or_daemon: bool,
    cli_args_match: bool,
) -> ExecutionMode:
    """Route candidate diff into warm_reuse, hot_reload, or cold_start off-hardware."""
    if not cli_args_match or touched_init_or_daemon:
        return "cold_start"
    if not changed_paths:
        return "warm_reuse"
    for path in changed_paths:
        if any(path.endswith(ext) for ext in COLD_ONLY_EXTENSIONS):
            return "cold_start"
    return "hot_reload"


def audit_warm_evaluation_hygiene(evidence: WarmEvalEvidence) -> tuple[bool, tuple[str, ...]]:
    """Return `(is_valid, violations)` across state, flush, parity, and conservation gates."""
    violations: list[str] = []
    mode = classify_binding_radius(
        changed_paths=evidence.changed_paths,
        touched_init_or_daemon=evidence.touched_init_or_daemon,
        cli_args_match=evidence.cli_args_match,
    )
    if mode == "cold_start":
        violations.append("binding_radius_requires_cold_start")
    if evidence.state_drift_items:
        violations.append("resident_process_state_drift")
    if not evidence.counters_unwrapped:
        violations.append("instrumentation_wrappers_still_attached")
    if evidence.dead_symbols:
        violations.append("unexecuted_rebound_symbols")
    if not evidence.required_endpoints.issubset(evidence.flushed_endpoints):
        violations.append("missing_endpoint_flush_receipt")
    if not (evidence.flush_kl_ok and evidence.cached_state_kl_ok):
        violations.append("dual_state_numerical_parity_failed")
    if (
        evidence.completed_requests != evidence.expected_requests
        or evidence.truncated_outputs > 0
    ):
        violations.append("workload_conservation_violated")
    if not evidence.cumulative_diff_audited:
        violations.append("missing_cumulative_baseline_diff_audit")
    return (len(violations) == 0, tuple(violations))
```

Run the companion falsification probe under `python3 -B` to test binding-radius routing, state drift, counter-wrapper leaks, cached-state corruption, and truncation rejection:

```bash
python3 -B knowledge/workflows/verification/binding-radius-hot-reload-and-parity-hygiene/verify_probe.py
```

## Experimental Setup

Empirical evidence comes from the 61.9-hour three-stage 24-device disaggregated serving campaign running 1,792 scored requests across three concurrency tiers (32, 64, and 128) with exact 1,024-token output conservation, a 30-question GSM8K accuracy gate, and dual-state `flush` plus `prefill_hit` teacher-forced KL verification calibrated against baseline node 0. Across submitted primary evaluation records (`ExperimentResultRecord` and `artifacts/`) for new candidates, Stage 2 executed 51 labeled evaluations (65 across all report files) under an explicit force-cold wrapper. Stage 3 instead enabled automated sub-200-millisecond binding-radius routing, 24-rank AST hot-rebind transactions extended with `ProcessStateGuard` and pre-sweep counter unwrapping, and authenticated 3-endpoint cache flushing across 56 new labeled evaluations (63 across all report files).

## Results and Boundaries

Enabling clean binding-radius routing turned zero-reuse cold restarts into verified fast swaps without introducing score drift:

| Measurement Dimension | Stage 2 (Force-Cold Override) | Stage 3 (Automated Binding-Radius Hygiene) | Operational Effect |
| --- | --- | --- | --- |
| Hot-reload hit rate | 0 / 51 new labeled (0 / 65 all reports; 0%) | 9 / 56 new labeled (16.1%; 10 / 63 = 15.9% all reports) | Reclaimed ~100 to 120 s per compatible run |
| Startup load latency (median) | 150.5 s cold boot (min 125.8 s, max 306.6 s; 2.26 h total boot vs 7.90 h active eval) | 19.3 to 42.8 s hot swap (18.2 to 20.1 s pure apply) vs 140.5 s median cold boot (2.09 h total boot vs 7.09 h active eval) | 3.3x to 7.3x faster candidate swap |
| Instrumentation unwrap & rollback | Not applicable | 0.37 to 0.38 s wrapper strip; 16.3 to 16.5 s full 24-rank rollback (Stage-3 harness extension) | Zero wrapper overhead during timed sweeps; `state_drift == []` |
| Dual-state parity catch | Flushed-only misses cached-state corruption | Caught `prefill_hit k3_kl_max=48.06` vs clean `3.35` on `#22` | Stopped silent cross-request contamination |

Four concrete failure boundaries defined the hard guardrails of the contract:

1. Cached instance callables defeat naive module rebinding. When an initialized object caches an imported function on an instance attribute in `__init__`, patching only the module dictionary leaves live instances calling the old signature (seen as a `TypeError` fallback on Stage 3 node 33). Extending the Stage-3 hot-rebind harness to scan live instance dictionaries and refresh cached callable attributes resolved this cleanly with LIFO rollback.
2. Persistent daemon loops exceed hot-reload radius. Editing long-running `while True` transfer or bootstrap worker loops (Stage 3 node 53) cannot update active stack frames through class-method rebinding and must route directly to `cold_start`.
3. Asynchronous transport ACKs can race immediate flush calls. Calling `/flush_cache` immediately after `prefill_hit` verification occasionally returned HTTP 400 until in-flight transfer completions drained; bounded retry polling (24 attempts at 0.35 s intervals) eliminated spurious flush failures.
4. Deterministic code defects must not trigger cold-restart fallback. Falling back to `cold_start` on name, attribute, or out-of-memory errors during hot apply destroys a healthy resident server for a bug guaranteed to crash cold boot as well.

### Cross-Domain Recalibration Boundaries

On frameworks lacking dynamic bytecode rebinding (such as compiled C++ or Rust binaries), `hot_reload` collapses to shared-library plugin swapping over stateless hooks or `warm_reuse` process pooling with identical flush, conservation, and cumulative baseline diff invariants.

## Pitfalls and Troubleshooting

### Disabling Hot Reload Globally After One Bad Swap

Adding a blanket `FORCE_TRUE_COLD_REBOOT=1` flag to batch drivers after one hot-reload bug drops hot-reload utilization to 0% for the rest of the campaign (as happened across 51 new labeled Stage 2 runs, burning 2.26 hours in cold boot). Fix the binding-radius classifier rule for the uncovered pattern instead of disabling hot reload globally.

### Auditing Only Flushed-State Numerical Parity

Running numerical checks only after clearing caches misses state-restoration defects in prefix caches, recurrent state pools, or memoized buffers. Always run paired `flush` and `prefill_hit` (warmed-state) checks before trusting timed throughput numbers.

### Trusting Single-Parent Diffs Across Multi-Hop Lineages

Checking only the delta from parent `#k` hides dead modules, unreferenced helper kernels, or weakened capacity guards accumulated across three earlier hops. Run an automated `#0 -> candidate` cumulative manifest audit before accepting any candidate into the mature frontier.

## Related Work

Online software updating and microkernel plugin isolation [4] formalize object-lifetime binding boundaries, while RSInfer's stateless hot-reloader [5] applies AST-scoped rebinding to GPU serving workers. Within ForeRSI's workflows package, connect this hygiene contract to three companion cards:

- Quantify how warm reuse lowers the boot-tax share inside session wall-clock budgets with [off-node-overhead-and-seat-formation-control](../orchestration/off-node-overhead-and-seat-formation-control.md).
- Order queued batches by resident hot-reload affinity to maximize swap hit rates with [adaptive-evaluation-ladders-and-affinity-queue-scheduling](../evaluation/adaptive-evaluation-ladders-and-affinity-queue-scheduling.md).
- Pair dual-state parity receipts with Watchdog demotion when contaminated nodes slip into the mature lineage with [stepping-stone-banking-synthesis-cadence-and-watchdog-breakers](../lineage-and-oversight/stepping-stone-banking-synthesis-cadence-and-watchdog-breakers.md).

## References

- [1] ForeRSI AST-Scoped Hot Rebinding and Process State Guard (`HotRebindTransaction` and `ProcessStateGuard`). [shiweijiezero/fore-rsi@4a5743a5 (ast_hot_rebind.py)](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/skills/inference/hot-reload-live-server/scripts/ast_hot_rebind.py)
- [2] ForeRSI Dual-State Teacher-Forced KL and Anytime-Valid Early-Stop Gates (`calibrate_golden_reference` and `verify_candidate_fidelity`). [shiweijiezero/fore-rsi@4a5743a5 (fast_eval_gates.py)](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/skills/inference/fast-screen-and-kl-verify/scripts/fast_eval_gates.py)
- [3] ForeRSI Evaluation Result Records, Artifact Verification, and Private Holdout Isolation (`ExperimentResultRecord`, `private_eval_directory_for_session`, and `submit_result`). [shiweijiezero/fore-rsi@06238944 (report.py)](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflow_runtimes/evaluation/report.py); [experimenter_driver.py](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflows/task/default/experimenter_driver.py); [tools.py](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflows/task/default/tools.py)
- [4] Michael Hicks and Scott Nettles, "Dynamic Software Updating," ACM Transactions on Programming Languages and Systems (TOPLAS), Vol. 27, No. 6, pp. 1049-1096 (2005). [DOI: 10.1145/1108970.1108971](https://doi.org/10.1145/1108970.1108971)
- [5] RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (2026), Section 4 stateless hot-swappable policy boundaries. [arXiv:2612.05815](https://arxiv.org/abs/2612.05815)
