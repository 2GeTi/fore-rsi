<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Evaluation Parity, Cost Economy, and Research Velocity

This reference captures ForeRSI principles for running task optimization and experimental pipelines across inference, scientific simulation, design, and machine-learning domains.

## Starting Floor and True Ceiling

- Start from the strongest permissible open-source implementation, packages, and verified `--reference` assets as the baseline floor rather than reimplementing weak prototypes from scratch.
- Target the dominant physical or algorithmic bottleneck with one clear causal thesis per branch, and synthesize winning orthogonal branches into combined frontiers promptly.
- Keep general orchestration domain-agnostic across GPU, CPU, non-scalar design, and benchmark workloads; place domain-specific tools in domain workflows or session `shared/` scripts.

## Measurement Integrity and Calibration

- Require 100% workload, dataset, and evaluation parity against `#0` for any `status="valid"` measurement; mark partial screens as `status="reference"` and truncated or broken runs as `status="failed"` with `value=None`.
- Treat `shared/target_profile.md` as falsifiable: calibrate pre-`#0` predictions against `#0` raw `artifacts/` immediately after baseline measurement, and re-study primary external literature/code to refactor problem representations when consecutive branches stall.
- Give epistemic diagnosis, minimal toy/discriminating probes, and clean external open-source baseline reproductions first-class execution priority alongside optimization candidates; bank verified reusable baselines or harnesses via `adopted_conditions=[]` stepping stones.
- Reconcile `expected_value` and predicted intermediate observables against raw measured `artifacts/` at every settlement so refuted assumptions update `target_profile.md` and `<session>/knowledge_base/` without writing absolute "infeasible" claims lacking physical disproof.

## Fast Screening and Compute Economy

- Verify `shared/target_profile.md`, `shared/experiment_runbook.md`, resource locks, and `#0` smoke checks before unleashing parallel workers so Wave 1 does not trigger hardware contention or NFS stalls.
- Reuse warm processes, compiled caches, and copy-on-write workspaces; continuously upgrade `shared/` screening harnesses across later waves to cut iteration latency and token cost.
- Fix recoverable harness or environment defects in `shared/` instead of bouncing candidates back with repeated transient failures.
