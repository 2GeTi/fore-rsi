<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Enforce Complete Workload Parity, Isolate Host Noise, and Cut Non-Timed Turnaround

Trustworthy, high-velocity experimentation requires protecting measurement truth while actively removing non-measurement waiting time. Require full workload completion against baseline `#0` so truncated runs never masquerade as speedups, separate shared-host interference from candidate code effects, and compress non-timed startup, compile, load, and warmup overhead alongside offline estimation on saved artifacts.

## Motivation

Three recurring evaluation pitfalls routinely mislead or stall multi-hour research runs. First, when a heavy tail request, batch, or solver trajectory hits a timeout or runtime error and aborts early, the surviving shorter items finish with artificially low tail latency and inflated throughput—poisoning `best_value` through survivorship bias if recorded as `valid`. Second, on shared multi-tenant hosts, co-located jobs competing for host DRAM, filesystem I/O, or power budget can slow an unedited stage by 15–30%, causing a sound algorithmic branch to be retired as a false regression. Third, teams often treat a sluggish evaluation wrapper—where half of every 20-minute run goes to cold environment setup, redundant compilation, file copying, or untimed warmup—as unchangeable boilerplate while using live hardware runs to brute-force parameter tweaks that saved traces could answer offline in milliseconds.

Observable warning signs show up clearly in experiment reports and session telemetry:
- Completed request, sample, or token counts drop below `#0`, or a run finishes right on a timeout ceiling (`300s + grace`) with sudden tail-latency "improvements."
- Identical or untouched baseline stages swing by `>10–15%` across hosts or time-of-day windows.
- `experiment_duration_seconds` is two to three times longer than the timed benchmark window itself, leaving `Explorer` branches queued behind non-timed startup and warmup waits.

## Principles and Judgment

1. Baseline, strongest-node, and physical-ceiling comparison with non-truncated completion: judge every measurement simultaneously against `#0` baseline (invariants and non-truncated workload completion), the current strongest node per metric (preventing false celebration over a weak parent), and theoretical ceilings. A canonical measurement earns `status="valid"` only when it completes the full canonical window or dataset with zero fatal errors and zero timeout cancellations; intentional short slices belong under `status="reference"`, and truncated or cancelled canonical runs must be recorded as `status="failed"` (`value: null`).
2. Separating host contention and window boundaries from code regressions: fixed-duration trace benchmarks naturally step up or down when one large boundary request barely crosses the cutoff, while shared-host contention degrades unchanged stages alongside modified ones. Compare unchanged baseline-stage sentinels (such as standard prefill throughput or step time on untouched shapes) and live host telemetry (`MemAvailable`, CPU/IO wait, device clocks, foreign processes) before attributing an unexpected drop to candidate code.
3. Offline estimation plus non-timed turnaround ownership: saved per-sample outputs and traces from `#0` and early nodes allow fast analytical and replay checks for scheduling, threshold, or capacity trade-offs (calibrated against each new full run, without inventing fake black-box simulators). Meanwhile, `Experimenter` owns streamlining non-timed setup, persistent caching, loading, and warmup inside `shared/` without altering declared evaluation standards.

## Practice

1. Audit raw completion parity before reporting:
   - Inspect raw evaluator outputs (`artifacts/*.json` or logs) on every run to confirm zero fatal errors and full request/sample/token parity against `#0`.
   - Record any truncated or wrong-provenance canonical run as `status="failed"` (`value: null`), and clear previously recorded distorted non-`#0` numbers via `invalidate_measurements`.
2. Measure and compress non-timed overhead in `shared/experiment_runbook.md`:
   - Break wall-clock runtime into `setup + build/JIT + load + warmup` versus `timed_window`, keeping bulky raw traces on remote or scratch storage rather than local workspace disk.
   - Eliminate avoidable non-timed waiting via shared native virtualenvs, persistent compiler/asset caches, warm service reuse with explicit state resets between conditions, and safe parallel execution across idle leased units.
   - For example, if a two-condition run spends `480s` booting and warming up and `600s` in timed windows, reusing one warm instance across both conditions with an explicit state reset and pre-populated compiler cache cuts turnaround by roughly `40%` with identical timed fidelity.
3. Screen host health on placement and anomalies: check free device memory, host `MemAvailable`, and co-located load before launching; if an unchanged stage sentinel drops sharply alongside noisy host load, re-verify on a clean host before retiring the branch.

## Boundaries and Exceptions

Never shorten declared timed measurement windows, skip steady-state warmup so cold JIT compilation spills into timed windows, or relax quality checks in the name of turnaround speed. Likewise, do not use offline trace replay to claim final gains on effects governed by live hardware contention, numerical precision, or compiler register allocation—use offline replay to prune bad parameter choices quickly, then confirm survivors on full `valid` runs.

## Examples and References

During a 300-second multi-concurrency serving benchmark with a 330-second drain cap, a regression in batch-2 decode pushed one 26k-token request past `330s`; cancelling that heavy tail request dropped total generated tokens from `76k` to `48k` while making P95 interactivity appear higher on surviving short requests—catching the token-count drop prevented survivorship bias from corrupting the frontier. In the same cluster, comparing an untouched 4096-token prefill sentinel in `server.log` (`8,320 -> 6,680 tok/s`) proved that an apparent `-20%` regression came from six external processes saturating host DRAM and PCIe rather than the candidate's kernel change.
