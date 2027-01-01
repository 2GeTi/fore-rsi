<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Shape Evaluation Ladders and Affinity-Clustered Early-Stop Queues From Startup-to-Sweep Cost Ratios

Forcing a rigid two-pass `screen` then `full` evaluation funnel wastes scarce hardware whenever environment startup is expensive or the screen consumes more than half of a full sweep, while FIFO queue dispatch breaks resident warm clusters and runs degraded candidates to bitter completion. Choosing between two-pass ladders and single-pass progressive early-stopping sweeps from measured startup-to-sweep ratios, combined with off-device preflight bouncing and hot-affinity batch ordering, maximizes verified candidates per hardware hour.

## Background and Motivation

Multi-agent optimization teams depend on an evaluation funnel to filter weak hypotheses quickly before spending full benchmark time on strong winners. Yet copying a default two-stage `screen -> full` template blindly across domains often backfires.

When a system requires two to three minutes of cold startup (such as loading multi-node sharded weights, compiling kernels, or warming database caches) and a shortened screen still takes 60% to 70% of the full sweep, every winning candidate pays the startup cost twice and runs nearly 1.7x the benchmark work. Worse, shortened proxy screens frequently under-sample steady-state queue depth or tail convergence, letting candidates pass L1 only to regress on full load.

Even with a sound ladder, naive FIFO queue execution wastes hardware in two additional ways. Submitting untested code onto shared hardware burns full boot cycles on trivial syntax or schema bugs, while alternating between mutually incompatible branches forces repeated cold restarts instead of clustering hot-reloadable siblings together.

## Applicability

Apply this ladder-sizing and queue-scheduling law whenever configuring ForeRSI's plain-code `Experimenter` harness (`ExperimenterDriver`, `ExperimentResultRecord`, and `submit_result` [1]) or custom batch evaluation drivers across distributed serving, ML training sweeps, compiler benchmark suites, scientific simulations, or database stress tests:

```text
Measure (T_boot, T_screen, T_full, p_pass) --> Select 2-pass screen->full OR 1-pass progressive L2
Incoming queue (2-4 co-leased items)       --> Off-device <1s preflight bounce broken builds
                                           --> Affinity cluster (warm -> hot -> largest peer seed -> cold)
                                           --> Progressive milestone early-stop (preserve completed tiers)
```

- Tier 1 universal invariant core: the expected-cost crossover between two-pass screening and single-pass progressive early stopping, off-device preflight rejection of deterministic defects, hot-affinity peer clustering, and preserving completed independent condition measurements on early abort hold across every hardware platform and domain.
- Tier 2 recalibrated parameters: measure startup latency $T_{\text{boot}}$, screen duration $T_{\text{screen}}$, full sweep duration $T_{\text{full}}$, historical pass rate $p_{\text{pass}}$, early-stop fraction $\gamma_{\text{abort}}$, and per-condition abort margins $\delta_{\text{abort}}$ (typically 2% to 3% looser than the candidate's target parent) directly from `#0` and early frontier logs.
- Tier 3 runtime and harness constraints: milestone streaming early-stop requires the evaluation script to emit structured completion receipts (recorded into `ExperimentResultRecord` via `submit_result` [1]) after each independent sub-condition, and peer clustering requires a static compatibility oracle or topology matcher.

## Principles and Analysis

Evaluation throughput is governed by expected hardware time per settled candidate, not by how small an individual screen looks in isolation. Compare two funnel designs explicitly over the same candidate stream before locking a workflow contract.

### Two-Pass Screening Versus Single-Pass Progressive Early Stopping

Let $T_{\text{boot}}$ denote startup or reload latency, $T_{\text{screen}}$ denote a separate L1 proxy screen duration, $T_{\text{full}}$ denote the canonical multi-condition benchmark duration, and $p_{\text{pass}} \in (0, 1)$ denote the fraction of queued candidates that clear the screen and advance to canonical evaluation. Let $\alpha_{\text{re}} \in \{0, 1\}$ equal 0 if a winning screen promotes directly onto the same live instance via `warm_reuse` with zero code change, and 1 if canonical evaluation pays a second cold boot. Expected hardware time per candidate under a two-pass ladder is:

$$
E[T_{\text{2-pass}}] = T_{\text{boot}} + T_{\text{screen}} + p_{\text{pass}} \bigl(\alpha_{\text{re}}\, T_{\text{boot}} + T_{\text{full}}\bigr)
$$

Now compare a single-pass progressive canonical sweep that orders cheap, high-discrimination gates first (correctness gate, then lightweight tier, then heaviest tier) and aborts losing candidates after an average fraction $\gamma_{\text{abort}} \in (0, 1)$ of $T_{\text{full}}$ while saving every 100%-completed condition's measurement as `"valid"`:

$$
E[T_{\text{1-pass}}] = T_{\text{boot}} + (1 - p_{\text{pass}})\,\gamma_{\text{abort}}\, T_{\text{full}} + p_{\text{pass}}\, T_{\text{full}}
$$

Subtracting the two expectations yields the exact crossover criterion. A separate two-pass screen beats single-pass progressive early stopping if and only if:

$$
\frac{T_{\text{screen}}}{T_{\text{full}}} + p_{\text{pass}}\,\alpha_{\text{re}}\,\frac{T_{\text{boot}}}{T_{\text{full}}} < (1 - p_{\text{pass}})\,\gamma_{\text{abort}}
$$

When $T_{\text{screen}} / T_{\text{full}}$ is small (for example `<= 0.20`) and `screen` promotes without rebooting ($\alpha_{\text{re}} = 0$), two-pass screening wins decisively. When $T_{\text{screen}} / T_{\text{full}} \ge 0.50$ or $\alpha_{\text{re}} = 1$ with heavy $T_{\text{boot}}$, two-pass screening loses on both expected wall time and tail fidelity; collapsing into a single-pass progressive canonical sweep eliminates double-boot tax and promotes winners with zero extra passes. For streaming single-condition benchmarks, anytime-valid betting confidence sequences [2, 3] (`BettingConfidenceSequence`) enforce the same early-abort discipline without inflating Type-I false-rejection error under continuous peeking.

### Off-Device Preflight and Affinity-Clustered Wave Ordering

When $W$ candidates sit queued for one exclusive evaluation unit, executing them in FIFO arrival order interleaves incompatible code trees (`A -> B -> A`), paying cold boot on every transition. Instead, co-lease a wave of 2 to 4 candidates, run a sub-second off-device static preflight (syntax, undefined symbols, unpack arity, frozen-struct mutation checks) to bounce defective submissions at `0 s` hardware cost, and reorder surviving wave items dynamically after each run:

1. Priority 0 (`warm_reuse`): exact content and flag match to the currently resident live service (`0 s` boot).
2. Priority 1 (`hot_reload`): candidates statically compatible with the live resident service (`~15-40 s` swap).
3. Priority 2 (`cluster_seed`): when no pending item matches the live service and a cold restart is unavoidable, boot the candidate with the largest pairwise `hot_reload` peer cluster first so its siblings hot-reload onto it immediately afterward.
4. Priority 3 (`cold_start`): isolated cold-only edits run last, keeping the hardware pipeline zero-gap via bridge locks across consecutive wave items.

## Method and Implementation

Implement funnel selection, off-device bouncing, affinity clustering, and progressive milestone early stopping directly inside the plain-code evaluation harness orchestrated by `Experimenter` (`ExperimenterDriver`, `ExperimentResultRecord`, and `submit_result` [1]) so evaluation hardware advances back-to-back without waiting on LLM orchestration turns between runs.

The companion directory records ForeRSI runtime coordinates in [code_refs.md](./adaptive-evaluation-ladders-and-affinity-queue-scheduling/code_refs.md) and a runnable sub-second verification probe in [verify_probe.py](./adaptive-evaluation-ladders-and-affinity-queue-scheduling/verify_probe.py). The core scheduler skeleton below implements both the ladder crossover decision and affinity-clustered wave ordering:

```python
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

LadderStrategy = Literal["two_pass_screen_then_full", "single_pass_progressive_full"]


@dataclass(frozen=True, slots=True)
class FunnelEconomics:
    """Measured timing parameters governing ladder collapse versus two-pass screening."""

    boot_seconds: float
    screen_seconds: float
    full_seconds: float
    pass_rate: float
    early_abort_fraction: float
    screen_requires_reboot_for_full: bool


def select_ladder_strategy(econ: FunnelEconomics) -> tuple[LadderStrategy, float, float]:
    """Compare expected hardware seconds of two-pass vs single-pass progressive sweeps."""
    if econ.full_seconds <= 0 or not (0.0 <= econ.pass_rate <= 1.0):
        raise ValueError("full_seconds must be positive and pass_rate must lie in [0, 1]")
    re_boot = econ.boot_seconds if econ.screen_requires_reboot_for_full else 0.0
    two_pass = econ.boot_seconds + econ.screen_seconds + econ.pass_rate * (re_boot + econ.full_seconds)
    one_pass = (
        econ.boot_seconds
        + (1.0 - econ.pass_rate) * econ.early_abort_fraction * econ.full_seconds
        + econ.pass_rate * econ.full_seconds
    )
    strategy: LadderStrategy = (
        "two_pass_screen_then_full" if two_pass < one_pass else "single_pass_progressive_full"
    )
    return strategy, round(two_pass, 2), round(one_pass, 2)


def order_wave_by_affinity(
    candidates: Sequence[str],
    *,
    resident_id: str | None,
    mode_fn: Callable[[str, str], Literal["warm_reuse", "hot_reload", "cold_start"]],
) -> list[tuple[str, str]]:
    """Order co-leased candidates to maximize warm_reuse and hot_reload peer clustering."""
    remaining = list(candidates)
    live = resident_id
    schedule: list[tuple[str, str]] = []
    rank = {"warm_reuse": 0, "hot_reload": 1, "cold_start": 2}

    while remaining:
        if live is not None:
            scored = [(rank[mode_fn(live, cid)], idx, mode_fn(live, cid), cid) for idx, cid in enumerate(remaining)]
            scored.sort()
            if scored[0][0] < 2:
                _, _, mode, chosen = scored[0]
                schedule.append((chosen, mode))
                remaining.remove(chosen)
                continue
        # No live warm/hot match: seed the candidate with the largest hot-reload peer cluster.
        best_idx, best_peers = 0, -1
        for i, base in enumerate(remaining):
            peers = sum(
                1 for j, other in enumerate(remaining) if i != j and mode_fn(base, other) in ("warm_reuse", "hot_reload")
            )
            if peers > best_peers:
                best_peers, best_idx = peers, i
        chosen = remaining.pop(best_idx)
        schedule.append((chosen, f"cold_seed_peers_{max(best_peers, 0)}"))
        live = chosen
    return schedule
```

Run the standalone probe under `python3 -B` to verify the two-pass versus single-pass crossover, peer-clustered boot savings over FIFO order, and early-stop receipt preservation:

```bash
python3 -B knowledge/workflows/evaluation/adaptive-evaluation-ladders-and-affinity-queue-scheduling/verify_probe.py
```

## Experimental Setup

Empirical calibration comes from the 61.9-hour three-stage 24-device disaggregated serving campaign evaluating a four-stage multi-condition benchmark: a 30-question accuracy gate plus four concurrency sweeps (1, 32, 64, and 128) totaling 1,792 requests. Stage 1 and early Stage 2 ran separate 3-tier L1 screens of 256 requests per tier ahead of full 1,792-request L2 runs; Stage 3 collapsed into single-pass progressive early-stopping L2 using `HOT_FIRST_ORDER=1` affinity chaining, off-GPU `ast_preflight_check.py`, and per-tier regression guards calibrated 2.0% to 2.5% looser than the candidate's target parent.

## Results and Boundaries

Collapsing high-ratio two-pass screens into single-pass progressive early stopping with affinity clustering cut wasted hardware time sharply across Stage 3:

| Scheduling Mechanism | Stage 1 / Stage 2 Baseline | Stage 3 Progressive + Affinity Queue | Measured Hardware Impact |
| --- | --- | --- | --- |
| Screen-to-full funnel | Separate L1 (`370-437 s`, 60% to 70% of full) + second cold boot (`150.5 s` median) | Single-pass progressive L2 (`604.6 s` median full sweep across 37 runs) | Eliminated double-boot tax and L1/L2 rank mismatch on `c=128` |
| Progressive early stopping | 0 early stops in Stage 1; 1 in Stage 2 | 19 timed non-`c=128` early stops in Stage 3 | Saved 8,407.9 s (140.1 min); median 525.1 s saved per early-stopped run |
| Off-device preflight bounce | 21 hardware bounces in Stage 2 | 2 hardware bounces in Stage 3 (`<0.3 s` off-GPU AST check) | Avoided ~140 s cold-boot waste per syntax/attribute/frozen-struct bug |
| Wave affinity ordering (`HOT_FIRST_ORDER`) | 0 / 51 new labeled hot reloads (0 / 65 all reports; 0%) in Stage 2 | 9 / 56 new labeled hot reloads (16.1%; 10 / 63 = 15.9% all reports; `19.3-42.8 s` swaps) | Preserved live resident clusters before cold-switching branches |

Two concrete Stage-3 early-stop traces illustrate how partial receipts stay useful:

1. Fast correctness abort on node 51: hot-reloaded in 19.3 s and stopped at 67.0 s immediately after the accuracy gate dropped from 29/30 to 28/30, saving over 535 seconds of pointless concurrency sweeps while preserving the exact failing question log for root-cause diagnosis.
2. Mid-sweep degradation abort on node 53: passed accuracy (29/30 in 6.6 s) and cut TTFT to 263.7 ms at `c=1` and by 147.3 ms at `c=64`, then tripped the concurrency-64 throughput guard and stopped at 386.9 s (768 of 1,792 requests). That abort saved about 218 seconds on concurrency 128 while preserving every 100%-completed lower-tier measurement as valid diagnostic evidence.

### Cross-Domain Recalibration Boundaries

Keep a two-pass `screen -> full` ladder whenever $T_{\text{screen}} / T_{\text{full}} \le 0.20$ and the screen correlates monotonically with the canonical metric (for example, 1-fold cross-validation before 10-fold CV, or 2-minute compiler micro-kernels before a 40-minute full benchmark suite). Collapse to single-pass progressive early stopping whenever startup dominates ($T_{\text{boot}} / T_{\text{full}} \ge 0.20$) or when a faithful proxy still costs over half of a full sweep.

## Pitfalls and Troubleshooting

### Setting Early-Stop Thresholds Too Tight Around Noisy Baselines

Aborting a candidate whenever `c=32` trails the global leader by 0.2% discards orthogonal improvements anchored on a slightly older parent or specializing in `c=128` tail throughput. Calibrate progressive early-stop floors 2.0% to 3.0% looser than the candidate's own target parent rather than clamping them to the strictest global record across unrelated tiers.

### Discarding Completed Condition Measurements on Early Abort

Marking an entire early-stopped run `failed` destroys valid measurements from earlier 100%-completed concurrency tiers, hiding latency or sub-regime wins that could inform future stepping stones. Preserve every 100%-completed independent condition as `"valid"` and mark only unrun or mid-stage aborted tail conditions as `"failed"` with a null value [1].

### Running High-Overhead Screens That Under-Sample the True Bottleneck

In Stage 1 and early Stage 2, 256-request L1 screens at concurrency 128 finished during ramp-up before steady-state queue saturation appeared, causing candidates to pass L1 and regress on full 1,024-request L2 sweeps. Whenever a proxy screen omits the steady-state regime that dominates canonical scoring, promote directly to progressive canonical runs or calibrate the proxy's rank correlation periodically [3].

## Related Work

Successive Halving and Hyperband [4] formalize adaptive multi-fidelity resource allocation across candidate arms, while anytime-valid betting confidence sequences [2, 3] generalize sequential early stopping without optional-stopping bias. Within ForeRSI's workflows package, connect this scheduling contract to three companion cards:

- Track how boot tax and queue saturation affect global session efficiency with [off-node-overhead-and-seat-formation-control](../orchestration/off-node-overhead-and-seat-formation-control.md).
- Guarantee that affinity-clustered `warm_reuse` and `hot_reload` runs remain causally clean with [binding-radius-hot-reload-and-parity-hygiene](../verification/binding-radius-hot-reload-and-parity-hygiene.md).
- Bank orthogonal sub-metric wins discovered during multi-condition sweeps without losing them to parallel leaders using [stepping-stone-banking-synthesis-cadence-and-watchdog-breakers](../lineage-and-oversight/stepping-stone-banking-synthesis-cadence-and-watchdog-breakers.md).

## References

- [1] ForeRSI Plain-Code `Experimenter` Driver, `ExperimentResultRecord` Schema, and `submit_result` Tool (`ExperimenterDriver`, `ExperimentResultRecord`, and `submit_result`). [shiweijiezero/fore-rsi@06238944 (experimenter_driver.py)](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflows/task/default/experimenter_driver.py); [report.py](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflow_runtimes/evaluation/report.py); [tools.py](https://github.com/shiweijiezero/fore-rsi/blob/06238944/src/forersi/workflows/task/default/tools.py)
- [2] Ian Waudby-Smith and Aaditya Ramdas, "Estimating means of bounded random variables by betting," Journal of the Royal Statistical Society Series B, Vol. 86, No. 1, pp. 1-27 (2024). [arXiv:2006.04347](https://arxiv.org/abs/2006.04347); [DOI: 10.1093/jrsssb/qkad009](https://doi.org/10.1093/jrsssb/qkad009)
- [3] ForeRSI Anytime-Valid Sequential Screening and Proxy Calibration Knowledge Card (`BettingConfidenceSequence`). [shiweijiezero/fore-rsi@4a5743a5 (anytime-valid-sequential-screening-and-proxy-calibration.md)](https://github.com/shiweijiezero/fore-rsi/blob/4a5743a59be2a8ed30e496bcaa688728a176dceb/knowledge/general/research-and-learning/anytime-valid-sequential-screening-and-proxy-calibration.md)
- [4] Lisha Li, Kevin Jamieson, Giulia DeSalvo, Afshin Rostamizadeh, and Ameet Talwalkar, "Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization," Journal of Machine Learning Research, Vol. 18, No. 185, pp. 1-52 (2018). [arXiv:1603.06560](https://arxiv.org/abs/1603.06560)
