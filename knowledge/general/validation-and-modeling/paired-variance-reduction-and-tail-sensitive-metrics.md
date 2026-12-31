<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Common Random Numbers, Control Variates, and Tail-Aligned Metrics Cut Evaluation Variance Without Hiding P99 Regressions

Comparing system or model candidates on independent random request draws buries real 2% to 5% improvements beneath cross-input difficulty variance, while averaging ratios or ignoring P99 tail latency promotes batching tricks that degrade user-visible SLOs. Locking Common Random Numbers across paired evaluations, subtracting optimal zero-mean Control Variates, and matching summary statistics to physical conservation laws shrinks required sample counts by 5x to 25x while surfacing mean-versus-tail inversions upfront.

## Background and Motivation

Two statistical mistakes corrupt noisy systems and algorithm benchmarks:

1. Unpaired independent sampling: evaluating baseline $A$ on 200 randomly sampled requests and candidate $B$ on 200 freshly drawn requests injects prompt-length and problem-difficulty variance $\sigma_{\text{input}}^2$ into $\bar{Y}_B - \bar{Y}_A$. When input variance is ten times larger than run-to-run jitter, detecting a real 3% speedup requires $20\times$ more benchmark compute than paired evaluation on identical seeds.
2. Mean-only and harmonic/arithmetic aggregation bugs: averaging per-request token/s rates equally across a 10-token prompt and a 10,000-token prompt overweights tiny requests by $1,000\times$ relative to true system throughput $\sum \text{tokens}_i / \sum \text{time}_i$; meanwhile, aggressive dynamic batching can lower mean latency by 12% while stalling queued requests and doubling P99 tail latency past the service-level objective.

Combining Monte Carlo variance reduction (Common Random Numbers plus linear Control Variates) with unit-consistent and tail-sensitive metrics fixes both blind spots at zero extra hardware cost.

## Applicability

Apply paired Common Random Numbers (`CRN`), linear Control Variates, and joint `(total_rate, P50, P99)` reporting across every A/B benchmark, serving load test, stochastic compiler/heuristic search, and Monte Carlo simulation:

```text
Shared seed omega_1..omega_N --> run Baseline Y_A(omega_i) & Candidate Y_B(omega_i) + known covariate X(omega_i)
                             --> paired delta D_i = Y_B,i - Y_A,i - beta* (X_i - E[X])
                             --> check BOTH aggregate rate (Sum W / Sum T) AND paired P99 tail bound
```

Use CRN whenever input seeds, arrival timestamps, and shard orders sit under harness control. Add a Control Variate $X$ (such as known input token length, circuit gate count, or analytical proxy cost with known population expectation $\mu_X$) whenever evaluating on a finite subsample of a larger known corpus.

## Principles and Analysis

### Variance Reduction From Common Random Numbers (Paired Coupling)

Let $Y_A(\omega)$ and $Y_B(\omega)$ denote baseline and candidate measurements on random draw $\omega$, with marginal variances $\sigma_A^2$, $\sigma_B^2$ and cross-system Pearson correlation $\rho_{AB} = \mathrm{Corr}(Y_A(\omega), Y_B(\omega))$. Under independent draws $\omega_i \perp \omega'_i$ versus coupled Common Random Numbers $\omega_i = \omega'_i$ across $N$ samples [1]:

$$
\mathrm{Var}(\bar{Y}_B^{\text{ind}} - \bar{Y}_A^{\text{ind}}) = \frac{\sigma_A^2 + \sigma_B^2}{N}, \qquad \mathrm{Var}(\bar{Y}_B^{\text{CRN}} - \bar{Y}_A^{\text{CRN}}) = \frac{\sigma_A^2 + \sigma_B^2 - 2 \rho_{AB} \sigma_A \sigma_B}{N}
$$

When $\sigma_A \approx \sigma_B = \sigma$ and cross-problem difficulty correlation is $\rho_{AB} = 0.96$ (typical across variable-length prompts or heterogeneous benchmark problems), CRN shrinks estimator variance by a factor of:

$$
\frac{\mathrm{Var}_{\text{ind}}}{\mathrm{Var}_{\text{CRN}}} = \frac{2 \sigma^2}{2 \sigma^2 (1 - \rho_{AB})} = \frac{1}{1 - \rho_{AB}} = 25\times
$$

Achieving the exact same confidence interval width takes 8 coupled samples instead of 200 independent samples.

### Optimal Control Variate Adjustment Against Subsample Drift

Even with paired CRN, if $B$'s speedup scales with problem size $X_i$ (for example $D_i = Y_{B,i} - Y_{A,i}$ is larger on long prompts) and a fast 30-sample screen happens to draw shorter-than-average prompts ($\bar{X} < \mu_X$, where $\mu_X = \mathbb{E}[X]$ is known exactly over the full dataset), raw $\bar{D}$ underestimates full-dataset gain. Given an auxiliary covariate $X$ with known expectation $\mu_X$, define the unbiased control-variate estimator for any scalar $\beta \in \mathbb{R}$:

$$
\hat{\mu}_{\text{CV}}(\beta) = \bar{D} - \beta (\bar{X} - \mu_X), \qquad \mathbb{E}[\hat{\mu}_{\text{CV}}(\beta)] = \mathbb{E}[D]
$$

Minimizing $\mathrm{Var}(\hat{\mu}_{\text{CV}}(\beta)) = \frac{1}{N}\big(\mathrm{Var}(D) - 2 \beta\,\mathrm{Cov}(D, X) + \beta^2\,\mathrm{Var}(X)\big)$ yields the exact optimal coefficient $\beta^\star$ and residual variance reduction factor:

$$
\beta^\star = \frac{\mathrm{Cov}(D, X)}{\mathrm{Var}(X)}, \qquad \mathrm{Var}(\hat{\mu}_{\text{CV}}(\beta^\star)) = (1 - \rho_{D, X}^2)\,\mathrm{Var}(\bar{D})
$$

Known-mean covariates $\mu_X$ are free in almost every benchmark: total corpus average prompt tokens, average graph degree, or exact baseline `#0` full-sweep score [2]. In practice, estimate $\hat{\beta}^\star$ via ordinary least squares; for $N \ge 25$, plug-in bias is $O(1/N)$ and cross-fitting two halves eliminates finite-sample bias completely.

### Rate-Aggregation Conservation and Mean-Versus-P99 Tail Reversals

Two aggregation laws prevent distorted leaderboard rankings:

1. Ratio-of-sums versus mean-of-ratios: for requests $i = 1, \dots, N$ completing work $w_i$ (tokens, bytes, gates) in wall time $t_i$, true physical throughput is $\frac{\sum_i w_i}{\sum_i t_i}$ (a duration-weighted average of individual rates $r_i = w_i / t_i$), never the unweighted arithmetic mean $\frac{1}{N}\sum_i \frac{w_i}{t_i}$ [4]. By Jensen's inequality on $1/t$, unweighted rate averaging systematically rewards starving long requests to rush 1-token micro-requests.
2. Joint mean + P99 acceptance gate: queue-batching policies (such as holding arriving requests for 25 ms to form larger GEMM tiles) reduce per-token compute time while adding queueing delay to tail arrivals, lowering $\mathbb{E}[T]$ while violating $Q_{0.99}(T) \le T_{\text{SLO}}$ [3]. Promote an optimization only when aggregate throughput improves and P99 tail latency stays within its paired confidence bound.

## Method and Implementation

The companion directory packages the 2-fold cross-fitted Control Variate estimator, conserved rate aggregator, and P99 SLO gate in [paired_control_variates.py](./paired-variance-reduction-and-tail-sensitive-metrics/paired_control_variates.py) alongside its sub-second falsification probe in [verify_probe.py](./paired-variance-reduction-and-tail-sensitive-metrics/verify_probe.py). The core estimator below combines paired CRN differences with cross-fitted linear Control Variates [1, 2] for unbiased variance shrinkage:

```python
from __future__ import annotations

import math

import numpy as np


def _ols_slope(x_vec: np.ndarray, y_vec: np.ndarray) -> float:
    x_c = x_vec - float(np.mean(x_vec))
    denom = float(np.dot(x_c, x_c))
    return 0.0 if denom <= 1e-15 else float(np.dot(x_c, y_vec - float(np.mean(y_vec)))) / denom


def paired_cross_fitted_cv(
    baseline_y: np.ndarray,
    candidate_y: np.ndarray,
    covariate_x: np.ndarray,
    *,
    known_covariate_mean: float,
) -> tuple[float, float, float]:
    """Return `(adjusted_mean_delta, standard_error, variance_reduction_factor)` via CRN + CV."""
    n = len(baseline_y)
    diffs = candidate_y - baseline_y
    centered_x = covariate_x - known_covariate_mean
    mid = n // 2
    beta_a = _ols_slope(covariate_x[:mid], diffs[:mid])
    beta_b = _ols_slope(covariate_x[mid:], diffs[mid:])
    adj = np.empty(n, dtype=np.float64)
    adj[:mid] = diffs[:mid] - beta_b * centered_x[:mid]
    adj[mid:] = diffs[mid:] - beta_a * centered_x[mid:]
    se = float(np.std(adj, ddof=1)) / math.sqrt(n)
    var_unpaired = (float(np.var(baseline_y, ddof=1)) + float(np.var(candidate_y, ddof=1))) / n
    return float(np.mean(adj)), se, var_unpaired / max(1e-18, se * se)
```

Run the standalone falsification probe to verify $>100\times$ CRN+CV variance reduction, batch-hold P99 tail violation detection, and unweighted rate-averaging fallacy exposure:

```bash
python3 knowledge/general/validation-and-modeling/paired-variance-reduction-and-tail-sensitive-metrics/verify_probe.py
```

## Experimental Setup

Art B. Owen [1] derived the exact variance-reduction equations for Common Random Numbers and linear Control Variates; Deng et al. [2] deployed linear pre-experiment control variates (`CUPED`) across industrial A/B experimentation platforms, cutting required traffic and experiment duration in half; and Dean and Barroso [3] established P99 tail latency amplification across fan-out distributed services.

### Baseline Credibility and Conditional Premises

Two physical conditions govern CRN and Control Variate validity. First, `known_covariate_mean` $\mu_X$ must depend strictly on pre-treatment input or baseline properties (such as `prompt_tokens` or baseline reference score), never on a quantity mutated by the candidate itself: adjusting for a post-treatment covariate affected by the candidate introduces post-treatment bias. Second, CRN couples workload randomness (which prompts arrive when), not asynchronous OS or network thermal drift; interleave `A-B-B-A` paired runs back-to-back on the same machine rather than running all baseline shards in the morning and all candidate shards under heavy cluster load at night.

## Results and Boundaries

Combining paired CRN, pre-treatment Control Variates (`CUPED`), and conserved aggregate/tail metrics transforms noisy benchmarks into high-precision instruments:

| Evaluation Design | Variance on Heterogeneous Workloads ($\rho = 0.96$) | Samples Needed for $\pm 1.5\%$ CI | Vulnerable to Short-Request Rate Gaming? | Catches Batching P99 Stalls? |
| --- | --- | --- | --- | --- |
| Unpaired draws + `mean(tok_i / t_i)` | $1.00\times$ (baseline noise) | ~400 shards | Yes (Jensen bias) | No |
| Paired CRN on mean latency only | $0.04\times$ ($25\times$ reduction) | ~16 shards | Partial | No (hides tail spikes) |
| Paired CRN + cross-fitted CV + `(Sum W/Sum T, P99)` | $<0.01\times$ ($>100\times$ when $\rho_{D,X}$ high) | 12 to 25 shards (for mean) | No (conserved work/time) | Yes (requires $\ge 200$ requests for P99) |

### Sample-Size Floor for P99 Tail Quantile Estimation

Notice the crucial statistical asymmetry between mean estimation and P99 estimation: while CRN+CV shrinks the standard error of a mean difference cleanly at $N = 20$ shards, the empirical 99th percentile on $N < 100$ requests equals the single worst request (`max`), which has high order-statistic variance. Screen mean and throughput gains fast on $N = 20\text{ to }40$ paired shards, and require a full-sweep $N \ge 300\text{ to }500$ request run before certifying P99 tail-latency compliance.

## Pitfalls and Troubleshooting

### Fitting $\hat{\beta}$ In-Sample on Very Small Screens ($N < 15$) With Many Covariates

Regressing $D$ onto $p = 8$ control covariates in-sample on $N = 12$ samples overfits noise and understates standard errors by $(N - p - 1) / N$. Restrict control variates to 1 or 2 high-correlation pre-treatment scalars (such as baseline score or input token count) and cross-fit $\hat{\beta}$ across disjoint halves as shown in `paired_cross_fitted_cv`.

### Computing Speedups via Arithmetic Mean of Ratios Instead of Geometric Mean

Averaging normalized speedup ratios $\frac{1}{K}\sum_{k=1}^K (T_{A, k} / T_{B, k})$ across diverse unrelated benchmark tasks is non-symmetric: if $B$ is $2\times$ faster on task 1 ($2.0$) and $2\times$ slower on task 2 ($0.5$), arithmetic mean claims an average speedup of $(2.0 + 0.5)/2 = 1.25\times$ for both $B$-over-$A$ and $A$-over-$B$ simultaneously [4]. Use total conserved rate $\sum W / \sum T$ across one homogeneous workload, and use the geometric mean $\exp\big(\frac{1}{K}\sum_k \ln(T_{A,k}/T_{B,k})\big)$ across incommensurable benchmark suites.

### Breaking CRN Coupling Inside Multi-Threaded Async Load Generators

Setting `random.seed(42)` at the top of an asynchronous HTTP client still dispatches prompts to different thread slots if response times jitter, gradually decoupling prompt alignments only when concurrency saturates. Pre-generate the deterministic list of `(arrival_offset_s, prompt_id, sampling_seed)` tuples upfront before launching either server run.

### Reopening Stratified Importance Sampling for Rare $10^{-4}$ Tail Faults

Standard CRN at $N = 500$ requests rarely samples extreme corner cases occurring at $10^{-4}$ probability (such as 128K-context KV wrap-around). When certifying tail stability, supplement natural traffic replay with a dedicated stratified boundary bucket oversampling maximum-context and burst-concurrency arrivals, weighting back by known stratum shares $w_s$ if estimating population means.

## Related Work

Fleming and Wallace [4] proved geometric-mean invariance for normalized benchmark ratios, Owen [1] unified Monte Carlo variance reduction (`CRN`, antithetic variates, control variates, stratification), Deng et al. [2] popularized `CUPED` pre-experiment control variates in online A/B testing, and Dean and Barroso [3] analyzed P99 tail latency engineering.

Within the general knowledge package, feed variance-reduced paired differences directly into [anytime-valid-sequential-screening-and-proxy-calibration](../research-and-learning/anytime-valid-sequential-screening-and-proxy-calibration.md) for fast early rejection, bootstrap paired medians in [conditional-priors-and-falsification-probes](../research-and-learning/conditional-priors-and-falsification-probes.md), and attribute P99 critical-path bottlenecks via [roofline-and-amdahl-bottleneck-decomposition](../research-and-learning/roofline-and-amdahl-bottleneck-decomposition.md).

## References

- [1] Art B. Owen, "Monte Carlo Theory, Methods and Examples," Stanford University (2013), Chapter 8 Variance Reduction: Common Random Numbers and Chapter 9 Control Variates. [artowen.su.domains/mc](https://artowen.su.domains/mc/)
- [2] Alex Deng, Ya Xu, Ron Kohavi, and Toby Walker, "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data," Proceedings of ACM WSDM, pp. 123-132 (2013). [DOI: 10.1145/2433396.2433413](https://doi.org/10.1145/2433396.2433413)
- [3] Jeffrey Dean and Luiz André Barroso, "The Tail at Scale," Communications of the ACM, Vol. 56, No. 2, pp. 74-80 (2013). [DOI: 10.1145/2408776.2408794](https://doi.org/10.1145/2408776.2408794)
- [4] Philip J. Fleming and John J. Wallace, "How Not to Lie with Statistics: The Correct Way to Summarize Benchmark Results," Communications of the ACM, Vol. 29, No. 3, pp. 218-221 (1986). [DOI: 10.1145/5666.5673](https://doi.org/10.1145/5666.5673)
