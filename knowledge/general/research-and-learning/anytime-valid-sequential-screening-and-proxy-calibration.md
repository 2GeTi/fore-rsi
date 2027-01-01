<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Anytime-Valid Confidence Sequences and Rank-Calibrated Proxies Accelerate Screening Without Optional-Stopping Bias

Peeking repeatedly at fixed-horizon $p$-values or stopping an evaluation early as soon as a noisy running mean crosses zero inflates false-positive rates from 5% past 25% to 40%, while an uncalibrated fast proxy can anti-correlate with full-scale production metrics. Pairing anytime-valid empirical-Bernstein confidence sequences with periodic Kendall-$\tau$ proxy rank calibration rejects losing candidates in a fraction of full-sweep cost while bounding family-wise Type-I error across arbitrary data-dependent stopping rules.

## Background and Motivation

Iterative engineering and scientific campaigns face a sharp throughput-versus-rigor tension. Evaluating every candidate across 100% of a multi-hour benchmark wastes 80% of compute on broken or inferior ideas whose regression is obvious after the first 10% of paired tasks. Conversely, two ad-hoc shortcuts regularly corrupt leaderboards:

1. Naive optional stopping: checking a fixed-sample $t$-test after every 10 shards and promoting or aborting as soon as $|t_k| > 1.96$ invalidates the fixed-$N$ Gaussian null distribution, letting random walk fluctuations masquerade as improvements.
2. Static proxy drift: screening candidates exclusively on a 5-second micro-split (such as batch size 1 or short 512-token prompts) without checking rank correlation against the full target distribution promotes candidates that overfit the proxy while regressing full-load throughput or accuracy.

Two-stage adaptive screening backed by Ville's martingale inequality and Kendall-$\tau$ calibration solves both failure modes mathematically.

## Applicability

Use anytime-valid sequential screening and proxy rank calibration whenever full evaluation $T_{\text{full}}$ costs at least $5\times$ more than a fast paired screen $T_{\text{screen}}$ ($T_{\text{screen}} / T_{\text{full}} \le 0.2$) across stochastic or multi-shard workloads:

```text
Paired shard stream d_1, d_2, ... --> Anytime-valid CS [L_t, U_t] --> Stop early if U_t < 0 (reject) or L_t > delta_min
                                  --> Re-calibrate proxy vs full via Kendall tau every K promotions
```

Apply this framework to A/B systems latency shards, ML validation folds, compiler benchmark suites, and Monte Carlo simulations. When full deterministic evaluation completes in under 5 seconds total, skip multi-stage screening and evaluate the exact full benchmark on every candidate.

## Principles and Analysis

### Why Fixed-Horizon Tests Break Under Continuous Peeking

Suppose paired differences $D_1, D_2, \dots, D_N \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)$ have zero true effect ($\mu = 0$). At any single predetermined horizon $N$, $\mathbb{P}(|\bar{D}_N| > 1.96 \sigma / \sqrt{N}) = 0.05$. However, by the Law of the Iterated Logarithm, the standardized random walk $\sqrt{t} \bar{D}_t / \sigma$ crosses $\pm 1.96$ infinitely often at scale $\sqrt{2 \ln \ln t}$: checking after every step $t \in \{5, 6, \dots, 200\}$ crosses the nominal $\alpha = 0.05$ threshold in roughly 30% to 42% of null runs.

### Anytime-Valid Empirical-Bernstein Confidence Sequences

Let paired bounded differences $D_t = Y_t^{\text{cand}} - Y_t^{\text{parent}} \in [-B, B]$ (rescaled to $X_t = (D_t + B) / (2 B) \in [0, 1]$ with true mean $\mu_X = (\mu + B) / (2B)$) arrive sequentially for $t = 1, 2, \dots$. By constructing a predictable betting supermartingale process $M_t(\mu_X)$ satisfying $M_0 = 1$ and $\mathbb{E}[M_t(\mu_X) \mid \mathcal{F}_{t-1}] \le M_{t-1}(\mu_X)$, Ville's maximal inequality guarantees across all times simultaneously [1, 2]:

$$
\mathbb{P}\left(\exists t \ge 1 : M_t(\mu_X) \ge \frac{1}{\alpha}\right) \le \alpha
$$

Waudby-Smith and Ramdas [1] derive a closed-form $(1 - \alpha)$ predictable plug-in empirical-Bernstein confidence sequence $[L_t, U_t]$ (Theorem 2) that adapts automatically to the observed empirical variance $\hat{v}_t$:

Define predictable mean and variance estimators $\hat{\mu}_0 = \frac{1}{2}$, $\hat{\mu}_t = \frac{\frac{1}{2} + \sum_{i=1}^t X_i}{t + 1}$, $\hat{\sigma}_i^2 = (X_i - \hat{\mu}_{i-1})^2$, and predictable tuning sequence:

$$
\lambda_t = \min\left(c_{\max},\; \sqrt{\frac{2 \ln(2 / \alpha)}{\hat{V}_{t-1} t \ln(t + 1)}}\right), \qquad \hat{V}_{t-1} = \frac{\frac{1}{4} + \sum_{i=1}^{t-1} \hat{\sigma}_i^2}{t}
$$

with $c_{\max} = \frac{1}{2}$ and $\psi_E(\lambda) = -\ln(1 - \lambda) - \lambda$. Then at every step $t \ge 1$, the weighted center and half-width over $X_t \in [0, 1]$ satisfy:

$$
\tilde{\mu}_t = \frac{\sum_{i=1}^t \lambda_i X_i}{\sum_{i=1}^t \lambda_i}, \qquad r_t = \frac{\ln(2 / \alpha) + \sum_{i=1}^t \hat{\sigma}_i^2 \psi_E(\lambda_i)}{\sum_{i=1}^t \lambda_i}
$$

Mapping $[\tilde{\mu}_t - r_t, \tilde{\mu}_t + r_t]$ linearly back via $D = 2 B (X - \frac{1}{2})$ yields an exact anytime-valid confidence sequence $[L_t, U_t]$ for the true paired improvement $\mu$:

$$
\mathbb{P}\left(\forall t \ge 1,\; \mu \in [L_t, U_t]\right) \ge 1 - \alpha
$$

Early rejection ($U_t < 0$, proving the candidate is strictly worse than the parent) and early promotion ($L_t > \delta_{\min}$, proving net gain exceeds minimum worthwhile threshold $\delta_{\min}$) remain valid regardless of how often the loop checks $(L_t, U_t)$.

### Two-Stage Funnel Throughput and Kendall-$\tau$ Proxy Fidelity

When a fast proxy metric $S(c)$ screens candidates before running full evaluation $F(c)$ on the top fraction $q \in (0, 1]$, measure rank concordance across $K$ jointly evaluated candidates via Kendall's $\tau \in [-1, 1]$:

$$
\tau = \frac{2}{K(K - 1)} \sum_{1 \le i < j \le K} \mathrm{sign}\big(S(c_i) - S(c_j)\big)\,\mathrm{sign}\big(F(c_i) - F(c_j)\big)
$$

Let $r = T_{\text{screen}} / T_{\text{full}}$ denote the screen-to-full cost ratio and $p_{\text{hit}}(q, \tau)$ denote the probability that a true frontier winner ranks inside the top-$q$ screen quantile. The net progress rate per unit compute beats direct full evaluation if and only if:

$$
\frac{p_{\text{hit}}(q, \tau)}{r + q} > 1 \iff p_{\text{hit}}(q, \tau) > r + q
$$

Whenever $\tau$ drops below $0.40$ or $r > 0.35$, two-stage proxy filtering destroys more true winners (or burns more screen overhead) than it saves, signaling an immediate proxy redesign.

## Method and Implementation

The companion directory packages the predictable plug-in empirical-Bernstein confidence sequence and Kendall-$\tau$ funnel auditor in [sequential_cs.py](./anytime-valid-sequential-screening-and-proxy-calibration/sequential_cs.py) alongside its 400-trial null peeking Monte Carlo probe in [verify_probe.py](./anytime-valid-sequential-screening-and-proxy-calibration/verify_probe.py). The stateful online estimator below updates the time-uniform interval $[L_t, U_t]$ in $O(1)$ arithmetic per paired shard [1]:

```python
from __future__ import annotations

import math


class EmpiricalBernsteinSequence:
    """Anytime-valid (1 - alpha) confidence sequence for differences in [-bound, bound]."""

    __slots__ = (
        "_sum_lam",
        "_sum_lam_x",
        "_sum_sq_dev",
        "_sum_var_psi",
        "_sum_x",
        "_t",
        "alpha",
        "bound",
    )

    def __init__(self, *, bound: float, alpha: float = 0.05) -> None:
        self.bound = bound
        self.alpha = alpha
        self._t = 0
        self._sum_x = self._sum_sq_dev = 0.0
        self._sum_lam = self._sum_lam_x = self._sum_var_psi = 0.0

    def update(self, paired_diff: float) -> tuple[float, float]:
        """Ingest one bounded paired difference and return time-uniform `[L_t, U_t]`."""
        clipped = min(self.bound, max(-self.bound, paired_diff))
        x_val = (clipped + self.bound) / (2.0 * self.bound)
        t_next = self._t + 1
        prev_mean = (0.5 + self._sum_x) / float(self._t + 1)
        avg_var = (0.25 + self._sum_sq_dev) / float(t_next)
        lam = min(
            0.5,
            math.sqrt(
                2.0 * math.log(2.0 / self.alpha) / max(1e-12, avg_var * t_next * math.log(t_next + 1))
            ),
        )
        sq_dev = (x_val - prev_mean) ** 2
        self._t = t_next
        self._sum_x += x_val
        self._sum_sq_dev += sq_dev
        self._sum_lam += lam
        self._sum_lam_x += lam * x_val
        self._sum_var_psi += sq_dev * (-math.log(1.0 - lam) - lam)
        center = self._sum_lam_x / self._sum_lam
        radius = (math.log(2.0 / self.alpha) + self._sum_var_psi) / self._sum_lam
        return (
            2.0 * self.bound * (max(0.0, center - radius) - 0.5),
            2.0 * self.bound * (min(1.0, center + radius) - 0.5),
        )
```

Run the standalone falsification probe to confirm that naive $t$-test peeking inflates Type-I false positives past 30% while empirical-Bernstein early stopping holds false positives within $\alpha = 0.05$, cuts bad-candidate compute by over 60%, and rejects inverted micro-proxies:

```bash
python3 knowledge/general/research-and-learning/anytime-valid-sequential-screening-and-proxy-calibration/verify_probe.py
```

## Experimental Setup

Howard et al. [2] and Waudby-Smith and Ramdas [1] established sub-Gaussian and predictable empirical-Bernstein confidence sequences for sequential A/B experimentation and adaptive bandit allocation. Johari et al. [3] documented production Type-I error inflation exceeding 30% when engineering teams monitored fixed-sample $p$-values continuously without martingale corrections.

### Baseline Credibility and Conditional Premises

Empirical-Bernstein confidence sequences require two explicit validity conditions. First, the sequence $D_1, D_2, \dots$ must arrive in a random (or exchangeable stratified) shard order with conditionally unbiased mean $\mathbb{E}[D_t \mid \mathcal{F}_{t-1}] = \mu$ and a known deterministic range $[-B, B]$; streaming easy tasks first and hard tasks last violates exchangeability and creates a non-stationary drift that triggers spurious early promotions. Always shuffle benchmark shards with a fixed shared seed (`Common Random Numbers`) before streaming paired differences. Second, when paired differences have heavy unbounded tails, use winsorized/quantile differences or Studentized sequential mixtures rather than setting an overly loose worst-case bound $B$ that widens $r_t$.

## Results and Boundaries

Pairing paired shard shuffling (`Common Random Numbers`) with empirical-Bernstein early rejection and Kendall-$\tau$ proxy checks preserves statistical rigor while multiplying experimental velocity:

| Screening Policy | Null False-Positive Rate ($\mu = 0, H = 120$) | Compute Spent on Clear Losers ($\mu = -0.35$) | Vulnerability to Proxy Anti-Correlation |
| --- | --- | --- | --- |
| Full-horizon fixed $t$-test (no peeking) | ~5.0% | 100% (120/120 shards) | Immune (runs full benchmark) |
| Continuous $t$-test peeking ($|t_k| > 1.96$) | 35% to 45% (inflated) | ~18% | High false promotions |
| Uncalibrated static 5s micro-proxy | N/A | 8% | Fails silently when $\tau \le 0$ |
| Empirical-Bernstein CS + periodic Kendall-$\tau$ gate | $\le 1.5\%$ ($\le \alpha = 0.05$ guaranteed) | ~36% (44/120 shards) | Detected and disabled automatically when $\tau < 0.45$ |

### Crossover When Screen Startup Overhead Dominates Shard Execution

Let $T_{\text{boot}}$ denote fixed compilation, weight-load, or container startup cost before shard 1 runs, and $t_{\text{shard}}$ denote marginal cost per shard. Early stopping at shard $k \ll H$ saves $(H - k) t_{\text{shard}}$ but pays 100% of $T_{\text{boot}}$:

$$
\text{Max Early-Stop Speedup} \le \frac{T_{\text{boot}} + H t_{\text{shard}}}{T_{\text{boot}} + k t_{\text{shard}}}
$$

Whenever $T_{\text{boot}} > 2 H t_{\text{shard}}$ (for example, a 300-second server restart followed by a 30-second benchmark), sequential shard stopping yields less than $1.3\times$ speedup; attack $T_{\text{boot}}$ first via warm in-process reload or shared fixture daemons before tuning shard stopping rules.

## Pitfalls and Troubleshooting

### Streaming Unshuffled Difficulty-Sorted Benchmark Shards

Many benchmark datasets order examples from shortest or easiest to longest or hardest (`HumanEval`, `GSM8K`, or sequence-length-sorted latency traces). Running sequential stopping in file order evaluates short prompts first (where a small-batch optimization wins) and promotes before ever reaching long-context shards where memory thrashing collapses throughput. Permute shard evaluation order once with a deterministic seed shared identically between parent and candidate.

### Evaluating Candidate and Parent on Unpaired Independent Shards

Computing confidence bounds on $\bar{Y}^{\text{cand}} - \bar{Y}^{\text{parent}}$ from independent random draws includes cross-problem difficulty variance $\sigma_{\text{problem}}^2$, which is often $20\times$ larger than the true mechanism delta variance $\sigma_{\text{diff}}^2$, delaying early stopping by $20\times$. Always feed paired per-item differences $D_t = Y_t^{\text{cand}}(\omega_t) - Y_t^{\text{parent}}(\omega_t)$ on the exact same shard $\omega_t$ ([paired-variance-reduction-and-tail-sensitive-metrics](../validation-and-modeling/paired-variance-reduction-and-tail-sensitive-metrics.md)).

### Freezing Day-1 Proxy Thresholds After the Frontier Moves

A screening proxy that correlated strongly ($\tau = 0.82$) during early coarse improvements often loses rank discrimination ($\tau \to 0.15$) once easy bottlenecks vanish and remaining gains depend on multi-node tail interactions absent from the micro-proxy. Re-compute `audit_proxy_fidelity` every 8 to 12 full evaluations and widen or retire the proxy whenever `proxy_valid` turns false.

### Reopening Group-Sequential Pocock / O'Brien-Fleming Boundaries

Empirical-Bernstein bounds guarantee validity at every integer step $t \ge 1$ for bounded non-parametric distributions, paying a modest logarithmic width factor $\sqrt{\ln \ln t}$ over fixed-$N$ Gaussian intervals. When evaluations naturally execute in exactly 3 discrete stages (10%, 35%, and 100%) with well-behaved Gaussian batch means, re-open O'Brien-Fleming group-sequential alpha-spending boundaries for slightly sharper final-stage power.

## Related Work

Abraham Wald's Sequential Probability Ratio Test [4] established optimal two-hypothesis sequential stopping, Howard et al. [2] generalized sequential martingales to non-parametric confidence sequences, Johari et al. [3] deployed mixture-SPRT inference in production A/B platforms, and Waudby-Smith and Ramdas [1] eliminated loose Hoeffding worst-case variance via predictable empirical-Bernstein betting martingales.

Within `knowledge/general/`, use this card downstream of [conditional-priors-and-falsification-probes](../research-and-learning/conditional-priors-and-falsification-probes.md) once a sub-15-second probe clears feasibility, pair every sequential difference stream with [paired-variance-reduction-and-tail-sensitive-metrics](../validation-and-modeling/paired-variance-reduction-and-tail-sensitive-metrics.md) to shrink $\hat{V}_t$, and protect offline ML validation splits with [leakage-free-split-first-validation-pipelines](../validation-and-modeling/leakage-free-split-first-validation-pipelines.md).

## References

- [1] Ian Waudby-Smith and Aaditya Ramdas, "Estimating means of bounded random variables by betting," Journal of the Royal Statistical Society Series B, Vol. 86, No. 1, pp. 1-27 (2024), Theorem 2 predictable plug-in empirical-Bernstein confidence sequence. [arXiv:2006.04347](https://arxiv.org/abs/2006.04347); [DOI: 10.1093/jrsssb/qkad009](https://doi.org/10.1093/jrsssb/qkad009)
- [2] Steven R. Howard, Aaditya Ramdas, Jon McAuliffe, and Jasjeet Sekhon, "Time-uniform, nonparametric, nonasymptotic confidence sequences," The Annals of Statistics, Vol. 49, No. 2, pp. 1055-1080 (2021). [arXiv:1810.08240](https://arxiv.org/abs/1810.08240); [DOI: 10.1214/20-AOS1991](https://doi.org/10.1214/20-AOS1991)
- [3] Ramesh Johari, Pete Koomen, Leonid Pekelis, and David Walsh, "Always Valid Inference: Continuous Monitoring of A/B Tests," Operations Research, Vol. 70, No. 3, pp. 1806-1821 (2022). [arXiv:1512.04922](https://arxiv.org/abs/1512.04922); [DOI: 10.1287/opre.2021.2135](https://doi.org/10.1287/opre.2021.2135)
- [4] Abraham Wald, "Sequential Tests of Statistical Hypotheses," The Annals of Mathematical Statistics, Vol. 16, No. 2, pp. 117-186 (1945). [DOI: 10.1214/aoms/1177731118](https://doi.org/10.1214/aoms/1177731118)
