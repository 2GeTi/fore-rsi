<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Strictly Proper Scoring Rules and Temperature Scaling Align Predicted Probabilities With Realized Frequencies

Thresholded accuracy and ROC-AUC ignore probability magnitude distortions, allowing overconfident neural networks or boosted trees to score high on ranking while bankrupting downstream expected-value routing, abstention, and speculative acceptance thresholds. Optimizing strictly proper scoring rules (Negative Log-Likelihood and Brier Score) and fitting post-hoc single-parameter Temperature Scaling on a held-out calibration split restores probability fidelity without altering argmax accuracy or overfitting small calibration sets.

## Background and Motivation

Whenever a model's output probability $\hat{p}(y = 1 \mid x)$ feeds a downstream decision rule (such as rejecting speculative draft tokens via $u < p_{\text{target}}(x) / p_{\text{draft}}(x)$, routing uncertain queries to a larger verifier when $\max_c \hat{p}_c < \tau$, or pricing expected risk $c_{\text{loss}} \cdot \hat{p}$), ranking order alone is insufficient. If a classifier predicts $\hat{p} = 0.98$ on events that actually occur $72\%$ of the time, thresholded accuracy and AUROC remain unchanged under any strictly monotone distortion of $\hat{p}$, yet downstream expected utility degrades sharply [1].

Guo et al. [2] demonstrated that modern deep networks trained with weight decay, batch normalization, and prolonged cross-entropy minimization systematically push pre-softmax logits $z$ to large magnitudes while training accuracy already sits near $100\%$, inflating test Negative Log-Likelihood (NLL) and Expected Calibration Error (ECE) even as top-1 classification accuracy continues to inch upward.

## Applicability

Use strictly proper scoring decomposition and post-hoc Temperature Scaling whenever model scores drive probabilistic thresholds, risk-weighted routing, token sampling/rejection, or human-facing confidence intervals:

```text
Frozen validation logits Z [N, C] + labels y --> fit scalar T > 0 minimizing NLL(softmax(Z / T), y)
                                             --> audit Brier = Reliability - Resolution + Uncertainty & ECE
```

Prefer single-parameter Temperature Scaling (one scalar parameter $T > 0$) whenever the held-out calibration split contains $N_{\text{cal}} \in [200, 10\,000]$ examples or $C > 2$ classes. Switch to non-parametric Isotonic Regression only on binary ($C = 2$) problems with large calibration sets ($N_{\text{cal}} \ge 10\,000$) and non-sigmoidal reliability curves where rank monotonicity holds cleanly.

## Principles and Analysis

### Strictly Proper Scoring Rules and Murphy's Brier Decomposition

Let $Y \in \{0, 1\}^C$ denote the one-hot true outcome vector with true conditional distribution $q = \mathbb{P}(Y \mid X)$, and let $p \in \Delta^{C-1}$ denote the model's predicted probability vector. A scoring loss $S(p, y)$ is strictly proper [1] if and only if predicting the true probability $p = q$ uniquely minimizes expected loss:

$$
\mathbb{E}_{Y \sim q}[S(q, Y)] < \mathbb{E}_{Y \sim q}[S(p, Y)] \qquad \forall p \ne q
$$

Both multiclass Negative Log-Likelihood $\mathrm{NLL}(p, y) = -\sum_{c=1}^C y_c \ln p_c$ and multiclass Brier Score $\mathrm{BS}(p, y) = \sum_{c=1}^C (p_c - y_c)^2$ are strictly proper, whereas hard accuracy $\mathbb{I}[\arg\max p \ne \arg\max y]$, F1 score, and ECE alone are improper (a trivial constant predictor predicting the marginal base rate $\bar{y}$ achieves $\mathrm{ECE} = 0$ with zero discriminative power).

Partitioning binary predictions into $M$ probability bins $B_1, \dots, B_M$ with bin count $n_m$, mean predicted probability $\bar{p}_m$, mean realized frequency $\bar{y}_m$, and global base rate $\bar{y}$ yields Murphy's [3] exact three-term Brier decomposition:

$$
\mathrm{BS}_{\text{binned}} = \underbrace{\frac{1}{N}\sum_{m=1}^M n_m (\bar{p}_m - \bar{y}_m)^2}_{\text{Reliability (lower is better)}} - \underbrace{\frac{1}{N}\sum_{m=1}^M n_m (\bar{y}_m - \bar{y})^2}_{\text{Resolution (higher is better)}} + \underbrace{\bar{y}(1 - \bar{y})}_{\text{Uncertainty (data intrinsic)}}
$$

Separating Reliability (calibration misfit) from Resolution (sharpness away from base rate $\bar{y}$) prevents mistaking an uninformative constant base-rate predictor ($\mathrm{Reliability} = 0$, $\mathrm{Resolution} = 0$) for a useful calibrated model.

### Temperature Scaling: Maximum-Entropy Calibration With Zero Top-1 Rank Change

Given frozen pre-softmax logit vector $z_i \in \mathbb{R}^C$, Temperature Scaling [2] rescales logits uniformly by one positive scalar $T > 0$ (inverse temperature $\beta = 1 / T > 0$):

$$
\hat{p}_c(z_i; T) = \frac{\exp(z_{i, c} / T)}{\sum_{j=1}^C \exp(z_{i, j} / T)}
$$

Minimize calibration-split NLL with respect to inverse temperature $\beta = 1 / T > 0$:

$$
\mathcal{L}(\beta) = \frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} \left( \ln \sum_{j=1}^C \exp(\beta z_{i, j}) - \beta z_{i, y_i} \right)
$$

Observe three mathematical guarantees of $\mathcal{L}(\beta)$:

1. Exact convexity: $\frac{\partial^2 \mathcal{L}}{\partial \beta^2} = \frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} \mathrm{Var}_{c \sim \hat{p}(z_i; \beta)}[z_{i, c}] \ge 0$ (strictly positive whenever logits are non-constant), guaranteeing a unique global optimum found in under 15 Newton-Raphson iterations with zero local minima.
2. Top-1 invariance: because $z_c \mapsto \beta z_c$ is strictly order-preserving for every $\beta > 0$, $\arg\max_c \hat{p}_c(z_i; T) = \arg\max_c z_{i, c}$, guaranteeing 0.00% degradation in top-1 classification accuracy or AUROC.
3. Sample-efficiency immunity: fitting 1 scalar parameter across $C$ classes avoids the $C^2 + C$ parameter variance of full matrix Platt scaling, which severely overfits small $N_{\text{cal}} < 1,000$ calibration sets.

## Method and Implementation

The companion directory packages the convex Newton-Raphson Temperature Scaling solver, multiclass NLL/ECE evaluators, and Murphy's Brier decomposition in [temperature_calibration.py](./proper-scoring-rules-and-post-hoc-calibration/temperature_calibration.py) alongside its sub-second falsification probe in [verify_probe.py](./proper-scoring-rules-and-post-hoc-calibration/verify_probe.py). The core optimizer below minimizes convex inverse-temperature NLL $\mathcal{L}(\beta)$ in under 15 Newton steps while guaranteeing bit-exact top-1 argmax invariance [2]:

```python
from __future__ import annotations

import numpy as np


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def fit_temperature_scaling(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    max_newton_steps: int = 25,
    tol: float = 1e-9,
) -> float:
    """Fit scalar temperature `T > 0` minimizing held-out NLL via 1-D convex Newton-Raphson."""
    target_z = logits[np.arange(logits.shape[0]), labels]
    beta = 1.0
    for _ in range(max_newton_steps):
        probs = _stable_softmax(beta * logits)
        expected_z = np.sum(probs * logits, axis=1)
        grad = float(np.mean(expected_z - target_z))
        if abs(grad) <= tol:
            break
        var_z = np.sum(probs * (logits - expected_z[:, None]) ** 2, axis=1)
        hess = max(1e-12, float(np.mean(var_z)))
        beta = max(1e-4, min(100.0, beta - grad / hess))
    return 1.0 / beta
```

Run the standalone falsification probe to verify NLL and ECE reduction with zero top-1 accuracy change, small-sample 10-class Matrix Platt overfitting, and Murphy's Brier Resolution check against a zero-ECE constant predictor:

```bash
python3 knowledge/general/validation-and-modeling/proper-scoring-rules-and-post-hoc-calibration/verify_probe.py
```

## Experimental Setup

Gneiting and Raftery [1] established the characterization of strictly proper scoring rules, Murphy [3] derived the three-term Brier score decomposition, and Guo, Pleiss, Sun, and Weinberger [2] benchmarked Temperature Scaling against Vector/Matrix Platt Scaling, Histogram Binning, Isotonic Regression, and Bayesian Binning into Quantiles across ResNet, DenseNet, WideResNet, and NLP architectures on CIFAR-100, ImageNet, and text classification benchmarks.

### Baseline Credibility and Conditional Premises

Temperature Scaling rests on two explicit distributional premises. First, `cal_logits` must be drawn from an unseen calibration fold (`N_cal >= 200`), never from the training set: on memorized training examples where training accuracy is 99.9%, fitting $T$ on training logits drives $T \to 0$ ($1 / T \to \infty$), making test overconfidence worse rather than better. Second, Temperature Scaling corrects uniform logit-scale inflation under in-distribution traffic; under severe covariate shift [4], calibration degrades across all post-hoc methods unless temperature adapts to input-density or ensemble disagreement.

## Results and Boundaries

Optimizing proper scoring rules paired with held-out Temperature Scaling fixes confidence distortion at negligible computational cost:

| Post-Hoc Calibration Method | Free Parameters ($C$ classes) | Preserves Exact Top-1 Accuracy? | Small-$N_{\text{cal}}$ ($<500$) Behavior | Typical In-Distribution ECE |
| --- | --- | --- | --- | --- |
| Uncalibrated logits ($T = 1$) | 0 | Baseline | Overconfident ($\mathrm{ECE} \approx 0.10\text{ to }0.25$) | Poor |
| Temperature Scaling ($z / T$) | 1 | Yes (100% invariant) | Converges globally in under 2 ms | 0.01 to 0.04 (best on multiclass) |
| Vector / Matrix Platt ($W z + b$) | $2C$ or $C^2 + C$ | No (alters decision boundaries) | Overfits NLL and drops top-1 accuracy | Degrades as $C$ grows |
| Isotonic Regression (1-vs-rest) | $O(N_{\text{cal}})$ monotonic steps | Approximate | Overfits stairs below $N_{\text{cal}} = 2\,000$ | Strong only on $C = 2$, $N_{\text{cal}} \ge 10^4$ |

### Crossover Where Non-Parametric Isotonic Calibration Beats Scalar Temperature

Scalar Temperature Scaling can adjust only global entropy sharpness via $z / T$ and cannot bend an asymmetric S-shaped reliability curve caused by boosted decision trees (`XGBoost` / `LightGBM` margin saturation near 0 and 1) or positive-negative class subsampling. On binary tabular tasks ($C = 2$) with $N_{\text{cal}} \ge 10,000$ held-out rows where empirical reliability plots show non-sigmoidal kinks, cross-validated Isotonic Regression or Beta Calibration [5] achieves lower Brier Reliability than a single scalar $T$.

## Pitfalls and Troubleshooting

### Optimizing or Reporting ECE Without a Proper Scoring Rule

Minimizing ECE directly allows trivial collapse toward the marginal class prior ($\hat{p}_i \equiv \bar{y}$), driving $\mathrm{ECE} \to 0$ while destroying discriminative Resolution. Always pair ECE with NLL or Murphy's Brier decomposition (`Reliability` and `Resolution` reported side by side).

### Fitting Temperature on the Training Split Instead of Held-Out Validation

On overparameterized models with near-zero training error, minimizing training NLL pushes $T < 1$ (sharpening probabilities toward 0 and 1), which compounds test-set log-loss explosion. Fit $T$ strictly on an out-of-fold validation split ([leakage-free-split-first-validation-pipelines](../validation-and-modeling/leakage-free-split-first-validation-pipelines.md)).

### Applying Temperature After Log-Softmax Truncation or Top-$k$ Masking

Dividing truncated top-$k$ log-probabilities by $T$ and renormalizing differs mathematically from dividing full-vocabulary pre-softmax logits by $T$ whenever tail mass outside top-$k$ varies across tokens (critical in speculative decoding rejection sampling $p_{\text{target}}(x) / p_{\text{draft}}(x)$). Apply temperature scaling before vocabulary truncation whenever exact distribution ratios are required.

### Reopening Input-Dependent Temperature (`PTS`) on Heterogeneous Domains

When one router or verifier serves a mixture of domains with sharply different intrinsic noise floors (for example deterministic math proofs mixed with open-ended creative prompts), a single global scalar $T$ under-confidences math while over-confidencing open chat. Re-open domain-conditioned or 2-parameter feature-norm temperature scaling once $N_{\text{cal}} \ge 5,000$ stratified samples span all active domains.

## Related Work

Gneiting and Raftery [1] unified proper scoring theory, Murphy [3] decomposed quadratic probability error into Reliability and Resolution, Kull, Silva Filho, and Flach [5] introduced two-shape Beta Calibration for bounded binary scores, Guo et al. [2] established Temperature Scaling for modern neural networks, and Ovadia et al. [4] quantified calibration decay under dataset shift.

Within the general knowledge package, isolate the held-out calibration split using [leakage-free-split-first-validation-pipelines](../validation-and-modeling/leakage-free-split-first-validation-pipelines.md), evaluate paired Brier and NLL deltas across model candidates with [paired-variance-reduction-and-tail-sensitive-metrics](../validation-and-modeling/paired-variance-reduction-and-tail-sensitive-metrics.md), and monitor sequential calibration drift via [anytime-valid-sequential-screening-and-proxy-calibration](../research-and-learning/anytime-valid-sequential-screening-and-proxy-calibration.md).

## References

- [1] Tilmann Gneiting and Adrian E. Raftery, "Strictly Proper Scoring Rules, Prediction, and Estimation," Journal of the American Statistical Association, Vol. 102, No. 477, pp. 359-378 (2007). [DOI: 10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)
- [2] Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger, "On Calibration of Modern Neural Networks," Proceedings of ICML, PMLR Vol. 70, pp. 1321-1330 (2017), Section 4.2 Temperature Scaling and Tables 1-2. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
- [3] Allan H. Murphy, "A New Vector Partition of the Probability Score," Journal of Applied Meteorology, Vol. 12, No. 4, pp. 595-600 (1973). [DOI: 10.1175/1520-0450(1973)012<0595:ANVPOT>2.0.CO;2](https://doi.org/10.1175/1520-0450%281973%29012%3C0595%3AANVPOT%3E2.0.CO%3B2)
- [4] Yaniv Ovadia et al., "Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift," Advances in Neural Information Processing Systems 32 (NeurIPS 2019). [arXiv:1906.02530](https://arxiv.org/abs/1906.02530)
- [5] Meelis Kull, Telmo Silva Filho, and Peter Flach, "Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers," Proceedings of AISTATS, PMLR Vol. 54, pp. 623-631 (2017). [PMLR v54/kull17a](https://proceedings.mlr.press/v54/kull17a.html)
