<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Fit Preprocessing Inside Entity-Grouped and Time-Purged Splits to Eliminate Validation Leakage

Fitting scalers, imputers, target encoders, or feature selectors on the full dataset before splitting leaks validation labels and test distributions into training, manufacturing high validation accuracy even on pure random noise. Partitioning data first by causal entity groups or purged temporal horizons and fitting every learned transform strictly inside each training fold aligns offline validation scores with real out-of-sample deployment.

## Motivation

Data leakage is the single most common cause of irreproducible machine learning and quantitative modeling results. Kapoor and Narayanan [1] surveyed hundreds of published applied ML papers across 17 scientific fields and documented widespread validation inflation caused by running feature selection, oversampling, normalization, or temporal windowing across the combined dataset before train-test splitting [4].

Leakage rarely announces itself through runtime exceptions. Instead, it rewards the leakiest feature pipeline with the highest cross-validation score, steering model selection toward brittle artifacts that collapse the day live production traffic arrives. Four mechanisms account for the vast majority of silent split contamination:

1. Global preprocessing before splitting: selecting the top-$k$ correlated features or fitting target statistics across all $N$ rows lets test labels vote on which predictors enter the model.
2. Row-wise random K-fold on grouped entities: splitting repeated measurements from the same patient, user, repository, or prompt template randomly across train and validation turns generalization testing into near-duplicate entity memorization.
3. Overlapping rolling windows in time series: evaluating row $t$ in validation when row $t + 1$ sits in training whose label spans horizon $[t + 1, t + h]$ shares realized future shocks across both sides of the split.
4. Blind-holdout visibility and per-item trace exposure: even after disjoint splitting, placing unseen holdout source inputs, ground-truth labels, or per-item error traces into directories readable by iterative human or agent solvers lets optimization inspect failing holdout cases and bake instance-specific branches into candidate code.

## Applicability

Enforce split-first, fold-encapsulated pipelines across every supervised learning, ranking, anomaly-detection, financial/telemetry forecasting, and benchmark construction workflow:

```text
Raw records (X, y, entity_id, timestamp)
  --> 1. Outer split by entity group & purged/embargoed time horizon
         (freeze blind holdout splits outside solver-readable shared/ and artifacts/)
  --> 2. Fit transforms (scaler, selector, encoder) ONLY on X_train, y_train
  --> 3. Apply frozen transforms to X_val (dev errors readable) & X_holdout
         (per-item holdout traces to private eval storage; aggregate score only to solver)
```

Use entity-disjoint `GroupKFold` whenever multiple rows share an underlying generator such as user, document, circuit-family, or prompt identifiers. Use forward-chaining or purged and embargoed temporal splits whenever targets depend on future horizons or features exhibit serial autocorrelation. Standard i.i.d. stratified K-fold is valid only when rows represent genuinely independent draws with zero shared entities and zero temporal horizon overlap. Separate development diagnostics from blind holdout checks cleanly: allow full per-item error inspection on development folds, while keeping unseen holdout source items, labels, and per-item traces in evaluator- and reviewer-private storage so iterative solvers see only aggregate holdout scores.

## Principles and Analysis

### High-Dimensional Feature-Selection Leakage on Pure White Noise

Suppose $X \in \mathbb{R}^{N \times p}$ and binary labels $y \in \{-1, +1\}^N$ are drawn completely independently at random ($X_{i,j} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$, $\mathbb{P}(y_i = +1) = \frac{1}{2}$), so the true out-of-sample accuracy of every classifier is identically $0.50$. For each feature $j \in \{1, \dots, p\}$, its empirical correlation $r_j = \frac{1}{\sqrt{N}} \sum_{i=1}^N X_{i,j} y_i$ across the full dataset is approximately $\mathcal{N}(0, 1)$.

When $p \gg N$ (for example $N = 120$ samples and $p = 3,000$ candidate features) and an engineer selects the top $k = 25$ features maximizing $|r_j|$ prior to running 5-fold cross-validation, extreme-value statistics guarantee that the selected features have empirical correlations of magnitude:

$$
\mathbb{E}\left[\max_{1 \le j \le p} |r_j|\right] \approx \sqrt{2 \ln(2 p)}
$$

Because validation rows $i \in \mathcal{I}_{\text{val}}$ contributed directly to $r_j$, predicting $\hat{y}_i = \mathrm{sign}\big(\sum_{j \in \mathcal{S}_k} r_j X_{i,j}\big)$ on a validation fold evaluated downstream of global selection yields expected apparent signal proportional to $\frac{k}{\sqrt{N}} \sqrt{2 \ln(2p)}$, pushing cross-validated accuracy past $0.85$ on 100% pure noise [2]. Fitting feature selection strictly on $\mathcal{I}_{\text{train}}$ makes $r_j^{(\text{train})}$ independent of $\{(X_i, y_i)\}_{i \in \mathcal{I}_{\text{val}}}$, collapsing validation accuracy immediately back to its honest $0.50$ expectation.

### Group Disjointness and Temporal Purging Plus Embargo

Formalize leak-free index partitioning on dataset $\mathcal{D} = \{(x_i, y_i, g_i, t_i, e_i)\}_{i=1}^N$, where $g_i$ denotes the generating entity group, $t_i$ denotes feature observation time, and $e_i \ge t_i$ denotes the latest future timestamp read while computing label $y_i$ [3]:

| Split Constraint | Mathematical Disjointness Condition Between $\mathcal{I}_{\text{train}}$ and $\mathcal{I}_{\text{val}}$ | Eliminated Leakage Mechanism |
| --- | --- | --- |
| Entity group isolation | $\{g_i : i \in \mathcal{I}_{\text{train}}\} \cap \{g_j : j \in \mathcal{I}_{\text{val}}\} = \emptyset$ | Entity memorization across repeated observations |
| Horizon label purging | $\forall i \in \mathcal{I}_{\text{train}}, \forall j \in \mathcal{I}_{\text{val}}: [t_i, e_i] \cap [t_j, e_j] = \emptyset$ | Shared realized future outcome overlap |
| Post-validation embargo | $\forall i \in \mathcal{I}_{\text{train}} \text{ after val block}: t_i > \max_{j \in \mathcal{I}_{\text{val}}} e_j + \Delta_{\text{emb}}$ | Autocorrelated feature carry-over right after test window |

Inside every fold $(\mathcal{I}_{\text{train}}, \mathcal{I}_{\text{val}})$, encapsulate preprocessing parameter estimation $\hat{\theta}_{\text{prep}} = \mathrm{fit}(X_{\mathcal{I}_{\text{train}}}, y_{\mathcal{I}_{\text{train}}})$ and model fitting $\hat{f} = \mathrm{train}(\mathrm{transform}(X_{\mathcal{I}_{\text{train}}}; \hat{\theta}_{\text{prep}}), y_{\mathcal{I}_{\text{train}}})$ behind one immutable `FoldPipeline` contract so validation features $X_{\mathcal{I}_{\text{val}}}$ enter solely through frozen $\mathrm{transform}(X_{\mathcal{I}_{\text{val}}}; \hat{\theta}_{\text{prep}})$.

## Method and Implementation

The companion directory packages the entity-grouped, horizon-purged splitter and fold-encapsulated preprocessor in [purged_group_cv.py](./leakage-free-split-first-validation-pipelines/purged_group_cv.py) alongside its white-noise leakage falsification probe in [verify_probe.py](./leakage-free-split-first-validation-pipelines/verify_probe.py). The core splitter below removes training rows that share a validation entity group, overlap the validation label horizon $[t_i, e_i]$, or fall inside the post-validation embargo window [3]:

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SplitIndices:
    """Disjoint train and validation row indices for one leak-free fold."""

    train_indices: np.ndarray
    val_indices: np.ndarray


def purged_embargoed_group_splits(
    groups: np.ndarray,
    t_start: np.ndarray,
    t_end: np.ndarray,
    *,
    num_folds: int = 5,
    embargo_duration: float = 0.0,
) -> list[SplitIndices]:
    """Partition temporal blocks while purging shared entities, horizon overlaps, and embargo rows."""
    order = np.argsort(t_start, kind="stable")
    splits: list[SplitIndices] = []
    for val_idx in np.array_split(order, num_folds):
        if len(val_idx) == 0:
            continue
        val_groups = set(groups[val_idx].tolist())
        v_min, v_max = float(np.min(t_start[val_idx])), float(np.max(t_end[val_idx]))
        val_mask = np.zeros(len(groups), dtype=bool)
        val_mask[val_idx] = True
        cand = order[~val_mask[order]]
        group_ok = np.array([groups[i] not in val_groups for i in cand], dtype=bool)
        overlap = (t_start[cand] <= v_max) & (t_end[cand] >= v_min)
        embargo = (t_start[cand] > v_max) & (t_start[cand] <= v_max + max(0.0, embargo_duration))
        train_idx = cand[group_ok & (~overlap) & (~embargo)]
        if len(train_idx) > 0:
            splits.append(SplitIndices(train_indices=train_idx, val_indices=val_idx))
    return splits
```

Run the standalone falsification probe to see pre-split feature selection fabricate $>0.85$ accuracy on $120 \times 3000$ pure Gaussian white noise while fold-isolated evaluation recovers $\approx 0.50$:

```bash
python3 knowledge/general/validation-and-modeling/leakage-free-split-first-validation-pipelines/verify_probe.py
```

## Experimental Setup

Hastie, Tibshirani, and Friedman [2] established the canonical high-dimensional white-noise feature-selection counterexample reproduced in our probe ($120 \times 3000$ Gaussian noise yielding $>0.85$ apparent CV accuracy under global pre-selection versus $\approx 0.50$ under fold-encapsulated selection). Kaufman et al. [4], Marcos López de Prado [3], and Kapoor and Narayanan [1] audited split and horizon leakage across tabular, temporal, and scientific ML benchmarks.

### Baseline Credibility and Conditional Premises

Even a strictly fold-isolated cross-validation loop leaks over time through adaptive analyst overfitting [5]: if an automated loop evaluates 500 hyperparameter and feature variants against the same 5-fold validation split and promotes the maximum, extreme-value selection inflates the winning score by $O(\sigma \sqrt{2 \ln M / N_{\text{val}}})$. Maintain a separate untouched lockbox holdout set evaluated solely at major milestone promotions rather than on every inner search iteration.

## Results and Boundaries

Moving feature transformations inside entity-disjoint and horizon-purged folds eliminates phantom offline gains:

| Validation Mistake | Apparent Offline Score on Null / Autocorrelated Data | True Out-of-Sample Deployment Score | Exact Structural Fix |
| --- | --- | --- | --- |
| Pre-split top-25 selection ($N=120, p=3000$) | 0.88 to 0.94 accuracy | 0.500 (coin flip) | Fit `FoldPreprocessor` strictly inside `train_indices` |
| Row-wise random K-fold on 4-row entity clusters | 0.91+ entity-memorized AUC | Drops 0.15 to 0.30 AUC on unseen entities | Partition by `entity_id` groups |
| 5-day rolling return labels without horizon purge | Sharpe > 3.0 from shared 4-day overlap | Collapses near 0 live | Purge overlapping $[t_i, e_i]$ intervals + embargo |
| Exposing blind holdout inputs or per-item traces in solver-readable folders | Holdout jumps via case-specific patches | Fails on fresh unseen test batches | Keep holdout splits and per-item traces in private eval storage; report aggregate scores only |

### Crossover When Purging Shrinks Small Time-Series Training Windows

On short time series where label horizon $h$ spans a large fraction of total history $T$ (for example $h = 60$ days on a $T = 250$-day series), symmetric two-sided purging around an interior validation block discards up to $2 h = 120$ days of training rows. In that short-history regime, replace symmetric K-fold purging with strictly causal expanding-window walk-forward validation (`train = [0, t_cut - h)`, `val = [t_cut, t_cut + w)`), which wastes only one one-sided $h$-step purge buffer per split.

## Pitfalls and Troubleshooting

### Fitting Scalers, `PCA`, or Feature Vocabularies Before Splitting

Even unsupervised transforms leak distribution shifts, rare test-only token presence, and tail outlier variance into training weights, particularly in anomaly detection, domain shift, or financial volatility scaling where a future crash spike in `X_val` rescales early training rows downward. Fit every unsupervised and supervised estimator exclusively inside `train_indices`.

### Near-Duplicate Content Passing Naive Primary-Key Group Checks

Deduplicating by database `row_id` fails when augmented prompts, forked code files, or cropped images from the same scene carry distinct primary keys. Cluster inputs by MinHash/SimHash or canonical template IDs first and pass the cluster ID as `groups`.

### Tuning Early-Stopping Epoch Count Against the Final Test Split

Stopping gradient boosting or neural training at the epoch minimizing test loss uses the test split as a learned hyperparameter (one continuous degree of freedom that overfits small test sets). Carve an inner validation split out of `train_indices` for early stopping and evaluate the frozen checkpoint once on `val_indices`.

### Exposing Blind Holdout Inputs or Per-Item Error Traces in Shared Artifact Directories

Mathematical disjointness alone fails when the evaluation harness writes zero-overlap holdout prompts, ground-truth labels, or per-item holdout failure traces into directories that iterative solvers read during error analysis (`shared/` or per-node `artifacts/`). Once failing holdout items are readable, automated or human optimizers quickly inspect individual test examples and add narrow special-case heuristics that inflate the locked holdout score without improving generalization [5]. Store frozen unseen holdout splits in a dedicated private evaluation path (or external read-only host path) sealed by hash verification, write per-item blind holdout traces exclusively to evaluator- and reviewer-private storage (`$FRSI_PRIVATE_EVAL_DIR`), and emit only aggregate holdout scores into solver-visible `artifacts/` and summary reports.

### Reopening Transductive Semi-Supervised Adaptation Only Under Fixed Batch Contracts

The only legitimate exception to strict `X_val` isolation occurs in closed-world transductive tasks where unlabeled target inputs are guaranteed by physical contract to arrive together as one batch prior to offline batch inference. Even then, verify gains on a separate held-out batch of unseen groups.

## Related Work

Kaufman et al. [4] categorized target and illegitimate-feature leakage in data mining, Dwork et al. [5] proved adaptive holdout reuse bounds via differential privacy, López de Prado [3] formalized purged and embargoed cross-validation for overlapping horizons, and Kapoor and Narayanan [1] cataloged split-first checklists across scientific ML workflows.

Within the general knowledge package, run a white-noise synthetic null probe as part of [conditional-priors-and-falsification-probes](../research-and-learning/conditional-priors-and-falsification-probes.md), evaluate out-of-fold probabilistic outputs using [proper-scoring-rules-and-post-hoc-calibration](../validation-and-modeling/proper-scoring-rules-and-post-hoc-calibration.md), and compare models across folds with [paired-variance-reduction-and-tail-sensitive-metrics](../validation-and-modeling/paired-variance-reduction-and-tail-sensitive-metrics.md).

## References

- [1] Sayash Kapoor and Arvind Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," Patterns, Vol. 4, No. 9, 100804 (2023). [arXiv:2207.07048](https://arxiv.org/abs/2207.07048); [DOI: 10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804)
- [2] Trevor Hastie, Robert Tibshirani, and Jerome Friedman, "The Elements of Statistical Learning," 2nd ed., Springer (2009), Section 7.10.2 The Wrong and Right Way to Do Cross-Validation. [hastie.su.domains/ElemStatLearn](https://hastie.su.domains/ElemStatLearn/)
- [3] Marcos López de Prado, "Advances in Financial Machine Learning," Wiley (2018), Chapter 7 Cross-Validation in Finance: Purging and Embargo. [DOI: 10.1002/9781119482109](https://doi.org/10.1002/9781119482109)
- [4] Shachar Kaufman, Saharon Rosset, Claudia Perlich, and Ori Stitelman, "Leakage in Data Mining: Formulation, Detection, and Avoidance," ACM Transactions on Knowledge Discovery from Data, Vol. 6, No. 4, Article 15 (2012). [DOI: 10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579)
- [5] Cynthia Dwork, Vitaly Feldman, Moritz Hardt, Toniann Pitassi, Omer Reingold, and Aaron Roth, "The reusable holdout: Preserving validity in adaptive data analysis," Science, Vol. 349, No. 6248, pp. 636-638 (2015). [DOI: 10.1126/science.aaa9375](https://doi.org/10.1126/science.aaa9375)
