# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Leak-free entity-grouped, time-purged cross-validation and fold-isolated preprocessing.

Validation flow:
    (X, y, groups, t_start, t_end) --> purged_embargoed_group_splits (zero entity/horizon overlap)
                                   --> FoldPreprocessor.fit(X_train, y_train) ONLY inside fold
                                   --> transform(X_val) & score out-of-fold accuracy
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "FoldPreprocessor",
    "SplitIndices",
    "ValidationAuditResult",
    "evaluate_leak_free_cv",
    "leaky_global_preselection_cv",
    "purged_embargoed_group_splits",
]


@dataclass(frozen=True, slots=True)
class SplitIndices:
    """Disjoint train and validation row indices for one leak-free fold."""

    train_indices: np.ndarray
    val_indices: np.ndarray


@dataclass(frozen=True, slots=True)
class ValidationAuditResult:
    """Out-of-fold accuracy and fold sample counts across leak-free splits."""

    mean_accuracy: float
    evaluated_folds: int
    purged_overlap_rows: int


def purged_embargoed_group_splits(
    groups: np.ndarray,
    t_start: np.ndarray,
    t_end: np.ndarray,
    *,
    num_folds: int = 5,
    embargo_duration: float = 0.0,
) -> tuple[list[SplitIndices], int]:
    """Build contiguous validation folds purging overlapping label horizons and shared entities.

    Flow:
        partition indices into `num_folds` contiguous temporal validation blocks
          --> collect val entity groups & val interval [min(t_start_val), max(t_end_val)]
          --> drop train rows sharing any val group, overlapping [t_start_i, t_end_i],
              or starting inside the post-validation `embargo_duration` window

    Called before feature engineering or model selection. Raises `ValueError` if input
    1-D arrays differ in length, `t_end < t_start`, or `num_folds < 2`.
    """
    n_rows = len(groups)
    if t_start.shape != (n_rows,) or t_end.shape != (n_rows,) or groups.ndim != 1:
        raise ValueError("groups, t_start, and t_end must be 1-D arrays of identical length.")
    if np.any(t_end < t_start) or num_folds < 2:
        raise ValueError("Require t_end >= t_start and num_folds >= 2.")

    order = np.argsort(t_start, kind="stable")
    raw_blocks = np.array_split(order, num_folds)
    splits: list[SplitIndices] = []
    purged_total = 0

    for val_idx in raw_blocks:
        if len(val_idx) == 0:
            continue
        val_groups = set(groups[val_idx].tolist())
        val_min_start = float(np.min(t_start[val_idx]))
        val_max_end = float(np.max(t_end[val_idx]))
        embargo_limit = val_max_end + max(0.0, embargo_duration)

        val_mask = np.zeros(n_rows, dtype=bool)
        val_mask[val_idx] = True
        candidate_train = order[~val_mask[order]]

        group_clean = np.array([groups[i] not in val_groups for i in candidate_train], dtype=bool)
        horizon_overlap = (t_start[candidate_train] <= val_max_end) & (
            t_end[candidate_train] >= val_min_start
        )
        in_embargo = (t_start[candidate_train] > val_max_end) & (
            t_start[candidate_train] <= embargo_limit
        )
        keep_mask = group_clean & (~horizon_overlap) & (~in_embargo)
        purged_total += int(np.sum(~keep_mask))
        train_idx = candidate_train[keep_mask]
        if len(train_idx) > 0:
            splits.append(SplitIndices(train_indices=train_idx, val_indices=val_idx))

    return splits, purged_total


@dataclass(frozen=True, slots=True)
class FoldPreprocessor:
    """Frozen standardization and top-k correlation parameters fitted on one training fold."""

    selected_columns: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray

    @classmethod
    def fit(cls, x_train: np.ndarray, y_train: np.ndarray, *, top_k: int) -> FoldPreprocessor:
        """Estimate top-k correlated features and z-score statistics strictly on `x_train`."""
        centered_x = x_train - np.mean(x_train, axis=0, keepdims=True)
        std_x = np.maximum(1e-12, np.std(x_train, axis=0, keepdims=True))
        norm_x = centered_x / std_x
        centered_y = y_train - float(np.mean(y_train))
        scores = np.abs(norm_x.T @ centered_y)
        k_eff = min(top_k, x_train.shape[1])
        chosen = np.argsort(scores)[-k_eff:]
        mean_sel = np.mean(x_train[:, chosen], axis=0)
        std_sel = np.maximum(1e-12, np.std(x_train[:, chosen], axis=0))
        return cls(selected_columns=chosen, feature_mean=mean_sel, feature_std=std_sel)

    def transform(self, x_matrix: np.ndarray) -> np.ndarray:
        """Project `x_matrix` onto frozen `selected_columns` using training mean and std."""
        return (x_matrix[:, self.selected_columns] - self.feature_mean) / self.feature_std


def evaluate_leak_free_cv(
    features: np.ndarray,
    labels: np.ndarray,
    splits: Sequence[SplitIndices],
    *,
    top_k: int = 25,
) -> ValidationAuditResult:
    """Fit preprocessing + ridge-centroid classifier strictly inside each fold's training rows."""
    fold_accuracies: list[float] = []
    for split in splits:
        prep = FoldPreprocessor.fit(
            features[split.train_indices],
            labels[split.train_indices],
            top_k=top_k,
        )
        x_tr = prep.transform(features[split.train_indices])
        y_tr = labels[split.train_indices]
        weights = (x_tr.T @ y_tr) / float(len(y_tr))

        x_va = prep.transform(features[split.val_indices])
        y_va = labels[split.val_indices]
        preds = np.where((x_va @ weights) >= 0.0, 1.0, -1.0)
        fold_accuracies.append(float(np.mean(preds == y_va)))

    return ValidationAuditResult(
        mean_accuracy=float(np.mean(fold_accuracies)),
        evaluated_folds=len(fold_accuracies),
        purged_overlap_rows=0,
    )


def leaky_global_preselection_cv(
    features: np.ndarray,
    labels: np.ndarray,
    splits: Sequence[SplitIndices],
    *,
    top_k: int = 25,
) -> float:
    """Counterexample fitting feature selection on ALL rows before iterating over CV folds."""
    global_prep = FoldPreprocessor.fit(features, labels, top_k=top_k)
    x_all = global_prep.transform(features)
    accs: list[float] = []
    for split in splits:
        weights = (x_all[split.train_indices].T @ labels[split.train_indices]) / float(
            len(split.train_indices)
        )
        preds = np.where((x_all[split.val_indices] @ weights) >= 0.0, 1.0, -1.0)
        accs.append(float(np.mean(preds == labels[split.val_indices])))
    return float(np.mean(accs))
