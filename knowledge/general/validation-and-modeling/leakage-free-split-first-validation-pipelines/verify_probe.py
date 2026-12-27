# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for white-noise feature-selection leakage and horizon-purged group CV."""

from __future__ import annotations

import time

import numpy as np
from purged_group_cv import (
    evaluate_leak_free_cv,
    leaky_global_preselection_cv,
    purged_embargoed_group_splits,
)


def run_probe() -> None:
    """Verify >0.85 white-noise leakage collapse to ~0.50 and zero entity/horizon overlap."""
    started = time.perf_counter()
    rng = np.random.default_rng(42)

    n_samples, n_features = 120, 3000
    pure_noise_x = rng.standard_normal((n_samples, n_features))
    coin_flip_y = rng.choice(np.array([-1.0, 1.0]), size=n_samples)
    unique_groups = np.arange(n_samples)
    timestamps = np.arange(n_samples, dtype=np.float64)

    splits, _ = purged_embargoed_group_splits(
        unique_groups,
        timestamps,
        timestamps,
        num_folds=5,
    )
    leaky_acc = leaky_global_preselection_cv(pure_noise_x, coin_flip_y, splits, top_k=25)
    honest_res = evaluate_leak_free_cv(pure_noise_x, coin_flip_y, splits, top_k=25)
    assert leaky_acc > 0.85
    assert 0.38 <= honest_res.mean_accuracy <= 0.62

    grouped_ids = np.repeat(np.arange(30), 4)
    t0 = np.arange(120, dtype=np.float64)
    t1 = t0 + 3.5
    purged_splits, purged_count = purged_embargoed_group_splits(
        grouped_ids,
        t0,
        t1,
        num_folds=4,
        embargo_duration=2.0,
    )
    assert purged_count > 0
    for sp in purged_splits:
        assert set(grouped_ids[sp.train_indices]).isdisjoint(set(grouped_ids[sp.val_indices]))
        v_min = float(np.min(t0[sp.val_indices]))
        v_max = float(np.max(t1[sp.val_indices]))
        for tr_i in sp.train_indices:
            assert t1[tr_i] < v_min or t0[tr_i] > v_max + 2.0

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Leak-free split probe passed in {elapsed_ms:.1f} ms "
        f"(white-noise leaky CV={leaky_acc:.3f} vs fold-isolated CV={honest_res.mean_accuracy:.3f})"
    )


if __name__ == "__main__":
    run_probe()
