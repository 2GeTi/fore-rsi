# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for Temperature Scaling vs small-sample Matrix Platt and ECE-only traps."""

from __future__ import annotations

import time

import numpy as np
from temperature_calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature_scaling,
    multiclass_nll,
    murphy_brier_decomposition,
    overparameterized_matrix_platt,
    stable_softmax,
)


def run_probe() -> None:
    """Verify exact top-1 invariance, NLL/ECE drop, matrix overfitting, and Murphy Brier split."""
    started = time.perf_counter()
    rng = np.random.default_rng(17)

    n_cal, n_test, n_classes = 180, 2000, 10
    true_all = rng.normal(0.0, 1.1, size=(n_cal + n_test, n_classes))
    true_probs = stable_softmax(true_all)
    sampled_y = np.array([int(rng.choice(n_classes, p=row)) for row in true_probs])
    inflated_logits = 3.6 * true_all

    cal_z, test_z = inflated_logits[:n_cal], inflated_logits[n_cal:]
    cal_y, test_y = sampled_y[:n_cal], sampled_y[n_cal:]

    opt_t = fit_temperature_scaling(cal_z, cal_y)
    raw_test_p = stable_softmax(test_z)
    cal_test_p = apply_temperature(test_z, opt_t)

    nll_raw = multiclass_nll(raw_test_p, test_y)
    nll_temp = multiclass_nll(cal_test_p, test_y)
    ece_raw = expected_calibration_error(raw_test_p, test_y)
    ece_temp = expected_calibration_error(cal_test_p, test_y)
    acc_raw = float(np.mean(np.argmax(raw_test_p, axis=1) == test_y))
    acc_temp = float(np.mean(np.argmax(cal_test_p, axis=1) == test_y))

    assert 3.0 <= opt_t <= 4.3
    assert nll_temp < 0.65 * nll_raw
    assert ece_temp < 0.25 * ece_raw
    assert acc_raw == acc_temp

    w_mat, b_vec = overparameterized_matrix_platt(cal_z, cal_y)
    platt_test_p = stable_softmax(test_z @ w_mat.T + b_vec)
    nll_platt = multiclass_nll(platt_test_p, test_y)
    acc_platt = float(np.mean(np.argmax(platt_test_p, axis=1) == test_y))
    assert nll_temp < nll_platt
    assert acc_platt < acc_temp

    bin_y = (test_y == 0).astype(np.int64)
    base_p = np.full(len(bin_y), float(np.mean(bin_y)))
    decomp_const = murphy_brier_decomposition(base_p, bin_y)
    decomp_model = murphy_brier_decomposition(cal_test_p[:, 0], bin_y)
    assert decomp_const.reliability < 1e-12
    assert decomp_const.resolution < 1e-12
    assert decomp_model.resolution > 0.008
    assert decomp_model.brier_score < decomp_const.brier_score

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Calibration probe passed in {elapsed_ms:.1f} ms "
        f"(T={opt_t:.2f}, NLL {nll_raw:.3f}->{nll_temp:.3f}, ECE {ece_raw:.3f}->{ece_temp:.3f})"
    )


if __name__ == "__main__":
    run_probe()
