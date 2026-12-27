# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for CRN + Control Variate variance shrinkage and P99/rate fallacies."""

from __future__ import annotations

import time

import numpy as np
from paired_control_variates import (
    audit_mean_and_tail_gate,
    evaluate_paired_control_variate,
    true_aggregate_throughput,
)


def run_probe() -> None:
    """Verify >100x CRN+CV variance shrinkage, P99 stall catch, and rate-averaging fallacy."""
    started = time.perf_counter()
    rng = np.random.default_rng(123)

    n_screen = 60
    mu_tokens = 1000.0
    prompt_tokens = rng.uniform(200.0, 1800.0, size=n_screen)
    shared_env_noise = rng.normal(0.0, 15.0, size=n_screen)
    base_ms = 0.50 * prompt_tokens + shared_env_noise + rng.normal(0.0, 2.0, size=n_screen)
    cand_ms = 0.46 * prompt_tokens + shared_env_noise + rng.normal(0.0, 2.0, size=n_screen)

    rep = evaluate_paired_control_variate(
        base_ms,
        cand_ms,
        prompt_tokens,
        known_covariate_mean=mu_tokens,
    )
    assert -42.5 <= rep.adjusted_mean_delta <= -37.5
    assert rep.ci95_high < -35.0
    assert rep.variance_reduction_factor > 100.0

    n_req = 400
    work = np.full(n_req, 128.0)
    lat_base = rng.lognormal(mean=4.0, sigma=0.25, size=n_req)
    lat_cand = 0.84 * lat_base
    lat_cand[-8:] = 245.0
    verdict = audit_mean_and_tail_gate(work, lat_base, lat_cand, p99_slo_ms=150.0)
    assert verdict.mean_latency_delta_ms < -5.0
    assert verdict.p99_latency_cand_ms > 200.0
    assert not verdict.approved

    mixed_tokens = np.array([10.0, 10.0, 10.0, 4000.0])
    t_honest = np.array([0.010, 0.010, 0.010, 1.000])
    t_gamed = np.array([0.002, 0.002, 0.002, 2.000])
    naive_mean_honest = float(np.mean(mixed_tokens / t_honest))
    naive_mean_gamed = float(np.mean(mixed_tokens / t_gamed))
    true_honest = true_aggregate_throughput(mixed_tokens, t_honest)
    true_gamed = true_aggregate_throughput(mixed_tokens, t_gamed)
    assert naive_mean_gamed > 2.0 * naive_mean_honest
    assert true_gamed < 0.55 * true_honest

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"CRN/CV & tail-metric probe passed in {elapsed_ms:.1f} ms "
        f"(variance reduction={rep.variance_reduction_factor:.1f}x)"
    )


if __name__ == "__main__":
    run_probe()
