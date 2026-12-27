# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second Monte Carlo falsification probe for `sequential_cs.py`."""

from __future__ import annotations

import math
import time

import numpy as np
from sequential_cs import audit_proxy_fidelity, run_sequential_paired_screen


def _naive_optional_stopping_false_positive_rate(
    rng: np.random.Generator,
    *,
    trials: int,
    horizon: int,
) -> float:
    samples = rng.uniform(-1.0, 1.0, size=(trials, horizon))
    false_positives = 0
    for row in samples:
        for step in range(5, horizon + 1):
            prefix = row[:step]
            std = float(np.std(prefix, ddof=1))
            if std > 1e-12 and abs(float(np.mean(prefix))) / (std / math.sqrt(step)) > 1.96:
                false_positives += 1
                break
    return false_positives / float(trials)


def run_falsification_probe() -> None:
    """Verify naive peeking FPR >30% vs anytime CS <=5%, early reject savings, and proxy audit."""
    started = time.perf_counter()
    rng = np.random.default_rng(2026)

    naive_fpr = _naive_optional_stopping_false_positive_rate(rng, trials=400, horizon=120)
    cs_fp = 0
    for _ in range(400):
        null_stream = rng.uniform(-1.0, 1.0, size=120)
        verdict = run_sequential_paired_screen(null_stream, bound=1.0, alpha=0.05)
        if verdict.decision in ("promote", "reject"):
            cs_fp += 1
    cs_fpr = cs_fp / 400.0
    assert naive_fpr > 0.30
    assert cs_fpr <= 0.05

    steps_taken = []
    for _ in range(50):
        bad_stream = np.clip(rng.normal(loc=-0.35, scale=0.12, size=120), -1.0, 1.0)
        v_bad = run_sequential_paired_screen(bad_stream, bound=1.0, alpha=0.05)
        assert v_bad.decision == "reject"
        steps_taken.append(v_bad.steps_used)
    assert float(np.mean(steps_taken)) < 50.0

    true_full = rng.normal(0.0, 1.0, size=24)
    faithful_proxy = true_full + rng.normal(0.0, 0.35, size=24)
    inverted_proxy = -0.4 * true_full + rng.normal(0.0, 0.8, size=24)
    rep_good = audit_proxy_fidelity(faithful_proxy, true_full, screen_to_full_cost_ratio=0.08)
    rep_bad = audit_proxy_fidelity(inverted_proxy, true_full, screen_to_full_cost_ratio=0.08)
    assert rep_good.proxy_valid and rep_good.speedup_factor > 2.0
    assert not rep_bad.proxy_valid and rep_bad.kendall_tau < 0.1

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Sequential CS & proxy probe passed in {elapsed_ms:.1f} ms "
        f"(null FPR: naive={naive_fpr:.1%} vs CS={cs_fpr:.1%}; "
        f"bad rejected at avg step {np.mean(steps_taken):.1f}/120)"
    )


if __name__ == "__main__":
    run_falsification_probe()
