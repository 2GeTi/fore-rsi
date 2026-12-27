# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `prior_audit.py`."""

from __future__ import annotations

import math
import time

import numpy as np
from prior_audit import (
    PriorClaim,
    compute_breakeven_sink_share,
    compute_expected_net_gain,
    compute_positive_predictive_value,
    paired_bootstrap_gain_interval,
    should_reopen_dead_end,
)


def run_falsification_probe() -> None:
    """Verify weak-baseline deflation, Ioannidis PPV, jitter rejection, and dead-end reopening."""
    started = time.perf_counter()

    # Case 1: Falsify a weak-baseline paper claim (1.45x over uncached eager) when our active
    # frontier is already 1.38x faster, target sink share is 12%, and conversion tax is 1.2%.
    weak_baseline_claim = PriorClaim(
        name="fusion_over_weak_eager",
        reported_speedup=1.45,
        baseline_gap_ratio=1.38,
        target_sink_share=0.12,
        fixed_tax_fraction=0.012,
        prior_odds=0.25,
        selection_bias=0.30,
    )
    assert compute_expected_net_gain(weak_baseline_claim) < 0.0
    assert compute_breakeven_sink_share(weak_baseline_claim) > 0.24
    ppv = compute_positive_predictive_value(weak_baseline_claim)
    assert math.isclose(ppv, 0.3909, rel_tol=1e-3)

    # Boundary validation check: negative speedup raises ValueError loudly at construction.
    rejected_invalid = False
    try:
        PriorClaim("invalid", -1.2, 1.0, 0.5, 0.0, 0.5)
    except ValueError:
        rejected_invalid = True
    assert rejected_invalid

    # Case 2: Reject a +0.4% single-run gain sitting inside paired measurement jitter.
    rng = np.random.default_rng(19)
    baseline_throughput = rng.normal(loc=100.0, scale=2.5, size=24)
    noisy_candidate = baseline_throughput + rng.normal(loc=0.4, scale=1.8, size=24)
    _, ci_low, ci_high = paired_bootstrap_gain_interval(baseline_throughput, noisy_candidate)
    assert ci_low < 0.0
    assert ci_high > 0.0

    # Case 3: Reopen a prior dead end once copy-in capture removes its IPC table overflow tax.
    reopened_claim = PriorClaim(
        name="live_graph_recapture_after_copy_in_fix",
        reported_speedup=2.20,
        baseline_gap_ratio=1.05,
        target_sink_share=0.65,
        fixed_tax_fraction=0.004,
        prior_odds=1.5,
    )
    assert not should_reopen_dead_end(
        blocking_premise_active=True,
        updated_claim=reopened_claim,
    )
    assert should_reopen_dead_end(
        blocking_premise_active=False,
        updated_claim=reopened_claim,
    )
    assert compute_expected_net_gain(reopened_claim) > 0.50

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Falsification probe passed in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    run_falsification_probe()
