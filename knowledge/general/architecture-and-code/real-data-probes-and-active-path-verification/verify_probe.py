# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `active_path_probe.py`."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock

from active_path_probe import (
    TelemetryStore,
    evaluate_slo_clean,
    evaluate_slo_stale_schema_caller,
)


def _false_green_mock_unit_test() -> bool:
    fake_store = MagicMock()
    fake_store.fetch_recent_events.return_value = [
        {"duration_ms": 10},
        {"duration_ms": 12},
        {"duration_ms": 45},
    ]
    summary = evaluate_slo_stale_schema_caller(fake_store, "checkout", slo_p95_ms=30.0)
    return summary.breached_slo is True


def run_falsification_probe() -> None:
    """Prove MagicMock hides schema drift while real-SQLite active-path probing catches it."""
    started = time.perf_counter()
    assert _false_green_mock_unit_test() is True

    with tempfile.TemporaryDirectory() as tmp:
        store = TelemetryStore(Path(tmp) / "telemetry.sqlite3")
        try:
            store.record_batch(
                "checkout",
                durations_ms=[8.0 + float(i) for i in range(20)] + [95.0],
            )
            caught_real_contract_bug = False
            try:
                evaluate_slo_stale_schema_caller(store, "checkout", slo_p95_ms=30.0)
            except KeyError:
                caught_real_contract_bug = True
            assert caught_real_contract_bug is True

            ok_summary = evaluate_slo_clean(store, "checkout", slo_p95_ms=30.0)
            assert ok_summary.sample_count == 21
            assert ok_summary.p95_ms >= 27.0
            assert evaluate_slo_clean(store, "checkout", slo_p95_ms=25.0).breached_slo is True
            empty_summary = evaluate_slo_clean(store, "nonexistent", slo_p95_ms=25.0)
            assert empty_summary.sample_count == 0
            assert empty_summary.breached_slo is False
        finally:
            store.close()

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Active-path verification probe passed in {elapsed_ms:.1f} ms (caught schema drift)")


if __name__ == "__main__":
    run_falsification_probe()
