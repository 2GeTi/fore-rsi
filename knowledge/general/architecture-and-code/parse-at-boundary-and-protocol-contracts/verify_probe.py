# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `boundary_parser.py`."""

from __future__ import annotations

import time
from typing import Any

from boundary_parser import (
    BoundaryParseError,
    JobSpec,
    dispatch_verified_batch,
    parse_job_spec,
)


class _LocalDeterministicRunner:
    """Concrete runner satisfying `JobExecutorProtocol` structurally without base-class imports."""

    __slots__ = ("executed_ids",)

    def __init__(self) -> None:
        self.executed_ids: list[str] = []

    def execute_job(self, spec: JobSpec) -> float:
        self.executed_ids.append(spec.job_id)
        return 0.0 if spec.dry_run else spec.learning_rate * spec.timeout_s


def _permissive_legacy_extract(raw: dict[str, Any]) -> tuple[float, bool]:
    lr = raw.get("learning_rate") or raw.get("lr") or 1e-3
    dry_run = bool(raw.get("dry_run", False))
    return float(lr), dry_run


def run_falsification_probe() -> None:
    """Verify 0.0 preservation, bool<:int trap rejection, and NDJSON batch frame atomicity."""
    started = time.perf_counter()

    bad_lr, bad_dry = _permissive_legacy_extract({"learning_rate": 0.0, "dry_run": "false"})
    assert bad_lr == 1e-3
    assert bad_dry is True

    clean = parse_job_spec(
        {"job_id": "eval-0", "learning_rate": 0.0, "timeout_ms": 2500, "dry_run": False}
    )
    assert clean.learning_rate == 0.0
    assert clean.timeout_s == 2.5
    assert clean.dry_run is False

    for invalid_payload in (
        {"job_id": "x", "learning_rate": 0.01, "timeout_ms": 100, "dry_run": "false"},
        {"job_id": "x", "learnig_rate": 0.01, "timeout_ms": 100, "dry_run": False},
        {"job_id": "x", "learning_rate": True, "timeout_ms": 100, "dry_run": False},
    ):
        rejected = False
        try:
            parse_job_spec(invalid_payload)
        except BoundaryParseError:
            rejected = True
        assert rejected

    runner = _LocalDeterministicRunner()
    truncated_batch = '{"job_id": "j1", "learning_rate": 0.1, "timeout_ms": 1000, "dry_run": false}'
    rejected_truncated = False
    try:
        dispatch_verified_batch(truncated_batch, runner)
    except BoundaryParseError:
        rejected_truncated = True
    assert rejected_truncated
    assert runner.executed_ids == []

    valid_batch = (
        '{"job_id": "j1", "learning_rate": 0.1, "timeout_ms": 1000, "dry_run": false}\n'
        '{"job_id": "j2", "learning_rate": 0.0, "timeout_ms": 2000, "dry_run": false}\n'
    )
    outputs = dispatch_verified_batch(valid_batch, runner)
    assert runner.executed_ids == ["j1", "j2"]
    assert outputs == [0.1, 0.0]

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Boundary-parsing & Protocol probe passed in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    run_falsification_probe()
