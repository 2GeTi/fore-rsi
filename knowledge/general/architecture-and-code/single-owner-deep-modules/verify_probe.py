# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `task_lease_store.py`."""

from __future__ import annotations

import contextlib
import textwrap
import time

from task_lease_store import TaskLeaseStore, detect_passthrough_wrappers


class _LeakyParallelDictCoordinator:
    """Counterexample showing three parallel mutable dicts desynchronizing on mid-update faults."""

    __slots__ = ("expiry_by_task", "status_by_task", "worker_to_task")

    def __init__(self) -> None:
        self.status_by_task: dict[str, str] = {}
        self.worker_to_task: dict[str, str] = {}
        self.expiry_by_task: dict[str, float] = {}

    def claim_buggy_under_crash(
        self,
        task_id: str,
        worker_id: str,
        *,
        expires_at: float,
        inject_error: bool,
    ) -> None:
        self.status_by_task[task_id] = "leased"
        self.worker_to_task[worker_id] = task_id
        if inject_error:
            raise RuntimeError("Simulated mid-update cancellation before expiry write.")
        self.expiry_by_task[task_id] = expires_at


def run_falsification_probe() -> None:
    """Verify parallel-dict corruption, single-owner zombie lease safety, and AST glue audit."""
    started = time.perf_counter()

    leaky = _LeakyParallelDictCoordinator()
    leaky.status_by_task["job-a"] = "queued"
    with contextlib.suppress(RuntimeError):
        leaky.claim_buggy_under_crash("job-a", "worker-1", expires_at=30.0, inject_error=True)
    assert leaky.worker_to_task.get("worker-1") == "job-a"
    assert "job-a" not in leaky.expiry_by_task

    store = TaskLeaseStore(lease_ttl_s=30.0)
    store.enqueue("job-low", priority=10)
    store.enqueue("job-high", priority=90)

    lease1 = store.claim_next("worker-1", now_s=100.0)
    assert lease1 is not None and lease1.task_id == "job-high"
    assert store.claim_next("worker-1", now_s=105.0) is None

    lease2 = store.claim_next("worker-2", now_s=135.0)
    assert lease2 is not None and lease2.task_id == "job-high"
    assert store.complete("job-high", worker_id="worker-1", now_s=136.0) is False
    assert store.complete("job-high", worker_id="worker-2", now_s=137.0) is True

    lease_low = store.claim_next("worker-1", now_s=140.0)
    assert lease_low is not None and lease_low.task_id == "job-low"
    assert store.complete("job-low", worker_id="worker-1", now_s=145.0) is True
    assert store.active_lease_count(now_s=146.0) == 0

    sample_code = textwrap.dedent(
        """
        def submit_task_wrapper(task_id: str, priority: int) -> None:
            \"\"\"Zero-value pass-through glue.\"\"\"
            return enqueue_core(task_id, priority=priority)

        def submit_validated_task(raw_id: str, priority: int) -> None:
            clean_id = raw_id.strip().lower()
            return enqueue_core(clean_id, priority=max(0, priority))
        """
    )
    assert detect_passthrough_wrappers(sample_code) == ["submit_task_wrapper"]

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Single-owner deep-module probe passed in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    run_falsification_probe()
