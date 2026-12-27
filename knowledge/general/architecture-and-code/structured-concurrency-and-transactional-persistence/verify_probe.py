# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `atomic_persistence.py`."""

from __future__ import annotations

import asyncio
import contextlib
import json
import tempfile
import time
from pathlib import Path

from atomic_persistence import (
    IdempotencyConflictError,
    IdempotentLedgerStore,
    atomic_write_text,
    run_scoped_workers,
)


def run_falsification_probe() -> None:
    """Verify atomic os.replace crash safety, WAL idempotent retries, and TaskGroup teardown."""
    started = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        state_file = root / "checkpoint.json"
        atomic_write_text(state_file, '{"epoch": 1, "valid": true}')
        with contextlib.suppress(RuntimeError):
            atomic_write_text(
                state_file, '{"epoch": 2, "valid": true}', inject_mid_write_fault=True
            )
        assert json.loads(state_file.read_text(encoding="utf-8")) == {"epoch": 1, "valid": True}
        assert list(root.glob("*.tmp")) == []

        naive_file = root / "naive.json"
        naive_file.write_text('{"epoch": 1}', encoding="utf-8")
        with contextlib.suppress(RuntimeError), naive_file.open("w", encoding="utf-8") as fh:
            fh.write('{"epo')
            raise RuntimeError("mid-write fault")
        torn = False
        try:
            json.loads(naive_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            torn = True
        assert torn

        ledger = IdempotentLedgerStore(root / "ledger.sqlite3")
        try:
            r0 = ledger.apply_delta("acct-1", 100, idempotency_key="init-100")
            r1 = ledger.apply_delta("acct-1", -35, idempotency_key="charge-1")
            r1_retry = ledger.apply_delta("acct-1", -35, idempotency_key="charge-1")
            assert r0.new_balance == 100
            assert r1.new_balance == 65 and not r1.replayed_from_ledger
            assert r1_retry.new_balance == 65 and r1_retry.replayed_from_ledger is True
            conflict = False
            try:
                ledger.apply_delta("acct-1", -50, idempotency_key="charge-1")
            except IdempotencyConflictError:
                conflict = True
            assert conflict
        finally:
            ledger.close()

    live_children = 0
    cleaned_up = False

    async def _slow_sibling() -> str:
        nonlocal live_children, cleaned_up
        live_children += 1
        try:
            await asyncio.sleep(5.0)
            return "done"
        finally:
            live_children -= 1
            cleaned_up = True

    async def _failing_sibling() -> str:
        await asyncio.sleep(0.002)
        raise ValueError("fast failure cancels sibling")

    with contextlib.suppress(ExceptionGroup):
        asyncio.run(run_scoped_workers([_slow_sibling, _failing_sibling], timeout_s=1.0))
    assert live_children == 0 and cleaned_up is True

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Structured-concurrency & atomic-persistence probe passed in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    run_falsification_probe()
