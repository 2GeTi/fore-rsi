# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `hot_transaction.py`."""

from __future__ import annotations

import time

import numpy as np
from hot_transaction import (
    ColdRestartRequiredError,
    ResidentSpeculativeWorker,
    apply_hot_transaction,
    should_use_hot_reload,
)


def run_falsification_probe() -> None:
    """Verify crossover math, r0/r1 skips, copy_in IPC conservation, isolation, and rollback."""
    started = time.perf_counter()

    # Check 0: Falsify hot-reload when fast-boot proxy restarts are cheaper than graph recapture.
    assert should_use_hot_reload(
        cold_boot_seconds=325.9,
        hot_swap_seconds=5.18,
        expected_trials=10,
    )
    assert not should_use_hot_reload(
        cold_boot_seconds=3.5,
        hot_swap_seconds=4.2,
        expected_trials=8,
    )

    worker = ResidentSpeculativeWorker()
    peer_worker = ResidentSpeculativeWorker()
    assert np.allclose(worker.execute_step([1.0, 2.0, 3.0, 4.0]), [2.0, 4.0, 6.0, 8.0])

    # Check 1: Live host policy and comment-only edits trigger zero graph recaptures.
    res_r1 = apply_hot_transaction(worker, policy_updates={"chunked_prefill_size": 8192})
    res_r0 = apply_hot_transaction(
        worker,
        candidate_source=(
            "def speculative_verify_forward(self, inputs, outputs):\n"
            "    # comment shift only\n"
            "    outputs[:] = outputs + 0.0\n"
        ),
    )
    assert res_r1.rung == "r1_live_policy"
    assert res_r0.rung == "r0_noop"
    assert worker.recapture_count == 1

    # Check 2: Forgetting speculative graph recapture trips call_counts == 0 immediately.
    caught_stale_speculative = False
    try:
        apply_hot_transaction(
            worker,
            candidate_source=(
                "def speculative_verify_forward(self, inputs, outputs):\n"
                "    outputs[:] = outputs + 1.0\n"
            ),
            recapture_speculative=False,
        )
    except ColdRestartRequiredError:
        caught_stale_speculative = True
    assert caught_stale_speculative
    assert np.allclose(worker.execute_step([1.0, 2.0, 3.0, 4.0]), [2.0, 4.0, 6.0, 8.0])

    # Check 3: 60 consecutive swaps under copy_in never overflow the 32-row IPC table,
    # and peer_worker in the same process stays 100% isolated from global class mutation.
    for step_index in range(1, 61):
        bias = step_index * 0.25
        tx = apply_hot_transaction(
            worker,
            candidate_source=(
                "def speculative_verify_forward(self, inputs, outputs):\n"
                f"    outputs[:] = outputs + {bias}\n"
            ),
        )
        assert tx.count_for("speculative_verify_forward") == 1
    assert np.allclose(worker.execute_step([1.0, 2.0, 3.0, 4.0]), [17.0, 19.0, 21.0, 23.0])
    assert np.allclose(peer_worker.execute_step([1.0, 2.0, 3.0, 4.0]), [2.0, 4.0, 6.0, 8.0])
    assert worker.custom_allreduce.used_ipc_rows == 2

    # Check 4: Reallocating a By-Address weight array trips pointer validation and rolls back.
    caught_pointer_drift = False
    try:
        apply_hot_transaction(
            worker,
            candidate_source=(
                "def target_decode_forward(self, inputs, outputs):\n"
                "    self.weight_scale = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)\n"
                "    outputs[:] = inputs * self.weight_scale\n"
            ),
        )
    except ColdRestartRequiredError:
        caught_pointer_drift = True
    assert caught_pointer_drift
    assert np.allclose(worker.execute_step([1.0, 2.0, 3.0, 4.0]), [17.0, 19.0, 21.0, 23.0])

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Hot-rebind probe passed in {elapsed_ms:.1f} ms "
        f"(60 swaps, IPC rows={worker.custom_allreduce.used_ipc_rows}/32)"
    )


if __name__ == "__main__":
    run_falsification_probe()
