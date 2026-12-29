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
    resolve_content_hashed_extension_cache,
    should_use_hot_reload,
    verify_mutable_cache_arity_safety,
)


def run_falsification_probe() -> None:
    """Verify crossover math, .cuh.sha256 caching, r0/r1 skips, copy_in IPC conservation, and guards."""
    started = time.perf_counter()

    assert should_use_hot_reload(cold_boot_seconds=325.9, hot_swap_seconds=5.18, expected_trials=10)
    assert not should_use_hot_reload(cold_boot_seconds=3.5, hot_swap_seconds=4.2, expected_trials=8)
    # 24-GPU 1P2D contrast: both lightweight (19.3..24.0 s) and heavy (~41 s) swaps beat 140.5 s
    # cold boot over multi-trial runs, whereas heavy ~41 s swaps lose against a 20 s IPC weight daemon:
    assert should_use_hot_reload(cold_boot_seconds=140.5, hot_swap_seconds=21.0, expected_trials=6)
    assert should_use_hot_reload(cold_boot_seconds=140.5, hot_swap_seconds=41.0, expected_trials=6)
    assert not should_use_hot_reload(
        cold_boot_seconds=20.0, hot_swap_seconds=41.0, expected_trials=10
    )

    # Content-hashed `.cuh.sha256` cache survives checkout `st_mtime` jitter vs redundant rebuild:
    header_bytes = b"static constexpr uint32_t kWideFullMinU4 = 24576;\n"
    first_check = resolve_content_hashed_extension_cache(
        header_bytes, prebuilt_so_exists=False, recorded_sha256=None
    )
    assert not first_check.cache_hit
    sha_hit = resolve_content_hashed_extension_cache(
        header_bytes,
        prebuilt_so_exists=True,
        recorded_sha256=first_check.header_sha256,
        header_mtime_newer_than_so=True,
        use_content_hash=True,
    )
    mtime_miss = resolve_content_hashed_extension_cache(
        header_bytes,
        prebuilt_so_exists=True,
        recorded_sha256=first_check.header_sha256,
        header_mtime_newer_than_so=True,
        use_content_hash=False,
    )
    assert sha_hit.cache_hit and sha_hit.estimated_load_ms < 5.0
    assert not mtime_miss.cache_hit and mtime_miss.estimated_load_ms > 100_000.0

    # Mutable module-cache tuple-arity rollback counterexample vs snapshotted rollback:
    assert not verify_mutable_cache_arity_safety(snapshot_cache_on_swap=False)
    assert verify_mutable_cache_arity_safety(snapshot_cache_on_swap=True)

    worker = ResidentSpeculativeWorker()
    peer_worker = ResidentSpeculativeWorker()
    assert np.allclose(worker.execute_step([1.0, 2.0, 3.0, 4.0]), [2.0, 4.0, 6.0, 8.0])

    res_r1 = apply_hot_transaction(worker, policy_updates={"chunked_prefill_size": 8192})
    res_r0 = apply_hot_transaction(
        worker,
        candidate_source=(
            "def speculative_verify_forward(self, inputs, outputs):\n"
            "    # comment shift only\n"
            "    outputs[:] = outputs + 0.0\n"
        ),
    )
    assert res_r1.rung == "r1_live_policy" and res_r0.rung == "r0_noop"
    assert worker.recapture_count == 1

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

    # Candidate mutates shared_tuple_cache arity AND drifts By-Address pointer; LIFO restores both:
    caught_pointer_drift = False
    try:
        apply_hot_transaction(
            worker,
            candidate_source=(
                "def target_decode_forward(self, inputs, outputs):\n"
                "    self.shared_tuple_cache['meta'] = (4, 128, 256)\n"
                "    self.weight_scale = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)\n"
                "    outputs[:] = inputs * self.weight_scale\n"
            ),
        )
    except ColdRestartRequiredError:
        caught_pointer_drift = True
    assert caught_pointer_drift
    assert worker.shared_tuple_cache["meta"] == (4, 128)
    assert np.allclose(worker.execute_step([1.0, 2.0, 3.0, 4.0]), [17.0, 19.0, 21.0, 23.0])

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Hot-rebind probe passed in {elapsed_ms:.1f} ms "
        f"(60 swaps, IPC rows={worker.custom_allreduce.used_ipc_rows}/32, cache rollback clean)"
    )


if __name__ == "__main__":
    run_falsification_probe()
