# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `chunked_wy_delta.py`."""

from __future__ import annotations

import time

import numpy as np
from chunked_wy_delta import (
    chunked_wy_gated_delta_forward,
    plan_hybrid_checkpoint_stride,
    sequential_gated_delta_reference,
    speculative_wy_verify_and_rollback,
)


def run_falsification_probe() -> None:
    """Verify chunkwise WY parity, single-pass s_q ring-slot rollback, and HBM stride planning."""
    started = time.perf_counter()
    rng = np.random.default_rng(512)

    seq_len, d_k, d_v = 77, 24, 32
    q = rng.standard_normal((seq_len, d_k))
    raw_k = rng.standard_normal((seq_len, d_k))
    k = raw_k / np.linalg.norm(raw_k, axis=1, keepdims=True)
    v = rng.standard_normal((seq_len, d_v))
    beta = rng.uniform(0.1, 1.6, size=seq_len)
    log_decay = rng.uniform(-0.15, -0.005, size=seq_len)
    s0 = rng.standard_normal((d_k, d_v)) * 0.3

    ref_out, ref_s = sequential_gated_delta_reference(q, k, v, beta, log_decay, init_state=s0)
    wy_out, wy_s = chunked_wy_gated_delta_forward(
        q, k, v, beta, log_decay, chunk_size=16, init_state=s0
    )
    assert np.allclose(ref_out, wy_out, atol=1e-11)
    assert np.allclose(ref_s, wy_s, atol=1e-11)

    ver_out, rolled_back_s, ring_slots = speculative_wy_verify_and_rollback(
        s0, q[:6], k[:6], v[:6], beta[:6], log_decay[:6], accepted_draft_count=2
    )
    assert np.allclose(ver_out, ref_out[:6], atol=1e-11)
    for slot_idx in range(6):
        _, expected_slot_s = sequential_gated_delta_reference(
            q[: slot_idx + 1],
            k[: slot_idx + 1],
            v[: slot_idx + 1],
            beta[: slot_idx + 1],
            log_decay[: slot_idx + 1],
            init_state=s0,
        )
        assert np.allclose(ring_slots[slot_idx], expected_slot_s, atol=1e-11)
    assert np.allclose(rolled_back_s, ring_slots[2], atol=1e-12)

    per_token_gib = (8 * 8192 * 7.0) / 1024.0
    assert per_token_gib > 440.0
    stride_plan = plan_hybrid_checkpoint_stride(
        conv_tokens=8192,
        active_cached_sessions=8,
        snapshot_mib=7.0,
        hbm_budget_gib=2.0,
        chunk_replay_ms_per_token=0.015,
    )
    assert stride_plan.total_hbm_gib <= 2.0
    assert stride_plan.ttft_speedup_over_no_cache > 20.0

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Chunked-WY & ring-rollback probe passed in {elapsed_ms:.1f} ms "
        f"(WY max diff={np.max(np.abs(ref_out - wy_out)):.2e}, "
        f"stride={stride_plan.stride_tokens} saves {stride_plan.ttft_speedup_over_no_cache:.1f}x TTFT)"
    )


if __name__ == "__main__":
    run_falsification_probe()
