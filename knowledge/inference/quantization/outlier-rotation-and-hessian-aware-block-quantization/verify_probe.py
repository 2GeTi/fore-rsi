# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `hadamard_gptq.py`."""

from __future__ import annotations

import time

import numpy as np
from hadamard_gptq import (
    audit_ignore_list_and_bf16_product_exactness,
    audit_rope_hadamard_commutativity,
    evaluate_rotated_gptq_layer,
)


def run_falsification_probe() -> None:
    """Verify crest collapse, Hadamard+GPTQ W4A4, RoPE order, ignore list, and BF16*BF16 exactness."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(17)
    dim = 128
    out_dim = 96

    latent = rng.normal(0.0, 1.0, size=(512, 24))
    mixer = rng.normal(0.0, 1.0 / np.sqrt(24.0), size=(24, dim))
    x_all = latent @ mixer + rng.normal(0.0, 0.15, size=(512, dim))
    for spike_ch, amp in ((5, 45.0), (41, -55.0), (99, 38.0)):
        x_all[:, spike_ch] += amp * rng.normal(1.0, 0.15, size=512)

    gamma = rng.uniform(0.7, 1.4, size=dim)
    w_in = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(out_dim, dim))
    for spike_ch in (5, 41, 99):
        w_in[:, spike_ch] *= 6.0

    report = evaluate_rotated_gptq_layer(
        x_all[:384],
        x_all[384:],
        gamma,
        w_in,
        w_bits=4,
        a_bits=4,
        group_size=128,
        damp_ratio=0.02,
    )
    rope_audit = audit_rope_hadamard_commutativity(seq_len=32, head_dim=64)
    ignore_audit = audit_ignore_list_and_bf16_product_exactness()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert report.pre_rotation_crest_factor > 7.5
    assert report.post_rotation_crest_factor < 2.5
    assert report.rtn_rel_frob_error > report.hadamard_rtn_rel_frob_error * 1.35
    assert report.hadamard_gptq_rel_frob_error < report.hadamard_rtn_rel_frob_error * 0.96
    assert report.undamped_rank_deficient_error > report.hadamard_rtn_rel_frob_error * 1.8

    # Counterexample: pre-RoPE head Hadamard destroys RoPE attention scores (>0.50 rel error),
    # whereas post-RoPE head Hadamard preserves exact scores (<1e-12):
    assert rope_audit.pre_rope_hadamard_rel_error > 0.50
    assert rope_audit.post_rope_hadamard_rel_error < 1e-12

    # Exemption & mantissa product check: ignoring router gate gives 0% flip vs >15% forced W4 flip,
    # and elementary BF16 * BF16 products in IEEE-754 FP32 have 0.0 bit error:
    assert ignore_audit.ignored_router_top1_flip_rate == 0.0
    assert ignore_audit.quantized_router_top1_flip_rate > 0.15
    assert ignore_audit.bf16_elementary_product_fp32_max_err == 0.0
    assert elapsed_ms < 2000.0
    print(
        f"Hadamard-GPTQ probe passed in {elapsed_ms:.1f} ms "
        f"(crest {report.pre_rotation_crest_factor:.2f} -> {report.post_rotation_crest_factor:.2f}, "
        f"W4A4 RTN={report.rtn_rel_frob_error:.3f} -> HadGPTQ={report.hadamard_gptq_rel_frob_error:.3f}, "
        f"pre-RoPE err={rope_audit.pre_rope_hadamard_rel_error:.2f} vs post-RoPE={rope_audit.post_rope_hadamard_rel_error:.1e})"
    )


if __name__ == "__main__":
    run_falsification_probe()
