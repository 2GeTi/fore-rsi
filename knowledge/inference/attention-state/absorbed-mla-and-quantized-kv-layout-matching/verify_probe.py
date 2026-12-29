# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `absorbed_mla.py`."""

from __future__ import annotations

import math
import time

import numpy as np
from absorbed_mla import (
    MlaDimensions,
    absorbed_mla_forward,
    choose_mla_execution_path,
    evaluate_value_expand_l2_gate,
    plan_flashmla_split_kv,
    unabsorbed_mla_forward,
)


def run_falsification_probe() -> None:
    """Verify absorbed parity, s_q crossover, L2 V-expand thrash guard, and Split-KV waves."""
    started = time.perf_counter()
    rng = np.random.default_rng(2025)

    h, dc, dr, dn, dv = 8, 32, 16, 24, 24
    sq, lkv = 6, 48
    q_nope = rng.standard_normal((sq, h, dn))
    q_pe = rng.standard_normal((sq, h, dr))
    kv_c = rng.standard_normal((lkv, dc))
    k_pe = rng.standard_normal((lkv, dr))
    w_uk = rng.standard_normal((h, dc, dn)) * 0.2
    w_uv = rng.standard_normal((h, dc, dv)) * 0.2
    scale = 1.0 / math.sqrt(dn + dr)

    out_abs = absorbed_mla_forward(q_nope, q_pe, kv_c, k_pe, w_uk, w_uv, softmax_scale=scale)
    out_unabs = unabsorbed_mla_forward(q_nope, q_pe, kv_c, k_pe, w_uk, w_uv, softmax_scale=scale)
    assert np.allclose(out_abs, out_unabs, atol=1e-12)

    dims = MlaDimensions()
    dec_short = choose_mla_execution_path(
        dims, query_tokens_per_seq=6, total_kv_len=512, batch_seqs=16, local_tp_heads=16
    )
    dec_long = choose_mla_execution_path(
        dims, query_tokens_per_seq=6, total_kv_len=16384, batch_seqs=16, local_tp_heads=16
    )
    assert dec_long.selected_path == "absorbed_mqa"
    assert dec_long.absorbed_time_ms < 0.12 * dec_long.unabsorbed_time_ms
    assert dec_long.absorbed_total_ai > dec_short.absorbed_total_ai
    assert abs(dec_long.absorbed_attention_ai - 181.3333) < 0.5

    prefill_route = choose_mla_execution_path(
        dims, query_tokens_per_seq=8192, total_kv_len=8192, batch_seqs=1, local_tp_heads=128
    )
    assert prefill_route.selected_path == "unabsorbed_mha"
    assert prefill_route.unabsorbed_time_ms < 0.55 * prefill_route.absorbed_time_ms

    # Cross-architecture L2 value-expand quantization gate: 8 MiB L2 allows T<=128 decode
    # while blocking T=2304 prefill (72 MiB thrash counterexample); 50 MiB L2 allows T<=800.
    l2_8m_decode = evaluate_value_expand_l2_gate(72, l2_cache_bytes=8 * 1024 * 1024)
    l2_8m_prefill = evaluate_value_expand_l2_gate(2304, l2_cache_bytes=8 * 1024 * 1024)
    l2_50m_mid = evaluate_value_expand_l2_gate(512, l2_cache_bytes=50 * 1024 * 1024)
    assert l2_8m_decode.max_safe_tokens == 128 and l2_8m_decode.fits_l2_gate
    assert not l2_8m_prefill.fits_l2_gate and l2_8m_prefill.working_set_bytes > 70_000_000
    assert l2_50m_mid.max_safe_tokens == 800 and l2_50m_mid.fits_l2_gate

    splits_104, eff_104 = plan_flashmla_split_kv(4, 8192, num_compute_units=104)
    splits_132, eff_132 = plan_flashmla_split_kv(4, 8192, num_compute_units=132)
    assert splits_104 >= 12 and eff_104 > 0.90
    assert splits_132 >= 16 and eff_132 > 0.90

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 5000.0
    print(
        f"Absorbed-MLA probe passed in {elapsed_ms:.1f} ms "
        f"(16K speedup={dec_long.unabsorbed_time_ms / dec_long.absorbed_time_ms:.1f}x, "
        f"L2 T_max={l2_8m_decode.max_safe_tokens}/{l2_50m_mid.max_safe_tokens}, "
        f"wave eff={eff_104:.1%}/{eff_132:.1%})"
    )


if __name__ == "__main__":
    run_falsification_probe()
