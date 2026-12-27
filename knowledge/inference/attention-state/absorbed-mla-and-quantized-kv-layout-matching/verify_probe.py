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
    plan_flashmla_split_kv,
    unabsorbed_mla_forward,
)


def run_falsification_probe() -> None:
    """Verify absorbed vs unabsorbed parity, s_q crossover, AI scaling with L_kv, and Split-KV."""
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

    splits, eff = plan_flashmla_split_kv(4, 8192, num_compute_units=104)
    assert splits >= 12
    assert eff > 0.90

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Absorbed-MLA probe passed in {elapsed_ms:.1f} ms "
        f"(decode 16K speedup={dec_long.unabsorbed_time_ms / dec_long.absorbed_time_ms:.1f}x, "
        f"attn AI={dec_long.absorbed_attention_ai:.1f} FLOP/B, 104-CU wave eff={eff:.1%})"
    )


if __name__ == "__main__":
    run_falsification_probe()
