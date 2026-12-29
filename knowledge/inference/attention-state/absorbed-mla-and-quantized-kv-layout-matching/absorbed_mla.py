# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""DeepSeek MLA associative matrix absorption, Roofline router, L2 V-expand gate, and Split-KV planner.

Execution flow:
    Compressed paged KV [L_ctx, d_c + d_r] + query [s_q, H, d_nope + d_r]
      --> choose_mla_execution_path(s_q, L_ctx)
            +-- s_q < crossover (~171) --> absorbed_mla_forward (128:1 MQA directly on 576-dim KV)
            |                              + evaluate_value_expand_l2_gate (T <= T_max(C_L2))
            +-> s_q >= crossover       --> unabsorbed_mla_forward (3.4x cheaper quadratic FLOPs)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "MlaDimensions",
    "MlaRouteDecision",
    "ValueExpandL2Gate",
    "absorbed_mla_forward",
    "choose_mla_execution_path",
    "evaluate_value_expand_l2_gate",
    "plan_flashmla_split_kv",
    "unabsorbed_mla_forward",
]


@dataclass(frozen=True, slots=True)
class MlaDimensions:
    """Canonical Multi-Head Latent Attention dimensions."""

    num_heads: int = 128
    dc_kv: int = 512
    d_rope: int = 64
    d_nope: int = 128
    d_v: int = 128


@dataclass(frozen=True, slots=True)
class MlaRouteDecision:
    """Selected MLA kernel path, Roofline wall-clock estimates, and arithmetic intensity."""

    selected_path: str
    absorbed_time_ms: float
    unabsorbed_time_ms: float
    absorbed_total_ai: float
    absorbed_attention_ai: float


@dataclass(frozen=True, slots=True)
class ValueExpandL2Gate:
    """L2 cache working-set check for absorbed `[H_local, T, d_v]` BF16 value-expand quantization."""

    num_tokens: int
    working_set_bytes: int
    cross_head_stride_bytes: int
    max_safe_tokens: int
    fits_l2_gate: bool


def choose_mla_execution_path(
    dims: MlaDimensions,
    *,
    query_tokens_per_seq: int,
    total_kv_len: int,
    batch_seqs: int,
    local_tp_heads: int,
    kv_bytes_per_elem: int = 2,
    weight_bytes_per_elem: int = 2,
    peak_flops_per_s: float = 300e12,
    hbm_bw_bytes_per_s: float = 3.0e12,
) -> MlaRouteDecision:
    """Select `'absorbed_mqa'` vs `'unabsorbed_mha'` from complete Roofline FLOPs and HBM bytes."""
    sq = float(query_tokens_per_seq)
    lkv = float(total_kv_len)
    bs = float(batch_seqs)
    h = float(local_tp_heads)
    dc = float(dims.dc_kv)
    dr = float(dims.d_rope)
    dn = float(dims.d_nope)
    dv = float(dims.d_v)
    b_kv = float(kv_bytes_per_elem)
    b_w = float(weight_bytes_per_elem)

    kv_cache_bytes = bs * lkv * (dc + dr) * b_kv
    up_weight_bytes = h * dc * (dn + dv) * b_w

    proj_flops_abs = bs * 2.0 * sq * h * dc * (dn + dv)
    attn_flops_abs = bs * 2.0 * sq * lkv * h * (2.0 * dc + dr)
    flops_abs = proj_flops_abs + attn_flops_abs
    bytes_abs = kv_cache_bytes + up_weight_bytes
    t_abs_ms = max(flops_abs / peak_flops_per_s, bytes_abs / hbm_bw_bytes_per_s) * 1e3

    proj_flops_unabs = bs * 2.0 * lkv * h * dc * (dn + dv)
    attn_flops_unabs = bs * 2.0 * sq * lkv * h * (dn + dr + dv)
    flops_unabs = proj_flops_unabs + attn_flops_unabs
    materialized_kv_rw_bytes = 2.0 * bs * lkv * h * (dn + dv) * 2.0
    bytes_unabs = kv_cache_bytes + up_weight_bytes + materialized_kv_rw_bytes
    t_unabs_ms = max(flops_unabs / peak_flops_per_s, bytes_unabs / hbm_bw_bytes_per_s) * 1e3

    total_ai = flops_abs / max(1.0, bytes_abs)
    attn_ai = attn_flops_abs / max(1.0, kv_cache_bytes)
    path = "absorbed_mqa" if t_abs_ms <= t_unabs_ms else "unabsorbed_mha"
    return MlaRouteDecision(
        selected_path=path,
        absorbed_time_ms=t_abs_ms,
        unabsorbed_time_ms=t_unabs_ms,
        absorbed_total_ai=total_ai,
        absorbed_attention_ai=attn_ai,
    )


def evaluate_value_expand_l2_gate(
    num_tokens: int,
    *,
    local_heads: int = 64,
    v_head_dim: int = 256,
    l2_cache_bytes: int = 8 * 1024 * 1024,
    l2_working_set_fraction: float = 0.5,
) -> ValueExpandL2Gate:
    """Evaluate `[H_local, T, d_v]` BF16 working set against hardware `l2_cache_bytes`."""
    if num_tokens < 0 or local_heads <= 0 or v_head_dim <= 0 or l2_cache_bytes <= 0:
        raise ValueError("num_tokens must be >= 0 and head/cache dimensions must be positive.")
    bytes_per_token = 2 * local_heads * v_head_dim
    max_safe = max(1, int((l2_cache_bytes * l2_working_set_fraction) // bytes_per_token))
    stride_h = 2 * num_tokens * v_head_dim
    total_bytes = local_heads * stride_h
    return ValueExpandL2Gate(
        num_tokens=num_tokens,
        working_set_bytes=total_bytes,
        cross_head_stride_bytes=stride_h,
        max_safe_tokens=max_safe,
        fits_l2_gate=(0 < num_tokens <= max_safe),
    )


def absorbed_mla_forward(
    q_nope: np.ndarray,
    q_pe: np.ndarray,
    kv_latent: np.ndarray,
    k_pe: np.ndarray,
    w_uk: np.ndarray,
    w_uv: np.ndarray,
    *,
    softmax_scale: float,
) -> np.ndarray:
    """Execute matrix-absorbed MLA (`[s_q, H, d_v]`) reading compressed `kv_latent` once."""
    q_abs = np.einsum("shd,hcd->shc", q_nope, w_uk)
    scores_latent = np.einsum("shc,lc->shl", q_abs, kv_latent)
    scores_rope = np.einsum("shr,lr->shl", q_pe, k_pe)
    scores = (scores_latent + scores_rope) * softmax_scale

    scores_shifted = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores_shifted)
    probs /= np.sum(probs, axis=-1, keepdims=True)

    latent_context = np.einsum("shl,lc->shc", probs, kv_latent)
    return np.einsum("shc,hcv->shv", latent_context, w_uv)


def unabsorbed_mla_forward(
    q_nope: np.ndarray,
    q_pe: np.ndarray,
    kv_latent: np.ndarray,
    k_pe: np.ndarray,
    w_uk: np.ndarray,
    w_uv: np.ndarray,
    *,
    softmax_scale: float,
) -> np.ndarray:
    """Execute standard unabsorbed MLA by decompressing `K` and `V` across all `L_kv` tokens."""
    k_nope = np.einsum("lc,hcd->lhd", kv_latent, w_uk)
    v_full = np.einsum("lc,hcv->lhv", kv_latent, w_uv)

    scores = (
        np.einsum("shd,lhd->shl", q_nope, k_nope) + np.einsum("shr,lr->shl", q_pe, k_pe)
    ) * softmax_scale
    scores_shifted = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores_shifted)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return np.einsum("shl,lhv->shv", probs, v_full)


def plan_flashmla_split_kv(
    batch_seqs: int,
    kv_len: int,
    *,
    num_compute_units: int = 104,
    kv_tile_tokens: int = 64,
    query_head_groups_per_seq: int = 2,
) -> tuple[int, float]:
    """Choose Split-KV factor minimizing wave tail bubbles across `num_compute_units`."""
    total_kv_tiles = max(1, math.ceil(kv_len / kv_tile_tokens))
    base_ctas = batch_seqs * query_head_groups_per_seq
    best_splits = 1
    best_effective_waves = float("inf")

    for splits in range(1, min(total_kv_tiles, 32) + 1):
        ctas = base_ctas * splits
        waves = math.ceil(ctas / num_compute_units)
        tiles_per_split = math.ceil(total_kv_tiles / splits)
        cost = float(waves * tiles_per_split) + 0.15 * float(splits - 1)
        if cost < best_effective_waves:
            best_effective_waves = cost
            best_splits = splits

    total_ctas = base_ctas * best_splits
    wave_efficiency = total_ctas / float(
        math.ceil(total_ctas / num_compute_units) * num_compute_units
    )
    return best_splits, wave_efficiency
