# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Offline Hadamard outlier rotation, damped Cholesky-GPTQ, and RoPE/exemption guards.

Pipeline:
    Raw (X, gamma, W) --> fuse RMSNorm gamma & Walsh-Hadamard H offline (0 runtime residual ops)
                      --> gptq_quantize_weights (reverse-Cholesky Hessian compensation + 128-groups)
                      --> audit_rope_hadamard_commutativity (rejects pre-RoPE head rotation)
                      --> audit_ignore_list_and_bf16_product_exactness (exempts router/indexer layers)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "IgnoreAndMantissaAudit",
    "QuantEvalReport",
    "RopeCommutativityAudit",
    "audit_ignore_list_and_bf16_product_exactness",
    "audit_rope_hadamard_commutativity",
    "evaluate_rotated_gptq_layer",
    "fast_walsh_hadamard",
    "gptq_quantize_weights",
]


@dataclass(frozen=True, slots=True)
class QuantEvalReport:
    """Fidelity comparison across naive RTN, Hadamard-RTN, and Hadamard-GPTQ."""

    rtn_rel_frob_error: float
    hadamard_rtn_rel_frob_error: float
    hadamard_gptq_rel_frob_error: float
    undamped_rank_deficient_error: float
    pre_rotation_crest_factor: float
    post_rotation_crest_factor: float


@dataclass(frozen=True, slots=True)
class RopeCommutativityAudit:
    """Relative attention-score error comparing buggy pre-RoPE vs valid post-RoPE head Hadamard."""

    pre_rope_hadamard_rel_error: float
    post_rope_hadamard_rel_error: float


@dataclass(frozen=True, slots=True)
class IgnoreAndMantissaAudit:
    """Verification of `compression_config.ignore` layer exemption and BF16*BF16 FP32 exactness."""

    ignored_router_top1_flip_rate: float
    quantized_router_top1_flip_rate: float
    bf16_elementary_product_fp32_max_err: float


def evaluate_rotated_gptq_layer(
    x_cal: np.ndarray,
    x_eval: np.ndarray,
    rms_gamma: np.ndarray,
    w_in: np.ndarray,
    *,
    w_bits: int = 4,
    a_bits: int = 4,
    group_size: int = 128,
    damp_ratio: float = 0.02,
) -> QuantEvalReport:
    """Compare raw W4A4 RTN against RMSNorm-fused Hadamard rotation + Cholesky-GPTQ."""
    signs = _deterministic_rademacher_signs(x_cal.shape[1])

    x_eval_norm = _rmsnorm(x_eval, rms_gamma)
    y_ref = x_eval_norm @ w_in.T
    ref_norm = float(np.linalg.norm(y_ref))

    w_fused_raw = w_in * rms_gamma[None, :]
    x_eval_unit = _rmsnorm(x_eval, np.ones_like(rms_gamma))
    w_q_raw = _quantize_symmetric_groups(w_fused_raw, bits=w_bits, group_size=group_size)
    x_q_raw = _quantize_symmetric_groups(x_eval_unit, bits=a_bits, group_size=group_size)
    err_raw = float(np.linalg.norm(x_q_raw @ w_q_raw.T - y_ref)) / ref_norm

    x_cal_unit = _rmsnorm(x_cal, np.ones_like(rms_gamma))
    x_cal_rot = fast_walsh_hadamard(x_cal_unit * signs[None, :])
    x_eval_rot = fast_walsh_hadamard(x_eval_unit * signs[None, :])
    w_rot = fast_walsh_hadamard(w_fused_raw * signs[None, :])

    assert float(np.max(np.abs(x_eval_rot @ w_rot.T - y_ref))) < 1e-10

    w_q_had_rtn = _quantize_symmetric_groups(w_rot, bits=w_bits, group_size=group_size)
    x_q_eval_rot = _quantize_symmetric_groups(x_eval_rot, bits=a_bits, group_size=group_size)
    err_had_rtn = float(np.linalg.norm(x_q_eval_rot @ w_q_had_rtn.T - y_ref)) / ref_norm

    w_q_gptq = gptq_quantize_weights(
        w_rot, x_cal_rot, bits=w_bits, group_size=group_size, damp_ratio=damp_ratio
    )
    err_had_gptq = float(np.linalg.norm(x_q_eval_rot @ w_q_gptq.T - y_ref)) / ref_norm

    # Falsification counterexample: rank-deficient calibration (N_cal = 16 < d = 128) with weak damp
    x_cal_narrow = x_cal_rot[:16].copy()
    x_cal_narrow[:, 16:] *= 2e-2
    w_q_overfit = gptq_quantize_weights(
        w_rot, x_cal_narrow, bits=w_bits, group_size=group_size, damp_ratio=1e-5
    )
    err_overfit = float(np.linalg.norm(x_q_eval_rot @ w_q_overfit.T - y_ref)) / ref_norm

    pre_crest = float(
        np.mean(np.max(np.abs(x_eval_unit), axis=1) / np.sqrt(np.mean(x_eval_unit**2, axis=1)))
    )
    post_crest = float(
        np.mean(np.max(np.abs(x_eval_rot), axis=1) / np.sqrt(np.mean(x_eval_rot**2, axis=1)))
    )

    return QuantEvalReport(
        rtn_rel_frob_error=err_raw,
        hadamard_rtn_rel_frob_error=err_had_rtn,
        hadamard_gptq_rel_frob_error=err_had_gptq,
        undamped_rank_deficient_error=err_overfit,
        pre_rotation_crest_factor=pre_crest,
        post_rotation_crest_factor=post_crest,
    )


def audit_rope_hadamard_commutativity(
    seq_len: int = 32,
    head_dim: int = 64,
) -> RopeCommutativityAudit:
    """Prove that pre-RoPE head Hadamard scrambles attention scores while post-RoPE is exact."""
    rng = np.random.default_rng(71)
    q_raw = rng.normal(0.0, 1.0, size=(seq_len, head_dim))
    k_raw = rng.normal(0.0, 1.0, size=(seq_len, head_dim))
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    angles = pos * inv_freq[None, :]

    q_rope = _apply_planar_rope(q_raw, angles)
    k_rope = _apply_planar_rope(k_raw, angles)
    ref_scores = q_rope @ k_rope.T
    denom = max(float(np.linalg.norm(ref_scores)), 1e-12)

    # Buggy pre-RoPE fusion: rotate Q and K by H_dh BEFORE applying RoPE:
    q_pre = _apply_planar_rope(fast_walsh_hadamard(q_raw), angles)
    k_pre = _apply_planar_rope(fast_walsh_hadamard(k_raw), angles)
    pre_err = float(np.linalg.norm((q_pre @ k_pre.T) - ref_scores)) / denom

    # Valid post-RoPE rotation: apply RoPE first, then rotate both Q and K by H_dh:
    q_post = fast_walsh_hadamard(q_rope)
    k_post = fast_walsh_hadamard(k_rope)
    post_err = float(np.linalg.norm((q_post @ k_post.T) - ref_scores)) / denom
    return RopeCommutativityAudit(
        pre_rope_hadamard_rel_error=pre_err,
        post_rope_hadamard_rel_error=post_err,
    )


def audit_ignore_list_and_bf16_product_exactness(
    ignore_layers: Sequence[str] = ("model.layers.0.mlp.gate", "model.layers.0.self_attn.indexer"),
) -> IgnoreAndMantissaAudit:
    """Verify `compression_config.ignore` layer exemption and lossless BF16*BF16 products in FP32."""
    rng = np.random.default_rng(91)
    tokens = rng.normal(0.0, 1.0, size=(512, 64))
    router_w = rng.normal(0.0, 0.25, size=(256, 64))
    ref_top1 = np.argmax(tokens @ router_w.T, axis=1)

    layer_name = "model.layers.0.mlp.gate"
    kept_w = (
        router_w
        if layer_name in set(ignore_layers)
        else _quantize_symmetric_groups(router_w, bits=4, group_size=64)
    )
    forced_q_w = _quantize_symmetric_groups(router_w, bits=4, group_size=64)
    ignored_flip = float(np.mean(np.argmax(tokens @ kept_w.T, axis=1) != ref_top1))
    forced_flip = float(np.mean(np.argmax(tokens @ forced_q_w.T, axis=1) != ref_top1))

    # Truncate two matrices to exact BF16 grid (top 16 bits of IEEE-754 float32 -> 8-bit significand):
    a_f32 = rng.normal(0.0, 2.0, size=(128, 128)).astype(np.float32)
    b_f32 = rng.normal(0.0, 2.0, size=(128, 128)).astype(np.float32)
    a_bf16 = (a_f32.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    b_bf16 = (b_f32.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    prod_f32 = (a_bf16 * b_bf16).astype(np.float64)
    prod_f64 = a_bf16.astype(np.float64) * b_bf16.astype(np.float64)
    max_prod_err = float(np.max(np.abs(prod_f32 - prod_f64)))

    return IgnoreAndMantissaAudit(
        ignored_router_top1_flip_rate=ignored_flip,
        quantized_router_top1_flip_rate=forced_flip,
        bf16_elementary_product_fp32_max_err=max_prod_err,
    )


def fast_walsh_hadamard(matrix: np.ndarray) -> np.ndarray:
    """Apply normalized orthogonal Sylvester Walsh-Hadamard transform along the last axis."""
    n_cols = matrix.shape[-1]
    if n_cols <= 0 or (n_cols & (n_cols - 1)) != 0:
        raise ValueError(f"Walsh-Hadamard requires power-of-two last axis, got {n_cols}.")
    out = np.array(matrix, dtype=np.float64, copy=True)
    step = 1
    while step < n_cols:
        reshaped = out.reshape(*out.shape[:-1], n_cols // (2 * step), 2, step)
        left = reshaped[..., 0, :].copy()
        right = reshaped[..., 1, :].copy()
        reshaped[..., 0, :] = left + right
        reshaped[..., 1, :] = left - right
        step *= 2
    return out / np.sqrt(float(n_cols))


def gptq_quantize_weights(
    weights: np.ndarray,
    x_cal: np.ndarray,
    *,
    bits: int = 4,
    group_size: int = 128,
    damp_ratio: float = 0.02,
) -> np.ndarray:
    """Quantize `weights` row-parallel via Cholesky-GPTQ Hessian error compensation."""
    _out_dim, in_dim = weights.shape
    if in_dim % group_size != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by group_size={group_size}.")

    hess = (2.0 / float(x_cal.shape[0])) * (x_cal.T @ x_cal)
    mean_diag = float(np.mean(np.diag(hess)))
    hess[np.diag_indices_from(hess)] += damp_ratio * max(mean_diag, 1e-12)

    hess_inv = np.linalg.inv(hess)
    upper_inv_factor = np.linalg.cholesky(hess_inv).T

    w_work = np.array(weights, dtype=np.float64, copy=True)
    w_quant = np.zeros_like(w_work)
    q_max = float((1 << (bits - 1)) - 1)

    for g_start in range(0, in_dim, group_size):
        g_end = g_start + group_size
        group_abs_max = np.maximum(
            np.max(np.abs(w_work[:, g_start:g_end]), axis=1, keepdims=True), 1e-12
        )
        scales = group_abs_max / q_max
        for col in range(g_start, g_end):
            w_col = w_work[:, col : col + 1]
            q_col = np.clip(np.round(w_col / scales), -q_max, q_max) * scales
            w_quant[:, col : col + 1] = q_col
            diag_u = float(upper_inv_factor[col, col])
            err_scaled = (w_col - q_col) / max(diag_u, 1e-12)
            if col + 1 < in_dim:
                w_work[:, col + 1 :] -= err_scaled * upper_inv_factor[col : col + 1, col + 1 :]
    return w_quant


def _apply_planar_rope(vec: np.ndarray, angles: np.ndarray) -> np.ndarray:
    pairs = vec.reshape(*vec.shape[:-1], -1, 2)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    out = np.empty_like(pairs, dtype=np.float64)
    out[..., 0] = pairs[..., 0] * cos_a - pairs[..., 1] * sin_a
    out[..., 1] = pairs[..., 0] * sin_a + pairs[..., 1] * cos_a
    return out.reshape(vec.shape)


def _quantize_symmetric_groups(tensor: np.ndarray, *, bits: int, group_size: int) -> np.ndarray:
    q_max = float((1 << (bits - 1)) - 1)
    rows, cols = tensor.shape
    grouped = tensor.reshape(rows, cols // group_size, group_size)
    scales = np.maximum(np.max(np.abs(grouped), axis=-1, keepdims=True), 1e-12) / q_max
    quant = np.clip(np.round(grouped / scales), -q_max, q_max) * scales
    return quant.reshape(rows, cols)


def _rmsnorm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * gamma[None, :]


def _deterministic_rademacher_signs(dim: int) -> np.ndarray:
    rng = np.random.default_rng(202604)
    return rng.choice(np.array([-1.0, 1.0]), size=dim)
