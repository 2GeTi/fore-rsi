<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Orthogonal Hadamard Rotations and Hessian-Weighted Block Quantization Suppress Activation Outliers Without Runtime Overhead

Uniform 4-bit and 8-bit quantization collapses when a handful of systematic activation channels carry magnitudes 20 to 100 times larger than the tensor RMS, forcing block scales to waste dynamic range on rare spikes. Rotating residual streams by normalized Walsh-Hadamard matrices absorbs channel outliers into weights offline while Cholesky-Hessian column updates and 128-element micro-block scaling preserve logit KL fidelity down to 4-bit weights and 8-bit activations.

## Motivation

Transformer hidden states develop extreme channel-aligned activation outliers once model scale exceeds roughly 6 billion parameters [5]. Specific feature dimensions fire consistently at magnitudes $\|X_{:, j^*}\|_\infty \ge 50 \cdot \mathrm{RMS}(X)$ across tokens and prompts. When a linear layer quantizes activations $X \in \mathbb{R}^{M \times d}$ and weights $W \in \mathbb{R}^{d_{\text{out}} \times d}$ under a shared per-token or per-block scale $\Delta_X = \|x\|_\infty / Q_{\max}$, a single outlier coordinate stretches $\Delta_X$ by $50\times$ and crushes the remaining normal coordinates into two or three discrete quantization levels near zero [1].

Per-channel weight scaling (W4A16) isolates weight column variance yet fails on W4A4 and W8A8 Tensor-Core matrix multiplications because hardware integer and FP8 MMA instructions require reductions along the inner dimension $d$ to share a common scale per reduction tile [4]. Diagonal SmoothQuant migration ($\tilde{X} = X \mathrm{diag}(s)^{-1}$, $\tilde{W} = W \mathrm{diag}(s)$) [5] balances moderate INT8 spikes, yet breaks down at 4 bits whenever both $X_{:, j^*}$ and $W_{:, j^*}$ peak on the same channel [1, 2].

## Applicability

Apply offline orthogonal Hadamard rotation [1, 2] fused across RMSNorm residual boundaries whenever deploying W4A4, W4A8, or coarse-grained W8A8 kernels, and pair it with damped Cholesky-GPTQ weight compensation [3] plus `(1, 128)` activation by `(128, 128)` weight tile scaling [4]:

```text
Offline checkpoint prep  --> Fuse RMSNorm gamma into W_in, multiply W_in @ H and H^T @ W_out
                         --> Calibrate damped Hessian G = (2/N_cal) X_rot^T X_rot + lambda * I
                         --> Run Cholesky-GPTQ block error compensation across 128-column groups
Online forward pass      --> Residual stays in rotated basis (0 runtime cost on Q/K/V/Up/Gate)
                         --> Fast Walsh-Hadamard O(d log d) only on non-residual Down_proj input
```

Skip runtime online Hadamard transforms on layers where hardware natively supports 32-element microscaling (MXFP8 or NVFP4 hardware scale factors) and measured teacher-forced forward KL divergence already sits below $2 \times 10^{-3}$.

## Principles and Analysis

### Incoherence via Normalized Walsh-Hadamard Rotation

For any power-of-two dimension $d = 2^m$, the normalized Sylvester-Hadamard matrix $H \in \{-1/\sqrt{d}, +1/\sqrt{d}\}^{d \times d}$ satisfies $H^\top = H$ and $H^2 = I_d$. Rotating activations and weights together leaves the bilinear inner product invariant [1]:

$$
Y = X W^\top = (X H)(H^\top W^\top) = \tilde{X} \tilde{W}^\top
$$

Consider an activation row $x = A e_{j^*} + \xi$ containing one extreme outlier spike of magnitude $A$ alongside sub-Gaussian background entries $\xi_i \sim \mathcal{N}(0, \sigma^2)$. Before rotation, the quantization crest factor reaches $\|x\|_\infty / (\|x\|_2 / \sqrt{d}) \approx \sqrt{d}$ when $A \gg \sigma \sqrt{d}$. Multiplying by $H$ preceded by Rademacher sign flips $D \in \{\pm 1\}^d$ turns each output coordinate $\tilde{x}_k = \sum_{i=1}^d D_i x_i H_{i, k}$ into a bounded Rademacher sum obeying Hoeffding's sub-Gaussian tail bound [1]:

$$
\Pr\left(|\tilde{x}_k| > t \frac{\|x\|_2}{\sqrt{d}}\right) \le 2 \exp\left(-\frac{t^2}{2}\right) \implies \mathbb{E}\left[\|\tilde{x}\|_\infty\right] \le \sqrt{2 \ln(2 d)} \, \frac{\|x\|_2}{\sqrt{d}}
$$

At $d = 4096$, rotation collapses worst-case crest factor from $\sqrt{4096} = 64.0$ down to $\sqrt{2 \ln 8192} \approx 4.25$, recovering nearly 4 bits ($\log_2(64 / 4.25) \approx 3.91$ bits) of effective dynamic range across every channel. Because RMSNorm depends solely on Euclidean norm $\|x\|_2 = \|x H\|_2$:

$$
\mathrm{RMSNorm}(x; \gamma) W_{\text{in}}^\top = \frac{x H}{\|x H\|_2 / \sqrt{d}} \left(H^\top \mathrm{diag}(\gamma) W_{\text{in}}^\top\right)
$$

Keeping the residual stream permanently in the rotated basis fuses $H$ into embedding, projection, and output-head weights offline with zero runtime arithmetic on attention and FFN entry projections [1, 2].

### Damped Cholesky-GPTQ Error Compensation Within 128-Column Micro-Blocks

Given rotated calibration activations $\tilde{X} \in \mathbb{R}^{N_{\text{cal}} \times d}$, minimizing layer output reconstruction error $\|\tilde{X} \tilde{W}^\top - \tilde{X} \hat{W}^\top\|_F^2$ decouples row by row with damped Hessian $G = \frac{2}{N_{\text{cal}}} \tilde{X}^\top \tilde{X} + \lambda I_d$, where $\lambda = \eta \cdot \frac{1}{d}\mathrm{tr}(\frac{2}{N_{\text{cal}}}\tilde{X}^\top \tilde{X})$ regularizes rank-deficient directions [3]. Factoring $G^{-1} = U^\top U$ via upper-triangular Cholesky factor $U = \mathrm{chol}(G^{-1})^\top$ [3], quantizing column $j$ to $\hat{W}_{:, j} = \mathrm{quant}(\tilde{W}_{:, j})$ yields scaled residual $e_j = (\tilde{W}_{:, j} - \hat{W}_{:, j}) / U_{j, j}$ and updates remaining columns $k > j$ simultaneously:

$$
\tilde{W}_{:, j+1:d} \leftarrow \tilde{W}_{:, j+1:d} - e_j \, U_{j, j+1:d}
$$

## Method and Implementation

The companion directory packages the $O(d \log d)$ Sylvester Walsh-Hadamard transform, RMSNorm-fused offline weight rotator, and 128-group Cholesky-GPTQ quantizer in [hadamard_gptq.py](./outlier-rotation-and-hessian-aware-block-quantization/hadamard_gptq.py) alongside its sub-second falsification probe in [verify_probe.py](./outlier-rotation-and-hessian-aware-block-quantization/verify_probe.py). The fast Walsh-Hadamard butterfly and Cholesky-GPTQ column loop run in pure NumPy [1, 3]:

```python
from __future__ import annotations

import numpy as np


def fast_walsh_hadamard(matrix: np.ndarray) -> np.ndarray:
    """Apply normalized orthogonal Sylvester Walsh-Hadamard transform along the last axis."""
    n_cols = matrix.shape[-1]
    out = np.array(matrix, dtype=np.float64, copy=True)
    step = 1
    while step < n_cols:
        reshaped = out.reshape(*out.shape[:-1], n_cols // (2 * step), 2, step)
        left, right = reshaped[..., 0, :].copy(), reshaped[..., 1, :].copy()
        reshaped[..., 0, :] = left + right
        reshaped[..., 1, :] = left - right
        step *= 2
    return out / np.sqrt(float(n_cols))


def gptq_quantize_group128(
    weights: np.ndarray,
    x_cal: np.ndarray,
    *,
    bits: int = 4,
    group_size: int = 128,
    damp_ratio: float = 0.02,
) -> np.ndarray:
    """Quantize `weights` with damped Cholesky-GPTQ compensation across `group_size` blocks."""
    in_dim = weights.shape[1]
    hess = (2.0 / float(x_cal.shape[0])) * (x_cal.T @ x_cal)
    hess[np.diag_indices_from(hess)] += damp_ratio * max(float(np.mean(np.diag(hess))), 1e-12)
    u_inv = np.linalg.cholesky(np.linalg.inv(hess)).T
    w_work, w_q = weights.astype(np.float64).copy(), np.zeros_like(weights, dtype=np.float64)
    q_max = float((1 << (bits - 1)) - 1)
    for g0 in range(0, in_dim, group_size):
        scales = np.maximum(np.max(np.abs(w_work[:, g0 : g0 + group_size]), axis=1, keepdims=True), 1e-12) / q_max
        for col in range(g0, g0 + group_size):
            w_col = w_work[:, col : col + 1]
            q_col = np.clip(np.round(w_col / scales), -q_max, q_max) * scales
            w_q[:, col : col + 1] = q_col
            if col + 1 < in_dim:
                w_work[:, col + 1 :] -= ((w_col - q_col) / max(float(u_inv[col, col]), 1e-12)) * u_inv[col : col + 1, col + 1 :]
    return w_q
```

Run the standalone falsification probe to confirm $>3\times$ crest-factor suppression on 55x channel outliers, monotonic W4A4 Frobenius error reduction from naive RTN to Hadamard-RTN to Hadamard-GPTQ (`group_size=128`), and catastrophic overfitting under undamped rank-deficient calibration ($N_{\text{cal}} = 16 < d = 128$):

```bash
python3 knowledge/inference/quantization/outlier-rotation-and-hessian-aware-block-quantization/verify_probe.py
```

## Experimental Setup

QuaRot [1] evaluated end-to-end 4-bit weights, activations, and KV caches across Llama-2 (7B, 13B, 70B) and Mistral-7B using 128 WikiText-2 sequences of 2,048 tokens ($N_{\text{cal}} = 262\,144$ token vectors). SpinQuant [2] replaced fixed Hadamard residual rotations with Stiefel-manifold learned orthogonal rotations trained on 800 calibration samples. DeepSeek-V3 [4] validated `(1, 128)` token-tile FP8 activations paired with `(128, 128)` weight blocks across 671B MoE serving.

### Baseline Credibility and Conditional Premises

Two hidden premises govern low-bit rotation claims. First, WikiText-2 perplexity tolerates tail logit shifts far more gently than 32K multi-step math or code generation, where a single mis-quantized `Down_proj` spike flips reasoning trajectories; verify candidate quantized checkpoints via teacher-forced forward KL divergence ([critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md)) on target-domain prompts. Second, QuaRot fuses residual Hadamard $R_1$ at zero runtime cost into attention and FFN input projections; however, FFN `Down_proj` follows an elementwise `SiLU` product that does not commute with $H$ [1], requiring one online fast Walsh-Hadamard kernel per layer unless that projection runs at W8A8 or FP8 block scale [4].

## Results and Boundaries

Combining Hadamard outlier spreading with damped Cholesky-GPTQ at `group_size=128` turns unstable 4-bit uniform quantization into practical serving precision:

| Quantization Scheme ($d = 128$, `group_size=128`, 55x Spikes) | Crest Factor $\|x\|_\infty / \mathrm{RMS}$ | Held-Out W4A4 Output Rel. Error | Runtime Extra Compute |
| --- | --- | --- | --- |
| Naive W4A4 Round-to-Nearest (RTN) | $>7.5$ | 0.45 to 0.65 (diverged) | 0 FLOPs |
| Hadamard Rotation + W4A4 RTN [1] | $<2.5$ | 0.13 to 0.16 | 0 on residual; $O(d \log d)$ on `Down_proj` |
| Hadamard Rotation + Damped W4A4 GPTQ [1, 3] | $<2.5$ | 0.10 to 0.13 | 0 extra over Hadamard-RTN |
| Undamped GPTQ ($N_{\text{cal}} = 16 < d$, counterexample) | $<2.5$ | $>0.30$ (overfit collapse) | Ill-conditioned $G^{-1}$ noise amplification |

### Crossover Between Static Activation Scales and Dynamic Per-Tile Scales

Static offline activation scales save one per-token `absmax` reduction pass yet clip outliers whenever live inputs contain token patterns absent from calibration prompts. Once `absmax` and scale division fuse into the preceding RMSNorm or gated-SiLU epilogue ([layout-aware-operator-fusion-and-persistent-tile-scheduling](../kernel-design/layout-aware-operator-fusion-and-persistent-tile-scheduling.md)), dynamic per-token $1 \times 128$ micro-block scaling [4] adds under 1% wall-clock latency while eliminating static activation clipping completely.

## Pitfalls and Troubleshooting

### Rotating Pre-RoPE Queries and Keys Without Commuting Through RoPE

Rotary Position Embeddings apply block-diagonal $2 \times 2$ planar rotations that do not commute with a full-head Hadamard matrix $H_{d_h}$. Fusing $H_{d_h}$ into $W_Q$ and $W_K$ prior to RoPE scrambles frequency pairs and destroys positional attention [1, 2]. Absorb residual $H_d$ strictly on the input side of $W_Q, W_K, W_V$ ($W_Q \leftarrow W_Q H_d$), and apply head-wise Hadamard rotation strictly downstream of RoPE on both queries and cached keys when quantizing the KV cache to 4 bits [1].

### Running GPTQ on Fewer Calibration Tokens Than Hidden Dimension $d$

When routed token count $N_{\text{cal}}$ on a rare MoE expert falls near or below $d$ ($d = 7168$), empirical Hessian $\tilde{X}^\top \tilde{X}$ has thousands of near-zero eigenvalues; inverting it under weak damping ($\eta < 10^{-4}$) amplifies calibration noise worse than plain RTN. Require $N_{\text{cal}} \ge 8 d$ tokens per quantized matrix or fall back to RTN / strong damping ($\eta \ge 0.05$) on starved experts.

### Reopening Unrotated FP8 / MXFP4 When Hardware Micro-Blocks Reach 32 Elements

Avoid inserting online runtime Walsh-Hadamard kernels blindly on architectures equipped with native MXFP8 or NVFP4 32-element block-scale Tensor Cores until a teacher-forced KL probe measures `Down_proj` sensitivity. A 32-element scaling group already caps worst-case crest factor at $\sqrt{32} \approx 5.66$ without online transforms.

## Related Work

Xiao et al. [5] migrated channel scales diagonally without changing basis in SmoothQuant; Frantar et al. [3] introduced Cholesky-Hessian column compensation in GPTQ; Ashkboos et al. [1] and Liu et al. [2] proved orthogonal Hadamard and Stiefel rotations suppress activation and KV outliers jointly; and DeepSeek-V3 [4] scaled `(1, 128)` by `(128, 128)` fine-grained FP8 tiles in DeepGEMM.

Within `knowledge/inference/`, fuse dynamic `(1, 128)` scale computation into producer epilogues via [layout-aware-operator-fusion-and-persistent-tile-scheduling](../kernel-design/layout-aware-operator-fusion-and-persistent-tile-scheduling.md), match quantized KV cache tile layouts to absorbed MLA projections in [absorbed-mla-and-quantized-kv-layout-matching](../attention-state/absorbed-mla-and-quantized-kv-layout-matching.md), and gate every quantized checkpoint through [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md).

## References

- [1] Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman, "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs," Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Sections 3-4 and Tables 1-2. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
- [2] Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, and Tijmen Blankevoort, "SpinQuant: LLM Quantization with Learned Rotations," Proceedings of ICLR (2025), Section 3. [arXiv:2405.16406](https://arxiv.org/abs/2405.16406)
- [3] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers," Proceedings of ICLR (2023), Section 3.3 Equation 4. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
- [4] DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), Section 3.3 fine-grained `(1, 128)` and `(128, 128)` FP8 quantization, and DeepGEMM kernels. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437); [deepseek-ai/DeepGEMM@09e7d8e7 (sm90_fp8_gemm_1d2d.cuh)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- [5] Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han, "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models," Proceedings of ICML, PMLR Vol. 202, pp. 38087-38099 (2023). [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
