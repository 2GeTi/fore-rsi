<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Orthogonal Hadamard Rotations and Hessian-Weighted Block Quantization Suppress Activation Outliers Without Runtime Overhead

Uniform 4-bit and 8-bit quantization collapses when systematic activation channels carry magnitudes 20 to 100 times larger than the tensor RMS, forcing block scales to waste dynamic range on rare spikes. Rotating residual streams by normalized Walsh-Hadamard matrices absorbs channel outliers into weights offline while damped Cholesky-Hessian column updates and 128-element micro-block scaling preserve logit KL fidelity down to 4-bit weights and 8-bit activations.

## Background and Motivation

Transformer hidden states develop extreme channel-aligned activation outliers once model scale exceeds roughly 6 billion parameters [5]. Specific feature dimensions fire consistently at magnitudes $\|X_{:, j^*}\|_\infty \ge 50 \cdot \mathrm{RMS}(X)$ across tokens and prompts. When a linear layer quantizes activations $X \in \mathbb{R}^{M \times d}$ and weights $W \in \mathbb{R}^{d_{\text{out}} \times d}$ under a shared per-token or per-block scale $\Delta_X = \|x\|_\infty / Q_{\max}$, a single outlier coordinate stretches $\Delta_X$ by $50\times$ and crushes normal coordinates into two or three discrete quantization levels near zero [1].

Per-channel weight scaling (W4A16) isolates weight column variance yet fails on W4A4 and W8A8 matrix-multiply engines because integer and FP8 MMA instructions require reductions along inner dimension $d$ to share a common scale per reduction tile [4]. Diagonal SmoothQuant migration ($\tilde{X} = X \mathrm{diag}(s)^{-1}$, $\tilde{W} = W \mathrm{diag}(s)$) [5] balances moderate INT8 spikes, yet breaks down at 4 bits whenever both $X_{:, j^*}$ and $W_{:, j^*}$ peak on the same channel [1, 2].

## Applicability

Apply offline orthogonal Hadamard rotation [1, 2] fused across RMSNorm residual boundaries together with damped Cholesky-GPTQ weight compensation [3] and `(1, 128)` by `(128, 128)` micro-block scaling [4] across three explicit tiers:

- Universal mechanism invariants: for any orthogonal matrix $H$ ($H^\top H = I_d$), bilinear projections obey $(X H)(W H)^\top = X W^\top$ and Euclidean RMSNorm obeys $\|x H\|_2 = \|x\|_2$, allowing residual-basis Hadamard rotations to absorb offline into embedding, entry, and exit weights at zero runtime arithmetic while collapsing worst-case crest factor from $\sqrt{d}$ to $\sqrt{2 \ln(2 d)}$ [1]. Because planar $2 \times 2$ RoPE rotations do not commute with full-head Hadamard matrices, head-wise KV rotations apply strictly post-RoPE, and layers listed in `compression_config.ignore` (such as MoE routers, shared norms, or sparse indexers) remain unquantized.
- Cross-architecture and fabric recalibration: align block-scale tile dimensions (`group_size = 128` vs 32-element MXFP8/NVFP4 hardware microscaling) to native matrix-core instruction granules [4]. When an online fast Walsh-Hadamard transform runs on non-residual `Down_proj` or post-RoPE heads ($d_h = 64$ or $128$), pack multiple heads per threadblock (2 warps on 32-lane warp GPUs or 1 to 2 wavefronts on 64-lane wavefront GPUs) so register butterfly exchanges fill full SIMD widths without half-empty warps.
- Workload provenance and bounded empirical scope: validated on Llama-2 (7B to 70B) and Mistral-7B W4A4 QuaRot/SpinQuant benchmarks [1, 2], DeepSeek-V3 671B `(1, 128) x (128, 128)` FP8 serving [4], and BF16/FP8 hybrid MoE deployments where offline merged projections derived from 16-bit-origin checkpoints keep intermediate FP32 products lossless before final target-format quantization.

```text
Offline checkpoint prep  --> Respect compression_config.ignore (routers, norms, sparse indexers)
                         --> Fuse RMSNorm gamma into W_in in FP64/FP32, multiply W_in @ H and H^T @ W_out
                         --> Calibrate damped Hessian G = (2/N_cal) X_rot^T X_rot + lambda * I
                         --> Run Cholesky-GPTQ block error compensation across 128-column groups
Online forward pass      --> Residual stays in rotated basis (0 runtime cost on Q/K/V/Up/Gate)
                         --> Multi-head fast Walsh-Hadamard O(d log d) only on Down_proj / post-RoPE KV
```

## Principles and Analysis

### Incoherence via Normalized Walsh-Hadamard Rotation and RoPE Non-Commutativity

For any power-of-two dimension $d = 2^m$, the normalized Sylvester-Hadamard matrix $H \in \{-1/\sqrt{d}, +1/\sqrt{d}\}^{d \times d}$ satisfies $H^\top = H$ and $H^2 = I_d$, leaving $Y = X W^\top = (X H)(H^\top W^\top)$ invariant [1]. Preceding $H$ by deterministic Rademacher sign flips $D \in \{\pm 1\}^d$ turns each rotated coordinate $\tilde{x}_k = \sum_{i=1}^d D_i x_i H_{i, k}$ into a bounded Rademacher sum obeying Hoeffding's sub-Gaussian bound [1]:

$$
\Pr\left(|\tilde{x}_k| > t \frac{\|x\|_2}{\sqrt{d}}\right) \le 2 \exp\left(-\frac{t^2}{2}\right) \implies \mathbb{E}\left[\|\tilde{x}\|_\infty\right] \le \sqrt{2 \ln(2 d)} \, \frac{\|x\|_2}{\sqrt{d}}
$$

At $d = 4096$, rotation drops worst-case crest factor from $\sqrt{4096} = 64.0$ down to $\sqrt{2 \ln 8192} \approx 4.25$, recovering $\log_2(64 / 4.25) \approx 3.91$ bits of dynamic range across every channel while commuting cleanly through Euclidean RMSNorm:

$$
\mathrm{RMSNorm}(x; \gamma) W_{\text{in}}^\top = \frac{x H}{\|x H\|_2 / \sqrt{d}} \left(H^\top \mathrm{diag}(\gamma) W_{\text{in}}^\top\right)
$$

By contrast, Rotary Position Embedding $R_\theta = \bigoplus_{m=1}^{d_h / 2} \bigl[\begin{smallmatrix}\cos\theta_m & -\sin\theta_m \\ \sin\theta_m & \cos\theta_m\end{smallmatrix}\bigr]$ does not commute with $H_{d_h}$ ($H_{d_h} R_\theta \ne R_\theta H_{d_h}$): fusing $H_{d_h}$ into $W_Q$ and $W_K$ ahead of RoPE yields $(R_{\theta_t} H_{d_h} q)^\top (R_{\theta_s} H_{d_h} k) = q^\top (H_{d_h} R_{\theta_{s-t}} H_{d_h}) k \ne q^\top R_{\theta_{s-t}} k$, scrambling positional phases [1]. Head-wise Hadamard rotation for 4-bit KV quantization must execute strictly after RoPE on both queries and keys.

### Damped Cholesky-GPTQ Compensation and 16-Bit-Origin Mantissa Conservation

Given rotated calibration activations $\tilde{X} \in \mathbb{R}^{N_{\text{cal}} \times d}$, minimizing $\|\tilde{X} \tilde{W}^\top - \tilde{X} \hat{W}^\top\|_F^2$ uses damped Hessian $G = \frac{2}{N_{\text{cal}}} \tilde{X}^\top \tilde{X} + \lambda I_d$ with $\lambda = \eta \cdot \frac{1}{d}\mathrm{tr}(\frac{2}{N_{\text{cal}}}\tilde{X}^\top \tilde{X})$ [3]. Factoring $G^{-1} = U^\top U$ via upper-triangular $U = \mathrm{chol}(G^{-1})^\top$, quantizing column $j$ to $\hat{W}_{:, j}$ produces scaled error $e_j = (\tilde{W}_{:, j} - \hat{W}_{:, j}) / U_{j, j}$ and updates remaining columns $k > j$ via $\tilde{W}_{:, j+1:d} \leftarrow \tilde{W}_{:, j+1:d} - e_j U_{j, j+1:d}$ [3].

When merging or rotating two 16-bit-origin matrices offline (such as absorbed MLA weight pairs or RMSNorm-scaled weights where BF16 carries 8 significand bits and FP16 carries 11 significand bits), each elementary product requires $8 + 8 = 16$ or $11 + 11 = 22$ significand bits, fitting inside IEEE-754 FP32's 24-bit significand with zero product rounding loss; accumulate sums in FP64/FP32 and quantize directly to the target block format without intermediate BF16 round-trips.

## Method and Implementation

The companion directory packages the fast Sylvester Walsh-Hadamard transform, damped 128-group Cholesky-GPTQ quantizer, pre-RoPE vs post-RoPE non-commutativity auditor, and `compression_config.ignore` exemption guard in [code_refs.md](./outlier-rotation-and-hessian-aware-block-quantization/code_refs.md), [hadamard_gptq.py](./outlier-rotation-and-hessian-aware-block-quantization/hadamard_gptq.py), and [verify_probe.py](./outlier-rotation-and-hessian-aware-block-quantization/verify_probe.py). The RoPE commutativity check and fast Walsh-Hadamard transform are shown below:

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


def apply_planar_rope(vec: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Apply 2x2 planar RoPE rotation across `[..., d_head]` given `[d_head // 2]` angles."""
    pairs = vec.reshape(*vec.shape[:-1], -1, 2)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    out = np.empty_like(pairs, dtype=np.float64)
    out[..., 0] = pairs[..., 0] * cos_a - pairs[..., 1] * sin_a
    out[..., 1] = pairs[..., 0] * sin_a + pairs[..., 1] * cos_a
    return out.reshape(vec.shape)
```

Run the standalone falsification probe to confirm $>3\times$ crest-factor suppression on 55x channel spikes, monotonic W4A4 error reduction from RTN to Hadamard-RTN to Hadamard-GPTQ, rank-deficient undamped overfitting ($N_{\text{cal}} = 16 < d = 128$), pre-RoPE Hadamard phase corruption vs post-RoPE exactness, and `ignore` layer preservation:

```bash
python3 -B knowledge/inference/quantization/outlier-rotation-and-hessian-aware-block-quantization/verify_probe.py
```

## Experimental Setup

QuaRot [1] evaluated 4-bit weights, activations, and KV caches across Llama-2 (7B, 13B, 70B) and Mistral-7B on 128 WikiText-2 sequences of 2,048 tokens ($N_{\text{cal}} = 262\,144$ vectors). SpinQuant [2] trained Stiefel-manifold orthogonal residual rotations on 800 samples, while DeepSeek-V3 [4] deployed `(1, 128)` activation tiles paired with `(128, 128)` FP8 weight blocks across 671B MoE layers while keeping sensitive router and norm layers in full precision.

### Baseline Credibility and Conditional Premises

Two hidden premises govern low-bit rotation claims. First, WikiText-2 perplexity masks tail logit shifts that derail 32K math or tool-use chains; always certify quantized checkpoints with joint `(mean_kl, p99_kl, max_kl)` teacher-forced KL gates ([critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md)). Second, FFN `Down_proj` sits downstream of an elementwise gated-SiLU product that does not commute with $H$ [1], requiring either one online fast Walsh-Hadamard transform per layer or `(1, 128) x (128, 128)` W8A8/FP8 micro-block scaling [4].

## Results and Boundaries

Combining Hadamard outlier spreading with damped Cholesky-GPTQ at `group_size=128` stabilizes 4-bit and 8-bit serving across three boundary tiers:

| Quantization & Rotation Configuration ($d = 128$, 55x Spikes) | Crest Factor $\|x\|_\infty / \mathrm{RMS}$ | Held-Out Output Rel. Error | Positional & Calibration Integrity |
| --- | --- | --- | --- |
| Naive W4A4 Round-to-Nearest (RTN) | $>7.5$ | 0.45 to 0.65 | Diverged on outlier channels |
| Pre-RoPE head Hadamard fusion (counterexample) | $<2.5$ | $>0.50$ on attention scores | Scrambles relative RoPE phase angles |
| Undamped GPTQ ($N_{\text{cal}} = 16 < d$, counterexample) | $<2.5$ | $>0.30$ | Rank-deficient $G^{-1}$ noise blow-up |
| Post-RoPE / Residual Hadamard + Damped W4A4 GPTQ [1, 3] | $<2.5$ | 0.10 to 0.13 | Exact RoPE inner product, 0 residual FLOPs |

### Universal, Cross-Architecture, and Workload Boundaries

- Universal invariant boundaries: fusing dynamic per-token `(1, 128)` `absmax` scale computation directly into the preceding RMSNorm or gated-SiLU epilogue ([layout-aware-operator-fusion-and-persistent-tile-scheduling](../kernel-design/layout-aware-operator-fusion-and-persistent-tile-scheduling.md)) eliminates static calibration clipping at under 1% latency cost [4].
- Cross-architecture and fabric boundaries: on architectures equipped with native 32-element hardware microscaling (MXFP8 or NVFP4), a 32-element tile already bounds worst-case crest factor to $\sqrt{32} \approx 5.66$; skip online `Down_proj` Hadamard kernels whenever teacher-forced KL already sits below $2 \times 10^{-3}$.
- Observed workload regimes: on 256-expert MoE models where rare experts receive fewer calibration tokens than hidden width $d = 7168$, require $N_{\text{cal}} \ge 8 d$ tokens per expert or raise Hessian damping $\eta \ge 0.05$ (falling back to rotated RTN on starved experts) and respect `compression_config.ignore` exemptions verbatim.

## Pitfalls and Troubleshooting

### Rotating Pre-RoPE Queries and Keys Without Commuting Through RoPE

Fusing head-wise $H_{d_h}$ into $W_Q$ and $W_K$ ahead of RoPE destroys relative-position dot products [1, 2]. Absorb full-residual $H_d$ strictly on the input side of $W_Q, W_K, W_V$ ($W_Q \leftarrow W_Q H_d$), and apply head-wise $H_{d_h}$ strictly downstream of RoPE when quantizing cached keys.

### Quantizing Exempt Router, Norm, or Sparse-Indexer Layers

Ignoring `compression_config.ignore` entries in checkpoint configs and forcing 4-bit or FP8 block quantization onto MoE router gates (`gate.weight`) or sparse attention indexers flips top-$k$ expert/page selection across layers. Parse and enforce layer exemption lists before weight quantization or fused weight loading.

### Running Weakly Damped GPTQ on Starved MoE Experts

When routed calibration tokens $N_{\text{cal}} < d$, empirical Hessian $\tilde{X}^\top \tilde{X}$ is singular; inverting it at $\eta = 10^{-5}$ amplifies noise far worse than plain RTN. Enforce $\eta \ge 0.02$ with $N_{\text{cal}} \ge 8 d$, or fall back to rotated RTN when expert token counts fall short.

## Related Work

Xiao et al. [5] migrated channel scales diagonally in SmoothQuant; Frantar et al. [3] introduced Cholesky-Hessian column compensation in GPTQ; Ashkboos et al. [1] and Liu et al. [2] proved orthogonal Hadamard and Stiefel rotations suppress activation and KV outliers jointly; and DeepSeek-V3 [4] scaled `(1, 128)` by `(128, 128)` fine-grained FP8 tiles.

Within `knowledge/inference/`, fuse dynamic `(1, 128)` scale epilogues via [layout-aware-operator-fusion-and-persistent-tile-scheduling](../kernel-design/layout-aware-operator-fusion-and-persistent-tile-scheduling.md), match quantized KV layouts to absorbed MLA projections in [absorbed-mla-and-quantized-kv-layout-matching](../attention-state/absorbed-mla-and-quantized-kv-layout-matching.md), and gate quantized checkpoints through [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md).

## References

- [1] Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman, "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs," Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Sections 3-4 and Tables 1-2. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
- [2] Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, and Tijmen Blankevoort, "SpinQuant: LLM Quantization with Learned Rotations," Proceedings of ICLR (2025), Section 3. [arXiv:2405.16406](https://arxiv.org/abs/2405.16406)
- [3] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers," Proceedings of ICLR (2023), Section 3.3 Equation 4. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
- [4] DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), Section 3.3 fine-grained `(1, 128)` and `(128, 128)` FP8 quantization, and DeepGEMM kernels. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437); [deepseek-ai/DeepGEMM@09e7d8e7 (sm90_fp8_gemm_1d2d.cuh)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- [5] Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han, "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models," Proceedings of ICML, PMLR Vol. 202, pp. 38087-38099 (2023). [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
