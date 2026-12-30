<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Chunked WY Linear-Attention Updates, Asymmetric Mixed-Precision Verification, and Strided Checkpoints Scale Hybrid Models

Advancing recurrent linear-attention states token by token during prefill underutilizes GPU matrix engines by over 20x, while snapshotting recurrent state matrices at every prefix token or materializing full per-step speculative states exhausts HBM capacity and bandwidth. Factoring prefill blocks through chunkwise WY matrix products, pairing three-term BF16 Ozaki residual contractions with native IEEE FP32 closed-form coupling and compact rank-1 post-verification commits during speculative decode, and checkpointing prefix states at strided radix boundaries scale hybrid serving across hardware architectures without state OOMs or long-horizon numerical drift.

## Motivation

Hybrid language models such as Qwen3-Next, GLM-5, Kimi Linear, Jamba, Bamba, and Minimax-01 interleave 1 full softmax or Multi-head Latent Attention (MLA) layer with 3 to 7 linear-attention or gated delta-rule recurrent layers [1, 2, 3]. During single-token autoregressive decode, recurrent layers update a fixed-size per-head state matrix $S_t \in \mathbb{R}^{d_k \times d_v}$ occupying 2 to 8 MiB per layer across heads in $O(1)$ HBM reads rather than scanning $L_{\text{ctx}}$ historical KV tokens.

Three coupled bottlenecks surface immediately in production serving engines:

- Sequential prefill starvation: evaluating $S_t = g_t (I_{d_k} - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ one token at a time across an 8,192-token prompt launches 8,192 vector-matrix updates at arithmetic intensity $I \approx 1$ FLOP/byte, running 15x to 30x slower than dense GEMM prefill [1].
- Prefix and speculative state bloat: saving $S_t$ at every prompt token consumes hundreds of gigabytes per request, while writing $s_q = 1 + K$ full $d_k \times d_v$ intermediate states across 34 to 45 recurrent layers saturates decode HBM bandwidth.
- Cross-wavefront reduction and spill cliffs: forcing 1-D channel norms and dot products over $d_k = 128$ into a multi-wavefront Matrix-Core kernel triggers over a hundred cross-wavefront shared-memory barriers and exceeds per-CU register budgets.

## Applicability

Deploy chunkwise WY parallel prefill at chunk size $C = 64$ [1, 4], two-stage state-decoupled asymmetric mixed-precision WY speculative verification at $C = s_q$ with compact rank-1 post-verify state commits, and strided $J$-token prefix checkpoints across hybrid recurrent-attention serving engines:

```text
Prefill tokens [1..L]      --> C=64 chunked WY solve T=(I_C+L)^-1 + 2-stage pipelined GEMMs
                           --> Snapshot S_{k*J} strictly at J-token radix-page boundaries
Speculative verify (s_q)   --> Stage 1 (1-wavefront, 0-spill): early-close V conv + emit P & T
                           --> Stage 2 (4-wavefront): 3-term BF16 Ozaki H_0@P + IEEE FP32 Z@T
Post-verify state commit   --> Replay accepted rank-1 factors (k_t, d_t, u_t) via 128-bit uint4
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: compact WY prefill [1, 5], 1-D/2-D kernel decoupling, 3-term BF16 Ozaki $H_0 P$ [7] plus IEEE FP32 $Z T$, compact rank-1 commits, active-slot spill bounds, and strided checkpoints hold across CUDA, ROCm, MACA, SGLang, vLLM, and TensorRT-LLM.
- Tier 2 recalibrated parameters: probe compute-unit count $N_{\text{CU}}$ for the $\approx 3.7 \, N_{\text{CU}}$ Stage-1 `SPLIT_V` gate, register file size $R_{\text{VGPR}}$ for the 2-CTA/CU ceiling, L2 capacity $C_{\text{L2}}$ for active spill residency, and warp or wavefront width $W_{\text{lane}} \in \{32, 64\}$.
- Tier 3 backend specifics: invoke `tl.dot(..., input_precision="ieee")` where native FP32 matrix instructions exist, and inspect compiled fatbin metadata directly when Triton's Python `CompiledKernel.n_spills` wrapper omits spill counts.

## Principles and Analysis

### Chunkwise WY Factorization Turning Sequential Delta Updates Into Matrix Contractions

Consider one recurrent head updating state $S_t \in \mathbb{R}^{d_k \times d_v}$ with L2-normalized key $k_t \in \mathbb{R}^{d_k}$, value $v_t \in \mathbb{R}^{d_v}$, query $q_t \in \mathbb{R}^{d_k}$, decay gate $g_t \in (0, 1]$ with log-decay $\alpha_t = \ln g_t \le 0$ (or channelwise vector decay $d_t \in (0, 1]^{d_k}$), and learning rate $\beta_t \in (0, 2)$ [1, 2]. In scalar-decay notation, the rank-1 erasure operator $(I_{d_k} - \beta_t k_t k_t^\top)$ multiplies $S_{t-1}$ on the left:

$$
S_t = g_t \big(I_{d_k} - \beta_t k_t k_t^\top\big) S_{t-1} + \beta_t k_t v_t^\top, \qquad o_t = S_t^\top q_t \in \mathbb{R}^{d_v}
$$

Across a chunk of $C$ tokens with cumulative log-decay $\bar{\alpha}_i = \sum_{m=1}^i \alpha_m$ and causal decay mask $\Gamma_{i, j} = \mathbb{I}[i \ge j]\exp(\min(\bar{\alpha}_i - \bar{\alpha}_j, 0))$, stack $Q, K \in \mathbb{R}^{C \times d_k}$ and $V \in \mathbb{R}^{C \times d_v}$. Forming the strictly lower-triangular key-overlap matrix $L_{i, j} = \mathbb{I}[i > j]\,\beta_i (k_i^\top k_j)\Gamma_{i, j}$ and solving the unit lower-triangular system $M_{\text{WY}} = (I_C + L)^{-1} \in \mathbb{R}^{C \times C}$ via Bischof-Van Loan compact WY factorization [1, 5] converts all $C$ sequential updates from initial state $S_0 \in \mathbb{R}^{d_k \times d_v}$ into dense matrix products:

$$
W = M_{\text{WY}} \, \mathrm{diag}(\beta)\big(\mathrm{diag}(e^{\bar{\alpha}}) K\big), \qquad U_{\text{raw}} = M_{\text{WY}} \, \mathrm{diag}(\beta) V, \qquad V_{\text{eff}} = U_{\text{raw}} - W S_0
$$

$$
O_{\text{chunk}} = \big(\mathrm{diag}(e^{\bar{\alpha}}) Q\big) S_0 + \big((Q K^\top) \odot \Gamma\big) V_{\text{eff}}, \qquad S_C = e^{\bar{\alpha}_C} S_0 + \sum_{j=1}^C e^{\bar{\alpha}_C - \bar{\alpha}_j} k_j (V_{\text{eff}})_{j, :}^\top
$$

Total arithmetic stays linear in sequence length $O\big(L(C d_k + d_k d_v)\big)$, while prefill arithmetic intensity rises from 1 FLOP/byte to $C = 64$ FLOP/byte [1, 4].

### Asymmetric Mixed-Precision State-Decoupled Verification

During multi-step speculative verification with $C = s_q = 6$, $d_k = d_v = 128$, and transposed state $H_0 = S_0^\top \in \mathbb{R}^{128 \times 128}$, Stage 1 precomputes the packed decayed key-query matrix $P = [\tilde{K}, \tilde{Q}] \in \mathbb{R}^{128 \times 2 s_q}$ alongside the $2 s_q \times 2 s_q$ upper-triangular coupling matrix $T = \begin{bmatrix} \tilde{M}_{\text{WY}} & C_{\text{mat}} \\ 0 & I_{s_q} \end{bmatrix}$ in IEEE FP32. Stage 2 evaluates two asymmetric contractions whose precision requirements differ sharply.

The wide historical state contraction $Y = H_0 P$ ($128 \times 128$ by $128 \times 12$) performs 8x more arithmetic than the coupling step and spans wide dynamic range across accumulated state rows. Applying three-term Ozaki error-free BF16 residual splitting [7] in registers decomposes $P$ into three cascading BF16 slices $P^{(0)} = \mathrm{bf16}(P)$, $P^{(1)} = \mathrm{bf16}(P - P^{(0)})$, and $P^{(2)} = \mathrm{bf16}(P - P^{(0)} - P^{(1)})$, recovering roughly 24 bits of effective mantissa via three BF16 MMA passes $Y = \sum_{b=0}^2 H_0^{(0)} P^{(b)}$ when $H_0$ is stored in BF16. Truncating this expansion to two BF16 terms breaks long-horizon recurrence fidelity, inflating 3-step cumulative teacher-forced KL (`k3_kl_max`) from 0.41 to 25.61 and dropping greedy speculative acceptance length by 0.05 to 0.07 tokens.

The narrow closed-form coupling $[U, O] = Z T$ ($128 \times 12$ by $12 \times 12$, padded to $16 \times 16$ with $Z = [V - Y_{:, 0:s_q},\; Y_{:, s_q:2s_q}]$) performs only one eighth the FLOPs of $H_0 P$. Decomposing both $Z$ and $T$ into 3-term BF16 Ozaki slices wastes 6 residual matrices, 12 BF16 MMA instructions, and 27 float-to-BF16 casts, while unpacking $Y$ back to 1-D vectors via `tl.sum` inside a 4-wavefront block triggers 409 cross-lane shuffles. Executing `tl.dot(Z, T, input_precision="ieee")` directly on the 2-D register tile uses native IEEE FP32 matrix instructions with zero residual conversion overhead and bounds 2,100-step state drift to $1.41 \times 10^{-5}$.

### Two-Stage 1-D/2-D Residency and Active-Slot Spill Working Sets

In Stage 1's single-wavefront kernel, closing the 4-tap V-channel causal convolution loop before entering the 6-step Q/K normalization loop drops live vector registers from 256 to 236 VGPRs, eliminating 48 B/thread of private spill and restoring 4-CTA/CU residency. Merging Stage 1's 48 1-D reductions into Stage 2's 4-wavefront 256-thread Matrix-Core kernel fails along two distinct cliffs:

- Non-bit-exact 4-segment `K=32` cross-warp reduction achieves 218 VGPRs, 0 B spill, and 16 KiB shared memory, yet introduces a $2.54 \times 10^{-4}$ BF16 `o_norm` rounding tie flip that spikes flushed 3-step maximum KL to 30.16 and truncates greedy 2,048-token GSM8K reasoning (dropping accuracy from 96.67% to 93.33%).
- Even a strict 0-ULP paired 4x64 4-warp intra-wavefront butterfly kernel (236 to 240 VGPRs, 0 B spill, 17 KiB shared memory, cutting `bpermute` shuffles by 73.8% from 294 to 77) still exceeds the 128-VGPR 2-CTA/CU ceiling on 256-thread blocks, halving occupancy to 1 CTA/CU (104 vs 416 blocks/wave) and inflating full-block barriers 5.86x (21 to 123), regressing all three concurrency tiers.

On prefill, when an intra-chunk solver (`BK = 64, num_stages = 2`) reports $b_{\text{spill}}$ bytes of private register spill per thread, off-chip traffic depends on simultaneously active hardware thread slots $W_{\text{spill}} = N_{\text{CU}} \cdot B_{\text{CTA}} \cdot T_{\text{threads}} \cdot b_{\text{spill}}$ rather than logical grid size. When 104 CUs run one 256-thread CTA at 268 B/thread, $W_{\text{spill}} = 6.80\text{ MiB}$ fits inside an 8 MiB L2 cache, whereas forcing an unpipelined `BK = 128, num_stages = 1` tile to reach zero spill loses double-buffered latency hiding and slows 18,432-token buckets by 3.71 ms.

### Compact Rank-1 Post-Verification Commit and Optimal Prefix Checkpoint Stride $J^\star$

Instead of writing $s_q$ full $d_k \times d_v$ state snapshots (192 KiB per head per layer at $s_q = 6$) before rejection sampling, Stage 1 and Stage 2 stage only the compact rank-1 triplet $(k_t, d_t, u_t) \in \mathbb{R}^{d_k} \times \mathbb{R}^{d_k} \times \mathbb{R}^{d_v}$ for $t \in \{0, \dots, s_q - 1\}$, occupying 9 KiB per head (a 21x footprint reduction). Once verification accepts $a \in \{0, \dots, s_q - 1\}$ draft steps ($a + 1$ tokens), a 416-CTA persistent commit kernel avoids the 153-VGPR register cliff (holding all 96 $k / d$ components in registers halves 256-thread occupancy) by preloading compact bank-conflict-free shared-memory tiles (`s_kd_lh` and `s_u`) at 103 VGPRs or fewer, 0 B spill, and zero CSR stalls (2 CTAs/CU = 208 resident blocks). The kernel updates $H_0$ in place via 128-bit `uint4` loads and stores and copies $W_{\text{conv}} - 1 = 3$ deduplicated 48-bit convolution history windows using division-free fixed-point multiplication `(total_elems * 0xAAAB) >> 17` (fixing 0%-hit fast paths when convolution stride 8 differs from window width 3).

For multi-turn prefix caching [6] where each full-model recurrent checkpoint occupies $M_{\text{snap}}$ bytes, chunked prefill replay costs $c_{\text{replay}}$ seconds per token, and $N_{\text{sess}}$ active conversations of length $L_{\text{conv}}$ face HBM shadow price $\lambda_{\text{mem}}$:

$$
\text{Cost}(J) = c_{\text{replay}} \frac{J}{2} + \lambda_{\text{mem}} N_{\text{sess}} \left\lfloor \frac{L_{\text{conv}}}{J} \right\rfloor M_{\text{snap}}, \qquad J^\star = \max\!\left(C,\; \sqrt{\frac{2 \lambda_{\text{mem}} N_{\text{sess}} L_{\text{conv}} M_{\text{snap}}}{c_{\text{replay}}}}\right)
$$

## Method and Implementation

Structured upstream code coordinates are recorded in [code_refs.md](./chunked-linear-attention-and-hybrid-prefix-checkpoints/code_refs.md). The companion directory packages the chunkwise WY prefill solver, asymmetric 3-term BF16 Ozaki plus IEEE FP32 speculative verifier, compact rank-1 post-verify state committer, active-slot L2 spill residency model, and prefix stride planner in [chunked_wy_delta.py](./chunked-linear-attention-and-hybrid-prefix-checkpoints/chunked_wy_delta.py), paired with its sub-second falsification probe in [verify_probe.py](./chunked-linear-attention-and-hybrid-prefix-checkpoints/verify_probe.py):

```python
from __future__ import annotations

import numpy as np


def ozaki_bf16_split(x_fp32: np.ndarray, *, num_terms: int = 3) -> tuple[np.ndarray, ...]:
    """Decompose an FP32 matrix into `num_terms` cascading BF16-quantized residual slices."""
    rem = x_fp32.astype(np.float32, copy=True)
    terms: list[np.ndarray] = []
    for _ in range(num_terms):
        u32 = rem.view(np.uint32)
        bf16_bits = (
            (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
        ) << np.uint32(16)
        slc = bf16_bits.view(np.float32)
        terms.append(slc)
        rem = rem - slc
    return tuple(terms)


def asymmetric_wy_verify_and_compact_commit(
    h0_bf16: np.ndarray,
    q_verify: np.ndarray,
    k_verify: np.ndarray,
    v_verify: np.ndarray,
    beta_verify: np.ndarray,
    log_decay_verify: np.ndarray,
    *,
    accepted_draft_count: int,
    ozaki_terms: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Ozaki BF16 `H_0 @ P` + IEEE FP32 `Z @ T` verify and replay compact rank-1 commit."""
    sq = len(q_verify)
    cum_g = np.cumsum(log_decay_verify, dtype=np.float32)
    idx = np.arange(sq)
    diff_g = cum_g[:, None] - cum_g[None, :]
    gamma_tril = np.where(
        idx[:, None] >= idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0
    ).astype(np.float32)
    gamma_strict = np.where(
        idx[:, None] > idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0
    ).astype(np.float32)

    l_mat = (beta_verify[:, None] * ((k_verify @ k_verify.T) * gamma_strict)).astype(np.float32)
    m_wy = np.linalg.solve(
        np.eye(sq, dtype=np.float32) + l_mat, np.eye(sq, dtype=np.float32)
    ).astype(np.float32)
    a_mat = ((q_verify @ k_verify.T) * gamma_tril).astype(np.float32)

    dec0 = np.exp(cum_g)[:, None].astype(np.float32)
    p_mat = np.concatenate([(k_verify * dec0).T, (q_verify * dec0).T], axis=1).astype(np.float32)
    h0_q = ozaki_bf16_split(h0_bf16, num_terms=1)[0]
    y_mat = sum(
        (h0_q @ p_term).astype(np.float32)
        for p_term in ozaki_bf16_split(p_mat, num_terms=ozaki_terms)
    )

    m_scaled = m_wy * beta_verify[None, :].astype(np.float32)
    t_upper = np.zeros((2 * sq, 2 * sq), dtype=np.float32)
    t_upper[:sq, :sq] = m_scaled.T
    t_upper[:sq, sq:] = (a_mat @ m_scaled).T
    t_upper[sq:, sq:] = np.eye(sq, dtype=np.float32)
    z_mat = np.concatenate([v_verify.T.astype(np.float32) - y_mat[:, :sq], y_mat[:, sq:]], axis=1)
    uo_mat = (z_mat @ t_upper).astype(np.float32)  # Native IEEE FP32 narrow contraction

    h_commit = h0_q.copy()
    for t in range(accepted_draft_count + 1):
        d_t = float(np.exp(log_decay_verify[t]))
        h_commit = h_commit * d_t + np.outer(uo_mat[:, t], k_verify[t].astype(np.float32))
    return uo_mat[:, sq:].T, h_commit
```

Verify chunked WY equivalence, 3-term Ozaki plus IEEE FP32 drift advantage over 2-term BF16 truncation, compact rank-1 post-verify state commit parity, active-slot L2 spill residency, and HBM stride planning in under 1 second:

```bash
python3 -B knowledge/inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints/verify_probe.py
```

Expected output confirms sub-second execution and exact numerical thresholds:

```text
Chunked-WY, asymmetric Ozaki+IEEE verify & compact-commit probe passed
```

## Experimental Setup

Upstream chunkwise WY Triton kernels at $C = 64$ were benchmarked by Yang et al. [1, 2] in `flash-linear-attention` [4], and strided hybrid prefix state checkpointing is deployed in SGLang's recurrent memory pools [6]. End-to-end serving verification of two-stage state-decoupled asymmetric WY verification at $s_q = 6$, compact rank-1 128-bit `uint4` post-verification remote state commit, single-kernel WY6 fusion failure boundaries, and active-slot L2 spill bounds was conducted on a 24x MetaX C500X (64 GiB, 104 CUs, 64-lane wavefronts, 64K VGPRs/CU, 8 MiB L2 cache) MACA disaggregated 1P2D cluster running SGLang. One 8-GPU TP8+CP8 prefill node and two 8-GPU TP16/EP16/DP16 decode nodes with four 200 Gbps RoCEv2 NICs per node served W8A8 GLM-5.3-Flash (34 KDA linear-attention layers with $d_k = d_v = 128$, 11 sparse MLA layers, 42 MoE layers, and 5-step NextN speculative decoding) on 30-problem 5-shot GSM8K and 1,792 single-turn 3,072-input / 1,024-output requests across concurrency 32, 64, and 128.

## Results and Boundaries

Combining chunkwise WY prefill, asymmetric 3-term BF16 Ozaki plus IEEE FP32 speculative verification, compact rank-1 128-bit post-verify commits, and strided prefix checkpoints improves both throughput and numerical stability:

| Hybrid Linear-Attention Mechanism | Baseline Configuration | Verified Result & Boundary | Governing Physical Law |
| --- | --- | --- | --- |
| Chunked WY prefill ($C = 64$, $L = 8192$) [1, 4] | Token-by-token recurrence (1.0x) | 14x to 26x faster prefill | Raises intensity from 1 to 64 FLOP/byte |
| Strided $J = 256$ prefix state checkpoints [6] | Every-token snapshot (over 440 GiB OOM) | Under 3 ms hit replay in 1.8 GiB across 8 sessions | Bounded $O(\sqrt{L M_{\text{snap}}})$ memory-recompute optimum |
| 34-layer WY6 3-term Ozaki $H_0 P$ + IEEE FP32 $Z T$ | Scalar WY6 (7.10 ms); 6-dot BF16 $Z T$ (`k3_kl_max` 5.60) | 5.15 ms (-1.95 ms/cycle), flushed `k3_kl_max` 0.4139, 2,100-step err 1.41e-5 | 3-term Ozaki holds 24-bit state precision; 2-term spikes `k3_kl_max` to 25.61 |
| Early V-conv closure (0 B spill) + 384 `SPLIT_V` gate | 48 B/thread spill at 256 VGPRs (1,024 split cap) | 236 VGPRs (4 CTAs/CU), c=32 +0.66% (`1.50×` vs `#0`), c=128 P99 TPOT `-20.9%` vs `#0` | Eliminating private spill halves high-batch Stage-1 CTA launches |
| 416-CTA 128-bit `uint4` rank-1 remote commit (`<=103` VGPRs) + `0xAAAB` conv | 32-bit scalar commit & 0%-hit `stride_d2=8` conv scatter | 2 CTAs/CU (208 blocks, 0 spill), mean TPOT `-40.3% / -40.3% / -53.2%` vs `#0` (`-2.8%` at c=128), `k3_kl_max` 3.3503 | Shared `float4` preload avoids 153-VGPR cliff; magic shift removes scalar modulo |
| Single-kernel WY6 non-0-ULP `K=32` fusion (falsified) | 2-stage decoupled 1-wavefront + 4-wavefront WY6 | 2.54e-4 BF16 `o_norm` tie flip spikes flushed `k3_kl_max` to 30.16; GSM8K drops to 93.33% (28/30) | Cross-warp 4-segment reduction perturbs near-tie BF16 norms across 2,048-token CoT |
| Single-kernel WY6 0-ULP paired `[4, 64]` 4-warp fusion (falsified) | 2-stage decoupled WY6 (`1.68× / 1.60× / 1.77×` vs `#0`) | 236..240 VGPRs, 0 B spill, GSM8K 29/30; regresses all 3 tiers to `1.66× / 1.58× / 1.76×` vs `#0` (TPOT `-39.6% / -38.4% / -49.8%` vs `#0`) | Above 128 VGPRs halves 256-thread occupancy (104 vs 416 blocks/wave) and inflates barriers 5.86x (21 to 123) |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: prefill chunk size $C = 64$ balances $O(L C d_k)$ solver FLOPs against $O(L d_k d_v)$ state propagation without spilling SRAM; 3-term BF16 Ozaki splitting is the hard precision floor across 30+ recurrent layers; and 1-D/2-D stage decoupling beats monolithic fusion.
- Tier 2 hardware recalibration: scale Stage-1 `SPLIT_V` as $\approx 3.7 \, N_{\text{CU}}$ (384 on 104 CUs), cap 256-thread kernels at $R_{\text{VGPR}} / 512$ registers (128 VGPRs) for 2 CTAs/CU, and retain 2-stage pipelined prefill tiles whenever active spill $W_{\text{spill}} < C_{\text{L2}}$.
- Tier 3 backend checks: audit binary fatbin spill metadata directly when Python wrappers omit `.n_spills`, and check `compression_config.ignore` before adding INT8 activation pre-quantization to unquantized BF16 recurrent projections.

## Pitfalls and Troubleshooting

### Exponential Overflow Above the Diagonal in `exp(cum_g[i] - cum_g[j])`

Because log-decay is non-positive, cumulative log-decay decreases monotonically across a chunk. Evaluating `exp(cum_g[0] - cum_g[63])` before masking the upper triangle $i < j$ overflows IEEE FP32 to $\infty$, and multiplying $\infty \times 0$ poisons the output with NaN [4]. Clamp `minimum(diff_g, 0.0)` inside the `exp` argument.

### Truncating State Contractions to Two Ozaki Terms or Merging 1-D Reductions Into 4-Wavefront Kernels

Cutting $H_0 P$ from 3-term to 2-term BF16 residual splitting leaves mean teacher-forced KL seemingly acceptable while spiking `k3_kl_max` above 25 and degrading multi-step acceptance length. Equally, folding Stage-1 `tl.sum` reductions over $d_k = 128$ into a 4-wavefront Matrix-Core kernel forces 123 to 165 cross-wavefront shared-memory barriers per layer and drops occupancy to 1 CTA/CU once registers exceed 128 VGPRs. Keep Stage 1 single-wavefront and Stage 2 matrix-aligned.

### Multiplying Per-Thread Spill Bytes by Logical Grid Size Instead of Active Hardware Slots

Multiplying 268 B/thread in a prefill kernel by 1,152 logical CTAs overestimates spill footprint at 78 MiB and motivates switching to an unpipelined `BK = 128, num_stages = 1` kernel that regresses full-bucket prefill by 3.71 ms. GPU private memory stacks allocate strictly per active hardware thread slot, so 104 CUs running 256 threads at 268 B/thread occupy 6.80 MiB and stay hot inside an 8 MiB L2 cache.

### Mutating Live `S_t` In Place Before Speculative Rejection Settles

Updating `req_state_pool[req_slot]` directly across $s_q$ unverified draft tokens permanently corrupts $S_t$ whenever verification rejects a draft token. Keep `S_0` read-only during verification and apply only accepted steps $0 \dots a$ from the compact rank-1 staging buffer, shifting cold multi-turn checkpoints to host DRAM as in [tiered-kv-prefetch-and-query-aware-page-selection](../kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md).

## Related Work

Bischof and Van Loan [5] introduced compact WY representations for Householder products; Dao and Gu [3] established structured state-space duality block chunking in Mamba-2; Yang et al. [1, 2] extended compact WY chunking to non-orthogonal gated delta rules in `flash-linear-attention` [4]; and Ootomo, Ozaki, and Yokota [7] formalized error-free residual cascading on low-precision matrix engines.

Within `knowledge/inference/`, combine hybrid recurrent layers with absorbed latent full-attention layers via [absorbed-mla-and-quantized-kv-layout-matching](../attention-state/absorbed-mla-and-quantized-kv-layout-matching.md) and pooled sparse-MLA sentinel/slot-0 guards in [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md), bound BF16 versus FP32 recurrent state pool capacity and 64K horizon drift via [lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds](../parallelism-communication/lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md), synchronize multi-GPU head-island state commits using [shape-routed-collectives-and-moe-dispatch-overlap](../parallelism-communication/shape-routed-collectives-and-moe-dispatch-overlap.md), overlap context-parallel linear-attention prefill in [sync-free-cp-prefill-overlap-and-pci-affine-late-binding](../disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md), and pair multi-token verification with [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md).

## References

- [1] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim, "Parallelizing Linear Transformers with the Delta Rule over Sequence Length," Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Section 3 chunkwise parallel WY form. [arXiv:2406.06484](https://arxiv.org/abs/2406.06484)
- [2] Songlin Yang, Jan Kautz, and Ali Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule," Proceedings of ICLR (2025), Section 3 gated WY recurrence. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
- [3] Tri Dao and Albert Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality," Proceedings of ICML (2024). [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
- [4] Flash Linear Attention Chunkwise Gated Delta Rule Triton Kernels (`chunk_gated_delta_rule`). [fla-org/flash-linear-attention@68faca89 (fla/ops/gated_delta_rule/chunk.py)](https://github.com/fla-org/flash-linear-attention/blob/68faca89/fla/ops/gated_delta_rule/chunk.py)
- [5] Christian Bischof and Charles Van Loan, "The WY Representation for Products of Householder Matrices," SIAM Journal on Scientific and Statistical Computing, Vol. 8, No. 1, pp. s2-s13 (1987). [DOI: 10.1137/0908009](https://doi.org/10.1137/0908009)
- [6] SGLang Hybrid Prefix Cache, Mamba State Scatter, and Fused Linear-Attention Verification Kernels (`python/sglang/srt/mem_cache/` and `python/sglang/kernels/ops/attention/linear/`). [sgl-project/sglang@75fada63 (radix_cache.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/mem_cache/radix_cache.py); [sgl-project/sglang#55489](https://github.com/sgl-project/sglang/pull/55489)
- [7] Hiroyuki Ootomo, Katsuhisa Ozaki, and Rio Yokota, "DGEMM on Integer Matrix Multiplication Unit," International Journal of High Performance Computing Applications (2024), residual-splitting matrix multiplication error bounds. [arXiv:2306.11975](https://arxiv.org/abs/2306.11975)
