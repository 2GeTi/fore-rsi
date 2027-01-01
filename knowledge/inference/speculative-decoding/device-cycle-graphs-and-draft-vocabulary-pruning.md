<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Multi-Step Device-Cycle Draft Graphs, Vocabulary Pruning, and Lockstep LM-Head Gathers Cut Speculative Overhead

Launching $K$ separate Python host steps, projecting hidden states across a 152,000-token vocabulary on every draft step, or triggering mid-traffic lazy graph captures and full-ring output reductions makes multi-step speculative drafting nearly as slow as target decoding. Unrolling $K$-step device-resident draft graphs with read-only sparse-attention seed protection, pruning or lockstep-gathering distributed LM-head projections with associative 64-bit argmax keys, and precapturing metadata glue graphs before releasing unreserved allocator cache cut speculative overhead by 2x to 4x while preserving bit-exact greedy and stochastic target distributions.

## Background and Motivation

Lightweight single-layer speculative drafters such as EAGLE-3 [2] and DeepSeek Multi-Token Prediction / NextN [4] shrink the draft backbone from over 40 to 60 layers down to 1 decoder layer. Once the draft layer itself takes only 0.15 to 0.35 ms, four structural sinks and correctness hazards dominate multi-step ($K = 4$ or $K = 5$) speculative serving [1, 5]:

- Host bubbles and lazy glue-graph stalls: Python draft loops add inter-step launch gaps [5], while lazy mid-traffic `MetadataGlueGraph` captures stall streams for 27 to 52 ms and exhaust driver HBM if `empty_cache()` is omitted.
- Vocabulary head and collective traffic: an unsharded 152,064-token BF16 head streams 1.24 GiB per step [1], whereas DP-grouped `all_reduce` doubles ring bytes, crosses slow dual-root host bridges at $G = 8$, and deadlocks if 0-row ranks skip the call.
- Sparse-seed overwrites perturbing MoE: overwriting 4 historical sparse-attention seed columns on $\ge 2048$-token sequences passes teacher-forced mean KL (0.0209) yet alters rejected-draft MoE routing and Grouped-GEMM batch counts $|\mathcal{T}_e|$, truncating greedy chains.
- Broken 64-bit argmax masks and SIMT loops: XORing negative 32-bit float bits with `0xFFFFFFFF` instead of `0x7FFFFFFF` clears IEEE-754 sign bit 31 and ranks negative logits above positive logits, while unbounded data-dependent SIMT loops can hang 64-lane wavefront reconvergence.

## Applicability

Deploy device-cycle draft graphs [5], frequency-pruned draft heads (FR-Spec [1]) or PCIe-island-aligned lockstep DP LM-head `all_gather` with signed 64-bit argmax reduction, read-only sparse-seed protection, and boot-time metadata-graph precapture across EAGLE, MTP, and NextN serving pipelines:

```text
Boot precapture  --> Capture all verify/draft MetadataGlueGraph shapes + torch.cuda.empty_cache()
K-step drafting  --> Device supergraph (in-graph pos/slot advance + read-only >=2048 sparse seeds)
LM Head & Argmax --> Single-GPU/unsharded: top-V_draft head + int32 vocab_map[draft_id]
                 --> Sharded DP-LM-head: lockstep P2P-island all_gather + 0x7FFFFFFF int64 topk1
Target verify    --> Grouped s_q = K + 1 pass (100% distribution-exact / 0-ULP greedy parity)
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: lossless pruned-vocabulary rejection sampling [1, 3], in-graph pointer advancement [5], read-only historical sparse seeds, group-uniform padded lockstep all-gather, signed 64-bit argmax packing, and post-precapture `empty_cache()` hold across CUDA, ROCm, MACA, SGLang, vLLM, and TensorRT-LLM.
- Tier 2 recalibrated parameters: probe Zipf coverage $c(V')$ for $V_{\text{draft}}$ (16K..32K chat vs 32K..48K code [1]), host-bridge vs P2P bandwidth for `lm_head` group size $G$ (4 on dual-root PCIe vs 8 on NVSwitch), and compute-unit count $N_{\text{CU}}$ for the $G m > \lfloor N_{\text{CU}} / 10 \rfloor$ argmax split threshold.
- Tier 3 compiler and runtime specifics: replace data-dependent Triton `while` loops with pre-counted scalar-bound loops on 64-lane wavefront backends, and route same-node DP control broadcasts over local `ipc://` Unix domain sockets.

## Principles and Analysis

### Vocabulary-Pruned Speedup Equation

With target verification time $T_{\text{target}}(K + 1)$, draft backbone time $T_{\text{layer}}^{\text{draft}}$, memory-bound draft head time $T_{\text{head}}(V') = 2 V' d / \beta_{\text{mem}} + \tau_{\text{head}}$, host launch bubble $\tau_{\text{host}}$ (zeroed when $\mathbb{I}_{\text{fused}} = 1$), base acceptance $\alpha_0$, and pruned subset probability coverage $c(V') = \mathbb{P}_{x \sim p_{\text{target}}}(x \in \mathcal{S}_{V'})$ [1, 3]:

$$
\Omega(\alpha, K) = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \qquad R(V', K, \mathbb{I}_{\text{fused}}) = \frac{\Omega\big(\alpha_0 c(V'),\, K\big)}{T_{\text{target}}(K + 1) + K \Big(T_{\text{layer}}^{\text{draft}} + T_{\text{head}}(V') + (1 - \mathbb{I}_{\text{fused}})\tau_{\text{host}}\Big)}
$$

On unsharded draft heads ($V = 152\,064$), slicing to top-32,768 tokens retains $c(V') \approx 96.5\%$ under Zipf exponent $s \in [1.12, 1.20]$ while cutting draft head HBM reads by 78.5% [1].

### Lockstep Island-Aligned LM-Head Gathers and Signed 64-Bit Argmax Keys

When vocabulary-parallel sharding is active across $G$-GPU DP groups (`--enable-dp-lm-head`), each rank already holds $V / G$ rows across all 6 projections per cycle (1 verify plus 5 draft). Dispatching `all_gather_into_tensor` strictly on a group-uniform padded batch predicate while 0-row idle ranks pad zeros locally prevents collective-split deadlocks and halves ring traffic from $2 \frac{G - 1}{G} S$ in all-reduce down to $\frac{G - 1}{G} S$. Aligning $G = 4$ with physical 4-GPU P2P islands avoids traversing slow 33.2 GB/s cross-socket host bridges.

To extract the exact minimum-index tie-broken argmax across vocabulary shards in one associative `int64` reduction, map IEEE-754 binary32 float bits (`int32` view) and global vocabulary index into a signed 64-bit integer:

$$
\mathrm{key}(x, \mathrm{idx}) = \Big(\big(\mathrm{bits}(x) \oplus (0\text{x7FFFFFFF} \cdot \mathbb{I}[\mathrm{bits}(x) < 0])\big) \ll 32\Big) \;\Big|\; \big((\sim \mathrm{idx}) \ \& \ 0\text{xFFFFFFFF}\big)
$$

XORing negative sign-magnitude 32-bit floats solely with `0x7FFFFFFF` preserves sign bit 31 while inverting magnitude bits 30..0 so larger negative floats map to less-negative signed integers. Wrongly XORing negative 32-bit float bits with `0xFFFFFFFF` clears sign bit 31 from 1 to 0, mapping $-0.25$ (`0xBE800000`) to positive integer $+1\,098\,907\,647$ and ranking $-0.25 > 2.5$ ($+1\,075\,838\,976$). Switching column-split factor $S_{\text{split}}$ from 10 tiles of 4,096 columns to 5 tiles of 8,192 columns once $G \cdot m_{\max} > \lfloor N_{\text{CU}} / 10 \rfloor$ (10 rows on 104 CUs, 13 rows on 132 SMs) halves cross-shard winner gather payloads without tail-wave serialization.

### Read-Only Sparse-Seed Invariance and Post-Precapture Driver Memory Headroom

In hybrid sparse-attention layers ($K_{\text{sparse}} = 2048$, 2,051 seed columns), draft steps advance sequence length past 2,048 without running a full prefill index pass. Overwriting 4 historical seed columns on full ($\ge 2048$-token) rows during drafting leaves accepted greedy tokens seemingly intact on short checks (`mean_top5_kl = 0.0209`), yet shifts attention scores on rejected draft tokens. Changed hidden states route those rejected tokens to different experts during the next target verification pass ($s_q = 6$), perturbing per-expert Grouped-GEMM batch counts $|\mathcal{T}_e|$ on neighboring accepted tokens by 1 LSB and truncating multi-hundred-step greedy reasoning chains. Keeping full historical seed buffers 100% read-only during draft steps and anchoring column 0 strictly on all-negative seedless rows preserves bit-exact greedy trajectories.

Precapturing all 90 verification and 24 draft-extend `MetadataGlueGraph` batch shapes at server boot eliminates mid-benchmark 27 to 52 ms device-synchronization capture stalls. Calling `torch.cuda.empty_cache()` immediately after precapture alongside recurrent-slot-bounded KV sizing returns unreserved caching-allocator segments to the GPU driver for first-request native module loading.

## Method and Implementation

Upstream module coordinates are documented in [code_refs.md](./device-cycle-graphs-and-draft-vocabulary-pruning/code_refs.md). The companion module [draft_cycle_vocab.py](./device-cycle-graphs-and-draft-vocabulary-pruning/draft_cycle_vocab.py) and sub-second probe [verify_probe.py](./device-cycle-graphs-and-draft-vocabulary-pruning/verify_probe.py) verify Zipf vocabulary-pruning optimization, lossless residual rejection sampling, order-preserving `0x7FFFFFFF` signed 64-bit argmax packing versus the `0xFFFFFFFF` sign-bit-31 inversion bug, 4-GPU P2P versus 8-GPU cross-bridge LM-head gather latency, and read-only sparse-seed protection:

```python
from __future__ import annotations

import numpy as np


def pack_order_preserving_f32_argmax_i64(
    values_f32: np.ndarray,
    indices_i32: np.ndarray,
    *,
    use_buggy_full_xor: bool = False,
) -> np.ndarray:
    """Pack `(float32, index)` into associative signed `int64` keys breaking ties to lowest index."""
    bits_i32 = values_f32.astype(np.float32).view(np.int32)
    neg_mask = np.int32(-1) if use_buggy_full_xor else np.int32(0x7FFFFFFF)
    ordered_hi = np.where(bits_i32 < 0, bits_i32 ^ neg_mask, bits_i32).astype(np.int64)
    tie_lo = (~indices_i32.astype(np.int64)) & np.int64(0xFFFFFFFF)
    return (ordered_hi << np.int64(32)) | tie_lo


def verify_pruned_draft_lossless(
    target_probs: np.ndarray,
    pruned_draft_probs: np.ndarray,
    vocab_map: np.ndarray,
) -> np.ndarray:
    """Return exact unconditional marginal distribution of pruned-vocabulary rejection sampling."""
    q_full = np.zeros_like(target_probs, dtype=np.float64)
    q_full[vocab_map] = pruned_draft_probs
    accepted = np.minimum(target_probs, q_full)
    reject_prob = 1.0 - float(np.sum(accepted))
    residual = np.maximum(0.0, target_probs - q_full)
    if reject_prob <= 1e-15:
        return accepted
    return accepted + reject_prob * (residual / float(np.sum(residual)))
```

Run the standalone falsification probe in under 1 second:

```bash
python3 -B knowledge/inference/speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning/verify_probe.py
```

Expected output confirms the 32K/152K Zipf speedup sweet spot, heavy-tail rare-token sign flip, lossless marginal recovery, signed `int64` argmax monotonicity across negative, zero, and positive boundaries (versus the `0xFFFFFFFF` sign-bit-31 inversion ranking $-0.25 > 2.5$), and read-only sparse-seed MoE batch invariance:

```text
Device-cycle draft graph, FR-Spec pruning & lockstep LM-head argmax probe passed
```

## Experimental Setup

Frequency-ranked draft vocabulary slicing (FR-Spec [1]) and multi-step feature-level autoregressive drafting (EAGLE-3 [2]) were evaluated on Qwen2.5 (152,064 tokens) and Llama-3 (128,256 tokens) in SGLang [5]. Lockstep 4-GPU P2P-island LM-head all-gather, wave-adaptive `0x7FFFFFFF` signed 64-bit argmax reduction, read-only sparse-attention seed protection ($\ge 2048$ tokens), SIMT scalar-bound draft loop guards, and 90-verify plus 24-extend `MetadataGlueGraph` boot precapture with allocator cache release were verified on a 24-GPU $3 \times 8$ 1P2D serving cluster. Two 8-GPU decode nodes ran TP16/EP16/DP16 across dual 4-GPU P2P islands bridged by a 33.2 GB/s host interconnect on 64 GiB 104-CU 64-lane-wavefront GPUs. The cluster served a W8A8 hybrid MoE model ($V = 152\,064$) with 5-step NextN speculative decoding, top-k 1, and 6 draft tokens on 30-problem 5-shot GSM8K and 1,792 single-turn 3,072-input / 1,024-output requests.

## Results and Boundaries

Combining device-cycle draft graph unrolling, vocabulary pruning or island-aligned lockstep LM-head `all_gather_into_tensor` plus `int64` argmax, read-only sparse-seed protection, and metadata glue-graph precapture eliminates host stalls, projection bottlenecks, and greedy chain truncation:

| Speculative Draft & LM-Head Mechanism | Baseline Configuration | Verified Result & Boundary | Physical Cause |
| --- | --- | --- | --- |
| Device-cycle graph + top-32K FR-Spec head ($K=4$, unsharded) [1, 5] | Eager Python loop + full 152K head (4.98 GiB/cycle) | 1.07 GiB/cycle (-78.5%), 1.32x..1.45x decode speedup | Eliminates host bubbles + 78.5% HBM reads at 96% coverage |
| Lockstep 4-GPU P2P `all_gather` LM-head + `0x7FFFFFFF` `int64` `topk1` | 8-GPU cross-bridge ring / `all_reduce` + 2-stage argmax | 1.82..2.21 ms vs 1.91..2.48 ms across 6 steps/cycle, -0.34 GB graph HBM | Avoids 33.2 GB/s host bridge and halves collective bytes |
| Read-only >=2,048 sparse seeds (<0 seedless anchor only) | Overwriting 4 seed cols (mean KL 0.0209, GSM8K 28/30 = 93.3%) | GSM8K 29/30 (96.7%), acceptance 4.817 tokens | Prevents rejected-draft MoE expert batch-size perturbation |
| 90 + 24 `MetadataGlueGraph` boot precapture + `empty_cache()` | Lazy mid-traffic capture (27..52 ms sync stalls); missing `empty_cache()` OOM | 0 mid-run capture stalls (2,512/2,512 graph hits), 0 module-load OOM | Front-loads graph capture and returns unreserved HBM to driver |
| Scalar-bound `for` loop in 64-lane draft KV location kernel | Data-dependent `while` loop (wavefront reconvergence hang) | Deterministic completion across all bs=1..128 buckets | Uniform scalar loop bound guarantees 64-lane SIMT reconvergence |
| Over-pruned 4K head on heavy-tail code/UUIDs (counterexample) | Full or top-32K/48K domain-warmed `vocab_map` | Below 30% coverage collapses $\Omega$, under 0.85x net regression | Forced verification rejections outweigh HBM projection savings |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: deploy FR-Spec vocabulary slicing on unsharded single-GPU or DP draft heads ($B \le 32$), whereas under vocabulary-parallel sharding (`--enable-dp-lm-head` or TP $\ge 4$, $V / G \le 38\text{K}$ rows) retain 100% full-vocabulary coverage via lockstep `all_gather_into_tensor` and 64-bit argmax.
- Tier 2 hardware recalibration: match `lm_head` DP group size $G$ to intra-island high-bandwidth P2P domains ($G = 4$ on dual-root PCIe, $G = 8$ on full-bisection switches), switch argmax split tiles at $G m_{\max} = \lfloor N_{\text{CU}} / 10 \rfloor$, and warm `vocab_map` histograms on domain CJK or code tokens.
- Tier 3 graph lifecycle bounds: recapture `EAGLEDraftCudaGraphRunner` and `MetadataGlueGraph` in lockstep during hot-reload transactions ([in-process-binding-radius-hot-reload](../compiler-runtime/in-process-binding-radius-hot-reload.md)). Call `torch.cuda.empty_cache()` right after boot capture when static memory fraction is 0.82 or higher.

## Pitfalls and Troubleshooting

### Corrupting Target MoE Verification via Rejected-Draft Sparse-Seed Overwrites

Mutating 4 historical sparse-attention seed columns on $\ge 2048$-token sequences during drafting passes teacher-forced mean KL checks (0.0209) because teacher forcing never feeds rejected draft tokens into a grouped MoE verification step. In live greedy speculative decoding, altered rejected-draft routing changes Grouped-GEMM per-expert token counts $|\mathcal{T}_e|$ on accepted tokens, truncating reasoning chains and dropping 30-problem GSM8K from 96.7% to 93.3%. Keep historical seeds strictly read-only during draft steps.

### Branching Collective Dispatch on Rank-Local `m == 0` or Clearing Sign Bit 31 in `int64` Argmax

Dispatching LM-head all-gather on local row count `m > 0` instead of a group-uniform padded batch predicate causes idle DP ranks to skip the collective while busy peers block forever. Equally, XORing negative 32-bit float views with `0xFFFFFFFF` instead of `0x7FFFFFFF` when packing logit and inverted-index pairs into signed 64-bit integers clears IEEE-754 sign bit 31 from 1 to 0, mapping negative floats into large positive integers and ranking negative logits such as $-0.25$ above positive logits such as $2.5$.

### Omitting `vocab_map` Translation or Post-Rejection KV Write-Slot Rollback

Feeding local pruned argmax IDs $d_{\text{local}} \in [0, V_{\text{draft}} - 1]$ into target embeddings without `d_full = vocab_map[d_local]` scrambles token IDs [1], while advancing draft KV write slots from $L + K + 1$ instead of `verified_seq_len` after partial rejection leaves uninitialized KV holes [5].

### Exhausting Unreserved Driver HBM After Precapturing Hundreds of CUDA Graphs

Precapturing 114+ decode and metadata glue graphs expands PyTorch's reserved caching-allocator pool close to 100% of free HBM. Without an immediate `torch.cuda.empty_cache()` call after precapture, the GPU driver's native binary loader (`cuModuleLoad`) fails with out-of-memory on the very first live request's lazy Triton kernel load even when gigabytes of PyTorch cached blocks sit unused.

## Related Work

Leviathan, Kalman, and Matias [3] proved exact distribution-preserving speculative rejection sampling; Li et al. [2] introduced multi-step feature-level autoregressive drafting in EAGLE-3; DeepSeek-V3 [4] introduced Multi-Token Prediction (MTP / NextN) heads; and Zhao et al. [1] formalized frequency-ranked draft head slicing in FR-Spec.

Within `knowledge/inference/`, size dynamic draft trees and acceptance budgets with [expected-speedup-adaptive-draft-trees-and-fused-rejection](../speculative-decoding/expected-speedup-adaptive-draft-trees-and-fused-rejection.md), guard mode-isolated `s_q` verify grouping, 1-layer post-KV draft shrinking, and pooled sparse-MLA slot-0 safety via [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md), pair multi-token verification with hybrid recurrent commits in [chunked-linear-attention-and-hybrid-prefix-checkpoints](../attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md), align graph pool lifetimes via [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md), and certify numerical fidelity with [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md).

## References

- [1] Weilin Zhao et al., "FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling" (2025), Section 3 frequency-ranked draft head subsetting. [arXiv:2502.14856](https://arxiv.org/abs/2502.14856)
- [2] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang, "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test" (2025), Section 3 multi-step feature drafting. [arXiv:2503.01840](https://arxiv.org/abs/2503.01840)
- [3] Yaniv Leviathan, Matan Kalman, and Yossi Matias, "Fast Inference from Transformers via Speculative Decoding," Proceedings of ICML, PMLR 202, pp. 19274-19286 (2023), Theorem 1 lossless residual rejection sampling. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- [4] DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), Section 2.2 Multi-Token Prediction (`MTP`). [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [5] SGLang Speculative EAGLE/NextN Worker, Multi-Step Draft CUDA-Graph Runner, and Vocabulary-Parallel Logits Processor (`eagle_worker_v2.py` and `logits_processor.py`). [sgl-project/sglang@75fada63 (eagle_worker_v2.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_worker_v2.py); [sgl-project/sglang@75fada63 (logits_processor.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/logits_processor.py)
