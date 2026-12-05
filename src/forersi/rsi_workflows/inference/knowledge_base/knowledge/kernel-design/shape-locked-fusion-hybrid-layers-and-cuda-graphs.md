<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Lock Kernel Tile Constants, Hybrid Layer Fusions, and CUDA Graph Buckets to the Target Model and Chip

Specializing operator fusion boundaries, compile-time tensor dimensions, dual-regime MoE/recurrent dispatch, greedy output heads, and CUDA Graph batch buckets to one exact model and accelerator eliminates HBM round-trips, register-spilling portable tile grids, and host launch gaps across both single-stream decode and batched serving.

## Motivation

In a general inference engine, a single transformer or hybrid recurrent-MoE block often executes 15–35 separate kernel launches per decode token: residual add, RMSNorm, QKV projection, split/reshape, partial RoPE, KV cache write, paged attention or multi-op recurrent state update (`conv1d` + SiLU + L2 norm + gating + state step), output projection, post-norm, MoE router softmax/sigmoid + `topk` + sort/pad + grouped GEMM + unpermute + shared-expert add, and finally a full `[batch_tokens, vocab_size]` FP32 logit cast before `argmax`. At low concurrency (`C=1..4`), every intermediate tensor write/read bounces through HBM and every tiny kernel incurs 2–6 us of launch latency; at higher concurrency (`C=16+`), uncaptured Python metadata prep or suboptimal tile shapes stall Tensor Cores, while generic CUDA Graph bucket lists (`[1..512]`) waste gigabytes of KV-eligible VRAM.

## Principles and Analysis

1. Compile-time shape specialization (`tl.constexpr` / C++ templates) turns runtime stride math and tail-mask branches into unrolled register loops and aligned 16-byte (`float4` / 8x `bf16`) vector loads when `HIDDEN_SIZE`, `HEAD_DIM`, `ROTARY_DIM`, `NUM_EXPERTS`, and `TOP_K` are fixed by `config.json`.
2. Memory-bound operator chains obey byte-traffic conservation: fusing `N` sequential elementwise/norm/state ops over an activation or recurrent state tensor `[H, K, V]` shrinks HBM traffic by up to `N x` by holding intermediate values in SRAM/registers.
3. MoE and hybrid recurrent layers undergo a sharp regime shift across active token count `M`:
   - For MoE with `E` experts and active `top_k`, when `M * top_k` is small (`C=1` decode, e.g. `1 * 8 = 8` token-expert pairs across `256` experts), grouped GEMM pads each active expert block to `BLOCK_M = 64` or `128`, wasting `>90%` of MMA cycles on zeros plus sort/scatter launches. A token-parallel fused MoE kernel indexing expert weights directly per `(token, k)` slot reads only the `top_k` active experts once from HBM with zero padding. Conversely, once `M * top_k` grows large (`C=16+` decode or prefill), grouped GEMM shares expert weight loads across co-routed tokens and wins decisively.
   - For greedy decoding (`temperature == 0` with no logit penalties or `logprobs`), materializing `[M, vocab_size]` (`vocab_size >= 150k–250k`) in FP32 writes and re-reads `0.6–1.0 MB` per token solely to pick the maximum index; computing `argmax` in BF16 or tiled chunks reduces output-head HBM traffic to near zero after the LM-head GEMM.

## Method

1. Norm, RoPE, and KV fusions: fuse `residual_add + RMSNorm` (and quant/pack prologue when quantized), and fuse `QKV split + partial/full RoPE + paged KV slot store` into a single pass over QKV outputs.
2. Attention and hybrid linear-attention / Gated-DeltaNet / Mamba layers:
   - Tune GQA/MLA decode split-KV partition heuristics for the exact `(num_heads / num_kv_heads, SM_count, context_len)` so long-context `C=1` decode saturates all SMs without excess reduction overhead.
   - Fuse hybrid recurrent decode steps (`conv1d` ring-buffer update + SiLU + Q/K L2 norm + `-exp(A_log) * softplus(a + dt_bias)` decay/beta gating + `[H, K, V]` recurrent state read/update/output) into 1–2 register-resident Triton/CUDA kernels separated cleanly from chunk-parallel prefill kernels.
3. Dual-regime MoE specialization: fuse router logits -> sigmoid/softmax -> group top-k -> weight normalization into one warp-level kernel for exact `(NUM_EXPERTS, TOP_K)`, dispatch `M <= threshold` to a padding-free token-centric MoE kernel (fusing `gate_up + SiLU_mul` and folding shared-expert output addition into the `down` reduction), and dispatch `M > threshold` to hardware-matched grouped GEMM.
4. Greedy output head fast path: gate a specialized BF16 / tiled-argmax sampler path strictly on `temperature == 0` without penalties/logprobs, preserving the exact standard sampler for general requests.
5. Exact-bucket CUDA Graphs: set `cuda_graph_bs` to cover the task's exact decode concurrencies and speculative multiples (e.g. `[1, 2, 4, 8, 16, 24, 32]`), eliminate `.item()` / dynamic allocations inside captured regions via pre-allocated static buffers, and reclaim freed VRAM from unused large graph buckets for KV cache capacity.
6. Mandatory 1-GPU micro-verification: benchmark every custom kernel in a standalone 5–20s script on exact model shapes (`M = 1, 16, 512, 4096`) verifying `torch.isfinite`, BF16 numerical tolerance (`assert_close` / cosine similarity `> 0.9999`), and warm CUDA-event median speedup before server integration.

## Results and Boundaries

Shape-locked recurrent/attention/norm/RoPE fusions and padding-free small-M MoE kernels typically cut `C=1` decode ITL/TPOT by `15–40%` on memory- and launch-bound hybrid/MoE models while trimming unused CUDA Graph buckets recovers `2–8 GB` of VRAM for long-context KV pools. Keep accumulation of dot products, norms, softmaxes, and recurrent states in `fp32` inside registers before casting outputs back to `bf16`—accumulating directly in `bf16` over long sequences or large `K` dimensions drifts numerically and degrades downstream reasoning/coding accuracy.

## References

- Engine model runners, custom Triton/CUDA operator registries, and CUDA Graph capture managers in SGLang (`srt/layers/`, `srt/model_executor/cuda_graph_runner.py`) and vLLM (`vllm/model_executor/layers/`, `vllm/compilation/`).
- FlashInfer, FlashAttention, and Triton grouped/token-centric MoE kernel design patterns.
