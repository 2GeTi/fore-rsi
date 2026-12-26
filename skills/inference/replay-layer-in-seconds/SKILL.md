---
name: replay-layer-in-seconds
description: Snapshot Rank-0 sublayer activations, non-contiguous memory strides, quantization scales, and live MoE or sparse-attention routing indices from a running model, apply kernel correctness rules, and verify plus benchmark candidate kernels on 1 accelerator in under 5 seconds.
---

# Sublayer Tensor Capture, Kernel Correctness Rules, and Single-Device Replay

Resolve `scripts/layer_capture_replay.py` relative to this `SKILL.md` directory. It runs on Python 3.10+ with zero third-party packages beyond the target environment's `torch` build (`CUDA`, `ROCm`, `MetaX MACA`, `Huawei Ascend torch_npu`, `MPS`, or `CPU`).

## 1. Route the operator before writing custom kernel code

| Operator Pattern | Decision |
| --- | --- |
| Single elementwise op or standalone dense GEMM | Skip custom kernel; keep vendor BLAS (`cublas`, `hipblaslt`, `mcblas`, `aclnn`) |
| High host launch gap with low device duty cycle | Skip custom kernel; remove host syncs or enable device graph capture |
| Chain of 2+ ops sharing registers (`RMSNorm + quant`, `QK-norm + RoPE + KV write`, `MoE gather + GEMM + SwiGLU`) | Fuse to eliminate intermediate DRAM round-trips |
| Profiled hotspot well above Roofline floor (`W8A8` / block `FP8` swizzle, sparse indexer, `KDA`/`GDN` recurrence, draft block) | Specialize tile and memory layout in Triton, TileLang, CuTe DSL, C++, or AscendC |

## 2. Low-freedom kernel correctness rules (verify before timing)

| Pitfall | Failure Mode | Required Pattern |
| --- | --- | --- |
| `tl.exp(x)` / `tl.log` / `erf` / `tanh` on FP16 or BF16 | Compile error or severe precision drift | Cast in and out through FP32: `tl.exp(x.to(tl.float32)).to(x.dtype)` |
| `tl.dot(a, b)` without explicit FP32 accumulator | Silent overflow (Triton does not auto-promote) | Initialize `acc = tl.zeros((BM, BN), dtype=tl.float32)` |
| `.item()`, `.cpu()`, `.tolist()`, or `if tensor:` in wrapper | 50-100 us CPU-GPU sync; crashes graph capture | Keep control flow on device (`torch.where`) and accept pre-allocated `out=` buffers |
| Negative integer `//` or `%` in Triton / C++ / NPU DSL | C truncates toward zero (`-7 // 2 == -3`, `-7 % 2 == -1`) | Keep index arithmetic non-negative or normalize via `(idx % BLOCK + BLOCK) % BLOCK` |
| Unmasked loads/stores or contiguous-row assumption | Out-of-bounds corruption on tail tokens or strided views | Mask every load/store (`offsets < n_elements`) and multiply by explicit input `stride()` |

## 3. Capture real-traffic Rank-0 snapshots and replay in under 5 seconds

Synthetic `torch.randn` microbenchmarks hide non-contiguous view strides and skewed MoE/DSA routing distributions. Snapshot live Rank-0 inputs once and iterate on 1 idle card:

```bash
# 1) Write lazy Rank-0 sitecustomize.py hook (skips active graph capture; auto-detaches after max-total)
python3 scripts/layer_capture_replay.py install-hook \
  --hook-dir runs/capture_hook \
  --out-dir runs/captures \
  --module-regex "attn|mla|indexer|kda|moe|rmsnorm|dflash|dspine|mtp" \
  --include-draft --max-per-bucket 1 --max-total 16

# Launch server once with PYTHONPATH="runs/capture_hook:$PYTHONPATH" FORERSI_LAYER_CAPTURE=1
# (in eager mode or with 1 ungraphed prefill + decode request), then inspect captured buckets and routing skew:
python3 scripts/layer_capture_replay.py list --out-dir runs/captures

# 2) Verify DeepGEMM cosine parity + max_abs_diff first, then benchmark L2-flushed Event latency on 1 device:
python3 scripts/layer_capture_replay.py replay \
  --snapshot runs/captures/01_model_layers_0_mlp_decode_n4.pt \
  --target workspace/custom_ops/fused_moe.py:candidate_moe_forward \
  --baseline-target base/custom_ops/fused_moe.py:baseline_moe_forward \
  --rtol-cos 1e-3 --atol 2e-2 --flush-l2-mb 64 \
  --peak-bw-gbs 3350 --peak-tops 1979
```

Stop and fix the kernel whenever `ok` is `false` (`max_deepgemm_rel_diff > rtol_cos` or `max_abs_diff > atol`) before trusting `median_us`. When localizing an end-to-end layer divergence across dumps, confirm embedding output alignment first (decode step `k` matches prefill row `prompt_len + k`); the first module whose inputs match while its output diverges is the faulty operator.

## Platform and tile defaults

- `--device auto` selects `cuda:0` on CUDA (`CUDA_VISIBLE_DEVICES`), ROCm (`HIP_VISIBLE_DEVICES`), and MetaX MACA (`MACA_VISIBLE_DEVICES`), `npu:0` on Huawei Ascend (`ASCEND_RT_VISIBLE_DEVICES`), `mps`, or `cpu`.
- Power-of-two starting block sizes: `BLOCK_SIZE = 1024` (Hopper / CDNA3) or `512` (Ampere / MetaX C500) for elementwise and row-wise kernels; `(128, 256, 64)` or `(64, 128, 32)` for tiled GEMMs; fit AI Core Unified Buffer (UB) and Cube alignment on Ascend NPU.

## Attribution

Adapted from Apache-2.0 kernel-writing guides, sync-free PyTorch rules, activation dumpers, and cosine comparators in `NVIDIA/TensorRT-LLM` (`kernel-triton-writing`, `perf-torch-sync-free`), `InferMatrixLab/InferRSI`, `sgl-project/sglang` (`dumper.py`, `dump_comparator.py`, `state_capturer`), and `Truth-Ke/InferRSI-Serving`.
