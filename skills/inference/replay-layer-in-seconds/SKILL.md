---
name: replay-layer-in-seconds
description: Capture Rank-0 sublayer activations, non-contiguous memory strides, quantization scales, and live MoE, sparse-attention, or speculative routing indices from a running model, apply universal kernel-writing correctness rules, and verify plus benchmark candidate kernels on a single accelerator in under 5 seconds.
---

# Sublayer Tensor Capture, Kernel Correctness Rules, and Single-Device Replay

Use this skill after `profile-stage-bottlenecks` confirms a device-bound sublayer (`attn`, `mla`, `indexer`, `kda`, `moe`, `mlp`, `norm`, or speculative `dflash`, `dspine`, `eagle`, `mtp`). Instead of occupying an 8-device cluster for 10 minutes on every kernel edit or benchmarking synthetic `torch.randn` tensors that hide non-contiguous strides and MoE routing skew, snapshot live Rank-0 inputs once and screen candidate kernels on 1 idle card in `<5 s`.

## 1. Decide whether to write a custom kernel and pick the right DSL

Write or fuse a custom kernel only when at least one physical condition holds:

- Two or more adjacent ops share intermediate activations (`RMSNorm + dynamic INT8/FP8 quant`, `SiLU-Mul + quant`, `QK-norm + RoPE + paged KV store`, `MoE gather + Grouped GEMM + SwiGLU`) so fusion eliminates DRAM round-trip bytes rather than merely removing Python call wrappers.
- A profiled hotspot runs well above its Roofline floor (`saveable_us_max` large) because the target quantization layout (`W8A8`, block `FP8`, weight swizzle), sparse top-k indexer, linear-attention state recurrence (`KDA`, `GDN`, `causal_conv1d`), or speculative drafter/verifier (`DFlash2`, `DSpine2`, `MTP`) lacks a tuned shape specialization.

Keep vendor libraries (`cublas`/`cutlass`, `rocblas`/`hipblaslt`, `mcblas`/`mctlass`, `aclnn`) for standalone dense GEMMs or single elementwise ops, and route host-idle gaps to graph capture or sync removal instead of kernel code.

| Kernel Pattern | NVIDIA CUDA | AMD ROCm / MetaX MACA | Huawei Ascend NPU |
| --- | --- | --- | --- |
| Fused elementwise, norm+quant, RoPE+KV store, reductions | Triton (`@triton.jit`) | Triton / TileLang | TileIR / AscendC |
| Tiled / Grouped MoE GEMM, custom W8A8 or block-FP8 swizzle | CuTe DSL / CUTLASS / Triton | TileLang / Triton / C++ (`mctlass` / `hipblaslt`) | AscendC cube unit |
| Sparse / linear attention (`MLA`, `DSA`, `KDA`, `GDN`) & draft blocks | TileLang / CuTe DSL / Triton | TileLang / Triton | AscendC / TileIR |

## 2. Six universal kernel correctness laws (check before every benchmark)

Violating any of these rules produces silent numerical corruption or breaks device graph capture:

1. Cast transcendentals (`exp`, `log`, `erf`, `tanh`, `sigmoid`) through FP32: `tl.exp(x.to(tl.float32)).to(x.dtype)`. Passing FP16/BF16 directly into transcendental intrinsics yields undefined or low-precision drift.
2. Never call `.item()`, `.cpu()`, `.tolist()`, or `bool(tensor)` inside a kernel wrapper: each host read forces a `50-100 us` device sync in eager mode and crashes static device graph capture immediately.
3. Guard C truncation-toward-zero integer division on negative offsets: Triton, C++, and NPU DSLs evaluate `-7 // 2 == -3` and `-7 % 2 == -1` (unlike Python floor division). Keep index arithmetic non-negative or normalize via `(idx % BLOCK + BLOCK) % BLOCK`.
4. Pre-allocate or accept `out=` buffers outside hot loops so Python tensor allocation never sits on the per-step path.
5. Declare `tl.float32` accumulators explicitly in `tl.dot` (`acc = tl.zeros((BM, BN), dtype=tl.float32)`): Triton does not auto-promote FP16/BF16/INT8 dot accumulators.
6. Always mask loads and stores (`mask = offsets < n_elements`) whenever token counts or hidden slices are not guaranteed multiples of `BLOCK_SIZE`, and test non-contiguous input `stride()` views rather than assuming contiguous rows.

## 3. Capture real-traffic snapshots and replay in `<5 s` on 1 device

Use `scripts/layer_capture_replay.py` (zero third-party dependencies, Python 3.10+):

```bash
REPLAY_SCRIPT="<session>/runtime/skills/skills/replay-layer-in-seconds/scripts/layer_capture_replay.py"

# 1) Generate lazy Rank-0 capture hook (skips active graph capture; auto-detaches after max_total)
python3 "$REPLAY_SCRIPT" install-hook \
  --hook-dir /path/to/shared/capture_hook \
  --out-dir /path/to/cache/captures \
  --module-regex "attn|mla|indexer|kda|moe|rmsnorm|dflash|dspine|mtp" \
  --include-draft --max-per-bucket 1 --max-total 16

# Launch server once with PYTHONPATH="/path/to/shared/capture_hook:$PYTHONPATH" FORERSI_LAYER_CAPTURE=1
# (in eager mode or with 1 ungraphed prefill + decode probe), then inspect captured buckets & routing skew:
python3 "$REPLAY_SCRIPT" list --out-dir /path/to/cache/captures

# 2) Verify parity first, then benchmark L2-flushed Event latency + Roofline on 1 free card (<5s)
python3 "$REPLAY_SCRIPT" replay \
  --snapshot /path/to/cache/captures/01_model_layers_0_mlp_decode_n4.pt \
  --target /path/to/workspace/custom_ops/fused_moe.py:candidate_moe_forward \
  --baseline-target /path/to/base/custom_ops/fused_moe.py:baseline_moe_forward \
  --rtol-cos 1e-3 --atol 2e-2 --flush-l2-mb 64 \
  --peak-bw-gbs 3350 --peak-tops 1979
```

When localizing an end-to-end layer divergence across dumps, prove row alignment at the embedding output first (decode step `k` must bit-match prefill row `prompt_len + k`); the first module whose inputs match while its output diverges is the faulty operator. Once a candidate passes `replay` parity (`max_deepgemm_rel_diff <= rtol_cos`) and beats baseline `median_us`, hot-swap it into the full multi-device server via `hot-reload-live-server`.

## Platform-specific device and tile notes

- Device isolation & auto-selection: `--device auto` selects `cuda:0` on NVIDIA CUDA (`CUDA_VISIBLE_DEVICES`), AMD ROCm (`HIP_VISIBLE_DEVICES`), and MetaX MACA (`MACA_VISIBLE_DEVICES`), `npu:0` on Huawei Ascend (`ASCEND_RT_VISIBLE_DEVICES` with `torch_npu`), `mps` on Apple Silicon, or `cpu`.
- Starting block sizes: start Triton elementwise kernels at `BLOCK_SIZE = 1024` (Hopper / CDNA3) or `512` (Ampere / MetaX C500) using powers of two; start GEMM tiles around `(128, 256, 64)` or `(64, 128, 32)`; on Ascend NPU, size TileIR / AscendC tiles to fit the AI Core Unified Buffer (UB) and match Cube alignment.

## Attribution

Adapted from Apache-2.0 kernel-writing rules, activation dumpers, routing capturers, and cosine comparators in `InferMatrixLab/InferRSI` (`kernel-writing-guide`, derived from `NVIDIA/TensorRT-LLM`), `sgl-project/sglang` (`dumper.py`, `dump_comparator.py`, `state_capturer`), and `Truth-Ke/InferRSI-Serving`.
