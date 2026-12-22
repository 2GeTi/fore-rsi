---
name: profile-stage-bottlenecks
description: Capture stage-separated prefill and decode PyTorch profiler traces across SGLang, vLLM, and TensorRT-LLM, render kernel, overlap-opportunity, and fuse-pattern triage tables against upstream catalogs, recover Python source stacks across Kineto and python_function traces, and compute GEMM Roofline saveable bounds.
---

# Stage-Separated Profiler Triage, Fusion Catalog Lookup, and Roofline Attribution

Use this skill during `#0` baseline profiling and whenever the limiting bottleneck shifts. Work top-down from the frozen serving objective (TTFT, TPOT, or steady-state goodput) to stage-separated timelines before editing any kernel or scheduler flag: a faster kernel on an overlapped or off-critical-path stream is not a faster service.

## 1. Non-negotiable stage-capture invariants

1. Separate prefill (`EXTEND`) from decode (`DECODE`): prefill is typically compute-bound or collective-bound across thousands of tokens, while decode is memory-bandwidth-bound or host-dispatch-bound at small batch sizes. Profiling one mixed prompt hides both limits.
2. Pair an eager mapping trace with an optional formal graph-on trace: replaying a static device graph (`CUDA Graph`, `HIP Graph`, `MACA Graph`, `ACLGraph`) hides individual kernels inside one graph-launch event and skips Python forward frames. Capture a graph-off mapping pass to recover `kernel -> runtime launch -> cpu_op -> Python file:line:func`, and compare against a graph-on formal pass when diagnosing stream overlap or launch gaps.
3. Warm up with shape-matched requests and use unique non-cached token sequences (plus cache flush) before arming `/start_profile` so cold JIT compilation (`Triton`, `TileLang`, `TorchInductor`), autotuning (`do_bench`), and unintended prefix-cache hits never pollute the active window.

## 2. Run source-attributed Roofline inventory and three-table fusion triage

All scripts live under `scripts/` and require zero third-party packages:

```bash
PROF_DIR="<session>/runtime/skills/skills/profile-stage-bottlenecks"

# A) Capture stage-separated eager traces from SGLang (or pass --engine vllm --no-profile-by-stage)
python3 "$PROF_DIR/scripts/stage_trace_inventory.py" capture \
  --engine sglang --url http://127.0.0.1:30000 \
  --out-dir /path/to/traces/base_eager \
  --num-steps 5 --warmup-requests 2 --prompt-words 1024 --max-new-tokens 16

# B) Recover Kineto or python_function call stacks, host launch gaps, and GEMM Roofline floors
python3 "$PROF_DIR/scripts/stage_trace_inventory.py" parse /path/to/traces/base_eager \
  --out-dir /path/to/traces/base_eager/inventory --rank 0 \
  --hardware-json '{"name":"target-accel","hbm_gbs":3350,"peak_tops":{"BF16":989,"FP8":1979,"INT8":1979}}'

# C) Render SGLang/vLLM/TensorRT-LLM three-table triage (kernel, overlap-opportunity, fuse-pattern)
python3 "$PROF_DIR/scripts/analyze_llm_torch_profile.py" \
  --framework auto --input /path/to/traces/base_eager
```

For vLLM live capture, launch `vllm serve` with `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/path/to/traces/vllm_map"}'` and pass that exact `--out-dir`. For two-trace overlap triage (graph-off mapping + graph-on formal), pass `--mapping-input <eager_dir> --formal-input <graph_dir>` to `analyze_llm_torch_profile.py`.

## 3. Attribute the dominant scope and check upstream catalogs before inventing kernels

Classify the top steady-state scopes from `stage_summary.json` and the three triage tables:

| Observed Dominant Cost | Physical Reading | Next Diagnostic or Optimization Action |
| --- | --- | --- |
| High `exposed_host_or_bubble_gap_us` (`device_duty_cycle_pct` low) | Accelerator idles waiting on Python dispatch, `.item()` / `.cpu()` syncs, or stream waits | Enable static device graphs, remove host syncs, or overlap scheduler prep before touching kernels |
| `work_kind == "communication"` dominates `pct_stage_busy` | Exposed collectives (`nccl`, `rccl`, `mccl`, `hccl`) serialize step progress | Check `references/overlap-catalog.md` for custom all-reduce, fused `allreduce_rmsnorm`, or dual-stream shared-expert / routed-expert overlap |
| Split adjacent kernels (`add + rmsnorm + quant`, `qknorm + rope + kv_store`, `silu_mul + quant`, MoE permute) | Extra DRAM round-trips between producer and consumer ops | Consult `references/fuse-overlap-catalog.md` and `references/vllm-torch-compile-fusions.md` first to see whether a mainline fusion is disabled or shape-gated |
| Single `compute` kernel with large `saveable_us_max` above `roofline_floor_us_avg` | Suboptimal GEMM/MoE/attention tiling or quantization layout | Extract Rank-0 tensors with `replay-layer-in-seconds` for `<5 s` single-device tuning |
| `gpu_us_avg` already near `roofline_floor_us_avg` (L1/L2 ceiling reached) | Kernel saturates HBM bandwidth or tensor cores for current bytes/FLOPs | Change total bytes or step count structurally (fused dynamic quantization, KV layout, or block-parallel speculative decoding such as `DFlash2` / `DSpine2` / `MTP`) and estimate end-to-end gain via Amdahl's law `S = 1 / sum(f_i / s_i)` |

## 4. Verify real environment gates and A/B operator diffs

Never trust `environ.py` comments or group headers; inspect the running `site-packages` source and confirm A/B call deltas at `--level code`:

```bash
# Discover all env vars read inside observed eager forward functions (or pass --env-var <NAME>)
python3 "$PROF_DIR/scripts/scan_env_gates.py" \
  --inventory /path/to/traces/base_eager/inventory/op_inventory.json \
  --source-root /path/to/running/sglang_or_plugin --out /path/to/traces/env_leads

# Confirm an env flag or patch actually changed kernel dispatch at the target Python call site
python3 "$PROF_DIR/scripts/diff_inventory.py" \
  --baseline /path/to/traces/base_eager/inventory/op_inventory.csv \
  --variant /path/to/traces/variant_eager/inventory/op_inventory.csv \
  --level code --out /path/to/traces/ab_diff
```

## Platform-specific profiler notes

- NVIDIA CUDA and AMD ROCm/HIP: Kineto emits `cuda_runtime` / `cuda_driver` or `hip_runtime` launch events with `args.stack` (`cublas`/`cutlass`/`deep_gemm`/`nccl` on CUDA; `rocblas`/`hipblaslt`/`composable_kernel`/`rccl` on ROCm).
- MetaX MACA (`mx-smi`, `torch 2.10+metax`): `nsys` and `ncu` are absent, and `torch.profiler` (`with_stack=True`) leaves `args.stack` empty while emitting `python_function` (`Python id` / `Python parent id`) and `mtgpu_runtime` events. `stage_trace_inventory.py` recovers full engine and external-plugin stacks via `bisect` containment and classifies `mcblas`, `mctlass`, and `mccl` kernels.
- Huawei Ascend NPU (`npu-smi`, `torch_npu.profiler`): `AscendCL` / `acl_runtime` launches pair with `aclnnMatmul`, `aclnnQuantMatmul`, `aclnnGroupedMatmul`, and `hccl` / `hcom` collectives; pass `--rank-tag rank` when filenames use `_rank0` suffixes.

## Attribution

Adapted from Apache-2.0 profiler triage, fusion catalogs, eager stack-recovery, and ceiling-analysis playbooks in `sgl-project/sglang` (`llm-torch-profiler-analysis`), `Truth-Ke/InferRSI-Serving` (`eager`), `InferMatrixLab/InferRSI` (`diagnose-inference-bottleneck`, `performance-ceiling-analysis`), and `Aston-zeal/RSInfer-ascend`.
