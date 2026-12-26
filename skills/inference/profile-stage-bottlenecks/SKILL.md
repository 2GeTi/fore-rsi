---
name: profile-stage-bottlenecks
description: Capture and parse stage-separated prefill and decode PyTorch profiler traces on SGLang, vLLM, TensorRT-LLM, or TokenSpeed across CUDA, ROCm, MetaX MACA, and Ascend NPU. Use when attributing GPU kernel hotspots, host dispatch gaps, stream overlap, fusion opportunities, or real environment-variable gates.
---

# Stage-Separated Profiler Triage, Catalog Lookup, and Env-Gate Verification

All scripts live under `scripts/` relative to this `SKILL.md` directory and run on Python 3.10+ with zero third-party packages.

| Script | Responsibility |
| --- | --- |
| `scripts/stage_trace_inventory.py` | Capture stage-split `EXTEND` and `DECODE` eager traces, reconstruct Kineto or MACA `python_function` call stacks, strip first-use compile noise, and compute GEMM Roofline floors |
| `scripts/analyze_llm_torch_profile.py` | Print three compact Markdown triage tables: kernel source mapping, stream overlap opportunities, and fusion opportunities |
| `scripts/scan_env_gates.py` | Walk AST function scopes on observed eager call stacks to find reachable environment reads and conditional `if` gates in running source |
| `scripts/diff_inventory.py` | Compare baseline and variant `op_inventory.csv` or `op_inventory.json` at `family`, `code`, or `row` granularity |

## 1. Stage-capture prerequisites

1. Separate prefill (`EXTEND`) from decode (`DECODE`): prefill and decode execute distinct kernel families and hit different compute, collective, or memory-bandwidth limits.
2. Capture an eager mapping pass (`--cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled` or `--disable-cuda-graph`): static device graphs collapse all kernels into one graph-launch event without Python forward frames. Pair the eager mapping trace with an optional graph-on formal trace when measuring stream overlap or launch gaps.
3. Warm up with shape-matched requests, use unique non-cached prompts, and disable or flush prefix caches before arming `/start_profile` so cold JIT compilation, autotuning (`do_bench`), and radix-cache hits do not distort steady-state counts. Always inspect `site-packages` inside the running server environment rather than assuming a local repo checkout matches the deployed version.

## 2. Capture, parse Roofline inventory, and run three-table triage

```bash
# 1) Capture stage-separated eager traces (pass --engine vllm --no-profile-by-stage for vLLM)
python3 scripts/stage_trace_inventory.py capture \
  --engine sglang --url http://127.0.0.1:30000 \
  --out-dir runs/traces/base_eager \
  --num-steps 5 --warmup-requests 2 --prompt-words 1024 --max-new-tokens 16

# 2) Recover Python file:line:func stacks, host launch gaps, and GEMM Roofline saveable bounds
python3 scripts/stage_trace_inventory.py parse runs/traces/base_eager \
  --out-dir runs/traces/base_eager/inventory --rank 0 \
  --hardware-json '{"name":"target-accel","hbm_gbs":3350,"peak_tops":{"BF16":989,"FP8":1979,"INT8":1979}}'

# 3) Print kernel, overlap-opportunity, and fuse-opportunity tables
#    (for graph-off + graph-on overlap triage, pass --mapping-input DIR_EAGER --formal-input DIR_GRAPH)
python3 scripts/analyze_llm_torch_profile.py \
  --framework auto --input runs/traces/base_eager
```

For vLLM live capture, start `vllm serve` with `--profiler-config '{"profiler":"torch","torch_profiler_dir":"runs/traces/vllm_map"}'` and pass that directory as `--out-dir`.

## 3. Route the dominant bottleneck before editing code

Do not read `references/` upfront. Consult the reference catalogs only when the triage tables expose split adjacent kernels or exposed collective/branch windows:

| Dominant Signal in `stage_summary.json` / Triage Tables | Physical Cause | Next Step |
| --- | --- | --- |
| High `exposed_host_or_bubble_gap_us` (low `device_duty_cycle_pct`) | Host dispatch gaps, `.item()` / `.cpu()` syncs, or Python overhead | Enable device graphs, remove host syncs, or overlap scheduler prep before touching kernels |
| `work_kind == "communication"` dominates `pct_stage_busy` | Exposed `nccl`, `rccl`, `mccl`, or `hccl` collectives serialize the step | Search `references/overlap-catalog.md` for `allreduce_fusion`, SBO, or dual-stream branch overlap |
| Split adjacent kernels (`add + rmsnorm + quant`, `qknorm + rope + kv_store`, `silu_mul + quant`) | Redundant DRAM round-trips between producer and consumer ops | Grep `references/fuse-overlap-catalog.md` and `references/vllm-torch-compile-fusions.md` for existing mainline fusions |
| Single compute kernel with large `saveable_us_max` above `roofline_floor_us_avg` | Suboptimal GEMM, MoE, or attention tiling for current shape/quantization | Snapshot Rank-0 tensors and tune on 1 device in under 5 s |
| `gpu_us_avg` already near `roofline_floor_us_avg` | Kernel saturates HBM bandwidth or tensor cores for current bytes/FLOPs | Reduce total bytes or step count structurally (quantization layout, KV compression, or speculative decoding) |

## 4. Verify real environment gates and A/B call-site diffs

Section comments in `environ.py` frequently lag behind real `if` guards. Scan the running Python/C++ source tree against observed call stacks and verify A/B dispatch changes at `--level code`:

```bash
python3 scripts/scan_env_gates.py \
  --inventory runs/traces/base_eager/inventory/op_inventory.json \
  --source-root /opt/conda/lib/python3.10/site-packages/sglang \
  --out runs/traces/env_leads

python3 scripts/diff_inventory.py \
  --baseline runs/traces/base_eager/inventory/op_inventory.csv \
  --variant runs/traces/variant_eager/inventory/op_inventory.csv \
  --level code --out runs/traces/ab_diff
```

## Platform notes

- MetaX MACA (`torch 2.10+metax`): `nsys` and `ncu` are unavailable, and `with_stack=True` emits `python_function` (`Python id` / `Python parent id`) plus `mtgpu_runtime` events instead of `args.stack`. `stage_trace_inventory.py` reconstructs full stacks automatically; ensure `MACA_PATH=/opt/maca` and `/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib` are in `LD_LIBRARY_PATH`.
- Huawei Ascend NPU (`torch_npu.profiler`): pairs `AscendCL` / `acl_runtime` launches with `aclnn*` and `hccl` / `hcom` kernels; pass `--rank-tag rank` when trace filenames use `_rank0` suffixes.

## Attribution

Adapted from Apache-2.0 profiler triage, fusion catalogs, and eager stack-recovery playbooks in `sgl-project/sglang` (`llm-torch-profiler-analysis`), `Truth-Ke/InferRSI-Serving` (`sglang-eager-op-inventory`), `InferMatrixLab/InferRSI`, and `Aston-zeal/RSInfer-ascend`.
