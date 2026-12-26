---
name: cache-compile-and-warm-load
description: Bind persistent compiler and JIT caches across container or server restarts, verify safetensors shard completeness, pre-warm reclaimable Host-RAM PageCache, and manage SGLang or vLLM GPU IPC weight daemons when cold kernel compilation or checkpoint disk I/O slows down iteration.
---

# Persistent Compiler Caching and Warm Weight Loading

Resolve `scripts/warm_weights.py` relative to this `SKILL.md` directory. All subcommands run on Python 3.10+ with zero third-party packages.

## 1. Separate fixed startup cost from steady-state serving

Account process startup (`init`, shard headers, disk or IPC weight load, JIT kernel compilation, device graph capture, and warmup requests) separately from timed serving TTFT and TPOT. Confirm warmup completion by checking populated compiler cache directories and zero JIT compilation events inside the timed window rather than sleeping for a fixed number of seconds.

| Startup Bottleneck | Observable Symptom | Fix |
| --- | --- | --- |
| Ephemeral container `/tmp` cache | 10-15 min Triton, TileLang, or Inductor rebuild after `docker run --rm` | Bind host-persistent cache directories per hostname and build slot |
| Cold network or NVMe shard reads | 60-300 s checkpoint load across `TP/DP/EP` restarts | Pre-warm reclaimable OS PageCache via `prewarm-pagecache` |
| Repeated identical-topology restarts | Re-deserializing identical shard layouts on every trial | Attach zero-copy GPU IPC weight daemon (`sglang-daemon` or `vllm-daemon`) |
| Unverified or partial download | Worker crash mid-load on truncated or `.incomplete` shard | Run `verify-shards` against `*.safetensors.index.json` upfront |

## 2. Bind per-host persistent compiler caches

Isolate writable compiler and JIT caches under `hosts/$(hostname -s)` whenever multiple nodes share NFS or Lustre storage so concurrent workers never corrupt SQLite cache locks or cross-host binaries. Share only read-only `$CACHE_HOME/hf` weights across hosts:

```bash
export CACHE_HOME="/data/persistent_inference_cache"
HOST_CACHE="$CACHE_HOME/hosts/$(hostname -s)"
mkdir -p "$HOST_CACHE"/{triton,tilelang,inductor,flashinfer,sglang_jit,ccache,xdg} \
  "$HOST_CACHE/torch_ext/slot_${SLOT_ID:-0}" "$CACHE_HOME/hf"

export TRITON_CACHE_DIR="$HOST_CACHE/triton"
export TILELANG_CACHE_DIR="$HOST_CACHE/tilelang"
export TORCHINDUCTOR_CACHE_DIR="$HOST_CACHE/inductor"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export FLASHINFER_WORKSPACE_BASE="$HOST_CACHE/flashinfer"
export SGLANG_JIT_CACHE_DIR="$HOST_CACHE/sglang_jit"
export TORCH_EXTENSIONS_DIR="$HOST_CACHE/torch_ext/slot_${SLOT_ID:-0}"
export CCACHE_DIR="$HOST_CACHE/ccache"
export XDG_CACHE_HOME="$HOST_CACHE/xdg"
export HF_HOME="$CACHE_HOME/hf"

export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export FLASHINFER_DISABLE_VERSION_CHECK=1
```

Mount `-v "$CACHE_HOME:$CACHE_HOME"` into Docker containers and inspect any vendor launcher scripts that reset cache variables back to `/tmp`. Keep health-check timeouts aware of active `ptxas`, `nvcc`, `mxcc`, or `tilelang` compiler subprocesses during first-run long-context warmup.

| Accelerator Platform | Additional Cache and Environment Variables |
| --- | --- |
| NVIDIA CUDA | `CUDA_CACHE_PATH="$HOST_CACHE/nv_ComputeCache"` and `CUDA_CACHE_MAXSIZE=2147483648` |
| AMD ROCm / HIP | `MIOPEN_USER_DB_PATH="$HOST_CACHE/miopen_db"`, `MIOPEN_CUSTOM_CACHE_DIR="$HOST_CACHE/miopen_cache"`, `PYTORCH_TUNABLEOP_FILENAME="$HOST_CACHE/tunableop_%d.csv"` |
| MetaX MACA | `MACA_PATH=/opt/maca` and `/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib` on `LD_LIBRARY_PATH` |
| Huawei Ascend NPU | `ASCEND_CACHE_PATH="$HOST_CACHE/ascend_atc"` and `TORCH_NPU_COMPILER_CACHE_DIR="$HOST_CACHE/npu_inductor"` |

## 3. Verify shards and warm PageCache or GPU IPC daemons

Fault checkpoint shards into reclaimable Linux PageCache (checks `MemAvailable >= 1.30x` checkpoint size first, avoiding non-reclaimable `/dev/shm` tmpfs pinning):

```bash
python3 scripts/warm_weights.py verify-shards --model-path "$MODEL_PATH"
python3 scripts/warm_weights.py prewarm-pagecache --model-path "$MODEL_PATH" --threads 16
```

When per-device HBM headroom can spare 300-600 MiB for a sidecar context and the sharding tuple `(model, TP, DP, PP, EP, dtype, quant)` stays fixed, start a zero-copy GPU IPC weight daemon for sub-second weight attachment:

```bash
# SGLang IPC daemon (BF16, FP16, and block-wise FP8 checkpoints; pass printed env + --weight-cache-mode client)
python3 scripts/warm_weights.py sglang-daemon start \
  --state-dir "$CACHE_HOME/wc_state" --model-path "$MODEL_PATH" --tp 4

# vLLM preload IPC daemon (launch vllm serve with --load-format ipc_cache)
python3 scripts/warm_weights.py vllm-daemon start \
  --state-dir "$CACHE_HOME/wc_state" --model-path "$MODEL_PATH" --tp 4

# Always stop active IPC daemons before changing TP/DP/EP/PP sharding:
python3 scripts/warm_weights.py sglang-daemon stop --state-dir "$CACHE_HOME/wc_state"
```

## Attribution

Adapted from Apache-2.0 startup-accounting, shard-verification, IPC weight-cache, and environment conventions in `InferMatrixLab/InferRSI`, `foundation-model-stack/fastsafetensors`, and `sgl-project/sglang` (`env-var-conventions`, `weight_cache`).
