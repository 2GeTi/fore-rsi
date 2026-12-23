---
name: cache-compile-and-warm-load
description: Eliminate 10-to-15-minute cold JIT kernel recompilations and repeated checkpoint disk reads at session startup by binding persistent compiler caches to host storage, verifying safetensors shard completeness, pre-warming Host-RAM PageCache, and managing GPU IPC weight daemons.
---

# Persistent Compiler Caching and Warm Weight Loading

Run this skill at the start of an inference campaign (`STUDY_ENVIRONMENT` and `#0` setup) whenever engine restarts, container launches, or new candidate worktrees would otherwise recompile Triton, TileLang, TorchInductor, FlashInfer, or C++ extensions from scratch or reread hundred-gigabyte checkpoints from cold storage.

## 1. Judge the load and startup path on four dimensions

Before changing launch scripts, locate where fixed startup wall-clock goes and account it separately from per-request serving latency:

| Dimension | Options | Diagnostic Question |
| --- | --- | --- |
| Source | Network filesystem / local NVMe / OS PageCache / GPU IPC | Where do checkpoint bytes travel from on each restart? |
| Format | Many small per-tensor reads vs coalesced `safetensors` shards | Is startup limited by byte volume or round-trip syscall count? |
| Placement | Host staging + H2D copy vs direct zero-copy IPC device pointers | Does every restart re-deserialize and re-copy identical weights? |
| Duplication | Ephemeral container `/tmp` JIT builds vs shared host cache mounts | Does `docker run --rm` or a fresh worktree wipe compiled kernels? |

Accounting rules from upstream production harnesses:

- Split fixed process startup (`init`, `header`, `io`, `tensor instantiation`, `JIT compile`, `graph capture`, `warmup`) from steady-state request timing; never amortize startup into TTFT or TPOT.
- Validate warmup by cache-hit criteria rather than total elapsed seconds: check populated compiler cache directories, graph-capture bucket logs, and zero JIT compilation events during the timed window. Mismatched warmup shapes silently warm the wrong kernel specializations.

## 2. Bind per-host persistent compiler caches and verify multi-node connectivity

Export a persistent cache root (never an unmounted `/tmp` inside `docker run --rm`, which wipes compiled binaries on container exit and costs 10-15 minutes per restart). When multiple hosts share an NFS or Lustre filesystem, isolate every writable compiler and JIT cache under `<cache_dir>/hosts/<hostname>/` (and `TORCH_EXTENSIONS_DIR` per build slot) so concurrent nodes never corrupt SQLite/file locks or cross-host binaries, sharing only read-only `$CACHE_HOME/hf` weights and captured reference tensors across hosts:

```bash
export CACHE_HOME="/path/to/persistent/cache_root"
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

# Skip redundant startup version checks and 65k-shape eager precompile sweeps during iteration:
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export FLASHINFER_DISABLE_VERSION_CHECK=1
```

When launching inside Docker, mount `-v "$CACHE_HOME:$CACHE_HOME"` explicitly and check any existing wrapper scripts (such as vendor `serve-*.sh` launchers) that override `TRITON_CACHE_DIR`, `TILELANG_CACHE_DIR`, or `TORCHINDUCTOR_CACHE_DIR` back to `/tmp`. On multi-node clusters, run a `<5 s` dual-ended cross-host connectivity and RDMA/NIC/GID consistency precheck during `STUDY_ENVIRONMENT`, scope `find` and `grep` strictly to session-owned directories (never scanning shared NFS/Lustre root trees), and make health-timeout watchdogs compiler-aware so active `compile_worker`, `ptxas`, `nvcc`, `mxcc`, or `tilelang` subprocesses compiling a cold long-context shape are never killed as a hung `/health` endpoint.

## 3. Verify checkpoint shards and pre-warm Host-RAM PageCache or GPU IPC

Use `scripts/warm_weights.py` (zero third-party dependencies, Python 3.10+) to check structural shard integrity and eliminate cold disk I/O:

```bash
WARM_SCRIPT="<session>/runtime/skills/skills/cache-compile-and-warm-load/scripts/warm_weights.py"

# 1) Verify shard completeness against *.safetensors.index.json weight_map (.incomplete = in-flight)
python3 "$WARM_SCRIPT" verify-shards --model-path "$MODEL_PATH"

# 2) Fault shards into reclaimable OS PageCache (>35 GB/s RAM reads across any TP/DP/EP reshard)
python3 "$WARM_SCRIPT" prewarm-pagecache --model-path "$MODEL_PATH" --threads 16
```

Unlike copying weights into `/dev/shm` (`Shmem`, which pins non-reclaimable tmpfs memory and risks host OOM), `prewarm-pagecache` checks `MemAvailable >= 1.30x` checkpoint size first and uses `POSIX_FADV_WILLNEED` plus parallel 16 MiB sequential reads so pages remain kernel-reclaimable.

When HBM headroom can absorb `~300-600 MiB` of per-device sidecar context and the sharding tuple `(model, TP, DP, PP, EP, dtype, quant)` stays fixed across restarts, attach zero-copy GPU IPC weight daemons (`<1 s` weight load):

```bash
# SGLang zero-copy IPC daemon (supports BF16/FP16 and block-wise FP8 checkpoints)
python3 "$WARM_SCRIPT" sglang-daemon start \
  --state-dir "$CACHE_HOME/wc_state" --model-path "$MODEL_PATH" --tp 4
# Launch server with printed SGLANG_WEIGHT_CACHE_* env vars and --weight-cache-mode client

# vLLM preload IPC daemon
python3 "$WARM_SCRIPT" vllm-daemon start \
  --state-dir "$CACHE_HOME/wc_state" --model-path "$MODEL_PATH" --tp 4
# Launch server with --load-format ipc_cache
```

Always run `sglang-daemon stop` or `vllm-daemon stop` before changing `TP/DP/EP/PP` topology so old sidecars release HBM cleanly. When multiple accelerator cards are available for the campaign, keep resident servers warm in HBM across trials and combine with `hot-reload-live-server` rather than tearing down weights between candidates.

## Platform-specific cache variables

- NVIDIA CUDA: also export `CUDA_CACHE_PATH="$HOST_CACHE/nv_ComputeCache"` and `CUDA_CACHE_MAXSIZE=2147483648` to persist PTX-to-SASS driver JIT binaries per host.
- AMD ROCm / HIP: also export `MIOPEN_USER_DB_PATH="$HOST_CACHE/miopen_db"`, `MIOPEN_CUSTOM_CACHE_DIR="$HOST_CACHE/miopen_cache"`, and `PYTORCH_TUNABLEOP_FILENAME="$HOST_CACHE/tunableop_%d.csv"`.
- MetaX MACA: ensure `MACA_PATH=/opt/maca` and `/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib` sit on `LD_LIBRARY_PATH` before JIT compilation; persist `TILELANG_CACHE_DIR` and `TRITON_CACHE_DIR` per host on disk because cold TileLang/MACA builds take 10-15 minutes.
- Huawei Ascend NPU: also export `ASCEND_CACHE_PATH="$HOST_CACHE/ascend_atc"` and `TORCH_NPU_COMPILER_CACHE_DIR="$HOST_CACHE/npu_inductor"` so CANN graph/operator binaries persist across restarts.

## Attribution

Adapted from Apache-2.0 startup-accounting, shard-verification, IPC weight-cache, and environment conventions in `InferMatrixLab/InferRSI` (`weight-loading-optimization`), `foundation-model-stack/fastsafetensors`, and `sgl-project/sglang` (`env-var-conventions`, `weight_cache`).
