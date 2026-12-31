# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
# Adapted from Apache-2.0 activation dumping, routing capture, and cosine parity tools in
# sgl-project/sglang (dumper.py, dump_comparator.py, state_capturer) and Truth-Ke/InferRSI-Serving.

"""Multi-platform sublayer tensor/routing capturer and single-device `<5s` offline replay harness.

Decouples operator, quantization, and speculative-layer iteration from multi-device (`TP=8`,
multi-hundred-GB) server launches across NVIDIA CUDA, AMD ROCm/HIP, MetaX MACA, Huawei Ascend NPU
(`torch_npu`), Apple MPS, and CPU fallbacks:
  1. `install-hook` / `SublayerCaptureSession`: Attaches bounded PyTorch forward hooks on Rank 0
     matching a module-name regex (`attn|mla|indexer|kda|moe|mlp|norm|dflash|dspine|eagle|mtp|draft`),
     optionally including SGLang speculative `is_draft_worker` runners (`FORERSI_CAPTURE_INCLUDE_DRAFT=1`),
     buckets prefill (`EXTEND`) vs decode/verify calls, snapshots exact physical tensor strides,
     quantization scales, and live MoE `topk_ids` / DSA `indexer_topk` / speculative selection
     indices, and auto-detaches at `max_per_bucket` for zero steady-state serving overhead.
  2. `replay`: Loads a `.pt` snapshot on 1 idle accelerator (`cuda:0`, `npu:0`, `mps`, or `cpu`),
     evaluates a candidate Python/Triton/TileLang/C++/AscendC callable or `nn.Module`, verifies
     DeepGEMM sync-free cosine relative error and `max_abs_diff`, benchmarks L2-flushed device
     Event latency, and reports achieved `HBM GB/s`, `TOPS`, and Roofline bottleneck regime.

Compatible with Python 3.10+ target inference containers with zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import os
import re
import runpy
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

_fcntl: Any = None
with contextlib.suppress(ImportError):
    import fcntl as _fcntl

__all__ = [
    "DEFAULT_MODULE_REGEX",
    "SublayerCaptureSession",
    "attach_sublayer_capturer",
    "compute_deepgemm_rel_diff",
    "install_sglang_capture_hook",
    "main",
    "replay_snapshot",
]

DEFAULT_MODULE_REGEX = (
    r"(?:attn|attention|mla|indexer|kda|moe|mlp|norm|dflash|dspine|eagle|mtp|draft)"
)
_ROUTING_KEY_RE = re.compile(
    r"(topk_ids|topk_idx|selected_experts|routed_experts|indexer_topk|expert_ids|"
    r"selected_indices|draft_tokens|accept_index|retrive_index)",
    re.IGNORECASE,
)


def _ensure_torch_backends(torch_mod: Any) -> None:
    """Import optional out-of-tree accelerator extensions such as `torch_npu` when installed."""
    if not torch_mod.cuda.is_available() and not hasattr(torch_mod, "npu"):
        with contextlib.suppress(ImportError):
            import torch_npu  # noqa: F401


def _resolve_default_device(torch_mod: Any) -> str:
    """Auto-detect `cuda:0` (CUDA/ROCm/MACA), `npu:0` (Ascend), `mps`, or `cpu`."""
    _ensure_torch_backends(torch_mod)
    if torch_mod.cuda.is_available():
        return "cuda:0"
    npu_mod = getattr(torch_mod, "npu", None)
    if (
        npu_mod is not None
        and callable(getattr(npu_mod, "is_available", None))
        and npu_mod.is_available()
    ):
        return "npu:0"
    mps_be = getattr(getattr(torch_mod, "backends", None), "mps", None)
    if (
        mps_be is not None
        and callable(getattr(mps_be, "is_available", None))
        and mps_be.is_available()
    ):
        return "mps"
    return "cpu"


def _is_stream_capturing(torch_mod: Any) -> bool:
    """Return True when the active CUDA/ROCm/MACA or Ascend NPU stream is recording a device graph."""
    with contextlib.suppress(Exception):
        if torch_mod.cuda.is_available() and torch_mod.cuda.is_current_stream_capturing():
            return True
    npu_mod = getattr(torch_mod, "npu", None)
    if npu_mod is not None:
        with contextlib.suppress(Exception):
            is_cap = getattr(npu_mod, "is_current_stream_capturing", None)
            if callable(is_cap) and bool(is_cap()):
                return True
    return False


class SublayerCaptureSession:
    """Attach bounded forward hooks on Rank 0 and persist strided tensor/routing snapshots.

    Capture flow:
        attach(model) --> filter rank == rank_filter & regex-match named_modules()
                      --> register forward hook (with child router/indexer/selector top-k spy)
                      --> on forward: skip graph capture, classify stage/token bucket
                      --> snapshot exact tensor storage/strides, scales, routing & output to `.pt`
                      --> auto-remove hook handles once max_per_bucket / max_total is reached
    """

    def __init__(
        self,
        out_dir: Path,
        *,
        module_regex: str = DEFAULT_MODULE_REGEX,
        max_per_bucket: int = 1,
        max_total: int = 16,
        rank_filter: int = 0,
        include_module_state: bool = False,
        max_state_mb: float = 128.0,
        worker_prefix: str = "",
    ) -> None:
        self.out_dir = out_dir.resolve()
        self.pattern = re.compile(module_regex)
        self.max_per_bucket = max(1, int(max_per_bucket))
        self.max_total = max(1, int(max_total))
        self.rank_filter = int(rank_filter)
        self.include_module_state = bool(include_module_state)
        self.max_state_bytes = int(max_state_mb * 1024 * 1024)
        self.worker_prefix = str(worker_prefix)
        self.bucket_counts: Counter[tuple[str, str]] = Counter()
        self.records: list[dict[str, Any]] = []
        self._handles: list[Any] = []
        self._active_routing: dict[str, Any] = {}

    def attach(self, model: Any) -> int:
        """Attach hooks to matched submodules on `rank_filter`, returning matched module count."""
        import torch
        import torch.distributed as dist

        _ensure_torch_backends(torch)
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != self.rank_filter:
            return 0
        self.out_dir.mkdir(parents=True, exist_ok=True)
        match_full_path = "." in self.pattern.pattern
        matched = 0
        for mod_name, module in model.named_modules():
            if not mod_name:
                continue
            leaf_name = mod_name.rsplit(".", 1)[-1]
            if re.search(r"(?:gate|router|topk|indexer|selector)", leaf_name, re.IGNORECASE):
                self._handles.append(
                    module.register_forward_hook(
                        functools.partial(self._spy_routing_output, mod_name, torch)
                    )
                )
            if not self.pattern.search(mod_name if match_full_path else leaf_name):
                continue
            matched += 1
            cb = functools.partial(self._on_target_forward, mod_name, torch)
            try:
                handle = module.register_forward_hook(cb, with_kwargs=True)
            except TypeError:
                handle = module.register_forward_hook(lambda m, a, o, fn=cb: fn(m, a, {}, o))
            self._handles.append(handle)
        return matched

    def detach(self) -> None:
        """Remove all active PyTorch forward hooks immediately."""
        while self._handles:
            self._handles.pop().remove()

    def _spy_routing_output(
        self, mod_name: str, torch_mod: Any, _mod: Any, _args: Any, output: Any
    ) -> None:
        if _is_stream_capturing(torch_mod):
            return
        int_dtypes = (torch_mod.int16, torch_mod.int32, torch_mod.int64)
        for label, tensor in _iter_named_tensors(output, prefix=mod_name):
            if tensor.dtype in int_dtypes and 1 <= tensor.ndim <= 3 and tensor.numel() > 0:
                self._active_routing[label] = tensor.detach().cpu().clone()

    def _on_target_forward(
        self,
        mod_name: str,
        torch_mod: Any,
        module: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if len(self.records) >= self.max_total:
            self.detach()
            return
        if _is_stream_capturing(torch_mod):
            return

        stage, num_tokens = _classify_stage_and_tokens(args, kwargs)
        rounded = max(1, num_tokens) if num_tokens <= 16 else (1 << (num_tokens - 1).bit_length())
        bucket = f"{stage}_n{rounded}"
        if self.bucket_counts[(mod_name, bucket)] >= self.max_per_bucket:
            return
        self.bucket_counts[(mod_name, bucket)] += 1

        safe_mod = re.sub(r"[^A-Za-z0-9_.-]+", "_", mod_name).strip("_")[-80:]

        routing: dict[str, Any] = {}
        prefix = f"{mod_name}."
        for r_key in list(self._active_routing):
            if r_key == mod_name or r_key.startswith(prefix):
                short_key = r_key[len(prefix) :] if r_key.startswith(prefix) else r_key
                routing[short_key] = self._active_routing.pop(r_key)
        int_dtypes = (torch_mod.int16, torch_mod.int32, torch_mod.int64)
        for src_label, src_obj in (("args", args), ("kwargs", kwargs), ("output", output)):
            for t_name, tensor in _iter_named_tensors(src_obj, prefix=src_label):
                if (
                    tensor.dtype in int_dtypes
                    and 1 <= tensor.ndim <= 3
                    and tensor.numel() > 0
                    and _ROUTING_KEY_RE.search(t_name)
                ):
                    routing[t_name] = tensor.detach().cpu().clone()

        state_blob: dict[str, Any] | None = None
        if self.include_module_state and hasattr(module, "state_dict"):
            raw_state = module.state_dict()
            nbytes = sum(
                int(t.numel() * t.element_size()) for t in raw_state.values() if hasattr(t, "numel")
            )
            if nbytes <= self.max_state_bytes:
                state_blob = {k: _serialize_value(v) for k, v in raw_state.items()}

        seen_ptrs: set[int] = set()
        io_bytes = 0
        for _, tensor in _iter_named_tensors((args, kwargs, output), prefix="io"):
            ptr = int(tensor.data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                io_bytes += int(tensor.numel() * tensor.element_size())

        routing_summary: dict[str, Any] = {}
        for name, tensor in routing.items():
            counts = Counter(int(v) for v in tensor.reshape(-1).tolist() if int(v) >= 0)
            routing_summary[name] = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "active_unique_ids": len(counts),
                "max_hits_per_id": max(counts.values()) if counts else 0,
                "mean_hits_per_active_id": (
                    round(sum(counts.values()) / len(counts), 2) if counts else 0.0
                ),
            }

        serialized_args = _serialize_value(args)
        serialized_kwargs = _serialize_value(kwargs)
        serialized_output = _serialize_value(output)
        serialized_routing = {k: _serialize_value(v) for k, v in routing.items()}

        with _manifest_lock(self.out_dir):
            existing_records = _read_existing_manifest_records(self.out_dir)
            idx = len(existing_records)
            snap_id = f"{idx:02d}_{self.worker_prefix}{safe_mod}_{bucket}"
            snap_file = f"{snap_id}.pt"
            meta = {
                "snapshot_id": snap_id,
                "file": snap_file,
                "module_name": mod_name,
                "module_class": f"{type(module).__module__}.{type(module).__qualname__}",
                "is_draft_worker": bool(self.worker_prefix),
                "stage": stage,
                "num_tokens": num_tokens,
                "bucket": bucket,
                "estimated_io_bytes": io_bytes,
                "has_module_state": state_blob is not None,
                "routing": routing_summary,
                "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            payload = {
                "meta": meta,
                "args": serialized_args,
                "kwargs": serialized_kwargs,
                "reference_output": serialized_output,
                "routing_tensors": serialized_routing,
                "module_state": state_blob,
            }
            tmp_pt = self.out_dir / f".{snap_file}.{os.getpid()}.tmp"
            torch_mod.save(payload, tmp_pt)
            tmp_pt.replace(self.out_dir / snap_file)

            self.records.append(meta)
            merged_records = [*existing_records, meta]
            tmp_mf = self.out_dir / f".manifest.{os.getpid()}.json.tmp"
            tmp_mf.write_text(
                json.dumps(
                    {"captures": merged_records, "total": len(merged_records)},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp_mf.replace(self.out_dir / "manifest.json")
        if len(self.records) >= self.max_total:
            self.detach()


@contextlib.contextmanager
def _manifest_lock(out_dir: Path) -> Iterator[None]:
    """Serialize `manifest.json` read-modify-write across concurrent target/draft capture workers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".manifest.lock"
    with lock_path.open("a+b") as lock_fh:
        if _fcntl is not None:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
        try:
            yield
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)


def _read_existing_manifest_records(out_dir: Path) -> list[dict[str, Any]]:
    mf = out_dir / "manifest.json"
    if not mf.is_file():
        return []
    with contextlib.suppress(OSError, ValueError, TypeError):
        parsed = json.loads(mf.read_text(encoding="utf-8"))
        if isinstance(parsed, dict) and isinstance(parsed.get("captures"), list):
            return [item for item in parsed["captures"] if isinstance(item, dict)]
    return []


def attach_sublayer_capturer(
    model: Any, out_dir: str | Path, **kwargs: Any
) -> SublayerCaptureSession:
    """Create and attach a `SublayerCaptureSession` to `model` in one call."""
    session = SublayerCaptureSession(Path(out_dir), **kwargs)
    session.attach(model)
    return session


def compute_deepgemm_rel_diff(candidate: Any, reference: Any) -> float:
    """Compute sync-free DeepGEMM cosine relative error `1 - 2*(x*y).sum() / (x^2 + y^2).sum()`."""
    import torch

    x_d, y_d = candidate.detach().to(torch.float64), reference.detach().to(torch.float64)
    denom = (x_d * x_d + y_d * y_d).sum()
    sim = 2.0 * (x_d * y_d).sum() / denom
    return float(torch.where(denom == 0, torch.zeros_like(sim), 1.0 - sim).item())


def replay_snapshot(
    snapshot_path: Path,
    *,
    target_spec: str,
    baseline_spec: str = "",
    device: str = "auto",
    warmup: int = 10,
    iters: int = 50,
    rtol_cos: float = 1e-3,
    atol: float = 1e-2,
    flush_l2_mb: int = 64,
    hbm_bytes: float = 0.0,
    flops: float = 0.0,
    peak_bw_gbs: float = 0.0,
    peak_tops: float = 0.0,
) -> dict[str, Any]:
    """Replay a captured `.pt` snapshot on one device, checking parity, latency, and Roofline."""
    import torch

    _ensure_torch_backends(torch)
    resolved_dev = _resolve_default_device(torch) if device == "auto" else device
    bundle = torch.load(snapshot_path.resolve(), map_location="cpu", weights_only=False)
    meta = dict(bundle.get("meta") or {})
    args = _deserialize_value(bundle["args"], device=resolved_dev)
    kwargs = _deserialize_value(bundle["kwargs"], device=resolved_dev)
    ref_out = _deserialize_value(bundle["reference_output"], device=resolved_dev)
    mod_state = (
        _deserialize_value(bundle["module_state"], device=resolved_dev)
        if bundle.get("module_state") is not None
        else None
    )

    cand_fn = _load_callable_target(target_spec, mod_state, resolved_dev)
    with torch.no_grad():
        cand_args, cand_kwargs = _clone_inputs(args), _clone_inputs(kwargs)
        cand_out = cand_fn(*cand_args, **cand_kwargs)

    base_timing: dict[str, float] | None = None
    if baseline_spec:
        base_fn = _load_callable_target(baseline_spec, mod_state, resolved_dev)
        with torch.no_grad():
            base_args, base_kwargs = _clone_inputs(args), _clone_inputs(kwargs)
            ref_out = base_fn(*base_args, **base_kwargs)
        base_timing = _benchmark_callable(
            base_fn, args, kwargs, resolved_dev, warmup, iters, flush_l2_mb
        )

    parity = _compare_outputs(cand_out, ref_out, rtol_cos=rtol_cos, atol=atol)
    cand_timing = _benchmark_callable(
        cand_fn, args, kwargs, resolved_dev, warmup, iters, flush_l2_mb
    )

    eff_bytes = float(hbm_bytes) if hbm_bytes > 0 else float(meta.get("estimated_io_bytes") or 0.0)
    med_s = max(1e-12, cand_timing["median_us"] * 1e-6)
    roofline: dict[str, Any] = {}
    if eff_bytes > 0:
        roofline["effective_hbm_bytes"] = int(eff_bytes)
        roofline["achieved_hbm_gbs"] = round((eff_bytes / 1e9) / med_s, 2)
    if flops > 0:
        roofline["effective_flops"] = float(flops)
        roofline["achieved_tops"] = round((flops / 1e12) / med_s, 3)
    if eff_bytes > 0 and flops > 0:
        roofline["arithmetic_intensity_flop_per_byte"] = round(flops / eff_bytes, 3)
    if peak_bw_gbs > 0 and eff_bytes > 0:
        mem_us = (eff_bytes / (peak_bw_gbs * 1e9)) * 1e6
        comp_us = ((flops / (peak_tops * 1e12)) * 1e6) if (peak_tops > 0 and flops > 0) else 0.0
        floor_us = max(mem_us, comp_us)
        roofline.update(
            {
                "roofline_floor_us": round(floor_us, 3),
                "roofline_efficiency_pct": round(
                    min(100.0, (floor_us / max(1e-9, cand_timing["median_us"])) * 100.0), 2
                ),
                "bound_regime": "HBM-bound" if mem_us >= comp_us else "Compute-bound",
            }
        )

    result: dict[str, Any] = {
        "ok": bool(parity["ok"]),
        "snapshot": str(snapshot_path.resolve()),
        "module_name": meta.get("module_name", ""),
        "is_draft_worker": bool(meta.get("is_draft_worker", False)),
        "stage": meta.get("stage", ""),
        "bucket": meta.get("bucket", ""),
        "device": resolved_dev,
        "parity": parity,
        "latency": cand_timing,
    }
    if base_timing is not None:
        result["baseline_latency"] = base_timing
        result["speedup_vs_baseline"] = round(
            base_timing["median_us"] / max(1e-9, cand_timing["median_us"]), 4
        )
    if roofline:
        result["roofline"] = roofline
    return result


class _LazyModelRunnerCaptureFinder(importlib.abc.MetaPathFinder):
    """Attach `SublayerCaptureSession` lazily when SGLang `ModelRunner.load_model` completes."""

    TARGET_MODULE = "sglang.srt.model_executor.model_runner"

    def __init__(self) -> None:
        self._active = False

    def find_spec(
        self, fullname: str, path: Any, target: ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != self.TARGET_MODULE or self._active:
            return None
        self._active = True
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            self._active = False
        if spec is None or spec.loader is None:
            return spec
        orig_loader = spec.loader

        class _Loader(importlib.abc.Loader):
            def create_module(self, mod_spec: importlib.machinery.ModuleSpec) -> ModuleType | None:
                return (
                    orig_loader.create_module(mod_spec)
                    if hasattr(orig_loader, "create_module")
                    else None
                )

            def exec_module(self, module: ModuleType) -> None:
                orig_loader.exec_module(module)
                _patch_sglang_model_runner(module)

        spec.loader = _Loader()
        return spec


def _patch_sglang_model_runner(module: ModuleType) -> None:
    runner_cls = getattr(module, "ModelRunner", None)
    if runner_cls is None or getattr(runner_cls, "_forersi_capture_patched", False):
        return
    orig_load = runner_cls.load_model

    @functools.wraps(orig_load)
    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_load(self, *args, **kwargs)
        is_draft = bool(getattr(self, "is_draft_worker", False))
        include_draft = os.environ.get("FORERSI_CAPTURE_INCLUDE_DRAFT", "0").strip() == "1"
        if getattr(self, "model", None) is not None and (not is_draft or include_draft):
            attach_sublayer_capturer(
                self.model,
                os.environ.get("FORERSI_CAPTURE_DIR", "/tmp/forersi_captures"),
                module_regex=os.environ.get("FORERSI_CAPTURE_REGEX", DEFAULT_MODULE_REGEX),
                max_per_bucket=int(os.environ.get("FORERSI_CAPTURE_PER_BUCKET", "1")),
                max_total=int(os.environ.get("FORERSI_CAPTURE_MAX_TOTAL", "16")),
                include_module_state=os.environ.get("FORERSI_CAPTURE_STATE", "0") == "1",
                worker_prefix=("draft_" if is_draft else ""),
            )
        return res

    runner_cls.load_model = _wrapped
    runner_cls._forersi_capture_patched = True


def install_sglang_capture_hook() -> None:
    """Register `_LazyModelRunnerCaptureFinder` when `FORERSI_LAYER_CAPTURE=1`."""
    if os.environ.get("FORERSI_LAYER_CAPTURE", "0").strip() != "1":
        return
    loaded = sys.modules.get(_LazyModelRunnerCaptureFinder.TARGET_MODULE)
    if loaded is not None:
        _patch_sglang_model_runner(loaded)
    elif not any(isinstance(f, _LazyModelRunnerCaptureFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _LazyModelRunnerCaptureFinder())


def _classify_stage_and_tokens(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[str, int]:
    num_tokens = next(
        (
            int(t.shape[0])
            for _, t in _iter_named_tensors((args, kwargs), prefix="in")
            if t.ndim >= 1 and t.shape[0] > 0
        ),
        0,
    )
    for obj in (*args, *kwargs.values()):
        mode_str = str(getattr(obj, "forward_mode", "") or "").upper()
        if "DRAFT" in mode_str:
            return "draft", num_tokens
        if "VERIFY" in mode_str:
            return "verify", num_tokens
        if "EXTEND" in mode_str or "PREFILL" in mode_str:
            return "prefill", num_tokens
        if "DECODE" in mode_str:
            return "decode", num_tokens
    return ("prefill" if num_tokens > 64 else "decode"), num_tokens


def _iter_named_tensors(obj: Any, *, prefix: str) -> list[tuple[str, Any]]:
    import torch

    if isinstance(obj, torch.Tensor):
        return [(prefix, obj)]
    if isinstance(obj, (tuple, list)):
        return [
            pair
            for i, v in enumerate(obj)
            for pair in _iter_named_tensors(v, prefix=f"{prefix}.{i}")
        ]
    if isinstance(obj, dict):
        return [
            pair for k, v in obj.items() for pair in _iter_named_tensors(v, prefix=f"{prefix}.{k}")
        ]
    found: list[tuple[str, Any]] = []
    for attr in (
        "topk_ids",
        "selected_experts",
        "indexer_topk",
        "selected_indices",
        "draft_tokens",
        "accept_index",
        "positions",
        "hidden_states",
    ):
        val = getattr(obj, attr, None)
        if isinstance(val, torch.Tensor):
            found.append((f"{prefix}.{attr}", val))
    return found


def _serialize_value(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        t = value.detach()
        shape, stride = tuple(int(d) for d in t.shape), tuple(int(s) for s in t.stride())
        if t.is_contiguous() or t.numel() == 0:
            return {
                "__forersi_tensor__": True,
                "data": t.cpu().clone(),
                "shape": shape,
                "stride": stride,
                "offset": 0,
            }
        max_i = sum((d - 1) * s for d, s in zip(shape, stride, strict=True) if d > 0 and s > 0)
        min_i = sum((d - 1) * s for d, s in zip(shape, stride, strict=True) if d > 0 and s < 0)
        flat = torch.empty(0, dtype=t.dtype, device=t.device)
        flat.set_(t.untyped_storage(), int(t.storage_offset()) + min_i, (max_i - min_i + 1,), (1,))
        return {
            "__forersi_tensor__": True,
            "data": flat.cpu().clone(),
            "shape": shape,
            "stride": stride,
            "offset": -min_i,
        }
    if isinstance(value, tuple):
        return {"__forersi_tuple__": [_serialize_value(v) for v in value]}
    if isinstance(value, list):
        return [_serialize_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    return {"__forersi_opaque__": f"{type(value).__module__}.{type(value).__qualname__}"}


def _deserialize_value(blob: Any, *, device: str) -> Any:
    import torch

    if isinstance(blob, dict):
        if blob.get("__forersi_tensor__"):
            raw = blob["data"].to(device)
            shape, stride, off = (
                tuple(blob["shape"]),
                tuple(blob["stride"]),
                int(blob.get("offset", 0)),
            )
            return (
                raw
                if (tuple(raw.shape) == shape and tuple(raw.stride()) == stride and off == 0)
                else torch.as_strided(raw, shape, stride, off)
            )
        if "__forersi_tuple__" in blob:
            return tuple(_deserialize_value(v, device=device) for v in blob["__forersi_tuple__"])
        return (
            None
            if "__forersi_opaque__" in blob
            else {k: _deserialize_value(v, device=device) for k, v in blob.items()}
        )
    return [_deserialize_value(v, device=device) for v in blob] if isinstance(blob, list) else blob


def _load_callable_target(spec: str, mod_state: dict[str, Any] | None, device: str) -> Any:
    import torch

    mod_part, sep, sym_name = spec.partition(":")
    if not sep or not sym_name:
        raise ValueError(f"Target spec {spec!r} must use 'file.py:symbol' or 'pkg.mod:symbol'.")
    fp = Path(mod_part)
    if fp.suffix == ".py" or fp.is_file():
        resolved = fp.resolve()
        spec_obj = importlib.util.spec_from_file_location(f"_replay_{resolved.stem}", resolved)
        if spec_obj is None or spec_obj.loader is None:
            raise ImportError(f"Cannot load {resolved}")
        module = importlib.util.module_from_spec(spec_obj)
        sys.modules[spec_obj.name] = module
        spec_obj.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_part)
    target = getattr(module, sym_name)
    if isinstance(target, type) and issubclass(target, torch.nn.Module):
        target = target()
    if isinstance(target, torch.nn.Module):
        if mod_state is not None:
            target.load_state_dict(mod_state, strict=False)
        target = target.to(device).eval()
    return target


def _compare_outputs(cand: Any, ref: Any, *, rtol_cos: float, atol: float) -> dict[str, Any]:
    import torch

    c_list = [t for _, t in _iter_named_tensors(cand, prefix="out")]
    r_list = [t for _, t in _iter_named_tensors(ref, prefix="out")]
    if len(c_list) != len(r_list):
        return {"ok": False, "reason": f"tensor count {len(c_list)} != {len(r_list)}"}
    worst_cos, worst_abs, details = 0.0, 0.0, []
    for idx, (c_t, r_t) in enumerate(zip(c_list, r_list, strict=True)):
        if tuple(c_t.shape) != tuple(r_t.shape):
            return {
                "ok": False,
                "index": idx,
                "reason": f"shape {tuple(c_t.shape)} != {tuple(r_t.shape)}",
            }
        if c_t.numel() == 0:
            continue
        c_f, r_f = c_t.detach().to(torch.float32), r_t.detach().to(torch.float32)
        if not bool(torch.isfinite(c_f).all().item()):
            return {"ok": False, "index": idx, "reason": "candidate output contains NaN or Inf"}
        abs_d = (c_f - r_f).abs()
        max_a, mean_a = float(abs_d.max().item()), float(abs_d.mean().item())
        cos_d = compute_deepgemm_rel_diff(c_f, r_f)
        worst_cos, worst_abs = max(worst_cos, cos_d), max(worst_abs, max_a)
        details.append(
            {
                "index": idx,
                "shape": list(c_t.shape),
                "deepgemm_rel_diff": round(cos_d, 8),
                "max_abs_diff": round(max_a, 8),
                "mean_abs_diff": round(mean_a, 8),
            }
        )
    return {
        "ok": worst_cos <= rtol_cos and worst_abs <= atol,
        "max_deepgemm_rel_diff": round(worst_cos, 8),
        "max_abs_diff": round(worst_abs, 8),
        "tensors": details,
    }


def _clone_inputs(value: Any) -> Any:
    """Deep-clone nested tensors (preserving non-contiguous strides) so in-place ops stay isolated."""
    import torch

    if isinstance(value, torch.Tensor):
        if value.is_contiguous() or value.numel() == 0:
            return value.clone()
        shape = tuple(int(d) for d in value.shape)
        stride = tuple(int(s) for s in value.stride())
        max_i = sum((d - 1) * s for d, s in zip(shape, stride, strict=True) if d > 0 and s > 0)
        min_i = sum((d - 1) * s for d, s in zip(shape, stride, strict=True) if d > 0 and s < 0)
        flat = torch.empty(0, dtype=value.dtype, device=value.device)
        flat.set_(
            value.untyped_storage(),
            int(value.storage_offset()) + min_i,
            (max_i - min_i + 1,),
            (1,),
        )
        return torch.as_strided(flat.clone(), shape, stride, -min_i)
    if isinstance(value, tuple):
        return tuple(_clone_inputs(v) for v in value)
    if isinstance(value, list):
        return [_clone_inputs(v) for v in value]
    if isinstance(value, dict):
        return {k: _clone_inputs(v) for k, v in value.items()}
    return value


def _benchmark_callable(
    fn: Any, args: Any, kwargs: Any, device: str, warmup: int, iters: int, flush_l2_mb: int
) -> dict[str, float]:
    import torch

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    npu_mod = getattr(torch, "npu", None)
    use_npu = (
        device.startswith("npu")
        and npu_mod is not None
        and callable(getattr(npu_mod, "is_available", None))
        and bool(npu_mod.is_available())
    )
    mps_mod = getattr(torch, "mps", None)
    use_mps = device.startswith("mps") and mps_mod is not None and hasattr(mps_mod, "synchronize")

    l2_buf = (
        torch.empty((max(1, flush_l2_mb) * 256 * 1024,), dtype=torch.int32, device=device)
        if ((use_cuda or use_npu) and flush_l2_mb > 0)
        else None
    )
    with torch.no_grad():
        for _ in range(max(1, warmup)):
            w_args, w_kwargs = _clone_inputs(args), _clone_inputs(kwargs)
            fn(*w_args, **w_kwargs)
        if use_cuda:
            torch.cuda.synchronize()
        elif use_npu:
            npu_mod.synchronize()
        elif use_mps:
            mps_mod.synchronize()

        samples: list[float] = []
        for _ in range(max(1, iters)):
            iter_args, iter_kwargs = _clone_inputs(args), _clone_inputs(kwargs)
            if l2_buf is not None:
                l2_buf.zero_()
            if use_cuda:
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                fn(*iter_args, **iter_kwargs)
                e_ev.record()
                torch.cuda.synchronize()
                samples.append(float(s_ev.elapsed_time(e_ev)) * 1000.0)
            elif use_npu:
                s_ev = npu_mod.Event(enable_timing=True)
                e_ev = npu_mod.Event(enable_timing=True)
                s_ev.record()
                fn(*iter_args, **iter_kwargs)
                e_ev.record()
                npu_mod.synchronize()
                samples.append(float(s_ev.elapsed_time(e_ev)) * 1000.0)
            elif use_mps:
                mps_mod.synchronize()
                t0 = time.perf_counter()
                fn(*iter_args, **iter_kwargs)
                mps_mod.synchronize()
                samples.append((time.perf_counter() - t0) * 1e6)
            else:
                t0 = time.perf_counter()
                fn(*iter_args, **iter_kwargs)
                samples.append((time.perf_counter() - t0) * 1e6)
    samples.sort()
    n = len(samples)
    return {
        "median_us": round(samples[n // 2], 3),
        "mean_us": round(sum(samples) / n, 3),
        "p95_us": round(samples[min(n - 1, math.floor(0.95 * (n - 1)))], 3),
        "min_us": round(samples[0], 3),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `install-hook`, `capture`, `list`, and `replay`."""
    parser = argparse.ArgumentParser(
        description="Multi-Platform Sublayer Tensor/Routing Capture & <5s Single-Device Replay"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for cmd_name in ("install-hook", "capture"):
        p = sub.add_parser(cmd_name)
        if cmd_name == "install-hook":
            p.add_argument("--hook-dir", type=Path, required=True)
            p.add_argument(
                "--include-draft",
                action="store_true",
                help="Also capture speculative draft worker submodules (with draft_ prefix)",
            )
        else:
            p.add_argument("--script", type=Path, required=True)
            p.add_argument("--model-var", default="model")
            p.add_argument("--run-fn", default="run_once")
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--module-regex", default=DEFAULT_MODULE_REGEX)
        p.add_argument("--max-per-bucket", type=int, default=1)
        p.add_argument("--max-total", type=int, default=16)
        p.add_argument("--include-state", action="store_true")

    sub.add_parser("list").add_argument("--out-dir", type=Path, required=True)

    p_rep = sub.add_parser("replay")
    p_rep.add_argument("--snapshot", type=Path, required=True)
    p_rep.add_argument("--target", required=True)
    p_rep.add_argument("--baseline-target", default="")
    p_rep.add_argument("--device", default="auto")
    p_rep.add_argument("--warmup", type=int, default=10)
    p_rep.add_argument("--iters", type=int, default=50)
    p_rep.add_argument("--rtol-cos", type=float, default=1e-3)
    p_rep.add_argument("--atol", type=float, default=1e-2)
    p_rep.add_argument("--flush-l2-mb", type=int, default=64)
    p_rep.add_argument("--hbm-bytes", type=float, default=0.0)
    p_rep.add_argument("--flops", type=float, default=0.0)
    p_rep.add_argument("--peak-bw-gbs", type=float, default=0.0)
    p_rep.add_argument("--peak-tops", type=float, default=0.0)

    args = parser.parse_args(argv)
    if args.cmd == "install-hook":
        hook_dir, out_dir = args.hook_dir.resolve(), args.out_dir.resolve()
        hook_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        site_fp = hook_dir / "sitecustomize.py"
        site_fp.write_text(
            "import os, sys\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
            "if os.environ.get('FORERSI_LAYER_CAPTURE') == '1':\n"
            f"    os.environ.setdefault('FORERSI_CAPTURE_DIR', {str(out_dir)!r})\n"
            f"    os.environ.setdefault('FORERSI_CAPTURE_REGEX', {args.module_regex!r})\n"
            f"    os.environ.setdefault('FORERSI_CAPTURE_PER_BUCKET', {str(args.max_per_bucket)!r})\n"
            f"    os.environ.setdefault('FORERSI_CAPTURE_MAX_TOTAL', {str(args.max_total)!r})\n"
            f"    os.environ.setdefault('FORERSI_CAPTURE_STATE', {'1' if args.include_state else '0'!r})\n"
            f"    os.environ.setdefault('FORERSI_CAPTURE_INCLUDE_DRAFT', {'1' if args.include_draft else '0'!r})\n"
            "    import layer_capture_replay\n"
            "    layer_capture_replay.install_sglang_capture_hook()\n",
            encoding="utf-8",
        )
        print(json.dumps({"ok": True, "sitecustomize": str(site_fp), "out_dir": str(out_dir)}))
        return 0
    if args.cmd == "capture":
        ns = runpy.run_path(str(args.script.resolve()))
        raw_m = ns[args.model_var]
        model_obj = raw_m() if callable(raw_m) and not hasattr(raw_m, "named_modules") else raw_m
        sess = attach_sublayer_capturer(
            model_obj,
            args.out_dir,
            module_regex=args.module_regex,
            max_per_bucket=args.max_per_bucket,
            max_total=args.max_total,
            include_module_state=args.include_state,
        )
        try:
            ns[args.run_fn]()
        finally:
            sess.detach()
        print(json.dumps({"ok": True, "captured": len(sess.records)}, indent=2))
        return 0
    if args.cmd == "list":
        mf = args.out_dir.resolve() / "manifest.json"
        print(mf.read_text(encoding="utf-8") if mf.is_file() else '{"captures": [], "total": 0}')
        return 0

    res = replay_snapshot(
        args.snapshot,
        target_spec=args.target,
        baseline_spec=args.baseline_target,
        device=args.device,
        warmup=args.warmup,
        iters=args.iters,
        rtol_cos=args.rtol_cos,
        atol=args.atol,
        flush_l2_mb=args.flush_l2_mb,
        hbm_bytes=args.hbm_bytes,
        flops=args.flops,
        peak_bw_gbs=args.peak_bw_gbs,
        peak_tops=args.peak_tops,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
