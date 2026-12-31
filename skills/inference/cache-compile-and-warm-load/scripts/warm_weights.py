# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
# Adapted from weight-loading verification and state-reuse patterns in
# InferMatrixLab/InferRSI (Apache-2.0), foundation-model-stack/fastsafetensors
# (Apache-2.0), and sgl-project/sglang weight_cache (Apache-2.0).

"""Checkpoint shard verifier, Host-RAM PageCache pre-warmer, and GPU IPC weight daemon manager.

Eliminates repeated multi-minute cold disk reads and startup stalls across optimization trials:
  1. `verify-shards`: Validates `*.safetensors.index.json` `weight_map` completeness, separating
     in-flight `.incomplete` downloads from missing shards or unindexed files.
  2. `prewarm-pagecache`: Checks reclaimable host DRAM (`/proc/meminfo` `MemAvailable` on Linux or
     `vm_stat` / `os.sysconf` on POSIX hosts), hints `POSIX_FADV_WILLNEED`, and streams checkpoint
     shards in parallel 16 MiB sequential reads into OS PageCache.
  3. `sglang-daemon`: Spawns, health-checks, reuses, or stops SGLang's zero-copy IPC
     `sglang.srt.weight_cache.daemon` across matching `(model, tp, dp, pp, ep, dtype, quant)` runs.
  4. `vllm-daemon`: Spawns, tracks, or stops `vllm preload` daemons for `--load-format ipc_cache`.

Zero third-party dependencies; compatible with Python 3.10+.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import signal
import socket
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

__all__ = [
    "main",
    "manage_sglang_daemon",
    "manage_vllm_daemon",
    "prewarm_checkpoint_pagecache",
    "verify_safetensors_shards",
]

CHUNK_BYTES = 16 * 1024 * 1024
CHECKPOINT_PATTERNS = ("*.safetensors", "*.bin", "*.pt")


def verify_safetensors_shards(model_path: Path) -> dict[str, Any]:
    """Verify structural shard completeness against `*.safetensors.index.json` `weight_map`."""
    resolved = model_path.resolve()
    if not resolved.is_dir():
        return {"ok": False, "reason": f"Model directory not found: {resolved}"}

    incomplete = sorted(p.name for p in resolved.rglob("*.incomplete") if p.is_file())
    index_files = sorted(resolved.glob("*.safetensors.index.json"))
    present_safetensors = {p.name: p.stat().st_size for p in sorted(resolved.glob("*.safetensors")) if p.is_file()}

    if index_files:
        idx_fp = index_files[0]
        raw = json.loads(idx_fp.read_text(encoding="utf-8"))
        weight_map = raw.get("weight_map") if isinstance(raw, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            return {"ok": False, "index_file": idx_fp.name, "reason": "Empty or invalid weight_map"}
        expected_shards = sorted({str(v) for v in weight_map.values() if v})
        missing = [name for name in expected_shards if not (resolved / name).is_file()]
        zero_byte = [
            name for name in expected_shards if (resolved / name).is_file() and (resolved / name).stat().st_size == 0
        ]
        total_bytes = sum(
            (resolved / name).stat().st_size for name in expected_shards if (resolved / name).is_file()
        )
        ok = not missing and not zero_byte and not incomplete
        return {
            "ok": ok,
            "indexed": True,
            "index_file": idx_fp.name,
            "expected_shards": len(expected_shards),
            "present_shards": len(expected_shards) - len(missing),
            "tensor_entries": len(weight_map),
            "total_gib": round(total_bytes / (1024**3), 3),
            "missing_shards": missing,
            "zero_byte_shards": zero_byte,
            "in_flight_incomplete": incomplete,
        }

    all_weights: list[Path] = []
    for pattern in CHECKPOINT_PATTERNS:
        all_weights.extend(sorted(resolved.glob(pattern)))
    seen: set[Path] = set()
    unique = [p for p in all_weights if p.is_file() and not (p in seen or seen.add(p))]
    zero_byte = [p.name for p in unique if p.stat().st_size == 0]
    total_bytes = sum(p.stat().st_size for p in unique)
    ok = bool(unique) and not zero_byte and not incomplete
    return {
        "ok": ok,
        "indexed": False,
        "present_shards": len(unique),
        "safetensors_shards": len(present_safetensors),
        "total_gib": round(total_bytes / (1024**3), 3),
        "zero_byte_shards": zero_byte,
        "in_flight_incomplete": incomplete,
        **({} if unique else {"reason": f"No weight files matching {CHECKPOINT_PATTERNS} in {resolved}"}),
    }


def prewarm_checkpoint_pagecache(
    model_path: Path,
    *,
    threads: int = 12,
    min_headroom_ratio: float = 1.30,
    force: bool = False,
) -> dict[str, Any]:
    """Fault checkpoint weight files into Host-RAM PageCache via sequential parallel reads.

    Prewarm flow:
        verify_safetensors_shards --> inspect host available RAM (unless --force)
                                  --> skip safely if reclaimable RAM < total_bytes * headroom
                                  --> parallel POSIX_FADV_WILLNEED + 16 MiB sequential os.read
                                  --> return byte total, duration, and effective GiB/s
    """
    resolved = model_path.resolve()
    shard_check = verify_safetensors_shards(resolved)
    if not shard_check.get("ok"):
        return {"ok": False, "skipped": True, "shard_check": shard_check}

    shards: list[Path] = []
    for pattern in CHECKPOINT_PATTERNS:
        shards.extend(sorted(resolved.glob(pattern)))
    seen: set[Path] = set()
    unique_shards = [p for p in shards if p.is_file() and not (p in seen or seen.add(p))]

    total_bytes = sum(p.stat().st_size for p in unique_shards)
    mem_info = read_host_meminfo()
    avail_bytes = mem_info.get("MemAvailable", 0)
    required_bytes = int(total_bytes * min_headroom_ratio)
    if not force and avail_bytes > 0 and avail_bytes < required_bytes:
        return {
            "ok": True,
            "skipped": True,
            "reason": (
                f"Insufficient host MemAvailable ({avail_bytes / (1024**3):.1f} GiB < "
                f"required {required_bytes / (1024**3):.1f} GiB for {total_bytes / (1024**3):.1f} GiB model)"
            ),
            "shmem_gib": round(mem_info.get("Shmem", 0) / (1024**3), 2),
        }

    started = time.monotonic()

    def read_shard(shard: Path) -> int:
        read_total = 0
        fd = os.open(str(shard), os.O_RDONLY)
        try:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            while chunk := os.read(fd, CHUNK_BYTES):
                read_total += len(chunk)
        finally:
            os.close(fd)
        return read_total

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
        bytes_read = sum(pool.map(read_shard, unique_shards))

    elapsed = max(1e-4, time.monotonic() - started)
    return {
        "ok": True,
        "skipped": False,
        "files": len(unique_shards),
        "gib_warmed": round(bytes_read / (1024**3), 2),
        "elapsed_seconds": round(elapsed, 2),
        "bandwidth_gib_s": round((bytes_read / (1024**3)) / elapsed, 2),
    }


def manage_sglang_daemon(
    action: str,
    *,
    state_dir: Path,
    python_bin: str = sys.executable,
    model_path: Path | None = None,
    tp_size: int = 1,
    dp_size: int = 1,
    pp_size: int = 1,
    ep_size: int = 1,
    dtype: str = "auto",
    quantization: str = "",
    enable_dp_attention: bool = False,
    base_gpu_id: int = 0,
    timeout_seconds: float = 240.0,
    idle_ttl_seconds: float = 3600.0,
) -> dict[str, Any]:
    """Start, reuse, inspect, or stop SGLang's zero-copy IPC `weight_cache.daemon`."""
    state_dir = state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    host = _host_token()
    meta_file = state_dir / f"sglang_weight_cache_{host}_gpu{base_gpu_id}.json"

    if action == "stop":
        return stop_tracked_daemons(meta_file)
    if action == "status":
        return inspect_tracked_daemons(meta_file)
    if model_path is None:
        raise ValueError("--model-path is required for sglang-daemon start")

    resolved_model = model_path.resolve()
    compat_ok, compat_reason = check_sglang_ipc_quant_allowlist(resolved_model, quantization)
    if not compat_ok:
        return {"ok": False, "supported": False, "reason": compat_reason}

    signature = compute_topology_signature(
        engine="sglang",
        model_path=resolved_model,
        tp=tp_size,
        dp=dp_size,
        pp=pp_size,
        ep=ep_size,
        dtype=dtype,
        quantization=quantization,
        dp_attn=enable_dp_attention,
        base_gpu=base_gpu_id,
    )
    existing = inspect_tracked_daemons(meta_file)
    if existing.get("alive") and existing.get("signature") == signature:
        touch_daemon_activity(meta_file, idle_ttl_seconds=idle_ttl_seconds)
        return {"ok": True, "reused": True, **existing}

    stop_tracked_daemons(meta_file)

    sock_prefix = str(state_dir / f"sgl_wc_{host}_gpu{base_gpu_id}_{signature}")
    sock_tpl = f"{sock_prefix}_{{device_uuid}}.sock"
    ready_tpl = f"{sock_prefix}_{{device_uuid}}.ready"
    for stale in glob.glob(f"{sock_prefix}_*"):
        Path(stale).unlink(missing_ok=True)

    env = os.environ.copy()
    env["SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE"] = sock_tpl
    env["SGLANG_WEIGHT_CACHE_READY_TEMPLATE"] = ready_tpl

    groups = 1 if enable_dp_attention else max(1, dp_size)
    gpus_per_group = max(1, tp_size) * max(1, pp_size)
    expected_ranks = groups * gpus_per_group
    pids: list[int] = []
    procs: list[subprocess.Popen[bytes]] = []

    common_flags = [
        "--model-path",
        str(resolved_model),
        "--tp-size",
        str(tp_size),
        "--dp-size",
        str(dp_size),
        "--pp-size",
        str(pp_size),
        "--ep-size",
        str(ep_size),
        "--dtype",
        dtype,
        "--trust-remote-code",
        "--force",
    ]
    if quantization:
        common_flags.extend(["--quantization", quantization])
    if enable_dp_attention:
        common_flags.append("--enable-dp-attention")

    for group_idx in range(groups):
        group_gpu = base_gpu_id + group_idx * gpus_per_group
        log_fp = state_dir / f"sglang_wc_{host}_gpu{base_gpu_id}_group{group_idx}.log"
        with log_fp.open("wb") as log_handle:
            proc = subprocess.Popen(
                [
                    python_bin,
                    "-m",
                    "sglang.srt.weight_cache.daemon",
                    *common_flags,
                    "--base-gpu-id",
                    str(group_gpu),
                ],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        procs.append(proc)
        pids.append(proc.pid)

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in procs):
            break
        if len(glob.glob(f"{sock_prefix}_*.ready")) >= expected_ranks:
            record = {
                "engine": "sglang",
                "host": host,
                "base_gpu_id": base_gpu_id,
                "signature": signature,
                "pids": pids,
                "socket_prefix": sock_prefix,
                "expected_ranks": expected_ranks,
                "client_env": {
                    "SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE": sock_tpl,
                    "SGLANG_WEIGHT_CACHE_READY_TEMPLATE": ready_tpl,
                },
                "client_flags": ["--weight-cache-mode", "client"],
                "last_used_at": time.time(),
                "idle_ttl_seconds": idle_ttl_seconds,
            }
            meta_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
            spawn_idle_ttl_reaper(meta_file, idle_ttl_seconds)
            return {"ok": True, "reused": False, "alive": True, **record}
        time.sleep(0.25)

    for pid in pids:
        kill_process_group(pid)
    for stale in glob.glob(f"{sock_prefix}_*"):
        Path(stale).unlink(missing_ok=True)
    return {
        "ok": False,
        "error": (
            f"sglang.srt.weight_cache.daemon failed or timed out; inspect "
            f"{state_dir}/sglang_wc_{host}_gpu{base_gpu_id}_group*.log"
        ),
    }


def manage_vllm_daemon(
    action: str,
    *,
    state_dir: Path,
    vllm_bin: str = "vllm",
    model_path: Path | None = None,
    tp_size: int = 1,
    pp_size: int = 1,
    dtype: str = "auto",
    quantization: str = "",
    base_gpu_id: int = 0,
    extra_args: list[str] | None = None,
    ready_wait_seconds: float = 15.0,
    idle_ttl_seconds: float = 3600.0,
) -> dict[str, Any]:
    """Start, reuse, inspect, or stop `vllm preload` daemons for `--load-format ipc_cache`."""
    state_dir = state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    host = _host_token()
    meta_file = state_dir / f"vllm_weight_cache_{host}_gpu{base_gpu_id}.json"

    if action == "stop":
        return stop_tracked_daemons(meta_file)
    if action == "status":
        return inspect_tracked_daemons(meta_file)
    if model_path is None:
        raise ValueError("--model-path is required for vllm-daemon start")

    resolved_model = model_path.resolve()
    signature = compute_topology_signature(
        engine="vllm",
        model_path=resolved_model,
        tp=tp_size,
        dp=1,
        pp=pp_size,
        ep=1,
        dtype=dtype,
        quantization=quantization,
        dp_attn=False,
        base_gpu=base_gpu_id,
    )
    existing = inspect_tracked_daemons(meta_file)
    if existing.get("alive") and existing.get("signature") == signature:
        touch_daemon_activity(meta_file, idle_ttl_seconds=idle_ttl_seconds)
        return {"ok": True, "reused": True, **existing}

    stop_tracked_daemons(meta_file)
    cmd = [
        vllm_bin,
        "preload",
        "--model",
        str(resolved_model),
        "--tensor-parallel-size",
        str(tp_size),
        "--pipeline-parallel-size",
        str(pp_size),
        "--dtype",
        dtype,
    ]
    if quantization:
        cmd.extend(["--quantization", quantization])
    if extra_args:
        cmd.extend(extra_args)

    log_fp = state_dir / f"vllm_preload_{host}_gpu{base_gpu_id}.log"
    with log_fp.open("wb") as log_handle:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    deadline = time.monotonic() + ready_wait_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return {
                "ok": False,
                "error": f"vllm preload exited early (rc={proc.returncode}); inspect {log_fp}",
            }
        log_text = log_fp.read_text(encoding="utf-8", errors="ignore").lower()
        if "ready" in log_text or "listening" in log_text:
            break
        time.sleep(0.5)

    record = {
        "engine": "vllm",
        "host": host,
        "base_gpu_id": base_gpu_id,
        "signature": signature,
        "pids": [proc.pid],
        "log_file": str(log_fp),
        "client_flags": ["--load-format", "ipc_cache"],
        "last_used_at": time.time(),
        "idle_ttl_seconds": idle_ttl_seconds,
    }
    meta_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    spawn_idle_ttl_reaper(meta_file, idle_ttl_seconds)
    return {"ok": True, "reused": False, "alive": True, **record}


def read_host_meminfo() -> dict[str, int]:
    """Parse `/proc/meminfo` in bytes on Linux, with POSIX `sysconf` fallback on macOS/BSD."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        out: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                scale = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
                out[key.strip()] = int(parts[0]) * scale
        return out
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
        page_sz = int(os.sysconf("SC_PAGE_SIZE"))
        if "SC_AVPHYS_PAGES" in os.sysconf_names:
            return {"MemAvailable": int(os.sysconf("SC_AVPHYS_PAGES")) * page_sz}
    return {}


def check_sglang_ipc_quant_allowlist(model_path: Path, explicit_quant: str) -> tuple[bool, str]:
    """Verify checkpoint quantization matches SGLang's zero-copy IPC allowlist (BF16/FP16 or block FP8)."""
    cfg_fp = model_path / "config.json"
    if not cfg_fp.is_file():
        return True, "config.json not found; proceeding without static filter"
    cfg = json.loads(cfg_fp.read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    quant_cfg = cfg.get("quantization_config") or text_cfg.get("quantization_config")
    q_method = (
        explicit_quant.strip().lower()
        or str((quant_cfg or {}).get("quant_method") or "").strip().lower()
    )
    if not q_method and quant_cfg is None:
        return True, "unquantized checkpoint"
    if (
        q_method == "fp8"
        and isinstance(quant_cfg, dict)
        and quant_cfg.get("weight_block_size") is not None
    ):
        return True, "block-wise fp8 checkpoint"
    return (
        False,
        f"Quantization {q_method!r} is outside SGLang's zero-copy IPC allowlist; use prewarm-pagecache instead.",
    )


def _host_token() -> str:
    """Return a filesystem-safe hostname token for per-host daemon state isolation on NFS."""
    raw = socket.gethostname() or "localhost"
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in raw) or "localhost"


def compute_topology_signature(**kwargs: Any) -> str:
    """Return a compact, socket-path-safe topology key for weight-cache compatibility matching."""
    canonical = json.dumps(kwargs, sort_keys=True, default=str).encode("utf-8")
    crc = zlib.crc32(canonical) & 0xFFFFFFFF
    tp = kwargs.get("tp", 1)
    dp = kwargs.get("dp", 1)
    ep = kwargs.get("ep", 1)
    return f"t{tp}d{dp}e{ep}_{crc:08x}"


def is_pid_alive(pid: int) -> bool:
    """Return True if OS process `pid` exists."""
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def is_process_group_alive(pid: int) -> bool:
    """Return True if process group `pid` or leader `pid` still has any live process."""
    try:
        os.killpg(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return is_pid_alive(pid)


def kill_process_group(pid: int) -> None:
    """Terminate process group `pid` cleanly with SIGTERM followed by SIGKILL."""
    for sig, wait_s in ((signal.SIGTERM, 2.5), (signal.SIGKILL, 0.2)):
        try:
            os.killpg(pid, sig)
        except OSError:
            if not is_pid_alive(pid):
                return
            try:
                os.kill(pid, sig)
            except OSError:
                return
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline and is_process_group_alive(pid):
            time.sleep(0.1)
        if not is_process_group_alive(pid):
            return


def touch_daemon_activity(meta_file: Path, *, idle_ttl_seconds: float) -> None:
    """Refresh `last_used_at` (and `idle_ttl_seconds`) in `meta_file` on daemon reuse."""
    if not meta_file.is_file():
        return
    try:
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        data["last_used_at"] = time.time()
        data["idle_ttl_seconds"] = idle_ttl_seconds
        meta_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except (OSError, ValueError):
        return


def spawn_idle_ttl_reaper(meta_file: Path, idle_ttl_seconds: float) -> None:
    """Spawn a detached lightweight watchdog freeing VRAM once `meta_file` stays idle past TTL."""
    if idle_ttl_seconds <= 0:
        return
    subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "reap-idle",
            "--meta-file",
            str(meta_file.resolve()),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def reap_idle_daemon(meta_file: Path) -> dict[str, Any]:
    """Poll `meta_file` until daemons stop or `idle_ttl_seconds` elapses since `last_used_at`."""
    resolved = meta_file.resolve()
    while resolved.is_file():
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            time.sleep(5.0)
            continue
        pids = [int(p) for p in (data.get("pids") or [])]
        if not pids or not any(is_process_group_alive(p) for p in pids):
            return stop_tracked_daemons(resolved)
        ttl = float(data.get("idle_ttl_seconds") or 3600.0)
        if ttl <= 0:
            return {"ok": True, "reaped": False}
        last_used = float(data.get("last_used_at") or time.time())
        remaining = (last_used + ttl) - time.time()
        if remaining <= 0:
            stopped = stop_tracked_daemons(resolved)
            return {"ok": True, "reaped": True, **stopped}
        time.sleep(min(30.0, max(1.0, remaining)))
    return {"ok": True, "reaped": False}


def inspect_tracked_daemons(meta_file: Path) -> dict[str, Any]:
    """Check whether all tracked daemon PIDs and process groups in `meta_file` are still alive."""
    if not meta_file.is_file():
        return {"ok": True, "alive": False, "pids": []}
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    owner_host = data.get("host")
    if owner_host and owner_host != _host_token():
        return {"ok": True, "alive": False, "foreign_host": True, **data}
    pids = [int(p) for p in (data.get("pids") or [])]
    alive = bool(pids) and all(is_pid_alive(p) and is_process_group_alive(p) for p in pids)
    return {"ok": True, "alive": alive, **data}


def stop_tracked_daemons(meta_file: Path) -> dict[str, Any]:
    """Terminate all tracked daemon process groups and clean up socket/ready files."""
    if not meta_file.is_file():
        return {"ok": True, "stopped_pids": []}
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    owner_host = data.get("host")
    if owner_host and owner_host != _host_token():
        return {
            "ok": False,
            "foreign_host": True,
            "error": (
                f"Refusing to kill daemon PIDs owned by remote host {owner_host!r} "
                f"from {_host_token()!r}."
            ),
            "stopped_pids": [],
        }
    pids = [int(p) for p in (data.get("pids") or [])]
    for pid in pids:
        kill_process_group(pid)
    sock_prefix = data.get("socket_prefix")
    if sock_prefix:
        for stale in glob.glob(f"{sock_prefix}_*"):
            Path(stale).unlink(missing_ok=True)
    meta_file.unlink(missing_ok=True)
    return {"ok": True, "stopped_pids": pids}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for shard checks, PageCache pre-warming, and IPC weight daemons."""
    parser = argparse.ArgumentParser(
        description="Checkpoint Shard Verifier, Host PageCache Pre-Warmer & GPU IPC Weight Daemon"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_vs = sub.add_parser(
        "verify-shards", help="Validate safetensors.index.json weight_map completeness"
    )
    p_vs.add_argument("--model-path", type=Path, required=True)

    p_pw = sub.add_parser(
        "prewarm-pagecache", help="Fault model shards into Host-RAM PageCache"
    )
    p_pw.add_argument("--model-path", type=Path, required=True)
    p_pw.add_argument("--threads", type=int, default=12)
    p_pw.add_argument("--min-headroom-ratio", type=float, default=1.30)
    p_pw.add_argument("--force", action="store_true")

    p_sgl = sub.add_parser("sglang-daemon", help="Manage SGLang zero-copy IPC weight_cache.daemon")
    p_sgl.add_argument("action", choices=("start", "status", "stop"))
    p_sgl.add_argument("--state-dir", type=Path, default=Path("/tmp/forersi_weight_cache"))
    p_sgl.add_argument("--python-bin", default=sys.executable)
    p_sgl.add_argument("--model-path", type=Path)
    p_sgl.add_argument("--tp", type=int, default=1)
    p_sgl.add_argument("--dp", type=int, default=1)
    p_sgl.add_argument("--pp", type=int, default=1)
    p_sgl.add_argument("--ep", type=int, default=1)
    p_sgl.add_argument("--dtype", default="auto")
    p_sgl.add_argument("--quantization", default="")
    p_sgl.add_argument("--enable-dp-attention", action="store_true")
    p_sgl.add_argument("--base-gpu-id", type=int, default=0)
    p_sgl.add_argument("--timeout", type=float, default=240.0)
    p_sgl.add_argument("--idle-ttl-seconds", type=float, default=3600.0)

    p_vllm = sub.add_parser("vllm-daemon", help="Manage vLLM preload IPC weight daemon")
    p_vllm.add_argument("action", choices=("start", "status", "stop"))
    p_vllm.add_argument("--state-dir", type=Path, default=Path("/tmp/forersi_weight_cache"))
    p_vllm.add_argument("--vllm-bin", default="vllm")
    p_vllm.add_argument("--model-path", type=Path)
    p_vllm.add_argument("--tp", type=int, default=1)
    p_vllm.add_argument("--pp", type=int, default=1)
    p_vllm.add_argument("--dtype", default="auto")
    p_vllm.add_argument("--quantization", default="")
    p_vllm.add_argument("--base-gpu-id", type=int, default=0)
    p_vllm.add_argument("--idle-ttl-seconds", type=float, default=3600.0)

    p_reap = sub.add_parser("reap-idle", help="Internal idle-TTL watchdog reaper")
    p_reap.add_argument("--meta-file", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "verify-shards":
        res = verify_safetensors_shards(args.model_path)
    elif args.cmd == "prewarm-pagecache":
        res = prewarm_checkpoint_pagecache(
            args.model_path,
            threads=args.threads,
            min_headroom_ratio=args.min_headroom_ratio,
            force=args.force,
        )
    elif args.cmd == "sglang-daemon":
        res = manage_sglang_daemon(
            args.action,
            state_dir=args.state_dir,
            python_bin=args.python_bin,
            model_path=args.model_path,
            tp_size=args.tp,
            dp_size=args.dp,
            pp_size=args.pp,
            ep_size=args.ep,
            dtype=args.dtype,
            quantization=args.quantization,
            enable_dp_attention=args.enable_dp_attention,
            base_gpu_id=args.base_gpu_id,
            timeout_seconds=args.timeout,
            idle_ttl_seconds=args.idle_ttl_seconds,
        )
    elif args.cmd == "reap-idle":
        res = reap_idle_daemon(args.meta_file)
    else:
        res = manage_vllm_daemon(
            args.action,
            state_dir=args.state_dir,
            vllm_bin=args.vllm_bin,
            model_path=args.model_path,
            tp_size=args.tp,
            pp_size=args.pp,
            dtype=args.dtype,
            quantization=args.quantization,
            base_gpu_id=args.base_gpu_id,
            idle_ttl_seconds=args.idle_ttl_seconds,
        )

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
