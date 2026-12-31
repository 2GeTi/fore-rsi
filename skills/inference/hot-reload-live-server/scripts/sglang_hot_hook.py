# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
# Adapted from Apache-2.0 live hot-reload, Custom AllReduce recapture guards, and
# multi-graph lifetime controls in sgl-project/sglang and open-agent-infra/RSInfer.

"""All-rank SGLang hot-rebinding hook (`sitecustomize.py`) and one-command CLI client.

Installs a lazy `sys.meta_path` post-import finder (avoiding premature accelerator initialization
before worker spawn) that extends `Scheduler.set_internal_state` across all TP ranks on NVIDIA CUDA,
AMD ROCm, MetaX MACA, and Huawei Ascend NPU so live SGLang servers can hot-refresh scheduler knobs,
expand `ReqToTokenPool` / `GraphSharedOutput` tensors in place via `.resize_()`, hot-rebind changed
Python/Triton/TileLang/C++ callables across engine core and external plugins, recapture main and
speculative (`EAGLE`, `MTP`, `DFlash2`, `DSpine2`) device graphs, check `call_counts` for dead
edits, and roll back atomically.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time
import traceback
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ast_hot_rebind import (  # noqa: E402
    ColdRestartRequiredError,
    HotRebindTransaction,
    ProcessStateGuard,
    device_empty_cache,
    device_synchronize,
)

__all__ = [
    "LazySchedulerHookFinder",
    "diff_python_modules",
    "install_sglang_worker_hook",
    "main",
    "recapture_sglang_graphs",
]

CONTROL_KEY = "__forersi_hot_cmd__"
REGISTERED_CUSTOM_AR_ENV = "SGLANG_HOT_HOOK_REGISTERED_CUSTOM_AR"
ACTIVE_TRANSACTIONS: list[tuple[HotRebindTransaction, bool]] = []
_STATE_GUARD = ProcessStateGuard()
_SPEC_RUNNER_ATTRS = (
    "_cycle_supergraph_runner",
    "_aux_graph_runner",
    "aux_graph_runner",
    "cuda_graph_runner",
    "decode_cuda_graph_runner",
    "prefill_cuda_graph_runner",
    "cuda_graph_runner_for_draft_extend",
    "draft_extend_cuda_graph_runner",
    "verify_cuda_graph_runner",
    "_uno_draft_cuda_graph_runner",
)


class LazySchedulerHookFinder(importlib.abc.MetaPathFinder):
    """Intercept `sglang.srt.managers.scheduler` post-import without touching other modules."""

    TARGET_MODULE = "sglang.srt.managers.scheduler"

    def __init__(self) -> None:
        self.active = False

    def find_spec(
        self,
        fullname: str,
        path: Any,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        """Wrap the standard loader for `sglang.srt.managers.scheduler` once."""
        if fullname != self.TARGET_MODULE or self.active:
            return None
        self.active = True
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            self.active = False
        if spec is None or spec.loader is None:
            return spec
        original_loader = spec.loader

        class PostImportLoader(importlib.abc.Loader):
            def create_module(
                self, module_spec: importlib.machinery.ModuleSpec
            ) -> ModuleType | None:
                if hasattr(original_loader, "create_module"):
                    return original_loader.create_module(module_spec)
                return None

            def exec_module(self, module: ModuleType) -> None:
                original_loader.exec_module(module)
                patch_scheduler_module(module)

        spec.loader = PostImportLoader()
        return spec


def install_sglang_worker_hook() -> None:
    """Register `LazySchedulerHookFinder` on `sys.meta_path` when `FORERSI_SGLANG_HOT_HOOK=1`."""
    if os.environ.get("FORERSI_SGLANG_HOT_HOOK", "0").strip() != "1":
        return
    target_mod = sys.modules.get(LazySchedulerHookFinder.TARGET_MODULE)
    if target_mod is not None:
        patch_scheduler_module(target_mod)
        return
    if not any(isinstance(finder, LazySchedulerHookFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, LazySchedulerHookFinder())


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for generating `sitecustomize.py` and driving live SGLang hot swaps."""
    parser = argparse.ArgumentParser(description="SGLang All-Rank Hot-Rebind Hook & Client")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_inst = sub.add_parser("install-hook", help="Write sitecustomize.py into --hook-dir")
    p_inst.add_argument("--hook-dir", type=Path, required=True)

    default_scratch = Path(os.environ.get("FORERSI_SGLANG_HOT_DIR", "/tmp/forersi_sglang_hot"))
    for name in ("ping", "stats", "reset-counts", "rollback", "commit"):
        p = sub.add_parser(name)
        p.add_argument("--url", default="http://127.0.0.1:30000")
        p.add_argument("--scratch-dir", type=Path, default=default_scratch)
        p.add_argument(
            "--admin-key",
            "--admin-api-key",
            dest="admin_key",
            default=os.environ.get("SGLANG_ADMIN_API_KEY", ""),
        )
        if name == "rollback":
            p.add_argument("--all", action="store_true")

    p_pol = sub.add_parser("policy", help="Update live out-of-graph scheduler parameters")
    p_pol.add_argument("--url", default="http://127.0.0.1:30000")
    p_pol.add_argument(
        "--updates-json", required=True, help="JSON dict, e.g. '{\"chunked_prefill_size\": 8192}'"
    )
    p_pol.add_argument("--recapture-graphs", action="store_true")
    p_pol.add_argument("--scratch-dir", type=Path, default=default_scratch)
    p_pol.add_argument(
        "--admin-key",
        "--admin-api-key",
        dest="admin_key",
        default=os.environ.get("SGLANG_ADMIN_API_KEY", ""),
    )

    p_app = sub.add_parser("apply", help="Hot-rebind modified .py files from --candidate-dir")
    p_app.add_argument("--url", default="http://127.0.0.1:30000")
    p_app.add_argument(
        "--base-dir",
        type=Path,
        action="append",
        required=True,
        help="Baseline source root (repeatable for engine + external plugin directories)",
    )
    p_app.add_argument(
        "--candidate-dir",
        type=Path,
        action="append",
        required=True,
        help="Candidate source root matching each --base-dir in order",
    )
    p_app.add_argument(
        "--extra-package-prefixes",
        default="",
        help="Comma-separated extra top-level package names for cross-module alias sweeping",
    )
    p_app.add_argument("--no-recapture", action="store_true")
    p_app.add_argument("--scratch-dir", type=Path, default=default_scratch)
    p_app.add_argument(
        "--admin-key",
        "--admin-api-key",
        dest="admin_key",
        default=os.environ.get("SGLANG_ADMIN_API_KEY", ""),
    )

    args = parser.parse_args(argv)
    if args.cmd == "install-hook":
        site_fp = write_sitecustomize_hook(args.hook_dir.resolve())
        print(json.dumps({"hook_dir": str(args.hook_dir.resolve()), "sitecustomize": str(site_fp)}))
        return 0

    if args.cmd == "apply":
        if len(args.base_dir) != len(args.candidate_dir):
            parser.error("Pass the same number of --base-dir and --candidate-dir arguments.")
        base_roots = [p.resolve() for p in args.base_dir]
        cand_roots = [p.resolve() for p in args.candidate_dir]
        extra_prefixes = [
            part.strip()
            for part in str(args.extra_package_prefixes).replace(":", ",").split(",")
            if part.strip()
        ]
        modules = diff_python_modules(base_roots, cand_roots)
        payload: dict[str, Any] = {
            "action": "hot_code",
            "modules": modules,
            "extra_package_prefixes": extra_prefixes,
            "recapture_graphs": not args.no_recapture,
        }
    elif args.cmd == "policy":
        payload = {
            "action": "hot_policy",
            "updates": json.loads(args.updates_json),
            "recapture_graphs": args.recapture_graphs,
        }
    elif args.cmd == "rollback":
        payload = {"action": "rollback", "all": bool(args.all)}
    else:
        payload = {"action": args.cmd.replace("-", "_")}

    reply = send_sglang_command(
        args.url,
        payload,
        scratch_dir=args.scratch_dir.resolve(),
        admin_api_key=args.admin_key,
    )
    print(json.dumps(reply, ensure_ascii=False, indent=2))
    return 0 if reply.get("ok") else 1


def patch_scheduler_module(module: ModuleType) -> None:
    """Wrap `Scheduler.set_internal_state` on `module` to handle `__forersi_hot_cmd__` payloads."""
    scheduler_cls = getattr(module, "Scheduler", None)
    if scheduler_cls is None or getattr(scheduler_cls, "forersi_hot_patched", False):
        return
    original_handler = scheduler_cls.set_internal_state

    @functools.wraps(original_handler)
    def wrapped_set_internal_state(self: Any, recv_req: Any) -> Any:
        server_args_dict = getattr(recv_req, "server_args", None)
        if isinstance(server_args_dict, dict) and CONTROL_KEY in server_args_dict:
            raw_ref = server_args_dict[CONTROL_KEY]
            if isinstance(raw_ref, (int, float)):
                hot_dir = Path(os.environ.get("FORERSI_SGLANG_HOT_DIR", "/tmp/forersi_sglang_hot"))
                cmd_file = hot_dir / f"forersi_hot_cmd_{int(raw_ref)}.json"
            else:
                cmd_file = Path(str(raw_ref))
            return execute_worker_command(self, recv_req, cmd_file)
        return original_handler(self, recv_req)

    scheduler_cls.set_internal_state = wrapped_set_internal_state
    scheduler_cls.forersi_hot_patched = True


def execute_worker_command(scheduler: Any, recv_req: Any, cmd_file: Path) -> Any:
    """Execute a broadcast control command on the current TP rank and write rank-0 status JSON."""
    status_path: Any = None
    result: dict[str, Any]
    try:
        payload = json.loads(cmd_file.read_text(encoding="utf-8"))
        action = str(payload.get("action", "ping"))
        status_path = payload.get("status_file")
        if action in ("ping", "stats"):
            result = collect_worker_stats(scheduler)
        elif action == "reset_counts":
            for tx, _ in ACTIVE_TRANSACTIONS:
                tx.reset_counts()
            result = collect_worker_stats(scheduler)
        elif action == "hot_policy":
            result = apply_hot_policy(scheduler, payload)
        elif action == "hot_code":
            result = apply_hot_code(scheduler, payload)
        elif action == "rollback":
            result = rollback_last_transaction(scheduler, all_transactions=bool(payload.get("all")))
        elif action == "commit":
            model_runner = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
            model = getattr(model_runner, "model", None)
            _STATE_GUARD.verify_parameter_layout(model)
            ACTIVE_TRANSACTIONS.clear()
            _STATE_GUARD._reference_state = _STATE_GUARD.snapshot_process_state()
            result = {"ok": True, "committed": True}
        else:
            result = {"ok": False, "error": f"Unknown hot action {action!r}"}
    except ColdRestartRequiredError as exc:
        result = {"ok": False, "cold_restart_required": True, "error": str(exc)}
    except Exception as exc:
        result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    if status_path and getattr(scheduler, "tp_rank", 0) == 0:
        with contextlib.suppress(OSError):
            Path(str(status_path)).write_text(
                json.dumps(result, ensure_ascii=False), encoding="utf-8"
            )
    return make_state_response(recv_req, ok=bool(result.get("ok")), info=result)


def make_state_response(recv_req: Any, *, ok: bool, info: dict[str, Any]) -> Any:
    """Construct SGLang's `SetInternalStateReqOutput` across upstream SGLang versions."""
    from sglang.srt.managers.io_struct import SetInternalStateReqOutput

    for kwargs in (
        {"updated": ok, "server_args": info},
        {"updated": ok, "message": json.dumps(info)},
        {"updated": ok},
    ):
        try:
            return SetInternalStateReqOutput(**kwargs)
        except TypeError:
            continue
    return SetInternalStateReqOutput(updated=ok)


def apply_hot_policy(scheduler: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Update live out-of-graph scheduler attributes and expand request/logit pools in place."""
    if _STATE_GUARD.tainted_reason:
        raise ColdRestartRequiredError(_STATE_GUARD.tainted_reason)
    updates = dict(payload.get("updates") or {})
    tx = HotRebindTransaction()
    server_args = getattr(scheduler, "server_args", None)
    model_runner = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
    if not ACTIVE_TRANSACTIONS:
        _STATE_GUARD.ensure_reference(getattr(model_runner, "model", None))

    if "max_running_requests" in updates and model_runner is not None:
        expand_pool_in_place(scheduler, model_runner, int(updates["max_running_requests"]), tx)

    applied: list[str] = []
    for key, val in updates.items():
        for target in (scheduler, server_args):
            if target is not None and hasattr(target, key):
                prev = getattr(target, key)
                setattr(target, key, val)
                tx.restorers.append(lambda obj=target, k=key, v=prev: setattr(obj, k, v))
                applied.append(key)

    recaptured = False
    if payload.get("recapture_graphs") and model_runner is not None:
        recaptured = recapture_sglang_graphs(model_runner, scheduler)

    ACTIVE_TRANSACTIONS.append((tx, recaptured))
    return {
        "ok": True,
        "applied_keys": sorted(set(applied)),
        "graph_recaptured": recaptured,
        "captured_graphs": summarize_captured_graphs(model_runner, scheduler),
    }


def expand_pool_in_place(
    scheduler: Any,
    model_runner: Any,
    target_max_reqs: int,
    tx: HotRebindTransaction,
) -> None:
    """Expand plain Transformer `ReqToTokenPool` and `GraphSharedOutput` via `.resize_()`."""
    pool = getattr(model_runner, "req_to_token_pool", None) or getattr(
        scheduler, "req_to_token_pool", None
    )
    if pool is not None and target_max_reqs > int(getattr(pool, "size", 0)):
        if hasattr(pool, "mamba_pool") or hasattr(pool, "_unified_buffer"):
            raise ColdRestartRequiredError(
                "Hybrid Mamba/unified pool resize requires a worker restart."
            )
        in_use = int(pool.size) - len(pool.free_slots)
        if in_use != 0:
            raise RuntimeError(
                f"Drain active requests before resizing ReqToTokenPool (in_use={in_use})."
            )
        old_size, old_alloc = int(pool.size), int(pool._alloc_size)
        new_alloc = target_max_reqs + 1
        pool.req_to_token.resize_((new_alloc, pool.max_context_len))
        pool.req_to_token[old_alloc:].zero_()
        pool.req_generation.resize_((new_alloc,))
        pool.req_generation[old_alloc:].zero_()
        pool.size = target_max_reqs
        pool._alloc_size = new_alloc
        pool.free_slots = list(range(1, new_alloc))

        def restore_pool() -> None:
            pool.req_to_token.resize_((old_alloc, pool.max_context_len))
            pool.req_generation.resize_((old_alloc,))
            pool.size = old_size
            pool._alloc_size = old_alloc
            pool.free_slots = list(range(1, old_alloc))

        tx.restorers.append(restore_pool)

    gso = getattr(model_runner, "graph_shared_output", None)
    if gso is not None and target_max_reqs > int(getattr(gso, "max_rows", 0)):
        old_rows = int(gso.max_rows)
        gso.max_rows = target_max_reqs
        for vocab_sz, buf in list(getattr(gso, "_logits_buffers", {}).items()):
            buf.resize_((target_max_reqs, vocab_sz))
            buf.zero_()

        def restore_gso() -> None:
            gso.max_rows = old_rows
            for vocab_sz, buf in list(getattr(gso, "_logits_buffers", {}).items()):
                buf.resize_((old_rows, vocab_sz))

        tx.restorers.append(restore_gso)


def apply_hot_code(scheduler: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Hot-rebind modified module definitions across engine/plugins and recapture device graphs."""
    if _STATE_GUARD.tainted_reason:
        raise ColdRestartRequiredError(_STATE_GUARD.tainted_reason)
    model_runner = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
    model = getattr(model_runner, "model", None)
    if not ACTIVE_TRANSACTIONS:
        _STATE_GUARD.ensure_reference(model)

    extra_prefixes = tuple(
        str(p).strip() for p in (payload.get("extra_package_prefixes") or ()) if str(p).strip()
    )
    tx = HotRebindTransaction(alias_package_prefixes=("sglang",))
    summary = tx.apply(
        list(payload.get("modules") or []),
        extra_package_prefixes=extra_prefixes,
    )
    try:
        _STATE_GUARD.verify_parameter_layout(model)
    except ColdRestartRequiredError as exc:
        tx.rollback()
        _STATE_GUARD.tainted_reason = str(exc)
        raise

    recapture = bool(payload.get("recapture_graphs", True))
    recaptured = False
    if recapture and summary["rebound_symbols"]:
        try:
            recaptured = recapture_sglang_graphs(model_runner, scheduler)
            _STATE_GUARD.verify_parameter_layout(model)
        except Exception as exc:
            tx.rollback()
            with contextlib.suppress(Exception):
                recapture_sglang_graphs(model_runner, scheduler)
            if isinstance(exc, ColdRestartRequiredError):
                _STATE_GUARD.tainted_reason = str(exc)
                raise
            if not ACTIVE_TRANSACTIONS:
                try:
                    _STATE_GUARD.verify_process_state()
                except ColdRestartRequiredError as drift_exc:
                    _STATE_GUARD.tainted_reason = str(drift_exc)
                    raise drift_exc from exc
            raise
    ACTIVE_TRANSACTIONS.append((tx, recaptured))
    return {
        "ok": True,
        **summary,
        "graph_recaptured": recaptured,
        **collect_worker_stats(scheduler),
    }


def recapture_sglang_graphs(model_runner: Any, scheduler: Any) -> bool:
    """Release existing SGLang device graph pools and recapture target + speculative runners.

    Covers standard decode/prefill graph runners alongside `EAGLE`, `MTP`, `DFlash2`
    (`_aux_graph_runner` + draft sampler capture hooks), `DSpine2`, and supergraph speculative
    workers across CUDA, ROCm, MetaX MACA, and Ascend NPU while temporarily disabling Custom
    AllReduce IPC registration during recapture to prevent fixed rank-data buffer overflow.
    """
    if model_runner is None:
        return False
    import gc

    import torch

    draft_worker = getattr(scheduler, "draft_worker", None)
    eager = getattr(model_runner, "eager_runner", None)
    prefill = getattr(model_runner, "prefill_cuda_graph_runner", None)
    decode = getattr(model_runner, "decode_cuda_graph_runner", None)
    had_prefill = prefill is not None and prefill is not eager

    with _temporary_custom_allreduce_copy_in(model_runner, scheduler):
        if (
            draft_worker is None
            and not had_prefill
            and callable(getattr(model_runner, "recapture_decode_cuda_graph", None))
        ):
            with torch.no_grad():
                model_runner.recapture_decode_cuda_graph()
            return True

        if draft_worker is not None:
            _release_speculative_graph_runners(draft_worker)

        if had_prefill:
            _release_sglang_graph_state(prefill, eager)
            model_runner.prefill_cuda_graph_runner = eager
        if decode is not None and decode is not eager:
            _release_sglang_graph_state(decode, eager)
            model_runner.decode_cuda_graph_runner = None

        legacy_cg = getattr(model_runner, "cuda_graph_runner", None)
        if legacy_cg is not None and legacy_cg is not decode and legacy_cg is not eager:
            _release_sglang_graph_state(legacy_cg, eager)
            model_runner.cuda_graph_runner = None

        gc.collect()
        device_empty_cache(torch)

        with torch.no_grad():
            if had_prefill:
                if callable(getattr(model_runner, "init_prefill_cuda_graph", None)):
                    model_runner.init_prefill_cuda_graph()
                else:
                    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
                        capture_prefill_graph,
                    )

                    model_runner.prefill_cuda_graph_runner = capture_prefill_graph(
                        model_runner=model_runner,
                        eager_runner=eager,
                    ).runner

            if callable(getattr(model_runner, "init_decode_cuda_graph", None)):
                model_runner.init_decode_cuda_graph()
            elif callable(getattr(model_runner, "init_cuda_graphs", None)):
                model_runner.init_cuda_graphs()

            if draft_worker is not None:
                if callable(getattr(draft_worker, "init_cuda_graphs", None)):
                    draft_worker.init_cuda_graphs()
                elif callable(getattr(draft_worker, "init_device_graphs", None)):
                    draft_worker.init_device_graphs()
                elif callable(getattr(draft_worker, "_capture_cuda_graphs", None)):
                    draft_worker._capture_cuda_graphs()
    return True


def _release_speculative_graph_runners(draft_worker: Any) -> None:
    """Release main, draft-extend, supergraph, and DFlash2/DSpine2 auxiliary speculative graphs."""
    for dict_attr in ("_conf_states", "_runtime_states"):
        state_map = getattr(draft_worker, dict_attr, None)
        if isinstance(state_map, dict):
            state_map.clear()

    inner_draft = (
        getattr(draft_worker, "_draft_worker", None)
        or getattr(draft_worker, "draft_worker", None)
        or draft_worker
    )
    draft_mr = (
        getattr(draft_worker, "draft_model_runner", None)
        or getattr(draft_worker, "draft_runner", None)
        or getattr(inner_draft, "model_runner", None)
    )
    if draft_mr is not None and hasattr(draft_worker, "_maybe_build_draft_sampler"):
        for hook_attr in ("capture_tail_hooks", "capture_head_hooks"):
            hooks = getattr(draft_mr, hook_attr, None)
            if isinstance(hooks, list):
                hooks.clear()

    seen_holders: set[int] = set()
    for holder in (draft_worker, inner_draft, draft_mr, getattr(inner_draft, "model_runner", None)):
        if holder is None or id(holder) in seen_holders:
            continue
        seen_holders.add(id(holder))
        holder_eager = getattr(holder, "eager_runner", None)
        for attr in _SPEC_RUNNER_ATTRS:
            old_runner = getattr(holder, attr, None)
            if old_runner is not None and old_runner is not holder_eager:
                _cleanup_graph_runner(old_runner, holder_eager)
                setattr(holder, attr, None)


def summarize_captured_graphs(model_runner: Any, scheduler: Any) -> dict[str, Any]:
    """Report active captured device graph runner classes and bucket counts to catch eager fallbacks."""
    out: dict[str, Any] = {}
    if model_runner is not None:
        eager = getattr(model_runner, "eager_runner", None)
        for attr in ("decode_cuda_graph_runner", "prefill_cuda_graph_runner", "cuda_graph_runner"):
            runner = getattr(model_runner, attr, None)
            if runner is not None and runner is not eager:
                out[f"target.{attr}"] = _describe_runner(runner)

    draft_worker = getattr(scheduler, "draft_worker", None) if scheduler is not None else None
    if draft_worker is not None:
        inner_draft = (
            getattr(draft_worker, "_draft_worker", None)
            or getattr(draft_worker, "draft_worker", None)
            or draft_worker
        )
        draft_mr = (
            getattr(draft_worker, "draft_model_runner", None)
            or getattr(draft_worker, "draft_runner", None)
            or getattr(inner_draft, "model_runner", None)
        )
        seen: set[int] = set()
        for label, holder in (
            ("spec", draft_worker),
            ("draft_worker", inner_draft),
            ("draft_runner", draft_mr),
        ):
            if holder is None or id(holder) in seen:
                continue
            seen.add(id(holder))
            holder_eager = getattr(holder, "eager_runner", None)
            for attr in _SPEC_RUNNER_ATTRS:
                runner = getattr(holder, attr, None)
                if runner is not None and runner is not holder_eager:
                    out[f"{label}.{attr}"] = _describe_runner(runner)
    return out


def _describe_runner(runner: Any) -> dict[str, Any]:
    graphs = getattr(runner, "graphs", None)
    if not isinstance(graphs, dict):
        graphs = getattr(runner, "_graphs", None)
    bs_list = getattr(runner, "capture_bs", None)
    return {
        "class": type(runner).__name__,
        "buckets": (
            len(graphs)
            if isinstance(graphs, dict)
            else (len(bs_list) if isinstance(bs_list, (list, tuple)) else None)
        ),
    }


def _cleanup_graph_runner(runner: Any, eager_runner: Any) -> None:
    """Release backend graph exec handles and break runner <-> backend reference cycles."""
    if runner is None or runner is eager_runner:
        return
    backend = getattr(runner, "backend", None)
    if backend is not None and callable(getattr(backend, "cleanup", None)):
        backend.cleanup()
    elif callable(getattr(runner, "cleanup", None)):
        runner.cleanup()
    elif callable(getattr(runner, "close", None)):
        runner.close()
    for g_attr in ("graphs", "_graphs"):
        graphs_dict = getattr(runner, g_attr, None)
        if isinstance(graphs_dict, dict):
            graphs_dict.clear()
    if hasattr(runner, "_pool"):
        with contextlib.suppress(AttributeError, TypeError):
            runner._pool = None


def _release_sglang_graph_state(runner: Any, eager_runner: Any) -> None:
    """Release SGLang device graph pools cleanly across CUDA, ROCm, MACA, and Ascend NPU builds."""
    import gc

    import torch

    with contextlib.suppress(ImportError):
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            drop_elastic_cuda_graph_state,
        )

        drop_elastic_cuda_graph_state(decode_runner=runner, eager_runner=eager_runner)
        return

    device_synchronize(torch)
    _cleanup_graph_runner(runner, eager_runner)
    device_synchronize(torch)
    for mod_name in (
        "sglang.srt.model_executor.runner",
        "sglang.srt.model_executor.runner.base_cuda_graph_runner",
        "sglang.srt.model_executor.cuda_graph_runner",
    ):
        mod = sys.modules.get(mod_name)
        reset_pool = getattr(mod, "set_global_graph_memory_pool", None) if mod is not None else None
        if callable(reset_pool):
            reset_pool(None)
            break
    gc.collect()
    device_empty_cache(torch)


@contextlib.contextmanager
def _temporary_custom_allreduce_copy_in(model_runner: Any, scheduler: Any) -> Iterator[None]:
    """Disable Custom AllReduce IPC buffer registration during hot device graph recapture."""
    if os.environ.get(REGISTERED_CUSTOM_AR_ENV, "0").strip() == "1":
        yield
        return
    comms = _discover_custom_allreduce_comms(model_runner, scheduler)
    previous = [(comm, bool(comm.enable_register_for_capturing)) for comm in comms]
    try:
        for comm, _ in previous:
            comm.enable_register_for_capturing = False
        yield
    finally:
        for comm, prev_flag in previous:
            comm.enable_register_for_capturing = prev_flag


def _discover_custom_allreduce_comms(model_runner: Any, scheduler: Any) -> list[Any]:
    """Collect active Custom AllReduce instances across `parallel_state` and runner TP groups."""
    found: list[Any] = []
    seen_ids: set[int] = set()

    def add_comm(candidate_group_or_comm: Any) -> None:
        if candidate_group_or_comm is None:
            return
        obj = (
            candidate_group_or_comm()
            if callable(candidate_group_or_comm)
            else candidate_group_or_comm
        )
        if obj is None:
            return
        comm = (
            obj if hasattr(obj, "enable_register_for_capturing") else getattr(obj, "ca_comm", None)
        )
        if (
            comm is None
            or getattr(comm, "disabled", True)
            or not hasattr(comm, "enable_register_for_capturing")
            or id(comm) in seen_ids
        ):
            return
        seen_ids.add(id(comm))
        found.append(comm)

    parallel_state = sys.modules.get("sglang.srt.distributed.parallel_state")
    if parallel_state is not None:
        groups_dict = getattr(parallel_state, "_groups", None)
        if isinstance(groups_dict, dict):
            for ref in tuple(groups_dict.values()):
                add_comm(ref)
        for attr in ("_TP", "_WORLD", "_ATTN_TP"):
            add_comm(getattr(parallel_state, attr, None))

    draft_worker = getattr(scheduler, "draft_worker", None)
    inner_draft = (
        getattr(draft_worker, "_draft_worker", None)
        or getattr(draft_worker, "draft_worker", None)
        or draft_worker
    )
    draft_mr = getattr(inner_draft, "model_runner", None) if inner_draft is not None else None
    for holder in (scheduler, model_runner, draft_worker, inner_draft, draft_mr):
        if holder is not None:
            add_comm(getattr(holder, "tp_group", None))
            add_comm(getattr(holder, "ca_comm", None))
    return found


def rollback_last_transaction(scheduler: Any, *, all_transactions: bool = False) -> dict[str, Any]:
    """Revert the latest (or all) hot transactions, recapture graphs, and verify baseline state."""
    model_runner = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
    model = getattr(model_runner, "model", None)
    if not ACTIVE_TRANSACTIONS:
        _STATE_GUARD.verify_parameter_layout(model)
        _STATE_GUARD.verify_process_state()
        return {"ok": True, "rolled_back": 0, "graph_recaptured": False}
    need_recapture = False
    count = 0
    while ACTIVE_TRANSACTIONS:
        tx, dirtied_graph = ACTIVE_TRANSACTIONS.pop()
        tx.rollback()
        need_recapture = need_recapture or dirtied_graph
        count += 1
        if not all_transactions:
            break
    recaptured = False
    if need_recapture:
        recaptured = recapture_sglang_graphs(model_runner, scheduler)
    try:
        _STATE_GUARD.verify_parameter_layout(model)
        if not ACTIVE_TRANSACTIONS:
            _STATE_GUARD.verify_process_state()
    except ColdRestartRequiredError as exc:
        _STATE_GUARD.tainted_reason = str(exc)
        raise
    return {
        "ok": True,
        "rolled_back": count,
        "graph_recaptured": recaptured,
        "captured_graphs": summarize_captured_graphs(model_runner, scheduler),
    }


def collect_worker_stats(scheduler: Any) -> dict[str, Any]:
    """Aggregate execution counts, dead-symbol flags, active graphs, and process-state drift."""
    merged_counts: dict[str, int] = {}
    dead: list[str] = []
    for tx, _ in ACTIVE_TRANSACTIONS:
        for sym, cnt in tx.call_counts.items():
            merged_counts[sym] = merged_counts.get(sym, 0) + cnt
        dead.extend(tx.dead_symbols())
    drift = _STATE_GUARD.state_drift()
    model_runner = getattr(getattr(scheduler, "tp_worker", None), "model_runner", None)
    return {
        "ok": _STATE_GUARD.tainted_reason is None,
        "active_transactions": len(ACTIVE_TRANSACTIONS),
        "call_counts": merged_counts,
        "dead_symbols": sorted(set(dead)),
        "captured_graphs": summarize_captured_graphs(model_runner, scheduler),
        "state_drift": drift,
        **(
            {"cold_restart_required": True, "tainted_reason": _STATE_GUARD.tainted_reason}
            if _STATE_GUARD.tainted_reason
            else {}
        ),
    }


def diff_python_modules(
    base_dir: Path | Sequence[Path],
    candidate_dir: Path | Sequence[Path],
) -> list[dict[str, str]]:
    """Collect modified `.py` files across one or more `(base_dir, candidate_dir)` roots."""
    base_roots = [base_dir] if isinstance(base_dir, Path) else list(base_dir)
    cand_roots = [candidate_dir] if isinstance(candidate_dir, Path) else list(candidate_dir)
    if len(base_roots) != len(cand_roots):
        raise ValueError(
            f"base_dir count ({len(base_roots)}) must match candidate_dir count ({len(cand_roots)})."
        )

    modules: list[dict[str, str]] = []
    seen_modules: set[str] = set()
    for b_root, c_root in zip(base_roots, cand_roots, strict=True):
        b_resolved = b_root.resolve()
        c_resolved = c_root.resolve()
        base_files = list_python_files(b_resolved)
        cand_files = list_python_files(c_resolved)

        for rel in sorted(set(base_files) - set(cand_files)):
            raise ColdRestartRequiredError(f"Deleted Python file {rel} requires a worker restart.")

        for rel in sorted(cand_files):
            cand_fp = cand_files[rel]
            base_fp = base_files.get(rel)
            if base_fp is not None:
                cand_st, base_st = cand_fp.stat(), base_fp.stat()
                if (cand_st.st_dev, cand_st.st_ino) == (base_st.st_dev, base_st.st_ino):
                    continue
                if (
                    cand_st.st_size == base_st.st_size
                    and cand_fp.read_bytes() == base_fp.read_bytes()
                ):
                    continue

            mod_name = _infer_module_name(c_resolved, rel)
            if mod_name in seen_modules:
                raise ValueError(f"Duplicate modified module {mod_name!r} across candidate roots.")
            seen_modules.add(mod_name)

            entry: dict[str, str] = {
                "module_name": mod_name,
                "new_source": cand_fp.read_text(encoding="utf-8"),
            }
            if base_fp is not None:
                entry["original_source"] = base_fp.read_text(encoding="utf-8")
            modules.append(entry)
    return modules


def _infer_module_name(root: Path, rel_posix: str) -> str:
    """Resolve importable dotted `module_name` from `root` and relative POSIX path `rel_posix`."""
    parts = [seg for seg in rel_posix.split("/") if seg and seg != "."]
    if (root / "__init__.py").is_file():
        pkg_chain: list[str] = []
        cur = root
        while (cur / "__init__.py").is_file():
            pkg_chain.append(cur.name)
            if cur.parent == cur:
                break
            cur = cur.parent
        parts = [*reversed(pkg_chain), *parts]
    else:
        lower_dirs = [seg.lower() for seg in parts[:-1]]
        if "pythonpath" in lower_dirs:
            last_idx = max(idx for idx, seg in enumerate(lower_dirs) if seg == "pythonpath")
            parts = parts[last_idx + 1 :]
        elif len(parts) > 1 and parts[0] in ("python", "src"):
            parts = parts[1:]

    if parts[-1] == "__init__.py":
        mod_parts = parts[:-1]
        if not mod_parts:
            return root.name
        return ".".join(mod_parts)
    parts[-1] = parts[-1][:-3]
    return ".".join(parts)


def list_python_files(root: Path) -> dict[str, Path]:
    """Walk `root` and map relative POSIX paths to `.py` files outside build/cache directories."""
    ignored_dirs = {".git", "__pycache__", "build", "dist", ".venv", ".mypy_cache", ".ruff_cache"}
    found: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in ignored_dirs and not d.endswith(".egg-info")]
        rel_dir = Path(dirpath).relative_to(root)
        for fname in filenames:
            if fname.endswith(".py"):
                rel_posix = (rel_dir / fname).as_posix()
                found[rel_posix] = Path(dirpath) / fname
    return found


def send_sglang_command(
    base_url: str,
    payload: dict[str, Any],
    *,
    scratch_dir: Path,
    admin_api_key: str = "",
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Dispatch a command JSON to all SGLang TP ranks via `POST /set_internal_state`."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    nonce = int(time.time_ns() & 0x7FFF_FFFF_FFFF)
    cmd_file = scratch_dir / f"forersi_hot_cmd_{nonce}.json"
    status_file = scratch_dir / f"forersi_hot_status_{nonce}.json"
    cmd_file.write_text(
        json.dumps({**payload, "status_file": str(status_file)}, ensure_ascii=False),
        encoding="utf-8",
    )
    headers = {"Content-Type": "application/json"}
    if admin_api_key:
        headers["Authorization"] = f"Bearer {admin_api_key}"
    body = json.dumps({"server_args": {CONTROL_KEY: str(cmd_file)}}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/set_internal_state",
        data=body,
        headers=headers,
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        try:
            with opener.open(req, timeout=timeout) as resp:
                http_reply = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace").strip()[:400]
            if err.code == 401:
                hint = (
                    "HTTP 401 Unauthorized on /set_internal_state: pass --admin-api-key "
                    "(or export SGLANG_ADMIN_API_KEY) matching sglang.launch_server --admin-api-key."
                )
            elif err.code == 403:
                hint = (
                    "HTTP 403 Forbidden on /set_internal_state: SGLang classifies /set_internal_state "
                    "as admin_force; launch sglang.launch_server with --admin-api-key \"$SGLANG_ADMIN_API_KEY\" "
                    "and export SGLANG_ADMIN_API_KEY for sglang_hot_hook.py."
                )
            else:
                hint = f"HTTP {err.code} on /set_internal_state"
            return {
                "ok": False,
                "http_status": err.code,
                "error": f"{hint} ({detail})" if detail else hint,
            }
        status = (
            json.loads(status_file.read_text(encoding="utf-8"))
            if status_file.is_file()
            else {
                "ok": False,
                "error": (
                    "Worker hook did not write status_file; check FORERSI_SGLANG_HOT_HOOK=1 "
                    f"and FORERSI_SGLANG_HOT_DIR={scratch_dir}"
                ),
            }
        )
        if isinstance(http_reply, list):
            if not http_reply or not all(
                bool(r.get("ok", r.get("updated", True))) if isinstance(r, dict) else bool(r)
                for r in http_reply
            ):
                status["ok"] = False
        elif isinstance(http_reply, dict) and not bool(
            http_reply.get("ok", http_reply.get("updated", True))
        ):
            status["ok"] = False
        status["http_reply"] = http_reply
        return status
    finally:
        cmd_file.unlink(missing_ok=True)
        status_file.unlink(missing_ok=True)


def write_sitecustomize_hook(hook_dir: Path) -> Path:
    """Create `hook_dir/sitecustomize.py` pointing at this file's `install_sglang_worker_hook`."""
    hook_dir.mkdir(parents=True, exist_ok=True)
    site_fp = hook_dir / "sitecustomize.py"
    site_fp.write_text(
        "import os, sys\n"
        f"sys.path.insert(0, {str(SCRIPT_DIR)!r})\n"
        "if os.environ.get('FORERSI_SGLANG_HOT_HOOK') == '1':\n"
        f"    os.environ.setdefault('FORERSI_SGLANG_HOT_DIR', {str(hook_dir)!r})\n"
        "    import sglang_hot_hook\n"
        "    sglang_hot_hook.install_sglang_worker_hook()\n",
        encoding="utf-8",
    )
    return site_fp


if __name__ == "__main__":
    raise SystemExit(main())
