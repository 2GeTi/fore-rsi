# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
# Adapted from vLLM WorkerExtension collective-RPC patterns and Apache-2.0 hot-reload
# safeguards in open-agent-infra/RSInfer and sgl-project/sglang.

"""Zero-patch vLLM & vLLM-Ascend hot-rebinding worker extension and `/collective_rpc` CLI client.

Attach to any vLLM server across NVIDIA CUDA, AMD ROCm, MetaX MACA, and Huawei Ascend NPU via:
    PYTHONPATH="/path/to/this/dir:$PYTHONPATH" VLLM_SERVER_DEV_MODE=1 \\
      vllm serve <model> --worker-extension-cls vllm_hot_extension.ForeRSIHotWorkerExtension ...

Then hot-apply or roll back candidate edits across all TP/PP/DP workers via `POST /collective_rpc`.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import sys
import traceback
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ast_hot_rebind import (
    ColdRestartRequiredError,
    HotRebindTransaction,
    ProcessStateGuard,
    device_empty_cache,
    device_synchronize,
)
from sglang_hot_hook import diff_python_modules

__all__ = [
    "ForeRSIHotWorkerExtension",
    "main",
]

VLLM_TRANSACTIONS: list[tuple[HotRebindTransaction, bool]] = []
_VLLM_STATE_GUARD = ProcessStateGuard()


class ForeRSIHotWorkerExtension:
    """Mixin inherited dynamically by vLLM workers via `--worker-extension-cls`."""

    def forersi_hot_control(self, raw_command: str) -> dict[str, Any]:
        """Execute `hot_code`, `rollback`, `stats`, `reset_counts`, or `commit` on this worker rank."""
        payload = json.loads(raw_command) if isinstance(raw_command, str) else dict(raw_command)
        action = str(payload.get("action", "ping"))
        rank = getattr(self, "rank", 0)
        try:
            if action in ("ping", "stats"):
                return {
                    "ok": _VLLM_STATE_GUARD.tainted_reason is None,
                    "rank": rank,
                    **self.collect_hot_stats(),
                }
            if action == "reset_counts":
                for tx, _ in VLLM_TRANSACTIONS:
                    tx.reset_counts()
                return {"ok": True, "rank": rank, **self.collect_hot_stats()}
            if action == "commit":
                runner = getattr(self, "model_runner", None)
                _VLLM_STATE_GUARD.verify_parameter_layout(getattr(runner, "model", None))
                VLLM_TRANSACTIONS.clear()
                _VLLM_STATE_GUARD._reference_state = _VLLM_STATE_GUARD.snapshot_process_state()
                return {"ok": True, "rank": rank, "committed": True}
            if action == "rollback":
                return {
                    "ok": True,
                    "rank": rank,
                    **self.rollback_hot_transactions(all_transactions=bool(payload.get("all"))),
                }
            if action == "hot_code":
                return {"ok": True, "rank": rank, **self.apply_vllm_hot_code(payload)}
            return {"ok": False, "rank": rank, "error": f"Unsupported action {action!r}"}
        except ColdRestartRequiredError as exc:
            return {"ok": False, "rank": rank, "cold_restart_required": True, "error": str(exc)}
        except Exception as exc:
            return {
                "ok": False,
                "rank": rank,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }

    def apply_vllm_hot_code(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Rebind changed symbols with `@CustomOp` registry guards and recapture vLLM graphs."""
        if _VLLM_STATE_GUARD.tainted_reason:
            raise ColdRestartRequiredError(_VLLM_STATE_GUARD.tainted_reason)
        runner = getattr(self, "model_runner", None)
        model = getattr(runner, "model", None)
        if not VLLM_TRANSACTIONS:
            _VLLM_STATE_GUARD.ensure_reference(model)

        guards: list[tuple[Any, str, dict[str, Any]]] = []
        custom_op_mod = sys.modules.get("vllm.model_executor.custom_op")
        if custom_op_mod is not None:
            for cls_name in ("CustomOp", "PluggableLayer"):
                reg_cls = getattr(custom_op_mod, cls_name, None)
                reg_dict = getattr(reg_cls, "op_registry", None)
                if reg_cls is not None and isinstance(reg_dict, dict):
                    guards.append((reg_cls, "register", reg_dict))

        extra_prefixes = tuple(
            str(p).strip() for p in (payload.get("extra_package_prefixes") or ()) if str(p).strip()
        )
        tx = HotRebindTransaction(alias_package_prefixes=("vllm", "vllm_ascend"))
        summary = tx.apply(
            list(payload.get("modules") or []),
            registry_guards=guards,
            extra_package_prefixes=extra_prefixes,
        )
        try:
            _VLLM_STATE_GUARD.verify_parameter_layout(model)
        except ColdRestartRequiredError as exc:
            tx.rollback()
            _VLLM_STATE_GUARD.tainted_reason = str(exc)
            raise

        recaptured = False
        cleared_wrappers = 0
        if bool(payload.get("recapture_graphs", True)) and summary["rebound_symbols"]:
            try:
                recaptured, cleared_wrappers = self.clear_and_recapture_vllm_graphs()
                _VLLM_STATE_GUARD.verify_parameter_layout(model)
            except Exception as exc:
                tx.rollback()
                with contextlib.suppress(Exception):
                    self.clear_and_recapture_vllm_graphs()
                if isinstance(exc, ColdRestartRequiredError):
                    _VLLM_STATE_GUARD.tainted_reason = str(exc)
                raise

            comp_cfg = getattr(self, "compilation_config", None)
            comp_mode = str(getattr(comp_cfg, "mode", getattr(comp_cfg, "level", 0)) or 0)
            fx_compiled = comp_mode not in ("0", "NONE", "CompilationMode.NONE", "")
            if (
                recaptured
                and fx_compiled
                and summary["touched_classes"]
                and len(tx.dead_symbols()) == len(summary["rebound_symbols"])
            ):
                tx.rollback()
                self.clear_and_recapture_vllm_graphs()
                raise ColdRestartRequiredError(
                    "Modified model class was traced by vLLM torch.compile (Dynamo FX); "
                    "restart with --load-format ipc_cache and TORCHINDUCTOR_FX_GRAPH_CACHE=1."
                )

        VLLM_TRANSACTIONS.append((tx, recaptured))
        return {
            **summary,
            "graph_recaptured": recaptured,
            "cleared_graph_containers": cleared_wrappers,
            **self.collect_hot_stats(),
        }

    def clear_and_recapture_vllm_graphs(self) -> tuple[bool, int]:
        """Clear `CUDAGraphWrapper` / `ACLGraphWrapper` caches, refresh pool handles, and recapture."""
        model_cfg = getattr(self, "model_config", None)
        if bool(getattr(model_cfg, "enforce_eager", False)):
            return False, 0
        runner = getattr(self, "model_runner", None)
        if runner is None or not hasattr(runner, "capture_model"):
            return False, 0

        device_synchronize()
        cleared = 0
        for cg_mod_name, wrapper_name in (
            ("vllm.compilation.cuda_graph", "CUDAGraphWrapper"),
            ("vllm_ascend.compilation.acl_graph", "ACLGraphWrapper"),
        ):
            cg_mod = sys.modules.get(cg_mod_name)
            wrapper_cls = getattr(cg_mod, wrapper_name, None) if cg_mod is not None else None
            if wrapper_cls is not None and callable(getattr(wrapper_cls, "clear_all_graphs", None)):
                wrapper_cls.clear_all_graphs()
                cleared += 1

        for mgr_attr in (
            "cudagraph_manager",
            "aclgraph_manager",
            "graph_manager",
            "encoder_cudagraph_manager",
        ):
            mgr = getattr(runner, mgr_attr, None)
            if mgr is not None:
                for dict_attr in (
                    "graphs",
                    "concrete_cudagraph_entries",
                    "concrete_aclgraph_entries",
                ):
                    entries = getattr(mgr, dict_attr, None)
                    if isinstance(entries, dict) and entries:
                        entries.clear()
                        cleared += 1

        for obj in gc.get_objects():
            type_name = type(obj).__name__
            if type_name in ("CUDAGraphWrapper", "ACLGraphWrapper"):
                for dict_attr in ("concrete_cudagraph_entries", "concrete_aclgraph_entries"):
                    entries = getattr(obj, dict_attr, None)
                    if isinstance(entries, dict) and entries:
                        entries.clear()
                        cleared += 1
                if hasattr(obj, "first_run_finished"):
                    obj.first_run_finished = False

        gc.collect()
        device_empty_cache()
        plat_mod = sys.modules.get("vllm.platforms")
        cur_plat = getattr(plat_mod, "current_platform", None) if plat_mod is not None else None
        if cur_plat is not None and hasattr(cur_plat, "get_global_graph_pool"):
            cur_plat.__class__._global_graph_pool = None
            fresh_pool = cur_plat.get_global_graph_pool()
            for mgr_attr in ("cudagraph_manager", "aclgraph_manager", "graph_manager"):
                mgr = getattr(runner, mgr_attr, None)
                if mgr is not None and getattr(mgr, "pool", None) is not None:
                    mgr.pool = fresh_pool

        runner.capture_model()
        device_synchronize()
        return True, cleared

    def rollback_hot_transactions(self, *, all_transactions: bool = False) -> dict[str, Any]:
        """Revert the latest (or all) hot transactions and recapture clean vLLM graphs if needed."""
        runner = getattr(self, "model_runner", None)
        model = getattr(runner, "model", None)
        if not VLLM_TRANSACTIONS:
            _VLLM_STATE_GUARD.verify_parameter_layout(model)
            _VLLM_STATE_GUARD.verify_process_state()
            return {"rolled_back": 0, "graph_recaptured": False}
        need_recapture = False
        count = 0
        while VLLM_TRANSACTIONS:
            tx, dirtied = VLLM_TRANSACTIONS.pop()
            tx.rollback()
            need_recapture = need_recapture or dirtied
            count += 1
            if not all_transactions:
                break
        recaptured = False
        if need_recapture:
            recaptured, _ = self.clear_and_recapture_vllm_graphs()
        try:
            _VLLM_STATE_GUARD.verify_parameter_layout(model)
            if not VLLM_TRANSACTIONS:
                _VLLM_STATE_GUARD.verify_process_state()
        except ColdRestartRequiredError as exc:
            _VLLM_STATE_GUARD.tainted_reason = str(exc)
            raise
        return {"rolled_back": count, "graph_recaptured": recaptured}

    def collect_hot_stats(self) -> dict[str, Any]:
        """Return merged `call_counts`, `dead_symbols`, and `state_drift` across worker transactions."""
        merged: dict[str, int] = {}
        dead: list[str] = []
        for tx, _ in VLLM_TRANSACTIONS:
            for sym, cnt in tx.call_counts.items():
                merged[sym] = merged.get(sym, 0) + cnt
            dead.extend(tx.dead_symbols())
        return {
            "active_transactions": len(VLLM_TRANSACTIONS),
            "call_counts": merged,
            "dead_symbols": sorted(set(dead)),
            "state_drift": _VLLM_STATE_GUARD.state_drift(),
            **(
                {"cold_restart_required": True, "tainted_reason": _VLLM_STATE_GUARD.tainted_reason}
                if _VLLM_STATE_GUARD.tainted_reason
                else {}
            ),
        }


def main(argv: list[str] | None = None) -> int:
    """CLI client for driving vLLM hot-rebinding over `POST /collective_rpc`."""
    parser = argparse.ArgumentParser(description="vLLM Collective-RPC Hot-Rebind Client")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("ping", "stats", "reset-counts", "rollback", "commit"):
        p = sub.add_parser(name)
        p.add_argument("--url", default="http://127.0.0.1:8000")
        if name == "rollback":
            p.add_argument("--all", action="store_true")

    p_app = sub.add_parser("apply", help="Hot-rebind modified .py files from --candidate-dir")
    p_app.add_argument("--url", default="http://127.0.0.1:8000")
    p_app.add_argument("--base-dir", type=Path, action="append", required=True)
    p_app.add_argument("--candidate-dir", type=Path, action="append", required=True)
    p_app.add_argument("--extra-package-prefixes", default="")
    p_app.add_argument("--no-recapture", action="store_true")

    args = parser.parse_args(argv)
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
        cmd_payload: dict[str, Any] = {
            "action": "hot_code",
            "modules": modules,
            "extra_package_prefixes": extra_prefixes,
            "recapture_graphs": not args.no_recapture,
        }
    elif args.cmd == "rollback":
        cmd_payload = {"action": "rollback", "all": bool(args.all)}
    else:
        cmd_payload = {"action": args.cmd.replace("-", "_")}

    reply = call_vllm_collective_rpc(args.url, cmd_payload)
    print(json.dumps(reply, ensure_ascii=False, indent=2))
    return 0 if reply.get("ok") else 1


def call_vllm_collective_rpc(
    base_url: str,
    command: dict[str, Any],
    *,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Invoke `forersi_hot_control` on all vLLM workers via `VLLM_SERVER_DEV_MODE=1` `/collective_rpc`."""
    body = json.dumps(
        {
            "method": "forersi_hot_control",
            "args": [json.dumps(command, ensure_ascii=False)],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/collective_rpc",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    results = raw.get("results", raw) if isinstance(raw, dict) else raw
    workers = [
        w for w in (results if isinstance(results, list) else [results]) if isinstance(w, dict)
    ]
    ok = bool(workers) and all(bool(w.get("ok")) for w in workers)
    merged_counts: dict[str, int] = {}
    for worker in workers:
        for sym, cnt in (worker.get("call_counts") or {}).items():
            merged_counts[sym] = max(merged_counts.get(sym, 0), int(cnt))
    return {"ok": ok, "call_counts": merged_counts, "workers": workers}


if __name__ == "__main__":
    raise SystemExit(main())
