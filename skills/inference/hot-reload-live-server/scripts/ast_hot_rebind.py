# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
# Adapted from Apache-2.0 live hot-reload and process-state guard mechanisms in
# sgl-project/sglang (examples/plugins/forward_hot_reload) and open-agent-infra/RSInfer.

"""AST-scoped incremental Python/Triton/TileLang hot-rebinding engine for resident workers.

Compiles only modified function/class definitions without re-running module-level registrations,
mutates existing class methods in place so already-instantiated `nn.Module` and `Scheduler`
objects switch immediately, updates `from pkg.mod import fn` aliases across `sys.modules`, clears
sibling `@triton.jit` and `@tilelang.jit` caches, wraps rebound callables with execution counters
to detect `0`-call dead edits, and provides deterministic reverse rollback across CUDA, ROCm,
MetaX MACA, Ascend NPU (`torch_npu`), and CPU runtimes.

Compatible with Python 3.10+ target inference environments with zero third-party dependencies.
"""

from __future__ import annotations

import ast
import contextlib
import enum
import functools
import hashlib
import importlib
import inspect
import os
import sys
import time
from collections.abc import Callable, Iterable
from types import CodeType, FunctionType, ModuleType
from typing import Any

__all__ = [
    "ColdRestartRequiredError",
    "HotRebindTransaction",
    "ProcessStateGuard",
    "capture_parameter_layout",
    "code_semantics_equal",
    "compile_incremental_diff",
    "device_empty_cache",
    "device_synchronize",
]

SKIPPED_CLASS_ATTRS = frozenset(
    {
        "__dict__",
        "__weakref__",
        "__doc__",
        "__module__",
        "__annotations__",
        "__slots__",
        "__firstlineno__",
        "__static_attributes__",
    }
)


def device_synchronize(torch_mod: Any | None = None) -> None:
    """Synchronize active CUDA/ROCm/MACA or Huawei Ascend NPU streams when available."""
    mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if mod is None:
        return
    cuda_mod = getattr(mod, "cuda", None)
    if (
        cuda_mod is not None
        and callable(getattr(cuda_mod, "is_available", None))
        and cuda_mod.is_available()
    ):
        cuda_mod.synchronize()
    npu_mod = getattr(mod, "npu", None)
    if (
        npu_mod is not None
        and callable(getattr(npu_mod, "is_available", None))
        and npu_mod.is_available()
    ):
        npu_mod.synchronize()


def device_empty_cache(torch_mod: Any | None = None) -> None:
    """Release cached allocator blocks across CUDA/ROCm/MACA and Huawei Ascend NPU runtimes."""
    mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if mod is None:
        return
    cuda_mod = getattr(mod, "cuda", None)
    if (
        cuda_mod is not None
        and callable(getattr(cuda_mod, "is_available", None))
        and cuda_mod.is_available()
    ):
        cuda_mod.empty_cache()
    npu_mod = getattr(mod, "npu", None)
    if (
        npu_mod is not None
        and callable(getattr(npu_mod, "is_available", None))
        and npu_mod.is_available()
    ):
        npu_mod.empty_cache()


class ColdRestartRequiredError(RuntimeError):
    """Raised before mutating worker state when an edit cannot safely hot-rebind in place."""


class HotRebindTransaction:
    """Apply and optionally roll back AST-scoped code updates across loaded worker modules.

    Transaction lifecycle:
        apply(modules) --> compile_incremental_diff per module (abort before mutation on structural edits)
                       --> invalidate import caches & wrap op registries idempotently
                       --> mutate class methods / module symbols / cross-module aliases
                       --> clear sibling @triton.jit / @tilelang.jit caches & attach call_counts
                       --> [on error or rejected eval] rollback() runs restorers in LIFO order
    """

    def __init__(
        self,
        *,
        alias_package_prefixes: tuple[str, ...] = ("sglang", "vllm", "vllm_ascend"),
    ) -> None:
        """Initialize an empty transaction with call counters and a LIFO restorer stack."""
        self.alias_package_prefixes = _normalize_package_prefixes(alias_package_prefixes)
        self._effective_package_prefixes = self.alias_package_prefixes
        self.call_counts: dict[str, int] = {}
        self.rebound_symbols: list[str] = []
        self.touched_classes: list[str] = []
        self.restorers: list[Callable[[], None]] = []

    def apply(
        self,
        modules: list[dict[str, str]],
        *,
        registry_guards: list[tuple[Any, str, dict[str, Any]]] | None = None,
        extra_package_prefixes: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Compile and rebind changed definitions across `modules` atomically."""
        started = time.monotonic()
        importlib.invalidate_caches()
        env_ext_pkgs = [
            part.strip()
            for raw in (os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE", ""),)
            for part in raw.replace(":", ",").split(",")
            if part.strip()
        ]
        mod_root_pkgs = [
            str(entry["module_name"]).split(".", 1)[0]
            for entry in modules
            if entry.get("module_name")
        ]
        self._effective_package_prefixes = _normalize_package_prefixes(
            (*self.alias_package_prefixes, *extra_package_prefixes, *env_ext_pkgs, *mod_root_pkgs)
        )

        compiled_plan: list[tuple[ModuleType, CodeType]] = []
        for entry in modules:
            mod_name = str(entry["module_name"])
            new_source = str(entry["new_source"])
            original_source = entry.get("original_source")
            mod = sys.modules.get(mod_name)
            if mod is None:
                mod = importlib.import_module(mod_name)
            file_path = getattr(mod, "__file__", mod_name) or mod_name
            code_obj = (
                compile_incremental_diff(original_source, new_source, file_path)
                if original_source is not None
                else compile(new_source, file_path, "exec", dont_inherit=True)
            )
            compiled_plan.append((mod, code_obj))

        registry_restorers = install_idempotent_registries(registry_guards or [])

        try:
            for mod, code_obj in compiled_plan:
                self.rebind_module(mod, code_obj)
        except Exception:
            self.rollback()
            raise
        finally:
            for restore_reg in reversed(registry_restorers):
                restore_reg()

        return {
            "rebound_symbols": list(self.rebound_symbols),
            "touched_classes": list(self.touched_classes),
            "alias_package_prefixes": list(self._effective_package_prefixes),
            "elapsed_seconds": round(time.monotonic() - started, 4),
        }

    def rollback(self) -> None:
        """Restore every mutated class method, module symbol, alias, and JIT cache in LIFO order."""
        while self.restorers:
            restore_fn = self.restorers.pop()
            with contextlib.suppress(AttributeError, TypeError, RuntimeError):
                restore_fn()

    def reset_counts(self) -> None:
        """Zero out execution counters across all currently tracked rebound symbols."""
        for key in list(self.call_counts):
            self.call_counts[key] = 0

    def dead_symbols(self) -> list[str]:
        """Return rebound symbol tags that recorded zero calls since apply or reset_counts."""
        return [sym for sym in self.rebound_symbols if self.call_counts.get(sym, 0) == 0]

    def rebind_module(self, mod: ModuleType, code_obj: CodeType) -> None:
        """Execute `code_obj` in a shadow namespace and patch changed attributes onto `mod`."""
        mod_name = mod.__name__
        mod_short = mod_name.rsplit(".", 1)[-1]
        old_dict = dict(mod.__dict__)
        exec_ns = dict(mod.__dict__)
        exec(code_obj, exec_ns)

        for name, new_val in exec_ns.items():
            if name.startswith("__") and name.endswith("__"):
                continue
            old_val = old_dict.get(name, inspect.Parameter.empty)
            if old_val is new_val:
                continue

            if inspect.isclass(old_val) and inspect.isclass(new_val):
                if issubclass(old_val, enum.Enum):
                    continue
                self.rebind_class_methods(mod_name, mod_short, name, old_val, new_val)
                continue

            if code_semantics_equal(old_val, new_val):
                continue

            rebound_val = _rebind_callable_globals(new_val, mod.__dict__)
            sym_tag = f"{mod_short}:{name}"
            bound_val = self.wrap_with_counter(rebound_val, sym_tag)
            mod.__dict__[name] = bound_val
            self.rebound_symbols.append(sym_tag)

            if is_dsl_jit_function(new_val):
                clear_sibling_jit_caches(mod)

            needs_jit_clear = is_dsl_jit_function(old_val) or is_dsl_jit_function(new_val)

            def restore_module_symbol(
                *,
                target_mod: ModuleType = mod,
                attr_name: str = name,
                previous: Any = old_val,
                clear_jit: bool = needs_jit_clear,
            ) -> None:
                if previous is inspect.Parameter.empty:
                    target_mod.__dict__.pop(attr_name, None)
                else:
                    target_mod.__dict__[attr_name] = previous
                if clear_jit:
                    clear_sibling_jit_caches(target_mod)

            self.restorers.append(restore_module_symbol)

            if old_val is not inspect.Parameter.empty and (
                callable(old_val) or is_dsl_jit_function(old_val)
            ):
                self.rebind_module_aliases(mod, name, old_val, bound_val)

    def rebind_class_methods(
        self,
        mod_name: str,
        mod_short: str,
        cls_name: str,
        old_cls: type[Any],
        new_cls: type[Any],
    ) -> None:
        """Mutate changed methods/descriptors directly on `old_cls` so live instances update."""
        mod_globals = sys.modules[mod_name].__dict__ if mod_name in sys.modules else None
        touched = False
        for attr_name, new_attr in new_cls.__dict__.items():
            if attr_name in SKIPPED_CLASS_ATTRS:
                continue
            had_attr = attr_name in old_cls.__dict__
            prev_attr = old_cls.__dict__.get(attr_name)
            if prev_attr is new_attr or descriptor_semantics_equal(prev_attr, new_attr):
                continue

            rebound_attr = (
                _rebind_callable_globals(new_attr, mod_globals)
                if mod_globals is not None
                else new_attr
            )
            sym_tag = f"{mod_short}:{cls_name}.{attr_name}"
            wrapped = self.wrap_descriptor_or_callable(rebound_attr, sym_tag)
            setattr(old_cls, attr_name, wrapped)
            self.rebound_symbols.append(sym_tag)
            touched = True

            def restore_class_attr(
                *,
                target_cls: type[Any] = old_cls,
                key: str = attr_name,
                existed: bool = had_attr,
                previous: Any = prev_attr,
            ) -> None:
                if existed:
                    setattr(target_cls, key, previous)
                elif hasattr(target_cls, key):
                    delattr(target_cls, key)

            self.restorers.append(restore_class_attr)

        if touched:
            self.touched_classes.append(f"{mod_name}.{cls_name}")

    def rebind_module_aliases(
        self,
        origin_mod: ModuleType,
        symbol_name: str,
        old_val: Any,
        new_val: Any,
    ) -> None:
        """Update `from origin_mod import symbol_name` bindings across loaded engine and plugin modules."""
        for other_name, other_mod in list(sys.modules.items()):
            if (
                other_mod is None
                or other_mod is origin_mod
                or not _matches_package_prefixes(other_name, self._effective_package_prefixes)
            ):
                continue
            other_dict = getattr(other_mod, "__dict__", None)
            if isinstance(other_dict, dict) and other_dict.get(symbol_name) is old_val:
                other_dict[symbol_name] = new_val
                if is_dsl_jit_function(new_val):
                    clear_sibling_jit_caches(other_mod)

                def restore_alias(
                    target_dict: dict[str, Any] = other_dict,
                    target_mod: ModuleType = other_mod,
                    key: str = symbol_name,
                    previous: Any = old_val,
                ) -> None:
                    target_dict[key] = previous
                    if is_dsl_jit_function(previous):
                        clear_sibling_jit_caches(target_mod)

                self.restorers.append(restore_alias)

    def wrap_descriptor_or_callable(self, obj: Any, sym_tag: str) -> Any:
        """Preserve `@staticmethod` and `@classmethod` descriptors when attaching call counters."""
        if isinstance(obj, staticmethod):
            return staticmethod(self.wrap_with_counter(obj.__func__, sym_tag))
        if isinstance(obj, classmethod):
            return classmethod(self.wrap_with_counter(obj.__func__, sym_tag))
        return self.wrap_with_counter(obj, sym_tag)

    def wrap_with_counter(self, fn: Any, sym_tag: str) -> Any:
        """Wrap a pure Python function with an invocation counter (`call_counts[sym_tag]`)."""
        if not inspect.isfunction(fn):
            return fn
        self.call_counts[sym_tag] = 0
        counts = self.call_counts

        @functools.wraps(fn)
        def counted(*args: Any, **kwargs: Any) -> Any:
            counts[sym_tag] = counts.get(sym_tag, 0) + 1
            return fn(*args, **kwargs)

        return counted


def compile_incremental_diff(original_source: str, new_source: str, filename: str) -> CodeType:
    """Compile only changed top-level definitions without re-running unchanged module setup."""
    before = ast.parse(original_source, filename=filename)
    after = ast.parse(new_source, filename=filename)

    old_nodes = {
        top_level_node_identity(node): (node, ast.dump(node, include_attributes=False))
        for node in before.body
    }
    new_identities = {top_level_node_identity(node) for node in after.body}

    for key, (orig_node, _) in old_nodes.items():
        if key not in new_identities and not is_benign_header_stmt(orig_node):
            raise ColdRestartRequiredError(
                f"Top-level symbol deletion in {filename} requires a worker restart."
            )

    changed_body: list[ast.stmt] = []
    for node in after.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            changed_body.append(node)
            continue
        prev = old_nodes.get(top_level_node_identity(node))
        if prev is not None and prev[1] == ast.dump(node, include_attributes=False):
            continue
        if not (
            isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Import,
                    ast.ImportFrom,
                    ast.Assign,
                    ast.AnnAssign,
                ),
            )
            or is_benign_header_stmt(node)
        ):
            raise ColdRestartRequiredError(
                f"Modified top-level imperative statement in {filename} requires a worker restart."
            )
        changed_body.append(node)

    diff_module = ast.Module(body=changed_body, type_ignores=[])
    ast.fix_missing_locations(diff_module)
    return compile(diff_module, filename, "exec", dont_inherit=True)


def top_level_node_identity(node: ast.stmt) -> tuple[Any, ...]:
    """Return a structural identity key matching definitions and assignments across edits."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return ("def", node.name)
    if isinstance(node, ast.Assign):
        return (
            "assign",
            tuple(ast.dump(target, include_attributes=False) for target in node.targets),
        )
    if isinstance(node, ast.AnnAssign):
        return ("assign", (ast.dump(node.target, include_attributes=False),))
    return ("stmt", ast.dump(node, include_attributes=False))


def is_benign_header_stmt(node: ast.stmt) -> bool:
    """Return True for imports, docstrings, `pass`, and simple import-fallback `try`/`if` blocks."""
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return True
    if isinstance(node, ast.Try):
        nested = (
            list(node.body)
            + [stmt for handler in node.handlers for stmt in handler.body]
            + list(node.orelse)
            + list(node.finalbody)
        )
        return all(
            isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.Pass))
            for stmt in nested
        )
    if isinstance(node, ast.If):
        nested = list(node.body) + list(node.orelse)
        return all(
            isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.Pass))
            for stmt in nested
        )
    return False


def descriptor_semantics_equal(attr_a: Any, attr_b: Any) -> bool:
    """Compare methods, staticmethods, and classmethods ignoring shifted line numbers."""
    if isinstance(attr_a, staticmethod) and isinstance(attr_b, staticmethod):
        return code_semantics_equal(attr_a.__func__, attr_b.__func__)
    if isinstance(attr_a, classmethod) and isinstance(attr_b, classmethod):
        return code_semantics_equal(attr_a.__func__, attr_b.__func__)
    return code_semantics_equal(attr_a, attr_b)


def code_semantics_equal(fn_a: Any, fn_b: Any) -> bool:
    """Return True if two Python functions compile to identical bytecode and defaults."""
    try:
        unwrapped_a = inspect.unwrap(fn_a)
        unwrapped_b = inspect.unwrap(fn_b)
    except ValueError:
        unwrapped_a, unwrapped_b = fn_a, fn_b
    if not (inspect.isfunction(unwrapped_a) and inspect.isfunction(unwrapped_b)):
        return False
    return (
        bytecode_signature(unwrapped_a.__code__) == bytecode_signature(unwrapped_b.__code__)
        and unwrapped_a.__defaults__ == unwrapped_b.__defaults__
        and unwrapped_a.__kwdefaults__ == unwrapped_b.__kwdefaults__
    )


def bytecode_signature(code_obj: CodeType) -> tuple[Any, ...]:
    """Build a line-number-invariant signature over `CodeType` instructions and nested constants."""

    def normalize_const(value: Any) -> Any:
        if isinstance(value, CodeType):
            return bytecode_signature(value)
        if isinstance(value, tuple):
            return tuple(normalize_const(item) for item in value)
        return value

    return (
        code_obj.co_code,
        code_obj.co_names,
        code_obj.co_varnames,
        code_obj.co_freevars,
        code_obj.co_cellvars,
        code_obj.co_argcount,
        code_obj.co_posonlyargcount,
        code_obj.co_kwonlyargcount,
        code_obj.co_flags,
        tuple(normalize_const(const) for const in code_obj.co_consts),
    )


def is_dsl_jit_function(obj: Any) -> bool:
    """Duck-type check for `@triton.jit` or `@tilelang.jit` objects without importing DSLs."""
    return (hasattr(obj, "cache") and hasattr(obj, "run")) or hasattr(obj, "_kernel_cache")


def clear_sibling_jit_caches(mod: ModuleType) -> None:
    """Clear `.cache`, `.device_caches`, and `._kernel_cache` across DSL JIT functions in `mod`."""
    for val in list(mod.__dict__.values()):
        if not is_dsl_jit_function(val):
            continue
        for attr_name in ("cache", "device_caches", "_kernel_cache"):
            cache_dict = getattr(val, attr_name, None)
            if isinstance(cache_dict, dict):
                cache_dict.clear()


def install_idempotent_registries(
    guards: list[tuple[Any, str, dict[str, Any]]],
) -> list[Callable[[], None]]:
    """Temporarily turn duplicate-name decorator registrations into no-ops during hot `exec`."""
    restorers: list[Callable[[], None]] = []
    for owner_cls, register_attr, registry_dict in guards:
        raw_descriptor = owner_cls.__dict__.get(register_attr)
        if raw_descriptor is None:
            continue
        original_bound = getattr(owner_cls, register_attr)

        def idempotent_register(
            name: str,
            orig: Any = original_bound,
            reg: dict[str, Any] = registry_dict,
        ) -> Any:
            if name in reg:
                return lambda subcls: subcls
            return orig(name)

        setattr(owner_cls, register_attr, staticmethod(idempotent_register))
        restorers.append(
            lambda cls=owner_cls, attr=register_attr, desc=raw_descriptor: setattr(cls, attr, desc)
        )
    return restorers


def _normalize_package_prefixes(prefixes: Iterable[str]) -> tuple[str, ...]:
    """Deduplicate non-empty package prefixes while stripping trailing dots."""
    seen: dict[str, None] = {}
    for raw in prefixes:
        cleaned = str(raw).strip().strip(".")
        if cleaned:
            seen.setdefault(cleaned, None)
    return tuple(seen)


def _rebind_callable_globals(obj: Any, target_globals: dict[str, Any]) -> Any:
    """Bind compiled functions, descriptors, or `@triton.jit` wrappers to live `mod.__dict__`."""
    if inspect.isfunction(obj):
        if obj.__globals__ is target_globals:
            return obj
        rebound = FunctionType(
            obj.__code__,
            target_globals,
            name=obj.__name__,
            argdefs=obj.__defaults__,
            closure=obj.__closure__,
        )
        rebound.__kwdefaults__ = obj.__kwdefaults__
        rebound.__annotations__ = dict(getattr(obj, "__annotations__", {}))
        rebound.__doc__ = obj.__doc__
        rebound.__qualname__ = obj.__qualname__
        rebound.__module__ = obj.__module__
        rebound.__dict__.update(obj.__dict__)
        return rebound
    if isinstance(obj, staticmethod):
        return staticmethod(_rebind_callable_globals(obj.__func__, target_globals))
    if isinstance(obj, classmethod):
        return classmethod(_rebind_callable_globals(obj.__func__, target_globals))
    if isinstance(obj, property):
        return property(
            _rebind_callable_globals(obj.fget, target_globals) if obj.fget else None,
            _rebind_callable_globals(obj.fset, target_globals) if obj.fset else None,
            _rebind_callable_globals(obj.fdel, target_globals) if obj.fdel else None,
            obj.__doc__,
        )
    if is_dsl_jit_function(obj) and inspect.isfunction(getattr(obj, "fn", None)):
        obj.fn = _rebind_callable_globals(obj.fn, target_globals)
    return obj


def _matches_package_prefixes(module_name: str, prefixes: tuple[str, ...]) -> bool:
    """Return True if `module_name` belongs to any package in `prefixes`."""
    return any(module_name == pkg or module_name.startswith(f"{pkg}.") for pkg in prefixes)


def capture_parameter_layout(
    model: Any,
) -> tuple[tuple[str, int, tuple[int, ...], tuple[int, ...], str], ...]:
    """Snapshot `(name, data_ptr, shape, stride, dtype)` across `model.named_parameters()`."""
    if model is None or not hasattr(model, "named_parameters"):
        return ()
    return tuple(
        (
            str(name),
            int(param.data_ptr()),
            tuple(int(dim) for dim in param.shape),
            tuple(int(st) for st in param.stride()),
            str(param.dtype),
        )
        for name, param in model.named_parameters()
    )


class ProcessStateGuard:
    """Guard resident worker `torch` precision/stream flags, `sys.path`, and model parameter layout."""

    def __init__(self, torch_module: Any | None = None) -> None:
        self._torch_override = torch_module
        self._reference_state: dict[str, Any] | None = None
        self._reference_layout: (
            tuple[tuple[str, int, tuple[int, ...], tuple[int, ...], str], ...] | None
        ) = None
        self.tainted_reason: str | None = None

    def _torch(self) -> Any | None:
        if self._torch_override is not None:
            return self._torch_override
        return sys.modules.get("torch")

    def snapshot_process_state(self) -> dict[str, Any]:
        """Fingerprint global `torch` precision/determinism/stream flags, `sys.path`, and env keys."""
        torch_mod = self._torch()
        flags: dict[str, Any] = {}
        if torch_mod is not None:
            backends = getattr(torch_mod, "backends", None)
            cuda_be = getattr(backends, "cuda", None)
            matmul_be = getattr(cuda_be, "matmul", None)
            cudnn_be = getattr(backends, "cudnn", None)
            cuda_mod = getattr(torch_mod, "cuda", None)
            npu_mod = getattr(torch_mod, "npu", None)

            _read_flag(flags, "default_dtype", lambda: str(torch_mod.get_default_dtype()))
            _read_flag(flags, "matmul_precision", torch_mod.get_float32_matmul_precision)
            _read_flag(flags, "tf32_matmul", lambda: bool(matmul_be.allow_tf32))
            _read_flag(
                flags,
                "fp16_reduced_precision_reduction",
                lambda: bool(matmul_be.allow_fp16_reduced_precision_reduction),
            )
            _read_flag(
                flags,
                "bf16_reduced_precision_reduction",
                lambda: bool(matmul_be.allow_bf16_reduced_precision_reduction),
            )
            _read_flag(flags, "tf32_cudnn", lambda: bool(cudnn_be.allow_tf32))
            _read_flag(flags, "cudnn_deterministic", lambda: bool(cudnn_be.deterministic))
            _read_flag(flags, "cudnn_benchmark", lambda: bool(cudnn_be.benchmark))
            _read_flag(
                flags,
                "deterministic_algorithms",
                lambda: bool(torch_mod.are_deterministic_algorithms_enabled()),
            )
            _read_flag(flags, "grad_enabled", lambda: bool(torch_mod.is_grad_enabled()))
            _read_flag(flags, "inference_mode", lambda: bool(torch_mod.is_inference_mode_enabled()))
            _read_flag(
                flags,
                "current_stream",
                lambda: (
                    int(cuda_mod.current_stream().cuda_stream)
                    if cuda_mod is not None and cuda_mod.is_available()
                    else None
                ),
            )
            _read_flag(
                flags,
                "current_npu_stream",
                lambda: (
                    int(npu_mod.current_stream().npu_stream)
                    if npu_mod is not None
                    and callable(getattr(npu_mod, "is_available", None))
                    and npu_mod.is_available()
                    else None
                ),
            )
        return {
            "flags": flags,
            "env": {
                key: hashlib.sha256(val.encode("utf-8", errors="replace")).hexdigest()[:12]
                for key, val in os.environ.items()
            },
            "path": hashlib.sha256(
                "\0".join(sys.path).encode("utf-8", errors="replace")
            ).hexdigest()[:12],
        }

    def ensure_reference(self, model: Any = None) -> None:
        """Capture baseline process flags and model parameter layout once before hot mutations."""
        if self._reference_state is None:
            self._reference_state = self.snapshot_process_state()
        if self._reference_layout is None and model is not None:
            self._reference_layout = capture_parameter_layout(model)

    def state_drift(self) -> dict[str, list[str]]:
        """Compare current process flags, `sys.path`, and env digests against baseline reference."""
        if self._reference_state is None:
            return {"flags": [], "path": [], "env": []}
        before = self._reference_state
        after = self.snapshot_process_state()
        moved: dict[str, list[str]] = {"flags": [], "path": [], "env": []}
        for key in sorted(set(before["flags"]) | set(after["flags"])):
            was, now = before["flags"].get(key), after["flags"].get(key)
            if was != now:
                moved["flags"].append(f"{key}: {was!r} -> {now!r}")
        if before["path"] != after["path"]:
            moved["path"].append("sys.path modified")
        for key in sorted(set(before["env"]) | set(after["env"])):
            was, now = before["env"].get(key), after["env"].get(key)
            if was != now:
                kind = "added" if was is None else ("removed" if now is None else "changed")
                moved["env"].append(f"{key} ({kind})")
        return moved

    def verify_parameter_layout(self, model: Any) -> None:
        """Raise `ColdRestartRequiredError` if `model.named_parameters()` pointers or shapes changed."""
        if model is None or self._reference_layout is None:
            return
        current = capture_parameter_layout(model)
        if current == self._reference_layout:
            return
        detail = f"parameter count {len(self._reference_layout)} -> {len(current)}"
        for exp, got in zip(self._reference_layout, current, strict=False):
            if exp != got:
                detail = f"parameter {exp[0]!r} changed from {exp[1:]} to {got[1:]}"
                break
        raise ColdRestartRequiredError(
            f"Candidate mutated resident model parameter layout ({detail}); cold restart required."
        )

    def verify_process_state(self) -> None:
        """Raise `ColdRestartRequiredError` if global `torch` flags, stream, or `sys.path` drifted."""
        moved = self.state_drift()
        fatal = moved["flags"] + moved["path"]
        if fatal:
            raise ColdRestartRequiredError(
                "Resident worker process state drifted after hot transaction ("
                + "; ".join(fatal)
                + "); cold restart required."
            )


def _read_flag(target: dict[str, Any], name: str, getter: Callable[[], Any]) -> None:
    """Read one process-state getter safely across CUDA, MACA, ROCm, Ascend NPU, and CPU builds."""
    try:
        target[name] = getter()
    except Exception as exc:
        target[name] = f"unavailable:{type(exc).__name__}"
