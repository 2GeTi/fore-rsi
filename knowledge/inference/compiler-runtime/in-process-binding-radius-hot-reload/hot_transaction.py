# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Binding-radius hot-rebind engine, multi-graph recapture, and mutable-cache rollback guards.

Transaction flow:
    candidate patch --> should_use_hot_reload crossover check
                    --> apply_hot_transaction (instance-scoped hook rebind + copy_in recapture)
                    --> verify pointer layout, call_counts > 0, & cache arity conservation
                        (LIFO rollback including mutable cache snapshots on violation)
"""

from __future__ import annotations

import ast
import ctypes
import dis
import hashlib
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

__all__ = [
    "CapturedDeviceGraph",
    "ColdRestartRequiredError",
    "CustomAllReduceTable",
    "ExtensionCacheDecision",
    "HotTransactionReport",
    "ResidentSpeculativeWorker",
    "TransactionRung",
    "apply_hot_transaction",
    "resolve_content_hashed_extension_cache",
    "should_use_hot_reload",
    "verify_mutable_cache_arity_safety",
]

TransactionRung = Literal["r0_noop", "r1_live_policy", "r3_multi_graph_recapture"]
KernelHook = Callable[["ResidentSpeculativeWorker", np.ndarray, np.ndarray], None]


class ColdRestartRequiredError(RuntimeError):
    """Raised when an edit shifts By-Address pointers or targets an unexecuted/FX-inlined path."""


@dataclass(frozen=True, slots=True)
class HotTransactionReport:
    """Immutable outcome of an in-process hot-rebind and graph-recapture transaction."""

    rung: TransactionRung
    updated_policies: tuple[str, ...]
    rebound_symbols: tuple[str, ...]
    call_counts: tuple[tuple[str, int], ...]

    def count_for(self, symbol_name: str) -> int:
        """Return recorded capture invocation count for `symbol_name`."""
        for name, count in self.call_counts:
            if name == symbol_name:
                return count
        raise KeyError(symbol_name)


@dataclass(frozen=True, slots=True)
class ExtensionCacheDecision:
    """Outcome of `.cuh.sha256` content-hashed prebuilt extension cache validation."""

    cache_hit: bool
    header_sha256: str
    estimated_load_ms: float


def resolve_content_hashed_extension_cache(
    header_source: bytes,
    *,
    prebuilt_so_exists: bool,
    recorded_sha256: str | None,
    header_mtime_newer_than_so: bool = False,
    use_content_hash: bool = True,
) -> ExtensionCacheDecision:
    """Validate prebuilt `.so` currency via `.cuh.sha256` digest rather than fragile `st_mtime`."""
    digest = hashlib.sha256(header_source).hexdigest()
    if not prebuilt_so_exists:
        return ExtensionCacheDecision(False, digest, 228_000.0)
    if use_content_hash:
        hit = recorded_sha256 is not None and recorded_sha256.strip() == digest
    else:
        hit = not header_mtime_newer_than_so
    return ExtensionCacheDecision(hit, digest, 2.65 if hit else 228_000.0)


def should_use_hot_reload(
    *,
    cold_boot_seconds: float,
    hot_swap_seconds: float,
    expected_trials: int,
    escalation_probability: float = 0.05,
    hook_setup_seconds: float = 0.5,
) -> bool:
    """Decide whether amortized hot-rebinding saves wall time over clean cached restarts."""
    if expected_trials <= 0:
        return False
    effective_boot_cost = (1.0 - escalation_probability) * cold_boot_seconds
    amortized_swap_cost = (
        hot_swap_seconds + (cold_boot_seconds + hook_setup_seconds) / expected_trials
    )
    return effective_boot_cost > amortized_swap_cost


def verify_mutable_cache_arity_safety(
    *,
    snapshot_cache_on_swap: bool,
) -> bool:
    """Simulate why mutating module-level cache tuple arity breaks function-only LIFO rollback."""
    module_cache: dict[str, tuple[int, ...]] = {"sync_buf": (4, 8)}

    def baseline_caller() -> int:
        rows, cols = module_cache["sync_buf"]
        return rows * cols

    saved_fn = baseline_caller
    saved_cache = dict(module_cache) if snapshot_cache_on_swap else None

    # Candidate patch mutates global cache tuple arity from 2-tuple to 3-tuple, then aborts:
    module_cache["sync_buf"] = (4, 8, 16)
    active_fn = saved_fn
    if saved_cache is not None:
        module_cache.clear()
        module_cache.update(saved_cache)

    try:
        return active_fn() == 32
    except ValueError:
        return False


def apply_hot_transaction(
    worker: ResidentSpeculativeWorker,
    *,
    policy_updates: dict[str, int] | None = None,
    candidate_source: str = "",
    recapture_speculative: bool = True,
) -> HotTransactionReport:
    """Apply an isolated hot update to `worker` and roll back atomically on invariant failure."""
    undo_stack: list[Callable[[], None]] = []
    updated_policies: list[str] = []
    for attr_name, new_value in (policy_updates or {}).items():
        if attr_name != "chunked_prefill_size":
            raise ValueError(f"Unsupported live policy attribute {attr_name!r}.")
        previous_value = worker.chunked_prefill_size
        worker.chunked_prefill_size = new_value
        undo_stack.append(lambda prev=previous_value: setattr(worker, "chunked_prefill_size", prev))
        updated_policies.append(attr_name)

    rebound_symbols: list[str] = []
    call_counts: dict[str, int] = {}
    if candidate_source.strip():
        namespace: dict[str, object] = {"np": np}
        exec(compile(ast.parse(candidate_source), "<candidate_patch>", "exec"), namespace)
        for symbol_name in ("target_decode_forward", "speculative_verify_forward"):
            candidate_obj = namespace.get(symbol_name)
            if not isinstance(candidate_obj, types.FunctionType):
                continue
            existing_fn = worker.active_hook_function(symbol_name)
            if _normalized_bytecode_signature(existing_fn.__code__) == (
                _normalized_bytecode_signature(candidate_obj.__code__)
            ):
                continue
            call_counts[symbol_name] = 0
            counted_fn = _wrap_with_call_counter(candidate_obj, symbol_name, call_counts)
            worker.bind_instance_hook(symbol_name, counted_fn, raw_source_fn=candidate_obj)
            undo_stack.append(
                lambda sym=symbol_name, fn=existing_fn: worker.bind_instance_hook(
                    sym, fn, raw_source_fn=fn
                )
            )
            rebound_symbols.append(symbol_name)

    if not rebound_symbols:
        rung: TransactionRung = "r1_live_policy" if updated_policies else "r0_noop"
        return HotTransactionReport(
            rung=rung,
            updated_policies=tuple(updated_policies),
            rebound_symbols=(),
            call_counts=(),
        )

    saved_weight_scale = worker.weight_scale
    saved_cache = dict(worker.shared_tuple_cache)
    undo_stack.append(lambda scale=saved_weight_scale: setattr(worker, "weight_scale", scale))
    undo_stack.append(lambda snap=saved_cache: _restore_dict(worker.shared_tuple_cache, snap))

    try:
        worker.recapture_device_graphs(
            include_speculative=recapture_speculative,
            use_copy_in=True,
        )
        if not worker.matches_reference_layout():
            raise ColdRestartRequiredError("By-Address parameter or static slab pointer drifted.")
        dead_symbols = [sym for sym, count in call_counts.items() if count == 0]
        if dead_symbols:
            raise ColdRestartRequiredError(
                f"Rebound symbols never ran during capture: {dead_symbols}"
            )
    except Exception:
        for undo in reversed(undo_stack):
            undo()
        worker.recapture_device_graphs(include_speculative=True, use_copy_in=True)
        raise

    return HotTransactionReport(
        rung="r3_multi_graph_recapture",
        updated_policies=tuple(updated_policies),
        rebound_symbols=tuple(rebound_symbols),
        call_counts=tuple(sorted(call_counts.items())),
    )


def _restore_dict(target: dict[str, tuple[int, ...]], snapshot: dict[str, tuple[int, ...]]) -> None:
    target.clear()
    target.update(snapshot)


@dataclass(slots=True)
class CustomAllReduceTable:
    """Models Custom AllReduce fixed-size IPC rank-data slots versus `copy_in` capture."""

    max_ipc_rows: int = 32
    used_ipc_rows: int = 0
    enable_register_for_capturing: bool = True

    def record_captured_collective(self) -> str:
        """Consume an IPC registration row when enabled, or reuse static buffer under `copy_in`."""
        if self.enable_register_for_capturing:
            if self.used_ipc_rows >= self.max_ipc_rows:
                raise RuntimeError("Rank data buffer is overflowed")
            self.used_ipc_rows += 1
            return "registered"
        return "copy_in"


@dataclass(frozen=True, slots=True)
class CapturedDeviceGraph:
    """Static device graph bound to fixed virtual memory addresses and frozen kernel closures."""

    runner_name: str
    input_address: int
    output_address: int
    vector_width: int
    frozen_callable: Callable[[np.ndarray, np.ndarray], None]

    def replay(self) -> None:
        """Replay frozen kernel closure directly against captured raw virtual buffer addresses."""
        input_view = np.ctypeslib.as_array(
            (ctypes.c_float * self.vector_width).from_address(self.input_address)
        )
        output_view = np.ctypeslib.as_array(
            (ctypes.c_float * self.vector_width).from_address(self.output_address)
        )
        self.frozen_callable(input_view, output_view)


def _default_target_decode(
    self: ResidentSpeculativeWorker,
    inputs: np.ndarray,
    outputs: np.ndarray,
) -> None:
    _r, _c = self.shared_tuple_cache["meta"]
    outputs[:] = inputs * self.weight_scale[: len(inputs)]


def _default_speculative_verify(
    self: ResidentSpeculativeWorker,
    inputs: np.ndarray,
    outputs: np.ndarray,
) -> None:
    outputs[:] = outputs + 0.0


@dataclass(slots=True)
class ResidentSpeculativeWorker:
    """Worker isolating By-Address buffers, live scheduler knobs, and instance-bound graph hooks."""

    chunked_prefill_size: int = 4096
    active_width: int = 4
    custom_allreduce: CustomAllReduceTable = field(default_factory=CustomAllReduceTable)
    target_graph: CapturedDeviceGraph | None = None
    draft_graph: CapturedDeviceGraph | None = None
    recapture_count: int = 0
    weight_scale: np.ndarray = field(
        default_factory=lambda: np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    )
    shared_tuple_cache: dict[str, tuple[int, ...]] = field(
        default_factory=lambda: {"meta": (4, 128)}
    )
    _input_slab: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.float32))
    _output_slab: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.float32))
    _input_buffer: np.ndarray = field(init=False)
    _output_buffer: np.ndarray = field(init=False)
    _reference_layout: tuple[tuple[int, tuple[int, ...], str], ...] = field(init=False)
    _target_hook: KernelHook = field(default=_default_target_decode, repr=False)
    _speculative_hook: KernelHook = field(default=_default_speculative_verify, repr=False)
    _target_raw_fn: types.FunctionType = field(default=_default_target_decode, repr=False)
    _speculative_raw_fn: types.FunctionType = field(default=_default_speculative_verify, repr=False)

    def __post_init__(self) -> None:
        self._input_buffer = self._input_slab[: self.active_width]
        self._output_buffer = self._output_slab[: self.active_width]
        self._reference_layout = self.snapshot_buffer_layout()
        self.recapture_device_graphs(include_speculative=True, use_copy_in=False)

    def snapshot_buffer_layout(self) -> tuple[tuple[int, tuple[int, ...], str], ...]:
        """Return `(data_ptr, shape, dtype)` across all By-Address slabs and weights."""
        return tuple(
            (int(tensor.ctypes.data), tensor.shape, str(tensor.dtype))
            for tensor in (self._input_slab, self._output_slab, self.weight_scale)
        )

    def matches_reference_layout(self) -> bool:
        """Return `True` when zero By-Address buffer pointers or shapes have shifted since boot."""
        return self.snapshot_buffer_layout() == self._reference_layout

    def active_hook_function(self, symbol_name: str) -> types.FunctionType:
        """Return underlying unweighted Python function for bytecode comparison."""
        if symbol_name == "target_decode_forward":
            return self._target_raw_fn
        if symbol_name == "speculative_verify_forward":
            return self._speculative_raw_fn
        raise KeyError(symbol_name)

    def bind_instance_hook(
        self,
        symbol_name: str,
        hook: KernelHook,
        *,
        raw_source_fn: types.FunctionType,
    ) -> None:
        """Rebind `symbol_name` on this worker instance alone without mutating peer workers."""
        if symbol_name == "target_decode_forward":
            self._target_hook = hook
            self._target_raw_fn = raw_source_fn
            return
        if symbol_name == "speculative_verify_forward":
            self._speculative_hook = hook
            self._speculative_raw_fn = raw_source_fn
            return
        raise KeyError(symbol_name)

    def recapture_device_graphs(self, *, include_speculative: bool, use_copy_in: bool) -> None:
        """Destroy invalidated runners and recapture device graphs against fixed slab pointers."""
        previous_flag = self.custom_allreduce.enable_register_for_capturing
        if use_copy_in:
            self.custom_allreduce.enable_register_for_capturing = False
        try:
            self.target_graph = None
            if include_speculative:
                self.draft_graph = None

            target_hook = self._target_hook
            target_hook(self, self._input_buffer, self._output_buffer)
            self.custom_allreduce.record_captured_collective()
            self.target_graph = CapturedDeviceGraph(
                runner_name="target.decode_cuda_graph_runner",
                input_address=int(self._input_buffer.ctypes.data),
                output_address=int(self._output_buffer.ctypes.data),
                vector_width=self.active_width,
                frozen_callable=lambda x, o, fn=target_hook: fn(self, x, o),
            )
            if include_speculative:
                draft_hook = self._speculative_hook
                draft_hook(self, self._input_buffer, self._output_buffer)
                self.custom_allreduce.record_captured_collective()
                self.draft_graph = CapturedDeviceGraph(
                    runner_name="draft._aux_graph_runner",
                    input_address=int(self._input_buffer.ctypes.data),
                    output_address=int(self._output_buffer.ctypes.data),
                    vector_width=self.active_width,
                    frozen_callable=lambda x, o, fn=draft_hook: fn(self, x, o),
                )
            self.recapture_count += 1
        finally:
            self.custom_allreduce.enable_register_for_capturing = previous_flag

    def execute_step(self, token_values: list[float]) -> np.ndarray:
        """Copy `token_values` into persistent input buffer and replay target + draft graphs."""
        self._input_buffer[:] = np.asarray(token_values, dtype=np.float32)
        if self.target_graph is None or self.draft_graph is None:
            raise RuntimeError("Device graphs must be captured before execute_step.")
        self.target_graph.replay()
        self.draft_graph.replay()
        return self._output_buffer.copy()


def _normalized_bytecode_signature(code_obj: types.CodeType) -> tuple[object, ...]:
    """Build a line-number- and comment-invariant bytecode key to suppress false recaptures."""
    instructions = tuple(
        (
            inst.opname,
            _normalized_bytecode_signature(inst.argval)
            if isinstance(inst.argval, types.CodeType)
            else inst.argval,
        )
        for inst in dis.get_instructions(code_obj)
        if inst.opname not in ("RESUME", "NOP")
    )
    return (
        code_obj.co_argcount,
        code_obj.co_kwonlyargcount,
        code_obj.co_varnames,
        instructions,
    )


def _wrap_with_call_counter(
    fn: types.FunctionType,
    symbol_name: str,
    call_counts: dict[str, int],
) -> KernelHook:
    def _counted_hook(
        worker: ResidentSpeculativeWorker,
        inputs: np.ndarray,
        outputs: np.ndarray,
    ) -> None:
        call_counts[symbol_name] += 1
        fn(worker, inputs, outputs)

    return _counted_hook
