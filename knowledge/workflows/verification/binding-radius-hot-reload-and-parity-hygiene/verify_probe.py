# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
"""Falsification probe for binding-radius hot-reload routing and evaluation hygiene."""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass, replace
from typing import Literal

__all__ = [
    "COLD_ONLY_EXTENSIONS",
    "DETERMINISTIC_CODE_DEFECTS",
    "ExecutionMode",
    "WarmEvalEvidence",
    "audit_warm_evaluation_hygiene",
    "classify_binding_radius",
    "run_falsification_probe",
    "should_fallback_to_cold_start",
]

ExecutionMode = Literal["warm_reuse", "hot_reload", "cold_start"]
COLD_ONLY_EXTENSIONS: frozenset[str] = frozenset({".cu", ".cuh", ".cpp", ".cc", ".so", ".rs"})
DETERMINISTIC_CODE_DEFECTS: tuple[str, ...] = (
    "SyntaxError:",
    "IndentationError:",
    "ImportError:",
    "ModuleNotFoundError:",
    "NameError:",
    "AttributeError:",
    "TypeError:",
    "OutOfMemoryError:",
)


@dataclass(frozen=True, slots=True)
class WarmEvalEvidence:
    """Primary runtime receipts collected around one warm or hot-reloaded benchmark run."""

    changed_paths: frozenset[str]
    touched_init_or_daemon: bool
    cli_args_match: bool
    state_drift_items: tuple[str, ...]
    counters_unwrapped: bool
    dead_symbols: tuple[str, ...]
    flushed_endpoints: frozenset[str]
    required_endpoints: frozenset[str]
    flush_kl_ok: bool
    cached_state_kl_ok: bool
    completed_requests: int
    expected_requests: int
    truncated_outputs: int
    cumulative_diff_audited: bool


def classify_binding_radius(
    *,
    changed_paths: Set[str],
    touched_init_or_daemon: bool,
    cli_args_match: bool,
) -> ExecutionMode:
    """Route candidate diff into warm_reuse, hot_reload, or cold_start off-hardware."""
    if not cli_args_match or touched_init_or_daemon:
        return "cold_start"
    if not changed_paths:
        return "warm_reuse"
    for path in changed_paths:
        if any(path.endswith(ext) for ext in COLD_ONLY_EXTENSIONS):
            return "cold_start"
    return "hot_reload"


def should_fallback_to_cold_start(hot_apply_error: str) -> bool:
    """Reject cold-start fallback when `hot_apply_error` is a deterministic candidate bug."""
    stripped = hot_apply_error.strip()
    if not stripped:
        return False
    if any(stripped.startswith(prefix) for prefix in DETERMINISTIC_CODE_DEFECTS):
        return False
    return "out of memory" not in stripped.lower()


def audit_warm_evaluation_hygiene(evidence: WarmEvalEvidence) -> tuple[bool, tuple[str, ...]]:
    """Return `(is_valid, violations)` across state, flush, parity, and conservation gates."""
    violations: list[str] = []
    mode = classify_binding_radius(
        changed_paths=evidence.changed_paths,
        touched_init_or_daemon=evidence.touched_init_or_daemon,
        cli_args_match=evidence.cli_args_match,
    )
    if mode == "cold_start":
        violations.append("binding_radius_requires_cold_start")
    if evidence.state_drift_items:
        violations.append("resident_process_state_drift")
    if not evidence.counters_unwrapped:
        violations.append("instrumentation_wrappers_still_attached")
    if evidence.dead_symbols:
        violations.append("unexecuted_rebound_symbols")
    if not evidence.required_endpoints.issubset(evidence.flushed_endpoints):
        violations.append("missing_endpoint_flush_receipt")
    if not (evidence.flush_kl_ok and evidence.cached_state_kl_ok):
        violations.append("dual_state_numerical_parity_failed")
    if (
        evidence.completed_requests != evidence.expected_requests
        or evidence.truncated_outputs > 0
    ):
        violations.append("workload_conservation_violated")
    if not evidence.cumulative_diff_audited:
        violations.append("missing_cumulative_baseline_diff_audit")
    return (len(violations) == 0, tuple(violations))


def run_falsification_probe() -> None:
    """Verify forward invariants and six concrete warm-hygiene counterexamples."""
    # Forward invariant 1: exact binding-radius classification.
    assert (
        classify_binding_radius(
            changed_paths=frozenset(),
            touched_init_or_daemon=False,
            cli_args_match=True,
        )
        == "warm_reuse"
    )
    assert (
        classify_binding_radius(
            changed_paths=frozenset({"src/runtime/kernel.py", "src/runtime/scheduler.py"}),
            touched_init_or_daemon=False,
            cli_args_match=True,
        )
        == "hot_reload"
    )
    assert (
        classify_binding_radius(
            changed_paths=frozenset({"src/ext/custom_ops.cuh"}),
            touched_init_or_daemon=False,
            cli_args_match=True,
        )
        == "cold_start"
    )
    assert (
        classify_binding_radius(
            changed_paths=frozenset({"src/runtime/daemon.py"}),
            touched_init_or_daemon=True,
            cli_args_match=True,
        )
        == "cold_start"
    )

    # Forward invariant 2: deterministic code defects never tear down resident server.
    assert not should_fallback_to_cold_start("NameError: name '_is_maca' is not defined")
    assert not should_fallback_to_cold_start("torch.OutOfMemoryError: CUDA out of memory")
    assert should_fallback_to_cold_start("RuntimeError: rank barrier timeout after 30s")

    # Forward invariant 3: clean hot-reload run passes every hygiene check.
    clean = WarmEvalEvidence(
        changed_paths=frozenset({"src/runtime/attention.py"}),
        touched_init_or_daemon=False,
        cli_args_match=True,
        state_drift_items=(),
        counters_unwrapped=True,
        dead_symbols=(),
        flushed_endpoints=frozenset({"prefill", "decode", "router"}),
        required_endpoints=frozenset({"prefill", "decode", "router"}),
        flush_kl_ok=True,
        cached_state_kl_ok=True,
        completed_requests=1792,
        expected_requests=1792,
        truncated_outputs=0,
        cumulative_diff_audited=True,
    )
    assert audit_warm_evaluation_hygiene(clean) == (True, ())

    # Counterexamples: each single hygiene defect must fail deterministically.
    cases = [
        (replace(clean, state_drift_items=("tf32_matmul: False -> True",)), "resident_process_state_drift"),
        (replace(clean, counters_unwrapped=False), "instrumentation_wrappers_still_attached"),
        (replace(clean, dead_symbols=("attention:fast_path",)), "unexecuted_rebound_symbols"),
        (replace(clean, flushed_endpoints=frozenset({"prefill", "router"})), "missing_endpoint_flush_receipt"),
        (replace(clean, flush_kl_ok=True, cached_state_kl_ok=False), "dual_state_numerical_parity_failed"),
        (replace(clean, truncated_outputs=3), "workload_conservation_violated"),
        (replace(clean, cumulative_diff_audited=False), "missing_cumulative_baseline_diff_audit"),
    ]
    for broken, expected_tag in cases:
        ok, reasons = audit_warm_evaluation_hygiene(broken)
        assert not ok and expected_tag in reasons, f"Expected {expected_tag}, got {(ok, reasons)}"


if __name__ == "__main__":
    run_falsification_probe()
    print("verify_probe: ok (binding-radius-hot-reload-and-parity-hygiene)")
