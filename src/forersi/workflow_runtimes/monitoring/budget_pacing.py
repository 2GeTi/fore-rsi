# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-layer worker vs supervisory LLM spend accounting and existing-session link resolution.

Partitions single-session and two-layer (`rsi-default` outer + managed inner task session) usage
summaries into worker roles (`Explorer`, `Experimenter`, `Maintainer`) vs supervisory and blind
review roles (`outer Supervisor`, `outer Watchdog`, `outer Checker`, `inner Watchdog`,
`inner Checker`), ensuring live subworkflow transcripts are never masked by older saved summaries.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
    read_saved_session_usage,
)
from forersi.config import WorkflowConfig
from forersi.sessions.location import (
    is_foreign_os_path,
    read_session_workflow_record,
)
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import (
    TASK_DIR_NAME,
    TASK_ELAPSED_FILENAME,
    TaskBudgets,
    read_task_budgets,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

OVERSIGHT_ROLE_NAMES: frozenset[str] = frozenset(
    {"coordinator", "watchdog", "auditor", "checker", "verifier", "supervisor"}
)
DEFAULT_COMBINED_COST_BUDGET_USD = 80.0
PARENT_OUTER_SESSION_FILENAME = "parent_outer_session.json"
MAX_SIBLING_OUTER_SESSION_SCAN = 128

__all__ = [
    "DEFAULT_COMBINED_COST_BUDGET_USD",
    "OVERSIGHT_ROLE_NAMES",
    "PARENT_OUTER_SESSION_FILENAME",
    "EffectiveSessionBudgetSnapshot",
    "OversightSpendBreakdown",
    "accumulate_role_spend_buckets",
    "canonicalize_oversight_role_label",
    "collect_richer_session_usage",
    "compute_oversight_spend_breakdown",
    "find_managed_inner_directories",
    "find_managed_inner_usage",
    "find_outer_supervisor_directory",
    "find_outer_supervisor_usage",
    "format_oversight_split_clause",
    "is_outer_supervising_session",
    "parent_outer_session_path",
    "read_checkpoint_json",
    "read_parent_outer_session_dir",
    "resolve_effective_session_budget_and_usage",
    "resolve_session_reference_directory",
    "resolve_session_workflow_and_external_refs",
    "write_parent_outer_session_pointer",
]


@dataclass(frozen=True, slots=True)
class OversightSpendBreakdown:
    """Worker-slot vs oversight-and-review (`Watchdog` + `Checker` + outer `Supervisor`) spend."""

    outer_session_name: str | None
    outer_total_usage: TokenUsage
    worker_usage: TokenUsage
    oversight_usage: TokenUsage
    oversight_by_role: tuple[tuple[str, TokenUsage], ...]
    worker_share_pct: float
    oversight_share_pct: float
    share_basis: str
    companion_layer_label: str | None = None
    companion_session_name: str | None = None
    companion_total_usage: TokenUsage = field(default_factory=TokenUsage)


def compute_oversight_spend_breakdown(
    session_dir: Path,
    usage: SessionUsageSummary,
    *,
    companion_session_directory: Path | None = None,
) -> OversightSpendBreakdown:
    """Split cumulative session (+ paired outer/inner RSI session) spend into workers vs oversight."""
    outer_session = is_outer_supervising_session(session_dir, usage)
    outer_match = (
        None
        if outer_session
        else find_outer_supervisor_usage(
            session_dir,
            companion_outer_directory=companion_session_directory,
        )
    )
    inner_match = (
        find_managed_inner_usage(
            session_dir,
            companion_inner_directory=companion_session_directory,
        )
        if outer_session
        else None
    )
    is_coupled = outer_session or (outer_match is not None)

    worker_usage = TokenUsage()
    oversight_usage = TokenUsage()
    role_buckets: dict[str, TokenUsage] = {}
    worker_usage, oversight_usage = accumulate_role_spend_buckets(
        usage,
        layer_is_outer=outer_session,
        is_coupled=is_coupled,
        worker_usage=worker_usage,
        oversight_usage=oversight_usage,
        role_buckets=role_buckets,
    )

    outer_name: str | None = None
    outer_total = TokenUsage()
    companion_label: str | None = None
    companion_name: str | None = None
    companion_total = TokenUsage()

    if outer_match is not None:
        outer_name, outer_summary = outer_match
        outer_total = outer_summary.total
        companion_label = "outer"
        companion_name = outer_name
        companion_total = outer_total
        worker_usage, oversight_usage = accumulate_role_spend_buckets(
            outer_summary,
            layer_is_outer=True,
            is_coupled=True,
            worker_usage=worker_usage,
            oversight_usage=oversight_usage,
            role_buckets=role_buckets,
        )
    elif inner_match is not None:
        inner_name, inner_summary = inner_match
        companion_label = "inner"
        companion_name = inner_name
        companion_total = inner_summary.total
        worker_usage, oversight_usage = accumulate_role_spend_buckets(
            inner_summary,
            layer_is_outer=False,
            is_coupled=True,
            worker_usage=worker_usage,
            oversight_usage=oversight_usage,
            role_buckets=role_buckets,
        )

    total_cost = worker_usage.cost_usd + oversight_usage.cost_usd
    total_tokens = worker_usage.total_tokens + oversight_usage.total_tokens
    if total_cost > 0.0:
        worker_pct = worker_usage.cost_usd / total_cost * 100.0
        oversight_pct = oversight_usage.cost_usd / total_cost * 100.0
        basis = "usd"
    elif total_tokens > 0:
        worker_pct = worker_usage.total_tokens / total_tokens * 100.0
        oversight_pct = oversight_usage.total_tokens / total_tokens * 100.0
        basis = "tokens"
    else:
        worker_pct = 0.0
        oversight_pct = 0.0
        basis = "usd"

    ordered_roles = tuple(
        sorted(
            (
                (label, bucket)
                for label, bucket in role_buckets.items()
                if bucket.total_tokens > 0 or bucket.cost_usd > 0.0
            ),
            key=lambda pair: (-pair[1].cost_usd, -pair[1].total_tokens, pair[0]),
        )
    )
    return OversightSpendBreakdown(
        outer_session_name=outer_name,
        outer_total_usage=outer_total,
        worker_usage=worker_usage,
        oversight_usage=oversight_usage,
        oversight_by_role=ordered_roles,
        worker_share_pct=worker_pct,
        oversight_share_pct=oversight_pct,
        share_basis=basis,
        companion_layer_label=companion_label,
        companion_session_name=companion_name,
        companion_total_usage=companion_total,
    )


def format_oversight_split_clause(spend_split: OversightSpendBreakdown) -> str:
    """Format worker vs oversight (`Watchdog` + `Checker` + `Supervisor`) share in plain English."""
    if (
        spend_split.share_basis == "tokens"
        and (spend_split.worker_usage.cost_usd + spend_split.oversight_usage.cost_usd) <= 0.0
    ):
        worker_value = format_token_count(spend_split.worker_usage.total_tokens)
        oversight_value = format_token_count(spend_split.oversight_usage.total_tokens)
        role_parts = ", ".join(
            f"{role} {format_token_count(bucket.total_tokens)}"
            for role, bucket in spend_split.oversight_by_role
        )
    else:
        worker_value = format_usd(spend_split.worker_usage.cost_usd)
        oversight_value = format_usd(spend_split.oversight_usage.cost_usd)
        role_parts = ", ".join(
            f"{role} {format_usd(bucket.cost_usd)}"
            for role, bucket in spend_split.oversight_by_role
        )
    role_detail = f", broken down into {role_parts}" if role_parts else ""
    return (
        f"Work vs oversight spend: workers took {worker_value} ({spend_split.worker_share_pct:.1f}%) "
        f"and oversight took {oversight_value} ({spend_split.oversight_share_pct:.1f}%{role_detail})"
    )


def collect_richer_session_usage(
    session_dir: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
) -> SessionUsageSummary:
    """Collect live transcript usage for `session_dir`, preferring saved `usage.json` only if richer."""
    live = collect_session_usage(session_dir, items=items)
    saved = read_saved_session_usage(session_dir)
    if saved is not None and (
        saved.total.total_tokens > live.total.total_tokens
        or (
            saved.total.total_tokens == live.total.total_tokens
            and saved.total.cost_usd > live.total.cost_usd
        )
    ):
        return saved
    return live


def is_outer_supervising_session(session_dir: Path, usage: SessionUsageSummary) -> bool:
    """Return `True` when `session_dir` is a workflow-layer supervising session (`rsi-default`)."""
    if any(role.strip().lower() == "supervisor" for role in usage.by_role):
        return True
    checkpoint_data = read_checkpoint_json(session_dir)
    if "active_inner_session" in checkpoint_data or "managed_inner_sessions" in checkpoint_data:
        return True
    session_record = read_session_workflow_record(session_dir)
    if isinstance(session_record, Mapping):
        workflow_name = str(session_record.get("workflow_name") or "").strip()
        workflow_spec = str(session_record.get("workflow_spec") or "").strip()
        if workflow_name == "rsi-default" or workflow_spec == "rsi-default":
            return True
    return False


def canonicalize_oversight_role_label(role_name: str, *, layer_prefix: str = "") -> str:
    """Normalize supervisory role names (`outer Supervisor`, `inner Coordinator`, `inner Watchdog`)."""
    lower = role_name.strip().lower()
    if lower in ("watchdog", "auditor"):
        base_label = "Watchdog"
    elif lower in ("checker", "verifier"):
        base_label = "Checker"
    elif lower == "supervisor":
        base_label = "Supervisor"
    elif lower == "coordinator":
        base_label = "Coordinator"
    else:
        base_label = role_name.strip()
    return f"{layer_prefix} {base_label}".strip()


def accumulate_role_spend_buckets(
    summary: SessionUsageSummary,
    *,
    layer_is_outer: bool,
    is_coupled: bool,
    worker_usage: TokenUsage,
    oversight_usage: TokenUsage,
    role_buckets: dict[str, TokenUsage],
) -> tuple[TokenUsage, TokenUsage]:
    """Partition one session's `SessionUsageSummary` into worker vs canonical oversight role buckets."""
    layer_prefix = ("outer" if layer_is_outer else "inner") if is_coupled else ""
    if summary.by_role:
        for role_name, role_usage in summary.by_role.items():
            if role_name.strip().lower() in OVERSIGHT_ROLE_NAMES:
                oversight_usage = oversight_usage.add(role_usage)
                canonical_label = canonicalize_oversight_role_label(
                    role_name,
                    layer_prefix=layer_prefix,
                )
                role_buckets[canonical_label] = role_buckets.get(
                    canonical_label,
                    TokenUsage(),
                ).add(role_usage)
            else:
                worker_usage = worker_usage.add(role_usage)
    elif layer_is_outer:
        oversight_usage = oversight_usage.add(summary.total)
        fallback_label = canonicalize_oversight_role_label(
            "Supervisor",
            layer_prefix=layer_prefix,
        )
        role_buckets[fallback_label] = role_buckets.get(
            fallback_label,
            TokenUsage(),
        ).add(summary.total)
    else:
        worker_usage = worker_usage.add(summary.total)
    return worker_usage, oversight_usage


@dataclass(frozen=True, slots=True)
class EffectiveSessionBudgetSnapshot:
    """Single-source-of-truth budget and merged real-time spend across coupled outer/inner RSI layers."""

    session_directory: Path
    authoritative_session_directory: Path
    is_coupled: bool
    is_outer_session: bool
    budgets: TaskBudgets
    own_usage: SessionUsageSummary
    combined_usage: SessionUsageSummary
    effective_elapsed_seconds: float
    outer_session_directory: Path | None = None
    managed_inner_directories: tuple[Path, ...] = ()


def parent_outer_session_path(session_dir: Path) -> Path:
    """Return `<session>/runtime/parent_outer_session.json` linking a managed inner session to its outer supervisor."""
    return session_dir / WorkflowConfig.RUNTIME_DIR_NAME / PARENT_OUTER_SESSION_FILENAME


def write_parent_outer_session_pointer(
    inner_session_dir: Path,
    outer_session_dir: Path,
) -> Path:
    """Persist a portable `parent_outer_session` pointer inside `inner_session_dir` without copying static budgets."""
    resolved_inner = inner_session_dir.resolve()
    resolved_outer = outer_session_dir.resolve()
    if resolved_inner == resolved_outer:
        raise ValueError("Managed inner session cannot point to itself as `parent_outer_session`.")
    pointer_path = parent_outer_session_path(resolved_inner)
    pointer_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = {
        "name": resolved_outer.name,
        "directory": str(resolved_outer),
    }
    write_private_text(pointer_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return pointer_path


def read_parent_outer_session_dir(
    inner_session_dir: Path,
    *,
    output_dir: Path | None = None,
) -> Path | None:
    """Read and relocate `<inner>/runtime/parent_outer_session.json` when present on disk."""
    resolved_inner = inner_session_dir.resolve()
    pointer_path = parent_outer_session_path(resolved_inner)
    if not pointer_path.is_file():
        return None
    with suppress(OSError, json.JSONDecodeError):
        payload = json.loads(pointer_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            return None
        default_out = (output_dir or resolved_inner.parent).resolve()
        raw_dir = str(payload.get("directory") or "").strip()
        raw_name = str(payload.get("name") or "").strip()
        for candidate_ref in (raw_dir, raw_name):
            if not candidate_ref:
                continue
            resolved_outer = resolve_session_reference_directory(default_out, candidate_ref)
            if resolved_outer is not None and resolved_outer != resolved_inner:
                return resolved_outer
    return None


def find_managed_inner_directories(
    outer_session_dir: Path,
    *,
    companion_inner_directory: Path | None = None,
) -> tuple[Path, ...]:
    """Return deduplicated on-disk managed inner session directories recorded on `outer_session_dir`."""
    raw_refs: list[str] = []
    if companion_inner_directory is not None and companion_inner_directory.is_dir():
        raw_refs.append(str(companion_inner_directory))
    checkpoint_data = read_checkpoint_json(outer_session_dir)
    active_ref = checkpoint_data.get("active_inner_session")
    if isinstance(active_ref, str) and active_ref.strip():
        raw_refs.append(active_ref.strip())
    managed_refs = checkpoint_data.get("managed_inner_sessions")
    if isinstance(managed_refs, list):
        raw_refs.extend(ref.strip() for ref in managed_refs if isinstance(ref, str) and ref.strip())
    if not raw_refs:
        return ()

    parent_dir = outer_session_dir.parent
    outer_resolved = outer_session_dir.resolve()
    resolved_dirs: list[Path] = []
    seen_resolved: set[Path] = set()
    for ref in raw_refs:
        candidate = resolve_session_reference_directory(parent_dir, ref)
        if candidate is None or candidate in seen_resolved or candidate == outer_resolved:
            continue
        seen_resolved.add(candidate)
        resolved_dirs.append(candidate)
    return tuple(resolved_dirs)


def _merge_usage_summaries(summaries: Sequence[SessionUsageSummary]) -> SessionUsageSummary:
    """Sum `total`, `by_role`, and `by_harness` across coupled outer and managed inner sessions."""
    merged_total = TokenUsage()
    merged_by_role: dict[str, TokenUsage] = {}
    merged_by_harness: dict[str, TokenUsage] = {}
    max_active_seconds = 0.0
    total_exp_seconds = 0
    total_unit_seconds = 0
    for item in summaries:
        merged_total = merged_total.add(item.total)
        for role_name, role_usage in item.by_role.items():
            merged_by_role[role_name] = merged_by_role.get(role_name, TokenUsage()).add(role_usage)
        for harness_name, harness_usage in item.by_harness.items():
            merged_by_harness[harness_name] = merged_by_harness.get(
                harness_name,
                TokenUsage(),
            ).add(harness_usage)
        max_active_seconds = max(max_active_seconds, float(item.active_seconds or 0.0))
        total_exp_seconds += int(item.experiment_seconds or 0)
        total_unit_seconds += int(item.experiment_unit_seconds or 0)
    return SessionUsageSummary(
        total=merged_total,
        by_role=merged_by_role,
        by_harness=merged_by_harness,
        active_seconds=max_active_seconds,
        experiment_seconds=total_exp_seconds,
        experiment_unit_seconds=total_unit_seconds,
    )


def find_managed_inner_usage(
    outer_session_dir: Path,
    *,
    companion_inner_directory: Path | None = None,
) -> tuple[str, SessionUsageSummary] | None:
    """Resolve and aggregate usage across managed inner sessions recorded on an outer RSI session."""
    resolved_dirs = find_managed_inner_directories(
        outer_session_dir,
        companion_inner_directory=companion_inner_directory,
    )
    if not resolved_dirs:
        return None
    summaries = [collect_richer_session_usage(inner_dir) for inner_dir in resolved_dirs]
    label = (
        resolved_dirs[0].name
        if len(resolved_dirs) == 1
        else f"{resolved_dirs[0].name} (+{len(resolved_dirs) - 1})"
    )
    return label, _merge_usage_summaries(summaries)


def find_outer_supervisor_directory(
    inner_session_dir: Path,
    *,
    companion_outer_directory: Path | None = None,
) -> Path | None:
    """Locate the outer `rsi-default` session directory managing `inner_session_dir`, preferring `parent_outer_session.json`."""
    inner_resolved = inner_session_dir.resolve()
    if companion_outer_directory is not None and companion_outer_directory.is_dir():
        outer_resolved = companion_outer_directory.resolve()
        if outer_resolved != inner_resolved:
            return outer_resolved

    pointer_outer = read_parent_outer_session_dir(inner_resolved)
    if pointer_outer is not None:
        return pointer_outer

    search_roots: list[Path] = []
    if inner_resolved.parent.is_dir():
        search_roots.append(inner_resolved.parent)
    if len(inner_resolved.parents) >= 3:
        sandbox_sibling_outputs = inner_resolved.parents[2] / "outputs"
        if sandbox_sibling_outputs.is_dir() and sandbox_sibling_outputs not in search_roots:
            search_roots.append(sandbox_sibling_outputs)

    inner_name = inner_resolved.name
    inner_resolved_str = str(inner_resolved)
    scanned = 0
    for root_dir in search_roots:
        with suppress(OSError):
            for candidate in sorted(root_dir.iterdir(), key=lambda entry: entry.name):
                if scanned >= MAX_SIBLING_OUTER_SESSION_SCAN:
                    return None
                if not candidate.is_dir() or candidate.resolve() == inner_resolved:
                    continue
                scanned += 1
                checkpoint_data = read_checkpoint_json(candidate)
                if not checkpoint_data:
                    continue
                refs: list[str] = []
                active_ref = checkpoint_data.get("active_inner_session")
                if isinstance(active_ref, str) and active_ref.strip():
                    refs.append(active_ref.strip())
                managed_refs = checkpoint_data.get("managed_inner_sessions")
                if isinstance(managed_refs, list):
                    refs.extend(
                        ref.strip() for ref in managed_refs if isinstance(ref, str) and ref.strip()
                    )
                if not refs:
                    continue
                for ref in refs:
                    if ref in (inner_name, inner_resolved_str) or Path(ref).name == inner_name:
                        return candidate.resolve()
                    target_dir = resolve_session_reference_directory(candidate.parent, ref)
                    if target_dir is not None and target_dir == inner_resolved:
                        return candidate.resolve()
    return None


def find_outer_supervisor_usage(
    inner_session_dir: Path,
    *,
    companion_outer_directory: Path | None = None,
) -> tuple[str, SessionUsageSummary] | None:
    """Locate the outer `rsi-default` session managing `inner_session_dir` and return its usage."""
    outer_dir = find_outer_supervisor_directory(
        inner_session_dir,
        companion_outer_directory=companion_outer_directory,
    )
    if outer_dir is None:
        return None
    return outer_dir.name, collect_richer_session_usage(outer_dir)


def _read_persisted_elapsed_seconds(session_dir: Path) -> float:
    """Read `<session>/runtime/task/elapsed.json` without instantiating a mutable `Task` clock."""
    elapsed_path = (
        session_dir / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME / TASK_ELAPSED_FILENAME
    )
    if not elapsed_path.is_file():
        return 0.0
    with suppress(OSError, json.JSONDecodeError, TypeError, ValueError):
        payload = json.loads(elapsed_path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            raw_val = payload.get("elapsed_seconds")
            if isinstance(raw_val, int | float) and not isinstance(raw_val, bool):
                return max(0.0, float(raw_val))
    return 0.0


def resolve_effective_session_budget_and_usage(
    session_dir: Path,
    *,
    own_usage: SessionUsageSummary | None = None,
    active_seconds: float | None = None,
) -> EffectiveSessionBudgetSnapshot:
    """Resolve authoritative `TaskBudgets` and merged real-time spend across coupled outer/inner RSI sessions.

    When `session_dir` is an outer `rsi-default` session or a managed inner session linked via
    `parent_outer_session.json` (or outer `checkpoint.json`), budget ceilings read directly from the
    outer session's latest `TaskRevision` while usage sums the outer session plus every current and
    historical managed inner session on disk.
    """
    resolved_session = session_dir.resolve()
    local_usage = (
        own_usage if own_usage is not None else collect_richer_session_usage(resolved_session)
    )
    is_outer = is_outer_supervising_session(resolved_session, local_usage)
    outer_dir = resolved_session if is_outer else find_outer_supervisor_directory(resolved_session)

    if outer_dir is None:
        elapsed = (
            float(active_seconds)
            if active_seconds is not None
            else float(
                local_usage.active_seconds or _read_persisted_elapsed_seconds(resolved_session)
            )
        )
        return EffectiveSessionBudgetSnapshot(
            session_directory=resolved_session,
            authoritative_session_directory=resolved_session,
            is_coupled=False,
            is_outer_session=False,
            budgets=read_task_budgets(resolved_session),
            own_usage=local_usage,
            combined_usage=local_usage,
            effective_elapsed_seconds=elapsed,
            outer_session_directory=None,
            managed_inner_directories=(),
        )

    inner_dirs = list(
        find_managed_inner_directories(
            outer_dir,
            companion_inner_directory=None if is_outer else resolved_session,
        )
    )
    if not is_outer and resolved_session not in inner_dirs:
        inner_dirs.append(resolved_session)

    outer_usage = local_usage if is_outer else collect_richer_session_usage(outer_dir)
    component_summaries: list[SessionUsageSummary] = [outer_usage]
    for inner_dir in inner_dirs:
        if inner_dir == resolved_session and not is_outer:
            component_summaries.append(local_usage)
        else:
            component_summaries.append(collect_richer_session_usage(inner_dir))
    combined_usage = _merge_usage_summaries(component_summaries)

    outer_budgets = read_task_budgets(outer_dir)
    if (
        outer_budgets.cost_budget is None
        and outer_budgets.token_budget is None
        and outer_budgets.time_budget is None
        and not outer_budgets.harness_budgets
        and not is_outer
    ):
        outer_budgets = read_task_budgets(resolved_session)

    outer_elapsed = float(outer_usage.active_seconds or _read_persisted_elapsed_seconds(outer_dir))
    local_elapsed = (
        float(active_seconds)
        if active_seconds is not None
        else float(local_usage.active_seconds or _read_persisted_elapsed_seconds(resolved_session))
    )
    effective_elapsed = max(outer_elapsed, local_elapsed)

    return EffectiveSessionBudgetSnapshot(
        session_directory=resolved_session,
        authoritative_session_directory=outer_dir,
        is_coupled=True,
        is_outer_session=is_outer,
        budgets=outer_budgets,
        own_usage=local_usage,
        combined_usage=combined_usage,
        effective_elapsed_seconds=effective_elapsed,
        outer_session_directory=outer_dir,
        managed_inner_directories=tuple(inner_dirs),
    )


def resolve_session_reference_directory(
    default_output_dir: Path,
    raw_reference: str,
) -> Path | None:
    """Resolve a session name or path reference to an existing on-disk session directory."""
    cleaned = raw_reference.strip()
    if not cleaned or cleaned in {".", ".."}:
        return None
    normalized = cleaned.replace("\\", "/").rstrip("/")
    foreign_path = is_foreign_os_path(cleaned)
    if not foreign_path:
        direct_candidate = Path(cleaned).expanduser()
        if ("/" in normalized or direct_candidate.is_absolute()) and direct_candidate.is_dir():
            return direct_candidate.resolve()
    leaf_name = normalized.rsplit("/", 1)[-1].strip()
    if not leaf_name or leaf_name in {".", ".."}:
        return None
    sibling_candidate = default_output_dir / leaf_name
    if sibling_candidate.is_dir():
        return sibling_candidate.resolve()
    coupled_sandbox = default_output_dir.parent / "coupled_inner" / "outputs" / leaf_name
    if coupled_sandbox.is_dir():
        return coupled_sandbox.resolve()
    return None


def read_checkpoint_json(session_dir: Path) -> dict[str, object]:
    """Read `<session>/runtime/workflow/checkpoint.json` if present without mutating state."""
    checkpoint_file = (
        session_dir
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if not checkpoint_file.is_file():
        return {}
    with suppress(OSError, json.JSONDecodeError):
        raw = json.loads(checkpoint_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): v for k, v in raw.items()}
    return {}


def resolve_session_workflow_and_external_refs(
    session_dir: Path,
    *,
    checkpoint_data: Mapping[str, object] | None = None,
    workflow_name: str = "",
) -> tuple[str, tuple[str, ...]]:
    """Resolve `(canonical_workflow_name, session_external_primary_references)` from `session_dir`."""
    ckpt = checkpoint_data if checkpoint_data is not None else read_checkpoint_json(session_dir)
    raw_refs = ckpt.get("external_primary_references")
    ext_refs = (
        tuple(r.strip() for r in raw_refs if isinstance(r, str) and r.strip())
        if isinstance(raw_refs, list)
        else ()
    )
    clean_wf = workflow_name.strip().lower()
    if not clean_wf:
        rec = read_session_workflow_record(session_dir)
        if isinstance(rec, Mapping):
            clean_wf = (
                str(rec.get("workflow_name") or rec.get("workflow_spec") or "").strip().lower()
            )
    if not clean_wf:
        if (
            "external_primary_references" in ckpt
            or "planned_slices" in ckpt
            or "maintainer_name" in ckpt
        ):
            clean_wf = "forersi-maintain"
        elif (
            "managed_inner_sessions" in ckpt
            or "supervisor_review_number" in ckpt
            or "active_inner_session" in ckpt
        ):
            clean_wf = "rsi-default"
    return clean_wf, ext_refs
