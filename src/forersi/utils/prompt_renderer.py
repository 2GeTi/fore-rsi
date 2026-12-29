# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Jinja2 template rendering, natural-language formatting filters, and section-joining helpers."""

from __future__ import annotations

import dataclasses
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from jinja2 import (
    BaseLoader,
    ChoiceLoader,
    Environment,
    PrefixLoader,
    StrictUndefined,
    TemplateNotFound,
    Undefined,
)
from jinja2.loaders import split_template_path
from loguru import logger
from pydantic import BaseModel

from forersi.workflow_runtimes.runtime.loader import (
    discover_builtin_workflows,
    scan_workflow_file_name,
)

__all__ = [
    "build_prompt_environment",
    "format_human_budget_summary",
    "format_human_catalog_summary",
    "format_human_inner_context",
    "format_human_inner_snapshot",
    "format_human_kv",
    "format_human_list",
    "format_human_metrics_summary",
    "format_human_pace_summary",
    "format_human_runs_summary",
    "format_human_wake_reasons",
    "invalidate_prompt_template_snapshots",
    "merge_prompts",
    "prompt_json_default",
    "register_human_prompt_filters",
    "render_prompt",
    "render_prompt_from_dirs",
    "summarize_wake_reasons_compact",
]

_MAX_SNAPSHOT_TEMPLATE_BYTES = 2 * 1024 * 1024
_SNAPSHOT_SKIPPED_DIR_NAMES: frozenset[str] = frozenset(
    {"__pycache__", ".git", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
)


@dataclass(frozen=True, slots=True)
class _DirectoryTemplateSnapshot:
    """Immutable in-memory snapshot of all template files under one resolved directory root."""

    root: Path
    generation: int
    templates: Mapping[str, str]
    declared_workflow_name: str | None = None


class _TemplateSnapshotStore:
    """Thread-safe in-memory snapshot cache protecting editable-install sessions from disk drift.

    First-access snapshotting captures the entire template tree under each mounted directory root
    so late-rendered templates (including transitive `{% include %}` and `{% extends %}` targets)
    stay consistent with the in-memory Python classes even if `git pull` or branch switches mutate
    the source checkout mid-run. Only explicit `.workflow-switch` or dynamic reload calls invoke
    `invalidate(...)` for the reloaded package paths.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._generation = 0
        self._snapshots: dict[Path, _DirectoryTemplateSnapshot] = {}

    def snapshot_directory(self, directory: Path) -> _DirectoryTemplateSnapshot:
        """Return the cached snapshot for `directory`, capturing it from disk on first access."""
        resolved = directory.expanduser().resolve()
        with self._lock:
            cached = self._snapshots.get(resolved)
            if cached is not None:
                return cached

        templates: dict[str, str] = {}
        if resolved.is_dir():
            for file_path in sorted(resolved.rglob("*")):
                if file_path.is_symlink() or not file_path.is_file():
                    continue
                rel_parts = file_path.relative_to(resolved).parts
                if any(
                    part.startswith(".") or part in _SNAPSHOT_SKIPPED_DIR_NAMES
                    for part in rel_parts
                ):
                    continue
                try:
                    if file_path.stat().st_size > _MAX_SNAPSHOT_TEMPLATE_BYTES:
                        continue
                    source = file_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as error:
                    logger.debug("Skipping unreadable prompt asset {}: {}", file_path, error)
                    continue
                templates["/".join(rel_parts)] = source
        declared_name = scan_workflow_file_name(resolved.parent / "workflow.py")

        with self._lock:
            existing = self._snapshots.get(resolved)
            if existing is not None:
                return existing
            self._generation += 1
            snapshot = _DirectoryTemplateSnapshot(
                root=resolved,
                generation=self._generation,
                templates=templates,
                declared_workflow_name=declared_name,
            )
            self._snapshots[resolved] = snapshot
            return snapshot

    def has_snapshot(self, directory: Path) -> bool:
        """Return `True` when `directory` already has an active in-memory template snapshot."""
        resolved = directory.expanduser().resolve()
        with self._lock:
            return resolved in self._snapshots

    def is_current(self, directory: Path, generation: int) -> bool:
        """Return `True` when `directory`'s active snapshot still matches `generation`."""
        with self._lock:
            snap = self._snapshots.get(directory)
            return snap is not None and snap.generation == generation

    def invalidate(self, paths: Sequence[str | Path] | None = None) -> int:
        """Evict cached directory snapshots globally (`paths=None`) or overlapping `paths`."""
        with self._lock:
            if paths is None:
                evicted = len(self._snapshots)
                self._snapshots.clear()
                if evicted > 0:
                    self._generation += 1
                return evicted
            targets = [Path(p).expanduser().resolve().as_posix().rstrip("/") for p in paths]
            if not targets:
                return 0
            to_drop = [
                root
                for root in self._snapshots
                if any(
                    (root_str := root.as_posix().rstrip("/")) == target
                    or root_str.startswith(f"{target}/")
                    or target.startswith(f"{root_str}/")
                    for target in targets
                )
            ]
            for root in to_drop:
                self._snapshots.pop(root, None)
            if to_drop:
                self._generation += 1
            return len(to_drop)


_TEMPLATE_SNAPSHOT_STORE = _TemplateSnapshotStore()


def invalidate_prompt_template_snapshots(paths: Sequence[str | Path] | None = None) -> int:
    """Invalidate in-memory `.j2` template snapshots for reloaded workflow paths (or all when `None`)."""
    return _TEMPLATE_SNAPSHOT_STORE.invalidate(paths)


WAKE_REASON_LABELS: Mapping[str, str] = {
    "cold_start_bootstrap": "initial session startup",
    "scheduled_adaptive_checkin": "scheduled adaptive check-in",
    "baseline_settled": "baseline #0 just settled",
    "operator_task_update": "user updated the task requirements",
    "frontier_stagnation": "frontier progress has stalled across recent settled nodes",
    "inner_session_stopped": "the managed inner session stopped",
    "periodic_supervision": "periodic supervision check-in",
    "initial_curation": "initial knowledge curation pass",
    "team_message_received": "a teammate sent a direct message to Watchdog",
}
PARENTHETICAL_WAKE_RE = re.compile(r"^([a-z0-9_]+)\((.*)\)$", re.IGNORECASE)


def render_prompt(
    template_path: str | Path,
    context: Mapping[str, object] | None = None,
) -> str:
    """Render Jinja2 template `template_path` as plain text with `StrictUndefined` checking.

    Called by workflow role agents and `reporting.task_report.write_task_report`. Resolves
    `{% include %}` and `{% extends %}` relative to `template_path`'s parent directory, disables
    HTML autoescaping for Markdown/code prompts, and raises `jinja2.UndefinedError` immediately if
    any template variable is missing.
    """
    path = Path(template_path)
    return render_prompt_from_dirs(path.name, (path.parent,), context)


def render_prompt_from_dirs(
    template_name: str,
    search_dirs: Sequence[str | Path],
    context: Mapping[str, object] | None = None,
) -> str:
    """Render `template_name` from `search_dirs` with `<workflow_name>/...` template inheritance.

    Called by `TaskPoolWorkflow.render_role_prompt` and `render_prompt`. Searches `search_dirs` in
    priority order and mounts built-in workflows under their self-declared `<workflow_name>/...`
    prefixes (`task-default/...`, `task-inference/...`, `rsi-default/...`, `sidecar-watchdog/...`,
    `sidecar-checker/...`, `sidecar-knowledge-live/...`, `sidecar-knowledge-distill/...`,
    `sidecar-knowledge-survey/...`).
    """
    environment = build_prompt_environment(search_dirs)
    return environment.get_template(template_name).render(context or {})


class _SnapshotFileSystemLoader(BaseLoader):
    """Jinja2 loader serving all templates exclusively from `_TEMPLATE_SNAPSHOT_STORE`."""

    def __init__(self, search_paths: Sequence[Path]) -> None:
        self.searchpath = tuple(path.expanduser().resolve() for path in search_paths)

    def get_source(self, environment: Environment, template: str):
        _ = environment
        pieces = split_template_path(template)
        rel_posix = "/".join(pieces)
        for root in self.searchpath:
            snapshot = _TEMPLATE_SNAPSHOT_STORE.snapshot_directory(root)
            source = snapshot.templates.get(rel_posix)
            if source is not None:
                filename = str(root.joinpath(*pieces))
                gen = snapshot.generation
                return (
                    source,
                    filename,
                    lambda r=root, g=gen: _TEMPLATE_SNAPSHOT_STORE.is_current(r, g),
                )
        raise TemplateNotFound(template)

    def list_templates(self) -> list[str]:
        found: set[str] = set()
        for root in self.searchpath:
            found.update(_TEMPLATE_SNAPSHOT_STORE.snapshot_directory(root).templates)
        return sorted(found)


def build_prompt_environment(search_dirs: Sequence[str | Path]) -> Environment:
    """Build a `StrictUndefined` Jinja2 `Environment` backed solely by in-memory template snapshots."""
    paths = [
        Path(directory).expanduser().resolve()
        for directory in search_dirs
        if Path(directory).is_dir() or _TEMPLATE_SNAPSHOT_STORE.has_snapshot(Path(directory))
    ]
    prefixed: dict[str, BaseLoader] = {}
    for path in paths:
        snapshot = _TEMPLATE_SNAPSHOT_STORE.snapshot_directory(path)
        loader = _SnapshotFileSystemLoader((path,))
        if path.parent.name:
            prefixed[path.parent.name] = loader
            prefixed[path.parent.name.replace("_", "-")] = loader
        if snapshot.declared_workflow_name:
            prefixed[snapshot.declared_workflow_name] = loader

    for declaration in discover_builtin_workflows().values():
        builtin_prompts = declaration.package_dir / "prompts"
        if builtin_prompts.is_dir() or _TEMPLATE_SNAPSHOT_STORE.has_snapshot(builtin_prompts):
            _TEMPLATE_SNAPSHOT_STORE.snapshot_directory(builtin_prompts)
            prefixed[declaration.workflow_name] = _SnapshotFileSystemLoader((builtin_prompts,))
    runtimes_dir = Path(__file__).resolve().parent.parent / "workflow_runtimes"
    principles_dir = runtimes_dir / "standards"
    fallback_paths = list(paths)
    if principles_dir.is_dir() or _TEMPLATE_SNAPSHOT_STORE.has_snapshot(principles_dir):
        _TEMPLATE_SNAPSHOT_STORE.snapshot_directory(principles_dir)
        prefixed["principles"] = _SnapshotFileSystemLoader((principles_dir,))
    shared_prompts_dir = (runtimes_dir / "prompts").resolve()
    if (
        shared_prompts_dir.is_dir() or _TEMPLATE_SNAPSHOT_STORE.has_snapshot(shared_prompts_dir)
    ) and shared_prompts_dir not in fallback_paths:
        _TEMPLATE_SNAPSHOT_STORE.snapshot_directory(shared_prompts_dir)
        fallback_paths.append(shared_prompts_dir)
    environment = Environment(
        loader=ChoiceLoader([_SnapshotFileSystemLoader(fallback_paths), PrefixLoader(prefixed)]),
        undefined=StrictUndefined,
        autoescape=False,
        keep_trailing_newline=True,
    )
    environment.policies["json.dumps_kwargs"] = {
        "default": prompt_json_default,
        "ensure_ascii": False,
    }
    register_human_prompt_filters(environment)
    return environment


def register_human_prompt_filters(environment: Any) -> None:
    """Register natural-language Jinja2 formatting filters so prompts stay free of raw JSON dumps."""
    environment.filters["human_list"] = format_human_list
    environment.filters["human_wake_reasons"] = format_human_wake_reasons
    environment.filters["human_pace"] = format_human_pace_summary
    environment.filters["human_budget"] = format_human_budget_summary
    environment.filters["human_catalog"] = format_human_catalog_summary
    environment.filters["human_metrics"] = format_human_metrics_summary
    environment.filters["human_runs"] = format_human_runs_summary
    environment.filters["human_inner_snapshot"] = format_human_inner_snapshot
    environment.filters["human_inner_context"] = format_human_inner_context
    environment.filters["human_kv"] = format_human_kv


def merge_prompts(prompts: Iterable[str]) -> str:
    """Join non-empty rendered prompt blocks with `\\n\\n`, trimming surrounding whitespace."""
    return "\n\n".join(prompt.strip() for prompt in prompts if prompt.strip())


def normalize_prompt_value(value: object) -> Any:
    """Unwrap Pydantic models, dataclasses, `Path`s, `Enum`s, and sets into plain Python containers."""
    if isinstance(value, Undefined):
        value._fail_with_undefined_error()
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return sorted((normalize_prompt_value(item) for item in value), key=str)
    if isinstance(value, Mapping):
        return {
            str(key): normalize_prompt_value(val) for key, val in value.items() if not callable(val)
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [normalize_prompt_value(item) for item in value]
    return value


def format_human_scalar(value: object, *, code: bool = False) -> str:
    """Format one scalar value cleanly in everyday English without JSON `true`/`false`/`null` noise."""
    val = normalize_prompt_value(value)
    if val is None:
        return "none"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, float):
        text = f"{val:,.4f}".rstrip("0").rstrip(".") if abs(val) < 1000 else f"{val:,.2f}"
        return f"`{text}`" if code else text
    if isinstance(val, int):
        text = f"{val:,}"
        return f"`{text}`" if code else text
    text = str(val).strip()
    if not text:
        return "none"
    return f"`{text}`" if code and not (text.startswith("`") and text.endswith("`")) else text


def format_human_list(
    value: object,
    empty: str = "none",
    *,
    code: bool = False,
    conjunction: str = "and",
    prefix: str = "",
) -> str:
    """Render a sequence of items as natural prose (`a, b, and c`) rather than `["a", "b", "c"]`."""
    val = normalize_prompt_value(value)
    if val is None:
        return empty
    if isinstance(val, str):
        cleaned = val.strip()
        if not cleaned:
            return empty
        rendered = f"{prefix}{cleaned}"
        return f"`{rendered}`" if code and not rendered.startswith("`") else rendered
    if isinstance(val, Mapping):
        return format_human_kv(val, empty=empty)
    if not isinstance(val, Sequence):
        return format_human_scalar(val, code=code)

    parts: list[str] = []
    for item in val:
        if isinstance(item, Mapping):
            item_txt = format_human_kv(item, empty="")
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            item_txt = format_human_list(item, empty="", code=code, conjunction=conjunction)
        else:
            raw_txt = str(item).strip() if item is not None else ""
            if not raw_txt:
                continue
            prefixed = (
                f"{prefix}{raw_txt}" if prefix and not raw_txt.startswith(prefix) else raw_txt
            )
            item_txt = (
                f"`{prefixed}`"
                if code and not (prefixed.startswith("`") and prefixed.endswith("`"))
                else prefixed
            )
        if item_txt:
            parts.append(item_txt)

    if not parts:
        return empty
    if len(parts) == 1:
        return parts[0]
    if not conjunction:
        return ", ".join(parts)
    if len(parts) == 2:
        return f"{parts[0]} {conjunction} {parts[1]}"
    return f"{', '.join(parts[:-1])}, {conjunction} {parts[-1]}"


def format_single_wake_reason(raw_reason: str) -> str:
    """Translate one internal trigger token into natural conversational English keeping exact IDs."""
    cleaned = raw_reason.strip()
    if not cleaned:
        return ""
    if cleaned.startswith("inner_session(") and "): " in cleaned:
        prefix, rest = cleaned.split("): ", 1)
        inner_name = prefix[len("inner_session(") :].strip()
        return f"from managed inner session `{inner_name}`, {format_single_wake_reason(rest)}"
    if cleaned in WAKE_REASON_LABELS:
        return WAKE_REASON_LABELS[cleaned]
    match = PARENTHETICAL_WAKE_RE.match(cleaned)
    if match:
        head = match.group(1).lower()
        detail = match.group(2).strip()
        if head == "candidate_nodes_settled":
            items_txt = [
                f"{part.split(':', 1)[0].strip()} ({part.split(':', 1)[1].strip()})"
                if ":" in part
                else part.strip()
                for part in detail.split(",")
                if part.strip()
            ]
            return f"candidate node(s) {format_human_list(items_txt)} just settled"
        if head == "inflight_zero_probe_high_spend":
            return f"an in-flight worker piled up edits/tokens without running a probe ({detail})"
        if head in ("inflight_tool_error_loop", "inflight_tool_error_streak"):
            return f"an in-flight worker hit repeated tool errors ({detail})"
        if head in ("inflight_multi_compaction_drift", "inflight_multi_compaction_degradation"):
            return f"an in-flight worker went through multiple context compactions ({detail})"
        if head == "inflight_unprobed_edits":
            return f"an in-flight worker accumulated unprobed edits ({detail})"
        if head == "inflight_step_churn_checkpoint":
            return (
                "an in-flight worker reached a high tool-call count within its current turn "
                f"without settling ({detail})"
            )
        if head == "inflight_micro_slice_churn":
            return (
                "an in-flight worker accumulated repeated <=120-line micro-slice file reads "
                f"within its current turn ({detail})"
            )
        if head == "inflight_idle_lease_churn":
            return (
                "an in-flight worker is holding idle leased evaluation units while running repeated "
                f"read or slice-read calls in one turn ({detail})"
            )
        if head == "explorer_reported_no_viable_direction":
            return f"an Explorer slot parked via report_no_viable_direction ({detail})"
        if head == "zero_hardware_local_self_retire_streak":
            return (
                "Explorers retired consecutive candidates locally without running a single "
                f"hardware evaluation ({detail})"
            )
        if head in ("stagnant_frontier", "frontier_stall_streak"):
            return f"the primary metric has not advanced ({detail})"
        if head == "local_self_retire_without_promotion_streak":
            return (
                "Explorers keep retiring their own candidates without ever asking the blind "
                f"Checker ({detail})"
            )
        if head == "closed_door_zero_external_ref_streak":
            return (
                "Explorers ran consecutive non-advancing candidates with zero external primary "
                f"sources ({detail})"
            )
        if head in ("deterministic_eval_fault", "inner_deterministic_eval_fault"):
            return (
                "the 0-token deterministic evaluation pipeline degraded into a fault state and "
                f"needs live host/harness inspection ({detail})"
            )
        if head in ("stalled_experiment_queue_zero_execution", "inner_stalled_experiment_queue"):
            return (
                "the evaluation queue is non-empty with zero active executions and no seat "
                f"advancing it ({detail})"
            )
        if head == "idle_units_with_queued_experiments":
            return (
                "queued experiment candidates are waiting while evaluation units sit idle without "
                f"an active launch ({detail})"
            )
        if head == "idle_units_with_inflight_explorer_grind":
            return (
                "evaluation units are sitting free with an empty queue while an Explorer seat "
                f"accumulates long single-turn tool or micro-slice churn ({detail})"
            )
        if head == "idle_hardware_empty_queue_explorer_grind":
            return (
                "all evaluation units have been sitting idle with an empty queue after #0 while "
                f"active Explorers remain mid-turn without submitting ({detail})"
            )
        if head == "experiment_queue_backlog_pressure":
            return (
                "the evaluation queue accumulated significant backlog pressure needing batch "
                f"co-leasing or queue triage ({detail})"
            )
        if head in ("zero_eval_burn_imbalance", "inner_zero_eval_burn"):
            return (
                "significant time or budget burned with zero formal evaluations completed "
                f"({detail})"
            )
        if head in ("off_node_idle_hardware_imbalance", "inner_process_imbalance"):
            return (
                "input-output structural imbalance detected (high off-node overhead, recent "
                f"evaluation hardware idling, or zero-diff retirement churn: {detail})"
            )
        if head == "low_host_disk_space":
            return f"host free disk space dropped below the safe waterline ({detail})"
        if head == "checker_turn_timeout":
            return f"a blind Checker review hit its wall-clock timeout and wrote a diagnostic summary ({detail})"
        readable_head = head.replace("_", " ")
        return f"{readable_head} ({detail})" if detail else readable_head
    if cleaned.startswith("<") and cleaned.endswith(">"):
        return cleaned
    return cleaned.replace("_", " ")


def _split_top_level_wake_reasons(raw_text: str) -> list[str]:
    """Split a comma-joined wake-reason string on top-level commas outside parentheses."""
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(raw_text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            if chunk := raw_text[start:idx].strip():
                parts.append(chunk)
            start = idx + 1
    if tail := raw_text[start:].strip():
        parts.append(tail)
    return parts


def _parse_wake_reason_token(raw_reason: str) -> tuple[str, str, str]:
    """Parse one wake token into `(inner_session_name, category_head, detail)`."""
    cleaned = raw_reason.strip()
    if not cleaned:
        return "", "", ""
    inner_name = ""
    body = cleaned
    if body.startswith("inner_session(") and "): " in body:
        prefix, rest = body.split("): ", 1)
        inner_name = prefix[len("inner_session(") :].strip()
        body = rest.strip()
    match = PARENTHETICAL_WAKE_RE.match(body)
    if match:
        return inner_name, match.group(1).lower(), match.group(2).strip()
    return inner_name, body, ""


def _extract_wake_detail_identity(detail: str) -> str:
    """Return a per-member dedup key from a parenthetical wake detail, or empty string if none."""
    if not detail:
        return ""
    first_tok = detail.split(",", 1)[0].strip()
    if first_tok.startswith("member="):
        return first_tok.removeprefix("member=").strip()
    if "=" not in first_tok and "/" in first_tok:
        return first_tok
    for segment in detail.split(","):
        cleaned = segment.strip()
        if cleaned.startswith("member="):
            return cleaned.removeprefix("member=").strip()
    return ""


def _deduplicate_wake_reason_groups(
    raw_reasons: Sequence[str],
) -> list[tuple[str, str, list[str]]]:
    """Group wake reasons by `(inner_name, category_head)` while deduplicating repeated members."""
    groups: dict[tuple[str, str], list[str]] = {}
    group_member_pos: dict[tuple[str, str], dict[str, int]] = {}
    order: list[tuple[str, str]] = []

    for raw in raw_reasons:
        inner_name, head, detail = _parse_wake_reason_token(raw)
        if not head:
            continue
        key = (inner_name, head)
        if key not in groups:
            groups[key] = []
            group_member_pos[key] = {}
            order.append(key)
        if not detail:
            continue
        entries = groups[key]
        member_key = _extract_wake_detail_identity(detail)
        if member_key:
            pos_map = group_member_pos[key]
            if member_key in pos_map:
                entries[pos_map[member_key]] = detail
            else:
                pos_map[member_key] = len(entries)
                entries.append(detail)
        elif detail not in entries:
            entries.append(detail)
    return [(inner_name, head, groups[(inner_name, head)]) for inner_name, head in order]


def _normalize_wake_reason_inputs(value: object) -> list[str]:
    """Normalize a string or sequence of wake reason tokens into individual trimmed strings."""
    val = normalize_prompt_value(value)
    if isinstance(val, str):
        return _split_top_level_wake_reasons(val)
    if isinstance(val, Sequence):
        tokens: list[str] = []
        for item in val:
            raw = str(item).strip()
            if not raw:
                continue
            tokens.extend(_split_top_level_wake_reasons(raw))
        return tokens
    return []


def summarize_wake_reasons_compact(value: object, empty: str = "routine check-in") -> str:
    """Return a compact category-aggregated tag summary for registers and prior check-in deltas."""
    tokens = _normalize_wake_reason_inputs(value)
    if not tokens:
        return empty
    grouped = _deduplicate_wake_reason_groups(tokens)
    parts: list[str] = []
    for inner_name, head, details in grouped:
        prefix = f"inner `{inner_name}`: " if inner_name else ""
        if head in WAKE_REASON_LABELS:
            parts.append(f"{prefix}{WAKE_REASON_LABELS[head]}")
            continue
        readable = head.replace("_", " ")
        if not details:
            parts.append(f"{prefix}{readable}")
        elif len(details) == 1:
            member_id = _extract_wake_detail_identity(details[0])
            suffix = f" ({member_id})" if member_id else f" ({details[0][:64]})"
            parts.append(f"{prefix}{readable}{suffix}")
        else:
            members = [m for d in details if (m := _extract_wake_detail_identity(d))]
            if members:
                shown = ", ".join(members[:3])
                more = f" +{len(members) - 3}" if len(members) > 3 else ""
                parts.append(f"{prefix}{readable} ({len(details)} seats: {shown}{more})")
            else:
                parts.append(f"{prefix}{readable} (x{len(details)})")
    return "; ".join(parts) if parts else empty


def format_human_wake_reasons(value: object, empty: str = "routine check-in") -> str:
    """Format wake trigger strings into category-deduplicated natural conversational English."""
    tokens = _normalize_wake_reason_inputs(value)
    if not tokens:
        return empty
    grouped = _deduplicate_wake_reason_groups(tokens)
    rendered: list[str] = []
    for inner_name, head, details in grouped:
        if not details:
            raw_token = f"inner_session({inner_name}): {head}" if inner_name else head
            item = format_single_wake_reason(raw_token)
            if item:
                rendered.append(item)
            continue
        if len(details) == 1:
            raw_token = (
                f"inner_session({inner_name}): {head}({details[0]})"
                if inner_name
                else f"{head}({details[0]})"
            )
            item = format_single_wake_reason(raw_token)
            if item:
                rendered.append(item)
            continue
        if head == "candidate_nodes_settled":
            merged_nodes = list(
                dict.fromkeys(
                    node.strip() for detail in details for node in detail.split(",") if node.strip()
                )
            )
            merged_detail = ",".join(merged_nodes)
        else:
            merged_detail = f"{len(details)}x: " + "; ".join(details)
        raw_token = (
            f"inner_session({inner_name}): {head}({merged_detail})"
            if inner_name
            else f"{head}({merged_detail})"
        )
        item = format_single_wake_reason(raw_token)
        if item:
            rendered.append(item)
    return format_human_list(rendered, empty=empty)


def format_human_pace_summary(value: object) -> str:
    """Format `pace_telemetry` or `node_spend` mappings as natural conversational English."""
    val = normalize_prompt_value(value)
    if not isinstance(val, Mapping) or not val:
        return format_human_scalar(val) if val else "no resource usage recorded yet"

    clauses: list[str] = []
    if "elapsed_seconds" in val:
        elapsed = val.get("elapsed_seconds")
        t_budget = val.get("time_budget_seconds")
        if t_budget is not None:
            clauses.append(f"{elapsed}s elapsed out of {t_budget}s time budget")
        else:
            clauses.append(f"{elapsed}s elapsed (unbounded time)")
    if "used_tokens" in val or "tokens" in val:
        toks = val.get("used_tokens", val.get("tokens"))
        tok_budget = val.get("token_budget")
        tok_txt = f"{toks:,}" if isinstance(toks, int) else str(toks)
        if tok_budget is not None:
            b_txt = f"{tok_budget:,}" if isinstance(tok_budget, int) else str(tok_budget)
            clauses.append(f"{tok_txt} / {b_txt} tokens used")
        else:
            clauses.append(f"{tok_txt} tokens used")
    if "used_cost_usd" in val or "cost_usd" in val:
        cost = val.get("used_cost_usd", val.get("cost_usd"))
        c_budget = val.get("cost_budget_usd")
        cost_txt = f"${cost:.4f}" if isinstance(cost, (int, float)) else str(cost)
        if c_budget is not None:
            cb_txt = f"${c_budget:.2f}" if isinstance(c_budget, (int, float)) else str(c_budget)
            clauses.append(f"{cost_txt} spent out of {cb_txt} budget")
        else:
            clauses.append(f"{cost_txt} spent")
    if "active_duration_seconds" in val:
        clauses.append(f"{val['active_duration_seconds']}s active work on this node")
    if "turns" in val:
        clauses.append(f"{val['turns']} turn(s)")
    if "experiment_units_total" in val:
        leased = val.get("experiment_units_leased", 0)
        total = val.get("experiment_units_total", 0)
        q_depth = val.get("experiment_queue_depth", 0)
        clauses.append(
            f"{leased}/{total} experiment unit(s) currently leased with {q_depth} item(s) queued"
        )
    if "desired_active_explorers" in val:
        clauses.append(f"{val['desired_active_explorers']} active explorer slot(s)")
    if clauses:
        return "; ".join(clauses)
    return format_human_kv(val)


def format_human_budget_summary(value: object) -> str:
    """Format `budget_status` or `spend_telemetry` mappings into readable human prose."""
    val = normalize_prompt_value(value)
    if not isinstance(val, Mapping) or not val:
        return "unbounded (no hard budget caps active)"

    clauses: list[str] = []
    if "combined_cost_usd" in val or "combined_tokens" in val:
        c_usd = val.get("combined_cost_usd", 0.0)
        c_tok = val.get("combined_tokens", 0)
        usd_s = f"${c_usd:.4f}" if isinstance(c_usd, (int, float)) else str(c_usd)
        tok_s = f"{c_tok:,}" if isinstance(c_tok, int) else str(c_tok)
        clauses.append(f"combined spend {usd_s} ({tok_s} tokens)")
    if "outer_cost_usd" in val or "managed_inner_cost_usd" in val:
        o_usd = val.get("outer_cost_usd", 0.0)
        i_usd = val.get("managed_inner_cost_usd", 0.0)
        o_s = f"${o_usd:.4f}" if isinstance(o_usd, (int, float)) else str(o_usd)
        i_s = f"${i_usd:.4f}" if isinstance(i_usd, (int, float)) else str(i_usd)
        clauses.append(f"outer supervision {o_s} vs managed inner runs {i_s}")
    if "workers_share_pct" in val and "oversight_share_pct" in val:
        kb_pct = val.get("knowledge_share_pct")
        if isinstance(kb_pct, (int, float)) and not isinstance(kb_pct, bool) and kb_pct > 0:
            clauses.append(
                f"work-vs-overhead split {val['workers_share_pct']}% workers / "
                f"{val['oversight_share_pct']}% oversight / {kb_pct}% knowledge"
            )
        else:
            clauses.append(
                f"work-vs-oversight split {val['workers_share_pct']}% workers / "
                f"{val['oversight_share_pct']}% oversight"
            )
    if "elapsed_seconds" in val and val.get("time_budget_seconds") is not None:
        rem_s = val.get("remaining_seconds")
        rem_clause = f" ({rem_s}s left)" if rem_s is not None else ""
        clauses.append(
            f"time {val['elapsed_seconds']}s / {val['time_budget_seconds']}s{rem_clause}"
        )
    if "used_tokens" in val and val.get("token_budget") is not None:
        u_t = val["used_tokens"]
        b_t = val["token_budget"]
        r_t = val.get("remaining_tokens")
        u_s = f"{u_t:,}" if isinstance(u_t, int) else str(u_t)
        b_s = f"{b_t:,}" if isinstance(b_t, int) else str(b_t)
        r_s = (
            f" ({r_t:,} left)"
            if isinstance(r_t, int)
            else (f" ({r_t} left)" if r_t is not None else "")
        )
        clauses.append(f"tokens {u_s} / {b_s}{r_s}")
    if val.get("cost_budget_usd") is not None:
        b_c = val["cost_budget_usd"]
        u_c = val.get("used_cost_usd")
        r_c = val.get("remaining_cost_usd")
        b_s = f"${b_c:.2f}" if isinstance(b_c, (int, float)) else str(b_c)
        if u_c is not None and r_c is not None:
            u_s = f"${u_c:.2f}" if isinstance(u_c, (int, float)) else str(u_c)
            r_s = f"${r_c:.2f}" if isinstance(r_c, (int, float)) else str(r_c)
            clauses.append(f"cost {u_s} / {b_s} ({r_s} left)")
        else:
            clauses.append(f"cost cap {b_s}")
    if clauses:
        return "; ".join(clauses)
    return format_human_kv(val)


def format_human_catalog_summary(value: object) -> str:
    """Render `comparison_catalog` rows into clear natural-language metric comparisons."""
    val = normalize_prompt_value(value)
    if not val:
        return "no comparable measurements recorded yet"
    if isinstance(val, str):
        return val
    if not isinstance(val, Sequence):
        return format_human_kv(val)

    summaries: list[str] = []
    for entry in val:
        if not isinstance(entry, Mapping):
            summaries.append(format_human_scalar(entry))
            continue
        if isinstance(omitted_n := entry.get("omitted_diagnostic_series"), int) and omitted_n > 0:
            brief_path = str(
                entry.get("frontier_brief_path") or "explorations/frontier_brief.md"
            ).strip()
            summaries.append(f"+{omitted_n} diagnostic series in `{brief_path}`")
            continue
        cond = entry.get("condition", "default")
        metric = entry.get("metric", "metric")
        unit = str(entry.get("unit") or "").strip()
        unit_s = f" {unit}" if unit else ""
        direction = entry.get("direction", "higher")
        base_v = entry.get("baseline_value")
        best_v = entry.get("best_value")
        best_id = entry.get("best_item_id", "?")
        if base_v is not None:
            base_clause = f"#0 baseline {base_v}{unit_s}"
        elif entry.get("baseline_settled"):
            base_clause = "not measured on #0"
        else:
            base_clause = "pending #0"
        if entry.get("best_is_reference"):
            best_suffix = " (reference)"
        elif entry.get("best_pending_confirmation"):
            best_suffix = " (pending confirmation)"
        else:
            best_suffix = ""
        best_clause = f"current best {best_v}{unit_s} on #{best_id}{best_suffix}"
        extras: list[str] = []
        floor = entry.get("strongest_floor")
        if isinstance(floor, Mapping):
            fl_label = floor.get("label", "external floor")
            fl_val = floor.get("value")
            fl_gap = entry.get("best_vs_floor_pct")
            gap_s = f" ({fl_gap:+.1f}% vs floor)" if isinstance(fl_gap, (int, float)) else ""
            extras.append(f"external floor {fl_label}={fl_val}{unit_s}{gap_s}")
        target = entry.get("strongest_target")
        if isinstance(target, Mapping):
            tg_label = target.get("label", "target")
            tg_val = target.get("value")
            tg_gap = entry.get("best_vs_target_pct")
            gap_s = f" ({tg_gap:+.1f}% vs target)" if isinstance(tg_gap, (int, float)) else ""
            extras.append(f"target {tg_label}={tg_val}{unit_s}{gap_s}")
        tail = f"; {', '.join(extras)}" if extras else ""
        summaries.append(
            f"`{cond} / {metric}` ({direction} is better): {base_clause}, {best_clause}{tail}"
        )
    return " | ".join(summaries)


def format_human_metrics_summary(value: object) -> str:
    """Format `target_metrics` or `measurements` lists in natural human language."""
    val = normalize_prompt_value(value)
    if not val:
        return "none recorded"
    if isinstance(val, str):
        return val
    if not isinstance(val, Sequence):
        return format_human_kv(val)

    items: list[str] = []
    for row in val:
        if not isinstance(row, Mapping):
            items.append(format_human_scalar(row))
            continue
        cond = row.get("condition", "default")
        metric = row.get("metric", "metric")
        unit = str(row.get("unit") or "").strip()
        unit_s = f" {unit}" if unit else ""
        if "expected_value" in row and row.get("expected_value") is not None:
            exp_v = row.get("expected_value")
            direction = row.get("direction", "")
            dir_s = f", {direction} better" if direction else ""
            rat = str(row.get("rationale") or "").strip()
            rat_s = f" ({rat})" if rat else ""
            items.append(f"`{cond} / {metric}` target {exp_v}{unit_s}{dir_s}{rat_s}")
        else:
            m_val = row.get("value")
            status = row.get("status", "valid")
            ev = str(row.get("evidence") or "").strip()
            ev_s = f" [from {ev}]" if ev else ""
            val_s = f"{m_val}{unit_s}" if m_val is not None else "null"
            items.append(f"`{cond} / {metric}` = {val_s} ({status}){ev_s}")
    return "; ".join(items)


def format_human_runs_summary(value: object) -> str:
    """Format active/queued experiment summaries or lease allocations without raw JSON."""
    val = normalize_prompt_value(value)
    if not val:
        return "none"
    if isinstance(val, str):
        return val
    if isinstance(val, Mapping):
        parts = [
            f"`{k}` -> {format_human_list(v, empty='none', code=True)}" for k, v in val.items()
        ]
        return "; ".join(parts) if parts else "none"
    if isinstance(val, Sequence):
        rows: list[str] = []
        for entry in val:
            if not isinstance(entry, Mapping):
                rows.append(format_human_scalar(entry))
                continue
            eid = entry.get("exploration_id", entry.get("id", "?"))
            name = entry.get("name", "")
            owner = entry.get("experimenter", entry.get("owner", ""))
            units = entry.get("units", entry.get("required_units"))
            elapsed = entry.get("elapsed_seconds")
            bits: list[str] = [f"#{eid}"]
            if name:
                bits.append(f"({name})")
            if owner:
                bits.append(f"on {owner}")
            if units is not None:
                u_txt = (
                    format_human_list(units, code=True)
                    if isinstance(units, Sequence) and not isinstance(units, str)
                    else f"{units} unit(s)"
                )
                bits.append(f"using {u_txt}")
            if elapsed is not None:
                bits.append(f"running {elapsed}s")
            rows.append(" ".join(bits))
        return "; ".join(rows) if rows else "none"
    return format_human_scalar(val)


def format_human_inner_snapshot(value: object) -> str:
    """Format an inner session runtime snapshot mapping into clear human prose."""
    val = normalize_prompt_value(value)
    if not val:
        return "no inner session snapshot available"
    if isinstance(val, str):
        return val
    if not isinstance(val, Mapping):
        return format_human_scalar(val)

    bits: list[str] = []
    name = val.get("session_name") or val.get("name") or val.get("session_directory")
    if name:
        bits.append(f"session `{name}`")
    state = val.get("status") or val.get("state") or val.get("host_state")
    if state:
        bits.append(f"status `{state}`")
    wf = val.get("workflow_name") or val.get("active_workflow")
    if wf:
        bits.append(f"running workflow `{wf}`")
    pid = val.get("host_pid") or val.get("pid")
    if pid is not None:
        bits.append(f"host PID {pid}")
    stop = val.get("stop_reason") or val.get("stop")
    if stop:
        bits.append(f"stop={format_human_kv(stop) if isinstance(stop, Mapping) else stop}")
    covered = {
        "session_name",
        "name",
        "session_directory",
        "status",
        "state",
        "host_state",
        "workflow_name",
        "active_workflow",
        "host_pid",
        "pid",
        "stop_reason",
        "stop",
    }
    extra = {k: v for k, v in val.items() if k not in covered and v not in (None, "", [], {})}
    if extra:
        bits.append(format_human_kv(extra))
    return ", ".join(bits) if bits else format_human_kv(val)


def format_human_inner_context(value: object) -> str:
    """Format `inner_context` (`O(1)` inner session summary) as natural prose + clean node bullets."""
    val = normalize_prompt_value(value)
    if not val:
        return "no inner session context collected yet"
    if isinstance(val, str):
        return val
    if not isinstance(val, Mapping):
        return format_human_scalar(val)

    lines: list[str] = []
    s_dir = val.get("session_directory")
    db_path = val.get("database_path")
    sh_dir = val.get("shared_directory")
    disk_gib = val.get("disk_free_gib")
    loc_bits: list[str] = []
    if s_dir:
        loc_bits.append(f"session root `{s_dir}`")
    if db_path:
        loc_bits.append(f"lineage DB `{db_path}`")
    if sh_dir:
        loc_bits.append(f"shared docs `{sh_dir}`")
    if disk_gib is not None:
        loc_bits.append(f"{disk_gib} GiB free disk")
    if loc_bits:
        lines.append("Locations: " + ", ".join(loc_bits) + ".")

    counts = val.get("counts")
    usage = val.get("usage")
    rotations = val.get("planned_context_rotations")
    kicks = val.get("kick_respawns")
    resets = val.get("stateful_role_resets")
    convs = val.get("agent_conversations")
    stat_bits: list[str] = []
    if isinstance(counts, Mapping) and counts:
        stat_bits.append("node counts: " + format_human_kv(counts))
    if isinstance(usage, Mapping) and usage:
        stat_bits.append("usage: " + format_human_kv(usage))
    if isinstance(rotations, Mapping) and rotations:
        stat_bits.append("context rotations: " + format_human_kv(rotations))
    if isinstance(kicks, Mapping) and kicks:
        stat_bits.append("kick respawns: " + format_human_kv(kicks))
    if isinstance(resets, Mapping) and resets:
        stat_bits.append("role resets: " + format_human_kv(resets))
    if isinstance(convs, Sequence) and not isinstance(convs, (str, bytes)) and convs:
        seg_entries: list[str] = []
        total_segs = 0
        for row in convs:
            if not isinstance(row, Mapping):
                continue
            m_name = str(row.get("member") or "").strip()
            seg_n = row.get("conversation_count")
            if m_name and isinstance(seg_n, int) and not isinstance(seg_n, bool) and seg_n > 0:
                total_segs += seg_n
                if seg_n >= 2 or len(convs) <= 6:
                    seg_entries.append(f"`{m_name}`={seg_n}")
        if total_segs > 0:
            seg_detail = f" ({', '.join(seg_entries[:8])})" if seg_entries else ""
            stat_bits.append(
                f"session segments: {total_segs} across {len(convs)} seat(s){seg_detail}"
            )
    if stat_bits:
        lines.append("Activity: " + "; ".join(stat_bits) + ".")

    nodes = val.get("active_or_recent_nodes") or val.get("nodes_summary")
    if isinstance(nodes, Sequence) and not isinstance(nodes, str) and nodes:
        recent = list(nodes)[-10:]
        node_bits: list[str] = []
        for n in recent:
            if isinstance(n, Mapping):
                nid = n.get("exploration_id", n.get("id", "?"))
                st = n.get("status", "?")
                nm = n.get("name", "")
                ws = n.get("code_workspace_path") or n.get("workspace_or_patch_path", "")
                node_dur = n.get("node_duration_seconds")
                exp_dur = n.get("experiment_seconds")
                dur_parts: list[str] = []
                if (
                    isinstance(node_dur, int | float)
                    and not isinstance(node_dur, bool)
                    and node_dur > 0
                ):
                    dur_parts.append(f"{round(node_dur)}s total")
                if (
                    isinstance(exp_dur, int | float)
                    and not isinstance(exp_dur, bool)
                    and exp_dur > 0
                ):
                    dur_parts.append(f"{round(exp_dur)}s eval")
                dur_s = f", {' / '.join(dur_parts)}" if dur_parts else ""
                ws_s = f", workspace=`{ws}`" if ws else ""
                node_bits.append(f"`#{nid}` ({nm or 'unnamed'}, {st}{dur_s}{ws_s})")
            else:
                node_bits.append(format_human_scalar(n))
        lines.append(
            f"Recent nodes (showing {len(recent)} of {len(nodes)}): " + "; ".join(node_bits) + "."
        )

    wd = val.get("recent_watchdog_reports") or val.get("watchdog_report_paths")
    if isinstance(wd, Sequence) and not isinstance(wd, str) and wd:
        wd_tail = list(wd)[-5:]
        lines.append(
            "Recent inner Watchdog reports: " + format_human_list(wd_tail, code=True) + "."
        )

    tr = val.get("all_transcript_paths")
    if isinstance(tr, Sequence) and not isinstance(tr, str) and tr:
        tr_tail = list(tr)[-6:]
        lines.append("Recent inner transcripts: " + format_human_list(tr_tail, code=True) + ".")

    return "\n  ".join(lines) if lines else format_human_kv(val)


def format_human_kv(value: object, empty: str = "none") -> str:
    """Format an arbitrary mapping into natural readable `key=value` prose without JSON braces."""
    val = normalize_prompt_value(value)
    if val is None or val == {} or val == []:
        return empty
    if isinstance(val, str):
        return val.strip() or empty
    if isinstance(val, Sequence):
        return format_human_list(val, empty=empty)
    if not isinstance(val, Mapping):
        return format_human_scalar(val)

    parts: list[str] = []
    for raw_k, raw_v in val.items():
        if raw_v in (None, "", [], {}):
            continue
        label = str(raw_k).replace("_", " ")
        if isinstance(raw_v, Mapping):
            v_txt = "(" + format_human_kv(raw_v, empty="") + ")"
        elif isinstance(raw_v, Sequence) and not isinstance(raw_v, (str, bytes)):
            v_txt = format_human_list(raw_v, empty="none", conjunction="")
        else:
            v_txt = format_human_scalar(raw_v)
        if v_txt and v_txt != "()":
            parts.append(f"{label}: {v_txt}")
    return ", ".join(parts) if parts else empty


def prompt_json_default(value: object) -> object:
    """Serialize Pydantic models, dataclasses, `Path`s, `Enum`s, and sets safely in Jinja `tojson`."""
    if isinstance(value, Undefined):
        value._fail_with_undefined_error()
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
