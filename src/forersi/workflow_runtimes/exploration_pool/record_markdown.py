# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic `record.md` rendering, knowledge-ref extraction, and header parsing.

Owns structured Markdown serialization and parsing for `ExplorationItem` records so `ExplorationPool`,
empirical dossiers, live knowledge disproof wakes, and read-only TUI node tabs share one canonical
layout independent of Pydantic domain model definitions in `models.py`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from forersi.workflow_runtimes.exploration_pool.models import (
    ExplorationItem,
    format_seconds,
    normalize_knowledge_ref_entry,
)
from forersi.workflow_runtimes.types import BASELINE_ID

__all__ = [
    "MAX_STRUCTURED_RECORD_BYTES",
    "ParsedExplorationRecord",
    "clip_record_lines_bytes",
    "format_knowledge_ref_label",
    "parse_exploration_record",
    "record_markdown",
    "resolve_item_knowledge_refs",
]

MAX_STRUCTURED_RECORD_BYTES = 8192
_RECORD_SUPPLEMENT_SEPARATOR = "\n\n---\n\n"
_RECORD_PROSE_SCALES: tuple[float, ...] = (1.0, 0.6, 0.38, 0.25)
_WORKSPACE_META_LINE_RE = re.compile(
    r"^([ \t]*- Workspace:[ \t]+)`[^\n`]+`[ \t]*$",
    flags=re.MULTILINE,
)
_KNOWLEDGE_REFS_META_LINE_RE = re.compile(
    r"^[ \t]*- Knowledge references:[ \t]+[^\n]*(?:\n|$)",
    flags=re.MULTILINE,
)
_EXPECTATION_RECONCILIATION_LINE_RE = re.compile(
    r"\n{1,2}Expectation vs actual: [^\n]*",
)
_PROSE_KNOWLEDGE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])/?(?:[A-Za-z0-9_.:-]++/)*?(?:(?:runtime|local)/)?knowledge/"
    r"[A-Za-z0-9_-]++(?:/[A-Za-z0-9_-]++(?:\.[A-Za-z0-9_-]++)*+)++"
)
_KNOWLEDGE_DISPROOF_CUE_RE = re.compile(
    r"(?:disprov|falsif|invalidat|contradict|outdated|supersed|counter-?evidence|"
    r"refut(?:e[ds]?|ing)\s+(?:the\s+)?(?:card|claim|prior|assumption|premise|knowledge/|it\b|this\b)|"
    r"(?:card|claim|prior|assumption|premise)\s+(?:is|was|were)\s+refuted|"
    r"narrow(?:s|ed|ing)?\s+(?:the\s+)?(?:card|claim|scope|applicability|premise|assumption|boundary|knowledge/)|"
    r"(?:card|claim|scope|applicability|premise|assumption)\s+(?:is|was|were|must\s+be|should\s+be)\s+narrowed|"
    r"证伪|推翻|反证|不成立|失效|过时|"
    r"收窄(?:了|该|此|原|旧)?\s*(?:卡|卡片|结论|前提|适用|范围|边界|knowledge/))",
    re.IGNORECASE,
)
_BACKTICK_RUN_RE = re.compile(r"`+")
_FENCE_MARKER_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_STRUCTURED_STATUS_LINE_RE = re.compile(
    r"^- Status: `(?:selecting|pending_confirmation|approved|rejected|exploring|"
    r"queued_for_experiment|experimenting|reference|retired|mature|blocked)`"
)
_STRUCTURED_SECTION_HEADINGS: frozenset[str] = frozenset(
    {
        "## Plan & Expectations",
        "## Progress & Experiment Log",
        "## Checker Official Conclusion & Expectation Reconciliation",
    }
)


@dataclass(frozen=True, slots=True)
class ParsedExplorationRecord:
    """Authoritative classification and `---` supplement split of an on-disk `record.md` file.

    `is_structured` is True when `record.md` is empty or its leading section was rendered by
    `ExplorationPool` (`record_markdown`), including shrunk headers (`...`) and sessions relocated
    across directories, hosts, or OS path formats. `supplement` carries any incremental notes
    stored below `---` when `is_structured` is True, or `""` for pre-structured hand-written
    `record.md` files.
    """

    is_structured: bool
    supplement: str = ""


def resolve_item_knowledge_refs(item: ExplorationItem) -> tuple[tuple[str, bool], ...]:
    """Collect deduplicated `(knowledge_path, is_disproved)` pairs across `knowledge_refs` and node notes.

    Single source of truth consumed by `record_markdown`, `dossier`,
    `sidecar-knowledge-live` instant disproof wakes, and TUI node views so both explicit
    `knowledge_refs` submissions and `knowledge/<category>/<slug>.md` paths cited or disproved in
    `causal_notes`, `branch_stop_reason`, `analysis_summary`, `probe_summary`, or `description`
    surface uniformly without modifying SQLite rows on read.
    """
    ordered: list[str] = []
    disproved_by_path: dict[str, bool] = {}

    def record_ref(path: str, is_disproved: bool) -> None:
        if not path:
            return
        if path not in disproved_by_path:
            ordered.append(path)
            disproved_by_path[path] = is_disproved
        elif is_disproved:
            disproved_by_path[path] = True

    for raw_ref in item.knowledge_refs:
        norm_path, explicit_disproved = normalize_knowledge_ref_entry(
            raw_ref,
            allow_bare_category=True,
        )
        record_ref(norm_path, explicit_disproved)

    for text_block, allow_prose_disproof in (
        (item.checker_conclusion or "", True),
        (item.causal_notes, True),
        (item.branch_stop_reason or "", True),
        (item.analysis_summary or "", True),
        (item.probe_summary, True),
        (item.description, False),
    ):
        if not text_block or "knowledge/" not in text_block.replace("\\", "/").lower():
            continue
        norm_block = text_block.replace("\\", "/")
        for clause in re.split(r"[\n;；。]+|\.\s+", norm_block):
            if "knowledge/" not in clause.lower():
                continue
            clause_disproved = allow_prose_disproof and bool(
                _KNOWLEDGE_DISPROOF_CUE_RE.search(clause)
            )
            for match in _PROSE_KNOWLEDGE_PATH_RE.finditer(clause):
                norm_path, explicit_disproved = normalize_knowledge_ref_entry(
                    match.group(0),
                    allow_bare_category=False,
                )
                record_ref(norm_path, explicit_disproved or clause_disproved)

    return tuple((path, disproved_by_path[path]) for path in ordered)


def format_knowledge_ref_label(
    path: str,
    is_disproved: bool,
    *,
    code: bool = True,
) -> str:
    """Format one normalized `knowledge/` card reference with an optional `(disproved)` tag."""
    base = f"`{path}`" if code else path
    return f"{base} (disproved)" if is_disproved else base


def _format_unit_suffix(unit: str) -> str:
    """Format `unit` without inserting a space before `%`."""
    clean = unit.strip()
    if not clean:
        return ""
    return clean if clean == "%" else f" {clean}"


def _format_item_expectation_reconciliation_line(item: ExplorationItem) -> str:
    """Format a factual side-by-side expected-vs-actual line for `record.md` when both exist."""
    if item.exploration_id == BASELINE_ID:
        return ""
    bits: list[str] = []
    if item.target_metrics and item.measurements:
        meas_by_key = {
            (m.condition.strip().lower(), m.metric.strip().lower()): m
            for m in item.measurements
            if m.value is not None and m.status != "failed"
        }
        for target in item.target_metrics:
            if target.expected_value is None:
                continue
            matched = meas_by_key.get(
                (target.condition.strip().lower(), target.metric.strip().lower())
            )
            if matched is None or matched.value is None:
                continue
            expected_v = float(target.expected_value)
            actual_v = float(matched.value)
            unit_txt = _format_unit_suffix(matched.unit or target.unit or "")
            raw_diff = actual_v - expected_v
            if abs(raw_diff) <= 1e-12:
                delta_tag = " (matched expected)"
            else:
                is_better = (raw_diff > 0.0) if target.direction == "higher" else (raw_diff < 0.0)
                verdict_word = "better" if is_better else "worse"
                if abs(expected_v) > 1e-12:
                    mag_pct = abs(raw_diff) / abs(expected_v) * 100.0
                    delta_tag = f" ({mag_pct:.1f}% {verdict_word} than expected)"
                else:
                    delta_tag = f" ({abs(raw_diff):g}{unit_txt} {verdict_word} than expected)"
            bits.append(
                f"`{target.condition}/{target.metric}` expected {expected_v:g}{unit_txt} -> "
                f"actual {actual_v:g}{unit_txt}{delta_tag}"
            )
            if len(bits) >= 3:
                break
    if item.expected_duration_seconds and item.experiment_duration_seconds is not None:
        exp_d = int(item.expected_duration_seconds)
        act_d = int(item.experiment_duration_seconds)
        if exp_d > 0:
            if act_d == exp_d:
                dur_tag = "on target"
            else:
                dur_pct = abs(act_d - exp_d) / exp_d * 100.0
                dur_word = "slower" if act_d > exp_d else "faster"
                dur_tag = f"{dur_pct:.0f}% {dur_word} than expected"
            bits.append(
                f"duration expected {format_seconds(exp_d)} -> actual {format_seconds(act_d)} "
                f"({dur_tag})"
            )
    if not bits:
        return ""
    return f"Expectation vs actual: {'; '.join(bits)}."


def _format_inline_code(text: str) -> str:
    """Wrap `text` in a CommonMark inline code span safely escaping any embedded backticks."""
    max_run = max((len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(text)), default=0)
    delim = "`" * (max_run + 1)
    if text and (
        text.startswith("`")
        or text.endswith("`")
        or (text.startswith(" ") and text.endswith(" ") and text.strip())
    ):
        return f"{delim} {text} {delim}"
    return f"{delim}{text}{delim}"


def _format_fenced_code(text: str, lang: str = "sh") -> str:
    """Wrap `text` in a backtick code fence longer than any backtick run inside `text`."""
    max_run = max((len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(text)), default=0)
    fence = "`" * max(3, max_run + 1)
    return f"{fence}{lang}\n{text}\n{fence}"


def _advance_fence_state(
    line: str,
    open_fence: tuple[str, int] | None,
) -> tuple[str, int] | None:
    """Update CommonMark fenced-code-block state `(fence_char, fence_len)` across one line."""
    match = _FENCE_MARKER_RE.match(line)
    if match is None:
        return open_fence
    marker = match.group(1)
    trailing = match.group(2)
    fence_char = marker[0]
    fence_len = len(marker)
    if open_fence is None:
        if fence_char == "`" and "`" in trailing:
            return None
        return (fence_char, fence_len)
    if fence_char == open_fence[0] and fence_len >= open_fence[1] and not trailing.strip():
        return None
    return open_fence


def _open_fence_marker(text: str) -> str | None:
    """Return the closing fence string if `text` ends inside an unclosed fenced code block."""
    open_fence: tuple[str, int] | None = None
    for line in text.splitlines():
        open_fence = _advance_fence_state(line, open_fence)
    if open_fence is None:
        return None
    return open_fence[0] * open_fence[1]


def _unclosed_inline_backtick_run(text: str) -> str:
    """Return the opening backtick delimiter if the trailing non-fenced text has an unclosed code span."""
    open_fence: tuple[str, int] | None = None
    tail_lines: list[str] = []
    for line in text.splitlines():
        prev_fence = open_fence
        open_fence = _advance_fence_state(line, open_fence)
        if prev_fence is None and open_fence is None:
            tail_lines.append(line)
        else:
            tail_lines.clear()
    if open_fence is not None or not tail_lines:
        return ""
    segment = "\n".join(tail_lines)
    open_len: int | None = None
    for match in _BACKTICK_RUN_RE.finditer(segment):
        run_len = len(match.group(0))
        if open_len is None:
            open_len = run_len
        elif run_len == open_len:
            open_len = None
    return "`" * open_len if open_len is not None else ""


def _trim_utf8_prefix(text: str, *, max_bytes: int) -> str:
    """Trim `text` at a UTF-8 and natural punctuation/word boundary within `max_bytes` bytes."""
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text.rstrip()
    clipped = raw[:max_bytes].decode("utf-8", errors="ignore").rstrip()
    for sep in ("\n", "。", ". ", "；", "; ", "，", ", ", " "):
        cut = clipped.rfind(sep)
        if cut >= len(clipped) // 2:
            clipped = clipped[: cut + (1 if sep in ("。", "；", "，") else 0)].rstrip()
            break
    return clipped


def _clip_prose_bytes(
    text: str,
    *,
    max_bytes: int,
    strip_bold: bool = True,
) -> str:
    """Bound `text` cleanly within `max_bytes` UTF-8 bytes, closing open fences and inline backticks."""
    cleaned = (text.replace("**", "") if strip_bold else text).strip()
    raw = cleaned.encode("utf-8")
    if len(raw) <= max_bytes:
        if strip_bold and (open_fence := _open_fence_marker(cleaned)) is not None:
            fence_close = f"\n{open_fence}"
            if len(raw) + len(fence_close.encode("utf-8")) <= max_bytes:
                return f"{cleaned}{fence_close}"
        else:
            return cleaned

    budget = max(1, max_bytes - 3)
    for _ in range(3):
        clipped = _trim_utf8_prefix(cleaned, max_bytes=budget)
        if strip_bold:
            lines = clipped.splitlines()
            while len(lines) > 1 and lines[-1].lstrip().startswith("#"):
                lines.pop()
            clipped = "\n".join(lines).rstrip()
        open_fence = _open_fence_marker(clipped) if strip_bold else None
        inline_close = (
            _unclosed_inline_backtick_run(clipped) if (strip_bold and open_fence is None) else ""
        )
        if open_fence is not None:
            suffix = f"\n{open_fence}\n..."
        elif inline_close:
            suffix = f"{inline_close}..."
        else:
            suffix = "..."
        candidate = f"{clipped}{suffix}"
        if len(candidate.encode("utf-8")) <= max_bytes:
            return candidate
        budget = max(1, max_bytes - len(suffix.encode("utf-8")))

    fallback_budget = max(1, max_bytes - 3)
    fallback = raw[:fallback_budget].decode("utf-8", errors="ignore").rstrip()
    return f"{fallback}..." if max_bytes >= 3 else fallback


def clip_record_lines_bytes(text: str, *, max_bytes: int = MAX_STRUCTURED_RECORD_BYTES) -> str:
    """Guarantee rendered `record.md` stays within `max_bytes` while preserving long single lines and closing fences."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    kept: list[str] = []
    used = 0
    open_fence: tuple[str, int] | None = None
    for line in text.splitlines():
        next_fence = _advance_fence_state(line, open_fence)
        line_bytes = len(line.encode("utf-8")) + 1
        close_fence_bytes = (next_fence[1] + 1) if next_fence is not None else 0
        # Reserve space for closing fence (if open) + `\n...\n` (or `...\n`).
        if used + line_bytes + close_fence_bytes + 5 > max_bytes:
            current_close_bytes = (open_fence[1] + 1) if open_fence is not None else 0
            remaining = max_bytes - used - current_close_bytes - 4
            is_fence_line = _FENCE_MARKER_RE.match(line) is not None
            if (not kept or remaining >= 48) and remaining >= 4 and not is_fence_line:
                if open_fence is None:
                    clipped_line = _clip_prose_bytes(line, max_bytes=remaining + 3)
                    kept.append(clipped_line)
                    return "\n".join(kept).rstrip() + "\n"
                clipped_line = _trim_utf8_prefix(line, max_bytes=max(1, remaining - 1))
                if clipped_line:
                    kept.append(clipped_line)
            break
        kept.append(line)
        used += line_bytes
        open_fence = next_fence
    if open_fence is not None:
        kept.append(open_fence[0] * open_fence[1])
    kept.append("...")
    result = "\n".join(kept).rstrip() + "\n"
    if len(result.encode("utf-8")) <= max_bytes:
        return result
    return _clip_prose_bytes(result, max_bytes=max(4, max_bytes - 1)) + "\n"


def _render_record_markdown_at_scale(item: ExplorationItem, *, scale: float) -> str:
    """Render `item`'s structured `record.md` sections at proportional prose budget `scale`."""
    eid_label = f"#{item.exploration_id}" if item.exploration_id is not None else "Draft"
    clean_title = item.name.replace("**", "").strip()
    lead_desc = _clip_prose_bytes(item.description, max_bytes=max(160, round(620 * scale)))

    status = "blocked" if item.cleanup_pending else item.status
    if status == "mature" and item.exploration_id == BASELINE_ID:
        status_clause = "`mature` (baseline anchor)"
    elif status == "reference":
        status_clause = "`reference` (preserved reference anchor)"
    else:
        status_clause = f"`{status}`"

    parents_txt = (
        ", ".join(f"`#{pid}`" for pid in item.parent_exploration_ids)
        if item.parent_exploration_ids
        else "none (root baseline)"
    )
    primary_parent = item.parent_exploration_ids[0] if item.parent_exploration_ids else None
    parent_notes: list[str] = []
    if item.provisioned_from_parent_id and (
        len(item.parent_exploration_ids) > 1 or item.provisioned_from_parent_id != primary_parent
    ):
        parent_notes.append(f"provisioned from `#{item.provisioned_from_parent_id}`")
    if item.reused_from:
        parent_notes.append(f"reused from `{item.reused_from}`")
    parent_suffix = f" ({'; '.join(parent_notes)})" if parent_notes else ""

    meta_lines = [
        f"- Status: {status_clause}",
        f"- Parents: {parents_txt}{parent_suffix}",
    ]
    if item.mechanism_family:
        meta_lines.append(f"- Mechanism family: `{item.mechanism_family}`")
    if item.code_workspace_path:
        meta_lines.append(f"- Workspace: `{item.code_workspace_path}`")
    if item.external_refs:
        ref_cap = 6 if scale >= 0.9 else (4 if scale >= 0.5 else 2)
        refs_txt = ", ".join(f"`{ref}`" for ref in item.external_refs[:ref_cap])
        more_refs = (
            f" (+{len(item.external_refs) - ref_cap} more)"
            if len(item.external_refs) > ref_cap
            else ""
        )
        meta_lines.append(f"- External references: {refs_txt}{more_refs}")
    resolved_kb_refs = resolve_item_knowledge_refs(item)
    if resolved_kb_refs:
        kb_cap = 6 if scale >= 0.9 else (4 if scale >= 0.5 else 2)
        kb_txt = ", ".join(
            format_knowledge_ref_label(path, is_disproved)
            for path, is_disproved in resolved_kb_refs[:kb_cap]
        )
        more_kb = (
            f" (+{len(resolved_kb_refs) - kb_cap} more)" if len(resolved_kb_refs) > kb_cap else ""
        )
        meta_lines.append(f"- Knowledge references: {kb_txt}{more_kb}")
    norm_analysis = " ".join((item.analysis_summary or "").split())
    norm_stop = " ".join((item.branch_stop_reason or "").split())
    if norm_stop and norm_stop != norm_analysis:
        meta_lines.append(
            f"- Stop reason: {_clip_prose_bytes(norm_stop, max_bytes=max(120, round(280 * scale)))}"
        )

    blocks: list[str] = [
        f"# {eid_label}: {clean_title}",
        "\n".join(meta_lines),
    ]

    plan_parts = ["## Plan & Expectations", lead_desc]
    if item.expected_outcome:
        plan_parts.append(
            f"Expected outcome: {_clip_prose_bytes(item.expected_outcome, max_bytes=max(120, round(360 * scale)))}"
        )
    if item.target_metrics:
        target_cap = 6 if scale >= 0.9 else (4 if scale >= 0.5 else 3)
        target_line_budget = max(140, round(300 * scale))
        t_lines: list[str] = []
        for target in item.target_metrics[:target_cap]:
            exp_txt = (
                f"expected {target.expected_value:g}"
                if target.expected_value is not None
                else "baseline anchor"
            )
            unit_txt = f" {target.unit}" if target.unit else ""
            raw_target = (
                f"- Target {_format_inline_code(f'{target.condition} / {target.metric}')}: "
                f"{exp_txt}{unit_txt} (`{target.direction}` is better)"
            )
            t_lines.append(_clip_prose_bytes(raw_target, max_bytes=target_line_budget))
        if len(item.target_metrics) > target_cap:
            t_lines.append(
                f"- (+{len(item.target_metrics) - target_cap} more declared target metrics)"
            )
        plan_parts.append("\n".join(t_lines))
    if item.expected_duration_seconds:
        plan_parts.append(f"Expected runtime: {format_seconds(item.expected_duration_seconds)}")
    blocks.append("\n\n".join(plan_parts))

    explorer_results = item.results_for_viewer("explorer")
    has_progress = bool(
        item.probe_command
        or item.probe_summary
        or item.experiment_spec
        or item.experiment_commands
        or explorer_results
        or item.measurements
        or item.experiment_summary
        or item.analysis_summary
        or item.causal_notes
    )
    if has_progress:
        prog_parts = ["## Progress & Experiment Log"]
        if item.probe_command:
            cmd_txt = _clip_prose_bytes(
                item.probe_command,
                max_bytes=max(110, round(320 * scale)),
                strip_bold=False,
            )
            prog_parts.append(
                _format_fenced_code(cmd_txt, "sh")
                if "\n" in cmd_txt
                else f"Local check: {_format_inline_code(cmd_txt)}"
            )
        if item.probe_summary:
            prog_parts.append(
                _clip_prose_bytes(item.probe_summary, max_bytes=max(140, round(480 * scale)))
            )
        if item.experiment_spec:
            prog_parts.append(
                f"Verification question: {_clip_prose_bytes(item.experiment_spec, max_bytes=max(120, round(460 * scale)))}"
            )
        if item.experiment_commands:
            cmds_txt = _clip_prose_bytes(
                "\n".join(item.experiment_commands[:4]),
                max_bytes=max(110, round(320 * scale)),
                strip_bold=False,
            )
            prog_parts.append(_format_fenced_code(cmds_txt, "sh"))
        if explorer_results:
            res_cap = 6 if scale >= 0.5 else 4
            metric_cap = 8 if scale >= 0.6 else 5
            res_line_budget = max(180, round(460 * scale))
            r_lines: list[str] = []
            for rec in explorer_results[:res_cap]:
                bits: list[str] = []
                if rec.metrics:
                    metric_items = list(rec.metrics.items())
                    metric_str = ", ".join(f"{k}={v:g}" for k, v in metric_items[:metric_cap])
                    if len(metric_items) > metric_cap:
                        metric_str += f" (+{len(metric_items) - metric_cap} more)"
                    bits.append("metrics: " + metric_str)
                if rec.checks:
                    check_items = list(rec.checks.items())
                    check_str = ", ".join(
                        f"{k}={'pass' if ok else 'fail'}" for k, ok in check_items[:metric_cap]
                    )
                    if len(check_items) > metric_cap:
                        check_str += f" (+{len(check_items) - metric_cap} more)"
                    bits.append("checks: " + check_str)
                if rec.elapsed_seconds is not None:
                    bits.append(f"elapsed: {rec.elapsed_seconds:.1f}s")
                if rec.summary:
                    bits.append(
                        _clip_prose_bytes(rec.summary, max_bytes=max(80, round(180 * scale)))
                    )
                if rec.artifacts:
                    art_txt = ", ".join(
                        _format_inline_code(
                            _clip_prose_bytes(
                                p,
                                max_bytes=max(48, round(80 * scale)),
                                strip_bold=False,
                            )
                        )
                        for p in rec.artifacts[:3]
                    )
                    bits.append(f"artifacts: {art_txt}")
                label_tag = f"{rec.label} | early_stopped" if rec.early_stopped else rec.label
                raw_res = f"- Result {_format_inline_code(f'[{label_tag}]')}: {'; '.join(bits) or 'recorded'}"
                r_lines.append(_clip_prose_bytes(raw_res, max_bytes=res_line_budget))
            if len(explorer_results) > res_cap:
                r_lines.append(
                    f"- (+{len(explorer_results) - res_cap} more objective experiment results in `lineage.sqlite3`)"
                )
            prog_parts.append("\n".join(r_lines))
        if item.measurements:
            meas_cap = 6 if scale >= 0.5 else 4
            meas_line_budget = max(140, round(320 * scale))
            m_lines: list[str] = []
            for m in item.measurements[:meas_cap]:
                val_txt = (
                    "no value"
                    if m.value is None
                    else f"{m.value:g}{f' {m.unit}' if m.unit else ''}"
                )
                p_clause = (
                    f", parent #{m.parents[0].exploration_id}: {m.parents[0].value:g}"
                    if m.parents
                    else ""
                )
                ev_clause = (
                    f", evidence: {_format_inline_code(_clip_prose_bytes(m.evidence, max_bytes=max(48, round(80 * scale)), strip_bold=False))}"
                    if m.evidence
                    else ""
                )
                raw_meas = (
                    f"- Measured {_format_inline_code(f'{m.condition} / {m.metric}')}: "
                    f"{val_txt} (`{m.status}`{p_clause}{ev_clause})"
                )
                m_lines.append(_clip_prose_bytes(raw_meas, max_bytes=meas_line_budget))
            if len(item.measurements) > meas_cap:
                m_lines.append(
                    f"- (+{len(item.measurements) - meas_cap} more measurements in `lineage.sqlite3`)"
                )
            prog_parts.append("\n".join(m_lines))
        if item.experiment_summary:
            prog_parts.append(
                f"Experimenter summary: {_clip_prose_bytes(item.experiment_summary, max_bytes=max(180, round(480 * scale)))}"
            )
        if item.analysis_summary:
            prog_parts.append(
                f"Explorer process note: {_clip_prose_bytes(item.analysis_summary, max_bytes=max(200, round(600 * scale)))}"
            )
        norm_causal = " ".join(item.causal_notes.split())
        if norm_causal and norm_causal not in (norm_analysis, norm_stop):
            causal_clean = item.causal_notes.replace("**", "").strip()
            has_card_or_profile_ref = (
                "knowledge/" in causal_clean
                or ".md" in causal_clean
                or "target_profile" in causal_clean
            )
            causal_budget = (
                max(480, round(3600 * scale))
                if has_card_or_profile_ref
                else max(360, round(2000 * scale))
            )
            prog_parts.append(_clip_prose_bytes(causal_clean, max_bytes=causal_budget))
        blocks.append("\n\n".join(prog_parts))

    has_checker_section = bool(
        item.checker_conclusion or item.checker_name or item.reusable_contributions
    )
    if has_checker_section:
        chk_parts = ["## Checker Official Conclusion & Expectation Reconciliation"]
        if recon_line := _format_item_expectation_reconciliation_line(item):
            chk_parts.append(recon_line)
        official_verdict = (item.checker_conclusion or "").strip()
        if official_verdict:
            chk_parts.append(
                _clip_prose_bytes(official_verdict, max_bytes=max(240, round(720 * scale)))
            )
        elif item.checker_name:
            chk_parts.append(
                _clip_prose_bytes(
                    item.branch_stop_reason or f"Reviewed by {item.checker_name}.",
                    max_bytes=max(180, round(480 * scale)),
                )
            )
        if item.reusable_contributions:
            contrib_txt = _clip_prose_bytes(
                "; ".join(item.reusable_contributions[:6]),
                max_bytes=max(120, round(320 * scale)),
            )
            chk_parts.append(f"- Reusable contributions: {contrib_txt}")
        blocks.append("\n\n".join(chk_parts))

    return "\n\n".join(blocks).rstrip() + "\n"


def record_markdown(
    item: ExplorationItem,
    *,
    max_bytes: int = MAX_STRUCTURED_RECORD_BYTES,
) -> str:
    """Deterministically render `item`'s structured human-readable `record.md` single source of truth."""
    rendered = ""
    for scale in _RECORD_PROSE_SCALES:
        rendered = _render_record_markdown_at_scale(item, scale=scale)
        if len(rendered.encode("utf-8")) <= max_bytes:
            return rendered
    return clip_record_lines_bytes(rendered, max_bytes=max_bytes)


def _canonicalize_structured_record_head(text: str) -> str:
    """Normalize line endings, volatile `- Workspace:` paths, `- Knowledge references:`, and reconciliation lines."""
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n")
    normalized = _KNOWLEDGE_REFS_META_LINE_RE.sub("", normalized)
    normalized = _EXPECTATION_RECONCILIATION_LINE_RE.sub("", normalized).rstrip("\n")
    return _WORKSPACE_META_LINE_RE.sub(r"\1`<workspace>`", normalized)


def _is_structured_record_head(
    head_text: str,
    canonical_bases: Sequence[str],
) -> bool:
    """Return True when `head_text` matches any deterministic `record_markdown` scale tier or clip."""
    cleaned = _canonicalize_structured_record_head(head_text)
    for base in canonical_bases:
        if cleaned == base:
            return True
    if cleaned.endswith("..."):
        body = cleaned[:-4] if cleaned.endswith("\n...") else cleaned[:-3]
        fence_tail_match = re.search(r"\n(`{3,}|~{3,})$", body)
        unclosed_prefix = body[: fence_tail_match.start()] if fence_tail_match else None
        for base in canonical_bases:
            if len(body) >= 32 and base.startswith(body):
                return True
            if (
                unclosed_prefix is not None
                and len(unclosed_prefix) >= 32
                and base.startswith(unclosed_prefix)
            ):
                return True
    return False


def _looks_like_structured_record_head(
    head_text: str,
    item: ExplorationItem,
) -> bool:
    """Recognize ForeRSI's deterministic `record.md` header layout even from a prior revision."""
    cleaned = head_text.lstrip("\ufeff").replace("\r\n", "\n").strip()
    if not cleaned:
        return False
    lines = cleaned.splitlines()
    eid_prefix = f"# #{item.exploration_id}: " if item.exploration_id is not None else "# Draft: "
    if not lines[0].startswith(eid_prefix):
        return False
    if len(lines) < 4 or lines[1].strip():
        return False
    if not _STRUCTURED_STATUS_LINE_RE.match(lines[2]):
        return False
    if not lines[3].startswith("- Parents: "):
        return False
    open_fence: tuple[str, int] | None = None
    has_plan_section = False
    for line in lines[4:]:
        prev_fence = open_fence
        open_fence = _advance_fence_state(line, open_fence)
        if prev_fence is None and open_fence is None and line == "## Plan & Expectations":
            has_plan_section = True
    if open_fence is not None:
        return False
    return has_plan_section or cleaned.endswith("...")


def _iter_top_level_supplement_splits(text: str) -> list[int]:
    """Return left-to-right indices of `\\n\\n---\\n\\n` separators outside fenced code blocks."""
    splits: list[int] = []
    open_fence: tuple[str, int] | None = None
    offset = 0
    lines = text.splitlines(keepends=True)
    for idx, raw_line in enumerate(lines):
        line = raw_line.rstrip("\n")
        prev_fence = open_fence
        open_fence = _advance_fence_state(line, open_fence)
        if (
            prev_fence is None
            and open_fence is None
            and line == "---"
            and idx >= 2
            and idx + 2 < len(lines)
            and lines[idx - 1] == "\n"
            and lines[idx + 1] == "\n"
        ):
            sep_start = offset - 2
            if (
                text[sep_start : sep_start + len(_RECORD_SUPPLEMENT_SEPARATOR)]
                == _RECORD_SUPPLEMENT_SEPARATOR
            ):
                splits.append(sep_start)
        offset += len(raw_line)
    return splits


def parse_exploration_record(
    raw_text: str,
    item: ExplorationItem,
) -> ParsedExplorationRecord:
    """Classify `raw_text` as `ExplorationPool`-managed or legacy prose and split any `---` supplement.

    Called by `sqlite_store.sync_record_file` and
    `ui.tui.work_progress.panels.node_tabs.clean_inline_record_markdown` so structured-head
    recognition and supplement extraction live in one authoritative place independent of host
    workspace path moves, adaptive header shrinking, or a prior crash leaving `record.md` one
    revision behind SQLite. Pure function with zero disk or database mutations.
    """
    normalized = raw_text.lstrip("\ufeff").replace("\r\n", "\n")
    if not normalized.strip():
        return ParsedExplorationRecord(is_structured=True, supplement="")

    canonical_bases = tuple(
        _canonicalize_structured_record_head(_render_record_markdown_at_scale(item, scale=scale))
        for scale in _RECORD_PROSE_SCALES
    )
    if _is_structured_record_head(normalized, canonical_bases):
        return ParsedExplorationRecord(is_structured=True, supplement="")

    sep_len = len(_RECORD_SUPPLEMENT_SEPARATOR)
    search_end = len(normalized)
    while True:
        split_at = normalized.rfind(_RECORD_SUPPLEMENT_SEPARATOR, 0, search_end)
        if split_at < 0:
            break
        head_part = normalized[:split_at]
        if _is_structured_record_head(head_part, canonical_bases):
            supplement = normalized[split_at + sep_len :].strip()
            if supplement.endswith("\n..."):
                supplement = supplement[:-4].rstrip()
            return ParsedExplorationRecord(is_structured=True, supplement=supplement)
        search_end = split_at

    # Self-healing structural fallback: recognize a prior-revision ForeRSI-rendered structured head
    # (for example after a crash between SQLite COMMIT and `record.md` sync) without misclassifying
    # pre-structured hand-written prose files.
    for split_at in _iter_top_level_supplement_splits(normalized):
        head_part = normalized[:split_at]
        tail_part = normalized[split_at + sep_len :]
        if any(
            heading in tail_part
            for heading in (
                "\n## Progress & Experiment Log\n",
                "\n## Checker Official Conclusion & Expectation Reconciliation\n",
            )
        ):
            continue
        if _looks_like_structured_record_head(head_part, item):
            supplement = tail_part.strip()
            if supplement.endswith("\n..."):
                supplement = supplement[:-4].rstrip()
            return ParsedExplorationRecord(is_structured=True, supplement=supplement)

    if _looks_like_structured_record_head(normalized, item):
        return ParsedExplorationRecord(is_structured=True, supplement="")

    return ParsedExplorationRecord(is_structured=False, supplement="")
