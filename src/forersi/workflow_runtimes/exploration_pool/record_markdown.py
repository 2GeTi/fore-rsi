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
    r"(?:[A-Za-z0-9_./:-]*/)?(?:(?:runtime|local)/)?knowledge/"
    r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)+"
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


def _clip_prose_bytes(text: str, *, max_bytes: int) -> str:
    """Bound `text` cleanly within `max_bytes` UTF-8 bytes without bold markup or mid-char cuts."""
    cleaned = text.replace("**", "").strip()
    raw = cleaned.encode("utf-8")
    if len(raw) <= max_bytes:
        return cleaned
    budget = max(32, max_bytes - 4)
    clipped = raw[:budget].decode("utf-8", errors="ignore").rstrip()
    for sep in ("\n", "。", ". ", "；", "; ", "，", ", ", " "):
        cut = clipped.rfind(sep)
        if cut >= len(clipped) // 2:
            clipped = clipped[: cut + (1 if sep in ("。", "；", "，") else 0)].rstrip()
            break
    return f"{clipped}..."


def clip_record_lines_bytes(text: str, *, max_bytes: int = MAX_STRUCTURED_RECORD_BYTES) -> str:
    """Guarantee rendered `record.md` stays within `max_bytes` while closing any open code fence."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    kept: list[str] = []
    used = 0
    in_fence = False
    reserve = 24
    for line in text.splitlines():
        line_bytes = len(line.encode("utf-8")) + 1
        if used + line_bytes + (4 if in_fence else 0) + reserve > max_bytes:
            break
        kept.append(line)
        used += line_bytes
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
    if in_fence:
        kept.append("```")
    kept.append("...")
    return "\n".join(kept).rstrip() + "\n"


def _render_record_markdown_at_scale(item: ExplorationItem, *, scale: float) -> str:
    """Render `item`'s structured `record.md` sections at proportional prose budget `scale`."""
    eid_label = f"#{item.exploration_id}" if item.exploration_id is not None else "Draft"
    clean_title = item.name.replace("**", "").strip()
    lead_desc = _clip_prose_bytes(item.description, max_bytes=max(160, round(620 * scale)))

    status = "blocked" if item.cleanup_pending else item.status
    if status == "mature":
        if item.adopted_conditions:
            adopted_txt = ", ".join(f"`{c}`" for c in item.adopted_conditions)
            status_clause = f"`mature` (adopted: {adopted_txt})"
        elif item.exploration_id == BASELINE_ID:
            status_clause = "`mature` (baseline anchor)"
        else:
            status_clause = "`mature` (`adopted_conditions=[]` stepping stone)"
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
        t_lines: list[str] = []
        for target in item.target_metrics[:target_cap]:
            exp_txt = (
                f"expected {target.expected_value:g}"
                if target.expected_value is not None
                else "baseline anchor"
            )
            unit_txt = f" {target.unit}" if target.unit else ""
            t_lines.append(
                f"- Target `{target.condition} / {target.metric}`: "
                f"{exp_txt}{unit_txt} (`{target.direction}` is better)"
            )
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
            cmd_txt = _clip_prose_bytes(item.probe_command, max_bytes=max(110, round(320 * scale)))
            prog_parts.append(
                f"```sh\n{cmd_txt}\n```" if "\n" in cmd_txt else f"Local check: `{cmd_txt}`"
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
            )
            prog_parts.append(f"```sh\n{cmds_txt}\n```")
        if explorer_results:
            res_cap = 6 if scale >= 0.5 else 4
            r_lines: list[str] = []
            for rec in explorer_results[:res_cap]:
                bits: list[str] = []
                if rec.metrics:
                    bits.append(
                        "metrics: " + ", ".join(f"{k}={v:g}" for k, v in rec.metrics.items())
                    )
                if rec.checks:
                    bits.append(
                        "checks: "
                        + ", ".join(
                            f"{k}={'pass' if ok else 'fail'}" for k, ok in rec.checks.items()
                        )
                    )
                if rec.elapsed_seconds is not None:
                    bits.append(f"elapsed: {rec.elapsed_seconds:.1f}s")
                if rec.summary:
                    bits.append(
                        _clip_prose_bytes(rec.summary, max_bytes=max(80, round(180 * scale)))
                    )
                if rec.artifacts:
                    art_txt = ", ".join(
                        f"`{_clip_prose_bytes(p, max_bytes=max(48, round(80 * scale)))}`"
                        for p in rec.artifacts[:3]
                    )
                    bits.append(f"artifacts: {art_txt}")
                r_lines.append(f"- Result `[{rec.label}]`: {'; '.join(bits) or 'recorded'}")
            if len(explorer_results) > res_cap:
                r_lines.append(
                    f"- (+{len(explorer_results) - res_cap} more objective experiment results in `lineage.sqlite3`)"
                )
            prog_parts.append("\n".join(r_lines))
        if item.measurements:
            meas_cap = 6 if scale >= 0.5 else 4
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
                    f", evidence: `{_clip_prose_bytes(m.evidence, max_bytes=max(48, round(80 * scale)))}`"
                    if m.evidence
                    else ""
                )
                m_lines.append(
                    f"- Measured `{m.condition} / {m.metric}`: "
                    f"{val_txt} (`{m.status}`{p_clause}{ev_clause})"
                )
            if len(item.measurements) > meas_cap:
                m_lines.append(
                    f"- (+{len(item.measurements) - meas_cap} more measurements in `experiment_report.json`)"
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
                max(2400, round(4200 * scale))
                if has_card_or_profile_ref
                else max(900, round(2400 * scale))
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
    if cleaned.endswith("\n..."):
        body = cleaned[:-4]
        unclosed_prefix = body.removesuffix("\n```") if body.endswith("\n```") else None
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


def parse_exploration_record(
    raw_text: str,
    item: ExplorationItem,
) -> ParsedExplorationRecord:
    """Classify `raw_text` as `ExplorationPool`-managed or legacy prose and split any `---` supplement.

    Called by `sqlite_store.sync_record_file` and
    `ui.tui.work_progress.panels.node_tabs.clean_inline_record_markdown` so structured-head
    recognition and supplement extraction live in one authoritative place independent of host
    workspace path moves or adaptive header shrinking. Pure function with zero disk or database
    mutations.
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

    search_end = len(normalized)
    sep_len = len(_RECORD_SUPPLEMENT_SEPARATOR)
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

    return ParsedExplorationRecord(is_structured=False, supplement="")
