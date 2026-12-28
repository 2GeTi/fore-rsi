# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Typed exploration lineage models, deterministic `record.md` / `progress.md` rendering, and 1D spans.

Owns the `ExplorationSubmission`, `ExplorationItem`, and `SessionProgress` domain contracts,
deterministic `<3 KB` `record.md` and `progress.md` formatters, and non-overlapping 1D active-work
span interval algebra shared across `ExplorationPool` and runtime telemetry readers.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from textwrap import indent
from typing import Annotated, Literal
from urllib.parse import quote, unquote, urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    field_validator,
)
from rich.cells import cell_len

from forersi.workflow_runtimes.evaluation.report import (
    ExecutionMode,
    ExperimentMetricResult,
    MetricTarget,
    RetryEvaluationRecord,
    StageEvaluationRecord,
)
from forersi.workflow_runtimes.types import BASELINE_ID, RequiredText, SingleLineText

__all__ = [
    "ACTIVE_EXPLORATION_STATUSES",
    "EXPLORATIONS_DIR_NAME",
    "EXPLORATION_DB_FILENAME",
    "EXPLORATION_NAME_FIELD_DESCRIPTION",
    "EXPLORATION_RECORD_FILENAME",
    "MAX_EXPLORATION_NAME_CELLS",
    "MAX_STRUCTURED_RECORD_BYTES",
    "NODE_PREFIX_PATH_RE",
    "PROGRESS_FILENAME",
    "SETTLED_EXPLORATION_STATUSES",
    "ExecutionEfficiencySummary",
    "ExplorationItem",
    "ExplorationItemStatus",
    "ExplorationNameInput",
    "ExplorationSubmission",
    "ParsedExplorationRecord",
    "SessionProgress",
    "claim_uncovered_active_work_window",
    "clip_record_lines_bytes",
    "exploration_item_directory",
    "format_item_execution_efficiency",
    "format_minute_duration",
    "format_seconds",
    "latest_closed_overlap_end",
    "looks_like_local_file_path_description",
    "merge_closed_active_work_interval",
    "parse_exploration_record",
    "progress_markdown",
    "record_markdown",
    "summarize_evaluation_turnaround_telemetry",
    "summarize_execution_efficiency",
]

EXPLORATIONS_DIR_NAME = "explorations"
EXPLORATION_DB_FILENAME = "lineage.sqlite3"
EXPLORATION_RECORD_FILENAME = "record.md"
PROGRESS_FILENAME = "progress.md"
MAX_EXPLORATION_NAME_CELLS = 64
MAX_STRUCTURED_RECORD_BYTES = 8192
_RECORD_SUPPLEMENT_SEPARATOR = "\n\n---\n\n"
_RECORD_PROSE_SCALES: tuple[float, ...] = (1.0, 0.6, 0.38, 0.25)
_WORKSPACE_META_LINE_RE = re.compile(
    r"^([ \t]*- Workspace:[ \t]+)`[^\n`]+`[ \t]*$",
    flags=re.MULTILINE,
)
EXPLORATION_NAME_FIELD_DESCRIPTION = (
    "Natural everyday engineering title in the active task's language within 64 display cells "
    "(<= 32 Chinese characters or <= 64 English characters): for derived nodes, state plainly "
    "with ordinary verbs which parent `#ID` (or merged `#ID`s) this node builds on and what "
    "concrete change it makes (for example, 'Build on #12 to replace linear scan with hash join' "
    "or 'Merge #12 and #15 shard routing and zero-copy buffer' in the task's language; on `#0`, "
    "name the starting baseline), avoiding telegraphic abbreviations, verb-less noun piles, or "
    "ceremonial wrappers."
)

NODE_PREFIX_PATH_RE = re.compile(r"^#([A-Za-z0-9][A-Za-z0-9._-]*)[/\\](.+)$")

_WINDOWS_DRIVE_PATH_RE = re.compile(r"^[a-zA-Z]:[\\/]")
_OS_ABSOLUTE_PATH_RE = re.compile(
    r"^(?:/Users/[^/\s]+/|/home/[^/\s]+/|/root/|/tmp/|/export/|/var/folders/|/private/(?:tmp|var)/|"
    r"/mnt/[^/\s]+/|/workspace/|/workspaces/|/scratch/|/opt/|/srv/)"
)
_CJK_OR_FULLWIDTH_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_TO_CJK_GLUE_RE = re.compile(r"[A-Za-z]{2,}[\u4e00-\u9fff]")
_CJK_TO_ASCII_NON_VERSION_RE = re.compile(
    r"[\u4e00-\u9fff](?!v\d+(?:$|[./\\]))[A-Za-z]",
    flags=re.IGNORECASE,
)
_CJK_BEFORE_VERSION_RE = re.compile(
    r"([\u4e00-\u9fff]+)v\d+(?:$|[./\\])",
    flags=re.IGNORECASE,
)
_CJK_CLAUSE_PARTICLE_BEFORE_VERSION_RE = re.compile(
    r"(?:^(?:将|把|从|由|向|往|对|为|用|以|按|在)|"
    r"(?:入|出|为|成|到|至|往|于|进|回|给|自|向|上|下|见|化|掉|好|完)$)"
)
_CJK_VERB_BEFORE_VERSION_RE = re.compile(
    r"(?:优化|修复|修改|更新|新增|删除|移除|重构|重写|改写|改用|采用|引入|缓存|收敛|合并|合入|"
    r"拆分|融合|消除|避免|减少|降低|提升|提高|加速|简化|精简|向量化|并行化|支持|启用|调整|替换|"
    r"迁移|移入|切入|转入|写入|参见|详见)v\d+(?:$|[./\\])",
    flags=re.IGNORECASE,
)
_QUANTITATIVE_METRIC_TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)?(?:ms|us|ns|s|x|gb|mb|kb|tb|qps|tps|fps|bps|hz|%)",
    flags=re.IGNORECASE,
)
_CJK_PROSE_CONNECTOR_RE = re.compile(
    r"[\u4e00-\u9fff0-9A-Za-z](?:并|及|与|或|且|以|而|于|到|至|见|参见|详见)|"
    r"^(?:为|对|在|从|把|将|用|通过|借助|基于)[\u4e00-\u9fffA-Za-z0-9/]"
)
_CJK_PROSE_CLAUSE_RE = re.compile(
    r"(?:通过|消除|融合|减少|降低|提升|提高|加速|简化|精简|重写|重构|改写|改用|采用|引入|避免|"
    r"替换|合并|合入|移入|拆分|收敛|缓存|优化|修复|修改|更新|向量化|并行化|将.+?(?:降至|提升)|"
    r"使.+?(?:提升|降低))"
)
_API_ROUTE_SEGMENTS: frozenset[str] = frozenset(
    {
        "api",
        "v1",
        "v2",
        "v3",
        "v4",
        "users",
        "user",
        "data",
        "items",
        "export",
        "graphql",
        "rpc",
        "rest",
        "health",
        "metrics",
    }
)
_SESSION_RELATIVE_ROOT_DIRS: frozenset[str] = frozenset(
    {
        "shared",
        "explorations",
        "workspaces",
        "runtime",
        "artifacts",
        "subworkflows",
    }
)
_ENGLISH_PROSE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "of",
        "on",
        "onto",
        "or",
        "over",
        "the",
        "through",
        "to",
        "under",
        "via",
        "vs",
        "with",
        "within",
        "without",
    }
)
_UNAMBIGUOUS_LOCAL_PATH_PREFIXES: tuple[str, ...] = (
    "./",
    "../",
    "~/",
    "~\\",
    ".\\",
    "..\\",
    "file://",
)
_SENTENCE_PUNCTUATION_CHARS: tuple[str, ...] = (
    "`",
    '"',
    "'",
    ",",
    ";",
    "?",
    "!",
    "(",
    ")",
    "[",
    "]",
    "，",
    "。",
    "；",
    "？",
    "！",
    "：",
    "、",
    "（",
    "）",
    "【",
    "】",
)
_BARE_KNOWN_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        "makefile",
        "dockerfile",
        "cmakelists.txt",
        "record_draft.md",
        "spec_draft.md",
        "record.md",
        "experiment_report.md",
        "experiment_report.json",
        "target_profile.md",
        "experiment_runbook.md",
        "frontier_brief.md",
        "operator_intent.md",
    }
)
_KNOWN_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".adoc",
        ".arrow",
        ".asm",
        ".bash",
        ".bat",
        ".c",
        ".cc",
        ".cfg",
        ".cjs",
        ".conf",
        ".cpp",
        ".css",
        ".csv",
        ".cu",
        ".cuh",
        ".cxx",
        ".db",
        ".diff",
        ".doc",
        ".docx",
        ".err",
        ".feather",
        ".go",
        ".h",
        ".hh",
        ".hpp",
        ".htm",
        ".html",
        ".ini",
        ".ipynb",
        ".j2",
        ".java",
        ".jinja",
        ".jinja2",
        ".jl",
        ".js",
        ".json",
        ".jsonl",
        ".jsx",
        ".kt",
        ".log",
        ".lua",
        ".markdown",
        ".md",
        ".mjs",
        ".mlir",
        ".nim",
        ".onnx",
        ".org",
        ".out",
        ".parquet",
        ".patch",
        ".pdf",
        ".php",
        ".pl",
        ".ps1",
        ".pt",
        ".ptx",
        ".py",
        ".pyi",
        ".r",
        ".rb",
        ".rs",
        ".rst",
        ".s",
        ".safetensors",
        ".scala",
        ".scss",
        ".sh",
        ".sql",
        ".sqlite",
        ".sqlite3",
        ".swift",
        ".tex",
        ".toml",
        ".triton",
        ".ts",
        ".tsx",
        ".tsv",
        ".txt",
        ".xml",
        ".yaml",
        ".yml",
        ".zig",
        ".zsh",
    }
)


def looks_like_local_file_path_description(
    raw_description: str,
    *,
    search_roots: Sequence[Path] = (),
    node_roots: Mapping[str, Sequence[Path]] | None = None,
) -> bool:
    """Return `True` when `raw_description` is a bare local file path rather than a prose summary."""
    cleaned = raw_description.strip()
    if (
        len(cleaned) >= 2
        and cleaned[0] == cleaned[-1]
        and cleaned[0] in ("'", '"', "`")
        and cleaned[0] not in cleaned[1:-1]
    ):
        cleaned = cleaned[1:-1].strip()
    if not cleaned or "\n" in cleaned or "\r" in cleaned or "\x00" in cleaned or len(cleaned) > 512:
        return False

    lower = cleaned.lower()
    if lower.startswith(("http://", "https://")):
        return False
    is_file_uri = lower.startswith("file://")
    raw_path_text = _extract_file_uri_local_path(cleaned) if is_file_uri else cleaned
    node_prefix_match = None if is_file_uri else NODE_PREFIX_PATH_RE.match(raw_path_text)
    if raw_path_text not in ("", "/", "\\", ".", ".."):
        with suppress(OSError, ValueError):
            probes: list[Path] = []
            if node_prefix_match is not None:
                probes.extend(
                    _iter_node_prefix_probes(
                        node_prefix_match.group(1),
                        node_prefix_match.group(2),
                        search_roots=search_roots,
                        node_roots=node_roots,
                    )
                )
            candidate = Path(raw_path_text).expanduser()
            probes.append(candidate)
            if not candidate.is_absolute():
                probes.extend(root / candidate for root in search_roots)
            for probe in probes:
                if probe.exists() and probe.resolve() != Path(probe.anchor or "/"):
                    return True
            if (
                candidate.is_absolute()
                and not any(ch in cleaned for ch in _SENTENCE_PUNCTUATION_CHARS)
                and _is_within_any_search_root(candidate, search_roots)
                and not _is_whitespace_english_prose(cleaned, has_node_prefix=False)
            ):
                return True
    if is_file_uri:
        return bool(raw_path_text.strip("/\\"))

    if any(ch in cleaned for ch in _SENTENCE_PUNCTUATION_CHARS):
        return False

    has_node_prefix = node_prefix_match is not None
    has_unambiguous_local_prefix = (
        lower.startswith(_UNAMBIGUOUS_LOCAL_PATH_PREFIXES)
        or has_node_prefix
        or bool(_WINDOWS_DRIVE_PATH_RE.match(cleaned))
        or bool(_OS_ABSOLUTE_PATH_RE.match(cleaned))
    )
    normalized_slashes = cleaned.replace("\\", "/").rstrip("/")
    segments = [seg for seg in normalized_slashes.split("/") if seg]
    if not segments:
        return False
    last_segment = segments[-1]
    last_lower = last_segment.lower()

    if any(ch.isspace() for ch in cleaned):
        if not has_unambiguous_local_prefix:
            return False
        if _is_whitespace_english_prose(cleaned, has_node_prefix=has_node_prefix):
            return False
        return last_lower in _BARE_KNOWN_FILENAMES or _has_known_file_extension(last_segment)

    if lower in _BARE_KNOWN_FILENAMES or lower.rstrip("/\\") in _SESSION_RELATIVE_ROOT_DIRS:
        return True
    if segments[0].lower() in _SESSION_RELATIVE_ROOT_DIRS and len(segments) >= 2:
        return not (
            bool(_CJK_OR_FULLWIDTH_RE.search(cleaned))
            and _looks_like_cjk_technical_prose(cleaned, segments)
        )
    if has_unambiguous_local_prefix:
        if has_node_prefix and _CJK_OR_FULLWIDTH_RE.search(cleaned):
            tail_segments = segments[1:]
            if tail_segments and _looks_like_cjk_technical_prose(
                "/".join(tail_segments), tail_segments
            ):
                return False
        if last_lower in _BARE_KNOWN_FILENAMES or _has_known_file_extension(last_segment):
            return True
        return not has_node_prefix and not _CJK_OR_FULLWIDTH_RE.search(cleaned)
    if cleaned.startswith("/"):
        if len(segments) >= 2 and (
            last_lower in _BARE_KNOWN_FILENAMES or _has_known_file_extension(last_segment)
        ):
            return not (
                bool(_CJK_OR_FULLWIDTH_RE.search(cleaned))
                and _looks_like_cjk_technical_prose(cleaned, segments)
            )
        return False
    if last_lower in _BARE_KNOWN_FILENAMES or _has_known_file_extension(last_segment):
        return not (
            bool(_CJK_OR_FULLWIDTH_RE.search(cleaned))
            and _looks_like_cjk_technical_prose(cleaned, segments)
        )
    return False


def _has_known_file_extension(segment: str) -> bool:
    """Return `True` when `segment` has a non-empty stem and a real document/code/data extension."""
    dot_idx = segment.rfind(".")
    return dot_idx > 0 and segment[dot_idx:].lower() in _KNOWN_FILE_EXTENSIONS


def _extract_file_uri_local_path(uri_text: str) -> str:
    """Decode a `file://` URI into a local POSIX, UNC, or Windows drive filesystem path."""
    parsed = urlsplit(uri_text)
    path_text = unquote(parsed.path or "")
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return f"//{parsed.netloc}{path_text}"
    if len(path_text) >= 3 and path_text[0] == "/" and _WINDOWS_DRIVE_PATH_RE.match(path_text[1:]):
        return path_text[1:]
    return path_text


def _is_within_any_search_root(candidate: Path, search_roots: Sequence[Path]) -> bool:
    """Return `True` when absolute `candidate` is nested inside any configured `search_roots`."""
    cand_abs = Path(os.path.abspath(candidate))
    cand_resolved = candidate.resolve(strict=False)
    for root in search_roots:
        with suppress(OSError, ValueError):
            expanded = root.expanduser()
            root_abs = Path(os.path.abspath(expanded))
            if cand_abs != root_abs and cand_abs.is_relative_to(root_abs):
                return True
            root_resolved = expanded.resolve(strict=False)
            if cand_resolved != root_resolved and cand_resolved.is_relative_to(root_resolved):
                return True
    return False


def _is_whitespace_english_prose(cleaned: str, *, has_node_prefix: bool) -> bool:
    """Return `True` when a whitespace-containing string is a multi-word sentence rather than a spaced path."""
    if "%" in cleaned or ("#" in (cleaned[1:] if has_node_prefix else cleaned)):
        return True
    words = cleaned.split()
    if len(words) > 4:
        return True
    for tok in words[1:]:
        if tok.startswith(("/", "./", "../", "~/")):
            return True
    for tok in words[:-1]:
        tail = tok.replace("\\", "/").rsplit("/", 1)[-1]
        if tail.lower() in _BARE_KNOWN_FILENAMES or _has_known_file_extension(tail):
            return True
    if any(tok.lower() in _ENGLISH_PROSE_STOPWORDS for tok in words[1:-1]):
        return True
    return any(len(seg.split()) > 3 for seg in cleaned.replace("\\", "/").split("/") if seg)


def _looks_like_cjk_technical_prose(text: str, segments: Sequence[str]) -> bool:
    """Return `True` when a spaceless CJK string is technical narrative prose rather than a draft path."""
    if (
        _QUANTITATIVE_METRIC_TOKEN_RE.search(text)
        or _ASCII_TO_CJK_GLUE_RE.search(text)
        or _CJK_TO_ASCII_NON_VERSION_RE.search(text)
        or _CJK_VERB_BEFORE_VERSION_RE.search(text)
        or _CJK_PROSE_CONNECTOR_RE.search(text)
    ):
        return True
    for version_match in _CJK_BEFORE_VERSION_RE.finditer(text):
        cjk_prefix = version_match.group(1)
        if len(cjk_prefix) >= 5 or _CJK_CLAUSE_PARTICLE_BEFORE_VERSION_RE.search(cjk_prefix):
            return True
    if any(
        _CJK_CHAR_RE.search(segments[idx]) and not _CJK_CHAR_RE.search(segments[idx + 1])
        for idx in range(len(segments) - 1)
    ):
        return True
    if any(seg.lower() in _API_ROUTE_SEGMENTS for seg in segments[1:]) and _CJK_CHAR_RE.search(
        segments[0]
    ):
        return True
    total_cjk = 0
    cjk_segments = 0
    for seg in segments:
        stem = seg.rpartition(".")[0] if "." in seg else seg
        cjk_count = len(_CJK_CHAR_RE.findall(stem))
        if cjk_count > 0:
            cjk_segments += 1
            total_cjk += cjk_count
        if cjk_count > 10 or (cjk_count >= 5 and _CJK_PROSE_CLAUSE_RE.search(stem)):
            return True
    return total_cjk > 10 or (
        cjk_segments >= 2 and total_cjk >= 6 and _CJK_PROSE_CLAUSE_RE.search(text) is not None
    )


def _iter_node_prefix_probes(
    node_id: str,
    rel_subpath: str,
    *,
    search_roots: Sequence[Path],
    node_roots: Mapping[str, Sequence[Path]] | None,
) -> list[Path]:
    """Expand `#<node_id>/<rel_subpath>` against explicit node roots and workspace directories."""
    rel = Path(rel_subpath)
    if rel.is_absolute():
        return []
    probes: list[Path] = []
    if node_roots is not None:
        for n_root in node_roots.get(node_id, ()):
            probes.append(n_root / rel)
    prefix = f"{node_id}-"
    for s_root in search_roots:
        if s_root.name == node_id or s_root.name.startswith(prefix):
            probes.append(s_root / rel)
        with suppress(OSError):
            if not s_root.is_dir():
                continue
            direct = s_root / node_id
            if direct.is_dir():
                probes.append(direct / rel)
            for match_dir in s_root.glob(f"{node_id}-*"):
                if match_dir.is_dir():
                    probes.append(match_dir / rel)
            for sub_name in ("workspaces", "explorations"):
                sub_dir = s_root / sub_name
                if sub_dir.is_dir():
                    sub_direct = sub_dir / node_id
                    if sub_direct.is_dir():
                        probes.append(sub_direct / rel)
                    for match_dir in sub_dir.glob(f"{node_id}-*"):
                        if match_dir.is_dir():
                            probes.append(match_dir / rel)
    return probes


type ExplorationItemStatus = Literal[
    "pending_confirmation",
    "approved",
    "rejected",
    "exploring",
    "queued_for_experiment",
    "experimenting",
    "retired",
    "mature",
]

ACTIVE_EXPLORATION_STATUSES: frozenset[ExplorationItemStatus] = frozenset(
    {
        "pending_confirmation",
        "approved",
        "exploring",
        "queued_for_experiment",
        "experimenting",
    }
)

SETTLED_EXPLORATION_STATUSES: frozenset[ExplorationItemStatus] = frozenset(
    {
        "mature",
        "retired",
        "rejected",
    }
)


ExplorationNameInput = Annotated[
    SingleLineText,
    Field(max_length=160, description=EXPLORATION_NAME_FIELD_DESCRIPTION),
]


class ExplorationSubmission(BaseModel):
    """Proposed direction, parent references, and experiment specification submitted by an Explorer."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)

    name: SingleLineText = Field(
        max_length=160,
        description=EXPLORATION_NAME_FIELD_DESCRIPTION,
    )

    @field_validator("name")
    @classmethod
    def validate_card_name(cls, value: str) -> str:
        """Enforce `<= 64` display cells on node names so titles stay concise and readable."""
        width = cell_len(value)
        if width > MAX_EXPLORATION_NAME_CELLS:
            raise ValueError(
                f"Node `name` is {width} display cells ({value!r}); keep it <= {MAX_EXPLORATION_NAME_CELLS} "
                "display cells (at most 32 Chinese characters or 64 English characters), written "
                "as a natural everyday phrase in the task's language stating which `#ID` it "
                "builds on or merges and what concrete change it makes."
            )
        return value

    description: RequiredText = Field(
        description=(
            "Concise Markdown executive summary displayed at the top of `Work progress -> Proposal -> "
            "Proposal summary` (`方案说明`). For non-baseline nodes, state directly in 2-4 plain "
            "sentences: (1) the concrete bottleneck or correctness bug addressed and core mechanism "
            "change, (2) the expected quantitative net delta vs the strongest parent (and `#0`) plus "
            "concrete target value on the actual requested evaluation condition (`screen` or `full`, "
            "matching `target_metrics[i].expected_value`), and (3) the targeted sub-component's "
            "measured cost/loss ceiling from `target_profile.md`, diagnostic artifacts, or `<5-15s` "
            "probes bounding that prediction. `ExplorationPool` renders `record.md` deterministically "
            "from your structured submission fields."
        )
    )

    @field_validator("description")
    @classmethod
    def reject_bare_local_file_path_description(cls, value: str) -> str:
        """Reject bare local file paths mistakenly passed as proposal `description` prose."""
        if looks_like_local_file_path_description(value):
            raise ValueError(
                f"`description` looks like a bare local file path ({value!r}); pass the actual "
                "2-4 sentence proposal summary text directly instead of a path."
            )
        return value
    parent_exploration_ids: list[RequiredText] = Field(
        default_factory=list,
        description=(
            "Ordered direct parent IDs where `parent_exploration_ids[0]` is the primary parent "
            "whose checkout initializes the candidate workspace. The initial baseline has no parents."
        ),
    )
    code_workspace_path: RequiredText | None = Field(
        default=None,
        description="Absolute path of the source checkout, if one has been prepared.",
    )
    experiment_spec: RequiredText | None = Field(
        default=None,
        description=(
            "Experiment requirements and evaluation goal for the Experimenter (what to evaluate in "
            "code_workspace_path, target workload/conditions, configuration/entry points, and "
            "diagnostic or acceptance criteria); null when no experiment run is needed."
        ),
    )
    required_units: PositiveInt = Field(
        default=1,
        description="Number of units from experiment_resources.units required concurrently by the experiment.",
    )
    expected_duration_seconds: PositiveInt | None = Field(
        default=None,
        description=(
            "Optional pre-run wall-clock benchmark duration prediction in seconds declared by the "
            "Explorer for the requested evaluation round (preserved separately from scheduler "
            "runtime calibration)."
        ),
    )
    target_metrics: list[MetricTarget] = Field(
        default_factory=list,
        description="Canonical (condition, metric, unit, direction) targets declared for comparable runs.",
    )
    mechanism_family: str = Field(
        default="",
        max_length=120,
        description=(
            "Optional concise underlying mathematical representation or algorithmic family label "
            "illuminating mechanism diversity across the exploration frontier."
        ),
    )
    external_refs: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Optional external paper IDs, URLs, or cached repository/literature paths grounding "
            "this node's mechanism."
        ),
    )
    probe_command: str = Field(
        default="",
        description=(
            "Optional `<15s` local feasibility, call-chain, or capability + regression-boundary "
            "probe command executed off shared evaluation leases (leave empty on `#0` or pure "
            "architectural decoupling nodes when no numeric probe applies)."
        ),
    )
    probe_summary: str = Field(
        default="",
        description=(
            "Optional concise 1-3 sentence empirical summary of what the `<15s` probe verified on "
            "target and non-target regression boundaries (call-chain execution, sub-component sink "
            "share, intermediate observables, and parity checks)."
        ),
    )
    reusable_contributions: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Optional concise list of reusable assets left behind by this node (for any node, "
            "whether dedicated infrastructure or not, and whether promoted or retired), such as "
            "C/C++/CUDA/Rust rewrites, alternative algorithmic or mathematical formulations, "
            "decoupled modules, data/feature/placement pipelines, shared/ probes or evaluation "
            "scripts, or verified sub-stage findings with their paths."
        ),
    )

    @field_validator("mechanism_family")
    @classmethod
    def normalize_mechanism_family(cls, value: str) -> str:
        """Collapse whitespace so mechanism-family labels group cleanly across nodes."""
        return " ".join(value.split())

    @field_validator("probe_command", "probe_summary")
    @classmethod
    def strip_probe_fields(cls, value: str) -> str:
        """Strip outer whitespace from optional `<15s` probe command and observation text."""
        return value.strip()


class ExplorationItem(ExplorationSubmission):
    """Registered exploration graph node enriched with workflow status, measurements, and conclusions."""

    exploration_id: RequiredText | None = Field(
        default=None,
        description="Assigned by the exploration pool on registration, starting at '0'.",
    )
    task_revision_number: int | None = Field(
        default=None, ge=1, description="Task revision current at registration."
    )
    exploration_record_path: Literal["record.md"] = Field(
        default=EXPLORATION_RECORD_FILENAME,
        description="Path within the item's directory to its Markdown plan, design notes, experiments and conclusions.",
    )
    status: ExplorationItemStatus = "pending_confirmation"
    branch_stop_reason: RequiredText | None = Field(
        default=None,
        description="Why the workflow stopped this branch early, independent of the item's status.",
    )
    cleanup_pending: bool = False
    reused_from: SingleLineText | None = Field(
        default=None,
        description="Source `<session> #<id>` when adopted from a `--reference` session.",
    )
    required_parent_exploration_id: SingleLineText | None = Field(
        default=None,
        description="Assigned continuation parent ID that must remain in `parent_exploration_ids` across updates and retries.",
    )
    provisioned_from_parent_id: SingleLineText | None = Field(
        default=None,
        description="Actual parent or ancestor exploration ID whose checkout materialized this node's starting workspace.",
    )
    started_at_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Active session runtime in seconds when work on this node began.",
    )
    measured_at_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Active session runtime in seconds when the latest evaluation completed.",
    )
    completed_at_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Active session runtime in seconds when this node settled (`mature`, `retired`, `rejected`).",
    )
    active_work_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Cumulative active work seconds spent executing turns, experiments, and reviews on this node (excluding parked/suspended idle spans).",
    )
    active_work_started_at_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Active session runtime in seconds when an in-flight turn or experiment span began on this node, or None when idle/settled.",
    )
    evaluation_step: PositiveInt | None = Field(
        default=None,
        description="1-based completion order of the latest evaluation across the session.",
    )
    prior_stage_evaluations: list[StageEvaluationRecord] = Field(
        default_factory=list,
        description="Archived stage evaluations preserved across `advance_experiment` iterations.",
    )
    prior_retry_evaluations: list[RetryEvaluationRecord] = Field(
        default_factory=list,
        description="Archived attempt timings preserved across `retry_experiment` resets.",
    )
    experiment_commands: list[RequiredText] = Field(
        default_factory=list,
        description="Concrete shell commands constructed and executed by the Experimenter.",
    )
    estimated_seconds: PositiveInt | None = Field(
        default=None,
        description="Pre-run wall-clock runtime estimate in seconds determined by the Experimenter.",
    )
    experiment_duration_seconds: int | None = Field(
        default=None,
        ge=0,
        description="Measured wall-clock duration in seconds of the latest completed experiment run.",
    )
    experiment_unit_seconds: int | None = Field(
        default=None,
        ge=0,
        description="Measured resource-unit-seconds (`wall_seconds * leased_units`) of the latest completed run.",
    )
    execution_mode: ExecutionMode | None = Field(
        default=None,
        description="Execution launch mode ('hot_reload', 'warm_reuse', or 'cold_start') of the latest evaluation.",
    )
    topology_key: SingleLineText = Field(
        default="default",
        description="Service or build topology key ('default' when homogeneous) of the latest evaluation.",
    )
    startup_load_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Wall-clock startup/load seconds before active scoring on the latest evaluation.",
    )
    active_eval_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Wall-clock active benchmark evaluation seconds on the latest evaluation.",
    )
    profile_paths: list[RequiredText] = Field(
        default_factory=list,
        description="On-disk profiling, trace, or diagnostic artifact paths recorded on the latest evaluation.",
    )
    experiment_result: RequiredText | None = Field(
        default=None, description="The Experimenter's report for this evaluation."
    )
    experiment_summary: SingleLineText | None = Field(
        default=None, description="Short outcome label submitted with the experiment report."
    )
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)
    analysis_summary: RequiredText | None = None
    causal_notes: str = Field(
        default="",
        description=(
            "Concise post-run `actual vs expected` gap attribution from raw `artifacts/` (or "
            "falsification triad `mechanism / blocking physical premise / measured delta` when "
            "retiring), plus any disproved or narrowed `knowledge/<category>/<slug>.md` or "
            "`shared/target_profile.md` claim with primary counter-evidence."
        ),
    )
    adopted_conditions: list[SingleLineText] = Field(default_factory=list)
    workgroup_name: SingleLineText | None = None
    explorer_name: SingleLineText | None = None
    explorer_model: SingleLineText | None = None
    checker_name: SingleLineText | None = None
    checker_model: SingleLineText | None = None
    experimenter_name: SingleLineText | None = None
    experimenter_model: SingleLineText | None = None
    workflow_source: SingleLineText | None = None
    submitted_workspace_fingerprint: SingleLineText | None = Field(
        default=None,
        description="Deterministic content fingerprint captured when implementation was submitted.",
    )
    verified_workspace_fingerprint: SingleLineText | None = Field(
        default=None,
        description="Deterministic content fingerprint captured when the latest measurement settled.",
    )

    @field_validator("causal_notes")
    @classmethod
    def strip_causal_notes(cls, value: str) -> str:
        """Strip outer whitespace from post-run causal reconciliation and counter-evidence notes."""
        return value.strip()

    @property
    def adoptable_conditions(self) -> list[str]:
        """Return canonical condition names whose reported metrics are all `valid` and global-scoped.

        Consumed by `submit_next_action`, `CheckerAgent`, and reporting views so global
        condition-adopting `mature` promotions require aligned canonical measurements, while
        non-canonical or scoped ladder wins (`scope != 'global'`) promote with
        `adopted_conditions=[]` as orthogonal stepping stones.
        """
        if not self.experiment_result:
            return []
        valid: dict[str, bool] = {}
        for measurement in self.measurements:
            condition = measurement.condition
            is_canonical_valid = measurement.status == "valid" and (
                not measurement.scope or measurement.scope.strip().lower() == "global"
            )
            valid[condition] = valid.get(condition, True) and is_canonical_valid
        return [condition for condition, all_valid in valid.items() if all_valid]

    def drifted_during_measurement(self) -> bool:
        """Return True when settled measurements lack a verified fingerprint after a submitted tree."""
        return (
            self.verified_workspace_fingerprint is None
            and self.submitted_workspace_fingerprint is not None
            and not self.cleanup_pending
            and any(m.status in ("valid", "reference") for m in self.measurements)
        )

    def current_experiment_seconds(self) -> int:
        """Return measured wall-clock seconds of the active/latest round (with load+eval fallback)."""
        if (self.experiment_duration_seconds or 0) > 0:
            return int(self.experiment_duration_seconds or 0)
        span = float(self.startup_load_seconds or 0.0) + float(self.active_eval_seconds or 0.0)
        return max(1, round(span)) if span > 0.0 else 0

    def total_experiment_seconds(self) -> int:
        """Return cumulative measured benchmark wall-clock seconds across all stages and retries."""
        prior_stage_secs = sum(
            stage.effective_duration_seconds() for stage in self.prior_stage_evaluations
        )
        prior_retry_secs = sum(
            retry.duration_seconds
            for retry in self.prior_retry_evaluations
            if retry.duration_seconds > 0
        )
        return prior_stage_secs + prior_retry_secs + self.current_experiment_seconds()

    def total_experiment_unit_seconds(self) -> int:
        """Return cumulative measured resource-unit-seconds across all stages and retries."""
        unit_scale = max(1, self.required_units)
        prior_stage_units = sum(
            (
                stage.unit_seconds
                if stage.unit_seconds is not None and stage.unit_seconds > 0
                else stage.effective_duration_seconds() * unit_scale
            )
            for stage in self.prior_stage_evaluations
            if (stage.unit_seconds or stage.effective_duration_seconds()) > 0
        )
        prior_retry_units = sum(
            (
                retry.unit_seconds
                if retry.unit_seconds is not None and retry.unit_seconds > 0
                else retry.duration_seconds * unit_scale
            )
            for retry in self.prior_retry_evaluations
            if (retry.unit_seconds or retry.duration_seconds) > 0
        )
        current_secs = self.current_experiment_seconds()
        latest_units = (
            self.experiment_unit_seconds
            if self.experiment_unit_seconds is not None and self.experiment_unit_seconds > 0
            else current_secs * unit_scale
        )
        return prior_stage_units + prior_retry_units + max(0, latest_units)

    def node_lifespan_seconds(self, current_elapsed_seconds: float | None = None) -> int | None:
        """Return session-clock lifespan from node creation to settlement (or live clock)."""
        if self.started_at_seconds is None:
            return None
        if self.status in SETTLED_EXPLORATION_STATUSES:
            end_s = (
                self.completed_at_seconds
                if self.completed_at_seconds is not None
                else self.measured_at_seconds
            )
        else:
            end_s = (
                current_elapsed_seconds
                if current_elapsed_seconds is not None
                else self.measured_at_seconds
            )
        if end_s is None:
            return None
        raw_span = max(0.0, end_s - self.started_at_seconds)
        return max(1, round(raw_span)) if raw_span > 0.0 else 0

    def node_duration_seconds(self, current_elapsed_seconds: float | None = None) -> int | None:
        """Return active work seconds spent on this node, falling back to session lifespan for legacy rows.

        Always respects `total_experiment_seconds()` as the physical lower bound so externally
        relayed or fast-harness runs with explicit benchmark durations never under-report, while
        excluding idle/parked spans when `active_work_seconds` is tracked.
        """
        experiment_seconds = self.total_experiment_seconds()
        allows_live_open_span = (
            self.exploration_id == BASELINE_ID or self.status not in SETTLED_EXPLORATION_STATUSES
        )
        if self.active_work_seconds is not None:
            total_work = float(self.active_work_seconds)
            if (
                allows_live_open_span
                and self.active_work_started_at_seconds is not None
                and current_elapsed_seconds is not None
            ):
                total_work += max(
                    0.0, float(current_elapsed_seconds) - float(self.active_work_started_at_seconds)
                )
            work_secs = max(1, round(total_work)) if total_work > 0.0 else 0
            return max(experiment_seconds, work_secs)
        if (
            allows_live_open_span
            and self.active_work_started_at_seconds is not None
            and current_elapsed_seconds is not None
        ):
            live_delta = max(
                0.0, float(current_elapsed_seconds) - float(self.active_work_started_at_seconds)
            )
            work_secs = max(1, round(live_delta)) if live_delta > 0.0 else 0
            return max(experiment_seconds, work_secs)
        if (
            self.status in SETTLED_EXPLORATION_STATUSES
            and self.reused_from
            and self.started_at_seconds is None
        ):
            return experiment_seconds if experiment_seconds > 0 else None
        lifespan_secs = self.node_lifespan_seconds(current_elapsed_seconds)
        if lifespan_secs is not None:
            return max(experiment_seconds, lifespan_secs)
        return experiment_seconds if experiment_seconds > 0 else None


@dataclass(frozen=True, slots=True)
class ExecutionEfficiencySummary:
    """Session-wide `hot_reload / warm_reuse / cold_start` hit counts and load-vs-eval time split."""

    total_runs: int = 0
    hot_reload_runs: int = 0
    warm_reuse_runs: int = 0
    cold_start_runs: int = 0
    unclassified_runs: int = 0
    timed_runs: int = 0
    startup_load_seconds: float = 0.0
    active_eval_seconds: float = 0.0

    @property
    def warm_or_hot_runs(self) -> int:
        """Return runs avoiding cold service/weight reloads (`hot_reload + warm_reuse`)."""
        return self.hot_reload_runs + self.warm_reuse_runs

    @property
    def classified_runs(self) -> int:
        """Return runs with an explicit `execution_mode` tag."""
        return self.hot_reload_runs + self.warm_reuse_runs + self.cold_start_runs

    @property
    def warm_or_hot_pct(self) -> float | None:
        """Return percentage (`0..100`) of classified runs using `hot_reload` or `warm_reuse`."""
        if self.classified_runs <= 0:
            return None
        return round(self.warm_or_hot_runs / self.classified_runs * 100.0, 1)

    @property
    def load_share_pct(self) -> float | None:
        """Return percentage (`0..100`) of timed benchmark runtime spent in startup/load."""
        span = self.startup_load_seconds + self.active_eval_seconds
        if span <= 0.0:
            return None
        return round(self.startup_load_seconds / span * 100.0, 1)

    def format_summary(self, *, is_zh: bool = False) -> str:
        """Format a compact human-readable execution-mode and startup-vs-eval split clause."""
        if self.total_runs <= 0:
            return "暂无已记录的评测运行" if is_zh else "0 evaluation runs recorded"
        counts_clause = (
            f"hot_reload {self.hot_reload_runs} / warm_reuse {self.warm_reuse_runs} / "
            f"cold_start {self.cold_start_runs}"
        )
        hit_pct = self.warm_or_hot_pct
        if hit_pct is not None:
            uncls = (
                (
                    f"，另 {self.unclassified_runs} 次未标注模式"
                    if is_zh
                    else f", +{self.unclassified_runs} unrecorded"
                )
                if self.unclassified_runs > 0
                else ""
            )
            rate_clause = (
                f"（热加载/常驻连测命中率 {hit_pct:.0f}%{uncls}）"
                if is_zh
                else f" ({hit_pct:.0f}% warm/hot reuse{uncls})"
            )
        else:
            rate_clause = (
                f"（共 {self.total_runs} 次评测未标注启动模式）"
                if is_zh
                else f" (execution_mode unrecorded across {self.total_runs} run(s))"
            )
        span = self.startup_load_seconds + self.active_eval_seconds
        if self.timed_runs > 0 and span > 0.0:
            load_pct = round(self.startup_load_seconds / span * 100.0)
            eval_pct = max(0, 100 - load_pct)
            load_lbl = format_seconds(round(self.startup_load_seconds))
            eval_lbl = format_seconds(round(self.active_eval_seconds))
            time_clause = (
                f"；启动加载 {load_lbl}（{load_pct}%）vs 有效压测 {eval_lbl}（{eval_pct}%）"
                if is_zh
                else f"; startup/load {load_lbl} ({load_pct}%) vs active eval {eval_lbl} ({eval_pct}%)"
            )
        else:
            time_clause = ""
        return f"{counts_clause}{rate_clause}{time_clause}"


def summarize_execution_efficiency(
    items: Sequence[ExplorationItem],
) -> ExecutionEfficiencySummary:
    """Aggregate session-native `hot_reload / warm_reuse / cold_start` counts and load/eval times."""
    total_runs = 0
    hot_n = 0
    warm_n = 0
    cold_n = 0
    uncls_n = 0
    timed_n = 0
    load_secs = 0.0
    eval_secs = 0.0

    def tally(
        mode: ExecutionMode | None,
        load_s: float | None,
        active_s: float | None,
    ) -> None:
        nonlocal total_runs, hot_n, warm_n, cold_n, uncls_n, timed_n, load_secs, eval_secs
        total_runs += 1
        if mode == "hot_reload":
            hot_n += 1
        elif mode == "warm_reuse":
            warm_n += 1
        elif mode == "cold_start":
            cold_n += 1
        else:
            uncls_n += 1
        if load_s is not None or active_s is not None:
            timed_n += 1
            if load_s is not None and load_s > 0.0:
                load_secs += float(load_s)
            if active_s is not None and active_s > 0.0:
                eval_secs += float(active_s)

    for item in items:
        if item.reused_from is not None or item.status == "rejected":
            continue
        for stage in item.prior_stage_evaluations:
            if (
                stage.measurements
                or stage.duration_seconds > 0
                or stage.execution_mode is not None
                or stage.startup_load_seconds is not None
                or stage.active_eval_seconds is not None
            ):
                tally(
                    stage.execution_mode,
                    stage.startup_load_seconds,
                    stage.active_eval_seconds,
                )
        has_current_eval = bool(
            item.experiment_result is not None
            or item.measurements
            or item.execution_mode is not None
            or item.startup_load_seconds is not None
            or item.active_eval_seconds is not None
            or (item.experiment_duration_seconds or 0) > 0
        )
        if has_current_eval:
            tally(
                item.execution_mode,
                item.startup_load_seconds,
                item.active_eval_seconds,
            )

    return ExecutionEfficiencySummary(
        total_runs=total_runs,
        hot_reload_runs=hot_n,
        warm_reuse_runs=warm_n,
        cold_start_runs=cold_n,
        unclassified_runs=uncls_n,
        timed_runs=timed_n,
        startup_load_seconds=round(load_secs, 2),
        active_eval_seconds=round(eval_secs, 2),
    )


def summarize_evaluation_turnaround_telemetry(
    items: Sequence[ExplorationItem],
    *,
    oldest_queued_wait_seconds: int = 0,
) -> str:
    """Summarize domain-neutral `t_screen / t_full` ratio, startup share, warm/hot reuse, and queue wait."""
    screen_durs: list[float] = []
    full_durs: list[float] = []

    def record_run(
        dur: float | None,
        load_s: float | None,
        active_s: float | None,
        measurements: Sequence[ExperimentMetricResult],
    ) -> None:
        eff_dur = float(dur or 0.0) or (float(load_s or 0.0) + float(active_s or 0.0))
        if eff_dur <= 0.0:
            return
        if any(m.status == "valid" and m.value is not None for m in measurements):
            full_durs.append(eff_dur)
        elif any(m.status == "reference" and m.value is not None for m in measurements):
            screen_durs.append(eff_dur)

    for item in items:
        if item.reused_from is not None or item.status == "rejected":
            continue
        for st in item.prior_stage_evaluations:
            record_run(
                st.duration_seconds,
                st.startup_load_seconds,
                st.active_eval_seconds,
                st.measurements,
            )
        record_run(
            item.experiment_duration_seconds,
            item.startup_load_seconds,
            item.active_eval_seconds,
            item.measurements,
        )

    exec_eff = summarize_execution_efficiency(items)
    recent_screen, recent_full = screen_durs[-8:], full_durs[-8:]
    t_screen = round(float(median(recent_screen))) if recent_screen else None
    t_full = round(float(median(recent_full))) if recent_full else None
    ratio = (float(t_screen) / float(t_full)) if (t_screen is not None and t_full) else None

    clauses: list[str] = []
    if t_screen is not None and t_full is not None and ratio is not None:
        clauses.append(
            f"recent `screen` median {t_screen}s (n={len(recent_screen)}) vs `full` median {t_full}s "
            f"(n={len(recent_full)}), `t_screen/t_full`={ratio:.2f}"
        )
    elif t_full is not None:
        clauses.append(f"recent `full` median {t_full}s (n={len(recent_full)}, 0 `screen` runs)")
    elif t_screen is not None:
        clauses.append(
            f"recent `screen` median {t_screen}s (n={len(recent_screen)}, 0 `full` runs)"
        )

    span = exec_eff.startup_load_seconds + exec_eff.active_eval_seconds
    startup_share = (
        (exec_eff.startup_load_seconds / span) if (exec_eff.timed_runs > 0 and span > 0.0) else None
    )
    if startup_share is not None:
        clauses.append(
            f"startup/load share {round(startup_share * 100.0)}% ({round(exec_eff.startup_load_seconds)}s startup vs "
            f"{round(exec_eff.active_eval_seconds)}s active eval across {exec_eff.timed_runs} timed run(s))"
        )
    if exec_eff.classified_runs > 0:
        hit_pct = round(exec_eff.warm_or_hot_runs / exec_eff.classified_runs * 100.0)
        clauses.append(
            f"warm/hot reuse {hit_pct}% ({exec_eff.warm_or_hot_runs}/{exec_eff.classified_runs})"
        )
    if oldest_queued_wait_seconds > 0:
        clauses.append(f"oldest queued wait {oldest_queued_wait_seconds}s")
    if not clauses:
        return ""

    flags: list[str] = []
    if ratio is not None and ratio >= 0.55:
        flags.append(
            f"`t_screen/t_full`={ratio:.2f} (>=0.55: two separate passes spend nearly 2x wall-clock; "
            "consider folding opening invariant/regression early-stop gates into a single-pass `full` pipeline or trimming `screen` cost)"
        )
    if startup_share is not None and startup_share >= 0.45:
        flags.append(
            f"startup/load={round(startup_share * 100.0)}% (>=45%: amortize via `<0.1s` offline-prechecked `warm_reuse`/`hot_reload` batches or single-pass progressive early-stop `full` runs)"
        )
    ref_dur = t_full or t_screen or 180
    if oldest_queued_wait_seconds >= max(300, round(ref_dur * 1.5)):
        flags.append(
            f"oldest queued wait {oldest_queued_wait_seconds}s exceeds 1.5x median run ({ref_dur}s)"
        )
    return "; ".join(clauses) + (f" [{' ; '.join(flags)}]" if flags else "")


def format_item_execution_efficiency(
    item: ExplorationItem,
    *,
    is_zh: bool = False,
) -> str:
    """Format a compact per-node execution mode and startup/active-eval timing tag."""
    parts: list[str] = []
    if item.execution_mode:
        parts.append(item.execution_mode)
    if item.startup_load_seconds is not None or item.active_eval_seconds is not None:
        load_s = round(float(item.startup_load_seconds or 0.0), 1)
        act_s = round(float(item.active_eval_seconds or 0.0), 1)
        parts.append(
            f"加载 {load_s:g}s / 压测 {act_s:g}s"
            if is_zh
            else f"load {load_s:g}s / eval {act_s:g}s"
        )
    return ", ".join(parts)


@dataclass(frozen=True)
class SessionProgress:
    """Session-wide scheduling occupancy and experiment-queue blockers published for live viewers."""

    explorer_slots: tuple[int, int | Literal["unlimited"]] | None = None
    experiment_blocker: str | None = None
    blocked_experiments: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ParsedExplorationRecord:
    """Authoritative classification and `---` supplement split of an on-disk `record.md` file.

    `is_structured` is True when `record.md` is empty or its leading section was rendered by
    `ExplorationPool` (`record_markdown`), including `<2,900`-byte shrunk headers (`...`) and
    sessions relocated across directories, hosts, or OS path formats. `supplement` carries any
    incremental notes stored below `---` when `is_structured` is True, or `""` for pre-structured
    hand-written `record.md` files.
    """

    is_structured: bool
    supplement: str = ""


def exploration_item_directory(
    explorations_directory: Path,
    exploration_id: str,
    name: str,
) -> Path:
    """Return `<explorations_directory>/<encoded-id>-<sanitized-name>` for one exploration item."""
    key = quote(exploration_id, safe="").replace(".", "%2E").replace("-", "%2D")
    label = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]|[ .]+$', "-", name)
    return explorations_directory / f"{key}-{label}"


def format_seconds(seconds: int) -> str:
    """Format integer seconds into a concise duration label (`45s`, `3m`, `2m 14s`, `1h 10m`)."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m" if minutes else f"{hours}h"
    if minutes:
        return f"{minutes}m {remaining_seconds}s" if remaining_seconds else f"{minutes}m"
    return f"{remaining_seconds}s"


def format_minute_duration(seconds: int | float) -> str:
    """Format `seconds` into clean minute/hour units (`<1m`, `1m`, `13m`, `1h 22m`, `2h 4m`)."""
    total = max(0, round(float(seconds)))
    if total < 60:
        return "<1m"
    total_minutes = (total + 30) // 60
    hours, minutes = divmod(total_minutes, 60)
    if hours > 0:
        return f"{hours}h {minutes}m" if minutes > 0 else f"{hours}h"
    return f"{minutes}m"


def progress_markdown(item: ExplorationItem) -> str:
    """Render `item`'s human-readable `progress.md` summary placed alongside `record.md`."""
    parents = ", ".join(f"#{parent}" for parent in item.parent_exploration_ids) or "None"
    primary_parent_id = item.parent_exploration_ids[0] if item.parent_exploration_ids else None
    provisioned_note = ""
    if item.provisioned_from_parent_id:
        if primary_parent_id is not None and item.provisioned_from_parent_id != primary_parent_id:
            provisioned_note = (
                f" (workspace provisioned from `#{item.provisioned_from_parent_id}`; "
                f"fallback from primary `#{primary_parent_id}`)"
            )
        elif len(item.parent_exploration_ids) > 1:
            provisioned_note = (
                f" (workspace provisioned from primary `#{item.provisioned_from_parent_id}`)"
            )
    checkout = f"`{item.code_workspace_path}`" if item.code_workspace_path else "Not assigned"
    fp_line = ""
    if item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint:
        if item.drifted_during_measurement():
            fp_line = (
                f"- Workspace fingerprint: submitted `{item.submitted_workspace_fingerprint}` "
                "(drifted during measurement; re-measure required)\n"
            )
        elif item.verified_workspace_fingerprint:
            fp_line = f"- Workspace fingerprint: verified `{item.verified_workspace_fingerprint}`\n"
        else:
            fp_line = (
                f"- Workspace fingerprint: submitted `{item.submitted_workspace_fingerprint}`\n"
            )
    node_dur = item.node_duration_seconds()
    node_duration_line = (
        f"- Node duration: {format_minute_duration(node_dur)}\n"
        if node_dur is not None and node_dur > 0
        else ""
    )
    timing_details: list[str] = []
    cur_exp_secs = item.current_experiment_seconds()
    total_exp_secs = item.total_experiment_seconds()
    if item.prior_stage_evaluations:
        latest_bits: list[str] = []
        if item.expected_duration_seconds is not None:
            latest_bits.append(f"expected: {format_seconds(item.expected_duration_seconds)}")
        if item.estimated_seconds is not None:
            latest_bits.append(f"estimated: {format_seconds(item.estimated_seconds)}")
        if item.experiment_duration_seconds is not None or cur_exp_secs > 0:
            latest_bits.append(f"actual: {format_seconds(cur_exp_secs)}")
        if eff_tag := format_item_execution_efficiency(item, is_zh=False):
            latest_bits.append(eff_tag)
        stage_count = len(item.prior_stage_evaluations) + (
            1
            if (
                latest_bits
                or item.measurements
                or item.experiment_result is not None
                or item.status in ("queued_for_experiment", "experimenting")
            )
            else 0
        )
        if latest_bits:
            timing_details.append(f"latest stage ({', '.join(latest_bits)})")
        if total_exp_secs > 0:
            timing_details.append(
                f"cumulative across {stage_count} stages: {format_seconds(total_exp_secs)}"
            )
    else:
        if item.expected_duration_seconds is not None:
            timing_details.append(f"expected: {format_seconds(item.expected_duration_seconds)}")
        if item.estimated_seconds is not None:
            timing_details.append(f"estimated: {format_seconds(item.estimated_seconds)}")
        if item.experiment_duration_seconds is not None or total_exp_secs > 0:
            timing_details.append(f"actual: {format_seconds(total_exp_secs)}")
        if eff_tag := format_item_execution_efficiency(item, is_zh=False):
            timing_details.append(eff_tag)
    timing_line = f"- Experiment duration: {', '.join(timing_details)}\n" if timing_details else ""
    summary = f"- Experiment: {item.experiment_summary}\n" if item.experiment_summary else ""
    reusable_line = (
        f"- Reusable contributions: {'; '.join(item.reusable_contributions)}\n"
        if item.reusable_contributions
        else ""
    )
    reused = f"- Reused from: `{item.reused_from}`\n" if item.reused_from else ""
    wf_line = f"- Workflow: `{item.workflow_source}`\n" if item.workflow_source else ""
    role_bits: list[str] = []
    for role_label, agent_name, model_name in (
        ("Explorer", item.explorer_name, item.explorer_model),
        ("Checker", item.checker_name, item.checker_model),
        ("Experimenter", item.experimenter_name, item.experimenter_model),
    ):
        clean_agent = agent_name.rsplit("/", 1)[-1].strip() if agent_name else ""
        if clean_agent and model_name:
            role_bits.append(f"{role_label}: `{clean_agent}` (`{model_name}`)")
        elif clean_agent:
            role_bits.append(f"{role_label}: `{clean_agent}`")
        elif model_name:
            role_bits.append(f"{role_label}: `{model_name}`")
    owners_line = f"- Attribution: {', '.join(role_bits)}\n" if role_bits else ""
    status = "blocked" if item.cleanup_pending else item.status
    header = (
        f"# Exploration {item.exploration_id}: {item.name}\n\n{item.description}\n\n"
        f"- Status: `{status}`\n{reused}{wf_line}{owners_line}"
        f"- Parents: {parents}{provisioned_note}\n- Recorded checkout: {checkout}\n"
        f"{fp_line}{node_duration_line}{timing_line}{summary}{reusable_line}\n"
        f"[Detailed exploration record]({EXPLORATION_RECORD_FILENAME})\n"
    )
    sections = [header]
    if item.branch_stop_reason:
        sections.append(f"\n## Branch stop reason\n\n{item.branch_stop_reason}\n")
    if item.cleanup_pending:
        sections.append(
            "\n## Resource cleanup\n\nThe experiment's resource cleanup has not been confirmed.\n"
        )
    if item.probe_command or item.probe_summary:
        probe_parts = ["\n## Fast probe\n\n"]
        if item.probe_command:
            if "\n" in item.probe_command:
                probe_parts.append(f"```sh\n{item.probe_command}\n```\n\n")
            else:
                probe_parts.append(f"- Command: `{item.probe_command}`\n")
        if item.probe_summary:
            probe_parts.append(f"{item.probe_summary}\n")
        sections.append("".join(probe_parts))
    if item.experiment_spec:
        sections.append(f"\n## Experiment request\n\n{item.experiment_spec}\n")
    if item.experiment_commands:
        commands_text = "\n".join(item.experiment_commands)
        sections.append(f"\n## Executed commands\n\n```sh\n{commands_text}\n```\n")
    if item.profile_paths:
        profile_lines = "".join(f"- `{p}`\n" for p in item.profile_paths)
        sections.append(f"\n## Profile & diagnostic artifacts\n\n{profile_lines}")
    if item.target_metrics and not item.measurements:
        sections.append("\n## Target metrics\n\n")
        for target in item.target_metrics:
            exp_clause = (
                f"expected {target.expected_value:g} " if target.expected_value is not None else ""
            )
            sections.append(
                f"- `{target.condition} / {target.metric}`: {exp_clause}"
                f"({target.unit}; {target.direction} is better)\n"
            )
    if item.measurements:
        sections.append("\n## Measurements\n\n")
        for measurement in item.measurements:
            value = "No value" if measurement.value is None else str(measurement.value)
            sections.append(
                f"- `{measurement.condition} / {measurement.metric}`: {value} "
                f"({measurement.unit}; {measurement.direction} is better; {measurement.status})\n"
                f"{indent(f'- Evidence: {measurement.evidence}', '  ')}\n"
            )
            for parent in measurement.parents:
                comparison = (
                    f"- Measured parent #{parent.exploration_id}: "
                    f"{parent.value} ({parent.evidence})\n"
                )
                sections.append(indent(comparison, "  "))
    if item.analysis_summary or item.causal_notes or item.adopted_conditions:
        sections.append("\n## Analysis\n\n")
        if item.analysis_summary:
            sections.append(f"{item.analysis_summary}\n\n")
        if item.causal_notes and item.causal_notes != (item.analysis_summary or ""):
            sections.append(f"{item.causal_notes}\n\n")
        if item.adopted_conditions:
            sections.append("Adopted conditions: " + ", ".join(item.adopted_conditions) + "\n")
    return "".join(sections)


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
    norm_analysis = " ".join((item.analysis_summary or "").split())
    norm_stop = " ".join((item.branch_stop_reason or "").split())
    if norm_stop and norm_stop != norm_analysis:
        meta_lines.append(
            f"- Stop reason: {_clip_prose_bytes(norm_stop, max_bytes=max(120, round(280 * scale)))}"
        )

    blocks: list[str] = [
        f"# {eid_label}: {clean_title}",
        lead_desc,
        "\n".join(meta_lines),
    ]

    if item.probe_command or item.probe_summary:
        probe_lines = ["## Fast Probe (<15s)"]
        if item.probe_command:
            cmd_txt = _clip_prose_bytes(
                item.probe_command,
                max_bytes=max(110, round(320 * scale)),
            )
            if "\n" in cmd_txt:
                probe_lines.append(f"```sh\n{cmd_txt}\n```")
            else:
                probe_lines.append(f"Command: `{cmd_txt}`")
        if item.probe_summary:
            probe_lines.append(
                _clip_prose_bytes(item.probe_summary, max_bytes=max(140, round(480 * scale)))
            )
        blocks.append("\n\n".join(probe_lines))

    if item.target_metrics or item.experiment_spec or item.experiment_commands:
        eval_parts = ["## Evaluation & Targets"]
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
            eval_parts.append("\n".join(t_lines))
        if item.experiment_spec:
            eval_parts.append(
                _clip_prose_bytes(item.experiment_spec, max_bytes=max(120, round(460 * scale)))
            )
        if item.experiment_commands:
            cmds_txt = _clip_prose_bytes(
                "\n".join(item.experiment_commands[:4]),
                max_bytes=max(110, round(320 * scale)),
            )
            eval_parts.append(f"```sh\n{cmds_txt}\n```")
        blocks.append("\n\n".join(eval_parts))

    has_outcome = bool(
        item.measurements
        or item.analysis_summary
        or item.experiment_summary
        or item.causal_notes
        or item.reusable_contributions
    )
    if has_outcome:
        out_parts = ["## Outcome & Causal Notes"]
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
            out_parts.append("\n".join(m_lines))
        headline = (item.analysis_summary or item.experiment_summary or "").strip()
        if headline:
            out_parts.append(_clip_prose_bytes(headline, max_bytes=max(240, round(720 * scale))))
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
            out_parts.append(_clip_prose_bytes(causal_clean, max_bytes=causal_budget))
        if item.reusable_contributions:
            contrib_txt = _clip_prose_bytes(
                "; ".join(item.reusable_contributions[:6]),
                max_bytes=max(120, round(320 * scale)),
            )
            out_parts.append(f"- Reusable contributions: {contrib_txt}")
        blocks.append("\n\n".join(out_parts))

    return "\n\n".join(blocks).rstrip() + "\n"


def record_markdown(
    item: ExplorationItem,
    *,
    max_bytes: int = MAX_STRUCTURED_RECORD_BYTES,
) -> str:
    """Deterministically render `item`'s `<3 KB`, 10-second human-readable `record.md` single source of truth."""
    rendered = ""
    for scale in _RECORD_PROSE_SCALES:
        rendered = _render_record_markdown_at_scale(item, scale=scale)
        if len(rendered.encode("utf-8")) <= max_bytes:
            return rendered
    return clip_record_lines_bytes(rendered, max_bytes=max_bytes)


def _canonicalize_structured_record_head(text: str) -> str:
    """Normalize line endings and volatile `- Workspace:` paths for relocation-safe head matching."""
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").rstrip("\n")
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

    Called by `sqlite_store.sync_record_file`, `reference_adoption.commit_reference_adoption`, and
    `ui.tui.work_progress.panels.node_tabs.clean_inline_record_markdown` so structured-head recognition and
    supplement extraction live in one authoritative place independent of host workspace path moves
    or `<2,900`-byte adaptive header shrinking. Pure function with zero disk or database mutations.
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


def merge_closed_active_work_interval(
    intervals: Sequence[tuple[float, float]],
    start: float,
    end: float,
) -> list[tuple[float, float]]:
    """Merge `[start, end]` into sorted non-overlapping 1D closed intervals."""
    lower_bound = round(max(0.0, min(float(start), float(end))), 3)
    upper_bound = round(max(lower_bound, max(float(start), float(end))), 3)
    if upper_bound <= lower_bound:
        return list(intervals)
    merged: list[tuple[float, float]] = []
    inserted = False
    for interval_start, interval_end in intervals:
        if interval_end < lower_bound:
            merged.append((interval_start, interval_end))
        elif interval_start > upper_bound:
            if not inserted:
                merged.append((lower_bound, upper_bound))
                inserted = True
            merged.append((interval_start, interval_end))
        else:
            lower_bound = min(lower_bound, interval_start)
            upper_bound = max(upper_bound, interval_end)
    if not inserted:
        merged.append((lower_bound, upper_bound))
    return merged


def claim_uncovered_active_work_window(
    intervals: Sequence[tuple[float, float]],
    start: float,
    end: float,
    *,
    max_seconds: float | None = None,
) -> tuple[float, list[tuple[float, float]]]:
    """Claim up to `max_seconds` of uncovered 1D time inside `[start, end]` and merge claimed slices."""
    lower_bound = round(max(0.0, float(start)), 3)
    upper_bound = round(max(lower_bound, float(end)), 3)
    budget = (
        upper_bound - lower_bound
        if max_seconds is None
        else max(0.0, min(upper_bound - lower_bound, float(max_seconds)))
    )
    if upper_bound <= lower_bound or budget <= 0.0:
        return 0.0, list(intervals)
    remaining = budget
    claimed = 0.0
    cursor = lower_bound
    claimed_slices: list[tuple[float, float]] = []
    for interval_start, interval_end in intervals:
        if interval_end <= cursor:
            continue
        if interval_start >= upper_bound:
            break
        if interval_start > cursor and remaining > 0.0:
            gap_end = min(upper_bound, interval_start)
            take = min(remaining, gap_end - cursor)
            if take > 0.0:
                claimed_slices.append((cursor, round(cursor + take, 3)))
                claimed += take
                remaining -= take
        cursor = max(cursor, interval_end)
    if cursor < upper_bound and remaining > 0.0:
        take = min(remaining, upper_bound - cursor)
        if take > 0.0:
            claimed_slices.append((cursor, round(cursor + take, 3)))
            claimed += take
    updated = list(intervals)
    for slice_start, slice_end in claimed_slices:
        updated = merge_closed_active_work_interval(updated, slice_start, slice_end)
    return round(claimed, 3), updated


def latest_closed_overlap_end(
    intervals: Sequence[tuple[float, float]],
    start: float,
    *,
    upper_bound: float | None = None,
) -> float | None:
    """Return the latest closed-interval end strictly after `start` (optionally starting `< upper_bound`)."""
    matched = [
        interval_end
        for interval_start, interval_end in intervals
        if interval_end > start and (upper_bound is None or interval_start < upper_bound)
    ]
    return max(matched) if matched else None
