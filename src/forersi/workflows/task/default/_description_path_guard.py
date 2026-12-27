# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner input validation guard rejecting bare local file paths passed as proposal `description`."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from urllib.parse import unquote, urlsplit

__all__ = [
    "NODE_PREFIX_PATH_RE",
    "looks_like_local_file_path_description",
]

NODE_PREFIX_PATH_RE = re.compile(r"^#([A-Za-z0-9][A-Za-z0-9._-]*)[/\\](.+)$")

_WINDOWS_DRIVE_PATH_RE = re.compile(r"^[a-zA-Z]:[\\/]")
_OS_ABSOLUTE_PATH_RE = re.compile(
    r"^(?:/Users/[^/\s]+/|/home/[^/\s]+/|/root/|/tmp/|/var/folders/|/private/(?:tmp|var)/|"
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
    if dot_idx <= 0:
        return False
    return segment[dot_idx:].lower() in _KNOWN_FILE_EXTENSIONS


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
