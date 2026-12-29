# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Scoped session message space (`global`, `workgroup`, `member`) under `<session>/shared/`."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import sqlite3
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from forersi.utils.paths import write_private_text

__all__ = [
    "CODEBASE_HOTSPOTS_FILENAME",
    "CODE_EXTENSIONS",
    "EPHEMERAL_SHARED_DIRS",
    "MESSAGES_DIR_NAME",
    "NETWORK_REACHABILITY_ENV_VAR",
    "OPERATOR_INTENT_FILENAME",
    "PER_ITEM_WRAPPER_RE",
    "SHARED_DIR_NAME",
    "TEXT_EXTENSIONS",
    "WORKGROUPS_SHARED_DIR_NAME",
    "NetworkReachability",
    "SharedDocEntry",
    "SharedDocs",
    "SharedVisibilityScope",
    "count_cached_corpus_entries",
    "extract_operator_intent_headings",
    "extract_target_profile_top_bottleneck",
    "find_unpublished_knowledge_staging_leaks",
    "format_byte_size",
    "is_abstract_or_landing_stub_file",
    "is_operator_intent_entry_heading",
    "is_task_charter_intent_source",
    "list_cached_corpus_entries",
    "list_cached_literature_stubs",
    "normalize_team_message_newlines",
    "probe_network_reachability",
    "resolve_scoped_cache_namespace",
    "split_operator_intent_document",
]

type SharedVisibilityScope = Literal["global", "workgroup", "member"]
type NetworkReachability = Literal["open", "search_only", "offline"]

NETWORK_REACHABILITY_ENV_VAR = "FORERSI_NETWORK_REACHABILITY"
_REACHABILITY_TTL_SECONDS = 120.0
_CACHED_REACHABILITY: tuple[float, NetworkReachability] | None = None

SHARED_DIR_NAME = "shared"
OPERATOR_INTENT_FILENAME = "operator_intent.md"
CODEBASE_HOTSPOTS_FILENAME = "codebase_hotspots.md"
_OPERATOR_INTENT_HEADING_RE = re.compile(r"^## \[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}Z\] \S.*$")
_OPERATOR_INTENT_ENTRY_SPLIT_RE = re.compile(
    r"(?m)(?=^## \[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}Z\] \S)"
)
_TASK_CHARTER_INTENT_SOURCE_PREFIXES: tuple[str, ...] = (
    "Task requirements (revision #",
    "Active task requirements (revision #",
    "Consolidated active task requirements (revisions #",
    "Coordinator expanded task charter (revision #",
    "Task revision #",
)
MESSAGES_DIR_NAME = "messages"
WORKGROUPS_SHARED_DIR_NAME = "workgroups"
MAX_SHARED_PREVIEW_BYTES = 512 * 1024
EPHEMERAL_SHARED_DIRS = frozenset(
    {
        "state",
        "locks",
        "runs",
        "tmp",
        "temp",
        "logs",
        "cache",
        "artifacts",
        "checkpoints",
        "deliverable_archive",
        "replays",
    }
)
CODE_EXTENSIONS = frozenset(
    {
        ".py",
        ".mjs",
        ".cjs",
        ".js",
        ".ts",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".cu",
        ".cuh",
        ".h",
        ".hpp",
        ".rs",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
        ".lua",
    }
)
TEXT_EXTENSIONS = CODE_EXTENSIONS | frozenset(
    {".md", ".markdown", ".json", ".toml", ".yaml", ".yml", ".txt", ".csv"}
)
SHELL_WRAPPER_EXTENSIONS = frozenset({".sh", ".bash", ".zsh", ".ps1", ".cmd", ".bat"})
PER_ITEM_WRAPPER_RE = re.compile(r"(?:^|[_.-])item[_-]?\d+(?:[_.-]|$)", re.IGNORECASE)
SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


MESSAGE_HEADER_RE = re.compile(
    r"^###\s+\[([0-9]{4}-([0-9]{2}-[0-9]{2}\s+[0-9]{2}:[0-9]{2})(?::[0-9]{2})?)\]\s+`?([^`\n]+?)`?\s*->\s*`?([^`\n]+?)`?\s*$",
    flags=re.MULTILINE,
)
INLINE_MARKDOWN_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\([^()\n]+\)")
INLINE_MARKDOWN_EMPH_RE = re.compile(r"(\*\*|__)(.+?)\1")
ARCHIVED_DOC_TITLE_RE = re.compile(r"^\[?\s*(?:已归档|archived|legacy)\b", flags=re.IGNORECASE)
DOC_AUDIENCE_BOILERPLATE_RE = re.compile(
    r"^(?:本文档(?:面向|是|汇总)|本手册(?:面向|是|汇总)|注意：本文件继承自|This (?:document|runbook|guide|profile) (?:is|summarizes|covers|targets))\b",
    flags=re.IGNORECASE,
)
CODE_BOILERPLATE_PREFIXES = (
    "from __future__ import",
    "import ",
    "from ",
    "# -*-",
    "# coding:",
    "# vim:",
    "set -e",
    "set -u",
    "set -o",
    "#pragma once",
    "#include ",
    "#ifndef ",
    "#define ",
    "use std::",
)


@dataclass(frozen=True, slots=True)
class SharedDocEntry:
    """Metadata, visibility scope, and disk location for one readable file in `<session>/shared/`."""

    key: str
    title: str
    summary: str
    group: str
    badge: str
    path: Path
    root: Path
    is_markdown: bool
    scope: SharedVisibilityScope = "global"
    audience: str = "global"
    is_message_channel: bool = False
    message_count: int = 0
    latest_timestamp: str = ""

    @property
    def scope_label(self) -> str:
        """Return a concise audience tag (`global`, `workgroup:<wg>`, or `member:<target>`)."""
        if self.scope == "global":
            return "global"
        return f"{self.scope}:{self.audience}"


class SharedDocs:
    """Manage `<session>/shared/` files and scoped team message boards (`global`, `workgroup`, `member`).

    Directory visibility layout under `<session>/shared/`:
        - `shared/<file>` & `shared/<topic>/...`          --> `scope="global"`, `audience="global"`
        - `shared/messages/global.md`                     --> `scope="global"`, `audience="global"`
        - `shared/workgroups/<wg>/...`                    --> `scope="workgroup"`, `audience="<wg>"`
        - `shared/messages/workgroups/<wg>.md`            --> `scope="workgroup"`, `audience="<wg>"`
        - `shared/messages/direct/<wg>--<agent>.md`       --> `scope="member"`, `audience="<wg>/<agent>"`
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind `<session>/shared/` for `session_directory`."""
        self.session_directory = session_directory.resolve()
        self.directory = self.session_directory / SHARED_DIR_NAME
        self._entry_cache: dict[tuple[Path, int, int, str, str], SharedDocEntry] = {}

    def append_message(
        self,
        *,
        sender: str,
        scope: SharedVisibilityScope,
        audience: str,
        message: str,
    ) -> Path:
        """Append a timestamped Markdown message to the channel file matching `(scope, audience)`."""
        stamp = datetime.now(UTC).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        messages_root = self.directory / MESSAGES_DIR_NAME
        if scope == "global":
            channel_path = messages_root / "global.md"
            heading = "# Global Team Messages\n"
            target_label = "global"
        elif scope == "workgroup":
            wg_token = sanitize_scope_token(audience)
            channel_path = messages_root / WORKGROUPS_SHARED_DIR_NAME / f"{wg_token}.md"
            heading = f"# Workgroup Messages ({audience})\n"
            target_label = f"workgroup:{audience}"
        else:
            if "/" in audience:
                wg_part, agent_part = audience.split("/", 1)
                file_stem = f"{sanitize_scope_token(wg_part)}--{sanitize_scope_token(agent_part)}"
            else:
                file_stem = sanitize_scope_token(audience)
            channel_path = messages_root / "direct" / f"{file_stem}.md"
            heading = f"# Direct Messages ({audience})\n"
            target_label = f"member:{audience}"

        existing = (
            channel_path.read_text(encoding="utf-8", errors="replace").rstrip()
            if channel_path.is_file()
            else heading.rstrip()
        )
        block = f"\n\n### [{stamp}] `{sender}` -> `{target_label}`\n\n{message.strip()}\n"
        write_private_text(channel_path, existing + block)
        return channel_path.resolve()

    def list_entries(
        self,
        *,
        viewer_workgroup: str | None = None,
        viewer_member: str | None = None,
        include_messages: bool = True,
    ) -> list[SharedDocEntry]:
        """List readable files in `<session>/shared/` filtered by the viewer's visibility scope."""
        if not self.directory.is_dir():
            return []
        if len(self._entry_cache) > 2048:
            self._entry_cache.clear()

        oversight_view = viewer_workgroup is None and viewer_member is None
        entries: list[SharedDocEntry] = []
        for root_str, dirnames, filenames in os.walk(self.directory):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if not d.startswith(".")
                and d != "__pycache__"
                and d.lower() not in EPHEMERAL_SHARED_DIRS
            )
            root_path = Path(root_str)
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                path = root_path / fname
                suffix = path.suffix.lower()
                if suffix not in TEXT_EXTENSIONS or (
                    suffix in SHELL_WRAPPER_EXTENSIONS and PER_ITEM_WRAPPER_RE.search(path.stem)
                ):
                    continue
                try:
                    resolved = path.resolve()
                    if not resolved.is_relative_to(self.directory):
                        continue
                    st = resolved.stat()
                except OSError:
                    continue
                if st.st_size == 0:
                    continue
                rel = resolved.relative_to(self.directory)
                scope, audience, is_msg, group = classify_shared_path(rel)
                is_md = suffix in (".md", ".markdown")
                if (
                    (is_msg and not include_messages)
                    or (
                        not is_msg
                        and not is_md
                        and suffix not in CODE_EXTENSIONS
                        and st.st_size > MAX_SHARED_PREVIEW_BYTES
                    )
                    or (
                        not oversight_view
                        and (
                            (scope == "workgroup" and audience != viewer_workgroup)
                            or (scope == "member" and audience != viewer_member)
                        )
                    )
                ):
                    continue
                rel_posix = rel.as_posix()
                scope_tag = "global" if scope == "global" else f"{scope}:{audience}"
                cache_key = (resolved, st.st_mtime_ns, st.st_size, scope_tag, group)
                cached_entry = self._entry_cache.get(cache_key)
                if cached_entry is None:
                    cached_entry = build_shared_entry(
                        key=f"shared/{rel_posix}",
                        group=group,
                        badge=f"{scope_tag}  shared/{rel_posix}  {format_byte_size(st.st_size)}",
                        path=resolved,
                        root=self.directory,
                        scope=scope,
                        audience=audience,
                        is_message_channel=is_msg,
                    )
                    self._entry_cache[cache_key] = cached_entry
                entries.append(cached_entry)

        entries.sort(
            key=lambda e: (
                0
                if e.group == ""
                else (1 if e.is_message_channel else (2 if e.scope == "workgroup" else 3)),
                e.group,
                0
                if e.is_message_channel
                else (2 if ARCHIVED_DOC_TITLE_RE.search(e.title) else (0 if e.is_markdown else 1)),
                bool(PER_ITEM_WRAPPER_RE.search(e.path.stem)),
                e.key,
            )
        )
        return entries


def classify_shared_path(
    rel: Path,
) -> tuple[SharedVisibilityScope, str, bool, str]:
    """Resolve `(scope, audience, is_message_channel, ui_group)` from a `shared/`-relative path."""
    parts = rel.parts
    if len(parts) >= 2 and parts[0] == WORKGROUPS_SHARED_DIR_NAME:
        wg = parts[1]
        return ("workgroup", wg, False, f"workgroup:{wg}")
    if len(parts) >= 2 and parts[0] == MESSAGES_DIR_NAME:
        if len(parts) == 2 and parts[1] == "global.md":
            return ("global", "global", True, "messages (global)")
        if len(parts) >= 3 and parts[1] == WORKGROUPS_SHARED_DIR_NAME:
            wg = Path(parts[2]).stem
            return ("workgroup", wg, True, f"workgroup:{wg}")
        if len(parts) >= 3 and parts[1] == "direct":
            stem = Path(parts[2]).stem
            audience = stem.replace("--", "/", 1) if "--" in stem else stem
            return ("member", audience, True, "messages (direct)")
        return ("global", "global", True, "messages (global)")
    group = parts[0] if len(parts) > 1 else ""
    return ("global", "global", False, group)


def sanitize_scope_token(raw: str) -> str:
    """Normalize a workgroup or agent name into a safe single-segment filename token."""
    cleaned = SAFE_TOKEN_RE.sub("-", raw.strip()).strip("._-")
    if not cleaned:
        raise ValueError(f"Scope identifier must contain alphanumeric characters: {raw!r}")
    return cleaned


def build_shared_entry(
    *,
    key: str,
    group: str,
    badge: str,
    path: Path,
    root: Path,
    scope: SharedVisibilityScope = "global",
    audience: str = "global",
    is_message_channel: bool = False,
) -> SharedDocEntry:
    """Extract human-friendly title and lead/latest summary from a Markdown or text file."""
    suffix = path.suffix.lower()
    is_markdown = suffix in (".md", ".markdown")
    title = path.name
    summary = ""
    head = ""
    tail = ""
    raw_text = ""
    try:
        file_size = path.stat().st_size
        if file_size <= MAX_SHARED_PREVIEW_BYTES:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
            head = raw_text[:4096]
            tail = raw_text[-16384:] if len(raw_text) > 16384 else raw_text
        else:
            with path.open("rb") as handle:
                head = handle.read(4096).decode("utf-8", errors="replace")
                if is_message_channel:
                    handle.seek(max(0, file_size - 32768))
                    tail = handle.read(32768).decode("utf-8", errors="replace")
    except OSError:
        head = ""
        tail = ""
        raw_text = ""

    message_count = 0
    latest_timestamp = ""
    if is_markdown and head:
        lines = [line.strip() for line in head.splitlines()]
        for line in lines:
            if line.startswith("#"):
                heading = re.sub(r"^#+\s*", "", line).strip()
                if heading:
                    title = heading
                    break
        if is_message_channel and (raw_text or tail):
            scan_text = raw_text or tail
            header_matches = list(MESSAGE_HEADER_RE.finditer(scan_text))
            message_count = len(header_matches)
            latest_sender = ""
            if header_matches:
                latest_timestamp = header_matches[-1].group(2)
                raw_sender = header_matches[-1].group(3).strip()
                latest_sender = raw_sender.rsplit("/", 1)[-1]
                last_body = scan_text[header_matches[-1].end() :].strip()
            else:
                last_body = scan_text[-4096:]
            body_candidates = [
                clean_shared_preview_line(ln)
                for ln in last_body.splitlines()
                if ln.strip() and not ln.lstrip().startswith(("#", "---", "<!--", "```"))
            ]
            body_candidates = [ln for ln in body_candidates if ln]
            if body_candidates:
                lead = " ".join(body_candidates[:2])
                summary = (f"{latest_sender}: {lead}" if latest_sender else lead)[:180]
        else:
            body_lines: list[str] = []
            fallback_lines: list[str] = []
            h2_titles: list[str] = []
            for line in lines:
                if line.startswith("## "):
                    sec = re.sub(r"^#+\s*", "", line).strip()
                    if sec and len(h2_titles) < 4:
                        h2_titles.append(clean_shared_preview_line(sec))
                    continue
                if not line or line.startswith(("#", "|", "```", "---", "<!--")):
                    if body_lines:
                        break
                    continue
                cleaned = clean_shared_preview_line(line)
                if not cleaned:
                    continue
                if not body_lines and DOC_AUDIENCE_BOILERPLATE_RE.search(cleaned):
                    if len(fallback_lines) < 2:
                        fallback_lines.append(cleaned)
                    continue
                body_lines.append(cleaned)
                if sum(len(part) for part in body_lines) >= 160:
                    break
            if body_lines:
                summary = " ".join(body_lines)
            elif h2_titles:
                summary = ", ".join(h2_titles)
            else:
                summary = " ".join(fallback_lines)
    elif head:
        in_block_comment = False
        for line in head.splitlines():
            stripped = line.strip()
            if (
                not stripped
                or stripped.startswith("#!")
                or stripped in ("{", "}", "[", "]", "{}", "[]")
                or stripped.startswith(CODE_BOILERPLATE_PREFIXES)
            ):
                continue
            if stripped.startswith("/*"):
                in_block_comment = "*/" not in stripped[2:]
                cleaned = stripped[2:].split("*/", 1)[0].lstrip("*! ").strip()
                if cleaned and "SPDX-" not in cleaned:
                    summary = cleaned[:140]
                    break
                continue
            if in_block_comment:
                if "*/" in stripped:
                    in_block_comment = False
                    cleaned = stripped.split("*/", 1)[0].lstrip("* ").strip()
                else:
                    cleaned = stripped.lstrip("* ").strip()
                if cleaned and "SPDX-" not in cleaned:
                    summary = cleaned[:140]
                    break
                continue
            if stripped.startswith(("#", "//", '"""', "'''")):
                cleaned = stripped.lstrip("#/\"'! ").rstrip("\"' ")
                if cleaned and "SPDX-" not in cleaned:
                    summary = cleaned[:140]
                    break
            else:
                break

    return SharedDocEntry(
        key=key,
        title=title,
        summary=summary,
        group=group,
        badge=badge,
        path=path,
        root=root,
        is_markdown=is_markdown,
        scope=scope,
        audience=audience,
        is_message_channel=is_message_channel,
        message_count=message_count,
        latest_timestamp=latest_timestamp,
    )


def clean_shared_preview_line(line: str) -> str:
    """Strip Markdown list/quote prefixes, bold markers, links, and backticks from a preview line."""
    cleaned = re.sub(r"^\s*(?:>+|\#{1,6}|[-*+•]|\d+\.)\s+", "", line.strip())
    cleaned = INLINE_MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = INLINE_MARKDOWN_EMPH_RE.sub(r"\2", cleaned)
    return " ".join(cleaned.replace("`", "").split())


def normalize_team_message_newlines(text: str) -> str:
    """Restore literal `\\n` line breaks only when a single-line tool payload double-escaped them."""
    if "\n" in text or "\r" in text or "\\n" not in text:
        return text
    return re.sub(
        r"`[^`]*`|\\r\\n|\\n",
        lambda match: match.group(0) if match.group(0).startswith("`") else "\n",
        text,
    )


def format_byte_size(num_bytes: int) -> str:
    """Format byte size compactly (`840 B`, `18.2 KB`)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    return f"{num_bytes / 1024:.1f} KB"


_BOTTLENECK_SIGNAL_RE = re.compile(
    r"(?:(?<!\d)\d+(?:\.\d+)?\s*%|\bbottleneck\b|\bdominant\b|\bsink\b|\bshare\b|\bheadroom\b|瓶颈|占比|耗时)",
    flags=re.IGNORECASE,
)
_BOTTLENECK_SECTION_RE = re.compile(
    r"(?:\bbottleneck|\bsink\b|\bsinks\b|\bhot\s*spot|\bheadroom|\bcost\s+breakdown|\bshare|\bfailure\s+sink|瓶颈|耗时|占比|余量)",
    flags=re.IGNORECASE,
)
_DEAD_END_SECTION_RE = re.compile(
    r"(?:\bdisproof|\bdisproved|\bfalsifi|\bdead[\s-]*end|\bruled[\s-]*out|\banti[\s-]*pattern|\bpitfall|\berrata|\bcard\s+repair|\bknowledge\s+card\s+repair|\bdo\s+not\b|证伪|死路|排除|禁区|勘误|避坑|反面)",
    flags=re.IGNORECASE,
)
_DEAD_END_LINE_RE = re.compile(
    r"(?:\bdisproof\b|\bdisproved\b|\bfalsified\b|\bis\s+falsified\b|\bruled[\s-]*out\b|\bdead[\s-]*end\b|\bdirectly\s+refuted\b|\bphysically\s+infeasible\b|已证伪|物理证伪|死路|直接反驳)",
    flags=re.IGNORECASE,
)
_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_BULLET_SUBHEADING_RE = re.compile(r"^(\s*)[-*]\s+\*\*([^*]+)\*\*\s*:?\s*$")
_UNPUBLISHED_KNOWLEDGE_STAGING_RE = re.compile(
    r"(?:staging_knowledge|staging_overlay|staging_state\.json|待盲审暂存|\[\s*pending\s+blind\s+review\s*\])",
    flags=re.IGNORECASE,
)


def find_unpublished_knowledge_staging_leaks(text: str) -> tuple[str, ...]:
    """Return unique matched unpublished knowledge staging tokens/paths present in `text`."""
    if not text:
        return ()
    found: list[str] = []
    for match in _UNPUBLISHED_KNOWLEDGE_STAGING_RE.finditer(text):
        token = match.group(0).strip()
        if token and token not in found:
            found.append(token)
    return tuple(found)


def _entry_mtime_ns(path: Path) -> int:
    """Return `st_mtime_ns` for sorting cache entries newest-first, falling back to `0`."""
    try:
        return int(path.stat().st_mtime_ns)
    except OSError:
        return 0


def extract_target_profile_top_bottleneck(
    shared_directory: Path,
    *,
    max_chars: int = 280,
) -> str:
    """Extract the highest-signal unclosed bottleneck share summary from `shared/findings.json` or `target_profile.md`."""
    findings_path = shared_directory / "findings.json"
    if findings_path.is_file():
        with suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
            parsed = json.loads(findings_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                for key in ("top_bottleneck", "dominant_bottleneck", "primary_sink", "summary"):
                    raw_val = parsed.get(key)
                    if isinstance(raw_val, str) and raw_val.strip():
                        cleaned = " ".join(raw_val.split())
                        return cleaned[:max_chars]

    profile_path = shared_directory / "target_profile.md"
    if not profile_path.is_file():
        return ""
    raw_text = ""
    with suppress(OSError, UnicodeDecodeError):
        raw_text = profile_path.read_text(encoding="utf-8", errors="replace")
    if not raw_text.strip():
        return ""

    scored_lines: list[tuple[int, int, str]] = []
    fallback_lines: list[str] = []
    in_fence = False
    heading_stack: list[tuple[int, str]] = []
    excluded_indent: int | None = None
    raw_lines = raw_text.splitlines()
    for idx, raw_line in enumerate(raw_lines):
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            if len(stripped) > 3 and stripped.endswith("```"):
                continue
            in_fence = not in_fence
            continue
        if in_fence or not stripped:
            continue

        heading_match = _MARKDOWN_HEADING_RE.match(stripped)
        if heading_match is not None:
            level = len(heading_match.group(1))
            title = clean_shared_preview_line(heading_match.group(2))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            excluded_indent = None
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if excluded_indent is not None and indent <= excluded_indent:
            excluded_indent = None

        sub_match = _BULLET_SUBHEADING_RE.match(raw_line)
        if sub_match is not None and _DEAD_END_SECTION_RE.search(sub_match.group(2)):
            excluded_indent = len(sub_match.group(1))
            continue

        if (
            excluded_indent is not None
            or stripped.startswith(("---", "<!--", "| ---", "|---"))
            or DOC_AUDIENCE_BOILERPLATE_RE.search(stripped)
        ):
            continue

        active_headings = " | ".join(title for _, title in heading_stack)
        if _DEAD_END_SECTION_RE.search(active_headings):
            continue
        section_headings = (
            " | ".join(title for level, title in heading_stack if level >= 2) or active_headings
        )

        if stripped.startswith("|") and "|" in stripped[1:]:
            next_stripped = raw_lines[idx + 1].strip() if idx + 1 < len(raw_lines) else ""
            if next_stripped.startswith("|") and set(next_stripped.replace(" ", "")) <= {
                "|",
                "-",
                ":",
            }:
                continue
            cells = [clean_shared_preview_line(c) for c in stripped.strip("|").split("|")]
            cells = [c for c in cells if c and not set(c) <= {"-", ":", " "}]
            if len(cells) < 2:
                continue
            cleaned = f"{cells[0]}: {', '.join(cells[1:])}"
        else:
            cleaned = clean_shared_preview_line(stripped)
        if len(cleaned) < 12:
            continue
        if _DEAD_END_LINE_RE.search(cleaned) or _UNPUBLISHED_KNOWLEDGE_STAGING_RE.search(raw_line):
            continue

        fallback_lines.append(cleaned)
        score = 0
        if re.search(r"(?<!\d)\d+(?:\.\d+)?\s*%", cleaned):
            score += 4
        if _BOTTLENECK_SIGNAL_RE.search(cleaned):
            score += 3
        if _BOTTLENECK_SECTION_RE.search(section_headings):
            score += 5
        if stripped.startswith(("-", "*", "1.")):
            score += 1
        if score > 0:
            scored_lines.append((-score, idx, cleaned))

    if scored_lines:
        scored_lines.sort()
        chosen = [entry[2] for entry in scored_lines[:2]]
        joined = "; ".join(chosen)
        return (joined[: max_chars - 3].rstrip() + "...") if len(joined) > max_chars else joined

    for cleaned in fallback_lines:
        if len(cleaned) >= 16:
            return (
                (cleaned[: max_chars - 3].rstrip() + "...") if len(cleaned) > max_chars else cleaned
            )
    return ""


def probe_network_reachability(
    timeout_seconds: float = 0.8,
    *,
    force_refresh: bool = False,
) -> NetworkReachability:
    """Detect current external network reachability (`open`, `search_only`, or `offline`).

    Respects `FORERSI_NETWORK_REACHABILITY` when set by the environment or sandbox tests and never
    attempts to bypass proxy, firewall, or sandbox controls.
    """
    global _CACHED_REACHABILITY
    env_override = os.environ.get(NETWORK_REACHABILITY_ENV_VAR, "").strip().lower()
    if env_override in ("open", "search_only", "offline"):
        return env_override  # type: ignore[return-value]

    now = time.monotonic()
    if (
        not force_refresh
        and _CACHED_REACHABILITY is not None
        and (now - _CACHED_REACHABILITY[0]) < _REACHABILITY_TTL_SECONDS
    ):
        return _CACHED_REACHABILITY[1]

    bound_timeout = max(0.3, float(timeout_seconds))
    reachable = False
    for host in ("api.github.com", "arxiv.org", "api.openalex.org"):
        try:
            with socket.create_connection((host, 443), timeout=bound_timeout):
                reachable = True
                break
        except OSError:
            continue

    status: NetworkReachability
    if not reachable:
        status = "offline"
    elif shutil.which("git") is None:
        status = "search_only"
    else:
        status = "open"
    _CACHED_REACHABILITY = (now, status)
    return status


_NON_HTML_LITERATURE_SUFFIXES = frozenset(
    {
        ".pdf",
        ".tex",
        ".ltx",
        ".bib",
        ".md",
        ".markdown",
        ".txt",
        ".rst",
        ".org",
        ".json",
        ".jsonl",
        ".toml",
        ".yaml",
        ".yml",
        ".csv",
        ".tsv",
        ".xml",
        ".svg",
        ".py",
        ".pyi",
        ".rs",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".cu",
        ".cuh",
        ".h",
        ".hpp",
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
        ".lua",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".bmp",
        ".tiff",
        ".ico",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".zip",
        ".tar",
        ".7z",
        ".whl",
        ".parquet",
    }
)
_HTML_STUB_HEAD_SNIFF_BYTES = 65_536
_HTML_STUB_BODY_SNIFF_BYTES = 524_288
_FULLTEXT_HTML_MARKERS = (
    "ltx_document",
    "ltx_section",
    "ltx_page_main",
)
_ARXIV_ABS_LANDING_MARKERS = (
    "arxiv.org/abs/",
    "/static/browse/",
    'name="citation_arxiv_id"',
    "name='citation_arxiv_id'",
)
_ARXIV_ABS_BODY_MARKERS = (
    'class="abstract',
    "class='abstract",
    'id="abs"',
    "id='abs'",
    'class="dateline"',
)
_SCHOLARLY_META_RE = re.compile(
    r"""name=["']citation_(?:pdf_url|title)["']""",
    flags=re.IGNORECASE,
)
_HTML_TAG_STRIP_RE = re.compile(
    r"(?is)<(?:script|style|head)\b[^>]*>.*?</(?:script|style|head)>|<[^>]+>"
)


def is_abstract_or_landing_stub_file(path: Path) -> bool:
    """Return `True` when `path` is an HTML abstract or paper-landing stub rather than a full text.

    Called by `list_cached_corpus_entries`, `list_cached_literature_stubs`, and `external_refs`
    validation so arXiv `/abs/` or scholarly abstract landing HTML pages in `cache/literature/`
    (including extensionless/numeric `curl -LO` saves such as `2502.00001`) are never counted or
    cited as read full-text papers while preserving full-text PDFs, LaTeX/text sources, large
    scholarly full-text HTML articles (`arxiv.org/html`, `ar5iv`, PMC, Nature, ACM), official API
    docs (even `torch_abs.html` or `python_abstract.html`), and engineering blogs.
    """
    if not path.is_file():
        return False
    suffix = path.suffix.lower()
    if suffix in _NON_HTML_LITERATURE_SUFFIXES:
        return False
    try:
        with path.open("rb") as handle:
            head_raw = handle.read(_HTML_STUB_HEAD_SNIFF_BYTES)
    except OSError:
        return False
    if not head_raw or b"\x00" in head_raw[:2048] or head_raw.lstrip().startswith(b"%PDF-"):
        return False
    head_text = head_raw.decode("utf-8", errors="ignore")
    head_low = head_text.lower()
    if suffix not in (".html", ".htm"):
        prefix_low = head_low[:4096].lstrip()
        if not (prefix_low.startswith(("<!doctype html", "<html")) or "<html" in prefix_low[:1024]):
            return False
    if any(marker in head_low for marker in _FULLTEXT_HTML_MARKERS):
        return False
    if any(marker in head_low for marker in _ARXIV_ABS_LANDING_MARKERS) and any(
        marker in head_low for marker in _ARXIV_ABS_BODY_MARKERS
    ):
        return True
    if _SCHOLARLY_META_RE.search(head_text):
        body_text = head_text
        if len(head_raw) == _HTML_STUB_HEAD_SNIFF_BYTES:
            with suppress(OSError), path.open("rb") as handle:
                body_text = handle.read(_HTML_STUB_BODY_SNIFF_BYTES).decode(
                    "utf-8", errors="ignore"
                )
        if any(marker in body_text.lower() for marker in _FULLTEXT_HTML_MARKERS):
            return False
        visible_text = " ".join(_HTML_TAG_STRIP_RE.sub(" ", body_text).split())
        if len(visible_text) < 10_000:
            return True
    return False


_CACHE_STAGING_SUFFIXES = (".tmp", ".part", ".partial", ".lock")


def _is_cache_staging_name(name: str) -> bool:
    """Return `True` for dot-hidden or in-flight atomic download/clone staging filenames."""
    if not name or name.startswith("."):
        return True
    lower = name.lower()
    return lower.endswith(_CACHE_STAGING_SUFFIXES) or ".tmp-" in lower or ".tmp." in lower


def resolve_scoped_cache_namespace(session_dir: Path) -> str:
    """Return the logical `SharedCache` subdirectory name matching `session_dir.name` when path-safe."""
    resolved = session_dir.expanduser().resolve()
    raw_name = (resolved.name or "").strip()
    if (
        raw_name
        and raw_name not in (".", "..")
        and "/" not in raw_name
        and "\\" not in raw_name
        and "\x00" not in raw_name
        and not _is_cache_staging_name(raw_name)
    ):
        return raw_name
    try:
        return sanitize_scope_token(raw_name or "session")
    except ValueError:
        return "session"


def _read_session_cited_cache_relpaths(
    session_dir: Path,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(literature_rels, repo_rels)` explicitly cited in `session_dir`'s `external_refs`."""
    db_path = session_dir.expanduser().resolve() / "explorations" / "lineage.sqlite3"
    if not db_path.is_file():
        return frozenset(), frozenset()
    lit_rels: set[str] = set()
    repo_rels: set[str] = set()
    with suppress(OSError, sqlite3.Error, ValueError, TypeError):
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
        try:
            rows = conn.execute("SELECT external_refs FROM explorations").fetchall()
        finally:
            conn.close()
        for (raw_val,) in rows:
            if not isinstance(raw_val, str) or not raw_val.strip():
                continue
            with suppress(json.JSONDecodeError):
                refs = json.loads(raw_val)
                if not isinstance(refs, list):
                    continue
                for entry in refs:
                    if not isinstance(entry, str):
                        continue
                    norm = entry.replace("\\", "/").strip()
                    low = norm.lower()
                    for kind, target_set in (("literature", lit_rels), ("repos", repo_rels)):
                        marker = f"cache/{kind}/"
                        rel: str | None = None
                        if low.startswith(marker):
                            rel = norm[len(marker) :].strip("/")
                        elif (idx := low.find(f"/{marker}")) >= 0:
                            rel = norm[idx + len(marker) + 1 :].strip("/")
                        if rel and ".." not in Path(rel).parts:
                            target_set.add(rel)
    return frozenset(lit_rels), frozenset(repo_rels)


_LATEX_BUNDLE_EXTENSIONS = frozenset({".tex", ".bib", ".sty", ".cls"})


def _is_nonempty_literature_entry(path: Path) -> bool:
    """Return `True` for a non-empty file (`st_size > 0`) or a directory holding at least one non-empty file."""
    if path.is_file():
        try:
            return path.stat().st_size > 0
        except OSError:
            return False
    if not path.is_dir():
        return False
    with suppress(OSError):
        for child in path.iterdir():
            if _is_cache_staging_name(child.name):
                continue
            if child.is_file():
                with suppress(OSError):
                    if child.stat().st_size > 0:
                        return True
            elif child.is_dir():
                with suppress(OSError):
                    for grand in child.iterdir():
                        if not _is_cache_staging_name(grand.name) and grand.is_file():
                            with suppress(OSError):
                                if grand.stat().st_size > 0:
                                    return True
    return False


def _is_latex_paper_bundle_dir(path: Path) -> bool:
    """Return `True` when `path` is a single unpacked LaTeX paper source directory (not a session scope dir)."""
    if not path.is_dir():
        return False
    with suppress(OSError):
        for child in path.iterdir():
            if (
                not _is_cache_staging_name(child.name)
                and child.is_file()
                and child.suffix.lower() in _LATEX_BUNDLE_EXTENSIONS
            ):
                return True
    return False


def _iter_unscoped_literature_candidates(literature_dir: Path) -> list[Path]:
    """Yield flat files, single LaTeX paper bundle dirs, and 1-level children of session-scoped subdirs."""
    candidates: list[Path] = []
    with suppress(OSError):
        for entry in literature_dir.iterdir():
            if _is_cache_staging_name(entry.name):
                continue
            if entry.is_file():
                candidates.append(entry)
            elif entry.is_dir():
                if _is_latex_paper_bundle_dir(entry):
                    candidates.append(entry)
                else:
                    with suppress(OSError):
                        for nested in entry.iterdir():
                            if not _is_cache_staging_name(nested.name):
                                candidates.append(nested)
    return candidates


def _resolve_effective_cache_scope(
    *,
    scope: str | None,
    session_dir: Path | None,
) -> str | None:
    if scope and scope.strip():
        raw_scope = scope.strip()
        if (
            raw_scope not in (".", "..")
            and "/" not in raw_scope
            and "\\" not in raw_scope
            and "\x00" not in raw_scope
            and not _is_cache_staging_name(raw_scope)
        ):
            return raw_scope
        return sanitize_scope_token(raw_scope)
    if session_dir is not None:
        return resolve_scoped_cache_namespace(session_dir)
    return None


def _is_git_repo_dir(path: Path) -> bool:
    """Return `True` when `path` is a Git working tree or bare repository directory."""
    return path.is_dir() and ((path / ".git").exists() or (path / "HEAD").is_file())


def list_cached_literature_stubs(
    literature_dir: Path | None,
    *,
    scope: str | None = None,
    session_dir: Path | None = None,
) -> tuple[Path, ...]:
    """Return on-disk HTML abstract/landing stub files inside `literature_dir` excluded from full texts.

    When `scope` or `session_dir` is given, inspects only that session/domain's scoped subdirectory
    plus any flat files explicitly cited by `session_dir`, isolating stub views across sibling domains.
    """
    stubs: list[Path] = []
    if literature_dir is None or not literature_dir.is_dir():
        return ()
    effective_scope = _resolve_effective_cache_scope(scope=scope, session_dir=session_dir)
    candidates: list[Path] = []
    seen: set[Path] = set()
    if effective_scope is not None:
        scoped_dir = literature_dir / effective_scope
        if scoped_dir.is_dir():
            with suppress(OSError):
                for entry in scoped_dir.iterdir():
                    if not _is_cache_staging_name(entry.name) and entry not in seen:
                        seen.add(entry)
                        candidates.append(entry)
        if session_dir is not None:
            lit_rels, _ = _read_session_cited_cache_relpaths(session_dir)
            for rel in lit_rels:
                cand = literature_dir / rel
                if cand.is_file() and not _is_cache_staging_name(cand.name) and cand not in seen:
                    seen.add(cand)
                    candidates.append(cand)
    else:
        for entry in _iter_unscoped_literature_candidates(literature_dir):
            if entry not in seen:
                seen.add(entry)
                candidates.append(entry)

    for entry in sorted(candidates, key=lambda p: (-_entry_mtime_ns(p), p.name)):
        if is_abstract_or_landing_stub_file(entry):
            stubs.append(entry)
    return tuple(stubs)


def list_cached_corpus_entries(
    *,
    literature_dir: Path | None,
    repos_dir: Path | None,
    scope: str | None = None,
    session_dir: Path | None = None,
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Return `(cached_fulltext_entries, cached_git_repo_dirs)` sorted newest-first by `mtime`.

    When `scope` or `session_dir` is provided, isolates display & counts to that logical
    `<scope>/` namespace plus any flat cache entries explicitly referenced by `session_dir`'s
    `ExplorationPool` (preventing unrelated sibling domains on the same machine from flooding
    Top-8 previews or counts), while filtering out in-flight `.tmp` / `.part` staging files.
    """
    effective_scope = _resolve_effective_cache_scope(scope=scope, session_dir=session_dir)
    cited_lit_rels: frozenset[str] = frozenset()
    cited_repo_rels: frozenset[str] = frozenset()
    if session_dir is not None:
        cited_lit_rels, cited_repo_rels = _read_session_cited_cache_relpaths(session_dir)

    papers: list[Path] = []
    seen_papers: set[Path] = set()
    if literature_dir is not None and literature_dir.is_dir():
        if effective_scope is not None:
            scoped_lit = literature_dir / effective_scope
            if scoped_lit.is_dir():
                with suppress(OSError):
                    for entry in scoped_lit.iterdir():
                        if (
                            not _is_cache_staging_name(entry.name)
                            and _is_nonempty_literature_entry(entry)
                            and not is_abstract_or_landing_stub_file(entry)
                            and entry not in seen_papers
                        ):
                            seen_papers.add(entry)
                            papers.append(entry)
            for rel in cited_lit_rels:
                cand = literature_dir / rel
                if (
                    _is_nonempty_literature_entry(cand)
                    and not _is_cache_staging_name(cand.name)
                    and not is_abstract_or_landing_stub_file(cand)
                    and cand not in seen_papers
                ):
                    seen_papers.add(cand)
                    papers.append(cand)
        else:
            for entry in _iter_unscoped_literature_candidates(literature_dir):
                if (
                    _is_nonempty_literature_entry(entry)
                    and not is_abstract_or_landing_stub_file(entry)
                    and entry not in seen_papers
                ):
                    seen_papers.add(entry)
                    papers.append(entry)
    papers.sort(key=lambda p: (-_entry_mtime_ns(p), p.name))

    repos: list[Path] = []
    seen_repos: set[Path] = set()
    if repos_dir is not None and repos_dir.is_dir():
        if effective_scope is not None:
            scoped_repos = repos_dir / effective_scope
            if scoped_repos.is_dir():
                with suppress(OSError):
                    for entry in scoped_repos.iterdir():
                        if (
                            not _is_cache_staging_name(entry.name)
                            and _is_git_repo_dir(entry)
                            and entry not in seen_repos
                        ):
                            seen_repos.add(entry)
                            repos.append(entry)
            for rel in cited_repo_rels:
                top_cand = repos_dir / rel
                cand = top_cand
                while cand != repos_dir and cand != cand.parent and not _is_git_repo_dir(cand):
                    cand = cand.parent
                if (
                    cand != repos_dir
                    and _is_git_repo_dir(cand)
                    and not _is_cache_staging_name(cand.name)
                    and cand not in seen_repos
                ):
                    seen_repos.add(cand)
                    repos.append(cand)
        else:
            with suppress(OSError):
                for entry in repos_dir.iterdir():
                    if _is_cache_staging_name(entry.name) or not entry.is_dir():
                        continue
                    if _is_git_repo_dir(entry):
                        if entry not in seen_repos:
                            seen_repos.add(entry)
                            repos.append(entry)
                    else:
                        with suppress(OSError):
                            for nested in entry.iterdir():
                                if (
                                    not _is_cache_staging_name(nested.name)
                                    and _is_git_repo_dir(nested)
                                    and nested not in seen_repos
                                ):
                                    seen_repos.add(nested)
                                    repos.append(nested)
    repos.sort(key=lambda p: (-_entry_mtime_ns(p), p.name))
    return tuple(papers), tuple(repos)


def is_operator_intent_entry_heading(line: str) -> bool:
    """Return whether `line` is a UTC-timestamped `operator_intent.md` top-level entry heading."""
    return bool(_OPERATOR_INTENT_HEADING_RE.match(line.strip()))


def is_task_charter_intent_source(source_title: str) -> bool:
    """Return whether `source_title` denotes a synthesized task-charter or revision-update block."""
    return source_title.strip().startswith(_TASK_CHARTER_INTENT_SOURCE_PREFIXES)


def extract_operator_intent_headings(raw_text: str) -> list[str]:
    """Return stripped `[YYYY-MM-DD HH:MM:SSZ] <source>` headings from `operator_intent.md`."""
    return [
        " ".join(line.strip()[3:].split())
        for line in raw_text.splitlines()
        if is_operator_intent_entry_heading(line)
    ]


def split_operator_intent_document(raw_text: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Split `operator_intent.md` on UTC-timestamped headings into `(preamble, [(full_block, source_title, body_text), ...])`."""
    parts = _OPERATOR_INTENT_ENTRY_SPLIT_RE.split(raw_text)
    preamble = ""
    blocks: list[tuple[str, str, str]] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        first_line, _, body = cleaned.partition("\n")
        if is_operator_intent_entry_heading(first_line):
            _, _, raw_source = first_line.partition("] ")
            blocks.append((cleaned, raw_source.strip(), body.strip()))
        elif not preamble:
            preamble = cleaned
        elif blocks:
            prev_full, prev_source, prev_body = blocks[-1]
            merged_full = f"{prev_full}\n\n{cleaned}"
            merged_body = f"{prev_body}\n\n{cleaned}".strip() if prev_body else cleaned
            blocks[-1] = (merged_full, prev_source, merged_body)
    return preamble, blocks


def count_cached_corpus_entries(
    *,
    literature_dir: Path | None,
    repos_dir: Path | None,
    scope: str | None = None,
    session_dir: Path | None = None,
) -> tuple[int, int]:
    """Return `(cached_fulltext_papers, cached_git_repos)` on disk, optionally scoped to `scope`/`session_dir`."""
    papers, repos = list_cached_corpus_entries(
        literature_dir=literature_dir,
        repos_dir=repos_dir,
        scope=scope,
        session_dir=session_dir,
    )
    return len(papers), len(repos)
