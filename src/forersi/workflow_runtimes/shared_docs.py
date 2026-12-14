# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Scoped session message space (`global`, `workgroup`, `member`) under `<session>/shared/`."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from forersi.utils.paths import write_private_text

__all__ = [
    "CODE_EXTENSIONS",
    "EPHEMERAL_SHARED_DIRS",
    "MESSAGES_DIR_NAME",
    "PER_ITEM_WRAPPER_RE",
    "SHARED_DIR_NAME",
    "TEXT_EXTENSIONS",
    "WORKGROUPS_SHARED_DIR_NAME",
    "SharedDocEntry",
    "SharedDocs",
    "SharedVisibilityScope",
]

type SharedVisibilityScope = Literal["global", "workgroup", "member"]

SHARED_DIR_NAME = "shared"
MESSAGES_DIR_NAME = "messages"
WORKGROUPS_SHARED_DIR_NAME = "workgroups"
MAX_SHARED_PREVIEW_BYTES = 512 * 1024
EPHEMERAL_SHARED_DIRS = frozenset(
    {"state", "locks", "runs", "tmp", "temp", "logs", "cache", "artifacts"}
)
CODE_EXTENSIONS = frozenset(
    {
        ".py",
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

    def workgroup_directory(self, workgroup_name: str) -> Path:
        """Return `<session>/shared/workgroups/<workgroup_name>` for same-group shared files."""
        token = sanitize_scope_token(workgroup_name)
        return self.directory / WORKGROUPS_SHARED_DIR_NAME / token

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
        """List readable files in `<session>/shared/` filtered by the viewer's visibility scope.

        When `viewer_workgroup` and `viewer_member` are both `None` (oversight roles and the
        `Work progress -> Message space` UI), all entries across global, workgroup, and direct
        scopes are returned. Otherwise, only `global` entries, same-`workgroup` entries matching
        `viewer_workgroup`, and `member` entries matching `viewer_member` are returned.
        """
        entries: list[SharedDocEntry] = []
        if not self.directory.is_dir():
            return entries

        oversight_view = viewer_workgroup is None and viewer_member is None
        candidates = sorted(
            (p for p in self.directory.rglob("*") if p.is_file()),
            key=lambda p: p.relative_to(self.directory).as_posix(),
        )
        for path in candidates:
            resolved = path.resolve()
            if not resolved.is_relative_to(self.directory):
                continue
            rel = resolved.relative_to(self.directory)
            if any(
                part.startswith(".")
                or part == "__pycache__"
                or part.lower() in EPHEMERAL_SHARED_DIRS
                for part in rel.parts[:-1]
            ) or resolved.name.startswith("."):
                continue
            suffix = resolved.suffix.lower()
            if suffix not in TEXT_EXTENSIONS:
                continue
            if suffix in SHELL_WRAPPER_EXTENSIONS and PER_ITEM_WRAPPER_RE.search(resolved.stem):
                continue
            try:
                size = resolved.stat().st_size
            except OSError:
                continue
            if size == 0:
                continue

            scope, audience, is_msg, group = classify_shared_path(rel)
            if (
                not is_msg
                and suffix not in (".md", ".markdown")
                and suffix not in CODE_EXTENSIONS
                and size > MAX_SHARED_PREVIEW_BYTES
            ):
                continue
            if is_msg and not include_messages:
                continue
            if not oversight_view:
                if scope == "workgroup" and audience != viewer_workgroup:
                    continue
                if scope == "member" and (viewer_member is None or audience != viewer_member):
                    continue

            rel_posix = rel.as_posix()
            scope_tag = "global" if scope == "global" else f"{scope}:{audience}"
            entries.append(
                build_shared_entry(
                    key=f"shared/{rel_posix}",
                    group=group,
                    badge=f"{scope_tag} · shared/{rel_posix} · {format_byte_size(size)}",
                    path=resolved,
                    root=self.directory,
                    scope=scope,
                    audience=audience,
                    is_message_channel=is_msg,
                )
            )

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

    def prompt_entries(
        self,
        *,
        viewer_workgroup: str | None = None,
        viewer_member: str | None = None,
        include_messages: bool = True,
        limit: int = 28,
    ) -> tuple[list[SharedDocEntry], int]:
        """Select up to `limit` visible `shared/` entries balanced across subdirectories.

        Root reference docs and active message channels take priority, followed by deterministic
        round-robin selection across workgroup and capability subdirectories (`tools/`, `sim/`,
        `profiles/`, `scripts/`, `benchmarks/`, ...) so no populous folder silently starves
        sibling shared tools from the prompt index. Returns `(selected_entries, omitted_count)`.
        """
        all_entries = self.list_entries(
            viewer_workgroup=viewer_workgroup,
            viewer_member=viewer_member,
            include_messages=include_messages,
        )
        if len(all_entries) <= limit:
            return (all_entries, 0)

        rank_by_key = {entry.key: idx for idx, entry in enumerate(all_entries)}
        selected: list[SharedDocEntry] = []
        buckets: dict[str, list[SharedDocEntry]] = {}
        for entry in all_entries:
            if (entry.group == "" or entry.is_message_channel) and len(selected) < limit:
                selected.append(entry)
            else:
                buckets.setdefault(entry.group, []).append(entry)

        bucket_keys = list(buckets)
        cursor = 0
        while len(selected) < limit and bucket_keys:
            active_keys: list[str] = []
            for group_key in bucket_keys:
                group_items = buckets[group_key]
                if cursor < len(group_items):
                    selected.append(group_items[cursor])
                    if len(selected) >= limit:
                        break
                    if cursor + 1 < len(group_items):
                        active_keys.append(group_key)
            bucket_keys = active_keys
            cursor += 1

        selected.sort(key=lambda e: rank_by_key[e.key])
        return (selected, max(0, len(all_entries) - len(selected)))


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
                summary = " · ".join(h2_titles)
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
                summary = stripped[:140]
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


def format_byte_size(num_bytes: int) -> str:
    """Format byte size compactly (`840 B`, `18.2 KB`)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    return f"{num_bytes / 1024:.1f} KB"
