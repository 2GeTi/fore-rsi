# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Scoped session message space (`global`, `workgroup`, `member`) under `<session>/shared/`."""

from __future__ import annotations

import os
import re
import shutil
import socket
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from forersi.utils.paths import write_private_text

__all__ = [
    "CODE_EXTENSIONS",
    "EPHEMERAL_SHARED_DIRS",
    "MESSAGES_DIR_NAME",
    "NETWORK_REACHABILITY_ENV_VAR",
    "PER_ITEM_WRAPPER_RE",
    "SHARED_DIR_NAME",
    "TEXT_EXTENSIONS",
    "WORKGROUPS_SHARED_DIR_NAME",
    "NetworkReachability",
    "SharedDocEntry",
    "SharedDocs",
    "SharedVisibilityScope",
    "count_cached_corpus_entries",
    "extract_session_untested_leads",
    "extract_untested_corpus_leads",
    "normalize_team_message_newlines",
    "probe_network_reachability",
]

type SharedVisibilityScope = Literal["global", "workgroup", "member"]
type NetworkReachability = Literal["open", "search_only", "offline"]

NETWORK_REACHABILITY_ENV_VAR = "FORERSI_NETWORK_REACHABILITY"
_REACHABILITY_TTL_SECONDS = 120.0
_CACHED_REACHABILITY: tuple[float, NetworkReachability] | None = None
_EXTERNAL_URL_OR_ARXIV_RE = re.compile(
    r"(?:https?://[^\s<>()\[\]\"'`,;]+|arXiv:\d{4}\.\d{4,5})",
    re.IGNORECASE,
)

SHARED_DIR_NAME = "shared"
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


@dataclass(frozen=True, slots=True)
class _VisibleSharedCandidate:
    """Lightweight stat metadata for one visible file under `<session>/shared/`."""

    rel_posix: str
    path: Path
    suffix: str
    is_markdown: bool
    scope: SharedVisibilityScope
    audience: str
    is_message_channel: bool
    group: str
    mtime_ns: int
    size: int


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
        self._viewer_snapshots: dict[str, dict[str, tuple[int, int]]] = {}

    def reset_viewer(self, viewer_member: str | None = None) -> None:
        """Clear seen `(mtime_ns, size)` markers for `viewer_member` (or all viewers when `None`)."""
        if viewer_member is None:
            self._viewer_snapshots.clear()
            return
        cleaned = viewer_member.strip()
        if cleaned:
            self._viewer_snapshots.pop(cleaned, None)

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

    def _scan_visible_candidates(
        self,
        *,
        viewer_workgroup: str | None = None,
        viewer_member: str | None = None,
        include_messages: bool = True,
    ) -> list[_VisibleSharedCandidate]:
        """Scan `<session>/shared/` via `stat()` without reading full file bodies."""
        found: list[_VisibleSharedCandidate] = []
        if not self.directory.is_dir():
            return found

        oversight_view = viewer_workgroup is None and viewer_member is None
        paths = sorted(
            (p for p in self.directory.rglob("*") if p.is_file()),
            key=lambda p: p.relative_to(self.directory).as_posix(),
        )
        for path in paths:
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
                st = resolved.stat()
            except OSError:
                continue
            if st.st_size == 0:
                continue

            scope, audience, is_msg, group = classify_shared_path(rel)
            is_md = suffix in (".md", ".markdown")
            if (
                not is_msg
                and not is_md
                and suffix not in CODE_EXTENSIONS
                and st.st_size > MAX_SHARED_PREVIEW_BYTES
            ):
                continue
            if is_msg and not include_messages:
                continue
            if not oversight_view:
                if scope == "workgroup" and audience != viewer_workgroup:
                    continue
                if scope == "member" and (viewer_member is None or audience != viewer_member):
                    continue

            found.append(
                _VisibleSharedCandidate(
                    rel_posix=rel.as_posix(),
                    path=resolved,
                    suffix=suffix,
                    is_markdown=is_md,
                    scope=scope,
                    audience=audience,
                    is_message_channel=is_msg,
                    group=group,
                    mtime_ns=st.st_mtime_ns,
                    size=st.st_size,
                )
            )
        return found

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
        candidates = self._scan_visible_candidates(
            viewer_workgroup=viewer_workgroup,
            viewer_member=viewer_member,
            include_messages=include_messages,
        )
        entries: list[SharedDocEntry] = []
        for cand in candidates:
            scope_tag = "global" if cand.scope == "global" else f"{cand.scope}:{cand.audience}"
            entries.append(
                build_shared_entry(
                    key=f"shared/{cand.rel_posix}",
                    group=cand.group,
                    badge=f"{scope_tag} · shared/{cand.rel_posix} · {format_byte_size(cand.size)}",
                    path=cand.path,
                    root=self.directory,
                    scope=cand.scope,
                    audience=cand.audience,
                    is_message_channel=cand.is_message_channel,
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

    def render_prompt_index(
        self,
        *,
        viewer_workgroup: str | None = None,
        viewer_member: str | None = None,
        include_messages: bool = True,
        reuse_hint: bool = False,
    ) -> str:
        """Render a compact 4-8 line panoramic `shared/` map with inline `(new)` / `(updated)` tags.

        Keeps every global ledger, profile, runbook, and reusable script directory visible so
        long-horizon turns never suffer recency-bias amnesia over earlier `shared/` assets, while
        replacing repeated absolute paths, `[global]` tags, and raw JSON/code excerpts with
        `shared/`-relative paths and per-viewer inline change tags.
        """
        candidates = self._scan_visible_candidates(
            viewer_workgroup=viewer_workgroup,
            viewer_member=viewer_member,
            include_messages=include_messages,
        )
        clean_viewer = (viewer_member or "").strip()
        track_viewer = bool(
            clean_viewer and not (clean_viewer.startswith("<") and clean_viewer.endswith(">"))
        )
        if not candidates:
            if track_viewer:
                self._viewer_snapshots.setdefault(clean_viewer, {})
            return ""

        prior = self._viewer_snapshots.get(clean_viewer) if track_viewer else None
        current_snap = {cand.rel_posix: (cand.mtime_ns, cand.size) for cand in candidates}
        change_tags: dict[str, str] = {}
        if prior is not None:
            for cand in candidates:
                if cand.rel_posix not in prior:
                    change_tags[cand.rel_posix] = "new"
                elif prior[cand.rel_posix] != (cand.mtime_ns, cand.size):
                    change_tags[cand.rel_posix] = "updated"
        if track_viewer:
            self._viewer_snapshots[clean_viewer] = current_snap

        root_docs = [c for c in candidates if c.group == "" and c.is_markdown]
        root_other = [c for c in candidates if c.group == "" and not c.is_markdown]
        msg_channels = [c for c in candidates if c.is_message_channel]
        subdirs: dict[str, list[_VisibleSharedCandidate]] = {}
        for cand in candidates:
            if cand.group == "" or cand.is_message_channel:
                continue
            parts = cand.rel_posix.split("/")
            folder = (
                f"{parts[0]}/{parts[1]}"
                if len(parts) >= 3 and parts[0] == WORKGROUPS_SHARED_DIR_NAME
                else parts[0]
            )
            subdirs.setdefault(folder, []).append(cand)

        def format_item(
            cand: _VisibleSharedCandidate,
            display_path: str,
            *,
            include_md_title: bool = False,
        ) -> str:
            tag = change_tags.get(cand.rel_posix, "")
            title_note = _extract_distinct_markdown_title(cand.path) if include_md_title else ""
            if title_note and tag:
                return f"`{display_path}` ({title_note}, {tag})"
            if title_note:
                return f"`{display_path}` ({title_note})"
            if tag:
                return f"`{display_path}` ({tag})"
            return f"`{display_path}`"

        def compact_bucket(
            items: list[_VisibleSharedCandidate],
            *,
            strip_prefix: str = "",
            max_shown: int = 8,
            include_md_title: bool = False,
        ) -> str:
            ordered = sorted(
                items,
                key=lambda c: (
                    0 if c.rel_posix in change_tags else 1,
                    0 if c.is_markdown else 1,
                    c.rel_posix,
                ),
            )
            shown = ordered[:max_shown]
            rendered = [
                format_item(
                    c,
                    c.rel_posix[len(strip_prefix) :]
                    if strip_prefix and c.rel_posix.startswith(strip_prefix)
                    else c.rel_posix,
                    include_md_title=include_md_title,
                )
                for c in shown
            ]
            if len(ordered) > len(shown):
                rendered.append(f"(+{len(ordered) - len(shown)} more)")
            return ", ".join(rendered)

        hint = (
            "reuse existing tools and check ledgers directly"
            if reuse_hint
            else "open relevant files directly by path"
        )
        lines = [f"Shared files in `{self.directory}` ({hint}):"]
        if root_docs:
            lines.append(
                "- Docs: " + compact_bucket(root_docs, max_shown=10, include_md_title=True)
            )
        if root_other:
            lines.append("- Scripts & data: " + compact_bucket(root_other, max_shown=10))
        if subdirs:
            ordered_folders = sorted(
                subdirs,
                key=lambda folder: (
                    0 if any(c.rel_posix in change_tags for c in subdirs[folder]) else 1,
                    0 if folder.startswith(f"{WORKGROUPS_SHARED_DIR_NAME}/") else 1,
                    folder,
                ),
            )
            shown_folders = ordered_folders[:5]
            for folder in shown_folders:
                folder_items = subdirs[folder]
                lines.append(
                    f"- `{folder}/`: "
                    + compact_bucket(
                        folder_items,
                        strip_prefix=f"{folder}/",
                        max_shown=8,
                        include_md_title=(len(folder_items) <= 2),
                    )
                )
            if len(ordered_folders) > len(shown_folders):
                extra_folders = ordered_folders[len(shown_folders) :]
                preview = ", ".join(f"`{name}/`" for name in extra_folders[:4])
                more = f" (+{len(extra_folders) - 4} more)" if len(extra_folders) > 4 else ""
                lines.append(f"- Other folders: {preview}{more}")
        if msg_channels:
            lines.append(
                f"- `{MESSAGES_DIR_NAME}/`: "
                + compact_bucket(
                    msg_channels,
                    strip_prefix=f"{MESSAGES_DIR_NAME}/",
                    max_shown=6,
                )
            )
        return "\n".join(lines)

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


def _extract_distinct_markdown_title(path: Path) -> str:
    """Return a concise `# Heading` title from `path` only when it adds info beyond `path.stem`."""
    try:
        with path.open("rb") as handle:
            head = handle.read(2048).decode("utf-8", errors="replace")
    except OSError:
        return ""
    for raw_line in head.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("#"):
            heading = clean_shared_preview_line(re.sub(r"^#+\s*", "", stripped))
            if not heading:
                return ""
            norm_heading = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", heading.lower())
            norm_stem = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", path.stem.lower())
            if not norm_heading or norm_heading == norm_stem:
                return ""
            return heading[:48].rstrip() + ("…" if len(heading) > 48 else "")
    return ""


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


def count_cached_corpus_entries(
    *,
    literature_dir: Path | None,
    repos_dir: Path | None,
) -> tuple[int, int]:
    """Return `(cached_fulltext_papers, cached_git_repos)` on disk in O(entries)."""
    papers = 0
    if literature_dir is not None and literature_dir.is_dir():
        with suppress(OSError):
            for entry in literature_dir.iterdir():
                if not entry.name.startswith(".") and (entry.is_dir() or entry.is_file()):
                    papers += 1
    repos = 0
    if repos_dir is not None and repos_dir.is_dir():
        with suppress(OSError):
            for entry in repos_dir.iterdir():
                if (
                    not entry.name.startswith(".")
                    and entry.is_dir()
                    and ((entry / ".git").exists() or (entry / "HEAD").is_file())
                ):
                    repos += 1
    return papers, repos


def extract_session_untested_leads(corpus_path: Path, items: Sequence[object]) -> list[str]:
    """Read `corpus_path` and return external leads not yet referenced across non-rejected `items`."""
    if not corpus_path.is_file():
        return []
    corpus_text = ""
    with suppress(OSError, UnicodeError):
        corpus_text = corpus_path.read_text(encoding="utf-8", errors="replace")
    if not corpus_text.strip():
        return []
    tested_refs: list[str] = []
    for item in items:
        if getattr(item, "status", None) == "rejected":
            continue
        tested_refs.extend(getattr(item, "external_refs", ()) or ())
        if desc := getattr(item, "description", None):
            tested_refs.append(str(desc))
        if summary := getattr(item, "analysis_summary", None):
            tested_refs.append(str(summary))
    return extract_untested_corpus_leads(corpus_text, tested_references=tested_refs)


def extract_untested_corpus_leads(
    corpus_markdown: str,
    *,
    tested_references: Sequence[str],
) -> list[str]:
    """Return distinct external URLs / arXiv IDs in `corpus_markdown` absent from `tested_references`."""
    if not corpus_markdown.strip():
        return []
    tested_blob = "\n".join(tested_references).lower()
    untested: list[str] = []
    seen: set[str] = set()
    for match in _EXTERNAL_URL_OR_ARXIV_RE.finditer(corpus_markdown):
        lead = match.group(0).rstrip(".,;:)]}")
        norm = lead.lower()
        arxiv_num_match = re.search(r"(\d{4}\.\d{4,5})", norm)
        key = arxiv_num_match.group(1) if arxiv_num_match else norm
        if key in seen:
            continue
        seen.add(key)
        if key not in tested_blob and norm not in tested_blob:
            untested.append(lead)
    return untested
