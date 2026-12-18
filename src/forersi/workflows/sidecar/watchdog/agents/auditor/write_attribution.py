# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Four-harness `AuditorAgent` transcript write-tool attribution for concurrent Watchdog rollbacks.

Streams appended `Auditor` conversation transcripts (`pi`, `codex`, `claude`, `agy`) from recorded
pre-review byte offsets and matches only genuine write/edit/mutating-shell tool payloads against
changed disk paths so concurrent teammates' `shared/` and `knowledge_base/` writes are preserved.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.saved_transcript import (
    discover_saved_members,
    list_saved_member_transcript_files,
)

from ...checkpoint import AUDITORS_WORKGROUP_NAME

if TYPE_CHECKING:
    from .agent import AuditorAgent

__all__ = [
    "capture_auditor_transcript_offsets",
    "collect_auditor_write_tool_payloads",
    "discover_saved_auditor_transcript_files",
    "git_head_mutated_in_write_payloads",
    "path_referenced_in_write_payloads",
]

WRITE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "write_file",
        "write_to_file",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
        "apply_patch",
        "patch_file",
        "create_file",
        "delete_file",
        "str_replace_editor",
        "str_replace_based_edit_tool",
        "write",
        "edit",
        "multiedit",
        "notebookedit",
        "file_change",
        "filechange",
    }
)
SHELL_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "bash",
        "run_command",
        "shell_command",
        "exec_command",
        "shell",
        "command_execution",
        "commandexecution",
        "local_shell_call",
        "terminal",
    }
)
READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read_file",
        "view_file",
        "view_file_outline",
        "view_code_item",
        "read",
        "grep",
        "grep_search",
        "glob",
        "find_by_name",
        "list_dir",
        "ls",
        "read_resource",
        "list_resources",
        "search_web",
        "read_url_content",
    }
)
READ_ONLY_SHELL_PREFIX_RE = re.compile(
    r"^\s*(?:cat|head|tail|less|more|ls|ll|find|rg|grep|egrep|fgrep|stat|wc|file|du|df|pwd|"
    r"git\s+(?:status|diff|log|show|rev-parse|ls-files|cat-file))\b"
)
SHELL_CONTROL_OR_REDIRECT_RE = re.compile(r"(?:&&|\|\||[;|><`\r\n]|\$\()")
FIND_MUTATION_FLAG_RE = re.compile(
    r"(?:^|\s)-(?:delete|exec|execdir|ok|okdir|fprint0?|fprintf|fls)\b"
)
GIT_OUTPUT_FLAG_RE = re.compile(r"(?:^|\s)(?:-o|--output)(?:=|\s|$)")
GIT_HEAD_MUTATION_RE = re.compile(
    r"\bgit\b.*\b(?:commit|reset|checkout|switch|merge|rebase|cherry-pick|revert|pull|am|update-ref|branch)\b",
    re.IGNORECASE | re.DOTALL,
)
GIT_HEAD_MUTATION_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "commit",
        "reset",
        "checkout",
        "switch",
        "merge",
        "rebase",
        "cherry-pick",
        "revert",
        "pull",
        "am",
        "update-ref",
    }
)
GIT_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-c",
        "--namespace",
        "--super-prefix",
        "--exec-path",
        "--config-env",
    }
)
SHELL_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
TOP_LEVEL_MUTABLE_BUCKETS: frozenset[str] = frozenset(
    {
        "shared",
        "knowledge_base",
        "knowledge_base/knowledge",
        "knowledge_base/meta-knowledge",
        "workspaces",
    }
)


def capture_auditor_transcript_offsets(auditor: AuditorAgent | None) -> dict[str, int]:
    """Record byte offsets across `auditor`'s native conversation transcript files."""
    if auditor is None:
        return {}
    offsets: dict[str, int] = {}
    with suppress(OSError):
        for transcript_file in auditor.agent_runtime.conversation_files():
            if transcript_file.is_file():
                resolved = transcript_file.resolve()
                offsets[str(resolved)] = resolved.stat().st_size
    return offsets


def discover_saved_auditor_transcript_files(sidecar_session_dir: Path) -> tuple[Path, ...]:
    """Return saved conversation JSONL files owned by `auditors/*` under `sidecar_session_dir`."""
    resolved_sidecar = sidecar_session_dir.expanduser().resolve()
    if not resolved_sidecar.is_dir():
        return ()
    auditor_members: list[tuple[str, str]] = [
        pair
        for pair in sorted(discover_saved_members(resolved_sidecar))
        if pair[0] == AUDITORS_WORKGROUP_NAME
    ]
    if (AUDITORS_WORKGROUP_NAME, "auditor-1") not in auditor_members:
        auditor_members.append((AUDITORS_WORKGROUP_NAME, "auditor-1"))
    discovered: list[Path] = []
    for workgroup_name, agent_name in auditor_members:
        with suppress(OSError, ValueError):
            for transcript_file in list_saved_member_transcript_files(
                resolved_sidecar,
                workgroup_name,
                agent_name,
            ):
                if transcript_file.is_file():
                    resolved_file = transcript_file.resolve()
                    if resolved_file not in discovered:
                        discovered.append(resolved_file)
    return tuple(discovered)


def collect_auditor_write_tool_payloads(
    auditor: AuditorAgent | None,
    baseline_offsets: dict[str, int],
    *,
    sidecar_session_dir: Path | None = None,
) -> tuple[tuple[str, ...], bool]:
    """Stream `auditor`'s appended transcripts to EOF and return `(write_payloads, has_readable_transcript)`."""
    candidate_files: list[Path] = []
    if auditor is not None:
        with suppress(OSError):
            for transcript_file in auditor.agent_runtime.conversation_files():
                if transcript_file.is_file():
                    resolved = transcript_file.resolve()
                    if resolved not in candidate_files:
                        candidate_files.append(resolved)
    for raw_transcript_path in baseline_offsets:
        candidate = Path(raw_transcript_path)
        if candidate.is_file():
            resolved = candidate.resolve()
            if resolved not in candidate_files:
                candidate_files.append(resolved)
    if sidecar_session_dir is not None:
        for saved_file in discover_saved_auditor_transcript_files(sidecar_session_dir):
            if saved_file not in candidate_files:
                candidate_files.append(saved_file)

    payloads: list[str] = []
    readable_count = 0
    for resolved in candidate_files:
        start_offset = resolve_transcript_baseline_offset(resolved, baseline_offsets)
        try:
            file_size = resolved.stat().st_size
            with resolved.open("rb") as handle:
                readable_count += 1
                if 0 < start_offset <= file_size:
                    handle.seek(start_offset)
                for raw_line in handle:
                    decoded_line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not decoded_line:
                        continue
                    try:
                        parsed = json.loads(decoded_line)
                    except ValueError:
                        continue
                    extract_write_payloads_from_json(parsed, payloads)
        except OSError:
            continue
    return tuple(payloads), readable_count > 0


def path_referenced_in_write_payloads(
    path_text: str,
    resolved_target: Path,
    write_payloads: Sequence[str],
    *,
    source_target_directory: str = "",
    external_workspace_roots: Sequence[Path] = (),
) -> bool:
    """Return `True` when `path_text` or a non-bucket ancestor dir is targeted by an `Auditor` write payload."""
    if not write_payloads:
        return False
    normalized_full = path_text.replace("\\", "/")
    normalized_target = str(resolved_target).replace("\\", "/").rstrip("/")
    normalized_source = source_target_directory.replace("\\", "/").rstrip("/")
    case_insensitive = (
        os.name == "nt"
        or (len(normalized_full) >= 2 and normalized_full[0].isalpha() and normalized_full[1] == ":")
        or (
            len(normalized_source) >= 2
            and normalized_source[0].isalpha()
            and normalized_source[1] == ":"
        )
    )
    tokens: list[str] = [normalized_full]
    relative_posix = ""
    with suppress(ValueError):
        relative_posix = Path(path_text).relative_to(resolved_target).as_posix()
    if not relative_posix and normalized_target:
        target_prefix = f"{normalized_target}/"
        if case_insensitive:
            if normalized_full.lower().startswith(target_prefix.lower()):
                relative_posix = normalized_full[len(target_prefix) :]
        elif normalized_full.startswith(target_prefix):
            relative_posix = normalized_full[len(target_prefix) :]
    if relative_posix and relative_posix not in tokens:
        tokens.append(relative_posix)
    if relative_posix and normalized_source:
        source_full = f"{normalized_source}/{relative_posix}"
        if source_full not in tokens:
            tokens.append(source_full)

    resolved_cwd: Path | None = None
    with suppress(OSError):
        resolved_cwd = Path.cwd().resolve()
    cwd_relative_posix = ""
    if resolved_cwd is not None:
        with suppress(ValueError):
            cwd_relative_posix = Path(path_text).relative_to(resolved_cwd).as_posix()
        if cwd_relative_posix and "/" in cwd_relative_posix and cwd_relative_posix not in tokens:
            tokens.append(cwd_relative_posix)

    ancestor_tokens = collect_boundary_ancestor_tokens(
        relative_posix,
        resolved_target=resolved_target,
        source_target_directory=normalized_source,
        resolved_cwd=resolved_cwd,
        path_text=path_text,
        external_workspace_roots=external_workspace_roots,
    )

    token_patterns = tuple(
        compile_boundary_path_pattern(token, case_insensitive=case_insensitive) for token in tokens
    )
    ancestor_patterns = tuple(
        compile_boundary_path_pattern(
            ancestor, case_insensitive=case_insensitive, allow_trailing_slash=True
        )
        for ancestor in ancestor_tokens
    )
    cwd_direct_patterns = collect_cwd_external_direct_patterns(
        path_text,
        external_workspace_roots=external_workspace_roots,
        resolved_cwd=resolved_cwd,
        case_insensitive=case_insensitive,
    )
    paired_root_patterns = collect_paired_root_match_patterns(
        path_text,
        relative_posix=relative_posix,
        resolved_target=resolved_target,
        source_target_directory=normalized_source,
        external_workspace_roots=external_workspace_roots,
        resolved_cwd=resolved_cwd,
        case_insensitive=case_insensitive,
    )
    for payload in write_payloads:
        decoded_strings = extract_decoded_payload_strings(payload)
        haystacks = [
            decoded.lower() if case_insensitive else decoded for decoded in decoded_strings
        ]
        for haystack in haystacks:
            if any(pattern.search(haystack) for pattern in token_patterns):
                return True
            if any(pattern.search(haystack) for pattern in ancestor_patterns):
                return True
        if (paired_root_patterns or cwd_direct_patterns or external_workspace_roots) and haystacks:
            combined_haystack = "\n".join(haystacks)
            if (cwd_direct_patterns or external_workspace_roots) and (
                payload_matches_external_shell_patterns(
                    payload,
                    combined_haystack,
                    path_text=path_text,
                    resolved_target=resolved_target,
                    resolved_cwd=resolved_cwd,
                    external_workspace_roots=external_workspace_roots,
                    cwd_direct_patterns=cwd_direct_patterns,
                    case_insensitive=case_insensitive,
                )
            ):
                return True
            for root_patterns, member_patterns in paired_root_patterns:
                if any(pattern.search(combined_haystack) for pattern in root_patterns) and any(
                    pattern.search(combined_haystack) for pattern in member_patterns
                ):
                    return True
    return False


def git_head_mutated_in_write_payloads(
    workspace_root: Path,
    write_payloads: Sequence[str],
) -> bool:
    """Return `True` when `Auditor` ran a `HEAD`-mutating Git command targeting `workspace_root`."""
    if not write_payloads:
        return False
    resolved_root = workspace_root.expanduser().resolve()
    normalized_root = str(resolved_root).replace("\\", "/").rstrip("/")
    case_insensitive = os.name == "nt" or (
        len(normalized_root) >= 2 and normalized_root[0].isalpha() and normalized_root[1] == ":"
    )
    root_tokens = [normalized_root]
    resolved_cwd: Path | None = None
    with suppress(OSError):
        resolved_cwd = Path.cwd().resolve()
    cwd_is_root = resolved_cwd == resolved_root
    if resolved_cwd is not None and not cwd_is_root:
        with suppress(ValueError):
            cwd_root = resolved_root.relative_to(resolved_cwd).as_posix()
            if cwd_root and cwd_root != "." and cwd_root not in root_tokens:
                root_tokens.append(cwd_root)
    root_patterns = tuple(
        compile_boundary_path_pattern(
            token, case_insensitive=case_insensitive, allow_trailing_slash=True
        )
        for token in root_tokens
    )
    for payload in write_payloads:
        decoded_strings = extract_decoded_payload_strings(payload)
        if not decoded_strings:
            continue
        combined = "\n".join(decoded_strings)
        if not GIT_HEAD_MUTATION_RE.search(combined):
            continue
        shell_text, initial_dir = extract_payload_shell_context(
            payload, combined, resolved_cwd=resolved_cwd
        )
        if shell_text is None:
            continue
        if shell_mutates_git_head_for_root(
            shell_text,
            resolved_root=resolved_root,
            initial_dir=initial_dir,
            root_patterns=root_patterns,
            case_insensitive=case_insensitive,
        ):
            return True
    return False


def resolve_transcript_baseline_offset(
    resolved_transcript: Path,
    baseline_offsets: Mapping[str, int],
) -> int:
    """Resolve the pre-review byte offset for `resolved_transcript`, falling back by conversation filename/UUID on relocation."""
    exact = baseline_offsets.get(str(resolved_transcript))
    if exact is not None:
        return exact
    transcript_name = resolved_transcript.name
    if transcript_name == "transcript.jsonl":
        parts = resolved_transcript.parts
        if len(parts) >= 4 and parts[-3] == ".system_generated":
            conversation_uuid = parts[-4]
            for saved_key, offset in baseline_offsets.items():
                saved_parts = tuple(
                    segment for segment in saved_key.replace("\\", "/").split("/") if segment
                )
                if (
                    len(saved_parts) >= 4
                    and saved_parts[-1] == "transcript.jsonl"
                    and saved_parts[-3] == ".system_generated"
                    and saved_parts[-4] == conversation_uuid
                ):
                    return offset
        return 0
    for saved_key, offset in baseline_offsets.items():
        saved_name = saved_key.replace("\\", "/").rsplit("/", 1)[-1]
        if saved_name == transcript_name:
            return offset
    return 0


def collect_boundary_ancestor_tokens(
    relative_posix: str,
    *,
    resolved_target: Path,
    source_target_directory: str = "",
    resolved_cwd: Path | None = None,
    path_text: str = "",
    external_workspace_roots: Sequence[Path] = (),
) -> tuple[str, ...]:
    """Return non-bucket ancestor directory tokens for recursive shell ops like `rm -rf shared/sub`."""
    ancestors: list[str] = []

    def add_token(token: str) -> None:
        if token and token not in ancestors:
            ancestors.append(token)

    if relative_posix and "/" in relative_posix:
        parts = [part for part in relative_posix.split("/") if part]
        if len(parts) >= 3:
            normalized_target = str(resolved_target).replace("\\", "/").rstrip("/")
            normalized_source = source_target_directory.replace("\\", "/").rstrip("/")
            cwd_target_prefix = ""
            if resolved_cwd is not None:
                with suppress(ValueError):
                    cwd_target_prefix = resolved_target.relative_to(resolved_cwd).as_posix()
                    if cwd_target_prefix == ".":
                        cwd_target_prefix = ""
            for depth in range(2, len(parts)):
                relative_ancestor = "/".join(parts[:depth])
                if relative_ancestor in TOP_LEVEL_MUTABLE_BUCKETS:
                    continue
                # Skip exact `workspaces/<workspace_name>` roots so `cd workspaces/<id> && ...`
                # does not attribute concurrent sibling edits inside that workspace.
                if parts[0] == "workspaces" and depth == 2:
                    continue
                add_token(relative_ancestor)
                add_token(f"{normalized_target}/{relative_ancestor}")
                if normalized_source:
                    add_token(f"{normalized_source}/{relative_ancestor}")
                if cwd_target_prefix:
                    add_token(f"{cwd_target_prefix}/{relative_ancestor}")
    elif path_text and external_workspace_roots:
        candidate = Path(path_text)
        for raw_root in external_workspace_roots:
            resolved_root = raw_root.expanduser().resolve()
            with suppress(ValueError):
                external_relative = candidate.relative_to(resolved_root).as_posix()
                external_parts = [part for part in external_relative.split("/") if part]
                if len(external_parts) < 2:
                    continue
                normalized_root = str(resolved_root).replace("\\", "/").rstrip("/")
                cwd_root_prefix = ""
                if resolved_cwd is not None:
                    with suppress(ValueError):
                        cwd_root_prefix = resolved_root.relative_to(resolved_cwd).as_posix()
                        if cwd_root_prefix == ".":
                            cwd_root_prefix = ""
                for depth in range(1, len(external_parts)):
                    nested_ancestor = "/".join(external_parts[:depth])
                    add_token(f"{normalized_root}/{nested_ancestor}")
                    if cwd_root_prefix:
                        add_token(f"{cwd_root_prefix}/{nested_ancestor}")
    return tuple(ancestors)


def compile_boundary_path_pattern(
    token: str,
    *,
    case_insensitive: bool,
    allow_trailing_slash: bool = False,
) -> re.Pattern[str]:
    """Compile a strict boundary-delimited path regex supporting `./`, `a/`, and `b/` prefixes."""
    normalized = token.lower() if case_insensitive else token
    trailing = "/*" if allow_trailing_slash else ""
    return re.compile(
        rf"(?:^|(?<=[\s\"'`,;(=>]))(?:\./|(?:[ab]/))?{re.escape(normalized)}"
        rf"{trailing}(?=$|[\s\"'`,;)|&>\]}}])"
    )


def collect_paired_root_match_patterns(
    path_text: str,
    *,
    relative_posix: str,
    resolved_target: Path,
    source_target_directory: str,
    external_workspace_roots: Sequence[Path],
    resolved_cwd: Path | None,
    case_insensitive: bool,
) -> tuple[tuple[tuple[re.Pattern[str], ...], tuple[re.Pattern[str], ...]], ...]:
    """Build `(root_patterns, member_patterns)` pairs for `cd <bucket_or_repo> && ... <rel>` commands."""
    pairs: list[tuple[tuple[re.Pattern[str], ...], tuple[re.Pattern[str], ...]]] = []

    def append_pair(root_tokens: Sequence[str], member_relative: str) -> None:
        if not root_tokens or not member_relative:
            return
        member_patterns: list[re.Pattern[str]] = [
            compile_boundary_path_pattern(member_relative, case_insensitive=case_insensitive)
        ]
        member_parts = [part for part in member_relative.split("/") if part]
        for depth in range(1, len(member_parts)):
            member_patterns.append(
                compile_boundary_path_pattern(
                    "/".join(member_parts[:depth]),
                    case_insensitive=case_insensitive,
                    allow_trailing_slash=True,
                )
            )
        root_patterns = tuple(
            compile_boundary_path_pattern(
                root_token, case_insensitive=case_insensitive, allow_trailing_slash=True
            )
            for root_token in dict.fromkeys(root_tokens)
        )
        pairs.append((root_patterns, tuple(member_patterns)))

    if relative_posix and "/" in relative_posix:
        parts = [part for part in relative_posix.split("/") if part]
        normalized_target = str(resolved_target).replace("\\", "/").rstrip("/")
        normalized_source = source_target_directory.replace("\\", "/").rstrip("/")
        cwd_target_prefix = ""
        if resolved_cwd is not None:
            with suppress(ValueError):
                cwd_target_prefix = resolved_target.relative_to(resolved_cwd).as_posix()
                if cwd_target_prefix == ".":
                    cwd_target_prefix = ""
        in_session_buckets: list[str] = []
        if parts[0] in {"shared", "knowledge_base"}:
            in_session_buckets.append(parts[0])
            if (
                parts[0] == "knowledge_base"
                and len(parts) >= 3
                and parts[1] in {"knowledge", "meta-knowledge"}
            ):
                in_session_buckets.append(f"knowledge_base/{parts[1]}")
        elif parts[0] == "workspaces" and len(parts) >= 3:
            in_session_buckets.append(f"workspaces/{parts[1]}")
        for bucket in in_session_buckets:
            bucket_prefix = f"{bucket}/"
            if not relative_posix.startswith(bucket_prefix):
                continue
            member_relative = relative_posix[len(bucket_prefix) :]
            bucket_roots = [bucket, f"{normalized_target}/{bucket}"]
            if normalized_source:
                bucket_roots.append(f"{normalized_source}/{bucket}")
            if cwd_target_prefix:
                bucket_roots.append(f"{cwd_target_prefix}/{bucket}")
            append_pair(bucket_roots, member_relative)

    if external_workspace_roots:
        candidate = Path(path_text)
        for raw_root in external_workspace_roots:
            resolved_root = raw_root.expanduser().resolve()
            try:
                external_relative = candidate.relative_to(resolved_root).as_posix()
            except ValueError:
                continue
            if not external_relative:
                continue
            root_tokens = [str(resolved_root).replace("\\", "/").rstrip("/")]
            if resolved_cwd is not None:
                with suppress(ValueError):
                    cwd_root = resolved_root.relative_to(resolved_cwd).as_posix()
                    if cwd_root and cwd_root != "." and cwd_root not in root_tokens:
                        root_tokens.append(cwd_root)
            append_pair(root_tokens, external_relative)
    return tuple(pairs)


def collect_cwd_external_direct_patterns(
    path_text: str,
    *,
    external_workspace_roots: Sequence[Path],
    resolved_cwd: Path | None,
    case_insensitive: bool,
) -> tuple[re.Pattern[str], ...]:
    """Return relative file/ancestor patterns when `resolved_cwd` itself is an external `#0` workspace root."""
    if resolved_cwd is None or not external_workspace_roots:
        return ()
    candidate = Path(path_text)
    patterns: list[re.Pattern[str]] = []
    seen_tokens: set[str] = set()
    for raw_root in external_workspace_roots:
        resolved_root = raw_root.expanduser().resolve()
        if resolved_root != resolved_cwd:
            continue
        try:
            external_relative = candidate.relative_to(resolved_root).as_posix()
        except ValueError:
            continue
        if not external_relative or external_relative == ".":
            continue
        if external_relative not in seen_tokens:
            seen_tokens.add(external_relative)
            patterns.append(
                compile_boundary_path_pattern(
                    external_relative, case_insensitive=case_insensitive
                )
            )
        external_parts = [part for part in external_relative.split("/") if part]
        for depth in range(1, len(external_parts)):
            nested_ancestor = "/".join(external_parts[:depth])
            if nested_ancestor not in seen_tokens:
                seen_tokens.add(nested_ancestor)
                patterns.append(
                    compile_boundary_path_pattern(
                        nested_ancestor,
                        case_insensitive=case_insensitive,
                        allow_trailing_slash=True,
                    )
                )
    return tuple(patterns)


def extract_payload_shell_context(
    payload: str,
    fallback_text: str,
    *,
    resolved_cwd: Path | None,
) -> tuple[str | None, Path | None]:
    """Return `(shell_text, initial_dir)` for shell/raw payloads, or `(None, None)` for write calls."""
    try:
        parsed_payload = json.loads(payload)
    except ValueError:
        return fallback_text, resolved_cwd
    if isinstance(parsed_payload, dict):
        extracted_command = extract_shell_command_text(parsed_payload)
        if not extracted_command:
            return None, None
        explicit_workdir = extract_shell_working_directory(parsed_payload)
        initial_dir = (
            resolve_shell_directory_token(explicit_workdir, resolved_cwd)
            if explicit_workdir
            else resolved_cwd
        )
        return extracted_command, initial_dir
    return fallback_text, resolved_cwd


def normalize_directory_key(directory: Path, *, case_insensitive: bool) -> str:
    """Normalize a resolved directory path for slash- and case-consistent comparison."""
    normalized = str(directory).replace("\\", "/").rstrip("/")
    return normalized.lower() if case_insensitive else normalized


def resolve_shell_directory_token(raw_target: str, current_dir: Path | None) -> Path | None:
    """Resolve a `cd`/`pushd`/`git -C` target path relative to `current_dir`."""
    cleaned = raw_target.strip()
    if not cleaned or cleaned == "-":
        return None
    if cleaned in {".", "./"}:
        return current_dir
    if cleaned == "~" or cleaned.startswith(("~/", "~\\")):
        with suppress(OSError, RuntimeError):
            return Path(cleaned).expanduser().resolve()
        return None
    candidate = Path(cleaned)
    if candidate.is_absolute():
        with suppress(OSError):
            return candidate.resolve()
        return None
    if current_dir is None:
        return None
    with suppress(OSError):
        return (current_dir / candidate).resolve()
    return None


def nearest_git_repository_root(directory: Path) -> Path:
    """Walk upward to the nearest `.git` entry so nested worktrees do not attribute to parent repos."""
    probe = directory
    if not probe.exists():
        return directory
    for candidate in (probe, *probe.parents):
        if (candidate / ".git").exists():
            return candidate.resolve()
    return directory


def split_shell_command_events(
    command_text: str,
) -> list[tuple[str, list[str], str]]:
    """Split a shell command string into quote-aware segment and subshell boundary events.

    Preserves quoted/escaped paths with spaces (`"/Users/alice/My Project"`, `My\\ Project`)
    without mangling Windows backslash paths (`C:\\Users\\alice\\repo`).
    """
    events: list[tuple[str, list[str], str]] = []
    tokens: list[str] = []
    current_token: list[str] = []
    segment_chars: list[str] = []
    quote_char: str | None = None
    index = 0
    length = len(command_text)

    def flush_token() -> None:
        if current_token:
            tokens.append("".join(current_token))
            current_token.clear()

    def flush_segment() -> None:
        flush_token()
        raw_segment = "".join(segment_chars).strip()
        segment_chars.clear()
        if not tokens:
            return
        segment_tokens = list(tokens)
        tokens.clear()
        unwrapped_script = extract_nested_shell_script(segment_tokens)
        if unwrapped_script:
            events.append(("enter_subshell", [], ""))
            events.extend(split_shell_command_events(unwrapped_script))
            events.append(("exit_subshell", [], ""))
            return
        events.append(("segment", segment_tokens, raw_segment))

    while index < length:
        character = command_text[index]
        if quote_char is not None:
            segment_chars.append(character)
            if quote_char == '"' and character == "\\" and index + 1 < length:
                next_char = command_text[index + 1]
                if next_char in {'"', "\\", "$", "`"}:
                    current_token.append(next_char)
                    segment_chars.append(next_char)
                    index += 2
                    continue
            if character == quote_char:
                quote_char = None
            else:
                current_token.append(character)
            index += 1
            continue

        if character in {"'", '"'}:
            quote_char = character
            segment_chars.append(character)
            index += 1
            continue

        if character == "\\" and index + 1 < length:
            next_char = command_text[index + 1]
            if next_char in {" ", "\t", '"', "'", ";", "&", "|", "(", ")", "<", ">", "\\"}:
                current_token.append(next_char)
                segment_chars.append(character)
                segment_chars.append(next_char)
                index += 2
                continue
            current_token.append(character)
            segment_chars.append(character)
            index += 1
            continue

        if character in {";", "\n", "\r"}:
            flush_segment()
            index += 1
            continue
        if character in {"&", "|"}:
            flush_segment()
            if index + 1 < length and command_text[index + 1] == character:
                index += 2
            else:
                index += 1
            continue
        if character == "(":
            flush_segment()
            events.append(("enter_subshell", [], ""))
            index += 1
            continue
        if character == ")":
            flush_segment()
            events.append(("exit_subshell", [], ""))
            index += 1
            continue
        if character.isspace():
            flush_token()
            segment_chars.append(character)
            index += 1
            continue

        current_token.append(character)
        segment_chars.append(character)
        index += 1

    flush_segment()
    return events


def extract_nested_shell_script(tokens: Sequence[str]) -> str:
    """Return inner script text when a segment invokes `sh`/`bash`/`zsh`/`cmd` with `-c`/`/c`."""
    start = skip_shell_command_prefixes(tokens)
    if start >= len(tokens):
        return ""
    executable = Path(tokens[start]).name.lower()
    if executable not in {"sh", "bash", "zsh", "dash", "fish", "cmd", "cmd.exe"}:
        return ""
    for index in range(start + 1, len(tokens) - 1):
        if tokens[index] in {"-c", "-lc", "-cl", "/c", "/C"}:
            return tokens[index + 1]
    return ""


def skip_shell_command_prefixes(tokens: Sequence[str]) -> int:
    """Return index of the actual executable after leading env assignments and wrapper builtins."""
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if SHELL_ENV_ASSIGNMENT_RE.match(token):
            index += 1
            continue
        lowered = token.lower()
        if lowered in {"builtin", "command", "env", "nohup", "time"}:
            index += 1
            continue
        break
    return index


def apply_shell_directory_change(
    tokens: Sequence[str],
    current_dir: Path | None,
    directory_stack: list[Path | None],
) -> tuple[bool, Path | None]:
    """Apply `cd`/`pushd`/`popd` to `current_dir` and return `(handled, updated_dir)`."""
    start = skip_shell_command_prefixes(tokens)
    if start >= len(tokens):
        return False, current_dir
    command = tokens[start].lower()
    arguments = tokens[start + 1 :]
    if command == "cd":
        target = ""
        flag_done = False
        for argument in arguments:
            if not flag_done and argument == "--":
                flag_done = True
                continue
            if not flag_done and argument in {"-L", "-P", "-e", "-@"}:
                continue
            target = argument
            break
        if not target:
            with suppress(OSError, RuntimeError):
                return True, Path.home().resolve()
            return True, None
        return True, resolve_shell_directory_token(target, current_dir)
    if command == "pushd":
        target = next(
            (argument for argument in arguments if argument != "--" and not argument.startswith("-")),
            "",
        )
        if not target:
            return True, None
        directory_stack.append(current_dir)
        return True, resolve_shell_directory_token(target, current_dir)
    if command == "popd":
        if directory_stack:
            return True, directory_stack.pop()
        return True, None
    return False, current_dir


def payload_matches_external_shell_patterns(
    payload: str,
    combined_haystack: str,
    *,
    path_text: str,
    resolved_target: Path,
    resolved_cwd: Path | None,
    external_workspace_roots: Sequence[Path],
    cwd_direct_patterns: Sequence[re.Pattern[str]],
    case_insensitive: bool,
) -> bool:
    """Return `True` when a write call or shell segment executes inside an external workspace and references `path_text`."""
    shell_text, initial_dir = extract_payload_shell_context(
        payload, combined_haystack, resolved_cwd=resolved_cwd
    )
    if shell_text is None:
        return bool(cwd_direct_patterns) and any(
            pattern.search(combined_haystack) for pattern in cwd_direct_patterns
        )

    candidate_path = Path(path_text)
    matching_external_roots = tuple(
        resolved_root
        for raw_root in external_workspace_roots
        if candidate_path.is_relative_to(resolved_root := raw_root.expanduser().resolve())
    )
    if not matching_external_roots:
        return False

    current_dir: Path | None = initial_dir
    directory_stack: list[Path | None] = []
    subshell_stack: list[tuple[Path | None, list[Path | None]]] = []

    for event_kind, tokens, raw_segment in split_shell_command_events(shell_text):
        if event_kind == "enter_subshell":
            subshell_stack.append((current_dir, list(directory_stack)))
            continue
        if event_kind == "exit_subshell":
            if subshell_stack:
                current_dir, directory_stack = subshell_stack.pop()
            continue
        handled, current_dir = apply_shell_directory_change(tokens, current_dir, directory_stack)
        if handled or current_dir is None:
            continue
        if current_dir.is_relative_to(resolved_target):
            continue
        if not any(
            current_dir == external_root or current_dir.is_relative_to(external_root)
            for external_root in matching_external_roots
        ):
            continue
        segment_haystack = "\n".join((*tokens, raw_segment))
        if case_insensitive:
            segment_haystack = segment_haystack.lower()
        with suppress(ValueError):
            relative_to_current = candidate_path.relative_to(current_dir).as_posix()
            if relative_to_current and relative_to_current != ".":
                relative_pattern = compile_boundary_path_pattern(
                    relative_to_current, case_insensitive=case_insensitive
                )
                if relative_pattern.search(segment_haystack):
                    return True
                relative_parts = [part for part in relative_to_current.split("/") if part]
                for depth in range(1, len(relative_parts)):
                    ancestor_pattern = compile_boundary_path_pattern(
                        "/".join(relative_parts[:depth]),
                        case_insensitive=case_insensitive,
                        allow_trailing_slash=True,
                    )
                    if ancestor_pattern.search(segment_haystack):
                        return True
    return False


def shell_mutates_git_head_for_root(
    shell_text: str,
    *,
    resolved_root: Path,
    initial_dir: Path | None,
    root_patterns: Sequence[re.Pattern[str]],
    case_insensitive: bool,
) -> bool:
    """Walk shell segments with per-command `cd` and `git -C` scoping to detect `HEAD` mutations on `resolved_root`."""
    root_key = normalize_directory_key(resolved_root, case_insensitive=case_insensitive)
    current_dir: Path | None = initial_dir
    directory_stack: list[Path | None] = []
    subshell_stack: list[tuple[Path | None, list[Path | None]]] = []

    for event_kind, tokens, raw_segment in split_shell_command_events(shell_text):
        if event_kind == "enter_subshell":
            subshell_stack.append((current_dir, list(directory_stack)))
            continue
        if event_kind == "exit_subshell":
            if subshell_stack:
                current_dir, directory_stack = subshell_stack.pop()
            continue
        handled, current_dir = apply_shell_directory_change(tokens, current_dir, directory_stack)
        if handled:
            continue
        mutation_target = inspect_git_head_mutation_segment(tokens, current_dir)
        if mutation_target is None:
            continue
        effective_dir, has_explicit_target = mutation_target
        if effective_dir is not None:
            git_repo_root = nearest_git_repository_root(effective_dir)
            if (
                normalize_directory_key(git_repo_root, case_insensitive=case_insensitive)
                == root_key
            ):
                return True
            continue
        if not has_explicit_target:
            segment_haystack = "\n".join((*tokens, raw_segment))
            if case_insensitive:
                segment_haystack = segment_haystack.lower()
            if any(pattern.search(segment_haystack) for pattern in root_patterns):
                return True
    return False


def inspect_git_head_mutation_segment(
    tokens: Sequence[str],
    current_dir: Path | None,
) -> tuple[Path | None, bool] | None:
    """Return `(effective_git_dir, has_explicit_target)` if `tokens` is a `HEAD`-mutating `git` command."""
    start = skip_shell_command_prefixes(tokens)
    if start >= len(tokens):
        return None
    executable = Path(tokens[start]).name.lower()
    if executable not in {"git", "git.exe"}:
        return None

    effective_dir: Path | None = current_dir
    has_explicit_target = False
    index = start + 1
    subcommand = ""
    while index < len(tokens):
        token = tokens[index]
        if token == "-C" and index + 1 < len(tokens):
            effective_dir = resolve_shell_directory_token(tokens[index + 1], effective_dir)
            has_explicit_target = True
            index += 2
            continue
        if token.startswith("-C") and len(token) > 2:
            effective_dir = resolve_shell_directory_token(token[2:], effective_dir)
            has_explicit_target = True
            index += 1
            continue
        if token == "--work-tree" and index + 1 < len(tokens):
            effective_dir = resolve_shell_directory_token(tokens[index + 1], effective_dir)
            has_explicit_target = True
            index += 2
            continue
        if token.startswith("--work-tree="):
            effective_dir = resolve_shell_directory_token(
                token.split("=", 1)[1], effective_dir
            )
            has_explicit_target = True
            index += 1
            continue
        if token == "--git-dir" and index + 1 < len(tokens):
            git_dir = resolve_shell_directory_token(tokens[index + 1], effective_dir)
            effective_dir = (
                git_dir.parent if git_dir is not None and git_dir.name == ".git" else git_dir
            )
            has_explicit_target = True
            index += 2
            continue
        if token.startswith("--git-dir="):
            git_dir = resolve_shell_directory_token(token.split("=", 1)[1], effective_dir)
            effective_dir = (
                git_dir.parent if git_dir is not None and git_dir.name == ".git" else git_dir
            )
            has_explicit_target = True
            index += 1
            continue
        if token in GIT_VALUE_FLAGS and index + 1 < len(tokens):
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        subcommand = token.lower()
        index += 1
        break

    if not subcommand:
        return None
    subcommand_arguments = tokens[index:]
    if subcommand in {"checkout", "reset"} and any(
        argument in {"--", "-p", "--patch"} for argument in subcommand_arguments
    ):
        return None
    if subcommand in GIT_HEAD_MUTATION_SUBCOMMANDS:
        return effective_dir, has_explicit_target
    if subcommand == "branch" and any(
        argument in {"-f", "--force", "-M"} for argument in subcommand_arguments
    ):
        return effective_dir, has_explicit_target
    return None


def extract_write_payloads_from_json(node: object, payloads: list[str]) -> None:
    """Recursively collect argument/command strings from mutating tool calls in a JSON transcript record."""
    if isinstance(node, list):
        for item in node:
            extract_write_payloads_from_json(item, payloads)
        return
    if not isinstance(node, dict):
        return

    raw_role = str(node.get("role") or "").strip().lower()
    raw_type = str(node.get("type") or "").strip().lower()
    if raw_role in {"toolresult", "tool", "tool_result"} or raw_type in {
        "tool_result",
        "toolresult",
        "function_call_output",
        "custom_tool_call_output",
        "local_shell_call_output",
        "tool_response",
        "function_response",
        "generic",
    }:
        return

    tool_name = ""
    for name_key in ("name", "tool_name", "toolName", "type"):
        raw_name = node.get(name_key)
        if isinstance(raw_name, str) and raw_name.strip():
            lowered_name = raw_name.strip().lower()
            if (
                lowered_name in WRITE_TOOL_NAMES
                or lowered_name in SHELL_TOOL_NAMES
                or lowered_name in READ_ONLY_TOOL_NAMES
            ):
                tool_name = lowered_name
                break

    if tool_name in READ_ONLY_TOOL_NAMES:
        return
    if tool_name in WRITE_TOOL_NAMES:
        payloads.append(json.dumps(node, ensure_ascii=False))
        return
    if tool_name in SHELL_TOOL_NAMES:
        serialized = json.dumps(node, ensure_ascii=False)
        command_text = extract_shell_command_text(node)
        if not command_text or is_potentially_mutating_shell_command(command_text):
            payloads.append(serialized)
        return

    for child_value in node.values():
        if isinstance(child_value, (dict, list)):
            extract_write_payloads_from_json(child_value, payloads)


def unwrap_json_quoted_command(raw_value: str) -> str:
    """Unwrap Antigravity JSON-encoded string literals such as `\"cat shared/profile.md\"`."""
    current = raw_value.strip()
    for _ in range(2):
        if len(current) >= 2 and current[0] == '"' and current[-1] == '"':
            try:
                decoded = json.loads(current)
            except ValueError:
                break
            if isinstance(decoded, str):
                current = decoded.strip()
                continue
        break
    return current


def normalize_shell_command_value(raw_value: object) -> str:
    """Normalize string or argv-list shell commands (including `bash -lc <cmd>`) into plain command text."""
    if isinstance(raw_value, str):
        return unwrap_json_quoted_command(raw_value)
    if isinstance(raw_value, list):
        tokens = [str(token) for token in raw_value if isinstance(token, str) and token]
        if not tokens:
            return ""
        shell_basename = Path(tokens[0]).name.lower()
        if shell_basename in {"sh", "bash", "zsh", "dash", "fish", "cmd", "cmd.exe"}:
            for index, token in enumerate(tokens[1:], 1):
                if token in {"-c", "-lc", "-cl", "/c", "/C"} and index + 1 < len(tokens):
                    return unwrap_json_quoted_command(tokens[index + 1])
        return shlex.join(tokens)
    return ""


def extract_shell_command_text(node: dict[str, object]) -> str:
    """Extract command text from common shell tool call JSON shapes across all 4 harnesses."""
    for direct_key in ("command", "cmd", "CommandLine", "script"):
        normalized = normalize_shell_command_value(node.get(direct_key))
        if normalized:
            return normalized
    for container_key in ("action", "input", "arguments", "args", "parameters"):
        container = node.get(container_key)
        if isinstance(container, str) and container.strip():
            try:
                decoded = json.loads(container)
            except ValueError:
                return unwrap_json_quoted_command(container)
            if isinstance(decoded, dict):
                nested = extract_shell_command_text(decoded)
                if nested:
                    return nested
            elif isinstance(decoded, (str, list)):
                normalized = normalize_shell_command_value(decoded)
                if normalized:
                    return normalized
        elif isinstance(container, dict):
            nested = extract_shell_command_text(container)
            if nested:
                return nested
    return ""


def extract_shell_working_directory(node: dict[str, object]) -> str:
    """Extract an explicit shell working directory (`workdir`/`cwd`/`Cwd`/`working_directory`) across all 4 harnesses."""
    for direct_key in ("workdir", "cwd", "Cwd", "working_directory", "workingDirectory"):
        raw_value = node.get(direct_key)
        if isinstance(raw_value, str):
            unwrapped = unwrap_json_quoted_command(raw_value)
            if unwrapped:
                return unwrapped
    for container_key in ("action", "input", "arguments", "args", "parameters"):
        container = node.get(container_key)
        if isinstance(container, str) and container.strip():
            try:
                decoded = json.loads(container)
            except ValueError:
                continue
            if isinstance(decoded, dict):
                nested = extract_shell_working_directory(decoded)
                if nested:
                    return nested
        elif isinstance(container, dict):
            nested = extract_shell_working_directory(container)
            if nested:
                return nested
    return ""


def is_potentially_mutating_shell_command(command_text: str) -> bool:
    """Return `False` only for single unchained read-only commands without mutating flags or redirections."""
    stripped = command_text.strip()
    if not stripped:
        return False
    if SHELL_CONTROL_OR_REDIRECT_RE.search(stripped):
        return True
    if not READ_ONLY_SHELL_PREFIX_RE.match(stripped):
        return True
    first_token = stripped.split(None, 1)[0]
    if first_token == "find" and FIND_MUTATION_FLAG_RE.search(stripped):
        return True
    return bool(first_token == "git" and GIT_OUTPUT_FLAG_RE.search(stripped))


def extract_decoded_payload_strings(payload: str) -> list[str]:
    """Decode JSON-serialized tool-call payloads into plain normalized strings without escape artifacts."""
    strings: list[str] = []

    def collect(node: object, depth: int) -> None:
        if isinstance(node, str):
            stripped = node.strip()
            if depth < 3 and stripped and stripped[0] in {'"', "{", "["}:
                try:
                    decoded = json.loads(stripped)
                except ValueError:
                    decoded = None
                if isinstance(decoded, (str, dict, list)):
                    collect(decoded, depth + 1)
                    return
            strings.append(node.replace("\\", "/"))
            return
        if isinstance(node, list):
            for item in node:
                collect(item, depth)
            return
        if isinstance(node, dict):
            for child in node.values():
                if isinstance(child, (str, dict, list)):
                    collect(child, depth)

    collect(payload, 0)
    return strings
