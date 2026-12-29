# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-owned `.session` bindings and transcript links for Claude Code conversations."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Collection
from contextlib import suppress
from pathlib import Path
from uuid import UUID, uuid4

from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    is_known_local_claude_profile,
    resolve_profile_config_dir,
)
from forersi.agent_runtimes.usage.store import (
    decode_member_entry,
    encode_member_stem,
    mirror_transcript_file,
)
from forersi.sessions.location import owns_native_harness_storage
from forersi.utils.paths import (
    append_unique_lines,
    is_link_or_junction,
    link_directory,
    read_json_object,
    read_jsonl_objects,
    safe_expanduser,
    unlink_link_or_junction,
    write_private_text,
)

__all__ = [
    "bind_session_transcript",
    "heal_dangling_claude_tool_uses",
    "is_bound_claude_transcript",
    "mirror_claude_binding",
    "prepare_claude_session",
    "reconcile_claude_relocated_storage",
    "remove_claude_workflow_storage",
    "remove_project_link",
    "sanitize_claude_cross_org_thinking_signatures",
    "sanitize_claude_session_thinking_signatures",
    "session_directory",
    "snapshot_claude_member_transcript",
    "snapshot_claude_portable_storage",
]


def _canonical_anchor_session_record(claude_directory: Path, record_file: Path) -> tuple[str, Path]:
    stem = record_file.name.split(".scope-", 1)[0].removesuffix(".session")
    parsed_member = decode_member_entry(record_file.name)
    anchor = (
        claude_directory / f"{encode_member_stem(parsed_member[0], parsed_member[1])}.session"
        if parsed_member is not None
        else claude_directory / f"{stem}.session"
    )
    return stem, anchor


def _iter_claude_session_bindings(
    claude_directory: Path,
) -> list[tuple[str, Path, dict[str, object], bool]]:
    """Collect `(member_stem, anchor_record, binding_dict, is_history)` across active and history records."""
    entries: list[tuple[str, Path, dict[str, object], bool]] = []
    for record_file in sorted(claude_directory.glob("member-*.session")):
        stem, anchor = _canonical_anchor_session_record(claude_directory, record_file)
        if (binding := read_json_object(record_file)) is not None:
            entries.append((stem, anchor, binding, False))
    for history_file in sorted(claude_directory.glob("member-*.history-sessions")):
        stem = history_file.name.removesuffix(".history-sessions")
        anchor = history_file.with_suffix(".session")
        seen_lines: set[str] = set()
        for row in read_jsonl_objects(history_file):
            sig = json.dumps(row, sort_keys=True, ensure_ascii=False)
            if sig not in seen_lines:
                seen_lines.add(sig)
                entries.append((stem, anchor, row, True))
    return entries


def prepare_claude_session(member: Path, profile: Path) -> tuple[list[str], str]:
    """Prepare storage links and CLI `--resume` / `--session-id` flags across profile switches."""
    record = member.with_suffix(".session")
    directory = session_directory(member)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_profile = profile.expanduser().resolve()
    binding: dict[str, object] | None = read_json_object(record)
    if binding is None:
        binding = {"id": str(uuid4()), "native_profile": str(resolved_profile)}
        write_private_text(record, json.dumps(binding))

    conversation = str(UUID(str(binding["id"])))
    expanded_old_profile = safe_expanduser(str(binding["native_profile"]))
    old_profile = (
        expanded_old_profile.resolve() if expanded_old_profile is not None else resolved_profile
    )
    if old_profile != resolved_profile:
        if "transcript_link" not in binding and (old_projects := old_profile / "projects").is_dir():
            for candidate in sorted(old_projects.glob(f"*/{conversation}.jsonl")):
                if candidate.is_file() or candidate.is_symlink():
                    bind_session_transcript(member, candidate)
                    binding = read_json_object(record) or binding
                    break
        if "transcript_link" in binding:
            old_link = Path(str(binding["transcript_link"]))
            rel = (
                old_link.parent.resolve().relative_to((old_profile / "projects").resolve())
                / old_link.name
            )
            new_native = resolved_profile / "projects" / rel
            raw_prev = binding.get("previous_transcript_links")
            prev_links = [
                str(x)
                for x in (raw_prev if isinstance(raw_prev, list) else [])
                if isinstance(x, str) and x and Path(x) != new_native
            ]
            if str(old_link) not in prev_links and old_link != new_native:
                prev_links.append(str(old_link))
            if prev_links:
                binding["previous_transcript_links"] = prev_links
            else:
                binding.pop("previous_transcript_links", None)
            binding["native_profile"] = str(resolved_profile)
            binding["transcript_link"] = str(new_native)
            write_private_text(record, json.dumps(binding))
            old_sub_dir = old_link.parent / conversation
            owned_sub_dir = directory / conversation
            new_sub_dir = new_native.parent / conversation
            with suppress(OSError):
                if old_sub_dir.is_dir() and not is_link_or_junction(old_sub_dir):
                    if not owned_sub_dir.exists():
                        shutil.move(str(old_sub_dir), str(owned_sub_dir))
                    else:
                        shutil.copytree(old_sub_dir, owned_sub_dir, dirs_exist_ok=True)
                        shutil.rmtree(old_sub_dir, ignore_errors=True)
                    link_directory(old_sub_dir, owned_sub_dir, replace_stale=True)
                if owned_sub_dir.is_dir() and not new_sub_dir.exists():
                    new_sub_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    link_directory(new_sub_dir, owned_sub_dir, replace_stale=True)
        else:
            binding["native_profile"] = str(resolved_profile)
            write_private_text(record, json.dumps(binding))
        owned_transcript = directory / f"{conversation}.jsonl"
        with suppress(OSError):
            sanitize_claude_session_thinking_signatures(owned_transcript)

    if "transcript_link" in binding:
        bind_session_transcript(member, Path(str(binding["transcript_link"])))
    flag = "--resume" if (directory / f"{conversation}.jsonl").is_file() else "--session-id"
    return [flag, conversation], conversation


def bind_session_transcript(member: Path, native: Path) -> None:
    """Link Claude's profile transcript `native` to the workflow-owned `<uuid>.jsonl`."""
    record = member.with_suffix(".session")
    binding = json.loads(record.read_bytes())
    conversation = str(UUID(binding["id"]))
    owned = session_directory(member) / f"{conversation}.jsonl"
    if (
        native.name != owned.name
        or not native.is_absolute()
        or native.parent.resolve().parent
        != (Path(binding["native_profile"]) / "projects").resolve()
    ):
        raise ValueError(f"Unexpected Claude transcript location for session {conversation}.")
    if "transcript_link" not in binding:
        binding["transcript_link"] = str(native)
        write_private_text(record, json.dumps(binding))
    elif Path(binding["transcript_link"]) != native:
        raise ValueError(f"Claude changed the transcript location for session {conversation}.")

    native.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if native.exists() and not native.is_symlink():
        if is_bound_claude_transcript(native, owned):
            return
        owned.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.move(str(native), str(owned))
    try:
        native.symlink_to(owned)
    except FileExistsError:
        if not is_bound_claude_transcript(native, owned):
            raise
    except OSError as error:
        if os.name != "nt" or getattr(error, "winerror", None) != 1314:
            raise
        owned.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not owned.exists():
            owned.write_bytes(b"")
        if not native.exists():
            os.link(owned, native)


def remove_project_link(link: Path, target: Path) -> None:
    """Unlink `link` only if it is bound to `target` via symlink or same-inode hardlink."""
    if is_bound_claude_transcript(link, target):
        link.unlink(missing_ok=True)


def is_bound_claude_transcript(link_path: Path, owned_path: Path) -> bool:
    """Return whether `link_path` points to `owned_path` via symlink or same-inode hardlink."""
    try:
        if link_path.is_symlink():
            return link_path.resolve() == owned_path.resolve()
        return (
            link_path.is_file() and owned_path.is_file() and os.path.samefile(link_path, owned_path)
        )
    except OSError:
        return False


def session_directory(member: Path) -> Path:
    """Return the workflow-owned project directory storing `<uuid>.jsonl` for `member`."""
    return member.parent / "projects" / "agents" / member.stem


def heal_dangling_claude_tool_uses(transcript_path: Path) -> int:
    """Trim any partial trailing line and close unmatched root `tool_use` blocks for `--resume`."""
    if not transcript_path.is_file():
        return 0
    raw_bytes = transcript_path.read_bytes()
    if not raw_bytes:
        return 0

    valid_lines: list[bytes] = []
    open_tool_ids: list[str] = []
    closed_tool_ids: set[str] = set()
    last_uuid: str | None = None
    session_id: str | None = None
    had_truncated_tail = False

    for raw_line in raw_bytes.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            had_truncated_tail = True
            continue
        valid_lines.append(stripped)
        if (
            not isinstance(row, dict)
            or row.get("isSidechain")
            or row.get("parent_tool_use_id")
            or row.get("parentToolUseID")
        ):
            continue
        if isinstance(row_uuid := row.get("uuid"), str) and row_uuid.strip():
            last_uuid = row_uuid.strip()
        if isinstance(row_sid := row.get("sessionId"), str) and row_sid.strip():
            session_id = row_sid.strip()
        msg = row.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        if row.get("type") == "assistant":
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") in ("tool_use", "server_tool_use")
                    and (tid := str(block.get("id") or "").strip())
                    and tid not in open_tool_ids
                ):
                    open_tool_ids.append(tid)
        elif row.get("type") == "user":
            for block in content:
                if (
                    isinstance(block, dict)
                    and block.get("type") in ("tool_result", "mcp_tool_result")
                    and (tid := str(block.get("tool_use_id") or "").strip())
                ):
                    closed_tool_ids.add(tid)

    dangling = [tid for tid in open_tool_ids if tid not in closed_tool_ids]
    if not dangling and not had_truncated_tail:
        return 0
    if dangling:
        healed_row: dict[str, object] = {
            "type": "user",
            "isSidechain": False,
            "uuid": str(uuid4()),
            "sessionId": session_id or transcript_path.stem,
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tid,
                        "is_error": True,
                        "content": "[Preempted mid-turn by workflow supervisor to deliver urgent factual update]",
                    }
                    for tid in dangling
                ],
            },
        }
        if last_uuid is not None:
            healed_row["parentUuid"] = last_uuid
        valid_lines.append(json.dumps(healed_row, ensure_ascii=False).encode("utf-8"))

    write_private_text(
        transcript_path,
        ((b"\n".join(valid_lines) + b"\n") if valid_lines else b"").decode("utf-8"),
    )
    return len(dangling)


def sanitize_claude_cross_org_thinking_signatures(transcript_path: Path) -> int:
    """Strip org-bound `thinking` / `redacted_thinking` blocks from a Claude JSONL for cross-org `--resume`.

    Anthropic's Messages API binds extended-thinking cryptographic `signature` tokens to the
    originating organization. Removing `thinking` and `redacted_thinking` blocks while preserving
    every `text`, `tool_use`, and `tool_result` block lets `--resume` continue natively after
    switching to another Claude profile/organization instead of failing with HTTP 400.
    """
    if not transcript_path.is_file():
        return 0
    raw_text = transcript_path.read_text(encoding="utf-8", errors="replace")
    if '"thinking"' not in raw_text and '"redacted_thinking"' not in raw_text:
        return 0

    rewritten_lines: list[str] = []
    modified_rows = 0
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if '"thinking"' not in stripped and '"redacted_thinking"' not in stripped:
            rewritten_lines.append(stripped)
            continue
        try:
            row = json.loads(stripped)
        except ValueError:
            rewritten_lines.append(stripped)
            continue
        if not isinstance(row, dict):
            rewritten_lines.append(stripped)
            continue
        msg = row.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            filtered = [
                block
                for block in content
                if not (
                    isinstance(block, dict)
                    and block.get("type") in ("thinking", "redacted_thinking")
                )
            ]
            if len(filtered) != len(content):
                if not filtered:
                    filtered = [
                        {
                            "type": "text",
                            "text": "[extended thinking omitted across account switch]",
                        }
                    ]
                msg["content"] = filtered
                modified_rows += 1
                rewritten_lines.append(json.dumps(row, ensure_ascii=False))
                continue
        rewritten_lines.append(stripped)

    if modified_rows > 0:
        write_private_text(transcript_path, "\n".join(rewritten_lines) + "\n")
    return modified_rows


def sanitize_claude_session_thinking_signatures(owned_transcript: Path) -> int:
    """Sanitize org-bound thinking blocks across a root Claude JSONL and all nested subagent JSONLs."""
    total = 0
    if owned_transcript.is_file():
        total += sanitize_claude_cross_org_thinking_signatures(owned_transcript)
    sub_root = owned_transcript.with_suffix("")
    if sub_root.is_dir():
        for sub_jsonl in sorted(sub_root.rglob("*.jsonl")):
            with suppress(OSError):
                total += sanitize_claude_cross_org_thinking_signatures(sub_jsonl)
    return total


def remove_claude_workflow_storage(workflow_directory: Path, claude_directory: Path) -> None:
    """Unlink profile-level Claude transcript symlinks/hardlinks pointing into `workflow_directory`."""
    if not owns_native_harness_storage(workflow_directory) or not claude_directory.is_dir():
        return
    for _, anchor, binding, _ in _iter_claude_session_bindings(claude_directory):
        if "id" not in binding:
            continue
        conversation = str(binding["id"])
        expected_target = session_directory(anchor) / f"{conversation}.jsonl"
        raw_prev = binding.get("previous_transcript_links")
        candidate_links = [
            *(
                [primary]
                if isinstance(primary := binding.get("transcript_link"), str) and primary
                else []
            ),
            *(
                item
                for item in (raw_prev if isinstance(raw_prev, list) else ())
                if isinstance(item, str) and item
            ),
        ]
        valid_uuid = ""
        with suppress(ValueError):
            valid_uuid = str(UUID(conversation))
        for raw_link in dict.fromkeys(candidate_links):
            link_path = Path(raw_link)
            owned_link = is_bound_claude_transcript(link_path, expected_target)
            remove_project_link(link_path, expected_target)
            if valid_uuid and owned_link:
                subagent_root = link_path.parent / valid_uuid
                if is_link_or_junction(subagent_root):
                    unlink_link_or_junction(subagent_root)
                elif subagent_root.is_dir():
                    shutil.rmtree(subagent_root, ignore_errors=True)


def snapshot_claude_member_transcript(
    workflow_directory: Path,
    claude_directory: Path,
    member_base: Path,
    *,
    conversation_id: str | None,
    profile: Path | None = None,
) -> None:
    """Mirror only one member's active Claude session and its active subagents into workflow storage."""
    resolved_workflow = workflow_directory.resolve()
    if not owns_native_harness_storage(resolved_workflow) or not claude_directory.is_dir():
        return
    record_file = member_base.with_suffix(".session")
    member_stem, _ = _canonical_anchor_session_record(claude_directory, record_file)
    binding: dict[str, object] | None = read_json_object(record_file)
    if binding is None:
        if not conversation_id:
            return
        binding = {"id": conversation_id}
    default_profile = (
        profile.expanduser() if profile is not None else resolve_profile_config_dir("claude")
    )
    mirror_claude_binding(
        claude_directory,
        resolved_workflow,
        member_stem,
        binding,
        default_profile=default_profile,
        is_history=False,
    )


def snapshot_claude_portable_storage(
    workflow_directory: Path,
    claude_directory: Path,
    *,
    member_stems: Collection[str] | None = None,
) -> bool:
    """Mirror unbound Turn-1 headless transcripts and native subagent JSONLs into `claude_directory`."""
    resolved_workflow = workflow_directory.resolve()
    if not owns_native_harness_storage(resolved_workflow) or not claude_directory.is_dir():
        return True
    stem_filter = (
        frozenset(s.strip() for s in member_stems if s and s.strip())
        if member_stems is not None
        else None
    )
    if stem_filter is not None and not stem_filter:
        return True
    default_profile = resolve_profile_config_dir("claude")
    all_ok = True
    try:
        record_files = sorted(claude_directory.glob("member-*.session"))
        history_files = sorted(claude_directory.glob("member-*.history-sessions"))
    except OSError as error:
        logger.warning("Failed to list Claude session bindings in {}: {}", claude_directory, error)
        return False

    bindings: list[tuple[str, dict[str, object], bool]] = []
    for record_file in record_files:
        stem, _ = _canonical_anchor_session_record(claude_directory, record_file)
        if stem_filter is not None and stem not in stem_filter:
            continue
        try:
            parsed = json.loads(record_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as error:
            logger.warning("Failed to read Claude session binding {}: {}", record_file, error)
            all_ok = False
            continue
        if not isinstance(parsed, dict):
            logger.warning("Invalid Claude session binding {} (expected JSON object).", record_file)
            all_ok = False
            continue
        bindings.append((stem, parsed, False))
    for history_file in history_files:
        stem = history_file.name.removesuffix(".history-sessions")
        if stem_filter is not None and stem not in stem_filter:
            continue
        seen_lines: set[str] = set()
        try:
            rows = read_jsonl_objects(history_file)
        except OSError as error:
            logger.warning("Failed to read Claude history file {}: {}", history_file, error)
            all_ok = False
            continue
        for row in rows:
            sig = json.dumps(row, sort_keys=True, ensure_ascii=False)
            if sig not in seen_lines:
                seen_lines.add(sig)
                bindings.append((stem, row, True))

    for member_stem, binding, is_history in bindings:
        if not mirror_claude_binding(
            claude_directory,
            resolved_workflow,
            member_stem,
            binding,
            default_profile=default_profile,
            is_history=is_history,
        ):
            all_ok = False
    return all_ok


def reconcile_claude_relocated_storage(workflow_directory: Path, claude_directory: Path) -> bool:
    """Archive relocated `member-*.session` bindings whose native profile or transcript differs."""
    if not claude_directory.is_dir():
        return True
    local_profile = str(resolve_profile_config_dir("claude").resolve())
    resolved_workflow = workflow_directory.resolve()
    all_ok = True
    try:
        history_files = sorted(claude_directory.glob("member-*.history-sessions"))
        record_files = sorted(claude_directory.glob("member-*.session"))
    except OSError as error:
        logger.warning("Failed to list Claude session bindings in {}: {}", claude_directory, error)
        return False

    for history_file in history_files:
        member_stem = history_file.name.removesuffix(".history-sessions")
        try:
            raw_history_lines = history_file.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            logger.warning("Failed to read Claude history file {}: {}", history_file, error)
            all_ok = False
            continue
        cleaned_lines: list[str] = []
        mutated = False
        for raw_line in raw_history_lines:
            if not (stripped := raw_line.strip()):
                continue
            try:
                entry = json.loads(stripped)
            except ValueError:
                cleaned_lines.append(stripped)
                continue
            if isinstance(entry, dict) and "transcript_link" in entry:
                raw_link = str(entry.get("transcript_link") or "").strip()
                hist_id = str(entry.get("id") or "").strip()
                keep = False
                if raw_link and (cand := Path(raw_link)).is_absolute():
                    owned = (
                        claude_directory / "projects" / "agents" / member_stem / f"{hist_id}.jsonl"
                    )
                    with suppress(OSError):
                        keep = (
                            cand.resolve().is_relative_to(resolved_workflow)
                            if cand.is_symlink()
                            else (bool(hist_id) and is_bound_claude_transcript(cand, owned))
                        )
                if not keep:
                    entry.pop("transcript_link", None)
                    entry.pop("native_profile", None)
                    mutated = True
                    cleaned_lines.append(json.dumps(entry, ensure_ascii=False))
                    continue
            cleaned_lines.append(stripped)
        if mutated:
            try:
                write_private_text(history_file, "\n".join(cleaned_lines) + "\n")
            except OSError as error:
                logger.warning("Failed to update Claude history file {}: {}", history_file, error)
                all_ok = False

    for record_file in record_files:
        try:
            parsed_binding = json.loads(record_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as error:
            logger.warning("Failed to read Claude session binding {}: {}", record_file, error)
            all_ok = False
            continue
        if not isinstance(parsed_binding, dict):
            logger.warning("Invalid Claude session binding {} (expected JSON object).", record_file)
            all_ok = False
            continue
        binding = parsed_binding
        conv_id = str(binding.get("id") or "").strip()
        saved_prof = str(binding.get("native_profile") or "").strip()
        raw_link = str(binding.get("transcript_link") or "").strip()
        member_stem, anchor_record = _canonical_anchor_session_record(claude_directory, record_file)
        expected_owned = session_directory(anchor_record) / f"{conv_id}.jsonl"
        if (
            raw_link
            and (saved_prof == local_profile or is_known_local_claude_profile(saved_prof))
            and expected_owned.is_file()
            and Path(raw_link).is_absolute()
            and is_bound_claude_transcript(Path(raw_link), expected_owned)
        ):
            continue
        history_file = claude_directory / f"{member_stem}.history-sessions"
        if conv_id:
            try:
                existing_ids = {
                    str(row["id"])
                    for row in read_jsonl_objects(history_file)
                    if isinstance(row.get("id"), str)
                }
                if conv_id not in existing_ids:
                    append_unique_lines(
                        history_file, (json.dumps({"id": conv_id}, ensure_ascii=False),)
                    )
            except OSError as error:
                logger.warning(
                    "Failed to archive relocated Claude session {} into {}: {}",
                    record_file,
                    history_file,
                    error,
                )
                all_ok = False
                continue
        try:
            record_file.unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Failed to remove relocated Claude session {}: {}", record_file, error)
            all_ok = False
    return all_ok


def mirror_claude_binding(
    claude_directory: Path,
    resolved_workflow: Path,
    member_stem: str,
    binding: dict[str, object],
    *,
    default_profile: Path,
    is_history: bool,
) -> bool:
    """Mirror one Claude session transcript and its native subagents into `claude_directory`."""
    conversation_id = str(binding.get("id") or "").strip()
    if not conversation_id:
        return True
    raw_link = str(binding.get("transcript_link") or "").strip()
    if is_history and not raw_link:
        return True
    owned_dir = claude_directory / "projects" / "agents" / member_stem
    owned_transcript = owned_dir / f"{conversation_id}.jsonl"
    if (
        raw_link
        and owned_transcript.is_file()
        and not is_bound_claude_transcript(Path(raw_link), owned_transcript)
    ):
        return True
    raw_profile = str(binding.get("native_profile") or "").strip()
    profile_dir = (safe_expanduser(raw_profile) if raw_profile else None) or default_profile
    native_candidates: list[Path] = []
    bound_link_present = False
    raw_prev = binding.get("previous_transcript_links")
    for link_str in (
        raw_link,
        *(
            str(x).strip()
            for x in (raw_prev if isinstance(raw_prev, list) else ())
            if isinstance(x, str) and str(x).strip()
        ),
    ):
        if not link_str:
            continue
        cand = Path(link_str)
        if cand not in native_candidates:
            native_candidates.append(cand)
        if link_str == raw_link:
            with suppress(OSError):
                bound_link_present = cand.is_file() or (cand.parent / conversation_id).is_dir()
    if not bound_link_present and (projects_root := profile_dir / "projects").is_dir():
        with suppress(OSError):
            for cand in sorted(projects_root.glob(f"*/{conversation_id}.jsonl")):
                if cand not in native_candidates:
                    native_candidates.append(cand)
            for sub_root in sorted(projects_root.glob(f"*/{conversation_id}")):
                syn = sub_root.parent / f"{conversation_id}.jsonl"
                if syn not in native_candidates:
                    native_candidates.append(syn)

    all_ok = True
    for native_tp in native_candidates:
        foreign = False
        with suppress(OSError):
            if native_tp.is_symlink():
                foreign = not native_tp.resolve().is_relative_to(resolved_workflow)
            elif (
                native_tp.is_file()
                and owned_transcript.is_file()
                and not is_bound_claude_transcript(native_tp, owned_transcript)
                and native_tp.stat().st_nlink > 1
            ):
                foreign = True
        if foreign:
            continue
        try:
            if (
                native_tp.is_file()
                and not native_tp.is_symlink()
                and not is_bound_claude_transcript(native_tp, owned_transcript)
            ):
                owned_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                mirror_transcript_file(native_tp, owned_transcript)
        except OSError as error:
            logger.warning(
                "Failed to mirror Claude transcript {} -> {}: {}",
                native_tp,
                owned_transcript,
                error,
            )
            all_ok = False
        native_subs = native_tp.parent / conversation_id / "subagents"
        if not native_subs.is_dir():
            continue
        owned_subs = owned_dir / conversation_id / "subagents"
        try:
            for sub_file in sorted(native_subs.glob("*.jsonl")):
                if not sub_file.is_file() or sub_file.is_symlink():
                    continue
                target_sub = owned_subs / sub_file.name
                if target_sub.is_file() and (
                    target_sub.resolve() == sub_file.resolve()
                    or os.path.samefile(target_sub, sub_file)
                ):
                    continue
                owned_subs.mkdir(mode=0o700, parents=True, exist_ok=True)
                mirror_transcript_file(sub_file, target_sub)
        except OSError as error:
            logger.warning(
                "Failed to mirror Claude subagent transcripts {} -> {}: {}",
                native_subs,
                owned_subs,
                error,
            )
            all_ok = False
    return all_ok
