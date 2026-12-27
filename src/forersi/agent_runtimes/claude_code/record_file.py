# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-owned `.session` bindings and transcript links for Claude Code conversations."""

import json
import os
import shutil
from contextlib import suppress
from pathlib import Path
from uuid import UUID, uuid4

from forersi.agent_runtimes.account_profiles import (
    is_known_local_claude_profile,
    resolve_profile_config_dir,
)
from forersi.agent_runtimes.usage_store import (
    decode_member_entry,
    encode_member_stem,
    mirror_transcript_file,
)
from forersi.utils.paths import (
    append_unique_lines,
    is_link_or_junction,
    link_directory,
    read_unique_lines,
    unlink_link_or_junction,
    write_private_text,
)
from forersi.workflow_runtimes.session_location import owns_native_harness_storage

__all__ = [
    "bind_session_transcript",
    "heal_dangling_claude_tool_uses",
    "is_bound_claude_transcript",
    "mirror_claude_binding",
    "prepare_claude_session",
    "reconcile_claude_relocated_storage",
    "remove_claude_workflow_storage",
    "remove_project_link",
    "session_directory",
    "snapshot_claude_member_transcript",
    "snapshot_claude_portable_storage",
]


def prepare_claude_session(member: Path, profile: Path) -> tuple[list[str], str]:
    """Prepare storage links and CLI session flags for a fresh or resumed Claude member.

    Called by `ClaudeCodeAgentRuntime` before interactive or headless turns. Re-links
    `<profile>/projects/<slug>/<uuid>.jsonl` across `CLAUDE_CONFIG_DIR` account switches while
    recording prior symlink locations in `previous_transcript_links` so `claude --resume <uuid>`
    preserves conversation history and `remove_workflow_storage` cleans every profile.

    Session mode selection:
        read or create `<member>.session`
            +-- `native_profile != profile`         --> re-link `<new_profile>/projects/<slug>/<uuid>.jsonl`
            +-- `<conversation>.jsonl` already exists --> `--resume <uuid>`
            +-- brand-new member                      --> `--session-id <uuid>`
    """
    record = member.with_suffix(".session")
    directory = session_directory(member)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_profile = profile.expanduser().resolve()
    binding: dict[str, object]
    try:
        loaded = json.loads(record.read_bytes())
        binding = loaded if isinstance(loaded, dict) else {}
    except FileNotFoundError:
        binding = {"id": str(uuid4()), "native_profile": str(resolved_profile)}
        write_private_text(record, json.dumps(binding))

    conversation = str(UUID(str(binding["id"])))
    old_profile = Path(str(binding["native_profile"])).expanduser().resolve()
    if old_profile != resolved_profile:
        if "transcript_link" not in binding:
            old_projects = old_profile / "projects"
            if old_projects.is_dir():
                for candidate in sorted(old_projects.glob(f"*/{conversation}.jsonl")):
                    if candidate.is_file() or candidate.is_symlink():
                        bind_session_transcript(member, candidate)
                        binding = json.loads(record.read_bytes())
                        break
        if "transcript_link" in binding:
            old_link = Path(str(binding["transcript_link"]))
            old_projects_root = (old_profile / "projects").resolve()
            relative_transcript = (
                old_link.parent.resolve().relative_to(old_projects_root) / old_link.name
            )
            new_native = resolved_profile / "projects" / relative_transcript
            raw_previous = binding.get("previous_transcript_links")
            previous_links = [
                str(item)
                for item in (raw_previous if isinstance(raw_previous, list) else [])
                if isinstance(item, str) and item and Path(item) != new_native
            ]
            if str(old_link) not in previous_links and old_link != new_native:
                previous_links.append(str(old_link))
            if previous_links:
                binding["previous_transcript_links"] = previous_links
            else:
                binding.pop("previous_transcript_links", None)
            binding["native_profile"] = str(resolved_profile)
            binding["transcript_link"] = str(new_native)
            write_private_text(record, json.dumps(binding))
            old_subagent_dir = old_link.parent / conversation
            owned_subagent_dir = directory / conversation
            new_subagent_dir = new_native.parent / conversation
            with suppress(OSError):
                if old_subagent_dir.is_dir() and not is_link_or_junction(old_subagent_dir):
                    if not owned_subagent_dir.exists():
                        shutil.move(str(old_subagent_dir), str(owned_subagent_dir))
                    else:
                        shutil.copytree(old_subagent_dir, owned_subagent_dir, dirs_exist_ok=True)
                        shutil.rmtree(old_subagent_dir, ignore_errors=True)
                    link_directory(old_subagent_dir, owned_subagent_dir, replace_stale=True)
                if owned_subagent_dir.is_dir() and not new_subagent_dir.exists():
                    new_subagent_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    link_directory(new_subagent_dir, owned_subagent_dir, replace_stale=True)
        else:
            binding["native_profile"] = str(resolved_profile)
            write_private_text(record, json.dumps(binding))

    if "transcript_link" in binding:
        bind_session_transcript(member, Path(str(binding["transcript_link"])))

    if (directory / f"{conversation}.jsonl").is_file():
        arguments = ["--resume", conversation]
    else:
        arguments = ["--session-id", conversation]
    return arguments, conversation


def bind_session_transcript(member: Path, native: Path) -> None:
    """Link Claude's profile transcript path `native` to the workflow-owned `<uuid>.jsonl`.

    Called by `ClaudeCodeAgentRuntime.on_turn_event` on `"session"` events and by
    `prepare_claude_session` on resume. Persists `transcript_link` in `<member>.session`
    before creating the symlink (or Windows hardlink fallback) so `remove_workflow_storage`
    can always clean it up after crashes.
    """
    record = member.with_suffix(".session")
    binding = json.loads(record.read_bytes())
    conversation = str(UUID(binding["id"]))
    directory = session_directory(member)
    owned = directory / f"{conversation}.jsonl"
    parent = native.parent.resolve()
    profile = binding["native_profile"]
    if (
        native.name != owned.name
        or not native.is_absolute()
        or parent.parent != (Path(profile) / "projects").resolve()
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
    """Trim any partial trailing line and close unmatched root `tool_use` blocks for `--resume`.

    Called after forced headless `claude -p` preemption before spawning `claude -p --resume <uuid>`
    so Anthropic's message validator never rejects dangling `tool_use` blocks left by `SIGTERM`.
    Returns the number of synthesized `tool_result` blocks appended.
    """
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
        if not isinstance(row, dict):
            continue
        if row.get("isSidechain") or row.get("parent_tool_use_id") or row.get("parentToolUseID"):
            continue
        if isinstance(row_uuid := row.get("uuid"), str) and row_uuid.strip():
            last_uuid = row_uuid.strip()
        if isinstance(row_sid := row.get("sessionId"), str) and row_sid.strip():
            session_id = row_sid.strip()
        msg = row.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if row.get("type") == "assistant" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") in (
                    "tool_use",
                    "server_tool_use",
                ):
                    tid = str(block.get("id") or "").strip()
                    if tid and tid not in open_tool_ids:
                        open_tool_ids.append(tid)
        elif row.get("type") == "user" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") in (
                    "tool_result",
                    "mcp_tool_result",
                ):
                    tid = str(block.get("tool_use_id") or "").strip()
                    if tid:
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
                        "content": (
                            "[Preempted mid-turn by workflow supervisor to deliver urgent "
                            "factual update]"
                        ),
                    }
                    for tid in dangling
                ],
            },
        }
        if last_uuid is not None:
            healed_row["parentUuid"] = last_uuid
        valid_lines.append(json.dumps(healed_row, ensure_ascii=False).encode("utf-8"))

    rewritten = (b"\n".join(valid_lines) + b"\n") if valid_lines else b""
    write_private_text(transcript_path, rewritten.decode("utf-8"))
    return len(dangling)


def remove_claude_workflow_storage(workflow_directory: Path, claude_directory: Path) -> None:
    """Unlink profile-level Claude transcript symlinks/hardlinks pointing into `workflow_directory`."""
    if not owns_native_harness_storage(workflow_directory) or not claude_directory.is_dir():
        return
    records_and_bindings: list[tuple[Path, dict[str, object]]] = []
    for record in claude_directory.glob("member-*.session"):
        parsed_member = decode_member_entry(record.name)
        anchor = (
            claude_directory / f"{encode_member_stem(parsed_member[0], parsed_member[1])}.session"
            if parsed_member is not None
            else record
        )
        with suppress(OSError, ValueError):
            parsed = json.loads(record.read_bytes())
            if isinstance(parsed, dict) and "id" in parsed:
                records_and_bindings.append((anchor, parsed))
    for history_record in claude_directory.glob("member-*.history-sessions"):
        anchor = history_record.with_suffix(".session")
        for line in read_unique_lines(history_record):
            with suppress(ValueError):
                parsed = json.loads(line)
                if isinstance(parsed, dict) and "id" in parsed:
                    records_and_bindings.append((anchor, parsed))
    for record, binding in records_and_bindings:
        conversation = str(binding["id"])
        project_directory = session_directory(record)
        candidate_links: list[str] = []
        if isinstance(primary_link := binding.get("transcript_link"), str) and primary_link:
            candidate_links.append(primary_link)
        if isinstance(prev_links := binding.get("previous_transcript_links"), list):
            candidate_links.extend(item for item in prev_links if isinstance(item, str) and item)
        expected_target = project_directory / f"{conversation}.jsonl"
        for raw_link in dict.fromkeys(candidate_links):
            link_path = Path(raw_link)
            owned_link = is_bound_claude_transcript(link_path, expected_target)
            remove_project_link(link_path, expected_target)
            try:
                valid_uuid = str(UUID(conversation))
            except ValueError:
                valid_uuid = ""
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
    member_stem = record_file.name.split(".scope-", 1)[0].removesuffix(".session")
    binding: dict[str, object] | None = None
    if record_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed_binding = json.loads(record_file.read_text(encoding="utf-8"))
            if isinstance(parsed_binding, dict):
                binding = parsed_binding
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


def snapshot_claude_portable_storage(workflow_directory: Path, claude_directory: Path) -> None:
    """Mirror unbound Turn-1 headless transcripts and native subagent JSONLs into `claude_directory`."""
    resolved_workflow = workflow_directory.resolve()
    if not owns_native_harness_storage(resolved_workflow) or not claude_directory.is_dir():
        return
    default_profile = resolve_profile_config_dir("claude")
    bindings_by_stem: list[tuple[str, dict[str, object], bool]] = []
    for record_file in sorted(claude_directory.glob("member-*.session")):
        member_stem = record_file.name.split(".scope-", 1)[0].removesuffix(".session")
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed_binding = json.loads(record_file.read_text(encoding="utf-8"))
            if isinstance(parsed_binding, dict):
                bindings_by_stem.append((member_stem, parsed_binding, False))
    for history_file in sorted(claude_directory.glob("member-*.history-sessions")):
        member_stem = history_file.name.removesuffix(".history-sessions")
        for line in read_unique_lines(history_file):
            with suppress(ValueError):
                parsed_history = json.loads(line)
                if isinstance(parsed_history, dict):
                    bindings_by_stem.append((member_stem, parsed_history, True))

    for member_stem, binding, is_history in bindings_by_stem:
        mirror_claude_binding(
            claude_directory,
            resolved_workflow,
            member_stem,
            binding,
            default_profile=default_profile,
            is_history=is_history,
        )


def reconcile_claude_relocated_storage(workflow_directory: Path, claude_directory: Path) -> None:
    """Archive relocated `member-*.session` bindings whose native profile or transcript differs."""
    if not claude_directory.is_dir():
        return
    local_profile = str(resolve_profile_config_dir("claude").resolve())
    resolved_workflow = workflow_directory.resolve()
    for history_file in sorted(claude_directory.glob("member-*.history-sessions")):
        member_stem = history_file.name.removesuffix(".history-sessions")
        cleaned_lines: list[str] = []
        mutated_history = False
        try:
            raw_history_lines = history_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw_line in raw_history_lines:
            stripped_line = raw_line.strip()
            if not stripped_line:
                continue
            try:
                parsed_entry = json.loads(stripped_line)
            except ValueError:
                cleaned_lines.append(stripped_line)
                continue
            if isinstance(parsed_entry, dict) and "transcript_link" in parsed_entry:
                raw_history_link = str(parsed_entry.get("transcript_link") or "").strip()
                history_id = str(parsed_entry.get("id") or "").strip()
                keep_history_link = False
                if raw_history_link:
                    history_candidate = Path(raw_history_link)
                    expected_history_owned = (
                        claude_directory
                        / "projects"
                        / "agents"
                        / member_stem
                        / f"{history_id}.jsonl"
                        if history_id
                        else None
                    )
                    with suppress(OSError):
                        if history_candidate.is_absolute():
                            if history_candidate.is_symlink():
                                keep_history_link = history_candidate.resolve().is_relative_to(
                                    resolved_workflow
                                )
                            elif expected_history_owned is not None:
                                keep_history_link = is_bound_claude_transcript(
                                    history_candidate, expected_history_owned
                                )
                if not keep_history_link:
                    parsed_entry.pop("transcript_link", None)
                    parsed_entry.pop("native_profile", None)
                    mutated_history = True
                    cleaned_lines.append(json.dumps(parsed_entry, ensure_ascii=False))
                    continue
            cleaned_lines.append(stripped_line)
        if mutated_history:
            with suppress(OSError):
                write_private_text(history_file, "\n".join(cleaned_lines) + "\n")

    for record_file in sorted(claude_directory.glob("member-*.session")):
        try:
            binding = json.loads(record_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(binding, dict):
            continue
        conversation_id = str(binding.get("id") or "").strip()
        saved_profile = str(binding.get("native_profile") or "").strip()
        raw_link = str(binding.get("transcript_link") or "").strip()
        anchor_record = (
            claude_directory / f"{record_file.name.split('.scope-', 1)[0]}"
            if ".scope-" in record_file.name
            else record_file
        )
        expected_owned = session_directory(anchor_record) / f"{conversation_id}.jsonl"
        link_valid = False
        if (
            raw_link
            and (saved_profile == local_profile or is_known_local_claude_profile(saved_profile))
            and expected_owned.is_file()
        ):
            link_candidate = Path(raw_link)
            if link_candidate.is_absolute():
                link_valid = is_bound_claude_transcript(link_candidate, expected_owned)
        if link_valid:
            continue
        member_stem = record_file.name.split(".scope-", 1)[0].removesuffix(".session")
        history_file = claude_directory / f"{member_stem}.history-sessions"
        if conversation_id:
            existing_lines = read_unique_lines(history_file)
            existing_ids: set[str] = set()
            for existing_line in existing_lines:
                with suppress(ValueError):
                    parsed_history = json.loads(existing_line)
                    if isinstance(parsed_history, dict) and isinstance(
                        parsed_history.get("id"), str
                    ):
                        existing_ids.add(parsed_history["id"])
            if conversation_id not in existing_ids:
                with suppress(OSError):
                    append_unique_lines(
                        history_file, (json.dumps({"id": conversation_id}, ensure_ascii=False),)
                    )
        with suppress(OSError):
            record_file.unlink(missing_ok=True)


def mirror_claude_binding(
    claude_directory: Path,
    resolved_workflow: Path,
    member_stem: str,
    binding: dict[str, object],
    *,
    default_profile: Path,
    is_history: bool,
) -> None:
    """Mirror one Claude session transcript and its native subagents into `claude_directory`."""
    conversation_id = str(binding.get("id") or "").strip()
    if not conversation_id:
        return
    raw_link = str(binding.get("transcript_link") or "").strip()
    if is_history and not raw_link:
        return
    owned_dir = claude_directory / "projects" / "agents" / member_stem
    owned_transcript = owned_dir / f"{conversation_id}.jsonl"
    if (
        raw_link
        and owned_transcript.is_file()
        and not is_bound_claude_transcript(Path(raw_link), owned_transcript)
    ):
        return
    raw_profile = str(binding.get("native_profile") or "").strip()
    profile_dir = Path(raw_profile).expanduser() if raw_profile else default_profile
    native_candidates: list[Path] = []
    bound_link_present = False
    raw_previous = binding.get("previous_transcript_links")
    all_links = [
        raw_link,
        *(
            str(item).strip()
            for item in (raw_previous if isinstance(raw_previous, list) else ())
            if isinstance(item, str) and str(item).strip()
        ),
    ]
    for link_str in all_links:
        if not link_str:
            continue
        link_candidate = Path(link_str)
        if link_candidate not in native_candidates:
            native_candidates.append(link_candidate)
        if link_str == raw_link:
            with suppress(OSError):
                bound_link_present = (
                    link_candidate.is_file() or (link_candidate.parent / conversation_id).is_dir()
                )
    if not bound_link_present:
        projects_root = profile_dir / "projects"
        if projects_root.is_dir():
            with suppress(OSError):
                for candidate in sorted(projects_root.glob(f"*/{conversation_id}.jsonl")):
                    if candidate not in native_candidates:
                        native_candidates.append(candidate)
                for subagent_root in sorted(projects_root.glob(f"*/{conversation_id}")):
                    synthetic_root = subagent_root.parent / f"{conversation_id}.jsonl"
                    if synthetic_root not in native_candidates:
                        native_candidates.append(synthetic_root)

    for native_transcript in native_candidates:
        foreign_native = False
        with suppress(OSError):
            if native_transcript.is_symlink():
                foreign_native = not native_transcript.resolve().is_relative_to(resolved_workflow)
            elif (
                native_transcript.is_file()
                and owned_transcript.is_file()
                and not is_bound_claude_transcript(native_transcript, owned_transcript)
                and native_transcript.stat().st_nlink > 1
            ):
                foreign_native = True
        if foreign_native:
            continue
        with suppress(OSError):
            if (
                native_transcript.is_file()
                and not native_transcript.is_symlink()
                and not is_bound_claude_transcript(native_transcript, owned_transcript)
            ):
                owned_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                mirror_transcript_file(native_transcript, owned_transcript)

        native_subagents = native_transcript.parent / conversation_id / "subagents"
        if not native_subagents.is_dir():
            continue
        owned_subagents = owned_dir / conversation_id / "subagents"
        with suppress(OSError):
            for subagent_file in sorted(native_subagents.glob("*.jsonl")):
                if not subagent_file.is_file() or subagent_file.is_symlink():
                    continue
                target_subagent = owned_subagents / subagent_file.name
                if target_subagent.is_file() and (
                    target_subagent.resolve() == subagent_file.resolve()
                    or os.path.samefile(target_subagent, subagent_file)
                ):
                    continue
                owned_subagents.mkdir(mode=0o700, parents=True, exist_ok=True)
                mirror_transcript_file(subagent_file, target_subagent)
