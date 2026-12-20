# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-owned `.session` bindings and transcript links for Claude Code conversations."""

import json
import os
import shutil
from pathlib import Path
from uuid import UUID, uuid4

from forersi.utils.paths import write_private_text

__all__ = [
    "bind_session_transcript",
    "is_bound_claude_transcript",
    "prepare_claude_session",
    "remove_project_link",
    "session_directory",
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
