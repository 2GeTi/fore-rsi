# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-owned `.session` bindings and transcript symlinks for Claude Code conversations."""

import json
import os
import shutil
from pathlib import Path
from uuid import UUID, uuid4

from fore_rsi.utils.paths import write_private_text


def prepare_claude_session(member: Path, profile: Path) -> tuple[dict[str, str], list[str], str]:
    """Prepare storage links and CLI session flags for a fresh, forked, or resumed Claude member.

    Called by `ClaudeCodeAgentRuntime.build_launch_command()`. Returns
    `(profile_environment, cli_arguments, conversation_uuid)`.

    Session mode selection:
        read or create `<member>.session`
            +-- `<conversation>.jsonl` already exists --> `--resume <uuid>`
            +-- `"fork_transcript"` in binding        --> `--resume <seed.jsonl> --fork-session --session-id <uuid>`
            +-- brand-new member                      --> `--session-id <uuid>`
            (+ `--system-prompt-snapshot off` whenever `"fork_transcript"` is set so the child's
               own role prompt replaces the seed's saved system-prompt snapshot)
    """
    record = member.with_suffix(".session")
    directory = session_directory(member)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        binding = json.loads(record.read_bytes())
    except FileNotFoundError:
        binding = {"id": str(uuid4()), "native_profile": str(profile)}
        write_private_text(record, json.dumps(binding))

    conversation = str(UUID(binding["id"]))
    environment: dict[str, str] = {}
    if "native_profile" not in binding:
        profile = Path(binding.get("profile") or binding["home"])
        alias = get_claude_project_link(profile, conversation)
        link_project_directory(alias, directory)
        environment = {
            "CLAUDE_CONFIG_DIR": str(profile),
            "CLAUDE_CODE_PROJECT_DIR_NAME": alias.name,
        }
    elif "transcript_link" in binding:
        bind_session_transcript(member, Path(binding["transcript_link"]))

    if (directory / f"{conversation}.jsonl").is_file():
        arguments = ["--resume", conversation]
    elif "fork_transcript" in binding:
        arguments = [
            "--resume",
            binding["fork_transcript"],
            "--fork-session",
            "--session-id",
            conversation,
        ]
    else:
        arguments = ["--session-id", conversation]

    if "fork_transcript" in binding:
        # Apply the child's own role prompt instead of replaying the seed's saved prompt snapshot.
        arguments.extend(["--system-prompt-snapshot", "off"])
    return environment, arguments, conversation


def snapshot_claude_session(member: Path, snapshots_directory: Path) -> Path:
    """Copy `member`'s settled `.jsonl` transcript into an immutable snapshot directory.

    Called by `ClaudeCodeAgentRuntime.capture_fork_snapshot()`. Preserves the original
    `<conversation_uuid>.jsonl` filename inside a dedicated snapshot folder so `--resume`
    sees an untouched transcript while `member` continues appending to its own live file.
    Returns the snapshot stem path (without `.session`) accepted by `fork_claude_session`.
    """
    source = json.loads(member.with_suffix(".session").read_bytes())
    transcript = session_directory(member) / f"{UUID(source['id'])}.jsonl"
    if not transcript.is_file():
        raise FileNotFoundError(f"Claude member has no saved conversation: {transcript}")
    snapshot_dir = snapshots_directory / uuid4().hex
    snapshot_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    snapshot_transcript = snapshot_dir / transcript.name
    shutil.copyfile(transcript, snapshot_transcript)
    snapshot_transcript.chmod(0o600)
    snapshot_stem = snapshot_dir / "snapshot"
    binding = {**source, "snapshot_transcript": str(snapshot_transcript.resolve())}
    write_private_text(snapshot_stem.with_suffix(".session"), json.dumps(binding))
    return snapshot_stem.resolve()


def fork_claude_session(seed: Path, child: Path) -> None:
    """Write `<child>.session` allocating a fresh UUID that forks `seed`'s `.jsonl` transcript.

    Called by `ClaudeCodeAgentRuntime.fork_from()`. Pre-computes `transcript_link` inside the
    seed's native project directory so `prepare_claude_session` symlinks the child transcript into
    the workflow directory before Claude Code writes its first forked entry.
    """
    source = json.loads(seed.with_suffix(".session").read_bytes())
    transcript = (
        Path(source["snapshot_transcript"])
        if "snapshot_transcript" in source
        else session_directory(seed) / f"{UUID(source['id'])}.jsonl"
    )
    if not transcript.is_file():
        raise FileNotFoundError(f"Claude seed has no saved conversation: {transcript}")
    record = child.with_suffix(".session")
    if record.exists():
        raise FileExistsError(f"Claude member already has a session: {record}")

    conversation = str(uuid4())
    binding = {"id": conversation, "fork_transcript": str(transcript.resolve())}
    if "native_profile" in source:
        binding["native_profile"] = source["native_profile"]
        binding["transcript_link"] = str(
            Path(source["transcript_link"]).with_name(f"{conversation}.jsonl")
        )
    else:
        binding["profile"] = source.get("profile") or source["home"]
    write_private_text(record, json.dumps(binding))


def bind_session_transcript(member: Path, native: Path) -> None:
    """Symlink Claude's profile transcript path `native` to the workflow-owned `<uuid>.jsonl`.

    Called by `ClaudeCodeAgentRuntime.on_turn_event` on `"session"` events and by
    `prepare_claude_session` on resume/fork. Persists `transcript_link` in `<member>.session`
    before creating the symlink so `remove_workflow_storage` can always clean it up after crashes.
    """
    record = member.with_suffix(".session")
    binding = json.loads(record.read_bytes())
    conversation = str(UUID(binding["id"]))
    directory = session_directory(member)
    owned = directory / f"{conversation}.jsonl"
    parent = native.parent.resolve()
    if native.name == owned.name and parent == directory.resolve():
        return  # Project directory alias already routes writes directly into `directory`.

    profile = binding.get("native_profile") or binding.get("profile") or binding["home"]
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
    if native.exists() and not native.is_symlink() and not owned.exists():
        owned.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.move(str(native), str(owned))
    try:
        native.symlink_to(owned)
    except FileExistsError:
        if not native.is_symlink() or native.resolve() != owned.resolve():
            raise
    except OSError as error:
        if os.name != "nt" or getattr(error, "winerror", None) != 1314:
            raise
        owned.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not owned.exists():
            owned.write_bytes(b"")
        if not native.exists():
            os.link(owned, native)


def session_directory(member: Path) -> Path:
    """Return the workflow-owned project directory storing `<uuid>.jsonl` for `member`."""
    return member.parent / "projects" / "agents" / member.stem


def get_claude_project_link(home: Path, conversation: str) -> Path:
    """Return the `<claude_home>/projects/fore-rsi-<uuid>` symlink path for `conversation`."""
    return home / "projects" / f"fore-rsi-{UUID(conversation)}"


def link_project_directory(link: Path, target: Path) -> None:
    """Create directory symlink `link -> target`, failing if `link` already points elsewhere."""
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    link.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=True)
    except FileExistsError:
        if not link.is_symlink() or link.resolve() != target.resolve():
            raise RuntimeError(f"Claude project directory is already in use: {link}") from None


def remove_project_link(link: Path, target: Path) -> None:
    """Unlink `link` only if it is still a symlink resolving to `target`."""
    if link.is_symlink() and link.resolve() == target.resolve():
        link.unlink()
