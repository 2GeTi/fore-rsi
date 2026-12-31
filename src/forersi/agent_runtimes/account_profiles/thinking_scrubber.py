# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-organization thinking-signature scrubbing on real Pi and Claude Code JSONL transcripts.

Single owner for sanitizing org-bound `thinking` / `redacted_thinking` blocks and cryptographic
signature fields when a seat switches between distinct account organizations mid-conversation
(`#20/#27`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .profile_store import SavedAccountProfile
from .session_keys import _session_harness_dir, normalize_member_base_seat

__all__ = [
    "sanitize_cross_org_thinking_signatures",
]

_SIGNATURE_FIELDS = frozenset({"signature", "thinkingSignature", "thoughtSignature"})
_SCRUBBED_THINKING_PLACEHOLDER = "[thinking omitted across account switch]"


def sanitize_cross_org_thinking_signatures(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    old_profile: SavedAccountProfile | None = None,
    new_profile: SavedAccountProfile | None = None,
    force: bool = False,
) -> int:
    """Scrub incompatible cross-org thinking blocks and signatures from Pi and Claude JSONL (#20/#27).

    Called by `account_pool._commit_seat_profile_lease` whenever a seat switches OAuth profiles.
    Returns the total number of stripped thinking blocks and signature fields across rewritten files.
    """
    normalized = normalize_budget_harness_key(harness_key)
    if workflow_directory is None or (
        not force and not _is_cross_organization_switch(old_profile, new_profile)
    ):
        return 0
    if normalized not in ("claude", "pi"):
        return 0
    stems = _member_hex_stems(workgroup_name, agent_name)
    if not stems:
        return 0

    harness_dir = _session_harness_dir(normalized, workflow_directory.expanduser().resolve())
    if normalized == "pi":
        targets = [
            candidate
            for stem in stems
            if (candidate := harness_dir / stem / "session.jsonl").is_file()
        ]
    else:
        targets = _collect_claude_scrub_targets(harness_dir, stems, old_profile=old_profile)

    drop_all_thinking = normalized == "claude"
    total_removed = 0
    seen_paths: set[Path] = set()
    for path in targets:
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        with suppress(OSError, UnicodeError):
            lines = resolved.read_text(encoding="utf-8").splitlines()
            rewritten: list[str] = []
            file_removed = 0
            for line in lines:
                if not line.strip():
                    rewritten.append(line)
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    rewritten.append(line)
                    continue
                cleaned, count = _scrub_jsonl_record(
                    parsed, drop_all_thinking_blocks=drop_all_thinking
                )
                file_removed += count
                rewritten.append(
                    json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
                    if count
                    else line
                )
            if file_removed:
                write_private_text(resolved, "\n".join(rewritten) + "\n")
                total_removed += file_removed
    return total_removed


def _is_cross_organization_switch(
    old_profile: SavedAccountProfile | None, new_profile: SavedAccountProfile | None
) -> bool:
    if (
        old_profile is None
        or new_profile is None
        or old_profile.profile_id == new_profile.profile_id
    ):
        return False
    if (
        old_profile.fingerprint
        and new_profile.fingerprint
        and old_profile.fingerprint == new_profile.fingerprint
    ):
        return False
    if old_profile.organization_id and new_profile.organization_id:
        return old_profile.organization_id != new_profile.organization_id
    return True


def _scrub_jsonl_record(record: object, *, drop_all_thinking_blocks: bool) -> tuple[object, int]:
    """Scrub incompatible cross-org thinking blocks & cryptographic signature fields.

    For Claude Code (Anthropic API), leaving a `type="thinking"` block without a valid org-bound
    `signature` triggers HTTP 400, and leaving an empty text block (`text=""`) also triggers HTTP
    400 (`text content blocks must be non-empty`). When dropping thinking blocks empties an
    assistant content list, substitute a non-empty placeholder so the `uuid`/`parentUuid` chain
    remains valid across account switches.
    """
    removed = 0
    if isinstance(record, list):
        cleaned_list: list[object] = []
        dropped_any_block = False
        for item in record:
            if isinstance(item, Mapping):
                block_type = str(item.get("type") or "").strip().lower()
                if block_type == "redacted_thinking":
                    removed += 1
                    dropped_any_block = True
                    continue
                if block_type == "thinking" and (
                    drop_all_thinking_blocks or any(sig in item for sig in _SIGNATURE_FIELDS)
                ):
                    removed += 1
                    dropped_any_block = True
                    continue
            cleaned_item, count = _scrub_jsonl_record(
                item, drop_all_thinking_blocks=drop_all_thinking_blocks
            )
            removed += count
            cleaned_list.append(cleaned_item)
        if dropped_any_block and not cleaned_list:
            cleaned_list.append({"type": "text", "text": _SCRUBBED_THINKING_PLACEHOLDER})
        return cleaned_list, removed
    if isinstance(record, Mapping):
        cleaned_map: dict[str, object] = {}
        for key, value in record.items():
            if key in _SIGNATURE_FIELDS:
                removed += 1
                continue
            cleaned_val, count = _scrub_jsonl_record(
                value, drop_all_thinking_blocks=drop_all_thinking_blocks
            )
            removed += count
            cleaned_map[str(key)] = cleaned_val
        return cleaned_map, removed
    return record, 0


def _member_hex_stems(workgroup_name: str, agent_name: str) -> tuple[str, ...]:
    """Build exact hex-encoded `AgentRuntime.member_file_path` stems for `(workgroup, agent)`."""
    clean_group, clean_agent, base_agent, _ = normalize_member_base_seat(workgroup_name, agent_name)
    pairs = (
        (workgroup_name.strip(), agent_name.strip()),
        (clean_group, clean_agent),
        (clean_group, base_agent),
    )
    stems: list[str] = []
    for group_name, member_name in pairs:
        if group_name and member_name:
            stem = f"member-{group_name.encode().hex()}-{member_name.encode().hex()}"
            if stem not in stems:
                stems.append(stem)
    return tuple(stems)


def _collect_claude_scrub_targets(
    harness_dir: Path,
    stems: Sequence[str],
    *,
    old_profile: SavedAccountProfile | None,
) -> list[Path]:
    """Collect workflow-owned, unbound Turn-1 native profile, and subagent Claude JSONL files."""
    targets: list[Path] = []
    for stem in stems:
        record_files = [
            harness_dir / f"{stem}.session",
            *sorted(harness_dir.glob(f"{stem}.scope-*.session")),
        ]
        project_dir = harness_dir / "projects" / "agents" / stem
        matched_for_stem = False
        for record_file in record_files:
            binding = read_json_object(record_file)
            if not isinstance(binding, Mapping):
                continue
            conversation_id = str(binding.get("id") or "").strip()
            if not conversation_id:
                continue
            owned_jsonl = project_dir / f"{conversation_id}.jsonl"
            if owned_jsonl.is_file():
                targets.append(owned_jsonl)
                matched_for_stem = True
            owned_subagents = project_dir / conversation_id / "subagents"
            if owned_subagents.is_dir():
                with suppress(OSError):
                    targets.extend(sorted(owned_subagents.glob("*.jsonl")))
            native_roots: list[Path] = []
            raw_native_profile = str(binding.get("native_profile") or "").strip()
            if raw_native_profile:
                native_roots.append(Path(raw_native_profile).expanduser())
            if old_profile is not None and old_profile.config_directory is not None:
                native_roots.append(old_profile.config_directory.expanduser())
            for native_root in native_roots:
                native_projects = native_root / "projects"
                if not native_projects.is_dir():
                    continue
                with suppress(OSError):
                    for native_jsonl in sorted(native_projects.glob(f"*/{conversation_id}.jsonl")):
                        if native_jsonl.is_file():
                            targets.append(native_jsonl)
                            matched_for_stem = True
                        native_subagents = native_jsonl.parent / conversation_id / "subagents"
                        if native_subagents.is_dir():
                            targets.extend(sorted(native_subagents.glob("*.jsonl")))
        if not matched_for_stem and project_dir.is_dir():
            with suppress(OSError):
                targets.extend(sorted(project_dir.glob("*.jsonl")))
                targets.extend(sorted(project_dir.glob("*/subagents/*.jsonl")))
    return targets
