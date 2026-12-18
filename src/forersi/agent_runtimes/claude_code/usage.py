# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Claude Code transcript token-usage and active prompt-token readers."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from forersi.agent_runtimes.pricing import ModelPricing, int_field
from forersi.agent_runtimes.usage_store import (
    MemberAccumulator,
    MemberUsage,
    can_use_claude_transcript_link,
    decode_member_entry,
    infer_role_name,
    iter_jsonl_dicts,
    lookup_cached_member,
    stat_sig,
    store_cached_member,
)

__all__ = [
    "collect_claude_members",
    "collect_single_claude_member",
    "latest_claude_prompt_tokens",
]


def collect_claude_members(
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan `runtime/harnesses/claude` active and archived member transcripts with stream dedup."""
    claude_dir = harnesses_root / "claude"
    if not claude_dir.is_dir():
        return []
    stems: dict[str, tuple[str, str]] = {}
    for entry in claude_dir.iterdir():
        if not entry.is_file():
            continue
        parsed = decode_member_entry(entry.name)
        if (
            parsed is not None
            and parsed[2] is not None
            and (parsed[2] in ("session", "history-sessions") or parsed[2].endswith(".session"))
        ):
            ext = parsed[2]
            stem = entry.name[: -(len(ext) + 1)]
            stems[stem] = (parsed[0], parsed[1])
    projects_agents = claude_dir / "projects" / "agents"
    if projects_agents.is_dir():
        for proj_dir in projects_agents.iterdir():
            if not proj_dir.is_dir():
                continue
            parsed = decode_member_entry(proj_dir.name)
            if parsed is not None and parsed[2] is None:
                stems.setdefault(proj_dir.name, (parsed[0], parsed[1]))

    results: list[MemberUsage] = []
    for member_stem in sorted(stems):
        workgroup, agent = stems[member_stem]
        member = collect_single_claude_member(
            claude_dir,
            member_stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
        )
        if member is not None:
            results.append(member)
    return results


def collect_single_claude_member(
    claude_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage | None:
    """Scan all rotated `<uuid>.jsonl`, `.history-sessions`, and subagent transcripts for one Claude member."""
    if not claude_dir.is_dir():
        return None
    entry = claude_dir / f"{member_stem}.session"
    history_entry = claude_dir / f"{member_stem}.history-sessions"
    bindings: list[dict[str, object]] = []
    if history_entry.is_file():
        with suppress(OSError, ValueError):
            for raw_line in history_entry.read_text(encoding="utf-8").splitlines():
                if raw_line.strip():
                    parsed_history = json.loads(raw_line)
                    if isinstance(parsed_history, dict):
                        bindings.append(parsed_history)
    if entry.is_file():
        with suppress(OSError, ValueError):
            raw_binding = json.loads(entry.read_text(encoding="utf-8"))
            if isinstance(raw_binding, dict):
                bindings.append(raw_binding)
    scope_entries = tuple(sorted(claude_dir.glob(f"{member_stem}.scope-*.session")))
    for scope_entry in scope_entries:
        with suppress(OSError, ValueError):
            raw_scope = json.loads(scope_entry.read_text(encoding="utf-8"))
            if isinstance(raw_scope, dict):
                bindings.append(raw_scope)

    agent_proj_dir = claude_dir / "projects" / "agents" / member_stem
    root_by_name: OrderedDict[str, Path] = OrderedDict()
    seen_root_paths: set[Path] = set()
    live_subagent_dirs: list[Path] = []
    portable_subagent_dirs: list[Path] = []
    if agent_proj_dir.is_dir():
        for root_file in sorted(agent_proj_dir.glob("*.jsonl")):
            if root_file.is_file():
                seen_root_paths.add(root_file.resolve())
                root_by_name[root_file.name] = root_file
        for conv_subdir in sorted(agent_proj_dir.iterdir()):
            if conv_subdir.is_dir():
                portable_subagent_dirs.append(conv_subdir / "subagents")
    for binding in bindings:
        link = binding.get("transcript_link")
        if isinstance(link, str) and link:
            link_path = Path(link)
            if not can_use_claude_transcript_link(link_path, claude_dir=claude_dir):
                continue
            if link_path.is_file() and link_path.resolve() not in seen_root_paths:
                seen_root_paths.add(link_path.resolve())
                existing_root = root_by_name.get(link_path.name)
                if existing_root is None:
                    root_by_name[link_path.name] = link_path
                else:
                    with suppress(OSError):
                        if link_path.stat().st_size > existing_root.stat().st_size:
                            root_by_name[link_path.name] = link_path
            if isinstance(conversation_id := binding.get("id"), str) and conversation_id:
                live_subagent_dirs.append(link_path.parent / conversation_id / "subagents")
    root_transcripts = list(root_by_name.values())
    if not root_transcripts:
        return None

    seen_subagent_paths: set[Path] = set()
    seen_subagent_logical_keys: set[tuple[str, str]] = set()
    subagent_transcripts: list[Path] = []
    for subagents_directory in (*live_subagent_dirs, *portable_subagent_dirs):
        if not subagents_directory.is_dir():
            continue
        logical_conversation = subagents_directory.parent.name
        for subagent_file in sorted(subagents_directory.glob("*.jsonl")):
            if not subagent_file.is_file():
                continue
            resolved_subagent = subagent_file.resolve()
            logical_key = (logical_conversation, subagent_file.name)
            if (
                resolved_subagent not in seen_subagent_paths
                and logical_key not in seen_subagent_logical_keys
            ):
                seen_subagent_paths.add(resolved_subagent)
                seen_subagent_logical_keys.add(logical_key)
                subagent_transcripts.append(subagent_file)

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "claude",
        entry,
        stat_sig(entry),
        stat_sig(history_entry),
        tuple((sf, stat_sig(sf)) for sf in scope_entries),
        tuple((p, stat_sig(p)) for p in root_transcripts),
        tuple((p, stat_sig(p)) for p in subagent_transcripts),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    # Claude streams multiple JSONL rows per API response sharing `message.id`; retain the last row.
    responses: dict[tuple[str, str], tuple[dict[str, object], dict[str, object]]] = {}
    for tpath in (*root_transcripts, *subagent_transcripts):
        for idx, record in enumerate(iter_jsonl_dicts(tpath, slim_claude_record)):
            msg = record.get("message")
            if not isinstance(msg, dict) or not isinstance(msg.get("usage"), dict):
                continue
            msg_id = str(msg.get("id") or record.get("uuid") or f"{tpath.name}:line-{idx}")
            responses[(tpath.name, msg_id)] = (record, msg)

    acc = MemberAccumulator(workgroup, agent, role, "claude")
    for record, msg in responses.values():
        usage = msg["usage"]
        assert isinstance(usage, dict)
        cost_val = record.get("costUSD")
        raw_cost = float(cost_val) if isinstance(cost_val, int | float) else None
        model_str = str(msg["model"]) if isinstance(msg.get("model"), str) else None
        acc.add_call(
            model_str,
            input_tokens=int_field(usage, "input_tokens"),
            cache_read_tokens=int_field(usage, "cache_read_input_tokens"),
            cache_write_tokens=int_field(usage, "cache_creation_input_tokens"),
            output_tokens=int_field(usage, "output_tokens"),
            provider_cost_usd=raw_cost,
            pricing_overrides=pricing_overrides,
        )
    built = acc.build()
    kept = built if (built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0) else None
    store_cached_member(cache_key, kept)
    return kept


def latest_claude_prompt_tokens(claude_dir: Path, stem: str) -> int:
    """Return the active Claude conversation's latest single-call prompt size in tokens, or `0`."""
    session_entry = claude_dir / f"{stem}.session"
    if not session_entry.is_file():
        return 0
    try:
        binding = json.loads(session_entry.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if (
        not isinstance(binding, dict)
        or not isinstance(conv_id := binding.get("id"), str)
        or not conv_id
    ):
        return 0
    owned = claude_dir / "projects" / "agents" / stem / f"{conv_id}.jsonl"
    link = binding.get("transcript_link")
    transcript = (
        owned
        if owned.is_file()
        else (
            Path(link)
            if isinstance(link, str)
            and Path(link).is_file()
            and can_use_claude_transcript_link(Path(link), claude_dir=claude_dir)
            else None
        )
    )
    if transcript is None:
        return 0
    latest = 0
    for record in iter_jsonl_dicts(transcript, slim_claude_record):
        msg = record.get("message")
        if isinstance(msg, dict) and isinstance(usage := msg.get("usage"), dict):
            latest = (
                int_field(usage, "input_tokens")
                + int_field(usage, "cache_read_input_tokens")
                + int_field(usage, "cache_creation_input_tokens")
            )
    return max(0, latest)


def slim_claude_record(parsed: dict[str, object]) -> dict[str, object] | None:
    """Retain only `uuid`, `costUSD`, and `message` id/model/usage fields from a Claude JSONL row."""
    slim: dict[str, object] = {}
    for scalar_key in ("uuid", "costUSD"):
        if scalar_key in parsed:
            slim[scalar_key] = parsed[scalar_key]
    msg = parsed.get("message")
    if isinstance(msg, dict):
        slim_msg = {key: msg[key] for key in ("id", "model", "usage") if key in msg}
        if slim_msg:
            slim["message"] = slim_msg
    return slim if slim else None
