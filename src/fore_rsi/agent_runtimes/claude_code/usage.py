# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Claude Code transcript token-usage and active prompt-token readers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from fore_rsi.agent_runtimes.pricing import ModelPricing, int_field
from fore_rsi.agent_runtimes.usage_store import (
    MemberAccumulator,
    MemberUsage,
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
    session_dir: Path,
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan `runtime/harnesses/claude` active and archived member transcripts with stream/fork dedup."""
    del session_dir
    claude_dir = harnesses_root / "claude"
    if not claude_dir.is_dir():
        return []
    stems: dict[str, tuple[str, str]] = {}
    for entry in claude_dir.iterdir():
        if not entry.is_file():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is not None and parsed[2] in ("session", "history-sessions"):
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

    seed_msg_cache: dict[Path, set[str]] = {}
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
            seed_msg_cache=seed_msg_cache,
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
    seed_msg_cache: dict[Path, set[str]],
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
                    parsed_hist = json.loads(raw_line)
                    if isinstance(parsed_hist, dict):
                        bindings.append(parsed_hist)
    if entry.is_file():
        with suppress(OSError, ValueError):
            raw_binding = json.loads(entry.read_text(encoding="utf-8"))
            if isinstance(raw_binding, dict):
                bindings.append(raw_binding)

    seed_msg_ids: set[str] = set()
    for binding in bindings:
        if isinstance(fork_src := binding.get("fork_transcript"), str) and fork_src:
            seed_path = Path(fork_src)
            if seed_path not in seed_msg_cache:
                seed_msg_cache[seed_path] = read_claude_message_ids(seed_path)
            seed_msg_ids |= seed_msg_cache[seed_path]

    agent_proj_dir = claude_dir / "projects" / "agents" / member_stem
    seen_root_paths: set[Path] = set()
    root_transcripts: list[Path] = []
    subagent_dirs: list[Path] = []
    if agent_proj_dir.is_dir():
        for root_file in sorted(agent_proj_dir.glob("*.jsonl")):
            if root_file.is_file():
                seen_root_paths.add(root_file.resolve())
                root_transcripts.append(root_file)
        for conv_subdir in sorted(agent_proj_dir.iterdir()):
            if conv_subdir.is_dir():
                subagent_dirs.append(conv_subdir / "subagents")
    for binding in bindings:
        link = binding.get("transcript_link")
        if isinstance(link, str) and link:
            link_path = Path(link)
            if link_path.is_file() and link_path.resolve() not in seen_root_paths:
                seen_root_paths.add(link_path.resolve())
                root_transcripts.append(link_path)
            if isinstance(conv_id := binding.get("id"), str) and conv_id:
                subagent_dirs.append(link_path.parent / conv_id / "subagents")
    if not root_transcripts:
        return None

    seen_sub_paths: set[Path] = set()
    subagent_transcripts: list[Path] = []
    for sub_dir in subagent_dirs:
        if not sub_dir.is_dir():
            continue
        for sub_file in sorted(sub_dir.glob("*.jsonl")):
            if not sub_file.is_file():
                continue
            resolved_sub = sub_file.resolve()
            if resolved_sub not in seen_sub_paths:
                seen_sub_paths.add(resolved_sub)
                subagent_transcripts.append(sub_file)

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "claude",
        entry,
        stat_sig(entry),
        stat_sig(history_entry),
        tuple((p, stat_sig(p)) for p in root_transcripts),
        tuple((p, stat_sig(p)) for p in subagent_transcripts),
        len(seed_msg_ids),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    # Claude streams multiple JSONL rows per API response sharing `message.id`; retain the last row.
    responses: dict[tuple[str, str], tuple[dict[str, object], dict[str, object]]] = {}
    for tpath, exclude_seed in (
        *((root_path, True) for root_path in root_transcripts),
        *((sub_path, False) for sub_path in subagent_transcripts),
    ):
        for idx, record in enumerate(iter_jsonl_dicts(tpath, slim_claude_record)):
            msg = record.get("message")
            if not isinstance(msg, dict) or not isinstance(msg.get("usage"), dict):
                continue
            msg_id = str(msg.get("id") or record.get("uuid") or f"{tpath.name}:line-{idx}")
            if not (exclude_seed and msg_id in seed_msg_ids):
                responses[(tpath.name, msg_id)] = (record, msg)

    acc = MemberAccumulator(workgroup, agent, role, "claude")
    for record, msg in responses.values():
        usage = msg["usage"]
        assert isinstance(usage, dict)
        raw_cost = (
            float(record["costUSD"])
            if isinstance(record.get("costUSD"), (int, float))
            else None
        )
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
    if not isinstance(binding, dict) or not isinstance(conv_id := binding.get("id"), str) or not conv_id:
        return 0
    owned = claude_dir / "projects" / "agents" / stem / f"{conv_id}.jsonl"
    link = binding.get("transcript_link")
    transcript = (
        owned
        if owned.is_file()
        else (Path(link) if isinstance(link, str) and Path(link).is_file() else None)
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


def read_claude_message_ids(path: Path) -> set[str]:
    """Return all assistant `message.id` (or `uuid`) strings recorded in a Claude seed `.jsonl`."""
    ids: set[str] = set()
    for record in iter_jsonl_dicts(path, slim_claude_record):
        msg = record.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("id"), str) and msg["id"]:
            ids.add(msg["id"])
        elif isinstance(record.get("uuid"), str) and record["uuid"]:
            ids.add(record["uuid"])
    return ids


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
