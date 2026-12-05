# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""OpenAI Codex rollout token-usage and active prompt-token readers."""

from __future__ import annotations

import sqlite3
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
    "collect_codex_members",
    "collect_single_codex_member",
    "latest_codex_prompt_tokens",
]


def collect_codex_members(
    session_dir: Path,
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan registered and archived Codex rollout files via monotonic `total_token_usage` deltas."""
    codex_dir = harnesses_root / "codex"
    if not codex_dir.is_dir():
        return []
    member_stems: dict[str, tuple[str, str]] = {}
    for entry in codex_dir.iterdir():
        if not entry.is_file():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is not None and parsed[2] == "id":
            member_stems[entry.stem] = (parsed[0], parsed[1])
    for hist_member in discover_codex_history_members(session_dir):
        parsed = decode_member_entry(hist_member)
        if parsed is not None and parsed[2] == "id":
            member_stems.setdefault(hist_member[:-3], (parsed[0], parsed[1]))

    results: list[MemberUsage] = []
    for member_stem in sorted(member_stems):
        workgroup, agent = member_stems[member_stem]
        member = collect_single_codex_member(
            session_dir,
            codex_dir,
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


def collect_single_codex_member(
    session_dir: Path,
    codex_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage | None:
    """Scan all archived and active rollout files for one Codex member."""
    if not codex_dir.is_dir():
        return None
    from fore_rsi.agent_runtimes.codex.threads import (
        member_record_files,
        member_subagent_files,
    )

    entry = codex_dir / f"{member_stem}.id"
    parent_list = [p for p in member_record_files(session_dir, entry) if p.suffix == ".jsonl"]
    parent_rollouts = set(parent_list)
    subagent_list = [
        p
        for p in member_subagent_files(session_dir, entry)
        if p.suffix == ".jsonl" and p not in parent_rollouts
    ]
    rollouts = [*parent_list, *subagent_list]
    if not rollouts:
        return None

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "codex",
        entry,
        stat_sig(entry),
        tuple((p, stat_sig(p)) for p in rollouts),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    acc = MemberAccumulator(workgroup, agent, role, "codex")
    parent_model: str | None = None
    parent_seen_events: set[tuple[str, int]] = set()
    for rollout in rollouts:
        # Reset cumulative baseline per rollout file so rotated and subagent threads sum cleanly,
        # while `seen_events` advances `prev_counts` across revert rollouts sharing earlier events.
        is_parent = rollout in parent_rollouts
        seen_events = parent_seen_events if is_parent else set()
        current_model = parent_model
        prev_counts = (0, 0, 0, 0, 0)
        for record in iter_jsonl_dicts(rollout, slim_codex_record):
            rec_type, payload = record.get("type"), record.get("payload")
            if not isinstance(payload, dict):
                continue
            if rec_type == "session_meta":
                base_inst = payload.get("base_instructions")
                prov = base_inst.get("provenance") if isinstance(base_inst, dict) else None
                if isinstance(prov, dict) and isinstance(prov.get("model"), str):
                    current_model = prov["model"]
                    if is_parent:
                        parent_model = current_model
            elif rec_type == "turn_context":
                if isinstance(payload.get("model"), str) and payload["model"]:
                    current_model = payload["model"]
                    if is_parent:
                        parent_model = current_model
            elif rec_type == "event_msg" and payload.get("type") == "token_count":
                info = payload.get("info")
                if not isinstance(info, dict) or not isinstance(
                    tot := info.get("total_token_usage"), dict
                ):
                    continue
                cur = (
                    int_field(tot, "input_tokens"),
                    int_field(tot, "cached_input_tokens"),
                    int_field(tot, "cache_write_input_tokens"),
                    int_field(tot, "output_tokens"),
                    int_field(tot, "total_tokens"),
                )
                sig = (str(record.get("timestamp") or ""), cur[4])
                if sig in seen_events:
                    prev_counts = cur
                    continue
                seen_events.add(sig)
                if cur[4] < prev_counts[4] and isinstance(
                    last := info.get("last_token_usage"), dict
                ):
                    d_in_raw = int_field(last, "input_tokens")
                    d_cr = int_field(last, "cached_input_tokens")
                    d_cw = int_field(last, "cache_write_input_tokens")
                    d_out = int_field(last, "output_tokens")
                elif cur[4] > prev_counts[4]:
                    d_in_raw = max(0, cur[0] - prev_counts[0])
                    d_cr = max(0, cur[1] - prev_counts[1])
                    d_cw = max(0, cur[2] - prev_counts[2])
                    d_out = max(0, cur[3] - prev_counts[3])
                else:
                    continue
                prev_counts = cur
                # Codex `input_tokens` includes `cached_input_tokens` + `cache_write_input_tokens`.
                acc.add_call(
                    current_model,
                    input_tokens=max(0, d_in_raw - d_cr - d_cw),
                    cache_read_tokens=d_cr,
                    cache_write_tokens=d_cw,
                    output_tokens=d_out,
                    pricing_overrides=pricing_overrides,
                )
    built = acc.build()
    kept = built if built.usage.total_tokens > 0 else None
    store_cached_member(cache_key, kept)
    return kept


def latest_codex_prompt_tokens(session_dir: Path, codex_dir: Path, stem: str) -> int:
    """Return the active Codex thread's latest single-call prompt size in tokens, or `0`."""
    id_file = codex_dir / f"{stem}.id"
    if not id_file.is_file():
        return 0
    from fore_rsi.agent_runtimes.codex.threads import CodexThread, open_thread_index

    try:
        saved_tid = id_file.read_text(encoding="utf-8").strip()
        if not saved_tid:
            return 0
        with open_thread_index() as index:
            row = index.execute(
                "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_threads "
                "WHERE workflow = ? AND member = ?",
                (str(session_dir), id_file.name),
            ).fetchone()
        if row is None or row[0] != saved_tid:
            return 0
        thread_id, codex_home, sqlite_home, log_dir = row
        home = Path(codex_home)
        rollouts = CodexThread(
            id=thread_id,
            rollout=home / "sessions" / f"rollout-{thread_id}.jsonl",
            home=home,
            sqlite_home=Path(sqlite_home),
            log_dir=log_dir,
        ).record_files()
    except (OSError, sqlite3.Error, ValueError):
        return 0
    latest = 0
    for rollout in rollouts:
        if rollout.suffix != ".jsonl":
            continue
        for record in iter_jsonl_dicts(rollout, slim_codex_record):
            payload = record.get("payload")
            if (
                record.get("type") == "event_msg"
                and isinstance(payload, dict)
                and payload.get("type") == "token_count"
                and isinstance(info := payload.get("info"), dict)
                and isinstance(last := info.get("last_token_usage"), dict)
            ):
                latest = int_field(last, "input_tokens")
    return max(0, latest)


def discover_codex_history_members(session_dir: Path) -> tuple[str, ...]:
    """Return `member-*.id` names recorded in Codex history/subagent tables for `session_dir`."""
    from fore_rsi.agent_runtimes.codex.threads import open_thread_index

    with suppress(OSError, sqlite3.Error), open_thread_index() as index:
        rows = index.execute(
            "SELECT DISTINCT member FROM codex_thread_history WHERE workflow = ? "
            "UNION SELECT DISTINCT member FROM codex_subagent_threads WHERE workflow = ?",
            (str(session_dir), str(session_dir)),
        ).fetchall()
        return tuple(str(row[0]) for row in rows if row and isinstance(row[0], str))
    return ()


def slim_codex_record(parsed: dict[str, object]) -> dict[str, object] | None:
    """Retain only model provenance and `token_count` events from one Codex rollout JSONL row."""
    rec_type = parsed.get("type")
    payload = parsed.get("payload")
    if not isinstance(payload, dict):
        return None
    if rec_type == "session_meta":
        slim_meta: dict[str, object] = {}
        if isinstance(payload.get("id"), str):
            slim_meta["id"] = payload["id"]
        base_inst = payload.get("base_instructions")
        prov = base_inst.get("provenance") if isinstance(base_inst, dict) else None
        if isinstance(prov, dict) and "model" in prov:
            slim_meta["base_instructions"] = {"provenance": {"model": prov["model"]}}
        return {"type": rec_type, "payload": slim_meta} if slim_meta else None
    if rec_type == "turn_context" and "model" in payload:
        return {"type": rec_type, "payload": {"model": payload["model"]}}
    if rec_type == "event_msg" and payload.get("type") == "token_count":
        slim: dict[str, object] = {
            "type": rec_type,
            "payload": {"type": "token_count", "info": payload.get("info")},
        }
        if "timestamp" in parsed:
            slim["timestamp"] = parsed["timestamp"]
        return slim
    return None
