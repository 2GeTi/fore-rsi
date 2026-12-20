# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Antigravity (`agy`) brain transcript discovery, descendant tracking, and token-usage readers."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from forersi.agent_runtimes.pricing import ModelPricing, int_field
from forersi.agent_runtimes.usage_store import (
    JSONL_CACHE_LOCK,
    IncrementalFileLedger,
    MemberAccumulator,
    MemberUsage,
    PromptTokenTrace,
    decode_member_entry,
    encode_member_stem,
    infer_role_name,
    lookup_cached_member,
    stat_sig,
    store_cached_member,
    update_incremental_jsonl_ledger,
)

from .record_file import AGY_BRAIN_STORES, can_use_native_agy_brain, is_link_or_junction

__all__ = [
    "AGY_SUBAGENT_CREATED_RE",
    "collect_agy_members",
    "collect_single_agy_member",
    "discover_agy_descendant_ids",
    "find_agy_transcript",
    "latest_agy_prompt_tokens",
]

AGY_SUBAGENT_CREATED_RE = re.compile(
    r'Created the following subagent:\s*\{.*?"conversationId"\s*:\s*"([0-9a-fA-F-]{36})"',
    re.DOTALL,
)
AGY_SESSION_USAGE_CACHE: OrderedDict[tuple[object, ...], tuple[MemberUsage, ...]] = OrderedDict()


def collect_agy_members(
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    role_sig: tuple[tuple[str, str], ...] = (),
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan Antigravity `PLANNER_RESPONSE` entries across archived and active member conversations."""
    agy_dir = harnesses_root / "agy"
    if not agy_dir.is_dir():
        return []

    agy_sig = build_agy_dir_signature(agy_dir)
    agy_cache_key = (agy_dir, agy_sig, role_sig, pricing_sig)
    with JSONL_CACHE_LOCK:
        if (cached_agy := AGY_SESSION_USAGE_CACHE.get(agy_cache_key)) is not None:
            AGY_SESSION_USAGE_CACHE.move_to_end(agy_cache_key)
            return list(cached_agy)

    discovered: dict[tuple[str, str], str] = {}
    for entry in agy_dir.iterdir():
        if not entry.is_file():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is None or parsed[2] is None:
            continue
        if parsed[2] not in ("id", "history-ids") and not parsed[2].endswith(".id"):
            continue
        workgroup, agent, _ = parsed
        discovered.setdefault((workgroup, agent), encode_member_stem(workgroup, agent))

    results: list[MemberUsage] = []
    for (workgroup, agent), stem in sorted(discovered.items()):
        built = collect_single_agy_member(
            agy_dir,
            stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
        )
        if built is not None:
            results.append(built)

    with JSONL_CACHE_LOCK:
        AGY_SESSION_USAGE_CACHE[agy_cache_key] = tuple(results)
        AGY_SESSION_USAGE_CACHE.move_to_end(agy_cache_key)
        while len(AGY_SESSION_USAGE_CACHE) > 256:
            AGY_SESSION_USAGE_CACHE.popitem(last=False)
    return results


def collect_single_agy_member(
    agy_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage | None:
    """Scan archived and active transcripts for one Antigravity member in O(1) fleet time."""
    if not agy_dir.is_dir():
        return None
    entry = agy_dir / f"{member_stem}.id"
    history_file = entry.with_suffix(".history-ids")
    cost_file = entry.with_suffix(".cost.json")

    active_conversation_id, history_conversation_ids = read_agy_member_ids(entry)
    if not active_conversation_id and not history_conversation_ids:
        return None

    acp_cost_usd = read_acp_usd_cost(cost_file)
    root_conversation_ids = tuple(
        conversation_id
        for conversation_id in dict.fromkeys((*history_conversation_ids, active_conversation_id))
        if conversation_id
    )
    root_sources = [
        (conversation_id, transcript_path)
        for conversation_id in root_conversation_ids
        if (
            transcript_path := find_agy_transcript(
                conversation_id, agy_dir=agy_dir, member_stem=member_stem
            )
        )
        is not None
    ]
    sub_sources = [
        (subagent_id, subagent_transcript)
        for subagent_id in discover_agy_descendant_ids(
            root_conversation_ids,
            agy_dir=agy_dir,
            pricing_overrides=pricing_overrides,
            pricing_sig=pricing_sig,
        )
        if (
            subagent_transcript := find_agy_transcript(
                subagent_id, agy_dir=agy_dir, member_stem=member_stem
            )
        )
        is not None
    ]
    if not root_sources and not sub_sources and acp_cost_usd is None:
        return None

    role = infer_role_name(agent, role_lookup)
    scope_files = tuple(sorted(agy_dir.glob(f"{member_stem}.scope-*.id")))
    cache_key = (
        "agy",
        entry,
        stat_sig(entry),
        stat_sig(history_file),
        tuple((scope_file, stat_sig(scope_file)) for scope_file in scope_files),
        stat_sig(cost_file),
        tuple(
            (conversation_id, stat_sig(transcript_path))
            for conversation_id, transcript_path in root_sources
        ),
        tuple(
            (session_id, stat_sig(transcript_path)) for session_id, transcript_path in sub_sources
        ),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    built = build_agy_member_usage(
        workgroup=workgroup,
        agent=agent,
        role=role,
        active_conversation_id=active_conversation_id,
        root_sources=root_sources,
        sub_sources=sub_sources,
        acp_cost_usd=acp_cost_usd,
        pricing_overrides=pricing_overrides,
        pricing_sig=pricing_sig,
    )
    kept = built if (built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0) else None
    store_cached_member(cache_key, kept)
    return kept


def latest_agy_prompt_tokens(agy_dir: Path, stem: str) -> int:
    """Return the active Antigravity conversation's latest single-call prompt size in tokens, or `0`."""
    id_file = agy_dir / f"{stem}.id"
    if not id_file.is_file():
        return 0
    try:
        conversation_id = id_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return 0
    if (
        not conversation_id
        or (
            transcript_path := find_agy_transcript(
                conversation_id, agy_dir=agy_dir, member_stem=stem
            )
        )
        is None
    ):
        return 0
    snap = update_incremental_jsonl_ledger(
        transcript_path,
        state_key=("agy", ()),
        harness="agy",
        pricing_overrides={},
        apply_record=apply_agy_record,
    )
    return max(0, snap.prompt_trace.latest_prompt_tokens)


def find_agy_transcript(
    conversation_id: str,
    *,
    agy_dir: Path | None = None,
    member_stem: str | None = None,
) -> Path | None:
    """Locate Antigravity's `transcript.jsonl` in workflow-owned `conversations/` or `~/.gemini`."""
    rel_log = Path(".system_generated") / "logs" / "transcript.jsonl"
    owned_match: Path | None = None
    if agy_dir is not None:
        conv_root = agy_dir / "conversations"
        if member_stem is not None:
            owned = conv_root / member_stem / conversation_id / rel_log
            if owned.is_file():
                owned_match = owned.resolve()
        elif conv_root.is_dir():
            for match in conv_root.glob(
                f"*/{conversation_id}/.system_generated/logs/transcript.jsonl"
            ):
                if match.is_file():
                    owned_match = match.resolve()
                    break
    native_root = Path.home() / ".gemini"
    for store in AGY_BRAIN_STORES:
        native_brain = native_root / store / "brain" / conversation_id
        if not can_use_native_agy_brain(conversation_id, native_brain, agy_dir=agy_dir):
            continue
        if owned_match is not None and is_link_or_junction(native_brain):
            continue
        candidate = native_brain / rel_log
        if candidate.is_file():
            if owned_match is None:
                return candidate.resolve()
            with suppress(OSError):
                if candidate.stat().st_size > owned_match.stat().st_size:
                    return candidate.resolve()
    return owned_match


def discover_agy_descendant_ids(
    root_ids: Iterable[str],
    *,
    agy_dir: Path | None = None,
    pricing_overrides: Mapping[str, ModelPricing] | None = None,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> tuple[str, ...]:
    """Return unique descendant subagent conversation UUIDs spawned via `invoke_subagent`."""
    resolved_overrides = pricing_overrides or {}
    state_key = ("agy", pricing_sig)
    seen: set[str] = {cid.lower() for cid in root_ids if cid}
    descendants: list[str] = []
    frontier = [cid for cid in root_ids if cid]
    while frontier:
        current = frontier.pop(0)
        tp = find_agy_transcript(current, agy_dir=agy_dir)
        if tp is None:
            continue
        snap = update_incremental_jsonl_ledger(
            tp,
            state_key=state_key,
            harness="agy",
            pricing_overrides=resolved_overrides,
            apply_record=apply_agy_record,
        )
        for child in snap.subagent_ids:
            norm = child.lower()
            if norm not in seen:
                seen.add(norm)
                descendants.append(norm)
                frontier.append(norm)
    return tuple(descendants)


def build_agy_member_usage(
    *,
    workgroup: str,
    agent: str,
    role: str,
    active_conversation_id: str = "",
    root_sources: list[tuple[str, Path]],
    sub_sources: list[tuple[str, Path]],
    acp_cost_usd: float | None,
    pricing_overrides: Mapping[str, ModelPricing],
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage:
    """Aggregate deduplicated `PLANNER_RESPONSE` steps across root and descendant transcripts."""
    acc = MemberAccumulator(workgroup, agent, role, "agy")
    active_norm = active_conversation_id.strip().lower()
    active_prompt_trace: PromptTokenTrace | None = None
    state_key = ("agy", pricing_sig)
    seen_root_cids: set[str] = set()
    for cid, tp in root_sources:
        norm_cid = cid.lower()
        if norm_cid in seen_root_cids:
            continue
        seen_root_cids.add(norm_cid)
        snap = update_incremental_jsonl_ledger(
            tp,
            state_key=state_key,
            harness="agy",
            pricing_overrides=pricing_overrides,
            apply_record=apply_agy_record,
        )
        acc.merge_model_usage(snap.by_model, snap.model_order)
        if active_norm and norm_cid == active_norm:
            active_prompt_trace = replace(
                snap.prompt_trace,
                conversation_key=f"agy:{active_norm}",
            )
    seen_sub_cids: set[str] = set()
    for sub_id, sub_tp in sub_sources:
        norm_sub = sub_id.lower()
        if norm_sub in seen_sub_cids:
            continue
        seen_sub_cids.add(norm_sub)
        snap = update_incremental_jsonl_ledger(
            sub_tp,
            state_key=state_key,
            harness="agy",
            pricing_overrides=pricing_overrides,
            apply_record=apply_agy_record,
        )
        acc.merge_model_usage(snap.by_model, snap.model_order)

    built = acc.build(active_prompt_trace=active_prompt_trace)
    if (
        acp_cost_usd is not None
        and not built.usage.fully_priced
        and acp_cost_usd > built.usage.cost_usd
    ):
        built = replace(
            built,
            usage=replace(
                built.usage,
                cost_usd=acp_cost_usd,
                priced_tokens=built.usage.total_tokens,
                unpriced_tokens=0,
            ),
        )
    return built


def read_agy_member_ids(entry: Path) -> tuple[str, list[str]]:
    """Read `(active_conv_id, history_and_stashed_conv_ids)` for an Antigravity member."""
    try:
        conv_id = entry.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        conv_id = ""
    history_file = entry.with_suffix(".history-ids")
    try:
        history_cids = [
            line.strip()
            for line in history_file.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
    except OSError:
        history_cids = []
    for scope_file in sorted(entry.parent.glob(f"{entry.stem}.scope-*.id")):
        with suppress(OSError):
            stashed_cid = scope_file.read_text(encoding="utf-8", errors="replace").strip()
            if stashed_cid and stashed_cid not in history_cids:
                history_cids.append(stashed_cid)
    return (conv_id, history_cids)


def read_acp_usd_cost(cost_file: Path) -> float | None:
    """Read a positive USD cost amount from an Antigravity `.cost.json` file if present."""
    if not cost_file.is_file():
        return None
    try:
        cost_data = json.loads(cost_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        isinstance(cost_data, dict)
        and str(cost_data.get("currency") or "").upper() == "USD"
        and isinstance(cost_data.get("amount"), (int, float))
        and cost_data["amount"] > 0
    ):
        return float(cost_data["amount"])
    return None


def build_agy_dir_signature(agy_dir: Path) -> tuple[object, ...]:
    """Build a `(path, mtime_ns, size)` signature across `agy` member files and brain transcripts."""
    entries: list[tuple[str, tuple[int, int] | None, tuple[object, ...] | None]] = []
    root_cids: list[str] = []
    try:
        children = sorted(agy_dir.iterdir())
    except OSError:
        return ()
    for child in children:
        if not child.is_file():
            continue
        suffix = child.suffix
        if suffix not in (".id", ".history-ids", ".json"):
            continue
        child_sig = stat_sig(child)
        tp_sig: tuple[object, ...] | None = None
        parsed_member = decode_member_entry(child.name)
        canonical_stem = (
            encode_member_stem(parsed_member[0], parsed_member[1])
            if parsed_member is not None
            else child.stem
        )
        if suffix == ".id":
            try:
                cid = child.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                cid = ""
            if cid:
                root_cids.append(cid)
                if (
                    tp := find_agy_transcript(cid, agy_dir=agy_dir, member_stem=canonical_stem)
                ) is not None:
                    tp_sig = stat_sig(tp)
        elif suffix == ".history-ids":
            hist_sigs: list[tuple[str, tuple[int, int] | None]] = []
            try:
                lines = child.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                lines = []
            for raw_cid in lines:
                cid = raw_cid.strip()
                if cid:
                    root_cids.append(cid)
                    tp = find_agy_transcript(cid, agy_dir=agy_dir, member_stem=canonical_stem)
                    hist_sigs.append((cid, stat_sig(tp) if tp is not None else None))
            tp_sig = tuple(hist_sigs)
        entries.append((child.name, child_sig, tp_sig))
    for sub_id in discover_agy_descendant_ids(root_cids, agy_dir=agy_dir):
        sub_tp = find_agy_transcript(sub_id, agy_dir=agy_dir)
        entries.append(
            (f"subagent:{sub_id}", None, stat_sig(sub_tp) if sub_tp is not None else None)
        )
    return tuple(entries)


def apply_agy_record(ledger: IncrementalFileLedger, parsed: dict[str, object]) -> None:
    """Fold one Antigravity JSONL row into `ledger` in O(1)."""
    rec_type = parsed.get("type")
    if rec_type == "PLANNER_RESPONSE":
        step_key = (
            parsed.get("step_index", ledger.line_index),
            parsed.get("created_at", ledger.line_index),
        )
        model_str = str(parsed["model"]) if isinstance(parsed.get("model"), str) else None
        input_tokens = int_field(parsed, "input_tokens")
        cache_read = int_field(parsed, "cache_read_tokens")
        cache_write = int_field(parsed, "cache_write_tokens")
        ledger.upsert_call(
            step_key,
            model_str,
            input_tokens=input_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            output_tokens=int_field(parsed, "output_tokens"),
            prompt_tokens=input_tokens + cache_read + cache_write,
        )
        return
    if rec_type == "CHECKPOINT":
        checkpoint_key = (
            "checkpoint",
            parsed.get("step_index", ledger.line_index),
            parsed.get("created_at", ledger.line_index),
        )
        model_str = (
            str(parsed["model"])
            if isinstance(parsed.get("model"), str)
            else ledger.current_model
        )
        input_tokens = int_field(parsed, "input_tokens")
        cache_read = int_field(parsed, "cache_read_tokens")
        cache_write = int_field(parsed, "cache_write_tokens")
        output_tokens = int_field(parsed, "output_tokens")
        if input_tokens + cache_read + cache_write + output_tokens > 0:
            ledger.upsert_call(
                checkpoint_key,
                model_str,
                input_tokens=input_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                output_tokens=output_tokens,
                prompt_tokens=0,
                track_root_model=False,
            )
        ledger.prompt_tracker.record_compaction(checkpoint_key)
        return
    if (
        rec_type == "GENERIC"
        and isinstance(content := parsed.get("content"), str)
        and "Created the following subagent:" in content
    ):
        ids = AGY_SUBAGENT_CREATED_RE.findall(content)
        if ids:
            ledger.add_subagent_ids(ids)
