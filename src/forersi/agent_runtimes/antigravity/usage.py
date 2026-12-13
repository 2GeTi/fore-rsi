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
    MemberAccumulator,
    MemberUsage,
    decode_member_entry,
    encode_member_stem,
    infer_role_name,
    iter_jsonl_dicts,
    lookup_cached_member,
    stat_sig,
    store_cached_member,
)

__all__ = [
    "AGY_SESSION_USAGE_CACHE",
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

    conv_id, history_cids = read_agy_member_ids(entry)
    if not conv_id and not history_cids:
        return None

    acp_cost_usd = read_acp_usd_cost(cost_file)
    root_cids = tuple(cid for cid in dict.fromkeys((*history_cids, conv_id)) if cid)
    root_sources = [
        (cid, tp)
        for cid in root_cids
        if (tp := find_agy_transcript(cid, agy_dir=agy_dir, member_stem=member_stem)) is not None
    ]
    sub_sources = [
        (sub_id, sub_tp)
        for sub_id in discover_agy_descendant_ids(root_cids, agy_dir=agy_dir)
        if (sub_tp := find_agy_transcript(sub_id, agy_dir=agy_dir, member_stem=member_stem))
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
        tuple((sf, stat_sig(sf)) for sf in scope_files),
        stat_sig(cost_file),
        tuple((cid, stat_sig(tp)) for cid, tp in root_sources),
        tuple((sid, stat_sig(tp)) for sid, tp in sub_sources),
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
        root_sources=root_sources,
        sub_sources=sub_sources,
        acp_cost_usd=acp_cost_usd,
        pricing_overrides=pricing_overrides,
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
        conv_id = id_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return 0
    if (
        not conv_id
        or (tp := find_agy_transcript(conv_id, agy_dir=agy_dir, member_stem=stem)) is None
    ):
        return 0
    latest = 0
    for record in iter_jsonl_dicts(tp, slim_agy_record):
        if record.get("type") == "PLANNER_RESPONSE":
            latest = (
                int_field(record, "input_tokens")
                + int_field(record, "cache_read_tokens")
                + int_field(record, "cache_write_tokens")
            )
    return max(0, latest)


def find_agy_transcript(
    conversation_id: str,
    *,
    agy_dir: Path | None = None,
    member_stem: str | None = None,
) -> Path | None:
    """Locate Antigravity's `transcript.jsonl` in workflow-owned `conversations/` or `~/.gemini`."""
    rel_log = Path(".system_generated") / "logs" / "transcript.jsonl"
    if agy_dir is not None:
        conv_root = agy_dir / "conversations"
        if member_stem is not None:
            owned = conv_root / member_stem / conversation_id / rel_log
            if owned.is_file():
                return owned.resolve()
        elif conv_root.is_dir():
            for match in conv_root.glob(
                f"*/{conversation_id}/.system_generated/logs/transcript.jsonl"
            ):
                if match.is_file():
                    return match.resolve()
    native_root = Path.home() / ".gemini"
    for store in ("antigravity-cli", "antigravity"):
        candidate = native_root / store / "brain" / conversation_id / rel_log
        if candidate.is_file():
            return candidate.resolve()
    return None


def discover_agy_descendant_ids(
    root_ids: Iterable[str],
    *,
    agy_dir: Path | None = None,
) -> tuple[str, ...]:
    """Return unique descendant subagent conversation UUIDs spawned via `invoke_subagent`."""
    seen: set[str] = {cid.lower() for cid in root_ids if cid}
    descendants: list[str] = []
    frontier = [cid for cid in root_ids if cid]
    while frontier:
        current = frontier.pop(0)
        tp = find_agy_transcript(current, agy_dir=agy_dir)
        if tp is None:
            continue
        for record in iter_jsonl_dicts(tp, slim_agy_record):
            raw_children = record.get("subagent_ids")
            if not isinstance(raw_children, list):
                continue
            for child in raw_children:
                if not isinstance(child, str):
                    continue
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
    root_sources: list[tuple[str, Path]],
    sub_sources: list[tuple[str, Path]],
    acp_cost_usd: float | None,
    pricing_overrides: Mapping[str, ModelPricing],
) -> MemberUsage:
    """Aggregate deduplicated `PLANNER_RESPONSE` steps across root and descendant transcripts."""
    acc = MemberAccumulator(workgroup, agent, role, "agy")
    if root_sources or sub_sources:
        steps: dict[tuple[object, ...], dict[str, object]] = {}
        for cid, tp in root_sources:
            norm_cid = cid.lower()
            for idx, record in enumerate(iter_jsonl_dicts(tp, slim_agy_record)):
                if record.get("type") != "PLANNER_RESPONSE":
                    continue
                steps[
                    (
                        "member",
                        norm_cid,
                        record.get("step_index", idx),
                        record.get("created_at", idx),
                    )
                ] = record
        for sub_id, sub_tp in sub_sources:
            for idx, record in enumerate(iter_jsonl_dicts(sub_tp, slim_agy_record)):
                if record.get("type") != "PLANNER_RESPONSE":
                    continue
                steps[
                    (
                        "subagent",
                        sub_id,
                        record.get("step_index", idx),
                        record.get("created_at", idx),
                    )
                ] = record
        for record in steps.values():
            model_str = str(record["model"]) if isinstance(record.get("model"), str) else None
            acc.add_call(
                model_str,
                input_tokens=int_field(record, "input_tokens"),
                cache_read_tokens=int_field(record, "cache_read_tokens"),
                cache_write_tokens=int_field(record, "cache_write_tokens"),
                output_tokens=int_field(record, "output_tokens"),
                pricing_overrides=pricing_overrides,
            )
    built = acc.build()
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


def slim_agy_record(parsed: dict[str, object]) -> dict[str, object] | None:
    """Retain only `PLANNER_RESPONSE` token fields and `invoke_subagent` child IDs from Agy JSONL."""
    rec_type = parsed.get("type")
    if rec_type == "PLANNER_RESPONSE":
        slim: dict[str, object] = {"type": "PLANNER_RESPONSE"}
        for key in (
            "step_index",
            "created_at",
            "model",
            "input_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "output_tokens",
        ):
            if key in parsed:
                slim[key] = parsed[key]
        return slim
    if (
        rec_type == "GENERIC"
        and isinstance(content := parsed.get("content"), str)
        and "Created the following subagent:" in content
    ):
        ids = AGY_SUBAGENT_CREATED_RE.findall(content)
        if ids:
            return {"type": "GENERIC", "subagent_ids": ids}
    return None
