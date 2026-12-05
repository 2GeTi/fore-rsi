# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Antigravity (`agy`) brain transcript discovery, descendant tracking, and token-usage readers."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path

from fore_rsi.agent_runtimes.pricing import ModelPricing, int_field
from fore_rsi.agent_runtimes.usage_store import (
    AGENT_NUMBER_SUFFIX_RE,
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
    workgroup_rank,
)

__all__ = [
    "AGY_SEED_CACHE",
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
AGY_SEED_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[frozenset[tuple[object, object]], frozenset[tuple[str, object, object]], bool],
] = OrderedDict()


def collect_agy_members(
    session_dir: Path,
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    role_sig: tuple[tuple[str, str], ...] = (),
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan Antigravity `PLANNER_RESPONSE` entries across archived and active member conversations."""
    del session_dir
    agy_dir = harnesses_root / "agy"
    if not agy_dir.is_dir():
        return []

    agy_sig = build_agy_dir_signature(agy_dir)
    agy_cache_key = (agy_dir, agy_sig, role_sig, pricing_sig)
    with JSONL_CACHE_LOCK:
        if (cached_agy := AGY_SESSION_USAGE_CACHE.get(agy_cache_key)) is not None:
            AGY_SESSION_USAGE_CACHE.move_to_end(agy_cache_key)
            return list(cached_agy)

    seed_root_steps, seed_sub_steps, _ = collect_agy_seed_steps(agy_dir)

    discovered: dict[tuple[str, str], Path] = {}
    for entry in agy_dir.iterdir():
        if not entry.is_file():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is None or parsed[2] not in ("id", "history-ids"):
            continue
        workgroup, agent, _ = parsed
        stem = encode_member_stem(workgroup, agent)
        discovered.setdefault((workgroup, agent), agy_dir / f"{stem}.id")
    member_entries = [
        (workgroup_rank(wg), wg, ag, id_path)
        for (wg, ag), id_path in discovered.items()
    ]
    member_entries.sort(key=lambda item: (item[0], item[1], item[2]))

    claimed_steps: set[tuple[object, ...]] = set()
    claimed_seed_roles: set[str] = set()
    results: list[MemberUsage] = []
    for wg_rank, workgroup, agent, entry in member_entries:
        conv_id, history_cids, seed_conv_id = read_agy_member_ids(entry)
        if not conv_id and not history_cids:
            continue

        role = infer_role_name(agent, role_lookup)
        is_seed_origin = (bool(seed_conv_id) or wg_rank <= 4) and role not in claimed_seed_roles
        if is_seed_origin:
            claimed_seed_roles.add(role)

        acp_cost_usd = read_acp_usd_cost(entry.with_suffix(".cost.json"))
        root_cids = tuple(
            cid for cid in dict.fromkeys((seed_conv_id, *history_cids, conv_id)) if cid
        )
        root_sources = [
            (cid, tp) for cid in root_cids if (tp := find_agy_transcript(cid)) is not None
        ]
        sub_sources = [
            (sub_id, sub_tp)
            for sub_id in discover_agy_descendant_ids(root_cids)
            if (sub_tp := find_agy_transcript(sub_id)) is not None
        ]
        if not root_sources and not sub_sources and acp_cost_usd is None:
            continue

        built = build_agy_member_usage(
            workgroup=workgroup,
            agent=agent,
            role=role,
            seed_conv_id=seed_conv_id,
            is_seed_origin=is_seed_origin,
            root_sources=root_sources,
            sub_sources=sub_sources,
            seed_root_steps=seed_root_steps,
            seed_sub_steps=seed_sub_steps,
            claimed_steps=claimed_steps,
            acp_cost_usd=acp_cost_usd,
            pricing_overrides=pricing_overrides,
        )
        if built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0:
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
    seed_file = entry.with_suffix(".seed-id")
    cost_file = entry.with_suffix(".cost.json")

    conv_id, history_cids, seed_conv_id = read_agy_member_ids(entry)
    if not conv_id and not history_cids:
        return None

    seed_root_steps, seed_sub_steps, has_explicit_seed_id = collect_agy_seed_steps(agy_dir)
    suffix_match = AGENT_NUMBER_SUFFIX_RE.search(agent)
    is_primary_member = suffix_match is None or int(suffix_match[1]) == 1
    is_seed_origin = bool(seed_conv_id) or (
        not has_explicit_seed_id and workgroup_rank(workgroup) <= 4 and is_primary_member
    )

    acp_cost_usd = read_acp_usd_cost(cost_file)
    root_cids = tuple(
        cid for cid in dict.fromkeys((seed_conv_id, *history_cids, conv_id)) if cid
    )
    root_sources = [
        (cid, tp) for cid in root_cids if (tp := find_agy_transcript(cid)) is not None
    ]
    sub_sources = [
        (sub_id, sub_tp)
        for sub_id in discover_agy_descendant_ids(root_cids)
        if (sub_tp := find_agy_transcript(sub_id)) is not None
    ]
    if not root_sources and not sub_sources and acp_cost_usd is None:
        return None

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "agy",
        entry,
        stat_sig(entry),
        stat_sig(history_file),
        stat_sig(seed_file),
        stat_sig(cost_file),
        tuple((cid, stat_sig(tp)) for cid, tp in root_sources),
        tuple((sid, stat_sig(tp)) for sid, tp in sub_sources),
        is_seed_origin,
        len(seed_root_steps),
        len(seed_sub_steps),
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
        seed_conv_id=seed_conv_id,
        is_seed_origin=is_seed_origin,
        root_sources=root_sources,
        sub_sources=sub_sources,
        seed_root_steps=seed_root_steps,
        seed_sub_steps=seed_sub_steps,
        claimed_steps=None,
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
    if not conv_id or (tp := find_agy_transcript(conv_id)) is None:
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


def find_agy_transcript(conversation_id: str) -> Path | None:
    """Locate Antigravity's `transcript.jsonl` for `conversation_id` across CLI and IDE stores."""
    native_root = Path.home() / ".gemini"
    for store in ("antigravity-cli", "antigravity"):
        candidate = (
            native_root
            / store
            / "brain"
            / conversation_id
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        if candidate.is_file():
            return candidate
    return None


def discover_agy_descendant_ids(root_ids: Iterable[str]) -> tuple[str, ...]:
    """Return unique descendant subagent conversation UUIDs spawned via `invoke_subagent`."""
    seen: set[str] = {cid.lower() for cid in root_ids if cid}
    descendants: list[str] = []
    frontier = [cid for cid in root_ids if cid]
    while frontier:
        current = frontier.pop(0)
        tp = find_agy_transcript(current)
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
    seed_conv_id: str,
    is_seed_origin: bool,
    root_sources: list[tuple[str, Path]],
    sub_sources: list[tuple[str, Path]],
    seed_root_steps: frozenset[tuple[object, object]],
    seed_sub_steps: frozenset[tuple[str, object, object]],
    claimed_steps: set[tuple[object, ...]] | None,
    acp_cost_usd: float | None,
    pricing_overrides: Mapping[str, ModelPricing],
) -> MemberUsage:
    """Aggregate deduplicated `PLANNER_RESPONSE` steps across root and descendant transcripts."""
    acc = MemberAccumulator(workgroup, agent, role, "agy")
    if root_sources or sub_sources:
        steps: dict[tuple[object, ...], dict[str, object]] = {}
        for cid, tp in root_sources:
            norm_cid = cid.lower()
            is_seed_file = bool(seed_conv_id) and norm_cid == seed_conv_id.lower()
            for idx, record in enumerate(iter_jsonl_dicts(tp, slim_agy_record)):
                if record.get("type") != "PLANNER_RESPONSE":
                    continue
                pair = (record.get("step_index", idx), record.get("created_at", idx))
                in_seed = is_seed_file or pair in seed_root_steps
                if not is_seed_origin and in_seed:
                    continue
                step_key: tuple[object, ...] = (
                    ("seed", role, pair[0], pair[1])
                    if in_seed
                    else ("member", norm_cid, pair[0], pair[1])
                )
                if claimed_steps is not None and step_key in claimed_steps:
                    continue
                steps[step_key] = record
        for sub_id, sub_tp in sub_sources:
            for idx, record in enumerate(iter_jsonl_dicts(sub_tp, slim_agy_record)):
                if record.get("type") != "PLANNER_RESPONSE":
                    continue
                step_idx = record.get("step_index", idx)
                created_at = record.get("created_at", idx)
                if not is_seed_origin and (sub_id, step_idx, created_at) in seed_sub_steps:
                    continue
                sub_key: tuple[object, ...] = ("subagent", sub_id, step_idx, created_at)
                if claimed_steps is not None and sub_key in claimed_steps:
                    continue
                steps[sub_key] = record
        if claimed_steps is not None:
            claimed_steps.update(steps.keys())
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


def read_agy_member_ids(entry: Path) -> tuple[str, list[str], str]:
    """Read `(active_conv_id, history_conv_ids, seed_conv_id)` for an Antigravity member."""
    conv_id = (
        entry.read_text(encoding="utf-8", errors="replace").strip()
        if entry.is_file()
        else ""
    )
    history_file = entry.with_suffix(".history-ids")
    history_cids = (
        [
            line.strip()
            for line in history_file.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        if history_file.is_file()
        else []
    )
    seed_file = entry.with_suffix(".seed-id")
    seed_conv_id = (
        seed_file.read_text(encoding="utf-8", errors="replace").strip()
        if seed_file.is_file()
        else ""
    )
    return (conv_id, history_cids, seed_conv_id)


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
        if suffix not in (".id", ".seed-id", ".history-ids", ".json"):
            continue
        child_sig = stat_sig(child)
        tp_sig: tuple[object, ...] | None = None
        if suffix in (".id", ".seed-id"):
            try:
                cid = child.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                cid = ""
            if cid:
                root_cids.append(cid)
                if (tp := find_agy_transcript(cid)) is not None:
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
                    tp = find_agy_transcript(cid)
                    hist_sigs.append((cid, stat_sig(tp) if tp is not None else None))
            tp_sig = tuple(hist_sigs)
        entries.append((child.name, child_sig, tp_sig))
    for sub_id in discover_agy_descendant_ids(root_cids):
        sub_tp = find_agy_transcript(sub_id)
        entries.append((f"subagent:{sub_id}", None, stat_sig(sub_tp) if sub_tp is not None else None))
    return tuple(entries)


def collect_agy_seed_steps(
    agy_dir: Path,
) -> tuple[frozenset[tuple[object, object]], frozenset[tuple[str, object, object]], bool]:
    """Collect cached Antigravity fork-seed steps keyed only by `snapshot-*.id` and `.seed-id` stats."""
    snaps = tuple(sorted(agy_dir.glob("snapshot-*.id")))
    seed_markers = tuple(sorted(agy_dir.glob("member-*.seed-id")))
    if not snaps and not seed_markers:
        return (frozenset(), frozenset(), False)

    snap_entries: list[tuple[Path, tuple[int, int] | None, str, tuple[int, int] | None]] = []
    snap_cids: list[str] = []
    for snap in snaps:
        try:
            cid = snap.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            cid = ""
        tp = find_agy_transcript(cid) if cid else None
        snap_entries.append((snap, stat_sig(snap), cid, stat_sig(tp) if tp is not None else None))
        if cid:
            snap_cids.append(cid)
    sub_entries = tuple(
        (sub_id, stat_sig(sub_tp) if (sub_tp := find_agy_transcript(sub_id)) is not None else None)
        for sub_id in discover_agy_descendant_ids(snap_cids)
    )
    cache_key = (agy_dir, tuple(snap_entries), sub_entries, bool(seed_markers))
    with JSONL_CACHE_LOCK:
        if (cached := AGY_SEED_CACHE.get(cache_key)) is not None:
            AGY_SEED_CACHE.move_to_end(cache_key)
            return cached

    seed_root_steps: set[tuple[object, object]] = set()
    seed_sub_steps: set[tuple[str, object, object]] = set()
    for _, _, cid, _ in snap_entries:
        if not cid:
            continue
        if (tp := find_agy_transcript(cid)) is not None:
            for record in iter_jsonl_dicts(tp, slim_agy_record):
                if record.get("type") == "PLANNER_RESPONSE":
                    seed_root_steps.add((record.get("step_index"), record.get("created_at")))
        for sub_id in discover_agy_descendant_ids((cid,)):
            if (sub_tp := find_agy_transcript(sub_id)) is not None:
                for record in iter_jsonl_dicts(sub_tp, slim_agy_record):
                    if record.get("type") == "PLANNER_RESPONSE":
                        seed_sub_steps.add(
                            (sub_id, record.get("step_index"), record.get("created_at"))
                        )
    result = (frozenset(seed_root_steps), frozenset(seed_sub_steps), bool(seed_markers))
    with JSONL_CACHE_LOCK:
        AGY_SEED_CACHE[cache_key] = result
        AGY_SEED_CACHE.move_to_end(cache_key)
        while len(AGY_SEED_CACHE) > 256:
            AGY_SEED_CACHE.popitem(last=False)
    return result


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
        and (subagent_ids := [cid.lower() for cid in AGY_SUBAGENT_CREATED_RE.findall(content)])
    ):
        return {"type": "GENERIC", "subagent_ids": subagent_ids}
    return None
