# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pi Coding Agent transcript token-usage and active prompt-token readers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from forersi.agent_runtimes.pricing import ModelPricing, int_field
from forersi.agent_runtimes.usage_store import (
    IncrementalFileLedger,
    MemberAccumulator,
    MemberUsage,
    PromptTokenTrace,
    decode_member_entry,
    infer_role_name,
    lookup_cached_member,
    stat_sig,
    store_cached_member,
    update_incremental_jsonl_ledger,
)

__all__ = [
    "collect_pi_members",
    "collect_single_pi_member",
    "latest_pi_prompt_tokens",
    "resolve_active_pi_transcript",
    "resolve_pi_transcripts",
]


def collect_pi_members(
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan `runtime/harnesses/pi/member-*` directories across archived and active `.jsonl` files."""
    pi_dir = harnesses_root / "pi"
    if not pi_dir.is_dir():
        return []
    results: list[MemberUsage] = []
    for entry in sorted(pi_dir.iterdir()):
        if not entry.is_dir():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is None or parsed[2] is not None:
            continue
        workgroup, agent, _ = parsed
        member = collect_single_pi_member(
            entry,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
        )
        if member is not None:
            results.append(member)
    return results


def collect_single_pi_member(
    entry: Path,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage | None:
    """Scan one Pi member directory (`archive-*.jsonl` + `session.jsonl`) incrementally."""
    if not entry.is_dir():
        return None
    role = infer_role_name(agent, role_lookup)
    transcripts = resolve_pi_transcripts(entry)
    if not transcripts:
        return None
    cache_key = (
        "pi",
        entry,
        tuple((tp, stat_sig(tp)) for tp in transcripts),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    active_transcript = resolve_active_pi_transcript(entry)
    active_resolved = active_transcript.resolve() if active_transcript is not None else None
    active_prompt_trace: PromptTokenTrace | None = None
    acc = MemberAccumulator(workgroup, agent, role, "pi")
    state_key = ("pi", pricing_sig)
    for transcript in transcripts:
        snap = update_incremental_jsonl_ledger(
            transcript,
            state_key=state_key,
            harness="pi",
            pricing_overrides=pricing_overrides,
            apply_record=apply_pi_record,
        )
        acc.merge_model_usage(snap.by_model, snap.model_order)
        if active_resolved is not None and transcript.resolve() == active_resolved:
            active_prompt_trace = snap.prompt_trace

    built = acc.build(active_prompt_trace=active_prompt_trace)
    kept = built if (built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0) else None
    store_cached_member(cache_key, kept)
    return kept


def latest_pi_prompt_tokens(member_dir: Path) -> int:
    """Return the active Pi conversation's latest single-call prompt size in tokens, or `0`."""
    transcript = resolve_active_pi_transcript(member_dir)
    if transcript is None:
        return 0
    snap = update_incremental_jsonl_ledger(
        transcript,
        state_key=("pi", ()),
        harness="pi",
        pricing_overrides={},
        apply_record=apply_pi_record,
    )
    return max(0, snap.prompt_trace.latest_prompt_tokens)


def resolve_active_pi_transcript(member_dir: Path) -> Path | None:
    """Return the currently bound Pi `session.jsonl`, ignoring `archive-*.jsonl` rotations."""
    if not member_dir.is_dir():
        return None
    session_file = member_dir / "session.jsonl"
    return session_file if session_file.is_file() else None


def resolve_pi_transcripts(member_dir: Path) -> tuple[Path, ...]:
    """Locate all archived and active `.jsonl` transcripts for a Pi member."""
    if not member_dir.is_dir():
        return ()
    return tuple(p for p in sorted(member_dir.glob("*.jsonl")) if p.is_file())


def apply_pi_record(ledger: IncrementalFileLedger, parsed: dict[str, object]) -> None:
    """Fold one Pi JSONL entry into `ledger` in O(1)."""
    if parsed.get("type") == "session" and isinstance(session_id := parsed.get("id"), str):
        clean_session_id = session_id.strip()
        if clean_session_id:
            ledger.conversation_key = f"pi:{clean_session_id}"
        return
    if parsed.get("type") == "compaction":
        raw_id = parsed.get("id")
        ledger.prompt_tracker.record_compaction(
            f"compact:{raw_id}" if isinstance(raw_id, str) and raw_id else None
        )
        return
    msg = parsed.get("message")
    if (
        not isinstance(msg, dict)
        or msg.get("role") != "assistant"
        or not isinstance(usage := msg.get("usage"), dict)
    ):
        return
    entry_id = str(parsed.get("id") or f"line-{ledger.line_index}")
    cost_obj = usage.get("cost")
    raw_cost = (
        float(cost_obj["total"])
        if isinstance(cost_obj, dict) and isinstance(cost_obj.get("total"), (int, float))
        else None
    )
    model_id, provider = msg.get("model"), msg.get("provider")
    model_str = (
        f"{provider}/{model_id}"
        if isinstance(provider, str)
        and provider
        and isinstance(model_id, str)
        and model_id
        and "/" not in model_id
        else (str(model_id) if isinstance(model_id, str) else None)
    )
    input_tokens = int_field(usage, "input")
    cache_read = int_field(usage, "cacheRead")
    cache_write = int_field(usage, "cacheWrite")
    ledger.upsert_call(
        entry_id,
        model_str,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=int_field(usage, "output"),
        provider_cost_usd=raw_cost,
        prompt_tokens=input_tokens + cache_read + cache_write,
    )
