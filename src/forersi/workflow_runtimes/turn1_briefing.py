# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Unified Turn-1 briefing models, anti-patch-recipe validation, and clean conversation rotation.

Replaces legacy `<= 3.5 KB` truncation cards with a single typed Turn-1 briefing owner across both
routine context-degradation rotations (`kind="boundary" | "overflow"`, `falsified_dead_ends=()`)
and mid-turn directional `kick_and_respawn` recoveries (`kind="kick"`, `16-24 KB` four-section
de-poisoned briefing).

Briefing lifecycle:
    routine boundary / overflow (`rotate_agent_conversation` / `try_recover_context_overflow`)
    OR directional kick (`BaseAgent.kick_and_respawn(KickDirective)`)
        --> archive native transcript & clear watermarks (`reset_conversation` / `kick_and_archive`)
        --> `write_pending_turn1_briefing(..., kind="boundary"|"overflow"|"kick")`
            (persists `<runtime>/briefings/<stem>.pending.json` & appends `rotations.jsonl`)
        --> Next `BaseAgent.send_message(..., mode="queue")` on fresh Turn 1
            --> `consume_pending_turn1_briefing(agent)` renders the Turn-1 briefing (`<= 24 KB`),
                snapshots `<stem>.md` (and `<stem>-kick-<seq>.md` on kick), keeping `.pending.json`
        --> `BaseAgent.wait_for_settle()`
            +-- settles cleanly & `last_prompt_accepted` --> `clear_pending_turn1_briefing(...)`
            +-- transient fault / quota failover         --> `.pending.json` transfers intact
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from forersi.agent_runtimes.usage_store import COMPACTION_DROP_RATIO, COMPACTION_PEAK_FLOOR_TOKENS
from forersi.utils.paths import replace_path, write_private_text

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

MAX_TURN1_BRIEFING_BYTES = 24_576
BRIEFINGS_DIR_NAME = "briefings"
ROTATION_CALL_COUNT_LIMIT = 200
ROTATION_PROMPT_BUDGET_RATIO = 0.85
UNCOMPACTED_ROTATION_RATIO = 1.15
SAFE_BRIEFING_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
FENCED_CODE_BLOCK_RE = re.compile(r"```")

type HandoffSection = tuple[str, tuple[str, ...]]
type BriefingKind = Literal["boundary", "overflow", "kick"]
type AttributionCategory = Literal[
    "task_intent_ambiguity",
    "cross_role_handoff_gap",
    "workflow_contract_defect",
    "stochastic_worker_drift",
]

__all__ = [
    "BRIEFINGS_DIR_NAME",
    "MAX_TURN1_BRIEFING_BYTES",
    "ROTATION_CALL_COUNT_LIMIT",
    "AttributionCategory",
    "BriefingKind",
    "DeadEndAutopsy",
    "HandoffSection",
    "KickDirective",
    "Turn1Briefing",
    "VerifiedFact",
    "build_agent_compaction_note",
    "build_agent_turn1_briefing",
    "clear_pending_turn1_briefing",
    "consume_pending_turn1_briefing",
    "observe_agent_prompt_tokens",
    "read_kick_respawn_counts",
    "read_planned_rotation_counts",
    "render_turn1_briefing_markdown",
    "rotate_agent_conversation",
    "should_rotate_conversation",
    "write_pending_turn1_briefing",
]


def reject_inline_code_fence(value: str, *, field_label: str) -> str:
    """Reject fenced code blocks (` ``` `) so supervisors pass principles rather than patch recipes."""
    cleaned = value.strip()
    if FENCED_CODE_BLOCK_RE.search(cleaned):
        raise ValueError(
            f"`{field_label}` must state general principles or objective falsification facts "
            "without triple-backtick code patch prescriptions."
        )
    return cleaned


class VerifiedFact(BaseModel):
    """One verified primary code-map entry, reusable interface signature, or environment truth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    fact: str

    @field_validator("source", "fact")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        """Require non-empty source and fact text."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("VerifiedFact `source` and `fact` must be non-empty.")
        return cleaned


class DeadEndAutopsy(BaseModel):
    """Objective physical autopsy of one falsified predecessor dead-end without raw poisoned prose."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempted_route: str
    physical_falsification: str
    archived_patch_path: str | None = None

    @field_validator("attempted_route")
    @classmethod
    def validate_route(cls, value: str) -> str:
        """Require non-empty route summary free of fenced patch snippets."""
        cleaned = reject_inline_code_fence(value, field_label="attempted_route")
        if not cleaned:
            raise ValueError("`attempted_route` must be non-empty.")
        return cleaned

    @field_validator("physical_falsification")
    @classmethod
    def validate_falsification(cls, value: str) -> str:
        """Require non-empty physical falsification reason free of fenced patch snippets."""
        cleaned = reject_inline_code_fence(value, field_label="physical_falsification")
        if not cleaned:
            raise ValueError("`physical_falsification` must be non-empty.")
        return cleaned


class Turn1Briefing(BaseModel):
    """Structured Turn-1 briefing supporting clean-boundary rotations and de-poisoned kick respawns."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: BriefingKind = "kick"
    attribution_categories: tuple[AttributionCategory, ...] = ()
    clarified_stage_goal: str = ""
    applicable_principles: tuple[str, ...] = ()
    observed_defect_phenomena: tuple[str, ...] = ()
    verified_code_and_env_facts: tuple[VerifiedFact, ...] = ()
    falsified_dead_ends: tuple[DeadEndAutopsy, ...] = ()
    invariants_and_acceptance: tuple[str, ...] = ()

    @field_validator("clarified_stage_goal")
    @classmethod
    def validate_goal(cls, value: str) -> str:
        """Reject code patch blocks inside `clarified_stage_goal`."""
        return reject_inline_code_fence(value, field_label="clarified_stage_goal")

    @field_validator("applicable_principles")
    @classmethod
    def validate_principles(cls, items: tuple[str, ...]) -> tuple[str, ...]:
        """Reject empty bullets and triple-backtick code recipes in `applicable_principles`."""
        cleaned: list[str] = []
        for entry in items:
            item = reject_inline_code_fence(entry, field_label="applicable_principles")
            if item:
                cleaned.append(item)
        return tuple(cleaned)

    @field_validator("observed_defect_phenomena")
    @classmethod
    def validate_phenomena(cls, items: tuple[str, ...]) -> tuple[str, ...]:
        """Reject empty bullets and triple-backtick code recipes in `observed_defect_phenomena`."""
        cleaned: list[str] = []
        for entry in items:
            item = reject_inline_code_fence(entry, field_label="observed_defect_phenomena")
            if item:
                cleaned.append(item)
        return tuple(cleaned)

    @field_validator("invariants_and_acceptance")
    @classmethod
    def validate_invariants(cls, items: tuple[str, ...]) -> tuple[str, ...]:
        """Normalize non-empty invariant and acceptance bullets."""
        return tuple(cleaned for entry in items if (cleaned := entry.strip()))

    @model_validator(mode="after")
    def validate_kick_requirements(self) -> Turn1Briefing:
        """Require causal attribution and clarified goal on directional `kick` respawns."""
        if self.kind == "kick":
            if not self.attribution_categories:
                raise ValueError(
                    "Directional `kick` Turn1Briefing requires at least one `attribution_categories` entry."
                )
            if not self.clarified_stage_goal:
                raise ValueError(
                    "Directional `kick` Turn1Briefing requires a non-empty `clarified_stage_goal`."
                )
        return self


class KickDirective(BaseModel):
    """Out-of-band mid-turn preemption and de-poisoned respawn specification for `BaseAgent`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reason: str
    sender: str = "workflow"
    briefing: Turn1Briefing = Field(default_factory=Turn1Briefing)
    reset_workspace_path: str | None = None
    archive_patch_path: str | None = None

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        """Require a concise non-empty kick reason."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("KickDirective `reason` must be non-empty.")
        return cleaned


def should_rotate_conversation(
    *,
    compaction_events: int,
    latest_prompt_tokens: int,
    auto_compact_tokens: int,
    call_count: int = 0,
) -> str | None:
    """Return a concise trigger label when physical context degradation or long-horizon step rot warrants rotation."""
    if compaction_events >= 2:
        return f"compactions={compaction_events}"
    if call_count >= ROTATION_CALL_COUNT_LIMIT:
        return f"calls={call_count}"
    if auto_compact_tokens > 0:
        ceiling = max(1, int(auto_compact_tokens * ROTATION_PROMPT_BUDGET_RATIO))
        if compaction_events >= 1 and latest_prompt_tokens >= ceiling:
            return (
                f"compactions={compaction_events},"
                f"prompt_tokens={latest_prompt_tokens}/{auto_compact_tokens}"
            )
        uncompacted_ceiling = max(
            auto_compact_tokens + 1,
            int(auto_compact_tokens * UNCOMPACTED_ROTATION_RATIO),
        )
        if compaction_events == 0 and latest_prompt_tokens >= uncompacted_ceiling:
            return f"prompt_tokens={latest_prompt_tokens}/{auto_compact_tokens}"
    return None


def render_turn1_briefing_markdown(
    headline: str,
    sections: Sequence[tuple[str, Sequence[str]]],
    refs: Sequence[Path],
    *,
    briefing: Turn1Briefing | None = None,
    max_bytes: int = MAX_TURN1_BRIEFING_BYTES,
) -> str:
    """Render a unified four-section Turn-1 briefing or clean-boundary rotation card (`<= max_bytes`)."""
    merged_sections: list[tuple[str, list[str]]] = []
    if briefing is not None and (
        briefing.clarified_stage_goal
        or briefing.applicable_principles
        or briefing.observed_defect_phenomena
        or briefing.attribution_categories
    ):
        sec_a: list[str] = []
        if briefing.attribution_categories:
            sec_a.append("- Upstream attribution: " + ", ".join(briefing.attribution_categories))
        if briefing.clarified_stage_goal:
            sec_a.append(f"- Clarified stage goal & boundary: {briefing.clarified_stage_goal}")
        for principle in briefing.applicable_principles:
            sec_a.append(f"- Principle: {principle}")
        for phenomenon in briefing.observed_defect_phenomena:
            sec_a.append(f"- Observed defect phenomenon: {phenomenon}")
        merged_sections.append(("Clarified Goal, Stage Boundary & Principles", sec_a))

    if briefing is not None and briefing.verified_code_and_env_facts:
        sec_b = [
            f"- `{entry.source}`: {entry.fact}" for entry in briefing.verified_code_and_env_facts
        ]
        merged_sections.append(
            ("Verified Code Map, Reusable Interfaces & Environment Truth", sec_b)
        )

    if briefing is not None and briefing.falsified_dead_ends:
        sec_c: list[str] = []
        for dead in briefing.falsified_dead_ends:
            patch_note = (
                f" (archived diff: `{dead.archived_patch_path}`)"
                if dead.archived_patch_path
                else ""
            )
            sec_c.append(
                f"- Dead-end route: {dead.attempted_route}{patch_note} | "
                f"Falsified because: {dead.physical_falsification}"
            )
        merged_sections.append(("Falsified Predecessor Dead-End Autopsy", sec_c))

    if briefing is not None and briefing.invariants_and_acceptance:
        sec_d = [f"- {entry}" for entry in briefing.invariants_and_acceptance]
        merged_sections.append(("Historical Invariants & Acceptance Contract", sec_d))

    for title, lines in sections:
        clean_title = title.strip()
        rows = [row.rstrip() for row in lines if row and row.strip()]
        if clean_title and rows:
            merged_sections.append((clean_title, rows))

    clean_head = utf8_clip(headline.strip(), max(32, max_bytes // 3))
    prefix = "Session reference files on disk: "
    default_footer = "Re-read raw files directly from the paths given in your step prompt."
    kept_refs = list(refs)
    footer_cap = max(32, min(max_bytes // 4, max_bytes - len(clean_head.encode("utf-8")) - 2))
    footer = prefix + ", ".join(f"`{p}`" for p in kept_refs) if kept_refs else default_footer
    while len(kept_refs) > 1 and len(footer.encode("utf-8")) > footer_cap:
        kept_refs.pop()
        footer = (
            prefix
            + ", ".join(f"`{p}`" for p in kept_refs)
            + f" (+{len(refs) - len(kept_refs)} more)"
        )
    footer = utf8_clip(footer, max(0, footer_cap))

    if not merged_sections:
        return utf8_clip(f"{clean_head}\n{footer}", max_bytes)

    avail = max(0, max_bytes - len(clean_head.encode("utf-8")) - len(footer.encode("utf-8")) - 4)
    active: list[tuple[str, list[str], str]] = []
    for raw_title, rows in merged_sections:
        title = utf8_clip(raw_title, 120)
        header_cost = 6 + len(title.encode("utf-8"))
        if header_cost + 16 > avail:
            break
        avail -= header_cost
        active.append((title, rows, "\n".join(rows)))

    if not active:
        return utf8_clip(f"{clean_head}\n{footer}", max_bytes)

    sizes = [len(body.encode("utf-8")) for _, _, body in active]
    caps = [0] * len(active)
    for pos, idx in enumerate(sorted(range(len(active)), key=sizes.__getitem__)):
        caps[idx] = min(sizes[idx], avail // (len(active) - pos))
        avail = max(0, avail - caps[idx])

    blocks = [clean_head]
    for (title, rows, body), size, cap in zip(active, sizes, caps, strict=True):
        if size > cap:
            kept_rows: list[str] = []
            used = 0
            for row in rows:
                encoded = row.encode("utf-8")
                sep = 1 if kept_rows else 0
                if used + sep + len(encoded) <= max(0, cap - 8):
                    kept_rows.append(row)
                    used += sep + len(encoded)
                else:
                    break
            body = (
                utf8_clip("\n".join([*kept_rows, "- ..."]), cap)
                if kept_rows
                else utf8_clip(body, cap)
            )
        blocks.append(f"### {title}\n{body}".rstrip())
    return utf8_clip("\n\n".join([*blocks, footer]), max_bytes)


def build_agent_turn1_briefing(
    agent: BaseAgent,
    *,
    headline: str,
    briefing: Turn1Briefing | None = None,
) -> str:
    """Assemble a full Turn-1 briefing for `agent` combining structured `briefing` and live stores."""
    full_headline = format_agent_focus_headline(agent, headline)
    if agent.role_name == "Checker":
        return render_turn1_briefing_markdown(full_headline, (), (), briefing=briefing)
    sections: list[HandoffSection] = list(agent.base_workflow.handoff_sections(agent))
    if role_lines := agent.handoff_state_lines():
        sections.append(("Live Role State", role_lines))
    return render_turn1_briefing_markdown(
        full_headline,
        sections,
        agent.compaction_reanchor_paths(),
        briefing=briefing,
    )


def build_agent_compaction_note(agent: BaseAgent, *, max_bytes: int = 1024) -> str:
    """Build a compact (`<= 1 KB`) on-disk re-anchor reminder after compaction or reconnect."""
    msg = (
        "[Context compacted] Earlier conversation history was compacted or reconnected; "
        "re-read raw on-disk files before acting."
    )
    head = format_agent_focus_headline(agent, msg)
    return render_turn1_briefing_markdown(
        head,
        (),
        agent.compaction_reanchor_paths(),
        max_bytes=max_bytes,
    )


def observe_agent_prompt_tokens(
    agent: BaseAgent,
    current_prompt_tokens: int,
    *,
    compaction_events: int | None = None,
    call_count: int | None = None,
    conversation_key: str | None = None,
) -> bool:
    """Update `agent` prompt-token/call watermarks and detect root-conversation compactions."""
    if (
        current_prompt_tokens <= 0
        and not (compaction_events and compaction_events > 0)
        and not (call_count and call_count > 0)
    ):
        return False
    clamped_tokens = max(0, current_prompt_tokens)
    name = agent.get_full_name()
    if conversation_key and conversation_key != agent.observed_conversation_key:
        agent.observed_conversation_key = conversation_key
        agent.last_observed_prompt_tokens = agent.peak_prompt_tokens = clamped_tokens
        agent.observed_compaction_events = new_events = max(0, compaction_events or 0)
        agent.observed_call_count = max(0, call_count or 0)
        if new_events > 0:
            agent.compaction_detected_since_last_step = True
            logger.info(f"Detected intra-step compaction on {name} (events={new_events}).")
            return True
        return False

    if call_count is not None:
        agent.observed_call_count = max(agent.observed_call_count, max(0, call_count))
    prior = max(agent.peak_prompt_tokens, agent.last_observed_prompt_tokens)
    by_event = (
        compaction_events is not None and compaction_events > agent.observed_compaction_events
    )
    by_ratio = (
        clamped_tokens > 0
        and prior >= COMPACTION_PEAK_FLOOR_TOKENS
        and clamped_tokens < int(prior * COMPACTION_DROP_RATIO)
    )
    agent.last_observed_prompt_tokens = clamped_tokens
    if compaction_events is not None:
        agent.observed_compaction_events = max(agent.observed_compaction_events, compaction_events)
    elif by_ratio:
        agent.observed_compaction_events += 1
    if by_event or by_ratio:
        agent.peak_prompt_tokens = clamped_tokens
        agent.compaction_detected_since_last_step = True
        logger.info(f"Detected compaction on {name} ({prior} -> {clamped_tokens} tokens).")
        return True
    agent.peak_prompt_tokens = max(prior, clamped_tokens)
    return False


async def rotate_agent_conversation(agent: BaseAgent) -> bool:
    """Rotate `agent` to a fresh conversation and arm a Turn-1 briefing marker when degraded."""
    rt = agent.agent_runtime
    blocked = (rt.is_entry_pane, rt.closed, agent.base_workflow.shutting_down)
    if agent.role_name == "Checker" or any(blocked) or agent.state.value in ("retired", "failed"):
        return False
    if (
        agent.last_observed_prompt_tokens == 0
        and agent.observed_compaction_events == 0
        and agent.observed_call_count == 0
        and rt.has_saved_conversation()
    ):
        agent.base_workflow.hydrate_member_prompt_trace(agent)
    reason = should_rotate_conversation(
        compaction_events=agent.observed_compaction_events,
        latest_prompt_tokens=agent.last_observed_prompt_tokens,
        auto_compact_tokens=rt.effective_auto_compact_tokens(),
        call_count=agent.observed_call_count,
    )
    if reason is None:
        return False
    reset_ok = False
    with suppress(Exception):
        reset_ok = await agent.reset_conversation()
    if not reset_ok:
        return False
    name = agent.get_full_name()
    write_pending_turn1_briefing(
        agent.base_workflow.workflow_runtime_directory,
        name,
        kind="boundary",
        reason=reason,
        role=agent.role_name,
        planned=True,
    )
    logger.info("Rotated {} at clean boundary ({}) with pending Turn-1 briefing.", name, reason)
    return True


def write_pending_turn1_briefing(
    runtime_dir: Path,
    member: str,
    *,
    kind: BriefingKind = "boundary",
    reason: str = "",
    role: str = "",
    planned: bool = False,
    briefing: Turn1Briefing | None = None,
) -> Path:
    """Persist a crash-safe pending Turn-1 briefing marker on disk and record rotations/kicks."""
    clean_member = member.strip().strip("/")
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", clean_member) or "member"
    briefings_dir = runtime_dir / BRIEFINGS_DIR_NAME
    briefings_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = briefings_dir / f"{stem}.pending.json"
    payload: dict[str, object] = {
        "kind": kind,
        "reason": reason,
        "member": clean_member,
        "role": role,
    }
    if briefing is not None:
        payload["briefing"] = briefing.model_dump(mode="json")
    write_private_text(marker, json.dumps(payload, ensure_ascii=False) + "\n")
    if planned or kind == "kick":
        ledger = briefings_dir / "rotations.jsonl"
        prior = ledger.read_text(encoding="utf-8") if ledger.is_file() else ""
        row = {"member": member.strip(), "kind": kind, "reason": reason}
        write_private_text(ledger, f"{prior}{json.dumps(row, ensure_ascii=False)}\n")
    return marker


def consume_pending_turn1_briefing(agent: BaseAgent) -> str | None:
    """Render a fresh Turn-1 briefing from `.pending.json` + live stores when armed for `agent`."""
    runtime_dir = agent.base_workflow.workflow_runtime_directory
    briefings_dir = runtime_dir / BRIEFINGS_DIR_NAME
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", agent.get_full_name().strip().strip("/")) or "member"
    marker = briefings_dir / f"{stem}.pending.json"
    if (
        not marker.is_file()
        and briefings_dir.is_dir()
        and agent.role_name != "Checker"
        and not agent.agent_runtime.is_entry_pane
        and not agent.model_verified
        and agent.last_observed_prompt_tokens == 0
        and agent.observed_compaction_events == 0
        and agent.agent_runtime.has_saved_conversation()
    ):
        agent.base_workflow.hydrate_member_prompt_trace(agent)
    if (
        not marker.is_file()
        and briefings_dir.is_dir()
        and agent.role_name != "Checker"
        and not agent.agent_runtime.is_entry_pane
        and not agent.model_verified
        and agent.last_observed_prompt_tokens == 0
        and agent.observed_compaction_events == 0
    ):
        wg = agent.workgroup
        wg_prefix = SAFE_BRIEFING_TOKEN_RE.sub("--", wg.workgroup_name.strip("/")) + "--"
        retained = {
            *wg.agents,
            *wg.saved_member_names,
            *wg.saved_agent_names.values(),
            *(
                name
                for grp, name in agent.base_workflow.paused_checkpoint_members()
                if grp == wg.workgroup_name
            ),
        }
        for cand in sorted(briefings_dir.glob("*.pending.json")):
            with suppress(OSError, json.JSONDecodeError, TypeError):
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                old_member = str(raw.get("member") or "").strip("/")
                if "/" in old_member:
                    old_wg, _, old_agent = old_member.partition("/")
                elif cand.name.startswith(wg_prefix):
                    old_wg, old_agent = wg.workgroup_name, cand.name[len(wg_prefix) : -13]
                else:
                    continue
                old_role = str(raw.get("role") or old_agent.split("-", 1)[0]).lower()
                if (
                    old_wg == wg.workgroup_name
                    and old_role == agent.role_name.lower()
                    and old_agent not in retained
                ):
                    raw["member"] = agent.get_full_name().strip().strip("/")
                    write_private_text(cand, json.dumps(raw, ensure_ascii=False) + "\n")
                    replace_path(cand, marker)
                    break
    if not marker.is_file():
        return None

    kind: BriefingKind = "boundary"
    reason = ""
    parsed_briefing: Turn1Briefing | None = None
    with suppress(OSError, json.JSONDecodeError, TypeError, ValueError):
        if isinstance(payload := json.loads(marker.read_text(encoding="utf-8")), dict):
            raw_kind = str(payload.get("kind") or "boundary")
            if raw_kind in ("boundary", "overflow", "kick"):
                kind = raw_kind
            reason = str(payload.get("reason") or "")
            if isinstance(raw_briefing := payload.get("briefing"), dict):
                parsed_briefing = Turn1Briefing.model_validate(raw_briefing)

    if kind == "overflow":
        headline = (
            "[Context rotated after overflow] Previous conversation hit the context limit and was "
            "reset cleanly; do not guess prior details from memory."
        )
    elif kind == "kick":
        headline = (
            f"[De-poisoned Turn-1 respawn ({reason or 'directional_reset'})] Previous conversation "
            "was terminated mid-flight to discard poisoned reasoning. Follow the clarified stage "
            "principles, verified code map, and falsified dead-end boundaries below."
        )
    else:
        headline = (
            f"[Context rotated at clean boundary ({reason or 'degraded'})] Fresh conversation "
            "started to prevent context degradation; treat the on-disk state below as authoritative."
        )

    rendered = build_agent_turn1_briefing(agent, headline=headline, briefing=parsed_briefing)
    with suppress(OSError):
        write_private_text(briefings_dir / f"{stem}.md", rendered.rstrip() + "\n")
        if kind == "kick":
            kick_seq = len(list(briefings_dir.glob(f"{stem}-kick-*.md"))) + 1
            write_private_text(
                briefings_dir / f"{stem}-kick-{kick_seq}.md",
                rendered.rstrip() + "\n",
            )
    return rendered


def clear_pending_turn1_briefing(runtime_dir: Path, member: str) -> None:
    """Delete `<stem>.pending.json` only after Turn 1 of the fresh conversation settles cleanly."""
    stem = SAFE_BRIEFING_TOKEN_RE.sub("--", member.strip().strip("/")) or "member"
    with suppress(OSError):
        (runtime_dir / BRIEFINGS_DIR_NAME / f"{stem}.pending.json").unlink(missing_ok=True)


def read_planned_rotation_counts(runtime_dir: Path) -> dict[str, int]:
    """Return planned clean-boundary rotation counts keyed by `<workgroup>/<agent>` from disk."""
    return read_ledger_counts_by_kind(runtime_dir, include_kinds={"boundary"})


def read_kick_respawn_counts(runtime_dir: Path) -> dict[str, int]:
    """Return directional `kick_and_respawn` counts keyed by `<workgroup>/<agent>` from disk."""
    return read_ledger_counts_by_kind(runtime_dir, include_kinds={"kick"})


def read_ledger_counts_by_kind(
    runtime_dir: Path,
    *,
    include_kinds: set[str],
) -> dict[str, int]:
    """Aggregate `rotations.jsonl` counts per `<workgroup>/<agent>` filtered by `include_kinds`."""
    ledger = runtime_dir / BRIEFINGS_DIR_NAME / "rotations.jsonl"
    counts: dict[str, int] = {}
    if ledger.is_file():
        with suppress(OSError):
            for line in ledger.read_text(encoding="utf-8").splitlines():
                with suppress(json.JSONDecodeError, TypeError):
                    if isinstance(row := json.loads(line), dict) and (
                        name := str(row.get("member") or "").strip()
                    ):
                        row_kind = str(row.get("kind") or "boundary")
                        if row_kind in include_kinds:
                            counts[name] = counts.get(name, 0) + 1
    return counts


def format_agent_focus_headline(agent: BaseAgent, headline: str) -> str:
    """Append active task revision, step name, and bound node IDs onto `headline`."""
    bits: list[str] = []
    task_store = getattr(agent.base_workflow, "task", None)
    rev = getattr(getattr(task_store, "current_task", None), "revision_number", None)
    if rev is not None:
        bits.append(f"task revision r{rev}")
    if agent.active_step_name:
        bits.append(f"step `{agent.active_step_name}`")
    if nodes := tuple(nid for nid in agent.active_usage_node_ids() if nid):
        bits.append("active node(s) " + ", ".join(f"#{nid}" for nid in nodes[:4]))
    return f"{headline.strip()}\nCurrent focus: {'; '.join(bits)}." if bits else headline.strip()


def utf8_clip(text: str, budget: int) -> str:
    """Clamp `text` to at most `budget` UTF-8 bytes with `...` when truncated."""
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text
    if budget < 4:
        return raw[: max(0, budget)].decode("utf-8", "ignore")
    return raw[: budget - 3].decode("utf-8", "ignore").rstrip() + "..."
