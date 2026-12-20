# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral conversation rotation predicates and bounded on-disk handoff cards.

Handoff lifecycle across clean boundaries and context-overflow recoveries:
    `rotate_agent_conversation` / `try_recover_context_overflow`
        --> `agent.reset_conversation()` (archives old transcript & clears watermarks)
        --> `write_pending_handoff(..., kind="boundary"|"overflow", reason=..., planned=...)`
            (persists `<stem>.pending.json` marker; appends `rotations.jsonl` when `planned=True`)
        --> Next `BaseAgent.send_message(..., mode="queue")` on fresh Turn 1
            --> `consume_pending_handoff_card(agent)` renders a live `<= 3.5 KB` card from current
                on-disk stores and `active_step_name`, snapshots `<stem>.md`, and keeps `.pending.json`
        --> `BaseAgent.wait_for_settle()` (or completed-step post-submission recovery)
            +-- settles cleanly & `last_prompt_accepted` --> `clear_pending_handoff(...)`
            +-- raises (HTTP 429 / transient / cancel) or unaccepted --> marker stays on disk
                for retry, resume, or quota failover onto a replacement model instance
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger

from forersi.agent_runtimes.usage_store import COMPACTION_DROP_RATIO, COMPACTION_PEAK_FLOOR_TOKENS
from forersi.utils.paths import replace_path, write_private_text

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

MAX_HANDOFF_CARD_BYTES = 3584
ROTATION_PROMPT_BUDGET_RATIO = 0.90
UNCOMPACTED_ROTATION_RATIO = 1.15
SAFE_HANDOFF_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
type HandoffSection = tuple[str, tuple[str, ...]]
type HandoffKind = Literal["boundary", "overflow"]

__all__ = [
    "MAX_HANDOFF_CARD_BYTES",
    "HandoffSection",
    "build_agent_compaction_note",
    "build_agent_handoff_card",
    "clear_pending_handoff",
    "consume_pending_handoff_card",
    "observe_agent_prompt_tokens",
    "read_planned_rotation_counts",
    "render_context_handoff_card",
    "rotate_agent_conversation",
    "write_pending_handoff",
]


def should_rotate_conversation(
    *, compaction_events: int, latest_prompt_tokens: int, auto_compact_tokens: int
) -> str | None:
    """Return a concise trigger label when physical context degradation warrants rotation."""
    if compaction_events >= 2:
        return f"compactions={compaction_events}"
    if auto_compact_tokens > 0:
        ceiling = max(1, int(auto_compact_tokens * ROTATION_PROMPT_BUDGET_RATIO))
        if compaction_events >= 1 and latest_prompt_tokens >= ceiling:
            return f"compactions={compaction_events},prompt_tokens={latest_prompt_tokens}/{auto_compact_tokens}"
        uncompacted_ceiling = max(
            auto_compact_tokens + 1,
            int(auto_compact_tokens * UNCOMPACTED_ROTATION_RATIO),
        )
        if compaction_events == 0 and latest_prompt_tokens >= uncompacted_ceiling:
            return f"prompt_tokens={latest_prompt_tokens}/{auto_compact_tokens}"
    return None


def utf8_clip(text: str, budget: int) -> str:
    """Clamp `text` to at most `budget` UTF-8 bytes with `...` when truncated."""
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text
    if budget < 4:
        return raw[: max(0, budget)].decode("utf-8", "ignore")
    return raw[: budget - 3].decode("utf-8", "ignore").rstrip() + "..."


def render_context_handoff_card(
    headline: str,
    sections: Sequence[tuple[str, Sequence[str]]],
    refs: Sequence[Path],
    *,
    max_bytes: int = MAX_HANDOFF_CARD_BYTES,
) -> str:
    """Assemble a bounded (`<= max_bytes`) UTF-8 Markdown handoff card preserving `footer`."""
    candidates = [
        (clean_title, rows, "\n".join(rows))
        for title, lines in sections
        if (clean_title := title.strip())
        and (rows := [row.rstrip() for row in lines if row and row.strip()])
    ]
    clean_head = utf8_clip(headline.strip(), max(8, max_bytes // (2 if not candidates else 3)))
    head_len = len(clean_head.encode("utf-8"))
    sep_bytes = 1 if not candidates else 2
    footer_cap = (
        max(8, max_bytes - head_len - 1)
        if not candidates
        else max(16, min(max_bytes // 3, max_bytes - head_len - 2))
    )
    prefix = "Session reference files on disk: "
    kept = list(refs)
    default_footer = "Re-read raw files directly from the paths given in your step prompt."
    footer = prefix + ", ".join(f"`{p}`" for p in kept) if kept else default_footer
    while len(kept) > 1 and len(footer.encode("utf-8")) > footer_cap:
        kept.pop()
        footer = prefix + ", ".join(f"`{p}`" for p in kept) + f" (+{len(refs) - len(kept)} more)"
    footer = utf8_clip(footer, max(0, min(footer_cap, max_bytes - head_len - sep_bytes)))

    avail = max_bytes - head_len - 2 - len(footer.encode("utf-8"))
    title_cap = min(96, max(16, max_bytes // 8))
    active: list[tuple[str, list[str], str]] = []
    for raw_title, rows, body in candidates:
        title = utf8_clip(raw_title, title_cap)
        cost = 7 + len(title.encode("utf-8"))
        if cost + 16 > avail:
            break
        avail -= cost
        active.append((title, rows, body))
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
            first_cap = max(12, (cap - 7) * 2 // 5)
            # Keep leading subheadings paired with their primary status line beneath them.
            head_lines: list[str] = []
            used, saw_content = 0, False
            for row in rows:
                sep = 1 if head_lines else 0
                raw_row = row.encode("utf-8")
                if used + sep + len(raw_row) <= first_cap:
                    head_lines.append(row)
                    used += sep + len(raw_row)
                    saw_content = saw_content or not row.lstrip().startswith("#")
                    if saw_content:
                        break
                else:
                    budget = first_cap - used - sep
                    if (not head_lines or (not saw_content and budget >= 12)) and (
                        sliced := raw_row[: max(1, budget)].decode("utf-8", "ignore").rstrip()
                    ):
                        head_lines.append(sliced)
                    break
            head = "\n".join(head_lines)
            tail_cap = max(0, cap - len(head.encode("utf-8")) - 7)
            rest = rows[len(head_lines) :]
            tail_raw = (
                "\n".join(rest).encode("utf-8")[-tail_cap:].decode("utf-8", "ignore")
                if tail_cap > 0 and rest
                else ""
            )
            tail = tail_raw.split("\n", 1)[1] if "\n" in tail_raw else tail_raw
            merged = f"{head}\n- ...\n{tail}".rstrip() if tail.strip() else f"{head}\n- ..."
            body = utf8_clip(merged, cap)
        blocks.append(f"### {title}\n{body}".rstrip())
    return "\n\n".join([*blocks, footer])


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


def observe_agent_prompt_tokens(
    agent: BaseAgent,
    current_prompt_tokens: int,
    *,
    compaction_events: int | None = None,
    conversation_key: str | None = None,
) -> bool:
    """Update `agent` prompt-token watermarks and detect root-conversation compactions."""
    if current_prompt_tokens <= 0 and not (compaction_events and compaction_events > 0):
        return False
    clamped_tokens = max(0, current_prompt_tokens)
    name = agent.get_full_name()
    if conversation_key and conversation_key != agent.observed_conversation_key:
        agent.observed_conversation_key = conversation_key
        agent.last_observed_prompt_tokens = agent.peak_prompt_tokens = clamped_tokens
        agent.observed_compaction_events = new_events = max(0, compaction_events or 0)
        if new_events > 0:
            agent.compaction_detected_since_last_step = True
            logger.info(f"Detected intra-step compaction on {name} (events={new_events}).")
            return True
        return False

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


def build_agent_compaction_note(agent: BaseAgent, *, max_bytes: int = 1024) -> str:
    """Build a compact (`<= 1 KB`) on-disk re-anchor reminder after compaction or reconnect."""
    msg = "[Context compacted] Earlier conversation history was compacted or reconnected; re-read raw on-disk files before acting."
    head = format_agent_focus_headline(agent, msg)
    return render_context_handoff_card(
        head, (), agent.compaction_reanchor_paths(), max_bytes=max_bytes
    )


def build_agent_handoff_card(agent: BaseAgent, *, headline: str) -> str:
    """Assemble a bounded (`<= 3.5 KB`) on-disk handoff card for `agent`."""
    full_headline = format_agent_focus_headline(agent, headline)
    if agent.role_name == "Checker":
        return render_context_handoff_card(full_headline, (), ())
    sections: list[HandoffSection] = list(agent.base_workflow.handoff_sections(agent))
    if role_lines := agent.handoff_state_lines():
        sections.append(("Live Role State", role_lines))
    return render_context_handoff_card(full_headline, sections, agent.compaction_reanchor_paths())


async def rotate_agent_conversation(agent: BaseAgent) -> bool:
    """Rotate `agent` to a fresh conversation and arm a lazy Turn-1 handoff marker when degraded."""
    rt = agent.agent_runtime
    blocked = (rt.is_entry_pane, rt.closed, agent.base_workflow.shutting_down)
    if agent.role_name == "Checker" or any(blocked) or agent.state.value in ("retired", "failed"):
        return False
    if (
        agent.last_observed_prompt_tokens == 0
        and agent.observed_compaction_events == 0
        and rt.has_saved_conversation()
    ):
        agent.base_workflow.hydrate_member_prompt_trace(agent)
    reason = should_rotate_conversation(
        compaction_events=agent.observed_compaction_events,
        latest_prompt_tokens=agent.last_observed_prompt_tokens,
        auto_compact_tokens=rt.effective_auto_compact_tokens(),
    )
    if reason is None:
        return False
    reset_ok = False
    with suppress(Exception):
        reset_ok = await agent.reset_conversation()
    if not reset_ok:
        return False
    name = agent.get_full_name()
    write_pending_handoff(
        agent.base_workflow.workflow_runtime_directory,
        name,
        reason=reason,
        role=agent.role_name,
        planned=True,
    )
    logger.info("Rotated {} at clean boundary ({}) with pending handoff.", name, reason)
    return True


def write_pending_handoff(
    runtime_dir: Path,
    member: str,
    *,
    kind: HandoffKind = "boundary",
    reason: str = "",
    role: str = "",
    planned: bool = False,
) -> Path:
    """Persist a crash-safe pending handoff marker on disk and record planned rotations."""
    clean_member = member.strip().strip("/")
    stem = SAFE_HANDOFF_TOKEN_RE.sub("--", clean_member) or "member"
    handoffs_dir = runtime_dir / "handoffs"
    handoffs_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = handoffs_dir / f"{stem}.pending.json"
    payload = {"kind": kind, "reason": reason, "member": clean_member, "role": role}
    write_private_text(marker, json.dumps(payload) + "\n")
    if planned:
        ledger = handoffs_dir / "rotations.jsonl"
        prior = ledger.read_text(encoding="utf-8") if ledger.is_file() else ""
        write_private_text(
            ledger, f"{prior}{json.dumps({'member': member.strip(), 'reason': reason})}\n"
        )
    return marker


def consume_pending_handoff_card(agent: BaseAgent) -> str | None:
    """Render a fresh Turn-1 handoff card from live stores when `<stem>.pending.json` is armed."""
    runtime_dir = agent.base_workflow.workflow_runtime_directory
    handoffs_dir = runtime_dir / "handoffs"
    stem = SAFE_HANDOFF_TOKEN_RE.sub("--", agent.get_full_name().strip().strip("/")) or "member"
    marker = handoffs_dir / f"{stem}.pending.json"
    if (
        not marker.is_file()
        and handoffs_dir.is_dir()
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
        and handoffs_dir.is_dir()
        and agent.role_name != "Checker"
        and not agent.agent_runtime.is_entry_pane
        and not agent.model_verified
        and agent.last_observed_prompt_tokens == 0
        and agent.observed_compaction_events == 0
    ):
        wg = agent.workgroup
        wg_prefix = SAFE_HANDOFF_TOKEN_RE.sub("--", wg.workgroup_name.strip("/")) + "--"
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
        for cand in sorted(handoffs_dir.glob("*.pending.json")):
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
                    write_private_text(cand, json.dumps(raw) + "\n")
                    replace_path(cand, marker)
                    break
    if not marker.is_file():
        return None
    kind, reason = "boundary", ""
    with suppress(OSError, json.JSONDecodeError, TypeError):
        if isinstance(payload := json.loads(marker.read_text(encoding="utf-8")), dict):
            kind, reason = str(payload.get("kind") or "boundary"), str(payload.get("reason") or "")
    headline = (
        "[Context rotated after overflow] Previous conversation hit the context limit and was reset cleanly; do not guess prior details from memory."
        if kind == "overflow"
        else f"[Context rotated at clean boundary ({reason or 'degraded'})] Fresh conversation started to prevent context degradation; treat the on-disk state below as authoritative."
    )
    card = build_agent_handoff_card(agent, headline=headline)
    with suppress(OSError):
        write_private_text(runtime_dir / "handoffs" / f"{stem}.md", card.rstrip() + "\n")
    return card


def clear_pending_handoff(runtime_dir: Path, member: str) -> None:
    """Delete `<stem>.pending.json` only after Turn 1 of the rotated conversation settles cleanly."""
    stem = SAFE_HANDOFF_TOKEN_RE.sub("--", member.strip().strip("/")) or "member"
    with suppress(OSError):
        (runtime_dir / "handoffs" / f"{stem}.pending.json").unlink(missing_ok=True)


def read_planned_rotation_counts(runtime_dir: Path) -> dict[str, int]:
    """Return planned boundary rotation counts keyed by `<workgroup>/<agent>` from disk."""
    ledger = runtime_dir / "handoffs" / "rotations.jsonl"
    counts: dict[str, int] = {}
    if ledger.is_file():
        with suppress(OSError):
            for line in ledger.read_text(encoding="utf-8").splitlines():
                with suppress(json.JSONDecodeError, TypeError):
                    if isinstance(row := json.loads(line), dict) and (
                        name := str(row.get("member") or "").strip()
                    ):
                        counts[name] = counts.get(name, 0) + 1
    return counts
