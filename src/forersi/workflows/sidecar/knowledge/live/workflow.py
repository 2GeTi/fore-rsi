# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-knowledge-live` workflow for dual-duty empirical curation and bounded blind-spot scouting."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from loguru import logger

from forersi.agent_runtimes.saved_transcript import (
    discover_saved_members,
    list_saved_member_transcript_files,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    compute_settled_since_primary_advance,
    count_trailing_closed_door_candidates,
)
from forersi.workflow_runtimes.inflight_pulse import InFlightPulseMonitor
from forersi.workflow_runtimes.oversight_spend import resolve_session_workflow_and_external_refs
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.shared_docs import (
    list_cached_corpus_entries,
    probe_network_reachability,
)
from forersi.workflow_runtimes.task_state import (
    TASK_DIR_NAME,
    read_no_external_benchmarks_confirmed,
    read_reference_landmarks,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.telemetry_header import resolve_cache_subdirs
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from ..agents import (
    KNOWLEDGE_WORKGROUP_NAME,
    KnowledgeAgent,
    KnowledgeCoordinatorAgent,
    KnowledgeTurnOutcome,
    KnowledgeWorkflowBase,
)
from ..dossier import collect_settled_empirical_node_ids, write_empirical_dossier
from . import COMMON_PROMPTS_DIR, PROMPTS_DIR
from .checkpoint import SidecarKnowledgeLiveCheckpoint

__all__ = [
    "OPENING_PROFILE_SCOUT_SIGNATURE",
    "ProactiveScoutPlan",
    "SidecarKnowledgeLiveCheckpoint",
    "SidecarKnowledgeLiveWorkflow",
    "evaluate_proactive_scout_plan",
    "normalize_scout_focus",
    "scout_focus_signature",
]

OPENING_PROFILE_SCOUT_SIGNATURE = "opening_profile"
_OPENING_PRIMARY_CACHE_SPARSE_LIMIT = 4
_SESSION_TRANSCRIPT_SCANNER = InFlightPulseMonitor()
_ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")


@dataclass(frozen=True, slots=True)
class ProactiveScoutPlan:
    """Bounded, signature-deduplicated proactive blind-spot scouting plan for one live turn."""

    trigger_signatures: tuple[str, ...] = ()
    trigger_descriptions: tuple[str, ...] = ()
    explicit_focuses: tuple[str, ...] = ()

    @property
    def should_scout(self) -> bool:
        """Return `True` when at least one deduplicated proactive scouting trigger is due."""
        return bool(self.trigger_signatures)


_MAX_UNAPPROVED_CURATION_ATTEMPTS = 2


class SidecarKnowledgeLiveWorkflow(
    KnowledgeWorkflowBase[SidecarKnowledgeLiveCheckpoint, KnowledgeAgent]
):
    """Curate `<session>/knowledge/` from empirical settlements and bounded non-blocking scouting.

    Dual-duty background flow (100% asynchronous, zero hardware lease claims, zero Explorer lock wait):
        event wake (node settlement | `target_profile.md` completion | impasse | explicit scout focus)
            --> inspect unprocessed settled nodes (`processed_node_ids`) & `evaluate_proactive_scout_plan`
            --> [neither empirical batch nor deduplicated scout due] --> rest at 0 tokens (`SLEEPING`)
            +-> [batch and/or scout due] --> `curate_live_turn` (unified single turn, max 1-2 blind spots)
                                            --> `<0.5ms` memory snapshot -> `knowledge-1` + `<15s` probe
                                            --> zero-context `sidecar-checker` blind diff review
                                            --> latch `processed_node_ids` + `scouted_trigger_signatures`
                                            --> refresh `<session>/knowledge/index.md` & `frontier_brief.md`
    """

    workflow_name = "sidecar-knowledge-live"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, COMMON_PROMPTS_DIR)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        KnowledgeCoordinatorAgent.role_name: KnowledgeCoordinatorAgent,
        KnowledgeAgent.role_name: KnowledgeAgent,
    }
    checkpoint_cls = SidecarKnowledgeLiveCheckpoint
    lead_role_cls = KnowledgeAgent
    checker_role_cls = KnowledgeAgent
    lead_workgroup_name = KNOWLEDGE_WORKGROUP_NAME
    checker_workgroup_name = KNOWLEDGE_WORKGROUP_NAME
    knowledge_review_mode = "live"
    session_concluded_reason = "Live knowledge curation concluded."

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.active_workspace_id = ""
        self.attached_ready = asyncio.Event()
        self.attached_close_event = asyncio.Event()
        self.on_operator_interrupt: Callable[[], None] | None = None

    def notify_operator_interrupt(self) -> None:
        """Wake standalone polling or forward attached steering interrupts to `AttachedKnowledgeLiveSidecar`."""
        super().notify_operator_interrupt()
        if self.on_operator_interrupt is not None:
            self.on_operator_interrupt()

    def enqueue_scout_focus(self, focus: str) -> bool:
        """Persist an explicit blind-spot scouting focus if not already pending or completed."""
        cleaned = normalize_scout_focus(focus)
        if not cleaned:
            return False
        sig = scout_focus_signature(cleaned)
        if sig in self.checkpoint.scouted_trigger_signatures:
            return False
        if cleaned not in self.checkpoint.pending_scout_focuses:
            self.checkpoint.pending_scout_focuses.append(cleaned)
            self.save_checkpoint()
        return True

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Serve attached parent wakes, or monitor a `--reference` session standalone."""
        self.active_workspace_id = workspace_id
        if self.attached_parent is not None:
            self.attached_ready.set()
            await self.wait_for_first_signal(
                self.attached_close_event.wait(),
                self.stop_requested.wait(),
                self.task.wait_for_stop(),
            )
            return

        target_dir = self.resolve_target_session_dir()
        db_file = target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        last_unapproved_batch: tuple[str, ...] = ()
        saw_target_stopped = False
        while (
            not self.shutting_down
            and not self.stop_requested.is_set()
            and not self.task.should_stop
        ):
            self.operator_interrupt.clear()
            rec = WorkflowRunner.read_workflow_session(target_dir)
            target_live = isinstance(rec, dict) and rec.get("state") == WorkflowState.RUNNING.value
            items: list[ExplorationItem] = []
            if db_file.is_file():
                items = await asyncio.to_thread(
                    lambda: ExplorationPool(target_dir, read_only=True).list()
                )
            settled_ids = collect_settled_empirical_node_ids(items)
            if (
                items
                and not settled_ids
                and not target_live
                and self.checkpoint.curation_turn_number == 0
                and not self.checkpoint.processed_node_ids
            ):
                settled_ids = collect_settled_empirical_node_ids(items, include_reused=True)
            unprocessed = [
                nid for nid in settled_ids if nid not in set(self.checkpoint.processed_node_ids)
            ]
            cadence = resolve_exploration_cadence_policy(
                target_dir if target_dir.is_dir() else self.session_directory
            )
            interval = cadence.knowledge_curation_interval
            has_steering = bool(
                (self.checkpoint.pending_feedback or "").strip()
                or "team_message_received" in self.checkpoint.pending_wake_reasons
            )
            net_state = await asyncio.to_thread(probe_network_reachability)
            scout_plan = await asyncio.to_thread(
                evaluate_proactive_scout_plan,
                target_session_dir=target_dir,
                items=items,
                interval=interval,
                impasse_streak=cadence.impasse_restudy_streak,
                network_reachability=net_state,
                scouted_signatures=self.checkpoint.scouted_trigger_signatures,
                pending_focuses=self.checkpoint.pending_scout_focuses,
                allow_automatic_triggers=target_live,
            )
            unprocessed_key = tuple(unprocessed)
            batch_due = (
                interval > 0
                and bool(unprocessed)
                and unprocessed_key != last_unapproved_batch
                and (len(unprocessed) >= interval or not target_live)
            )
            if batch_due or scout_plan.should_scout or has_steering:
                saw_target_stopped = False
                outcome = await self.curate_live_turn(
                    workspace_id,
                    batch_node_ids=(
                        unprocessed
                        if (
                            batch_due
                            or (bool(unprocessed) and unprocessed_key != last_unapproved_batch)
                        )
                        else ()
                    ),
                    scout_plan=scout_plan,
                )
                last_unapproved_batch = () if outcome.approved else unprocessed_key
                if outcome.approved or scout_plan.should_scout or not target_live:
                    continue
            if not target_live:
                if saw_target_stopped:
                    return
                saw_target_stopped = True
                continue
            saw_target_stopped = False
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self.wait_for_first_signal(
                        self.operator_interrupt.wait(),
                        self.stop_requested.wait(),
                        self.task.wait_for_stop(),
                    ),
                    timeout=2.0,
                )

    async def curate_live_turn(
        self,
        workspace_id: str,
        *,
        batch_node_ids: Sequence[str] = (),
        scout_plan: ProactiveScoutPlan | None = None,
    ) -> KnowledgeTurnOutcome:
        """Execute one unified `knowledge-1` + `sidecar-checker` turn for batch curation and/or scouting.

        Called by `AttachedKnowledgeLiveSidecar.maybe_curate` and standalone `run_lead_subflow`.
        Combines due empirical settlements (`batch_node_ids`) and bounded blind-spot scouting
        (`scout_plan`) into a single non-blocking turn, advancing `processed_node_ids` strictly on
        approval while always latching `scouted_trigger_signatures` so rejected or no-op scouts
        never loop.
        """
        clean_batch = [nid.strip() for nid in batch_node_ids if nid.strip()]
        active_scout = scout_plan or ProactiveScoutPlan()
        target_session = self.resolve_target_session_dir()
        target_kb_dir = self.resolve_target_knowledge_dir()
        net_state = await asyncio.to_thread(probe_network_reachability)
        dossier_file = (
            self.workflow_runtime_directory
            / "dossiers"
            / f"live-turn-{self.checkpoint.curation_turn_number + 1:03d}.md"
        )
        dossier_path, evidence_paths = await asyncio.to_thread(
            write_empirical_dossier,
            dossier_file,
            target_sessions=(target_session,),
            target_knowledge_dir=target_kb_dir,
            focus_node_ids=clean_batch,
            scout_triggers=active_scout.trigger_descriptions,
            scout_focuses=active_scout.explicit_focuses,
            mode_label="live",
        )
        lit_dir, repos_dir = resolve_cache_subdirs(target_session)
        merged_evidence = list(evidence_paths)
        for cache_dir in (
            self.shared_cache.literature_dir,
            self.shared_cache.repos_dir,
            lit_dir,
            repos_dir,
        ):
            resolved_cache = cache_dir.resolve()
            if resolved_cache not in merged_evidence:
                merged_evidence.append(resolved_cache)

        register_lines: list[str] = []
        if clean_batch:
            register_lines.append(
                f"- Newly settled empirical batch: {', '.join(f'`#{n}`' for n in clean_batch)}"
            )
        if active_scout.should_scout:
            register_lines.append(
                "- Active proactive scouting triggers: "
                + "; ".join(active_scout.trigger_descriptions)
            )
        if active_scout.explicit_focuses:
            register_lines.append(
                "- Requested blind-spot focus: " + " | ".join(active_scout.explicit_focuses)
            )
        if not register_lines:
            register_lines.append(
                "- Newly settled empirical batch: none (operator-steered curation pass)"
            )
        register_lines.extend(
            (
                f"- Previously processed empirical nodes: `{len(self.checkpoint.processed_node_ids)}`",
                f"- Dossier on disk: `{dossier_path}`",
            )
        )

        agent = await self.ensure_lead_member(workspace_id)
        if await self.rotate_lead_if_needed(agent):
            agent = await self.ensure_lead_member(workspace_id)
        outcome = await self.execute_knowledge_turn_with_review(
            agent,
            template_name="knowledge/curate_batch.j2",
            prompt_context={
                "batch_node_ids": clean_batch,
                "processed_node_ids": list(self.checkpoint.processed_node_ids),
                "proactive_scouting_active": active_scout.should_scout,
                "scout_trigger_descriptions": list(active_scout.trigger_descriptions),
                "scout_focuses": list(active_scout.explicit_focuses),
                "network_reachability": net_state,
                "literature_cache_dir": lit_dir.resolve(),
                "repos_cache_dir": repos_dir.resolve(),
                "dossier_path": dossier_path,
            },
            dossier_path=dossier_path,
            evidence_paths=tuple(merged_evidence),
            register_lines=tuple(register_lines),
        )
        async with self._steering_lock:
            self.checkpoint.pending_wake_reasons.clear()
            seen_nodes = set(self.checkpoint.processed_node_ids)
            if outcome.approved:
                for nid in clean_batch:
                    self.checkpoint.failed_node_attempts.pop(nid, None)
                    if nid not in seen_nodes:
                        self.checkpoint.processed_node_ids.append(nid)
                        seen_nodes.add(nid)
            else:
                for nid in clean_batch:
                    attempts = self.checkpoint.failed_node_attempts.get(nid, 0) + 1
                    if attempts >= _MAX_UNAPPROVED_CURATION_ATTEMPTS:
                        self.checkpoint.failed_node_attempts.pop(nid, None)
                        if nid not in seen_nodes:
                            self.checkpoint.processed_node_ids.append(nid)
                            seen_nodes.add(nid)
                        logger.warning(
                            "Advancing live knowledge watermark past #{} after {} unapproved curation attempts.",
                            nid,
                            attempts,
                        )
                    else:
                        self.checkpoint.failed_node_attempts[nid] = attempts

            seen_sigs = set(self.checkpoint.scouted_trigger_signatures)
            for sig in active_scout.trigger_signatures:
                if sig not in seen_sigs:
                    self.checkpoint.scouted_trigger_signatures.append(sig)
                    seen_sigs.add(sig)

            if active_scout.explicit_focuses:
                consumed = set(active_scout.explicit_focuses)
                self.checkpoint.pending_scout_focuses = [
                    foc
                    for foc in self.checkpoint.pending_scout_focuses
                    if normalize_scout_focus(foc) not in consumed
                ]
            self.save_checkpoint()
        await self.rotate_lead_if_needed(agent)
        return outcome


# ------------------------------------------------------------------
# Pure proactive scouting trigger & signature deduplication helpers
# ------------------------------------------------------------------


def normalize_scout_focus(raw_focus: str | None) -> str:
    """Collapse whitespace on an explicit blind-spot scouting focus string."""
    if not raw_focus:
        return ""
    return " ".join(str(raw_focus).strip().split())


def scout_focus_signature(focus: str) -> str:
    """Compute a deterministic deduplication signature for an explicit `knowledge_scout_focus`."""
    cleaned = normalize_scout_focus(focus).lower()
    digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:12]
    return f"focus:{digest}"


def evaluate_proactive_scout_plan(
    *,
    target_session_dir: Path,
    items: Sequence[ExplorationItem],
    interval: int,
    impasse_streak: int,
    network_reachability: str,
    scouted_signatures: Sequence[str],
    pending_focuses: Sequence[str] = (),
    workflow_name: str = "",
    allow_automatic_triggers: bool = True,
) -> ProactiveScoutPlan:
    """Evaluate bounded, signature-deduplicated proactive scouting triggers without disk mutation.

    Enforces Iron Guardrail 1 (zero unbounded token burn):
        1. Explicit `pending_focuses` (`Watchdog` or `Coordinator` `knowledge_scout_focus`) fire
           at most once per unique normalized focus signature (`focus:<sha1>`).
        2. Automatic external triggers fire strictly when `allow_automatic_triggers` is `True`,
           `interval > 0`, `network_reachability == "open"`, and
           `not read_no_external_benchmarks_confirmed(...)`:
           - Trigger S1 (`opening_profile`): fires at most once on Task-layer sessions after
             `shared/target_profile.md` lands when this session's established primary cache
             coverage (`list_cached_corpus_entries` unpacked/cloned during this session or
             explicitly read/cited as a structured primary source by this session) has fewer than
             4 primary items.
           - Trigger S2 (`impasse:...` / `closed_door:...`): fires at most once per layer-aligned
             stagnation or closed-door streak bucket relative to the active mature anchor count.
    """
    seen_sigs = set(scouted_signatures)
    signatures: list[str] = []
    descriptions: list[str] = []
    explicit_focuses: list[str] = []

    for raw_focus in pending_focuses:
        cleaned = normalize_scout_focus(raw_focus)
        if not cleaned:
            continue
        sig = scout_focus_signature(cleaned)
        if sig in seen_sigs or sig in signatures:
            continue
        signatures.append(sig)
        explicit_focuses.append(cleaned)
        descriptions.append(f"explicit blind-spot focus (`{sig}`): {cleaned}")

    if not allow_automatic_triggers or interval <= 0 or network_reachability != "open":
        return ProactiveScoutPlan(
            trigger_signatures=tuple(signatures),
            trigger_descriptions=tuple(descriptions),
            explicit_focuses=tuple(explicit_focuses),
        )

    resolved_session = target_session_dir.expanduser().resolve()
    if read_no_external_benchmarks_confirmed(resolved_session):
        return ProactiveScoutPlan(
            trigger_signatures=tuple(signatures),
            trigger_descriptions=tuple(descriptions),
            explicit_focuses=tuple(explicit_focuses),
        )

    resolved_wf, session_ext_refs = resolve_session_workflow_and_external_refs(
        resolved_session,
        workflow_name=workflow_name,
    )
    profile_path = resolved_session / "shared" / "target_profile.md"
    if (
        resolved_wf not in ("forersi-maintain", "rsi-default")
        and OPENING_PROFILE_SCOUT_SIGNATURE not in seen_sigs
        and OPENING_PROFILE_SCOUT_SIGNATURE not in signatures
        and profile_path.is_file()
    ):
        session_primary_count, global_cache_count = _count_session_primary_cache_coverage(
            resolved_session,
            profile_path=profile_path,
        )
        if session_primary_count < _OPENING_PRIMARY_CACHE_SPARSE_LIMIT:
            signatures.append(OPENING_PROFILE_SCOUT_SIGNATURE)
            descriptions.append(
                f"opening post-`target_profile.md` blind-spot scout "
                f"(session primary items={session_primary_count}, "
                f"global cache items={global_cache_count})"
            )

    if items:
        eff_impasse = max(1, int(impasse_streak))
        stagnation_step = max(eff_impasse, int(interval))
        mature_count = sum(
            1 for it in items if it.exploration_id != BASELINE_ID and it.status == "mature"
        )
        closed_streak = count_trailing_closed_door_candidates(
            items,
            session_external_refs=session_ext_refs,
            no_external_benchmarks=False,
            workflow_name=resolved_wf,
        )
        if closed_streak >= eff_impasse:
            closed_bucket = closed_streak // eff_impasse
            closed_sig = f"closed_door:m{mature_count}:b{closed_bucket}"
            if closed_sig not in seen_sigs and closed_sig not in signatures:
                signatures.append(closed_sig)
                descriptions.append(
                    f"closed-door zero-external-source streak (`{closed_streak}` trailing candidates, `{closed_sig}`)"
                )

        landmarks = read_reference_landmarks(resolved_session)
        stagnant_streak = compute_settled_since_primary_advance(
            items,
            landmarks=landmarks,
            workflow_name=resolved_wf,
        )
        if stagnant_streak >= stagnation_step:
            stagnant_bucket = stagnant_streak // stagnation_step
            stagnant_sig = f"impasse:m{mature_count}:b{stagnant_bucket}"
            if stagnant_sig not in seen_sigs and stagnant_sig not in signatures:
                signatures.append(stagnant_sig)
                descriptions.append(
                    f"frontier stagnation streak (`{stagnant_streak}` settled candidates without primary advance, `{stagnant_sig}`)"
                )

    return ProactiveScoutPlan(
        trigger_signatures=tuple(signatures),
        trigger_descriptions=tuple(descriptions),
        explicit_focuses=tuple(explicit_focuses),
    )


def _resolve_session_birth_mtime_ns(
    session_dir: Path,
    *,
    dedicated_session_cache: bool,
) -> int:
    """Resolve the filesystem nanosecond birth watermark of `session_dir`."""
    runtime_dir = session_dir / WorkflowConfig.RUNTIME_DIR_NAME
    runtime_markers = (
        runtime_dir / WorkflowConfig.SESSION_RECORD_NAME,
        runtime_dir / TASK_DIR_NAME / "revision_1.json",
    )
    marker_ns: list[int] = []
    for marker in runtime_markers:
        if marker.is_file():
            with suppress(OSError):
                marker_ns.append(marker.stat().st_mtime_ns)
    if marker_ns:
        return min(marker_ns)
    if dedicated_session_cache:
        return 0
    fallback_ns: list[int] = []
    for cand in (session_dir, session_dir / "shared"):
        if cand.exists():
            with suppress(OSError):
                st = cand.stat()
                birth_sec = getattr(st, "st_birthtime", None)
                if isinstance(birth_sec, (int, float)) and birth_sec > 0:
                    fallback_ns.append(int(birth_sec * 1_000_000_000))
                else:
                    fallback_ns.append(st.st_ctime_ns)
    return min(fallback_ns) if fallback_ns else 0


def _collect_session_cache_read_tokens(session_dir: Path) -> set[str]:
    """Collect lowercase `cache/` entry tokens opened in `session_dir` member transcripts."""
    tokens: set[str] = set()
    with suppress(OSError):
        for wg_name, ag_name in discover_saved_members(session_dir):
            for tx_file in list_saved_member_transcript_files(session_dir, wg_name, ag_name):
                cursor = _SESSION_TRANSCRIPT_SCANNER.advance_transcript_cursor(tx_file)
                for raw_cache in cursor.cache_sources_read:
                    clean_low = raw_cache.strip().lower()
                    if clean_low:
                        tokens.add(clean_low)
                        tokens.add(clean_low.split("/", 1)[-1])
    return tokens


def _entry_latest_touch_ns(entry: Path) -> int:
    """Return the latest filesystem `st_mtime_ns` across `entry` and any `.git`/`FETCH_HEAD` markers."""
    stamps: list[int] = []
    for candidate in (entry, entry / ".git", entry / ".git" / "FETCH_HEAD"):
        with suppress(OSError):
            if candidate.exists():
                stamps.append(candidate.stat().st_mtime_ns)
    return max(stamps) if stamps else 0


def _strip_cache_entry_extension(raw_name: str) -> str:
    """Strip common archive or document suffixes while preserving dotted arXiv IDs."""
    stripped = raw_name.removesuffix(".git")
    for archive_ext in (".tar.gz", ".tar.bz2", ".tar.xz"):
        if stripped.endswith(archive_ext) and len(stripped) > len(archive_ext) + 3:
            return stripped.removesuffix(archive_ext)
    dot_idx = stripped.rfind(".")
    if dot_idx >= 4 and stripped[dot_idx + 1 :].isalpha():
        return stripped[:dot_idx]
    return stripped


def _is_cache_entry_referenced_by_session(
    entry: Path,
    *,
    cache_bucket: str,
    profile_low: str,
    landmark_sources_low: tuple[str, ...],
    cache_read_tokens: set[str],
) -> bool:
    """Return `True` when a pre-session warm `SharedCache` entry was genuinely read or cited as a structured primary source.

    Avoids matching bare single-word framework names (such as `pytorch`, `triton`, `sglang`,
    `vllm`, or `cutlass`) against natural-language prose in `shared/target_profile.md` so warm
    host caches never mask a zero-research session.
    """
    raw_name = entry.name.strip().lower()
    if not raw_name:
        return False
    stripped = _strip_cache_entry_extension(raw_name)

    transcript_keys = {
        raw_name,
        stripped,
        f"{cache_bucket}/{raw_name}",
        f"{cache_bucket}/{stripped}",
    }
    if any(
        key in cache_read_tokens
        or any(read_tok == key or read_tok.endswith(f"/{key}") for read_tok in cache_read_tokens)
        for key in transcript_keys
        if len(key) >= 3
    ):
        return True

    structured_tokens: set[str] = {
        f"cache/{cache_bucket}/{raw_name}",
        f"cache/{cache_bucket}/{stripped}",
        str(entry.resolve()).lower(),
    }
    if "__" in stripped:
        owner, repo = stripped.split("__", 1)
        if owner and repo:
            structured_tokens.add(stripped)
            structured_tokens.add(f"{owner}/{repo}")
    if cache_bucket == "literature":
        arxiv_cand = stripped.removeprefix("arxiv_").removeprefix("arxiv-")
        if _ARXIV_ID_RE.match(arxiv_cand):
            structured_tokens.add(arxiv_cand)
        else:
            if raw_name != stripped and len(raw_name) >= 8:
                structured_tokens.add(raw_name)
            delim_count = stripped.count("_") + stripped.count("-")
            if delim_count >= 2 and len(stripped) >= 16:
                structured_tokens.add(stripped)

    repo_url_re = (
        re.compile(rf"github\.com/[a-z0-9_.-]+/{re.escape(stripped)}(?:$|[/?#.\s)`\"',;])")
        if cache_bucket == "repos" and len(stripped) >= 3
        else None
    )

    for src_low in landmark_sources_low:
        if (
            src_low in transcript_keys
            or any(tok in src_low for tok in structured_tokens)
            or (repo_url_re is not None and repo_url_re.search(src_low) is not None)
        ):
            return True

    return any(tok in profile_low for tok in structured_tokens) or (
        repo_url_re is not None and repo_url_re.search(profile_low) is not None
    )


def _count_session_primary_cache_coverage(
    session_dir: Path,
    *,
    profile_path: Path,
) -> tuple[int, int]:
    """Return `(session_established_primary_items, total_global_cache_items)` via `list_cached_corpus_entries`."""
    lit_dir, repos_dir = resolve_cache_subdirs(session_dir)
    lit_entries, repo_entries = list_cached_corpus_entries(
        literature_dir=lit_dir,
        repos_dir=repos_dir,
    )
    tagged_entries = (
        *(("literature", entry) for entry in lit_entries),
        *(("repos", entry) for entry in repo_entries),
    )
    if not tagged_entries:
        return 0, 0

    dedicated_cache = any(
        cdir.exists() and cdir.resolve().is_relative_to(session_dir)
        for cdir in (lit_dir, repos_dir)
    )
    birth_ns = _resolve_session_birth_mtime_ns(
        session_dir,
        dedicated_session_cache=dedicated_cache,
    )
    profile_low = ""
    with suppress(OSError):
        profile_low = profile_path.read_text(encoding="utf-8", errors="replace").lower()
    landmarks = read_reference_landmarks(session_dir)
    landmark_sources_low = tuple(
        src.strip().lower().replace("\\", "/").rstrip("/")
        for lm in landmarks
        if (src := lm.source_ref) and src.strip()
    )
    cache_reads = _collect_session_cache_read_tokens(session_dir)

    session_count = 0
    for bucket, entry in tagged_entries:
        if _entry_latest_touch_ns(entry) >= birth_ns or _is_cache_entry_referenced_by_session(
            entry,
            cache_bucket=bucket,
            profile_low=profile_low,
            landmark_sources_low=landmark_sources_low,
            cache_read_tokens=cache_reads,
        ):
            session_count += 1
    return session_count, len(tagged_entries)
