# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workgroup containers that manage collaborating agent sessions within a workflow."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage_store import (
    next_seat_member_name,
    parse_member_seat_and_generation,
)
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.shared_docs import MESSAGES_DIR_NAME
from forersi.workflow_runtimes.step_tools import (
    InboxMessage,
    coalesce_inbox_messages,
    is_direct_oversight_sender,
    strip_self_speaker_prefix,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "InboxNoticeCheckpoint",
    "Workgroup",
    "Workgroups",
]

_ADDRESSED_MEMBER_TOKEN_RE = re.compile(
    r"(?:[a-z0-9_-]+/)?"
    r"((?:explorer|experimenter|maintainer|curator|watchdog|auditor|supervisor|checker)(?:-\d+)+)",
    flags=re.IGNORECASE,
)
_LEADING_SALUTATION_RE = re.compile(
    r"^\s*(?P<salutation>"
    r"(?:@?(?:slot-\d+\s*(?:/|\s+)\s*)?"
    r"(?:[a-z0-9_-]+/)?"
    r"(?:explorer|experimenter|maintainer|curator|watchdog|auditor|supervisor|checker)(?:-\d+)+"
    r"(?:\s*(?:[、,/&]|and|与|及|和)\s*"
    r"@?(?:slot-\d+\s*(?:/|\s+)\s*)?"
    r"(?:[a-z0-9_-]+/)?"
    r"(?:explorer|experimenter|maintainer|curator|watchdog|auditor|supervisor|checker)(?:-\d+)+)*)"
    r")\s*[:：,，]\s*",
    flags=re.IGNORECASE,
)
_WORKER_BROADCAST_RE = re.compile(
    r"(?:"
    r"通报全队|全体队友|各位队友|全队广播|队友请注意|"
    r"供各席位|各席位协同|别的席位别再|其他席位别再|"
    r"省得后面再有人|凡是预算里还挂着|通报[0-9一二三四五六七八九十两]+条最新进展|"
    r"\bteam-wide\s+broadcast\b|\bbroadcast\s+to\s+all\b|\ball\s+teammates\b"
    r")",
    flags=re.IGNORECASE,
)


class InboxNoticeCheckpoint(BaseModel):
    """Unread workflow, Watchdog, or Supervisor notice persisted for an agent's next turn on resume."""

    model_config = ConfigDict(extra="forbid")

    sender: str = "workflow"
    message: str
    coalesce_key: str | None = None


class Workgroup:
    """Own the collaborating agent instances belonging to one logical workgroup."""

    def __init__(
        self,
        workgroup_name: str,
        *,
        saved_agent_names: Mapping[str, str] | None = None,
        saved_member_names: Sequence[str] = (),
        messages_directory: Path | None = None,
    ) -> None:
        """Bind `workgroup_name`, optional saved resume member names, and `shared/messages/` root."""
        self.workgroup_name = workgroup_name
        self.saved_agent_names: dict[str, str] = dict(saved_agent_names or {})
        self.saved_member_names: list[str] = list(dict.fromkeys(saved_member_names))
        self.messages_directory: Path | None = messages_directory
        self.agents: dict[str, BaseAgent] = {}
        self.retired_records: dict[str, tuple[Path, ...]] = {}
        self.saved_inboxes: dict[str, list[InboxMessage]] = {}

    def member[AgentT: BaseAgent](self, role: type[AgentT]) -> AgentT:
        """Return the active member of `role` in a workgroup with one instance per role."""
        (member,) = (agent for agent in self.agents.values() if isinstance(agent, role))
        return member

    def members_of_role[AgentT: BaseAgent](self, role: type[AgentT]) -> list[AgentT]:
        """Return active and dormant members of `role` currently registered in this workgroup."""
        return [agent for agent in self.agents.values() if isinstance(agent, role)]

    def peek_saved_member_name(self, role_prefix: str) -> str | None:
        """Return the earliest unused saved member name matching `role_prefix` without removing it."""
        for candidate in self.saved_member_names:
            if candidate in self.agents:
                continue
            if parse_member_seat_and_generation(candidate)[0] == role_prefix:
                return candidate
        return None

    def allocate_successor_member_name(self, prior_name: str) -> str:
        """Return the next seat-preserving successor name (`explorer-9` -> `explorer-9-2`)."""
        retired_short = {
            full_key.partition("/")[2] or full_key for full_key in self.retired_records
        }
        occupied = {
            *self.agents.keys(),
            *self.saved_member_names,
            *self.saved_agent_names.values(),
            *retired_short,
        }
        return next_seat_member_name(prior_name, occupied)

    def consume_saved_member_name(self, agent_name: str) -> None:
        """Remove `agent_name` from `self.saved_member_names` once member startup succeeds."""
        if agent_name in self.saved_member_names:
            self.saved_member_names.remove(agent_name)

    def _should_keep_saved_notice(
        self,
        agent_name: str,
        entry: Mapping[str, object],
    ) -> bool:
        """Keep oversight/system notices and verified 1-to-1 worker mail while dropping legacy broadcasts."""
        raw_message = str(entry.get("message") or "").strip()
        if not raw_message:
            return False
        raw_key = entry.get("coalesce_key")
        if isinstance(raw_key, str) and raw_key.strip():
            return True
        sender = str(entry.get("sender") or "workflow").strip()
        if is_direct_oversight_sender(sender):
            return True
        return _is_point_to_point_worker_notice_for_seat(
            workgroup_name=self.workgroup_name,
            agent_name=agent_name,
            sender=sender,
            message=raw_message,
            messages_directory=self.messages_directory,
        )

    def pop_saved_inbox(
        self,
        agent_name: str,
        *,
        role_prefix: str | None = None,
        extra_reserved_names: Sequence[str] = (),
    ) -> list[InboxMessage]:
        """Pop unread inbox notices for `agent_name`, falling back to retired same-role failover buffers."""
        if saved := self.saved_inboxes.pop(agent_name, None):
            return [m for m in saved if self._should_keep_saved_notice(agent_name, m)]
        if not role_prefix or not self.saved_inboxes:
            return []
        if not (agent_name == role_prefix or agent_name.startswith(f"{role_prefix}-")):
            return []
        reserved_names = {
            *self.agents.keys(),
            *self.saved_member_names,
            *self.saved_agent_names.values(),
            *extra_reserved_names,
        }
        _, target_seat, _ = parse_member_seat_and_generation(agent_name)
        for candidate_name in tuple(self.saved_inboxes):
            if candidate_name in reserved_names:
                continue
            cand_prefix, cand_seat, _ = parse_member_seat_and_generation(candidate_name)
            if cand_prefix != role_prefix:
                continue
            cross_seat = cand_seat >= 1 and target_seat >= 1 and cand_seat != target_seat
            orphaned = self.saved_inboxes.pop(candidate_name, None)
            if not orphaned:
                continue
            eligible = [
                item
                for item in orphaned
                if (
                    (
                        bool(str(item.get("coalesce_key") or "").strip())
                        or is_direct_oversight_sender(str(item.get("sender") or "workflow"))
                    )
                    if cross_seat
                    else self._should_keep_saved_notice(agent_name, item)
                )
            ]
            if eligible:
                return eligible
        return []

    def stash_saved_inbox(
        self,
        agent_name: str,
        messages: Sequence[InboxMessage],
        *,
        prepend: bool = False,
    ) -> None:
        """Preserve and coalesce unread inbox notices for `agent_name` across replacement or resume."""
        cleaned: list[InboxMessage] = []
        for entry in messages:
            if not self._should_keep_saved_notice(agent_name, entry):
                continue
            item: InboxMessage = {
                "sender": str(entry["sender"]),
                "message": str(entry["message"]),
            }
            raw_key = entry.get("coalesce_key")
            if isinstance(raw_key, str) and raw_key.strip():
                item["coalesce_key"] = raw_key.strip()
            cleaned.append(item)
        if not cleaned:
            return
        existing = self.saved_inboxes.get(agent_name, [])
        combined = [*cleaned, *existing] if prepend else [*existing, *cleaned]
        self.saved_inboxes[agent_name] = coalesce_inbox_messages(
            combined,
            max_messages=BaseAgent.MAX_INBOX_MESSAGES,
        )

    async def start_members(
        self,
        workflow: BaseWorkflow,
        agents: Sequence[type[BaseAgent]],
        *,
        workspace_id: str,
    ) -> None:
        """Launch `agents` concurrently via `AgentScheduler`, rolling back this batch on failure.

        Startup flow:
            spawn create_agent task per role --> all ready: keep members in self.agents
                                             +-> error/cancel: discard_member on started batch --> raise
        """
        starts: list[asyncio.Task[BaseAgent]] = []
        try:
            async with asyncio.TaskGroup() as startup:
                for role in agents:
                    task = startup.create_task(
                        workflow.agent_scheduler.create_agent(
                            agent_class=role,
                            workgroup=self,
                            workflow=workflow,
                            workspace_id=workspace_id,
                            is_entry_agent=False,
                        )
                    )
                    starts.append(task)
            for task in starts:
                task.result()
        except BaseException:
            async with AsyncExitStack() as cleanup:
                for task in starts:
                    if not task.cancelled() and task.exception() is None:
                        cleanup.push_async_callback(self.discard_member, task.result())
            raise

    def has_active_members(self, roles: Sequence[type[BaseAgent]] = ()) -> bool:
        """Return whether every required role (or existing member) is live and non-dormant."""
        if roles:
            return all(
                any(
                    isinstance(agent, role) and not agent.state.is_terminal
                    for agent in self.agents.values()
                )
                for role in roles
            )
        return bool(self.agents) and all(
            not agent.state.is_terminal for agent in self.agents.values()
        )

    async def reactivate_members(self, workflow: BaseWorkflow) -> bool:
        """Reactivate dormant `RETIRED` or quota-recovered `is_paused_like` members in place."""
        await self.discard_failed_members()
        for agent in tuple(self.agents.values()):
            if agent.agent_runtime.closed:
                await self.discard_member(agent)
                continue
            if (
                agent.state == AgentState.RETIRED
                and not await workflow.agent_scheduler.reactivate_agent(agent)
            ):
                await self.discard_member(agent)
            elif agent.state.is_paused_like and not workflow.standby:
                cfg = agent.agent_runtime.agent_config
                if not workflow.agent_scheduler.is_pair_exhausted(
                    canonical_harness_name(cfg.harness),
                    cfg.model,
                ):
                    await agent.set_state(agent.idle_state)
        return self.has_active_members()

    async def close_members(self) -> None:
        """Close all active members concurrently and retain their transcript paths."""
        members = tuple(self.agents.values())
        if not members:
            return
        results = await asyncio.gather(
            *(self.discard_member(agent) for agent in members),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def discard_member(
        self,
        agent: BaseAgent,
        *,
        forget_saved_name: bool = False,
    ) -> None:
        """Close `agent`, archive its conversation transcript paths, and remove it from `self.agents`."""
        if forget_saved_name:
            if self.saved_agent_names.get(agent.role_name) == agent.agent_name:
                self.saved_agent_names.pop(agent.role_name, None)
            if agent.agent_name in self.saved_member_names:
                self.saved_member_names.remove(agent.agent_name)
        prior_files = agent.agent_runtime.conversation_files()
        try:
            await agent.close()
        finally:
            if unread := agent.take_inbox():
                self.stash_saved_inbox(agent.agent_name, unread, prepend=True)
            key = agent.get_full_name()
            current_files = agent.agent_runtime.conversation_files() or prior_files
            self.retired_records[key] = tuple(
                dict.fromkeys((*self.retired_records.get(key, ()), *current_files))
            )
            self.agents.pop(agent.agent_name, None)

    async def discard_failed_members(self) -> list[BaseAgent]:
        """Close and remove any `FAILED` members, assigning seat-preserving successor names."""
        failed = [agent for agent in self.agents.values() if agent.state == AgentState.FAILED]
        if not failed:
            return []
        successor_by_role: dict[str, str] = {}
        for agent in failed:
            if self.saved_agent_names.get(agent.role_name) == agent.agent_name:
                successor_by_role[agent.role_name] = self.allocate_successor_member_name(
                    agent.agent_name
                )
        results = await asyncio.gather(
            *(self.discard_member(agent, forget_saved_name=True) for agent in failed),
            return_exceptions=True,
        )
        for role_key, next_name in successor_by_role.items():
            self.saved_agent_names.setdefault(role_key, next_name)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return failed


class Workgroups(Mapping[str, Workgroup]):
    """Registry of named workgroups owned by a `BaseWorkflow` instance."""

    def __init__(self, workflow: BaseWorkflow) -> None:
        """Create the workflow's `global` workgroup before any agents launch."""
        self.workflow = workflow
        self.workgroup_sequence = 0
        self.global_workgroup = Workgroup(
            workflow.config.GLOBAL_WORKGROUP_NAME,
            messages_directory=self._resolve_messages_directory(),
        )
        self.workgroups_by_name = {self.global_workgroup.workgroup_name: self.global_workgroup}

    def _resolve_messages_directory(self) -> Path | None:
        """Return `<team_root>/shared/messages` so restored worker mail verifies 1-to-1 provenance."""
        with suppress(Exception):
            root_wf = self.workflow.team_root_workflow()
            shared_docs = getattr(root_wf, "shared_docs", None)
            shared_dir = getattr(shared_docs, "directory", None)
            if isinstance(shared_dir, Path):
                return shared_dir / MESSAGES_DIR_NAME
        return None

    def __getitem__(self, workgroup_name: str) -> Workgroup:
        """Return the registered `Workgroup` named `workgroup_name`."""
        return self.workgroups_by_name[workgroup_name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over registered workgroup names in creation order."""
        return iter(self.workgroups_by_name)

    def __len__(self) -> int:
        """Return the number of registered workgroups."""
        return len(self.workgroups_by_name)

    def ensure(
        self,
        workgroup_name: str,
        *,
        saved_agent_names: Mapping[str, str] | None = None,
        saved_member_names: Sequence[str] = (),
    ) -> Workgroup:
        """Return existing `workgroup_name` or register a named role pool / workgroup container."""
        existing = self.workgroups_by_name.get(workgroup_name)
        if existing is not None:
            if existing.messages_directory is None:
                existing.messages_directory = self._resolve_messages_directory()
            if saved_agent_names:
                for role_key, name in saved_agent_names.items():
                    existing.saved_agent_names.setdefault(role_key, name)
            for member_name in saved_member_names:
                if (
                    member_name not in existing.saved_member_names
                    and member_name not in existing.agents
                ):
                    existing.saved_member_names.append(member_name)
            return existing
        created = Workgroup(
            workgroup_name,
            saved_agent_names=saved_agent_names,
            saved_member_names=saved_member_names,
            messages_directory=self._resolve_messages_directory(),
        )
        self.workgroups_by_name[workgroup_name] = created
        return created

    async def create(
        self,
        *,
        workspace_id: str,
        workgroup_name: str | None = None,
        agents: Sequence[type[BaseAgent]] = (),
        saved_agent_names: Mapping[str, str] | None = None,
    ) -> Workgroup:
        """Register a new `Workgroup` (`workgroup-N` by default) and start any requested `agents`."""
        if workgroup_name is None:
            while True:
                self.workgroup_sequence += 1
                workgroup_name = f"workgroup-{self.workgroup_sequence}"
                if workgroup_name not in self.workgroups_by_name:
                    break
        elif workgroup_name in self.workgroups_by_name:
            raise ValueError(f"Workgroup {workgroup_name!r} already exists in this workflow.")

        workgroup = Workgroup(
            workgroup_name,
            saved_agent_names=saved_agent_names,
            messages_directory=self._resolve_messages_directory(),
        )
        self.workgroups_by_name[workgroup_name] = workgroup
        if agents:
            try:
                await workgroup.start_members(self.workflow, agents, workspace_id=workspace_id)
            except BaseException:
                # Keep the group registered if any member failed to close so workflow teardown retries it.
                if not workgroup.agents:
                    del self.workgroups_by_name[workgroup_name]
                raise
        return workgroup

    def snapshot_pending_inboxes(self) -> dict[str, list[InboxNoticeCheckpoint]]:
        """Snapshot unread notices across saved workgroup buffers and live agents for checkpointing."""
        combined_by_member: dict[str, list[InboxMessage]] = {}
        for group in self.values():
            for agent_name, saved_entries in group.saved_inboxes.items():
                valid_saved = [entry for entry in saved_entries if entry.get("message")]
                if valid_saved:
                    key = f"{group.workgroup_name}/{agent_name}"
                    combined_by_member.setdefault(key, []).extend(valid_saved)
            for agent_name, agent in group.agents.items():
                valid_live = [entry for entry in agent.pending_inbox() if entry.get("message")]
                if valid_live:
                    key = f"{group.workgroup_name}/{agent_name}"
                    combined_by_member.setdefault(key, []).extend(valid_live)

        snapshots: dict[str, list[InboxNoticeCheckpoint]] = {}
        for key, raw_entries in combined_by_member.items():
            coalesced = coalesce_inbox_messages(
                raw_entries,
                max_messages=BaseAgent.MAX_INBOX_MESSAGES,
            )
            items = [
                InboxNoticeCheckpoint(
                    sender=str(entry["sender"]),
                    message=str(entry["message"]),
                    coalesce_key=(
                        str(entry["coalesce_key"]).strip()
                        if isinstance(entry.get("coalesce_key"), str)
                        and str(entry["coalesce_key"]).strip()
                        else None
                    ),
                )
                for entry in coalesced
                if entry.get("message")
            ]
            if items:
                snapshots[key] = items
        return snapshots

    def restore_pending_inboxes(
        self,
        pending_inboxes: Mapping[str, Sequence[InboxNoticeCheckpoint]],
    ) -> None:
        """Restore checkpointed unread agent notices into their owning `Workgroup.saved_inboxes`."""
        for full_name, notices in pending_inboxes.items():
            group_name, sep, member_name = full_name.partition("/")
            if not sep or not group_name or not member_name or not notices:
                continue
            group = self.ensure(group_name)
            restored: list[InboxMessage] = []
            for notice in notices:
                item: InboxMessage = {"sender": notice.sender, "message": notice.message}
                if notice.coalesce_key:
                    item["coalesce_key"] = notice.coalesce_key
                restored.append(item)
            group.stash_saved_inbox(member_name, restored)

    def clear_pending_inboxes(self) -> None:
        """Clear saved and live unread agent inbox buffers when a workflow concludes."""
        for group in self.values():
            group.saved_inboxes.clear()
            for agent in group.agents.values():
                agent.clear_pending_inbox()


def _is_point_to_point_worker_notice_for_seat(
    *,
    workgroup_name: str,
    agent_name: str,
    sender: str,
    message: str,
    messages_directory: Path | None = None,
) -> bool:
    """Return whether a persisted worker-sent notice is a genuine 1-to-1 note for `agent_name`."""
    body = strip_self_speaker_prefix(sender, message)
    if not body:
        return False

    target_prefix, target_seat, _ = parse_member_seat_and_generation(agent_name)
    first_line = body.splitlines()[0][:160]
    if salutation_match := _LEADING_SALUTATION_RE.match(first_line):
        addressed_seats = {
            parse_member_seat_and_generation(tok)[:2]
            for tok in _ADDRESSED_MEMBER_TOKEN_RE.findall(salutation_match.group("salutation"))
        }
        if len(addressed_seats) > 1 or (target_prefix, target_seat) not in addressed_seats:
            return False

    if _WORKER_BROADCAST_RE.search(body):
        return False

    if messages_directory is not None and messages_directory.is_dir():
        has_persisted_channels = any(
            (messages_directory / name).exists() for name in ("global.md", "workgroups", "direct")
        )
        if has_persisted_channels:
            direct_dir = messages_directory / "direct"
            if not direct_dir.is_dir():
                return False
            normalized_full = " ".join(message.split())
            normalized_body = " ".join(body.split())
            probes = tuple(dict.fromkeys(p for p in (normalized_full, normalized_body) if p))
            matched_direct = False
            for direct_file in sorted(direct_dir.glob("*.md")):
                stem = direct_file.stem
                if "--" in stem:
                    file_wg, _, file_member = stem.partition("--")
                    if file_wg != workgroup_name:
                        continue
                else:
                    file_member = stem
                cand_prefix, cand_seat, _ = parse_member_seat_and_generation(file_member)
                same_seat = file_member == agent_name or (
                    cand_prefix == target_prefix and cand_seat == target_seat and target_seat >= 1
                )
                if not same_seat:
                    continue
                with suppress(OSError, UnicodeError):
                    channel_norm = " ".join(
                        direct_file.read_text(encoding="utf-8", errors="replace").split()
                    )
                    if any(probe in channel_norm for probe in probes):
                        matched_direct = True
                        break
            if not matched_direct:
                return False

    return True
