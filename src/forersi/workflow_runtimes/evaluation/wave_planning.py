# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Off-lease workspace pre-checks and topology-affinity wave ordering for co-leased batches.

Owns two pure-planning stages executed before holding or mutating active evaluation leases:
  1. `order_wave_candidates_by_affinity`: reorders a co-leased candidate batch to amortize warm
     resident topologies (`hot_reload` -> `warm_reuse` -> largest warm-compatible cluster) while
     enforcing `#0`/tier-0 priority and bounded anti-starvation (`MAX_AFFINITY_BYPASS_COUNT`).
  2. `run_candidate_wave_precheck`: runs `<0.1s` off-lease bidirectional candidate-vs-parent
     workspace diffing (merge-conflict markers, UTF-8/Python AST/JSON syntax, deleted-file
     topology hashing, and contract-driven `hot_reload`/`warm_reuse` classification) followed by
     the optional bounded `contract.precheck_command` JSON hook.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, terminate_process_tree
from forersi.workflow_runtimes.evaluation.ladder import (
    DeterministicEvalContract,
    EvalCommandContext,
    render_deterministic_command,
)
from forersi.workflow_runtimes.evaluation.report import ExecutionMode
from forersi.workflow_runtimes.types import BASELINE_ID

__all__ = [
    "MAX_AFFINITY_BYPASS_COUNT",
    "CandidatePrecheckOutcome",
    "PlannedWaveRun",
    "WaveCandidateDescriptor",
    "order_wave_candidates_by_affinity",
    "run_candidate_wave_precheck",
]

MAX_AFFINITY_BYPASS_COUNT = 4

_MAX_PRECHECK_FILE_BYTES = 2 * 1024 * 1024
_IGNORED_WORKSPACE_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "build",
        "dist",
        "artifacts",
    }
)
_SPEC_EXPLICIT_TOPOLOGY_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?(?:topology|topology_key|service_topology)\s*[:=]\s*`?([A-Za-z0-9._:/-]+)`?",
    re.IGNORECASE,
)
_CONFLICT_MARKER_RE = re.compile(r"^(?:<<<<<<< |=======$|>>>>>>> )", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class CandidatePrecheckOutcome:
    """Result of off-lease static workspace inspection and optional `precheck_command`."""

    ok: bool
    topology_key: str = "default"
    hot_reload_compatible: bool = False
    warm_reuse_compatible: bool = False
    explicit_execution_mode: ExecutionMode | None = None
    bounce_reason: str = ""
    is_infra_fault: bool = False


@dataclass(frozen=True, slots=True)
class WaveCandidateDescriptor:
    """Immutable candidate metadata consumed by `order_wave_candidates_by_affinity`."""

    exploration_id: str
    priority_tier: int
    estimated_seconds: int
    topology_key: str = "default"
    hot_reload_compatible: bool = False
    warm_reuse_compatible: bool = False
    explicit_execution_mode: ExecutionMode | None = None
    affinity_bypasses: int = 0
    arrival_order: int = 0


@dataclass(frozen=True, slots=True)
class PlannedWaveRun:
    """One ordered slot in a topology-affinity wave plan plus bypassed earlier-arriving IDs."""

    exploration_id: str
    planned_execution_mode: ExecutionMode
    topology_key: str
    bypassed_ids: tuple[str, ...] = ()


# ------------------------------------------------------------------
# Primary wave affinity ordering and off-lease candidate pre-check APIs
# ------------------------------------------------------------------


def order_wave_candidates_by_affinity(
    candidates: Sequence[WaveCandidateDescriptor],
    *,
    resident_topology: str | None = None,
    max_affinity_bypasses: int = MAX_AFFINITY_BYPASS_COUNT,
) -> list[PlannedWaveRun]:
    """Order a co-leased candidate batch to amortize warm topologies without starving cold starts.

    Purpose: schedule `#0`/tier-0 runs first, rescue candidates that reached `max_affinity_bypasses`,
        prefer `hot_reload` then `warm_reuse` matches on the resident topology, and otherwise pick
        the highest-priority topology cluster with the most warm-compatible siblings.
    Caller: `DeterministicEvalScheduler._replan_unit_group_wave_order` and external SDK workflows.
    Output and side effects: pure ordering returning `list[PlannedWaveRun]` with `bypassed_ids`
        recorded whenever a later-arriving candidate jumps ahead of an earlier queued candidate.
    Failure invariants: never mutates `candidates`; preserves explicit `warm_reuse`/`hot_reload`
        hints on empty slots (`resident_topology is None`) or matching topologies.
    """
    if not candidates:
        return []

    remaining = list(candidates)
    planned: list[PlannedWaveRun] = []
    cur_topology: str | None = (resident_topology or "").strip() or None
    bypass_cap = max(1, int(max_affinity_bypasses))

    def _reuse_mode(cand: WaveCandidateDescriptor) -> ExecutionMode | None:
        if cur_topology is None or cand.topology_key != cur_topology:
            return None
        if cand.explicit_execution_mode == "cold_start":
            return None
        if cand.explicit_execution_mode in ("hot_reload", "warm_reuse"):
            return cand.explicit_execution_mode
        if cand.hot_reload_compatible:
            return "hot_reload"
        return "warm_reuse" if cand.warm_reuse_compatible else None

    def _emit(chosen: WaveCandidateDescriptor, mode: ExecutionMode, *, jumped: bool) -> None:
        nonlocal cur_topology
        remaining.remove(chosen)
        bypassed = (
            tuple(
                other.exploration_id
                for other in remaining
                if other.exploration_id != BASELINE_ID
                and other.arrival_order < chosen.arrival_order
            )
            if jumped
            else ()
        )
        planned.append(
            PlannedWaveRun(
                exploration_id=chosen.exploration_id,
                planned_execution_mode=mode,
                topology_key=chosen.topology_key,
                bypassed_ids=bypassed,
            )
        )
        cur_topology = chosen.topology_key

    for base_cand in sorted(
        (c for c in remaining if c.exploration_id == BASELINE_ID or c.priority_tier == 0),
        key=lambda c: c.arrival_order,
    ):
        _emit(base_cand, base_cand.explicit_execution_mode or "cold_start", jumped=False)

    while remaining:
        if starved := [c for c in remaining if c.affinity_bypasses >= bypass_cap]:
            lead = min(
                starved, key=lambda c: (c.priority_tier, c.arrival_order, c.estimated_seconds)
            )
            starved_explicit = (
                lead.explicit_execution_mode
                if (cur_topology is None or cur_topology == lead.topology_key)
                else None
            )
            _emit(
                lead,
                _reuse_mode(lead) or starved_explicit or "cold_start",
                jumped=False,
            )
            continue

        if warm_matches := [(rm, c) for c in remaining if (rm := _reuse_mode(c)) is not None]:
            chosen_mode, chosen_cand = min(
                warm_matches,
                key=lambda p: (
                    0 if p[0] == "hot_reload" else 1,
                    p[1].priority_tier,
                    p[1].estimated_seconds,
                    p[1].arrival_order,
                ),
            )
            earliest = min(c.arrival_order for c in remaining)
            _emit(chosen_cand, chosen_mode, jumped=(chosen_cand.arrival_order > earliest))
            continue

        clusters: dict[str, list[WaveCandidateDescriptor]] = {}
        for cand in remaining:
            clusters.setdefault(cand.topology_key, []).append(cand)
        best_topo = min(
            clusters,
            key=lambda tkey: (
                min(c.priority_tier for c in clusters[tkey]),
                -sum(
                    1
                    for c in clusters[tkey]
                    if c.hot_reload_compatible
                    or c.warm_reuse_compatible
                    or c.explicit_execution_mode in ("hot_reload", "warm_reuse")
                ),
                min(c.estimated_seconds for c in clusters[tkey]),
                min(c.arrival_order for c in clusters[tkey]),
            ),
        )
        lead = min(
            clusters[best_topo],
            key=lambda c: (
                c.priority_tier,
                0 if c.explicit_execution_mode == "cold_start" else 1,
                c.estimated_seconds,
                c.arrival_order,
            ),
        )
        lead_mode: ExecutionMode = (
            lead.explicit_execution_mode
            if lead.explicit_execution_mode is not None
            and (cur_topology is None or cur_topology == best_topo)
            else "cold_start"
        )
        earliest = min(c.arrival_order for c in remaining)
        _emit(lead, lead_mode, jumped=(lead.arrival_order > earliest))

    return planned


async def run_candidate_wave_precheck(
    *,
    contract: DeterministicEvalContract,
    session_directory: Path,
    shared_directory: Path,
    item_directory: Path,
    workspace_path: Path | None,
    parent_workspace_path: Path | None,
    exploration_id: str,
    evaluation_mode: str,
    experiment_spec: str | None,
    resident_topology: str | None,
) -> CandidatePrecheckOutcome:
    """Execute `<0.1s` off-lease bidirectional workspace pre-check plus optional `precheck_command`.

    Purpose: bounce broken checkouts (merge markers, invalid UTF-8/Python/JSON, or custom precheck
        failures) off-lease in milliseconds and classify `topology_key` plus `hot_reload` /
        `warm_reuse` compatibility before claiming hardware units.
    Caller: `DeterministicEvalScheduler.run_item_precheck`.
    Output and side effects: read-only static diff in a worker thread, plus an optional bounded
        subprocess for `contract.precheck_command` receiving all `FRSI_*` env vars (with empty
        `FRSI_LEASED_UNITS`).
    Failure invariants: always terminates the spawned pre-check process tree on timeout, exception,
        or task cancellation (falling back to non-blocking `kill()` on repeated cancellation) so
        no orphan child survives.
    """
    if exploration_id == BASELINE_ID:
        return CandidatePrecheckOutcome(
            ok=True,
            topology_key=_extract_spec_topology_key(
                experiment_spec, contract.topology_spec_patterns
            ),
            hot_reload_compatible=False,
            warm_reuse_compatible=contract.supports_warm_reuse,
            explicit_execution_mode="cold_start",
        )

    static_outcome = await asyncio.to_thread(
        _inspect_workspace_changes_and_topology,
        workspace_path,
        parent_workspace_path=parent_workspace_path,
        experiment_spec=experiment_spec,
        contract=contract,
    )
    if not static_outcome.ok or not contract.precheck_command:
        return static_outcome

    resolved_rung = contract.resolve_rung(evaluation_mode)
    command_context = EvalCommandContext.for_item(
        session_directory=session_directory,
        shared_directory=shared_directory,
        item_directory=item_directory,
        workspace_path=workspace_path,
        parent_workspace_path=parent_workspace_path,
        exploration_id=exploration_id,
        evaluation_mode=evaluation_mode,
        leased_units=(),
        resident_topology=resident_topology,
        topology_key=static_outcome.topology_key,
        milestone_file=contract.milestone_file,
        rung_id=resolved_rung.rung_id if resolved_rung is not None else evaluation_mode,
        evaluation_scope=contract.scope_for(evaluation_mode),
    )
    rendered_cmd, env = render_deterministic_command(contract.precheck_command, command_context)
    try:
        proc = await asyncio.create_subprocess_shell(
            rendered_cmd,
            cwd=str(session_directory.resolve()),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=(sys.platform != "win32"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        try:
            async with asyncio.timeout(float(contract.precheck_timeout_seconds)):
                raw_out, _ = await proc.communicate()
        except TimeoutError:
            await terminate_process_tree(proc, timeout=0.5)
            return CandidatePrecheckOutcome(
                ok=False,
                bounce_reason=(
                    f"`precheck_command` timed out after {float(contract.precheck_timeout_seconds):g}s."
                ),
            )
        finally:
            if proc.returncode is None:
                try:
                    await terminate_process_tree(proc, timeout=1.0)
                finally:
                    if proc.returncode is None:
                        with suppress(ProcessLookupError, OSError):
                            proc.kill()
    except OSError as launch_err:
        return CandidatePrecheckOutcome(
            ok=False,
            bounce_reason=f"Failed to launch `precheck_command`: {launch_err}",
            is_infra_fault=True,
        )

    out_text = raw_out.decode("utf-8", errors="replace").strip()
    if (parsed := _parse_precheck_json_output(out_text, static_outcome)) is not None:
        return parsed

    if proc.returncode is not None and proc.returncode != 0:
        tail = " | ".join(ln.strip() for ln in out_text.splitlines() if ln.strip())[-360:]
        return CandidatePrecheckOutcome(
            ok=False,
            bounce_reason=tail or f"`precheck_command` exited with code {proc.returncode}.",
            is_infra_fault=proc.returncode in (126, 127, 255),
        )
    return static_outcome


# ------------------------------------------------------------------
# Private workspace diffing, topology classification, and JSON output helpers
# ------------------------------------------------------------------


def _parse_precheck_json_output(
    out_text: str,
    static_outcome: CandidatePrecheckOutcome,
) -> CandidatePrecheckOutcome | None:
    """Parse the last JSON object line emitted by `precheck_command`, if any."""
    for line in reversed(out_text.splitlines()):
        cand_line = line.strip()
        if not (cand_line.startswith("{") and cand_line.endswith("}")):
            continue
        with suppress(ValueError):
            if isinstance(obj := json.loads(cand_line), dict):
                if infra_msg := str(obj.get("infra_fault") or "").strip():
                    return CandidatePrecheckOutcome(
                        ok=False,
                        bounce_reason=infra_msg,
                        is_infra_fault=True,
                    )
                bounce_msg = str(obj.get("bounce_reason") or "").strip()
                if obj.get("ok") is False or bounce_msg:
                    return CandidatePrecheckOutcome(
                        ok=False,
                        bounce_reason=bounce_msg or "Rejected by `precheck_command`.",
                    )
                raw_mode = obj.get("execution_mode")
                exp_mode: ExecutionMode | None = (
                    raw_mode if raw_mode in ("hot_reload", "warm_reuse", "cold_start") else None
                )
                return CandidatePrecheckOutcome(
                    ok=True,
                    topology_key=str(obj.get("topology_key") or "").strip()
                    or static_outcome.topology_key,
                    hot_reload_compatible=(
                        bool(obj["hot_reload_compatible"])
                        if "hot_reload_compatible" in obj
                        else (exp_mode == "hot_reload" or static_outcome.hot_reload_compatible)
                    ),
                    warm_reuse_compatible=(
                        bool(obj["warm_reuse_compatible"])
                        if "warm_reuse_compatible" in obj
                        else (
                            exp_mode in ("hot_reload", "warm_reuse")
                            or static_outcome.warm_reuse_compatible
                        )
                    ),
                    explicit_execution_mode=exp_mode,
                )
    return None


def _matches_any_glob(rel_posix: str, patterns: Sequence[str]) -> bool:
    target = PurePosixPath(rel_posix)
    return any(target.full_match(pat) for pat in patterns)


def _walk_workspace_files(
    root: Path,
    *,
    explicit_globs: Sequence[str] = (),
) -> dict[str, tuple[Path, os.stat_result]]:
    """Collect regular workspace files without size truncation, honoring explicit dotfile globs."""
    allow_dot_entries = any(
        seg.startswith(".") and seg not in (".", "..")
        for pat in explicit_globs
        for seg in pat.split("/")
    )
    discovered: dict[str, tuple[Path, os.stat_result]] = {}
    for dirpath_str, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if d not in _IGNORED_WORKSPACE_DIRS and (allow_dot_entries or not d.startswith("."))
        ]
        cur_dir = Path(dirpath_str)
        for fname in sorted(filenames):
            fpath = cur_dir / fname
            rel_posix = fpath.relative_to(root).as_posix()
            has_dot_part = fname.startswith(".") or any(
                part.startswith(".") for part in rel_posix.split("/")
            )
            if has_dot_part and not (
                allow_dot_entries and _matches_any_glob(rel_posix, explicit_globs)
            ):
                continue
            with suppress(OSError):
                st = os.lstat(fpath)
                if stat.S_ISREG(st.st_mode):
                    discovered[rel_posix] = (fpath, st)
    return discovered


def _compare_and_hash_large_file(
    cand_file: Path,
    cand_st: os.stat_result,
    parent_entry: tuple[Path, os.stat_result] | None,
    *,
    need_digest: bool,
) -> tuple[bool, bytes]:
    """Compare a `> 2 MiB` file by size and streaming 256 KiB chunks, hashing only when needed."""
    if parent_entry is not None:
        parent_file, parent_st = parent_entry
        if parent_st.st_size == cand_st.st_size:
            if cand_st.st_ino != 0 and (cand_st.st_dev, cand_st.st_ino) == (
                parent_st.st_dev,
                parent_st.st_ino,
            ):
                return False, b""
            hasher = hashlib.sha256() if need_digest else None
            with cand_file.open("rb") as c_stream, parent_file.open("rb") as p_stream:
                while True:
                    c_chunk = c_stream.read(262_144)
                    p_chunk = p_stream.read(262_144)
                    if hasher is not None and c_chunk:
                        hasher.update(c_chunk)
                    if c_chunk != p_chunk:
                        if hasher is not None:
                            while rest := c_stream.read(262_144):
                                hasher.update(rest)
                            return True, hasher.digest()
                        return True, b""
                    if not c_chunk:
                        return False, b""
    if not need_digest:
        return True, b""
    hasher = hashlib.sha256()
    with cand_file.open("rb") as c_stream:
        while chunk := c_stream.read(262_144):
            hasher.update(chunk)
    return True, hasher.digest()


def _inspect_workspace_changes_and_topology(
    workspace_path: Path | None,
    *,
    parent_workspace_path: Path | None,
    experiment_spec: str | None,
    contract: DeterministicEvalContract,
) -> CandidatePrecheckOutcome:
    """Bidirectionally diff candidate vs parent workspace and classify topology purely from `contract`."""
    base_topo = _extract_spec_topology_key(experiment_spec, contract.topology_spec_patterns)
    if workspace_path is None or not workspace_path.is_dir():
        return CandidatePrecheckOutcome(
            ok=True,
            topology_key=base_topo,
            hot_reload_compatible=False,
            warm_reuse_compatible=contract.supports_warm_reuse,
        )

    explicit_globs = (*contract.topology_paths, *contract.hot_reload_paths)
    cand_map = _walk_workspace_files(workspace_path.resolve(), explicit_globs=explicit_globs)
    parent_map = (
        _walk_workspace_files(parent_workspace_path.resolve(), explicit_globs=explicit_globs)
        if parent_workspace_path is not None and parent_workspace_path.is_dir()
        else {}
    )
    deleted_rels = sorted(set(parent_map) - set(cand_map))
    changed_rels: list[str] = []
    changed_digests: dict[str, bytes] = {}

    for rel_posix, (cand_file, cand_st) in sorted(cand_map.items()):
        is_topo_path = bool(
            contract.topology_paths and _matches_any_glob(rel_posix, contract.topology_paths)
        )
        parent_entry = parent_map.get(rel_posix)
        if cand_st.st_size > _MAX_PRECHECK_FILE_BYTES:
            try:
                changed, large_digest = _compare_and_hash_large_file(
                    cand_file,
                    cand_st,
                    parent_entry,
                    need_digest=is_topo_path,
                )
            except OSError:
                continue
            if changed:
                changed_rels.append(rel_posix)
                if is_topo_path:
                    changed_digests[rel_posix] = large_digest
            continue

        try:
            cand_bytes = cand_file.read_bytes()
        except OSError:
            continue
        if parent_entry is not None:
            parent_file, parent_st = parent_entry
            if parent_st.st_size == len(cand_bytes):
                with suppress(OSError):
                    if (
                        cand_st.st_ino != 0
                        and (cand_st.st_dev, cand_st.st_ino) == (parent_st.st_dev, parent_st.st_ino)
                    ) or parent_file.read_bytes() == cand_bytes:
                        continue

        changed_rels.append(rel_posix)
        if is_topo_path:
            changed_digests[rel_posix] = hashlib.sha256(cand_bytes).digest()
        suffix = cand_file.suffix.lower()

        try:
            text_body = cand_bytes.decode("utf-8")
        except UnicodeDecodeError as enc_err:
            if suffix in (".py", ".json"):
                return CandidatePrecheckOutcome(
                    ok=False,
                    bounce_reason=f"Invalid UTF-8 in `{rel_posix}`: {enc_err}",
                )
            continue

        if _CONFLICT_MARKER_RE.search(text_body):
            return CandidatePrecheckOutcome(
                ok=False,
                bounce_reason=f"Unresolved merge conflict marker in `{rel_posix}`.",
            )
        if suffix == ".py":
            try:
                ast.parse(text_body, filename=rel_posix)
            except SyntaxError as syn_err:
                return CandidatePrecheckOutcome(
                    ok=False,
                    bounce_reason=f"Python SyntaxError in `{rel_posix}` line {syn_err.lineno}: {syn_err.msg}",
                )
        elif suffix == ".json":
            try:
                json.loads(text_body)
            except json.JSONDecodeError as json_err:
                return CandidatePrecheckOutcome(
                    ok=False,
                    bounce_reason=f"Invalid JSON in `{rel_posix}` line {json_err.lineno}: {json_err.msg}",
                )

    topo_hasher = hashlib.sha256()
    has_topology_diff = False
    if contract.topology_paths:
        for rel_posix in changed_rels:
            if _matches_any_glob(rel_posix, contract.topology_paths):
                has_topology_diff = True
                topo_hasher.update(f"M:{rel_posix}:".encode())
                topo_hasher.update(changed_digests[rel_posix])
        for rel_posix in deleted_rels:
            if _matches_any_glob(rel_posix, contract.topology_paths):
                has_topology_diff = True
                topo_hasher.update(f"D:{rel_posix}".encode())

    topo_key = (
        f"{base_topo}:topo-{topo_hasher.hexdigest()[:10]}" if has_topology_diff else base_topo
    )
    can_hot_reload = bool(
        contract.supports_hot_reload
        and contract.hot_reload_paths
        and not has_topology_diff
        and not deleted_rels
        and changed_rels
        and all(_matches_any_glob(r, contract.hot_reload_paths) for r in changed_rels)
    )
    can_warm_reuse = bool(contract.supports_warm_reuse and not has_topology_diff)
    return CandidatePrecheckOutcome(
        ok=True,
        topology_key=topo_key,
        hot_reload_compatible=can_hot_reload,
        warm_reuse_compatible=can_warm_reuse,
    )


def _extract_spec_topology_key(experiment_spec: str | None, spec_patterns: Sequence[str]) -> str:
    text = (experiment_spec or "").strip()
    if not text:
        return "default"
    if explicit := _SPEC_EXPLICIT_TOPOLOGY_RE.search(text):
        return explicit.group(1).strip() or "default"
    if not spec_patterns:
        return "default"
    tokens = {
        tok
        for pat in spec_patterns
        for m in re.finditer(pat, text)
        if (tok := " ".join((m.group(1) if m.lastindex else m.group(0)).split()))
    }
    if not tokens:
        return "default"
    return f"spec-{hashlib.sha256('|'.join(sorted(tokens)).encode('utf-8')).hexdigest()[:10]}"
