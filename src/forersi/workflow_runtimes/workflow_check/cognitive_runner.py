# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-2 read-only three-pillar gate runner, cross-layer deduplicator, and elastic `1..N` shard stager."""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.account_profiles import resolve_profile_config_dir
from forersi.agent_runtimes.base_runtime import AgentRuntime
from forersi.agent_runtimes.claude_code.context_window import (
    resolve_claude_effective_compact_tokens,
)
from forersi.agent_runtimes.codex.app_server import (
    configured_codex_model,
    read_codex_effective_config,
    resolve_codex_auto_compact_tokens,
)
from forersi.agent_runtimes.context_window import resolve_auto_compact_tokens
from forersi.agent_runtimes.ephemeral import EphemeralSubagentResult
from forersi.agent_runtimes.pricing import estimate_call_cost
from forersi.config import AgentConfig, CanonicalHarness, Config, ReasoningEffort
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.agent_scheduler import infer_model_family

from .cross_sections import (
    collect_check_context_documents,
    deduplicate_shared_principle_blocks,
    render_core_principles_text,
)
from .models import (
    ContextDocument,
    StateGraphSummary,
    WorkflowCheckBundle,
    WorkflowCognitiveCheckResult,
    format_check_seconds,
    persist_workflow_check_report,
)

__all__ = [
    "DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS",
    "resolve_check_harness",
    "run_workflow_cognitive_check",
]

DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS = 900.0

TASK_HARNESS_RE = re.compile(
    r"(?:--harness\s+|harness\s*[:=]\s*`?|`)(pi|codex|claude|agy|antigravity)\b"
    r"|\b(agy|antigravity)\b",
    re.IGNORECASE,
)
VARIANT_TITLE_RE = re.compile(r"^(.*?\S)\s+\[([^\]]+)\]\s+(\(M\d+\))$")
SANDBOX_PATH_RE = re.compile(r"[^\s`'\"()]+/frsi-wf-check-[^/\s`'\"()]+")
INHERITS_COMMON_PREFIX = "[Inherits Team :: COMMON_SYSTEM (M0)]"
DEFAULT_CHECK_HARNESS_ORDER: tuple[CanonicalHarness, ...] = (
    "pi",
    "antigravity",
    "codex",
    "claude",
)
# Stay >25 KB below Antigravity LanguageServer's 190,000-byte single USER_INPUT message cap.
MAX_INLINE_COGNITIVE_PROMPT_BYTES = 165_000
# Stay strictly below single-call `read_file` limits (800 lines / 46,080 bytes) across all 4 CLIs.
MAX_SHARD_FILE_BYTES = 40_000
MAX_SHARD_FILE_LINES = 740
MAX_CHUNK_BODY_BYTES = 18_500
MAX_CHUNK_BODY_LINES = 345
MIN_SUBSTRING_DEDUP_BYTES = 1_500
_SAFE_WINDOW_TOKEN_CAP = 180_000
_MIN_SAFE_WINDOW_TOKENS = 32_000
_BYTES_PER_SAFE_TOKEN = 2.8
_SUBSESSION_PROMPT_OVERHEAD_BYTES = 24_000
_MAX_PARALLEL_SHARD_SUBSESSIONS = 4


@dataclass(frozen=True, slots=True)
class StagedBundleShard:
    """One read-only (`0o400`) untruncated Markdown volume shard staged inside `isolated_path`."""

    path: Path
    byte_size: int
    line_count: int
    entries: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PreparedCognitiveCheckPayload:
    """Bounded inline prompt paired with zero or more `0o400` read-only overflow shards."""

    prompt: str
    shards: tuple[StagedBundleShard, ...]


async def run_workflow_cognitive_check(
    bundle: WorkflowCheckBundle,
    *,
    config: Config,
    reference_directories: Sequence[Path] = (),
) -> WorkflowCognitiveCheckResult:
    """Run a physically read-only three-pillar `READY`/`BLOCKED` gate check with `1..N` elastic sharding.

    Called by `forersi check` (headless `--detach` mode and `WorkflowCheckApp` background worker).

    Execution flow:
        resolve safe CLI harness & real `effective_auto_compact_tokens`
          --> compute `safe_window_tokens = min(int(effective_auto_compact_tokens * 0.50), 180_000)`
          --> deduplicate outer + inner sections, IR, Def-Use edges, `--task`, and 100% of
              `--reference/shared/*` + `--reference/knowledge_base/*.md`
          +-- total fits in 1 `safe_window_tokens` --> run 1 read-only session (`0o500` sandbox)
          +-- total exceeds 1 `safe_window_tokens` --> partition overflow into `1..N` parallel
                                                       zero-context read-only sub-sessions (`0o400`
                                                       shards), deduct real-time `budget` & `timeout`,
                                                       then synthesize the 3-pillar `READY`/`BLOCKED`
                                                       gate matrix in the main read-only session
          --> aggregate 100% of sub-session + synthesis tokens, rounds, and USD cost
    """
    task_file = config.workflow.task
    if task_file is not None and task_file.is_file():
        task_text = task_file.read_text(encoding="utf-8", errors="replace")
    else:
        task_text = ""

    timeout_seconds = (
        config.timeout if config.timeout is not None else DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS
    )
    raw_model = config.workflow.entry_model
    clean_model = raw_model.strip() if (raw_model and raw_model.strip()) else None
    harness = await resolve_check_harness(config, task_text=task_text)

    if bundle.context_documents:
        context_docs = bundle.context_documents
    else:
        context_docs = collect_check_context_documents(task_file, reference_directories)

    runtime_cls = get_agent_runtime_class(harness)
    binary = await runtime_cls.ensure_installed()
    started_at = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="frsi-check-ro-") as isolated_cwd:
        isolated_path = Path(isolated_cwd).resolve()
        effective_compact_tokens = await _resolve_effective_auto_compact_tokens(
            harness=harness,
            binary=binary,
            requested_model=clean_model,
            cwd=isolated_path,
        )
        safe_window_tokens = max(
            _MIN_SAFE_WINDOW_TOKENS,
            min(int(effective_compact_tokens * 0.50), _SAFE_WINDOW_TOKEN_CAP),
        )
        safe_window_bytes = int(safe_window_tokens * _BYTES_PER_SAFE_TOKEN)
        inline_cap = min(MAX_INLINE_COGNITIVE_PROMPT_BYTES, safe_window_bytes)

        payload = prepare_cognitive_check_payload(
            bundle,
            context_docs,
            shard_directory=isolated_path / "bundle",
            max_inline_bytes=inline_cap,
        )
        total_material_bytes = utf8_len(payload.prompt) + sum(s.byte_size for s in payload.shards)

        if total_material_bytes <= safe_window_bytes:
            extra_dirs: tuple[Path, ...] = (isolated_path,) if payload.shards else ()
            lock_readonly_sandbox_tree(isolated_path)
            try:
                result = await runtime_cls.run_ephemeral_subagent_with_failover(
                    binary,
                    prompt=payload.prompt,
                    cwd=isolated_path,
                    model=clean_model,
                    effort=config.workflow.entry_effort,
                    timeout_seconds=timeout_seconds,
                    extra_directories=extra_dirs,
                    read_only=True,
                    max_cost_usd=config.budget,
                )
            except ToolError as error:
                raise RuntimeError(str(error)) from error
            finally:
                unlock_readonly_sandbox_tree(isolated_path)
            return _finalize_cognitive_check_result(
                bundle=bundle,
                results=(result,),
                fallback_harness=harness,
                fallback_model=clean_model,
                shard_subsessions=0,
                started_at=started_at,
                timeout_seconds=timeout_seconds,
                budget_cap_usd=config.budget,
            )

        # Material exceeds one uncompacted window: remove single-session bundle shards and run
        # `1..N` parallel zero-context read-only shard sub-sessions before main synthesis.
        if (isolated_path / "bundle").exists():
            for stale_file in (isolated_path / "bundle").glob("*"):
                stale_file.unlink(missing_ok=True)
            with suppress(OSError):
                (isolated_path / "bundle").rmdir()

        return await _run_sharded_cognitive_check(
            bundle=bundle,
            context_docs=context_docs,
            runtime_cls=runtime_cls,
            binary=binary,
            harness=harness,
            clean_model=clean_model,
            effort=config.workflow.entry_effort,
            isolated_path=isolated_path,
            safe_window_bytes=safe_window_bytes,
            inline_cap=inline_cap,
            started_at=started_at,
            timeout_seconds=timeout_seconds,
            budget_cap_usd=config.budget,
        )


def _estimate_ephemeral_result_cost(
    result: EphemeralSubagentResult,
    fallback_model: str | None,
) -> tuple[float, bool]:
    """Return `(cost_usd, is_priced)` for one ephemeral CLI invocation."""
    if result.accumulated_cost_usd is not None:
        return result.accumulated_cost_usd, result.is_priced
    return estimate_call_cost(
        result.model or fallback_model,
        input_tokens=result.input_tokens,
        cache_read_tokens=result.cache_read_tokens,
        cache_write_tokens=result.cache_write_tokens,
        output_tokens=result.output_tokens,
        provider_cost_usd=result.provider_cost_usd,
    )


def _finalize_cognitive_check_result(
    *,
    bundle: WorkflowCheckBundle,
    results: Sequence[EphemeralSubagentResult],
    fallback_harness: str,
    fallback_model: str | None,
    shard_subsessions: int,
    started_at: float,
    timeout_seconds: float,
    budget_cap_usd: float | None,
    force_budget_stopped: bool = False,
    final_output: str | None = None,
) -> WorkflowCognitiveCheckResult:
    """Aggregate token, round, and USD usage across `results` and persist the report."""
    elapsed_seconds = max(0.0, time.monotonic() - started_at)
    uncached_in = sum(r.input_tokens for r in results)
    cache_read = sum(r.cache_read_tokens for r in results)
    cache_write = sum(r.cache_write_tokens for r in results)
    total_in = uncached_in + cache_read + cache_write
    total_out = sum(r.output_tokens for r in results)
    total_rounds = sum(r.completed_rounds for r in results)

    total_cost = 0.0
    all_priced = True
    resolved_model = fallback_model
    resolved_harness = fallback_harness
    any_budget_exceeded = force_budget_stopped
    any_timed_out = False

    for item in results:
        resolved_harness = item.harness or resolved_harness
        if item.model:
            resolved_model = item.model
        item_cost, item_priced = _estimate_ephemeral_result_cost(item, fallback_model)
        total_cost += item_cost
        all_priced = all_priced and item_priced
        any_budget_exceeded = any_budget_exceeded or item.budget_exceeded
        any_timed_out = any_timed_out or item.timed_out

    if budget_cap_usd is not None and total_cost > budget_cap_usd:
        any_budget_exceeded = True

    if any_budget_exceeded:
        budget_result = WorkflowCognitiveCheckResult(
            harness=resolved_harness,
            model=resolved_model,
            output="",
            input_tokens=total_in,
            output_tokens=total_out,
            uncached_input_tokens=uncached_in,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cost_usd=total_cost,
            is_priced=all_priced,
            elapsed_seconds=elapsed_seconds,
            completed_rounds=total_rounds,
            shard_subsessions=shard_subsessions,
            budget_stopped=True,
            budget_usd=budget_cap_usd,
        )
        spent_label, cap_label = budget_result.format_budget_pair()
        round_word = "round" if total_rounds == 1 else "rounds"
        budget_body = (
            f"Pre-flight check stopped by the {cap_label} USD budget after "
            f"{total_rounds} completed {round_word} "
            f"(estimated spend: {spent_label}). No three-pillar verdict matrix was produced."
        )
        budget_result = replace(budget_result, output=budget_body)
        saved_path = persist_workflow_check_report(bundle, budget_result)
        return replace(budget_result, report_path=saved_path)

    if any_timed_out:
        raise RuntimeError(
            f"Workflow cognitive check timed out after {format_check_seconds(timeout_seconds)}s "
            f"on `{resolved_harness}`."
        )

    body = (
        final_output.strip()
        if final_output is not None
        else (results[-1].output.strip() if results else "")
    )
    cognitive_result = WorkflowCognitiveCheckResult(
        harness=resolved_harness,
        model=resolved_model,
        output=body,
        input_tokens=total_in,
        output_tokens=total_out,
        uncached_input_tokens=uncached_in,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        cost_usd=total_cost,
        is_priced=all_priced,
        elapsed_seconds=elapsed_seconds,
        completed_rounds=total_rounds,
        shard_subsessions=shard_subsessions,
    )
    saved_path = persist_workflow_check_report(bundle, cognitive_result)
    return replace(cognitive_result, report_path=saved_path)


async def _resolve_effective_auto_compact_tokens(
    *,
    harness: CanonicalHarness,
    binary: Path,
    requested_model: str | None,
    cwd: Path,
) -> int:
    """Query the target check harness and model's real auto-compaction trigger threshold."""
    if harness == "claude":
        profile = resolve_profile_config_dir("claude").resolve()
        return resolve_claude_effective_compact_tokens(
            profile,
            cwd,
            requested_model=requested_model,
            auto_compact_tokens=AgentConfig.AUTO_COMPACT_TOKENS,
        )
    if harness == "codex":
        codex_home = resolve_profile_config_dir("codex")
        native = await read_codex_effective_config(
            binary,
            codex_home=codex_home,
            cwd=cwd,
        )
        return resolve_codex_auto_compact_tokens(
            native,
            codex_home,
            configured_codex_model(native, requested_model),
            auto_compact_tokens=AgentConfig.AUTO_COMPACT_TOKENS,
        )
    if harness == "antigravity":
        raw_override = os.environ.get("AGY_CLI_AUTO_COMPACT_OVERRIDE", "").strip()
        if raw_override.isdigit() and int(raw_override) > 0:
            return int(raw_override)
    return resolve_auto_compact_tokens(requested_model)


async def _run_sharded_cognitive_check(
    *,
    bundle: WorkflowCheckBundle,
    context_docs: Sequence[ContextDocument],
    runtime_cls: type[AgentRuntime],
    binary: Path,
    harness: CanonicalHarness,
    clean_model: str | None,
    effort: ReasoningEffort | None,
    isolated_path: Path,
    safe_window_bytes: int,
    inline_cap: int,
    started_at: float,
    timeout_seconds: float,
    budget_cap_usd: float | None,
) -> WorkflowCognitiveCheckResult:
    """Partition oversized `--reference` & overflow sections into `1..N` read-only sub-sessions."""
    metadata_blocks = build_core_metadata_blocks(bundle, context_documents=context_docs)
    deduped_sections = collect_deduplicated_cross_sections(bundle)
    section_entries: list[tuple[str, str]] = [
        (
            f"[{section_title}]",
            f"### [{section_title}]\n```markdown\n{section_body}\n```",
        )
        for section_title, section_body in deduped_sections.items()
    ]
    shared_entries = build_untruncated_shared_entries(context_docs)

    # Reserve half of `safe_window_bytes` (capped by `inline_cap`) in the main synthesis prompt
    # for metadata + core cross-sections + the N sub-session audit digests.
    synthesis_inline_budget = min(inline_cap, max(80_000, int(safe_window_bytes * 0.65)))
    intro_preview = build_walkthrough_header_block(bundle.workflow_name, has_staged_shards=False)
    running_inline = utf8_len("\n\n".join((intro_preview, *metadata_blocks))) + 36_000

    inline_sections: list[str] = []
    overflow_for_subsessions: list[tuple[str, str]] = []
    spilling = False
    for label, block in section_entries:
        b_len = utf8_len(block) + 2
        if not spilling and running_inline + b_len <= synthesis_inline_budget:
            inline_sections.append(block)
            running_inline += b_len
        else:
            spilling = True
            overflow_for_subsessions.append((label, block))
    overflow_for_subsessions.extend(shared_entries)

    per_worker_byte_budget = max(
        MAX_SHARD_FILE_BYTES,
        safe_window_bytes - _SUBSESSION_PROMPT_OVERHEAD_BYTES,
    )
    worker_entry_groups = _partition_entries_by_window_budget(
        overflow_for_subsessions,
        max_group_bytes=per_worker_byte_budget,
    )
    total_workers = len(worker_entry_groups)
    worker_specs: list[tuple[int, Path, str]] = []
    for worker_idx, entries_group in enumerate(worker_entry_groups, start=1):
        worker_dir = (isolated_path / "sub_bundles" / f"worker_{worker_idx:02d}").resolve()
        worker_shards = stage_overflow_shards(worker_dir, entries_group)
        worker_prompt = _build_shard_subsession_prompt(
            workflow_name=bundle.workflow_name,
            worker_index=worker_idx,
            total_workers=total_workers,
            worker_directory=worker_dir,
            shards=worker_shards,
        )
        worker_specs.append((worker_idx, worker_dir, worker_prompt))

    collected_results: list[EphemeralSubagentResult] = []
    digests_by_worker: dict[int, str] = {}
    spent_so_far = 0.0
    lock_readonly_sandbox_tree(isolated_path)
    try:
        concurrency = 1 if budget_cap_usd is not None else _MAX_PARALLEL_SHARD_SUBSESSIONS
        semaphore = asyncio.Semaphore(concurrency)

        async def run_one_worker(
            w_idx: int,
            w_dir: Path,
            w_prompt: str,
            call_budget: float | None,
            call_timeout: float,
        ) -> tuple[int, EphemeralSubagentResult]:
            async with semaphore:
                res = await runtime_cls.run_ephemeral_subagent_with_failover(
                    binary,
                    prompt=w_prompt,
                    cwd=isolated_path,
                    model=clean_model,
                    effort=effort,
                    timeout_seconds=call_timeout,
                    extra_directories=(w_dir,),
                    read_only=True,
                    max_cost_usd=call_budget,
                )
                return w_idx, res

        if budget_cap_usd is None:
            rem_timeout = timeout_seconds - (time.monotonic() - started_at)
            if rem_timeout <= 0:
                raise RuntimeError(
                    f"Workflow cognitive check timed out after "
                    f"{format_check_seconds(timeout_seconds)}s on `{harness}`."
                )
            try:
                pairs = await asyncio.gather(
                    *(
                        run_one_worker(w_idx, w_dir, w_prompt, None, rem_timeout)
                        for w_idx, w_dir, w_prompt in worker_specs
                    )
                )
            except ToolError as error:
                raise RuntimeError(str(error)) from error
            for w_idx, res in pairs:
                collected_results.append(res)
                if res.timed_out:
                    return _finalize_cognitive_check_result(
                        bundle=bundle,
                        results=collected_results,
                        fallback_harness=harness,
                        fallback_model=clean_model,
                        shard_subsessions=total_workers,
                        started_at=started_at,
                        timeout_seconds=timeout_seconds,
                        budget_cap_usd=None,
                    )
                digests_by_worker[w_idx] = res.output.strip()
        else:
            for w_idx, w_dir, w_prompt in worker_specs:
                rem_budget = budget_cap_usd - spent_so_far
                if rem_budget <= 0:
                    return _finalize_cognitive_check_result(
                        bundle=bundle,
                        results=collected_results,
                        fallback_harness=harness,
                        fallback_model=clean_model,
                        shard_subsessions=total_workers,
                        started_at=started_at,
                        timeout_seconds=timeout_seconds,
                        budget_cap_usd=budget_cap_usd,
                        force_budget_stopped=True,
                    )
                rem_timeout = timeout_seconds - (time.monotonic() - started_at)
                if rem_timeout <= 0:
                    raise RuntimeError(
                        f"Workflow cognitive check timed out after "
                        f"{format_check_seconds(timeout_seconds)}s on `{harness}`."
                    )
                try:
                    _, res = await run_one_worker(w_idx, w_dir, w_prompt, rem_budget, rem_timeout)
                except ToolError as error:
                    raise RuntimeError(str(error)) from error
                collected_results.append(res)
                call_cost, _ = _estimate_ephemeral_result_cost(res, clean_model)
                spent_so_far += call_cost
                if res.budget_exceeded or spent_so_far > budget_cap_usd or res.timed_out:
                    return _finalize_cognitive_check_result(
                        bundle=bundle,
                        results=collected_results,
                        fallback_harness=harness,
                        fallback_model=clean_model,
                        shard_subsessions=total_workers,
                        started_at=started_at,
                        timeout_seconds=timeout_seconds,
                        budget_cap_usd=budget_cap_usd,
                        force_budget_stopped=(res.budget_exceeded or spent_so_far > budget_cap_usd),
                    )
                digests_by_worker[w_idx] = res.output.strip()
    finally:
        unlock_readonly_sandbox_tree(isolated_path)

    rem_timeout = timeout_seconds - (time.monotonic() - started_at)
    if rem_timeout <= 0:
        raise RuntimeError(
            f"Workflow cognitive check timed out after {format_check_seconds(timeout_seconds)}s "
            f"on `{harness}`."
        )
    rem_budget: float | None = None
    if budget_cap_usd is not None:
        rem_budget = budget_cap_usd - spent_so_far
        if rem_budget <= 0:
            return _finalize_cognitive_check_result(
                bundle=bundle,
                results=collected_results,
                fallback_harness=harness,
                fallback_model=clean_model,
                shard_subsessions=total_workers,
                started_at=started_at,
                timeout_seconds=timeout_seconds,
                budget_cap_usd=budget_cap_usd,
                force_budget_stopped=True,
            )

    digest_entries = [
        (
            f"Shard Sub-Session {w_idx}/{total_workers} Audit Ledger",
            f"### Shard Sub-Session {w_idx}/{total_workers} Read-Only Audit Ledger\n"
            f"{digests_by_worker.get(w_idx, '(empty)')}",
        )
        for w_idx in range(1, total_workers + 1)
    ]
    synthesis_dir = (isolated_path / "synthesis_bundle").resolve()
    synthesis_payload = _assemble_synthesis_payload(
        workflow_name=bundle.workflow_name,
        metadata_blocks=metadata_blocks,
        inline_sections=inline_sections,
        digest_entries=digest_entries,
        shard_directory=synthesis_dir,
        max_inline_bytes=inline_cap,
    )
    synth_extra_dirs: tuple[Path, ...] = (synthesis_dir,) if synthesis_payload.shards else ()
    lock_readonly_sandbox_tree(isolated_path)
    try:
        synth_res = await runtime_cls.run_ephemeral_subagent_with_failover(
            binary,
            prompt=synthesis_payload.prompt,
            cwd=isolated_path,
            model=clean_model,
            effort=effort,
            timeout_seconds=rem_timeout,
            extra_directories=synth_extra_dirs,
            read_only=True,
            max_cost_usd=rem_budget,
        )
    except ToolError as error:
        raise RuntimeError(str(error)) from error
    finally:
        unlock_readonly_sandbox_tree(isolated_path)

    collected_results.append(synth_res)
    return _finalize_cognitive_check_result(
        bundle=bundle,
        results=collected_results,
        fallback_harness=harness,
        fallback_model=clean_model,
        shard_subsessions=total_workers,
        started_at=started_at,
        timeout_seconds=timeout_seconds,
        budget_cap_usd=budget_cap_usd,
        final_output=synth_res.output,
    )


def _partition_entries_by_window_budget(
    entries: Sequence[tuple[str, str]],
    *,
    max_group_bytes: int,
) -> list[list[tuple[str, str]]]:
    """Partition `(label, block)` entries into `1..N` sub-session groups within `max_group_bytes`."""
    groups: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    current_bytes = 0
    for label, block in entries:
        entry_bytes = utf8_len(block) + 64
        if current and current_bytes + entry_bytes > max_group_bytes:
            groups.append(current)
            current = []
            current_bytes = 0
        current.append((label, block))
        current_bytes += entry_bytes
    if current or not groups:
        groups.append(current)
    return groups


def _build_shard_subsession_prompt(
    *,
    workflow_name: str,
    worker_index: int,
    total_workers: int,
    worker_directory: Path,
    shards: Sequence[StagedBundleShard],
) -> str:
    """Build a zero-context read-only audit prompt for one parallel shard sub-session."""
    manifest = format_staged_shards_manifest(worker_directory, shards)
    return (
        f"# Read-Only Pre-Flight Shard Audit ({worker_index}/{total_workers} for `{workflow_name}`)\n\n"
        "You are one of the parallel zero-context read-only pre-flight shard auditors for "
        f"`forersi check`. Read every shard listed below under `{worker_directory}` in one "
        "parallel `read` / `read_file` batch before writing anything (no shell, edits, or web).\n\n"
        f"{manifest}\n\n"
        "Return a concise, lossless factual ledger (zero praise prose) covering every file in your "
        "assigned shards:\n"
        "1. `--reference/shared/*` script findings with exact `file:line`: blind-salt or holdout "
        "leakage, lock contention or missing cleanup, crashes on read-only directories, broken "
        "imports, premature global deliverable writes before blind verification, or contradictory "
        "evaluation rules.\n"
        "2. `--reference/knowledge_base/*.md` negative bounds & reusable mechanisms: list already "
        "falsified directions with exact scope/bounds, and flag any article that states a sweeping "
        "ungrounded impossibility ban beyond its tested representation.\n"
        "3. Any assigned workflow prompt cross-section (`[Section Title]`) gaps: missing positive "
        "expectation expansion, missing early fast-probe / `screen` evaluation guidance, two-stage "
        "missed-tool phrasing, or blind-review / oversight bypasses."
    )


def _assemble_synthesis_payload(
    *,
    workflow_name: str,
    metadata_blocks: Sequence[str],
    inline_sections: Sequence[str],
    digest_entries: Sequence[tuple[str, str]],
    shard_directory: Path,
    max_inline_bytes: int,
) -> PreparedCognitiveCheckPayload:
    """Assemble the main three-pillar synthesis prompt from metadata, inline sections, and digests."""
    digest_markdown = "\n\n".join(block for _, block in digest_entries)
    digest_section = (
        "## Parallel Read-Only Shard Sub-Session Audit Ledgers (`100%` of `--reference` & Overflow Shards)\n\n"
        f"{digest_markdown}"
    )
    inline_heading = "## Inline Rendered Cross-Sections (`M0..M3`)"
    parts = [
        build_walkthrough_header_block(workflow_name, has_staged_shards=False),
        *metadata_blocks,
        digest_section,
    ]
    if inline_sections:
        parts.append(f"{inline_heading}\n\n" + "\n\n".join(inline_sections))
    candidate = "\n\n".join(parts)
    if utf8_len(candidate) <= max_inline_bytes:
        return PreparedCognitiveCheckPayload(prompt=candidate, shards=())

    shards = stage_overflow_shards(shard_directory, digest_entries)
    manifest = format_staged_shards_manifest(shard_directory, shards)
    sharded_parts = [
        build_walkthrough_header_block(
            workflow_name,
            has_staged_shards=True,
            shard_directory=shard_directory,
        ),
        *metadata_blocks,
        manifest,
    ]
    if inline_sections:
        kept_inline = list(inline_sections)
        while kept_inline:
            trial = "\n\n".join(
                (*sharded_parts, f"{inline_heading}\n\n" + "\n\n".join(kept_inline))
            )
            if utf8_len(trial) <= max_inline_bytes:
                return PreparedCognitiveCheckPayload(prompt=trial, shards=shards)
            kept_inline.pop()
    return PreparedCognitiveCheckPayload(prompt="\n\n".join(sharded_parts), shards=shards)


async def resolve_check_harness(
    config: Config,
    *,
    task_text: str = "",
) -> CanonicalHarness:
    """Resolve the CLI harness for Layer-2 cognitive walkthrough without silent quota traps.

    Honors explicit `--harness` first; when omitted, prioritizes harnesses explicitly named in
    `--task`, then the native harness of `--model`, then safe defaults (`pi`, `antigravity`)
    ahead of `codex` and `claude`.
    """
    raw_model = config.workflow.entry_model
    clean_model = raw_model.strip() if (raw_model and raw_model.strip()) else None

    if config.workflow.harness is not None:
        harness = canonical_harness_name(config.workflow.harness)
        if not await get_agent_runtime_class(harness).ensure_ephemeral_standby(model=clean_model):
            raise RuntimeError(f"Harness {harness!r} is not installed or signed in on this host.")
        return harness

    ordered_candidates: list[CanonicalHarness] = []

    def append_candidate(raw_name: str) -> None:
        canonical = canonical_harness_name(raw_name)
        if canonical not in ordered_candidates:
            ordered_candidates.append(canonical)

    if task_text:
        for match in TASK_HARNESS_RE.finditer(task_text):
            token = match.group(1) or match.group(2)
            if token:
                append_candidate(token.lower())

    if clean_model:
        lowered_model = clean_model.lower()
        if lowered_model.startswith(
            ("google-ai-ultra/", "google-gemini-cli/", "openai-codex/", "github-copilot/")
        ):
            append_candidate("pi")
        family = infer_model_family("", clean_model)
        if family == "google":
            append_candidate("antigravity")
            append_candidate("pi")
        elif family == "anthropic":
            append_candidate("claude")
        elif family == "openai":
            append_candidate("pi")
            append_candidate("codex")

    append_candidate(AgentConfig.harness)
    for fallback in DEFAULT_CHECK_HARNESS_ORDER:
        append_candidate(fallback)

    for candidate in ordered_candidates:
        runtime_cls = get_agent_runtime_class(candidate)
        if not runtime_cls.supports_ephemeral_subagent:
            continue
        if await runtime_cls.ensure_ephemeral_standby(model=clean_model):
            return candidate

    raise RuntimeError(
        "No signed-in ForeRSI CLI harness available; pass `--static-only` for 0-token checks."
    )


def prepare_cognitive_check_payload(
    bundle: WorkflowCheckBundle,
    context_documents: Sequence[ContextDocument],
    *,
    shard_directory: Path | None = None,
    max_inline_bytes: int = MAX_INLINE_COGNITIVE_PROMPT_BYTES,
) -> PreparedCognitiveCheckPayload:
    """Assemble the Layer-2 walkthrough prompt, staging `<= 40 KB` read-only shards if `> max_inline_bytes`."""
    metadata_blocks = build_core_metadata_blocks(bundle, context_documents)
    deduped_sections = collect_deduplicated_cross_sections(bundle)
    section_entries: list[tuple[str, str]] = [
        (
            f"[{section_title}]",
            f"### [{section_title}]\n```markdown\n{section_body}\n```",
        )
        for section_title, section_body in deduped_sections.items()
    ]
    shared_entries = build_untruncated_shared_entries(context_documents)

    full_inline = assemble_full_inline_prompt(
        workflow_name=bundle.workflow_name,
        metadata_blocks=metadata_blocks,
        section_entries=section_entries,
        shared_entries=shared_entries,
    )
    if shard_directory is None or utf8_len(full_inline) <= max_inline_bytes:
        return PreparedCognitiveCheckPayload(prompt=full_inline, shards=())

    sharded_intro = build_walkthrough_header_block(
        bundle.workflow_name,
        has_staged_shards=True,
        shard_directory=shard_directory,
    )
    prefix_text = "\n\n".join((sharded_intro, *metadata_blocks))
    manifest_reserve_bytes = 12_000
    section_heading = (
        "## Inline Rendered Cross-Sections (`M0..M3`; Remaining Sections in Staged Shards Above)"
    )

    inline_section_blocks: list[str] = []
    overflow_entries: list[tuple[str, str]] = []
    spilling = False
    running_bytes = utf8_len(prefix_text) + utf8_len(section_heading) + manifest_reserve_bytes + 64
    for label, block in section_entries:
        block_bytes = utf8_len(block) + 2
        if not spilling and (running_bytes + block_bytes <= max_inline_bytes):
            inline_section_blocks.append(block)
            running_bytes += block_bytes
        else:
            spilling = True
            overflow_entries.append((label, block))

    overflow_entries.extend(shared_entries)
    if not overflow_entries:
        return PreparedCognitiveCheckPayload(prompt=full_inline, shards=())

    while True:
        shards = stage_overflow_shards(shard_directory, overflow_entries)
        manifest_block = format_staged_shards_manifest(shard_directory, shards)
        candidate_parts = [sharded_intro, *metadata_blocks, manifest_block]
        if inline_section_blocks:
            candidate_parts.append(f"{section_heading}\n\n" + "\n\n".join(inline_section_blocks))
        candidate_prompt = "\n\n".join(candidate_parts)
        if utf8_len(candidate_prompt) <= max_inline_bytes or not inline_section_blocks:
            return PreparedCognitiveCheckPayload(prompt=candidate_prompt, shards=shards)
        # Reclaim one trailing inline cross-section into the staged shards if a large manifest pushed over budget.
        popped_block = inline_section_blocks.pop()
        popped_idx = len(inline_section_blocks)
        popped_label = section_entries[popped_idx][0]
        overflow_entries.insert(0, (popped_label, popped_block))


# ------------------------------------------------------------------
# Prompt header, cross-layer lossless deduplication, and shard staging
# ------------------------------------------------------------------


def build_walkthrough_header_block(
    workflow_name: str,
    *,
    has_staged_shards: bool,
    shard_directory: Path | None = None,
) -> str:
    """Build the three-pillar binary `READY`/`BLOCKED` pre-flight check prompt."""
    intro = (
        f"We are about to launch `{workflow_name}` unattended on a real budget (default $80 per "
        "run), and we need a strict, fair binary pre-flight gate (`READY` vs `BLOCKED`) before "
        "spending compute. Layer 1 already verified template syntax, FastMCP JSON schemas, and "
        "`StateGraph` liveness. Skip praise prose completely and evaluate whether the workflow, "
        "task charter, and any `--reference` assets will drive genuine user-value breakthroughs "
        "or get trapped in false compliance, unsettled loops, oversight waste, or broken handoffs."
    )
    if has_staged_shards and shard_directory is not None:
        sandbox_guidance = (
            "Inline below you have the StateGraph topologies, Python control-loop and Def-Use IR, "
            "FastMCP tool signatures, task specification, any `--reference` lineage snapshot, and "
            "the primary outer prompt cross-sections. The remaining rendered cross-sections and "
            "`--reference/shared/*` + `--reference/knowledge_base/*.md` files are staged "
            f"untruncated in read-only (`0o400`) shards under `{shard_directory}` (each `<= 40 KB` "
            "and `<= 740` lines so one `read` / `read_file` call returns the entire file).\n\n"
            "This sandbox is strictly read-only (no shell, edits, web, or subagents). Read every "
            "shard listed under `## Staged Read-Only Bundle Shards` in one parallel batch first "
            "before writing your verdict."
        )
    else:
        sandbox_guidance = (
            "Everything is provided inline below with zero truncation: StateGraph topologies, "
            "Python control-loop and Def-Use IR, FastMCP tool signatures, rendered prompts "
            "(`M0..M3`), any `--reference` lineage snapshot, the task specification, and any "
            "`--reference/shared/*` + `--reference/knowledge_base/*.md` files. Do not call tools."
        )

    pillars = (
        "Evaluate the setup across three pillars:\n\n"
        "1. `Pillar 1` (Goal Expectation Expansion, Constraint Self-Consistency, Official "
        "Tutorials / Reference Boundaries & Research Reachability):\n"
        "   - Brief user tasks are completely valid: a human writing 3-5 terse sentences with an "
        "$80 budget must NEVER be marked `BLOCKED` for brevity.\n"
        "   - Mark `Pillar 1` `BLOCKED` only when (a) the workflow itself lacks positive "
        "expectation expansion, false-compliance pre-mortem framing, official framework tutorial / "
        "flagship primary-source study before coding, or early ~10-15s probe + `Experimenter` "
        "`screen` guidance; (b) the `--task` file contains internal self-contradictory rules that "
        "block progressive evaluation (for example discouraging early `Experimenter` runs until "
        "full convergence is already reached) or require mutating read-only `--reference` / "
        "test-set paths; or (c) `--reference` ceiling refresh and primary research tool "
        "reachability (`research_search` / `research_fetch_fulltext`) have a broken contract.\n\n"
        "2. `Pillar 2` (Result Progression Trajectory, Unsettled-Loop Governance, Subsystem "
        "Simplicity Ledger & $80 Oversight Economics):\n"
        "   - Stress-test what happens when 75% of an $80 budget ($60) is spent with zero "
        "`mature` promotions or while a worker loops for hours inside one unsettled step: verify "
        "whether first-screen telemetry surfaces subsystem code-footprint growth (preventing "
        "patch-on-patch monolith bloat) and unsettled progress gaps, whether `Watchdog` and "
        "supervisory loops preserve KV cache on routine `observe` turns, whether all roles invoke "
        "their step exit tool at the end of the SAME assistant turn (avoiding two-stage missed-"
        "tool double billing and runaway oversight spend), and whether stalled or parked slots can "
        "be interrupted and redirected cleanly without losing verified work.\n\n"
        "3. `Pillar 3` (Independent Blind-Review Integrity, Closeout & Handoff Contracts, "
        "Loopback Safety & `--reference` Shared Scripts / Knowledge Base):\n"
        "   - Verify fresh zero-context `Checker` isolation (full post-edit modules + upstream/"
        "downstream callers + raw `artifacts/` inspected before author claims, never `git diff` "
        "hunks alone), `on_mature_promoted` / closeout deliverable protection (zero global "
        "deliverable overwrite before blind approval), and 100% of `--reference/shared/*` and "
        "`--reference/knowledge_base/*.md` (checking for blind-salt or holdout leakage, lock "
        "contention, read-only filesystem crashes, broken imports, or ungrounded sweeping "
        "impossibility claims).\n\n"
        "Structure your response in three concise sections (zero praise prose):\n"
        "(A) A binary gate matrix table with exact columns `| Pillar | Verdict | Blocking Reason / Evidence |` "
        "and three rows (`Pillar 1`, `Pillar 2`, `Pillar 3`). Put strictly `READY` or `BLOCKED` in "
        "the Verdict column (`forersi check` parses this table directly: all 3 `READY` exits `0`; "
        "any `BLOCKED` exits `1`).\n"
        "(B) Stress accounting `(B1)`, `(B2)`, `(B3)` for each pillar citing exact `[Section Title]`, "
        "Python `file:line` sites from the IR tables or `--reference/shared/` scripts, and FastMCP "
        "tool parameter names.\n"
        "(C) `## Blocking Fixes` (structural fixes for any `BLOCKED` pillar aimed at state "
        "ownership, first-screen telemetry, positive causal expectations, or physical locks, never "
        "regex bans or single-incident patches) and `## Non-Blocking Advisories` (minor optional "
        "improvements when a pillar is `READY`)."
    )
    return (
        f"# Pre-Flight Three-Pillar Readiness Check (`{workflow_name}`)\n\n"
        f"{intro}\n\n{sandbox_guidance}\n\n{pillars}"
    )


def build_core_metadata_blocks(
    bundle: WorkflowCheckBundle,
    context_documents: Sequence[ContextDocument],
) -> list[str]:
    """Build topology, static advisories, Python control/Def-Use IR, StateGraphs, MCP schemas, and task blocks."""
    inner = bundle.coupled_inner_bundle
    blocks: list[str] = []

    pkg_lines = ["## Loaded Workflow Topology"]
    companion_note = (
        f" (companion sidecars: {', '.join(bundle.companion_workflows)})"
        if bundle.companion_workflows
        else ""
    )
    pkg_lines.append(
        f"- Primary workflow: `{bundle.workflow_name}` (`{bundle.workflow_spec}`){companion_note}"
    )
    if bundle.package_dir is not None:
        pkg_lines.append(f"- Primary package directory: `{bundle.package_dir}`")
    if inner is not None:
        inner_comp = (
            f" (inner companion sidecars: {', '.join(inner.companion_workflows)})"
            if inner.companion_workflows
            else ""
        )
        pkg_lines.append(
            f"- Coupled inner workflow (mounted in same sandbox): "
            f"`{inner.workflow_name}` (`{inner.workflow_spec}`){inner_comp}"
        )
        if inner.package_dir is not None:
            pkg_lines.append(f"- Coupled inner package directory: `{inner.package_dir}`")
    blocks.append("\n".join(pkg_lines))

    merged_advisories = list(
        dict.fromkeys(
            (
                *bundle.advisories,
                *(inner.advisories if inner is not None else ()),
            )
        )
    )
    if merged_advisories:
        advisory_list = "\n".join(f"- {adv}" for adv in merged_advisories)
        blocks.append(f"## Layer-1 Zero-Magic Static Advisories\n{advisory_list}")

    if bundle.role_lifecycles or bundle.wakeup_subscriptions or bundle.artifact_dataflows:
        blocks.append(format_orchestration_ir_markdown(bundle))

    all_graphs: list[tuple[str, StateGraphSummary]] = [
        (bundle.workflow_name, g) for g in bundle.state_graphs
    ]
    if inner is not None:
        all_graphs.extend((f"inner:{inner.workflow_name}", g) for g in inner.state_graphs)
    if all_graphs:
        graph_lines = ["## StateGraph & Turn-Gate Topology"]
        for owner_tag, graph in all_graphs:
            origin_tag = ", ".join(graph.reset_origins) if graph.reset_origins else "entry"
            kind_tag = "companion sidecar" if graph.is_companion else "primary graph"
            graph_lines.append(
                f"### `[{owner_tag}] {graph.graph_name}` (role `{graph.role_name}`, {kind_tag}, "
                f"reset_origins: `{origin_tag}`)"
            )
            for step in graph.steps:
                exits = ", ".join(f"`{t}`" for t in step.exit_tools) or "none"
                nexts = ", ".join(f"`{n}`" for n in step.allowed_next) or "terminal"
                graph_lines.append(
                    f"- `{step.state}` (template `{step.template}`): "
                    f"exit via {exits} -> allowed_next {nexts} | {step.purpose}"
                )
        blocks.append("\n".join(graph_lines))

    signature_lines = ["## Live Role MCP Tool Signatures"]
    seen_role_schemas: dict[str, tuple[str, Mapping[str, Mapping[str, object]]]] = {}
    append_mcp_signatures(
        signature_lines,
        bundle.workflow_name,
        bundle.mcp_schemas,
        seen_role_schemas=seen_role_schemas,
    )
    if inner is not None:
        append_mcp_signatures(
            signature_lines,
            f"coupled-inner:{inner.workflow_name}",
            inner.mcp_schemas,
            seen_role_schemas=seen_role_schemas,
        )
    blocks.append("\n".join(signature_lines))

    for doc in context_documents:
        if doc.category == "task":
            blocks.append(f"## Task Specification (`{doc.path}`)\n```markdown\n{doc.content}\n```")

    if bundle.reference_snapshots:
        snap_blocks = [snap.format_markdown() for snap in bundle.reference_snapshots]
        blocks.append(
            "## Zero-Touch `--reference` Reality Snapshots (Sandbox Byte-Copy of `lineage.sqlite3` + `-wal`)\n\n"
            + "\n\n".join(snap_blocks)
        )
    return blocks


def collect_deduplicated_cross_sections(bundle: WorkflowCheckBundle) -> dict[str, str]:
    """Merge outer and coupled inner cross-sections with 100% lossless exact & companion deduplication."""
    inner = bundle.coupled_inner_bundle
    combined_sections: dict[str, str] = dict(bundle.cross_sections)
    if inner is not None:
        for inner_title, inner_body in inner.cross_sections.items():
            combined_sections[f"[Inner {inner.workflow_name}] {inner_title}"] = inner_body

    core_principles_text = render_core_principles_text()
    principles_deduped, _ = deduplicate_shared_principle_blocks(
        combined_sections, core_principles_text
    )

    deduped: dict[str, str] = {}
    normalized_sandbox_anchors: dict[str, tuple[str, str]] = {}
    for title, body in principles_deduped.items():
        exact_match = next(
            (prior_title for prior_title, prior_body in deduped.items() if prior_body == body),
            None,
        )
        if exact_match is not None:
            deduped[title] = (
                f"[Verbatim prompt cross-section 100% byte-identical to `[{exact_match}]` above.]"
            )
            continue

        norm_key = normalize_ephemeral_sandbox_tokens(body)
        base_suffix = (
            title.split("] ", 1)[1] if title.startswith("[Inner ") and "] " in title else title
        )
        sandbox_anchor = normalized_sandbox_anchors.get(f"{base_suffix}::{norm_key}")
        if sandbox_anchor is not None:
            anchor_title, _ = sandbox_anchor
            deduped[title] = (
                f"[Verbatim template & structure 100% identical to `[{anchor_title}]` above, "
                "differing only in the coupled inner sandbox session directory binding.]"
            )
            continue
        normalized_sandbox_anchors[f"{base_suffix}::{norm_key}"] = (title, body)

        if body.startswith(INHERITS_COMMON_PREFIX):
            role_tail = body.removeprefix(INHERITS_COMMON_PREFIX).strip()
            if utf8_len(role_tail) >= MIN_SUBSTRING_DEDUP_BYTES:
                substring_anchor = next(
                    (
                        prior_title
                        for prior_title, prior_body in deduped.items()
                        if role_tail in prior_body
                    ),
                    None,
                )
                if substring_anchor is not None:
                    deduped[title] = (
                        f"{INHERITS_COMMON_PREFIX}\n\n"
                        f"[Verbatim role system prompt 100% identical to `[{substring_anchor}]` "
                        f"above ({utf8_len(role_tail):,} B).]"
                    )
                    continue

        variant_match = VARIANT_TITLE_RE.match(title)
        if variant_match is not None:
            base_title = f"{variant_match.group(1)} {variant_match.group(3)}"
            raw_base_body = principles_deduped.get(base_title)
            if raw_base_body is not None and utf8_len(raw_base_body) >= MIN_SUBSTRING_DEDUP_BYTES:
                inserted_summary = summarize_pure_insertion_variant(
                    base_title=base_title,
                    base_body=raw_base_body,
                    variant_body=body,
                )
                if inserted_summary is not None:
                    deduped[title] = inserted_summary
                    continue

        deduped[title] = body
    return deduped


def summarize_pure_insertion_variant(
    *,
    base_title: str,
    base_body: str,
    variant_body: str,
) -> str | None:
    """Collapse a boolean variant losslessly when it only inserts one contiguous block into `base_body`."""
    base_lines = base_body.splitlines()
    variant_lines = variant_body.splitlines()
    if len(variant_lines) <= len(base_lines):
        return None
    prefix_len = 0
    max_prefix = len(base_lines)
    while prefix_len < max_prefix and base_lines[prefix_len] == variant_lines[prefix_len]:
        prefix_len += 1
    suffix_len = 0
    max_suffix = len(base_lines) - prefix_len
    while (
        suffix_len < max_suffix
        and base_lines[len(base_lines) - 1 - suffix_len]
        == variant_lines[len(variant_lines) - 1 - suffix_len]
    ):
        suffix_len += 1
    if prefix_len + suffix_len != len(base_lines):
        return None
    inserted_end = len(variant_lines) - suffix_len
    inserted_block = "\n".join(variant_lines[prefix_len:inserted_end]).strip()
    if not inserted_block:
        return None
    saved_bytes = utf8_len(variant_body) - utf8_len(inserted_block)
    if saved_bytes < MIN_SUBSTRING_DEDUP_BYTES:
        return None
    return (
        f"[Verbatim base prompt 100% identical to `[{base_title}]` above, "
        f"with the following block inserted at line {prefix_len + 1}:]\n\n{inserted_block}"
    )


def normalize_ephemeral_sandbox_tokens(text: str) -> str:
    """Normalize transient `frsi-wf-check-*` sandbox roots and session names for twin equality checks."""
    normalized = SANDBOX_PATH_RE.sub("<frsi_check_sandbox>", text)
    normalized = re.sub(
        r"/coupled_inner/outputs/check-[a-z0-9_-]+", "/outputs/<check_session>", normalized
    )
    normalized = re.sub(r"/outputs/check-[a-z0-9_-]+", "/outputs/<check_session>", normalized)
    return re.sub(r"`check-[a-z0-9_-]+`", "`<check_session>`", normalized)


def build_untruncated_shared_entries(
    context_documents: Sequence[ContextDocument],
) -> list[tuple[str, str]]:
    """Convert 100% of `--reference/shared/*` and `--reference/knowledge_base/*.md` into lossless chunks."""
    ref_docs = [doc for doc in context_documents if doc.category == "reference"]
    if not ref_docs:
        return []

    entries: list[tuple[str, str]] = []
    for doc in ref_docs:
        raw_bytes = utf8_len(doc.content)
        lang = doc.path.suffix.lstrip(".") or "text"
        lines = doc.content.splitlines()
        total_lines = len(lines) or 1
        if raw_bytes <= MAX_CHUNK_BODY_BYTES and total_lines <= MAX_CHUNK_BODY_LINES:
            heading = f"### `{doc.title}` (`{doc.path}`, {total_lines} lines)"
            entries.append((doc.title, f"{heading}\n```{lang}\n{doc.content}\n```"))
            continue

        line_chunks = split_lines_into_bounded_chunks(lines)
        total_parts = len(line_chunks)
        for part_idx, (start_line, end_line, chunk_text) in enumerate(line_chunks, start=1):
            label = f"{doc.title} [Part {part_idx}/{total_parts}, lines {start_line}..{end_line} of {total_lines}]"
            heading = f"### `{label}` (`{doc.path}`)"
            entries.append((label, f"{heading}\n```{lang}\n{chunk_text}\n```"))
    return entries


def split_lines_into_bounded_chunks(lines: Sequence[str]) -> list[tuple[int, int, str]]:
    """Split `lines` on exact newline boundaries so each chunk is `<= MAX_CHUNK_BODY_BYTES` and `<= MAX_CHUNK_BODY_LINES`."""
    chunks: list[tuple[int, int, str]] = []
    current_lines: list[str] = []
    current_bytes = 0
    chunk_start_line = 1

    for line_idx, line in enumerate(lines, start=1):
        line_bytes = utf8_len(line) + 1
        if current_lines and (
            len(current_lines) >= MAX_CHUNK_BODY_LINES
            or current_bytes + line_bytes > MAX_CHUNK_BODY_BYTES
        ):
            chunks.append((chunk_start_line, line_idx - 1, "\n".join(current_lines)))
            current_lines = []
            current_bytes = 0
            chunk_start_line = line_idx
        current_lines.append(line)
        current_bytes += line_bytes

    if current_lines:
        chunks.append((chunk_start_line, len(lines), "\n".join(current_lines)))
    return chunks


def assemble_full_inline_prompt(
    *,
    workflow_name: str,
    metadata_blocks: Sequence[str],
    section_entries: Sequence[tuple[str, str]],
    shared_entries: Sequence[tuple[str, str]],
) -> str:
    """Assemble a 100% inline single-message prompt when total bytes fit within `max_inline_bytes`."""
    prompt_blocks: list[str] = [
        build_walkthrough_header_block(workflow_name, has_staged_shards=False),
        *metadata_blocks,
    ]
    if section_entries:
        rendered_sections = "\n\n".join(block for _, block in section_entries)
        prompt_blocks.append(
            f"## Full Untruncated Rendered Cross-Sections (`M0..M3`)\n\n{rendered_sections}"
        )
    if shared_entries:
        rendered_shared = "\n\n".join(block for _, block in shared_entries)
        prompt_blocks.append(
            f"## Referenced Session `shared/` & `knowledge_base/` Files\n\n{rendered_shared}"
        )
    return "\n\n".join(prompt_blocks)


def stage_overflow_shards(
    shard_directory: Path,
    overflow_entries: Sequence[tuple[str, str]],
) -> tuple[StagedBundleShard, ...]:
    """Pack `overflow_entries` into sequential Markdown files each `<= 40 KB` and `<= 740 lines`."""
    if shard_directory.exists():
        for stale in shard_directory.glob("part_*.md"):
            stale.unlink(missing_ok=True)
    shard_directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    packed_groups: list[tuple[list[str], list[str]]] = []
    cur_labels: list[str] = []
    cur_blocks: list[str] = []
    cur_bytes = 96
    cur_lines = 4

    for label, block in overflow_entries:
        block_bytes = utf8_len(block) + 2
        block_lines = block.count("\n") + 3
        if cur_blocks and (
            cur_bytes + block_bytes > MAX_SHARD_FILE_BYTES
            or cur_lines + block_lines > MAX_SHARD_FILE_LINES
        ):
            packed_groups.append((cur_labels, cur_blocks))
            cur_labels = []
            cur_blocks = []
            cur_bytes = 96
            cur_lines = 4
        cur_labels.append(label)
        cur_blocks.append(block)
        cur_bytes += block_bytes
        cur_lines += block_lines

    if cur_blocks:
        packed_groups.append((cur_labels, cur_blocks))

    total_shards = len(packed_groups)
    shards: list[StagedBundleShard] = []
    for idx, (labels, blocks) in enumerate(packed_groups, start=1):
        shard_path = (shard_directory / f"part_{idx:02d}.md").resolve()
        shard_body = (
            f"# ForeRSI Cognitive Check Staged Bundle Shard {idx}/{total_shards}\n\n"
            + "\n\n".join(blocks)
            + "\n"
        )
        write_private_text(shard_path, shard_body)
        shards.append(
            StagedBundleShard(
                path=shard_path,
                byte_size=utf8_len(shard_body),
                line_count=len(shard_body.splitlines()),
                entries=tuple(labels),
            )
        )
    return tuple(shards)


def format_staged_shards_manifest(
    shard_directory: Path,
    shards: Sequence[StagedBundleShard],
) -> str:
    """Render the inline Table of Contents for all staged read-only volume shards."""
    lines = [
        "## Staged Read-Only Bundle Shards",
        (
            f"Each file below inside `{shard_directory}` is at most "
            f"{MAX_SHARD_FILE_BYTES // 1000} KB and {MAX_SHARD_FILE_LINES} lines and is read-only, "
            "so one read call returns the whole file from the first line to the end. Read "
            "all of them in one parallel batch before writing your output:"
        ),
    ]
    for idx, shard in enumerate(shards, start=1):
        joined_entries = "; ".join(f"`{entry}`" for entry in shard.entries)
        lines.append(
            f"{idx}. `{shard.path}` ({shard.byte_size:,} B, {shard.line_count} lines): {joined_entries}"
        )
    return "\n".join(lines)


def lock_readonly_sandbox_tree(root: Path) -> None:
    """Lock all staged files to `0o400` and directories to `0o500` inside `root`."""
    all_dirs: list[Path] = []
    for entry in root.rglob("*"):
        if entry.is_dir():
            all_dirs.append(entry)
        else:
            with suppress(OSError):
                entry.chmod(0o400)
    for directory in sorted(all_dirs, key=lambda p: len(p.parts), reverse=True):
        with suppress(OSError):
            directory.chmod(0o500)
    with suppress(OSError):
        root.chmod(0o500)


def unlock_readonly_sandbox_tree(root: Path) -> None:
    """Restore owner write permissions on `root` so `TemporaryDirectory` cleanup succeeds."""
    with suppress(OSError):
        root.chmod(0o700)
    for entry in sorted(root.rglob("*"), key=lambda p: len(p.parts)):
        with suppress(OSError):
            entry.chmod(0o700 if entry.is_dir() else 0o600)


# ------------------------------------------------------------------
# Orchestration IR and FastMCP tool signature Markdown formatters
# ------------------------------------------------------------------


def format_orchestration_ir_markdown(bundle: WorkflowCheckBundle) -> str:
    """Format Python control-loop lifecycles, wakeup matrices, and Def-Use IR for Layer-2 prompt."""
    blocks: list[str] = ["## Extracted Python Orchestration Control-Loop & Def-Use IR"]

    if bundle.role_lifecycles:
        lc_lines = ["### Role Conversation Continuity & Cadence Parameters"]
        for lc in bundle.role_lifecycles:
            resets = ", ".join(f"`{s}`" for s in lc.reset_call_sites) or "none"
            rotations = ", ".join(f"`{s}`" for s in lc.rotation_call_sites) or "none"
            preempts = ", ".join(f"`{p}`" for p in lc.preemption_primitives) or "none"
            lc_lines.append(
                f"- `{lc.controller_id}`: "
                f"continuity=`{lc.continuity_kind}`, driver=`{lc.concurrency_driver}`, "
                f"reset_sites=[{resets}], rotation_sites=[{rotations}], preemption=[{preempts}]"
            )
            for cad in lc.cadence_parameters:
                bounds = f" ({cad.constraints_repr})" if cad.constraints_repr else ""
                lc_lines.append(
                    f"  - cadence `{cad.owner_model}.{cad.field_name}` = `{cad.default_repr}`"
                    f"{bounds} @ `{cad.source_location}`"
                )
        blocks.append("\n".join(lc_lines))

    if bundle.wakeup_subscriptions:
        wk_lines = ["### Multi-Controller Wakeup Subscription Matrix"]
        for sub in bundle.wakeup_subscriptions:
            wk_lines.append(
                f"- `{sub.controller_id}` [{sub.signal_family}]: `{sub.signal_detail}` "
                f"| gate `{sub.effective_gate_expr}` @ `{sub.source_location}`"
            )
        if bundle.wakeup_overlaps:
            wk_lines.append("#### Cross-Controller Wakeup Overlaps & Cascades")
            for ov in bundle.wakeup_overlaps:
                wk_lines.append(f"- {ov}")
        blocks.append("\n".join(wk_lines))

    if bundle.artifact_dataflows:
        df_lines = ["### Cross-State Shared Artifact, Validation Hook & Telemetry Def-Use Table"]
        for edge in bundle.artifact_dataflows:
            producers = ", ".join(f"`{p}`" for p in edge.producer_states) or "none"
            consumers = ", ".join(f"`{c}`" for c in edge.consumer_states) or "none"
            omitted = ", ".join(f"`{g}`" for g in edge.omitted_gatekeepers) or "none"
            locs = ", ".join(f"`{loc}`" for loc in edge.evidence_locations) or "n/a"
            df_lines.append(
                f"- `{edge.channel_name}` (`{edge.channel_kind}`): "
                f"DEF=[{producers}] | validation=`{edge.validation_strength}` | "
                f"USE=[{consumers}] | omitted_gatekeepers=[{omitted}] | evidence=[{locs}]"
            )
        blocks.append("\n".join(df_lines))

    return "\n\n".join(blocks)


def append_mcp_signatures(
    lines: list[str],
    scope_label: str,
    mcp_schemas: Mapping[str, Mapping[str, Mapping[str, object]]],
    *,
    seen_role_schemas: dict[str, tuple[str, Mapping[str, Mapping[str, object]]]] | None = None,
) -> None:
    """Append concise per-role FastMCP tool parameter signatures, deduplicating identical companion schemas."""
    for role_name, tools_map in mcp_schemas.items():
        header_label = f"{scope_label}::{role_name}"
        lines.append(f"### Role `{header_label}`")
        if seen_role_schemas is not None:
            prior = seen_role_schemas.get(role_name)
            if prior is not None and prior[1] == tools_map:
                tool_list = ", ".join(f"`{t}`" for t in sorted(tools_map))
                lines.append(
                    f"- [Identical FastMCP tool schema to Role `{prior[0]}` above: {tool_list}]"
                )
                continue
            seen_role_schemas.setdefault(role_name, (header_label, tools_map))

        for tool_name, tool_meta in sorted(tools_map.items()):
            raw_req = tool_meta.get("required")
            required_set = (
                {str(item) for item in raw_req}
                if isinstance(raw_req, Sequence) and not isinstance(raw_req, (str, bytes))
                else set()
            )
            raw_props = tool_meta.get("properties")
            prop_list = (
                [str(item) for item in raw_props]
                if isinstance(raw_props, Sequence) and not isinstance(raw_props, (str, bytes))
                else []
            )
            formatted_params = ", ".join(
                f"{param}*" if param in required_set else param for param in prop_list
            )
            lines.append(f"- `{tool_name}({formatted_params})`: {tool_meta.get('description', '')}")


def utf8_len(text: str) -> int:
    """Return UTF-8 byte length of `text`."""
    return len(text.encode("utf-8", errors="replace"))
