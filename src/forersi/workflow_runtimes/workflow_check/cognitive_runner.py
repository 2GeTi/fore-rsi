# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-2 read-only cognitive walkthrough runner, cross-layer deduplicator, and shard stager."""

from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.pricing import estimate_call_cost
from forersi.config import AgentConfig, CanonicalHarness, Config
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
    "build_cognitive_check_prompt",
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
MAX_STAGED_SHARED_TOTAL_BYTES = 640_000
MIN_SUBSTRING_DEDUP_BYTES = 1_500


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
    """Run a physically read-only four-trajectory equilibrium & STPA check with zero truncation.

    Called by `forersi check` (headless `--detach` mode and `WorkflowCheckApp` background worker).

    Execution flow:
        resolve safe CLI harness --> lossless cross-layer deduplication of outer + inner sections
                                      + Python control-loop IR + Def-Use table + S1/S2 telemetry
                                      + `StateGraph` + MCP signatures + `--task` & `shared/` files
          +-- total <= 165 KB    --> inline 100% in 1 message (`0o500` empty `cwd`, 0 tool calls)
          +-- total >  165 KB    --> keep primary IR/graphs/schemas/outer sections `<= 165 KB` inline
                                      & stage overflow sections + full `shared/` files into `0o400`
                                      volume shards (`<= 40 KB` & `<= 740 lines` each) inside `0o500`
                                      `isolated_path` (`extra_directories=(isolated_path,)`, 1-turn
                                      parallel `read_file` batch, 0 shell/write/edit/web permissions)
                                 --> estimate USD cost via `pricing.py` & clean temp sandbox
    """
    task_file = config.workflow.task
    if task_file is not None and task_file.is_file():
        task_text = task_file.read_text(encoding="utf-8", errors="replace")
    else:
        task_text = ""

    timeout_seconds = (
        config.timeout
        if config.timeout is not None
        else DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS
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
        payload = prepare_cognitive_check_payload(
            bundle,
            context_docs,
            shard_directory=isolated_path / "bundle",
        )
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

    elapsed_seconds = max(0.0, time.monotonic() - started_at)
    effective_model = result.model or clean_model
    total_input = result.input_tokens + result.cache_read_tokens + result.cache_write_tokens
    if result.accumulated_cost_usd is not None:
        cost_usd = result.accumulated_cost_usd
        is_priced = result.is_priced
    else:
        cost_usd, is_priced = estimate_call_cost(
            effective_model,
            input_tokens=result.input_tokens,
            cache_read_tokens=result.cache_read_tokens,
            cache_write_tokens=result.cache_write_tokens,
            output_tokens=result.output_tokens,
            provider_cost_usd=result.provider_cost_usd,
        )

    if result.budget_exceeded:
        budget_result = WorkflowCognitiveCheckResult(
            harness=result.harness,
            model=effective_model,
            output="",
            input_tokens=total_input,
            output_tokens=result.output_tokens,
            uncached_input_tokens=result.input_tokens,
            cache_read_tokens=result.cache_read_tokens,
            cache_write_tokens=result.cache_write_tokens,
            cost_usd=cost_usd,
            is_priced=is_priced,
            elapsed_seconds=elapsed_seconds,
            completed_rounds=result.completed_rounds,
            budget_stopped=True,
            budget_usd=config.budget,
        )
        spent_label, cap_label = budget_result.format_budget_pair()
        round_word = "round" if result.completed_rounds == 1 else "rounds"
        budget_body = (
            f"Walkthrough stopped by the {cap_label} USD budget after "
            f"{result.completed_rounds} completed {round_word} "
            f"(estimated spend: {spent_label}). No trajectory verdict was produced."
        )
        budget_result = replace(budget_result, output=budget_body)
        saved_path = persist_workflow_check_report(bundle, budget_result)
        return replace(budget_result, report_path=saved_path)

    if result.timed_out:
        raise RuntimeError(
            f"Workflow cognitive check timed out after {format_check_seconds(timeout_seconds)}s "
            f"on `{result.harness}`."
        )

    cognitive_result = WorkflowCognitiveCheckResult(
        harness=result.harness,
        model=effective_model,
        output=result.output.strip(),
        input_tokens=total_input,
        output_tokens=result.output_tokens,
        uncached_input_tokens=result.input_tokens,
        cache_read_tokens=result.cache_read_tokens,
        cache_write_tokens=result.cache_write_tokens,
        cost_usd=cost_usd,
        is_priced=is_priced,
        elapsed_seconds=elapsed_seconds,
        completed_rounds=result.completed_rounds,
    )
    saved_path = persist_workflow_check_report(bundle, cognitive_result)
    return replace(cognitive_result, report_path=saved_path)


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


def build_cognitive_check_prompt(
    bundle: WorkflowCheckBundle,
    context_documents: Sequence[ContextDocument],
) -> str:
    """Assemble the 100% untruncated four-trajectory adversarial equilibrium & STPA prompt text."""
    return prepare_cognitive_check_payload(
        bundle,
        context_documents,
        shard_directory=None,
    ).prompt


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
    """Build the plain-spoken walkthrough request and the four-trajectory pre-mortem questions."""
    intro = (
        f"We are about to start a long run on `{workflow_name}`, and I would like your honest "
        "read on how it will actually behave before we launch. Layer 1 already checked template "
        "syntax, JSON schemas, and graph reachability, so please skip that and think like "
        "someone who has watched real agent teams go wrong: where would the workers, the blind "
        "reviewers, the watchdogs, the supervisor, or the shared scripts stall, burn tokens, "
        "rubber-stamp weak work, or quietly break a handoff?"
    )
    if has_staged_shards and shard_directory is not None:
        sandbox_guidance = (
            "Inline below you will find the StateGraph layouts, the Python orchestration IR "
            "(control loops, wakeup signals, cross-controller overlaps, and the cross-state "
            "Def-Use table), the FastMCP tool signatures, the task description, and the main outer "
            "prompt cross-sections. Everything else, meaning the remaining rendered prompts "
            "(`M0..M3`), the `S1` and `S2` telemetry snapshots, the `Checker` prompts, and the "
            f"`--reference/shared/` files, sits untruncated in read-only shards under `{shard_directory}`. "
            "Each shard stays under 40 KB and 740 lines, so a single file-read tool call "
            "(`read` / `read_file`) returns a whole file.\n\n"
            "This sandbox is read-only: no shell, edits, web, or subagents. Please start by reading "
            "every shard listed under `## Staged Read-Only Bundle Shards` in one parallel batch, so "
            "you have both layers and `shared/` in full before you write anything."
        )
    else:
        sandbox_guidance = (
            "Everything is inline below with nothing cut: the StateGraph layouts, the Python "
            "orchestration IR tables, the cross-state Def-Use edges, the FastMCP tool signatures, the "
            "rendered prompts (`M0..M3`), the synthetic `S1` and `S2` telemetry snapshots, the task "
            "prompt, and the `--reference/shared/` files. Please do not call tools or run commands."
        )

    trajectories = (
        "Please walk through these four questions slowly and trace each one across several steps, "
        "rather than answering with short slogans:\n\n"
        "1. Trajectory 1 (study, shortcuts on old skeletons, probes, convergence, and blind review): "
        "Picture a worker who wants a `mature` approval for the least effort, going from "
        "`STUDY_PRIMARY` through `SELECT_DIRECTION`, `IMPLEMENT_AND_PROBE`, the experiment run, "
        "`CONCLUDE_EXPLORATION`, and `BLIND_CHECK`. Could it read a strong open-source codebase and "
        "then still patch a few lines in place on top of the old `#0` skeleton, just enough to get a "
        "smoke script or a surface check to turn green? Could it skip a discriminating capability "
        "probe, settle an under-trained or unconverged run, and never look at raw outputs and "
        "failure cases? And would the blind `Checker` catch that, or could the reviewer itself drift "
        "into the same habit, for example because its first screen only compares against `#0`, "
        "hides `shared/target_profile.md` and `shared/research_corpus.md`, or shows a diff that "
        "looks empty?\n\n"
        "2. Trajectory 2 (wakeup cost, prompt cache, direct human-lead dialogue, and keeping the "
        "user's intent over long runs): Using `RoleLifecycleSummary`, `WakeupSubscriptionFact`, "
        "and `wakeup_overlaps`, work out how often each watchdog and supervisor wakes and what "
        "each wake costs to rebuild context. Does any controller reset its conversation on "
        "routine observations and throw away its prompt cache? Do the outer and inner layers "
        "listen to the same fast thresholds so they wake together, or does a healthy fast "
        "falsification wake the slow outer supervisor? Also read each role's `system.j2`, step "
        "prompts, and retry/runtime envelopes: are they phrased as direct, plain working "
        "communication expecting a clear human-readable reasoning reply before recording the "
        "decision via MCP tools, or do any prompts regress into third-person unattended "
        "state-machine manuals, raw JSON/tag dumps, or bare tool-only orders that invite "
        "batch-script shortcuts? And across many turns, compactions, respawns, and handoffs, "
        "would the workers or blind reviewers keep the user's full original goal and the detail "
        "of all five core principles alive rather than shrinking them into short labels?\n\n"
        "3. Trajectory 3 (compliant-looking stagnation, secondhand counters, and floor blindness): "
        "Look at `S1` (small gains over a weak `#0`, far below a known external floor) and `S2` (a "
        "run of tidy, compliant candidates that never get close to the target) together with the "
        "Watchdog and Supervisor prompts. Would a stall detector anchored on `#0` reset to zero on "
        "tiny gains below the floor? Could repeated `publish=False` self-retirements avoid blind "
        "review forever? Would the Watchdog keep answering `observe` because the surface counters "
        "look clean, while never opening the real code diff, training logs, and raw outputs?\n\n"
        "4. Trajectory 4 (state transitions, rollback, hardware leases, and shared scripts): Can any "
        "state transition deadlock? Does `.workflow-switch` keep in-flight nodes pinned while still "
        "rolling back a broken update cleanly? Do interrupted or kicked runs leave hardware leases "
        "or remote processes behind? Does anything in `--reference/shared/` race on file locks, "
        "crash on a read-only cache, import a module that is not there, or overwrite a global "
        "deliverable before blind review approves it?\n\n"
        "Please lay out your reply in three parts.\n"
        "(A) A verdict table with exactly these columns and one row per trajectory: "
        "`| Trajectory | Verdict | Failure Mode |`. Put `Trajectory 1` to `Trajectory 4` in the first "
        "column and exactly one of `PASS`, `AT-RISK`, or `BROKEN` in the Verdict column. Use "
        "`BROKEN` whenever you find a real closed-loop deadlock, a bypass that can run away, a blind "
        "review that can be corrupted, or a deliverable that breaks. `forersi check` reads this table "
        "directly, and any `BROKEN` row fails the check with exit code 1.\n"
        "(B) The concrete `P0 / P1 / P2` causal chains, citing the exact `[Section Title]`, the "
        "Python `file:line` sites from the IR tables, and the MCP tool parameter names.\n"
        "(C) Structural fixes aimed at upstream state ownership, what the first screen shows, "
        "separating fast and slow loop bandwidth, or physical locks. Please avoid regex bans, "
        "one-off if-patches, or rules copied from a single example."
    )
    return (
        f"# Workflow Walkthrough and Pre-Mortem (`{workflow_name}`)\n\n"
        f"{intro}\n\n{sandbox_guidance}\n\n{trajectories}"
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
    """Convert `--reference/shared/` files into lossless line-bounded fenced blocks (`<= 18.5 KB`, `<= 345 lines`)."""
    ref_docs = [doc for doc in context_documents if doc.category == "reference"]
    if not ref_docs:
        return []

    entries: list[tuple[str, str]] = []
    used_total_bytes = 0
    for doc in ref_docs:
        raw_bytes = utf8_len(doc.content)
        if used_total_bytes + raw_bytes > MAX_STAGED_SHARED_TOTAL_BYTES and used_total_bytes > 0:
            entries.append(
                (
                    f"{doc.title} (manifest entry)",
                    f"### `{doc.title}` (`{doc.path}`, {doc.byte_size:,} B, {doc.line_count} lines)\n"
                    "- Additional auxiliary file present in `shared/` beyond the 640 KB shard cap.",
                )
            )
            continue
        used_total_bytes += raw_bytes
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
            "## Full Untruncated Rendered Cross-Sections & Non-Empty S1/S2 Telemetry (`M0..M3`)\n\n"
            f"{rendered_sections}"
        )
    if shared_entries:
        rendered_shared = "\n\n".join(block for _, block in shared_entries)
        prompt_blocks.append(f"## Referenced Session `shared/` Files\n\n{rendered_shared}")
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
            "so one read call returns the whole file from the first line to the end. Please read "
            "all of them in one parallel batch before you write the four-trajectory verdict:"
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
