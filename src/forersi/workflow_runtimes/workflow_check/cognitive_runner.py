# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-2 read-only source-mounted three-pillar walkthrough runner and citation verifier."""

from __future__ import annotations

import dataclasses
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.authentication import default_harness_model
from forersi.agent_runtimes.ephemeral import EphemeralSubagentResult
from forersi.agent_runtimes.usage.pricing import estimate_call_cost
from forersi.config import AgentConfig, CanonicalHarness, Config
from forersi.workflow_runtimes.runtime.agent_scheduler import infer_model_family

from .cross_sections import collect_check_context_documents
from .models import (
    WorkflowCheckBundle,
    WorkflowCognitiveCheckResult,
    format_check_seconds,
    parse_pillar_verdicts,
    persist_workflow_check_report,
)
from .sandbox_mount import (
    lock_readonly_sandbox_tree,
    readonly_source_sandbox,
    unlock_readonly_sandbox_tree,
)

__all__ = [
    "DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS",
    "build_source_walkthrough_prompt",
    "resolve_check_harness",
    "run_workflow_cognitive_check",
]

DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS = 900.0

_TASK_HARNESS_RE = re.compile(
    r"(?:--harness\s+|harness\s*[:=]\s*`?|`)(pi|codex|claude|agy|antigravity)\b"
    r"|\b(agy|antigravity)\b",
    re.IGNORECASE,
)
_DEFAULT_CHECK_HARNESS_ORDER: tuple[CanonicalHarness, ...] = (
    "pi",
    "antigravity",
    "codex",
    "claude",
)
_CITATION_RE = re.compile(
    r"`((?:[^\s`'\"()]+/readonly_mount/)?"
    r"(?:workflow|inherited|runtime_deps|sidecars|coupled_inner|cross_sections|context)"
    r"/[A-Za-z0-9_./-]+\.(?:py|j2|md|sh|toml|json|yaml|yml)):(\d+)(?:-(\d+))?`"
)


async def run_workflow_cognitive_check(
    bundle: WorkflowCheckBundle,
    *,
    config: Config | None = None,
    reference_directories: Sequence[Path] = (),
) -> WorkflowCognitiveCheckResult:
    """Run one read-only source-mounted three-pillar walkthrough and verify `path:line` citations."""
    effective_config = config if config is not None else Config()
    task_file = (
        effective_config.workflow.task
        if (effective_config.workflow.task and effective_config.workflow.task.is_file())
        else bundle.task_path
    )
    task_text = bundle.task_text or ""
    if not task_text and task_file is not None and task_file.is_file():
        task_text = task_file.read_text(encoding="utf-8", errors="replace")

    if not bundle.context_documents and (task_text or reference_directories):
        doc_groups = [
            collect_check_context_documents(
                task_path=task_file,
                task_text=(task_text or None),
                reference_dir=(reference_directories[0] if reference_directories else None),
            )
        ]
        for extra_ref in reference_directories[1:]:
            doc_groups.append(
                collect_check_context_documents(
                    task_path=None, task_text=None, reference_dir=extra_ref
                )
            )
        merged_docs = tuple(d for grp in doc_groups for d in grp)
        bundle = dataclasses.replace(
            bundle,
            task_path=task_file,
            task_text=(task_text or None),
            context_documents=merged_docs,
        )

    timeout_seconds = (
        effective_config.timeout
        if effective_config.timeout is not None and effective_config.timeout > 0
        else DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS
    )
    raw_model = effective_config.workflow.entry_model
    clean_model = raw_model.strip() if (raw_model and raw_model.strip()) else None
    harness = await resolve_check_harness(effective_config, task_text=task_text)
    if clean_model is None:
        clean_model = default_harness_model(harness)
    runtime_cls = get_agent_runtime_class(harness)
    binary = await runtime_cls.ensure_installed()
    started_at = time.monotonic()

    with readonly_source_sandbox(bundle) as (agent_workdir, mount_dir):
        mounted_line_counts = _index_mounted_file_lines(mount_dir)
        prompt = build_source_walkthrough_prompt(bundle, mount_dir=mount_dir)
        lock_readonly_sandbox_tree(agent_workdir)
        effective_effort = effective_config.workflow.entry_effort or "low"
        try:
            ephem = await runtime_cls.run_ephemeral_subagent_with_failover(
                binary,
                prompt=prompt,
                cwd=agent_workdir,
                model=clean_model,
                effort=effective_effort,
                timeout_seconds=timeout_seconds,
                extra_directories=(mount_dir,),
                read_only=True,
                max_cost_usd=effective_config.budget,
            )
        except ToolError as error:
            raise RuntimeError(str(error)) from error
        finally:
            unlock_readonly_sandbox_tree(agent_workdir)

        return _finalize_cognitive_result(
            bundle=bundle,
            ephem=ephem,
            fallback_harness=harness,
            fallback_model=clean_model,
            mounted_line_counts=mounted_line_counts,
            started_at=started_at,
            timeout_seconds=timeout_seconds,
            budget_cap_usd=effective_config.budget,
        )


async def resolve_check_harness(
    config: Config,
    *,
    task_text: str = "",
) -> CanonicalHarness:
    """Resolve an authenticated CLI harness for Layer-2 without silent quota traps."""
    raw_model = config.workflow.entry_model
    clean_model = raw_model.strip() if (raw_model and raw_model.strip()) else None

    if config.workflow.harness is not None:
        harness = canonical_harness_name(config.workflow.harness)
        if not await get_agent_runtime_class(harness).ensure_ephemeral_standby(model=clean_model):
            raise RuntimeError(f"Harness {harness!r} is not installed or signed in on this host.")
        return harness

    candidates: list[CanonicalHarness] = []

    def _append(raw_name: str) -> None:
        canonical = canonical_harness_name(raw_name)
        if canonical not in candidates:
            candidates.append(canonical)

    if task_text:
        for match in _TASK_HARNESS_RE.finditer(task_text):
            token = match.group(1) or match.group(2)
            if token:
                _append(token.lower())

    if clean_model:
        low_model = clean_model.lower()
        if low_model.startswith(
            ("google-ai-ultra/", "google-gemini-cli/", "openai-codex/", "github-copilot/")
        ):
            _append("pi")
        family = infer_model_family("", clean_model)
        if family == "google":
            _append("antigravity")
            _append("pi")
        elif family == "anthropic":
            _append("claude")
        elif family == "openai":
            _append("pi")
            _append("codex")

    _append(AgentConfig.harness)
    for fallback in _DEFAULT_CHECK_HARNESS_ORDER:
        _append(fallback)

    for candidate in candidates:
        runtime_cls = get_agent_runtime_class(candidate)
        if not runtime_cls.supports_ephemeral_subagent:
            continue
        if await runtime_cls.ensure_ephemeral_standby(model=clean_model):
            return candidate

    raise RuntimeError(
        "No signed-in ForeRSI CLI harness available; pass `--static-only` for 0-token checks."
    )


def build_source_walkthrough_prompt(
    bundle: WorkflowCheckBundle,
    *,
    mount_dir: Path,
) -> str:
    """Build the compact `< 15 KB` owner-perspective read-only source walkthrough charter."""
    index_path = (mount_dir / "INDEX.md").as_posix()
    growth_path = (mount_dir / "cross_sections" / "prompt_growth.md").as_posix()
    mount_posix = mount_dir.as_posix()
    inner = bundle.coupled_inner_bundle
    has_task = bool(bundle.task_text and bundle.task_text.strip())
    has_ref = bundle.reference_snapshot is not None

    task_note = (
        f"Operator `--task` mounted at `{mount_posix}/context/`."
        if has_task
        else "No `--task` supplied: evaluate general domain robustness without marking Pillar 2 BLOCKED solely for absent task text."
    )
    ref_note = (
        f"Operator `--reference` snapshot summarized in `{index_path}` and mounted under `{mount_posix}/context/`."
        if has_ref
        else "No `--reference` supplied: analyze cold-start & resume behavior from source."
    )
    coupled_note = (
        f"Coupled outer+inner session (`{bundle.workflow_name}` supervising `{inner.workflow_name}`): "
        f"inspect `{mount_posix}/coupled_inner/` and verify `.workflow-switch`, intervention thresholds, "
        "and cross-layer escalation."
        if inner is not None
        else "Single-layer workflow (plus any mounted `sidecars/`)."
    )

    return "\n\n".join(
        [
            (
                "# Pre-Flight Workflow Source & Prompt Walkthrough Charter\n\n"
                "You are an independent pre-flight systems reviewer answering solely to the operator "
                "about to spend multi-hour compute and token quota running this ForeRSI workflow. "
                "Layer-1 static checks already verified Jinja2 AST syntax, call-site variable bindings, "
                "FastMCP tool parity, state-latch closure, and async blocking call-graphs. Your job is "
                "to read the real mounted Python + Jinja2 implementation firsthand and catch behavioral, "
                "state-ownership, task/reference-mismatch, and long-horizon efficiency bugs before launch."
            ),
            (
                f"## Read-Only Mounted Source Tree (`{mount_posix}`)\n\n"
                "Use only read-only file inspection tools (`read`, `grep`, `find`, `ls`). `INDEX.md` is "
                "already inlined at the bottom of this prompt so you do not need to re-read `INDEX.md`.\n"
                "Pacing & Parallel Inspection Discipline:\n"
                f"1. Issue 2 to 4 parallel `read` / `grep` batches (using `offset` and `limit` around the "
                "exact `path.py:line` entrypoints in `INDEX.md` plus "
                f"`{growth_path}`) covering roughly 8 to 14 high-leverage source slices across "
                f"`{mount_posix}/workflow/`, `{mount_posix}/inherited/`, `{mount_posix}/runtime_deps/`, "
                f"`{mount_posix}/sidecars/`, and `{mount_posix}/cross_sections/`.\n"
                "2. Do not exhaustively read every file in the mount from line 1; once you have verified "
                "primary `.py` and `.j2` evidence for Stages 1–5, write the three-pillar report directly. "
                "Because headless `read` returns plain text without line-number prefixes, use `grep -n` "
                "on the mounted file whenever you need an exact `path:line` anchor.\n\n"
                f"- {task_note}\n- {ref_note}\n- {coupled_note}"
            ),
            (
                "## Active Source Walkthrough Protocol (Trace Real Execution, Never Skim Summaries)\n\n"
                "Walk the mounted `.py` and unfolded `.md` cross-sections across five runtime stages:\n"
                "1. Cold-Start Bootstrap: entry role startup, workspace/worktree setup, baseline locks, "
                "and initial StateGraph transitions.\n"
                "2. Steady-State Dispatch & Slot Capacity: workgroup concurrency formulas as peers finish "
                "mid-run (`in_progress` dropping toward `0`), wakeup gates, and handoff contracts.\n"
                "3. Convergence, Verification & Oversight: independent blind verification vs author context "
                "leakage, Watchdog/Coordinator triggers, and dead-end loops without physical disproof.\n"
                "4. Resume, Standby & Recovery: checkpoint persistence/reload, stale lock cleanup, and "
                "conversation reset vs watermark rotation.\n"
                "5. Coupled Cross-Layer & Reference Fit: when `--task`, `--reference`, or coupled inner "
                "workflows are present, verify real compatibility with existing `lineage.sqlite3` state, "
                "`shared/` evaluators/locks, and `.workflow-switch` boundaries."
            ),
            (
                "## Three-Pillar Gate Calibration (`READY` / `RISK` / `BLOCKED`)\n\n"
                "- `READY` (exit 0): sound causal execution; minor polish belongs only in brief notes.\n"
                "- `RISK` (exit 3; operator may acknowledge with `--allow-risk`): workflow runs to completion, "
                "but exhibits real cost/throughput waste, noisy wakeup cadence, uncompacted prompt growth, "
                "or conditional task/reference mismatch.\n"
                "- `BLOCKED` (exit 1): live runtime deadlock, mid-run concurrency collapse, broken cross-turn "
                "state handoff, blind-review leakage, destructive `--reference` incompatibility, or "
                "contradictory Python vs prompt contract.\n\n"
                "Every `RISK` or `BLOCKED` finding must cite at least one real mounted file and exact line "
                "number you read firsthand using backticked relative mount syntax such as "
                "`workflow/workflow.py:84` or `inherited/default/explorer_driver.py:142` "
                "(paths relative to the mount root; confirm exact line numbers via `grep -n` since `read` "
                "does not prefix line numbers, as fabricated paths or wildly out-of-range lines fail verification)."
            ),
            ("## Role FastMCP Tool Registry Summary\n\n" + _format_compact_mcp_signatures(bundle)),
            (
                "## Required Output Structure\n\n"
                "1. Start immediately with the three-row Markdown gate table:\n\n"
                "| Pillar | Verdict | Primary Source Evidence & Consequence (`path.py:line`) |\n"
                "| --- | --- | --- |\n"
                "| Pillar 1 (Goal & Deliverable Integrity) | READY / RISK / BLOCKED | ... |\n"
                "| Pillar 2 (Concurrency, Pacing & Runtime Liveness) | READY / RISK / BLOCKED | ... |\n"
                "| Pillar 3 (Context, Handoff & Tool Contract Hygiene) | READY / RISK / BLOCKED | ... |\n\n"
                "2. `## Lifecycle Trace Ledger`: concise causal findings for Stages 1-5 citing exact "
                "`path.py:line` read from the mount.\n"
                "3. `## Actionable Code Fixes` (whenever any pillar is `RISK` or `BLOCKED`)."
            ),
            "---\n\n" + bundle.navigation_index_markdown.strip(),
        ]
    )


def _format_compact_mcp_signatures(bundle: WorkflowCheckBundle) -> str:
    """Format compact 1-line-per-role MCP tool inventories (`*` = required arg)."""
    lines: list[str] = []

    def _emit(scope: str, schemas: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> None:
        for role, tools in schemas.items():
            sigs = []
            for t_name, meta in sorted(tools.items()):
                req = set(meta.get("required", ()))
                args = ", ".join(f"{p}*" if p in req else p for p in meta.get("properties", ()))
                sigs.append(f"`{t_name}({args})`")
            lines.append(f"- `{scope}::{role}`: " + (", ".join(sigs) if sigs else "(no MCP tools)"))

    _emit(bundle.workflow_name, bundle.mcp_schemas)
    if bundle.coupled_inner_bundle is not None:
        _emit(
            f"inner:{bundle.coupled_inner_bundle.workflow_name}",
            bundle.coupled_inner_bundle.mcp_schemas,
        )
    return "\n".join(lines) if lines else "- (no MCP tools registered)"


def _index_mounted_file_lines(mount_dir: Path) -> dict[str, int]:
    """Index mounted `{rel_posix: line_count}` matching JS/TS `split('\\n')` trailing-newline counts."""
    counts: dict[str, int] = {}
    for file_path in mount_dir.rglob("*"):
        if file_path.is_file():
            rel = file_path.relative_to(mount_dir).as_posix()
            counts[rel] = max(1, len(file_path.read_bytes().split(b"\n")))
    return counts


def _verify_mounted_source_citations(
    markdown_text: str,
    mounted_line_counts: Mapping[str, int],
) -> tuple[str, ...]:
    verdicts = parse_pillar_verdicts(markdown_text)
    if not verdicts:
        return ()

    errors: list[str] = []
    valid_py_citations = 0
    for match in _CITATION_RE.finditer(markdown_text):
        raw_path, start_no = match.group(1), int(match.group(2))
        end_no = int(match.group(3)) if match.group(3) else start_no
        hi_no = max(start_no, end_no)
        rel_path = (
            raw_path.split("/readonly_mount/", 1)[1] if "/readonly_mount/" in raw_path else raw_path
        )
        max_line = mounted_line_counts.get(rel_path)
        if max_line is None:
            errors.append(f"Cited unmounted path `{rel_path}:{start_no}`.")
        elif start_no < 1 or hi_no > max(max_line + 25, int(max_line * 1.25)):
            errors.append(
                f"Cited out-of-range line `{rel_path}:{hi_no}` (file has {max_line} lines)."
            )
        elif rel_path.endswith(".py"):
            valid_py_citations += 1

    non_ready = [v for v in verdicts if v.status in ("RISK", "BLOCKED")]
    allows_context_only = (
        len(non_ready) == 1
        and non_ready[0].number == 2
        and bool(any(k.startswith("context/") for k in mounted_line_counts))
    )
    if non_ready and valid_py_citations == 0 and not allows_context_only and not errors:
        errors.append(
            "Report marked a pillar RISK/BLOCKED without citing any mounted Python `path.py:line` evidence."
        )
    return tuple(dict.fromkeys(errors))


def _finalize_cognitive_result(
    *,
    bundle: WorkflowCheckBundle,
    ephem: EphemeralSubagentResult,
    fallback_harness: str,
    fallback_model: str | None,
    mounted_line_counts: Mapping[str, int],
    started_at: float,
    timeout_seconds: float,
    budget_cap_usd: float | None,
) -> WorkflowCognitiveCheckResult:
    elapsed = max(0.0, time.monotonic() - started_at)
    resolved_harness = ephem.harness or fallback_harness
    resolved_model = ephem.model or fallback_model
    if ephem.accumulated_cost_usd is not None:
        cost_usd, is_priced = ephem.accumulated_cost_usd, ephem.is_priced
    else:
        cost_usd, is_priced = estimate_call_cost(
            resolved_model,
            input_tokens=ephem.input_tokens,
            cache_read_tokens=ephem.cache_read_tokens,
            cache_write_tokens=ephem.cache_write_tokens,
            output_tokens=ephem.output_tokens,
            provider_cost_usd=ephem.provider_cost_usd,
        )

    total_in = ephem.input_tokens + ephem.cache_read_tokens + ephem.cache_write_tokens
    rounds = max(1, ephem.completed_rounds)
    budget_exceeded = ephem.budget_exceeded or (
        budget_cap_usd is not None and cost_usd > budget_cap_usd
    )

    if budget_exceeded:
        budget_res = WorkflowCognitiveCheckResult(
            harness=resolved_harness,
            model=resolved_model,
            output="",
            input_tokens=total_in,
            output_tokens=ephem.output_tokens,
            uncached_input_tokens=ephem.input_tokens,
            cache_read_tokens=ephem.cache_read_tokens,
            cache_write_tokens=ephem.cache_write_tokens,
            cost_usd=cost_usd,
            is_priced=is_priced,
            elapsed_seconds=elapsed,
            completed_rounds=rounds,
            budget_stopped=True,
            budget_usd=budget_cap_usd,
        )
        spent_lbl, cap_lbl = budget_res.format_budget_pair()
        r_word = "round" if rounds == 1 else "rounds"
        body = (
            f"Pre-flight check stopped by the {cap_lbl} USD budget after {rounds} completed "
            f"{r_word} (estimated spend: {spent_lbl}). No three-pillar verdict matrix was produced."
        )
        budget_res = dataclasses.replace(budget_res, output=body)
        saved = persist_workflow_check_report(bundle=bundle, result=budget_res)
        return dataclasses.replace(budget_res, report_path=saved)

    if ephem.timed_out:
        raise RuntimeError(
            f"Workflow pre-flight check timed out after {format_check_seconds(timeout_seconds)}s "
            f"on `{resolved_harness}`. Increase `--timeout <seconds>` or omit `--timeout`."
        )

    output_text = (ephem.output or "").strip()
    verdicts = parse_pillar_verdicts(output_text)
    citations = _verify_mounted_source_citations(output_text, mounted_line_counts)
    final_output = output_text
    if citations:
        bullets = "\n".join(f"- {err}" for err in citations)
        final_output = f"{output_text}\n\n---\n\n### Source Citation Verification Errors\n{bullets}"

    result = WorkflowCognitiveCheckResult(
        harness=resolved_harness,
        model=resolved_model,
        output=final_output,
        input_tokens=total_in,
        output_tokens=ephem.output_tokens,
        uncached_input_tokens=ephem.input_tokens,
        cache_read_tokens=ephem.cache_read_tokens,
        cache_write_tokens=ephem.cache_write_tokens,
        cost_usd=cost_usd,
        is_priced=is_priced,
        elapsed_seconds=elapsed,
        pillar_verdicts=verdicts,
        citation_errors=citations,
        completed_rounds=rounds,
        budget_stopped=False,
        budget_usd=budget_cap_usd,
    )
    saved = persist_workflow_check_report(bundle=bundle, result=result)
    return dataclasses.replace(result, report_path=saved)
