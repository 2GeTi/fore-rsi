# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-2 zero-history read-only LLM logic walkthrough directly over real workflow sources."""

from __future__ import annotations

import dataclasses
import re
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.authentication import (
    default_harness_model,
    detect_default_harness,
)
from forersi.agent_runtimes.usage.pricing import estimate_call_cost
from forersi.config import AgentConfig, CanonicalHarness, Config
from forersi.workflow_runtimes.agent_scheduler import infer_model_family

from .models import (
    WorkflowCheckBundle,
    WorkflowCognitiveCheckResult,
    parse_pillar_verdicts,
    persist_workflow_check_report,
)

__all__ = [
    "DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS",
    "build_source_walkthrough_prompt",
    "resolve_check_harness",
    "run_workflow_cognitive_check",
]

DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS = 900.0
_TASK_HARNESS_RE = re.compile(
    r"(?:--harness\s+|harness\s*[:=]\s*`?|`)(pi|codex|claude|agy|antigravity)\b|\b(agy|antigravity)\b",
    re.IGNORECASE,
)
_HARNESS_FALLBACK_ORDER: tuple[CanonicalHarness, ...] = ("pi", "antigravity", "codex", "claude")


def _collapse_nested_directories(directories: Sequence[Path]) -> tuple[Path, ...]:
    resolved = list(dict.fromkeys(path.resolve() for path in directories if path.is_dir()))
    return tuple(
        candidate
        for candidate in resolved
        if not any(other != candidate and candidate.is_relative_to(other) for other in resolved)
    )


async def run_workflow_cognitive_check(
    bundle: WorkflowCheckBundle,
    *,
    config: Config | None = None,
    reference_directories: Sequence[Path] = (),
) -> WorkflowCognitiveCheckResult:
    """Run a zero-history read-only LLM walkthrough over real workflow `.py` and `.j2` files."""
    effective_config = config or Config()
    task_file = (
        effective_config.workflow.task
        if (effective_config.workflow.task and effective_config.workflow.task.is_file())
        else bundle.task_path
    )
    task_text = (
        task_file.read_text(encoding="utf-8", errors="replace")
        if (task_file and task_file.is_file())
        else ""
    )
    timeout_seconds = (
        effective_config.timeout
        if (effective_config.timeout and effective_config.timeout > 0)
        else DEFAULT_COGNITIVE_CHECK_TIMEOUT_SECONDS
    )
    harness = await resolve_check_harness(effective_config, task_text=task_text)
    model = (effective_config.workflow.entry_model or "").strip() or default_harness_model(harness)

    runtime_cls = get_agent_runtime_class(harness)
    binary = await runtime_cls.ensure_installed()
    resolved_references = tuple(
        dict.fromkeys(
            path.expanduser().resolve() for path in reference_directories if path.is_dir()
        )
    )
    source_roots = _collapse_nested_directories(
        (*bundle.source_dirs, Path(__file__).resolve().parents[1])
    )
    task_dirs = (task_file.resolve().parent,) if (task_file and task_file.is_file()) else ()
    extra_directories = tuple(dict.fromkeys((*source_roots, *resolved_references, *task_dirs)))
    prompt = build_source_walkthrough_prompt(
        bundle, task_file=task_file, reference_directories=resolved_references
    )
    started_at = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="frsi-check-") as workdir:
        try:
            ephemeral_result = await runtime_cls.run_ephemeral_subagent_with_failover(
                binary,
                prompt=prompt,
                cwd=Path(workdir).resolve(),
                model=model,
                effort=effective_config.workflow.entry_effort or "low",
                timeout_seconds=timeout_seconds,
                extra_directories=extra_directories,
                read_only=True,
                max_cost_usd=effective_config.budget,
            )
        except ToolError as error:
            raise RuntimeError(str(error)) from error

    resolved_harness = ephemeral_result.harness or harness
    resolved_model = ephemeral_result.model or model
    if ephemeral_result.accumulated_cost_usd is not None:
        cost_usd = ephemeral_result.accumulated_cost_usd
        is_priced = ephemeral_result.is_priced
    else:
        cost_usd, is_priced = estimate_call_cost(
            resolved_model,
            input_tokens=ephemeral_result.input_tokens,
            cache_read_tokens=ephemeral_result.cache_read_tokens,
            cache_write_tokens=ephemeral_result.cache_write_tokens,
            output_tokens=ephemeral_result.output_tokens,
            provider_cost_usd=ephemeral_result.provider_cost_usd,
        )
    budget_stopped = ephemeral_result.budget_exceeded or (
        effective_config.budget is not None and cost_usd > effective_config.budget
    )
    if not budget_stopped and ephemeral_result.timed_out:
        raise RuntimeError(
            f"Workflow check timed out after {timeout_seconds:g}s on `{resolved_harness}`."
        )

    output_text = (
        f"Stopped by budget cap (${cost_usd:.4f})."
        if budget_stopped
        else (ephemeral_result.output or "").strip()
    )
    total_input_tokens = (
        ephemeral_result.input_tokens
        + ephemeral_result.cache_read_tokens
        + ephemeral_result.cache_write_tokens
    )
    verdicts = () if budget_stopped else parse_pillar_verdicts(output_text)
    result = WorkflowCognitiveCheckResult(
        harness=resolved_harness,
        model=resolved_model,
        output=output_text,
        input_tokens=total_input_tokens,
        output_tokens=ephemeral_result.output_tokens,
        cost_usd=cost_usd,
        is_priced=is_priced,
        elapsed_seconds=max(0.0, time.monotonic() - started_at),
        pillar_verdicts=verdicts,
        budget_stopped=budget_stopped,
    )
    return dataclasses.replace(
        result,
        report_path=persist_workflow_check_report(bundle=bundle, result=result),
    )


async def resolve_check_harness(config: Config, *, task_text: str = "") -> CanonicalHarness:
    """Resolve an installed, signed-in CLI harness for Layer-2 pre-flight walkthrough."""
    model = (config.workflow.entry_model or "").strip() or None
    if config.workflow.harness is not None:
        harness = canonical_harness_name(config.workflow.harness)
        if not await get_agent_runtime_class(harness).ensure_ephemeral_standby(model=model):
            raise RuntimeError(f"Harness {harness!r} is not installed or signed in.")
        return harness

    family_harnesses = {
        "google": ("antigravity", "pi"),
        "anthropic": ("claude",),
        "openai": ("pi", "codex"),
    }
    detected = detect_default_harness()
    raw_order = (
        *(match.group(1) or match.group(2) for match in _TASK_HARNESS_RE.finditer(task_text)),
        *(("pi",) if model and "/" in model else ()),
        *(family_harnesses.get(infer_model_family("", model), ()) if model else ()),
        *((detected,) if detected is not None else ()),
        AgentConfig.harness,
        *_HARNESS_FALLBACK_ORDER,
    )
    for candidate in dict.fromkeys(
        canonical_harness_name(raw_name.lower()) for raw_name in raw_order if raw_name
    ):
        runtime_cls = get_agent_runtime_class(candidate)
        if runtime_cls.supports_ephemeral_subagent and await runtime_cls.ensure_ephemeral_standby(
            model=model
        ):
            return candidate
    raise RuntimeError("No signed-in ForeRSI CLI harness available; pass `--static-only`.")


def build_source_walkthrough_prompt(
    bundle: WorkflowCheckBundle,
    *,
    task_file: Path | None = None,
    reference_directories: Sequence[Path] = (),
) -> str:
    """Build a read-only walkthrough prompt pointing directly to real `.py` and `.j2` files."""
    runtime_root = Path(__file__).resolve().parents[1]
    python_files = list(
        dict.fromkeys(
            file_path.resolve()
            for source_dir in bundle.source_dirs
            if source_dir.name not in ("prompts", "standards")
            for file_path in sorted(source_dir.rglob("*.py"))
            if "__pycache__" not in file_path.parts
        )
    )
    template_files = list(
        dict.fromkeys(
            file_path.resolve()
            for source_dir in bundle.source_dirs
            for file_path in sorted(source_dir.rglob("*.j2"))
            if "__pycache__" not in file_path.parts
        )
    )
    context_lines = [
        f"- Read-only `--reference`: `{ref_dir.resolve()}`" for ref_dir in reference_directories
    ]
    if task_file is not None and task_file.is_file():
        context_lines.insert(0, f"- Operator `--task`: `{task_file.resolve()}`")

    graph_lines = [
        f"- `{graph.graph_name}` ({graph.role_name}): "
        + "; ".join(
            f"{state}->[{','.join(next_states)}]" for state, _, _, next_states in graph.steps
        )
        for graph in bundle.state_graphs
    ]
    tool_lines = [
        f"- `{role_name}`: "
        + ", ".join(
            f"`{tool_name}({','.join(f'{param}*' if param in set(meta.get('required', ())) else param for param in meta.get('properties', ()))})`"
            for tool_name, meta in sorted(role_tools.items())
        )
        for role_name, role_tools in bundle.mcp_schemas.items()
    ]
    return "\n\n".join(
        [
            f"# Pre-Flight Workflow Logic Walkthrough: `{bundle.workflow_name}` (`{bundle.workflow_spec}`)\n\n"
            "You are an independent, zero-history, read-only pre-flight reviewer answering directly to the operator. "
            "Layer-1 verified syntax, `StateGraph` topology, `.j2` template resolution, and FastMCP schemas.\n"
            "Start by stating what healthy execution requires, then read the complete real Python source files and "
            "`.j2` templates on disk firsthand via read-only tools (`read`, `grep`, `find`, `ls`) before trusting any "
            "summary or comment. Never edit files.",
            "## Real Source Paths (Read Firsthand)\n"
            "### Directories\n"
            + "\n".join(f"- `{directory}`" for directory in bundle.source_dirs)
            + f"\n### Shared Runtime Root\n- `{runtime_root}` "
            "(follow cross-layer calls into `base_agent.py`, `exploration_pool/`, `handoffs/`, `knowledge/`, `monitoring/`)\n"
            + "### Python Modules\n"
            + ("\n".join(f"- `{file_path}`" for file_path in python_files) or "- (none)")
            + "\n### Jinja2 Templates\n"
            + ("\n".join(f"- `{file_path}`" for file_path in template_files) or "- (none)")
            + "\n### Context\n"
            + ("\n".join(context_lines) or "- No `--task` or `--reference` supplied."),
            "## Verified Contracts\n### StateGraphs\n"
            + ("\n".join(graph_lines) or "- (none)")
            + "\n### FastMCP Tools (`*`=required)\n"
            + ("\n".join(tool_lines) or "- (none)"),
            "## Defects to Hunt For\n"
            "1. Concurrency races & liveness: slot collapse, wakeup starvation, lock ordering hazards, blocking event-loop I/O, unsafe cancellation.\n"
            "2. State-machine deadlocks & recovery: stuck transitions, broken resume/standby reload, stale locks, lost cross-turn handoffs.\n"
            "3. Rollback & isolation gaps: `.workflow-switch` or rollback holes, `--reference` mutation risk, blind-review leakage, uncleaned failure paths.\n"
            "4. Prompt vs code contradictions: `.j2` variables, instructions, or exit rules disagreeing with Python call-sites, MCP schemas, or `StateGraph` edges.\n"
            "5. Overfitting, noise & ceiling protection: check whether evaluation and blind review guard against held-out tuning, metric variance, and gradual bloat from `#0`, while protecting working first-generation architecture shifts and clean subtractive rebuilds instead of choking them with local-tweak bias.\n"
            "6. Research depth & scalable living knowledge: check whether roles have real room and incentives for deep study (first-principles modeling of failure cases, external papers/repos/docs, clean rebuilds, cross-branch recombination), whether `knowledge/` cards are actively merged, revised, and pruned instead of piling up stale or unread, and whether lookup scales to hundreds or thousands of cards (progressive two-level `index.md` -> `<category>/index.md` + `rg` on demand, never dumping full cards or giant flat indexes into every prompt) while treating cards as falsifiable hypotheses.\n"
            "7. Progress velocity & experiment efficiency: check whether the workflow avoids long plateaus and high-rejection churn, gives `Experimenter` full autonomy to optimize experiment commands (fast screening, early stopping, batching, hot reuse rather than burning slow full evals for debugging), and supports causal root-cause diagnosis on flat/regressed results instead of blind black-box retries.\n"
            "8. Design cleanliness & task purity: flag redundant wrapper layers, hardcoded single-task heuristics, negative ban walls over clear positive goals, or (when `--task` is provided) unverified micro-hypotheses and prior-session bias baked into the task spec that lock explorers into narrow local grooves.",
            "## Three-Pillar Gate Output\n"
            "Start directly with this Markdown table (`READY`=exit 0, `RISK`=exit 3, `BLOCKED`=exit 1), citing real `path:line` read firsthand:\n\n"
            "| Pillar | Verdict | Primary Source Evidence & Consequence (`path:line`) |\n"
            "| --- | --- | --- |\n"
            "| Pillar 1 (Goal & Deliverable Integrity) | READY / RISK / BLOCKED | ... |\n"
            "| Pillar 2 (Concurrency, State Machine & Rollback Safety) | READY / RISK / BLOCKED | ... |\n"
            "| Pillar 3 (Prompt, Tool Contract & Principle Alignment) | READY / RISK / BLOCKED | ... |\n\n"
            "Follow with concise `## Findings` (`path:line`) and `## Actionable Fixes` if any pillar is not `READY`.",
        ]
    )
