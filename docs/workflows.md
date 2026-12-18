<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Workflows and Custom Extensions

English | [简体中文](workflows_zh.md)

ForeRSI separates team orchestration from native agent CLIs and session storage. All workflows run on the same scheduling, exploration-graph, and knowledge-base engine, and partition cleanly into four orthogonal categories under `src/forersi/workflows/`, each self-declaring its `workflow_name`:

For task writing and day-to-day session operation, see the [User Guide](guide.md). For command-line flags and session management commands, see the [CLI Reference](cli.md).

## Four Workflow Categories: Task, RSI, Repository Maintenance, and Companion Sidecars

| Category | Optimization or audit target | Built-in & custom targets | Role team | Deliverable |
| --- | --- | --- | --- | --- |
| Task workflows (`workflows/task/`) | Concrete codebase, algorithm, or research objective | `--workflow task-default`, `--workflow task-inference`, `--workflow <dir>` | `Coordinator`, `Explorer`, `Experimenter` (with companion `Checker` and `Watchdog` sidecars) | Verified code solution, `report.md`, and domain `knowledge_base/` |
| RSI workflows (`workflows/rsi/`) | A task workflow itself (`workflow.py`, role prompts, validation hooks, and knowledge base) | `--workflow rsi-default` (and domain subclasses `rsi-<domain>`) | `Coordinator`, `Supervisor`, `Checker` | Verified reusable workflow directory loadable via `--workflow <dir>` or live hot-switch |
| Repository maintenance workflows (`workflows/maintain/`) | ForeRSI repository code consolidation, blank-slate refactoring, and 4-pass PR review | `--workflow forersi-maintain` (paired with standalone `.agents/skills/forersi-maintain/SKILL.md`) | `Coordinator`, `Maintainer`, `Checker` | Isolated Git worktree commits passing all local gates, 4-pass blind review report, and optional user-authorized PR |
| Companion sidecar workflows (`workflows/sidecar/`) | Independent verification, trajectory supervision, or knowledge curation for a session | `--workflow sidecar-checker`, `--workflow sidecar-watchdog`, `--workflow sidecar-knowledge` | `Coordinator` + lead (`Verifier` / `Auditor` / `Curator`) + blind `Checker` | Verified node verdicts, Watchdog reviews/interventions, or validated `knowledge_base/` trees |

The four categories compose cleanly: task workflows execute concrete engineering work while delegating verification and oversight to single-owner companion sidecars (`<session>/subworkflows/sidecar-checker/` and `<session>/subworkflows/sidecar-watchdog/`, which can also run standalone via `--workflow sidecar-* --reference <session>`); when recurring workflow bottlenecks appear across runs, an RSI workflow takes that task workflow as baseline `#0` and produces a faster reusable workflow directory; and once discoveries are ready for upstream consolidation or pull-request review, `forersi-maintain` lands blank-slate repository changes inside isolated Git worktrees with four-pass full-module verification.

## Runtime Architecture Overview

Every ForeRSI session coordinates three decoupled layers so workflow authors focus on Python orchestration logic:

| Layer | Core types and modules | Responsibility |
| --- | --- | --- |
| Workflow orchestration | `BaseWorkflow`, `TaskPoolWorkflow`, `BaseCoordinatorAgent`, `SharedCache`, `WorkflowRunner`, `Workgroups`, `AgentScheduler`, `BaseAgent` | Manages role registration, per-allocation backend/model quotas, workgroup lifecycles, standby/resume control, scoped team messaging, step-scoped MCP validation, and shared caches. |
| Native agent runtimes | `AgentRuntime` adapters (`pi`, `codex`, `claude`, `agy`), `ToolMcpHost`, `collect_session_usage` | Verifies CLI credentials, opens foreground entry panes and headless background turns in `forersi-terminal` with isolated loopback MCP endpoints, preserves continuous auto-compacted sessions, and tracks deduplicated token usage and cost. |
| Session storage and views | `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`, `SharedDocs`, `Work progress` TUI | Persists the exploration graph, per-node records, scoped `shared/` docs and message channels (`global`, `workgroup`, and `member`), `knowledge_base/` entries, progress charts, and live `report.md` under `<output-dir>/<session>/`. |

### Lifecycle Ownership

`WorkflowRunner` owns the outer session lifecycle around a `BaseWorkflow` instance:

1. Validates the session output directory (`<output-dir>/<session>/`), binds the shared cache (`--cache-dir`), and writes `runtime/workflow.json` with `WorkflowState.RUNNING` and the host process identity.
2. Starts `workflow.tool_mcp_host.serve()`, opening an ephemeral loopback HTTP router on `127.0.0.1` that mounts a unique MCP endpoint per active agent.
3. Calls `await workflow.run(workspace_id)`, which runs `run_workflow(workspace_id)` inside `self.subflow_tasks`, invokes `close_workflow()`, and closes all workgroups on exit.
4. Persists the terminal `WorkflowState` (`completed`, `stopped`, or `failed`) in `runtime/workflow.json`.

Within a workflow, `AgentScheduler` tracks role quotas (`AgentAllocation`, including per-role `max_subagents` concurrency caps defaulting to `5`), balances active dispatch proportionally across multi-model allocations, assigns sequential member names (`explorer-1`, `checker-1`), and automatically fails over exhausted `(harness, model)` allocations onto remaining healthy active or `quota: 0` fallback models configured on the same role so team concurrency stays steady. Each `BaseAgent` binds its role-specific MCP tools alongside shared `list_team_members`, `send_team_message` (`scope="global" | "workgroup" | "member"`), and `delegate_subagent` tools and drives turns natively through its CLI adapter (`AgentRuntime`, executing unviewed background turns headlessly across `pi`, `codex`, `claude`, and `agy`), while `collect_session_usage` attributes parent turns, native subagents, and headless `delegate_subagent` runs (`agy`, `codex`, `claude`, `pi`) to the owning member, role, and exploration node.

## Task Workflows: Built-in `task-default` and `task-inference`

### General Task Workflow (`task-default`)

`TaskDefaultWorkflow` (`--workflow task-default`, located under `forersi/workflows/task/default/`) coordinates `Coordinator`, `Explorer`, and `Experimenter` directly while mounting `sidecar-checker` and `sidecar-watchdog` as single-owner companion subworkflows.

#### Roles and Pool Layout

| Role | Placement | Responsibilities | Role MCP tools |
| --- | --- | --- | --- |
| `Coordinator` | `global` entry workgroup | Converts `--task` or live user instructions into typed `TaskRevision` updates, manages quotas and budgets, and controls pause, stop, or resume. | `submit_task`, `resume_workflow`, `stop_workflow`, `request_exploration_direction`, `relay_experiment_result`, `confirm_experiment_cleanup` |
| `Explorer` | `explorers` pool | Establishes baseline `#0` (or imports compatible `--reference` frontier nodes), maintains one continuous auto-compacted conversation across nodes, implements one cohesive hypothesis per isolated worktree, analyzes async results in warm context, and submits metric or foundation milestones for `mature` review. | `announce_exploration_focus`, `submit_exploration_item`, `submit_reference_adoption`, `report_no_viable_direction`, `switch_primary_parent`, `submit_exploration_update`, `submit_next_action` |
| `Experimenter` | `experimenters` pool | Live-verifies shared locks, warm environments, progressive fast-screening, and `experiment_runbook.md` upfront and continuously evolves `shared/` fast screens, micro-probes, and evaluation harnesses across later waves as deeper bottlenecks emerge; independently assesses pre-run expected frontier gains and prunes low-ceiling/duplicate queue entries (including while execution resources are busy), claims top-ranked runs in a continuous conversation, fast-bounces pre-measurement startup faults, aborts clear early regressions, verifies cleanup, and submits structured metrics. | `assess_queued_experiment`, `claim_experiment`, `return_queued_experiment`, `set_experiment_resources`, `set_experiment_capacity`, `track_experiment`, `list_experiments`, `confirm_experiment_cleanup`, `submit_experiment_report` |
| `Checker` (`sidecar-checker`) | `<session>/subworkflows/sidecar-checker/` | Runs fast 1-step blind `Checker` audits for `--reference` imports and `#0` baseline, and 2-step verification for candidate `#1+` (`Verifier` in an isolated workspace bouncing clear defects in 1 turn, escalating clean candidates to coalesced cross-family blind `Checker` batches). | `submit_verification_probe`, `submit_publication_check`, `submit_reference_check` |
| `Watchdog` (`sidecar-watchdog`) | `<session>/subworkflows/sidecar-watchdog/` | Wakes reactively on progress deltas or stagnation anomalies in a continuous `Auditor` conversation with full direct file-modification authority across `<session>/` (`shared/`, `knowledge_base/`, `workspaces/`, and `.workflow-switch`), running a 5-step strategic brain and quality-gate state machine (`WatchdogEvidenceAudit` -> `WatchdogCeilingAndExternalBenchmark` -> `WatchdogDynamicsDiagnosis` -> `WatchdogDeepIssueExcavation` whenever any issue is spotted -> `WatchdogAuditDecision`); checks `task_file` and `operator_intent.md` compliance, benchmarks the live frontier against external SOTA and physical/design ceilings, protects deep multi-step breakthroughs while closing unstaffed objectives, publishes `observe` reviews, peer nudges, and front-prioritized `requested_directions` directly, and routes direct file edits (`modified_paths`) and state-mutating `intervene` actions (`invalidate_measurements`, `demote_mature_nodes`, queue cancellations, and quota rebalancing) through primary-source-verified blind `Checker` review before finalizing. | `submit_watchdog_evidence_audit`, `submit_watchdog_ceiling_benchmark`, `submit_watchdog_dynamics_diagnosis`, `submit_watchdog_deep_issue_excavation`, `submit_watchdog_audit`, `submit_intervention_check` |

#### Execution Flow

```mermaid
flowchart TD
    Start["Coordinator publishes TaskRevision (submit_task)"] --> Seed["Lead Explorer adopts --reference frontier or distills target_profile.md and registers #0"]
    Seed -->|"Unmeasured #0"| BasePub{"Checker audits #0 publication"}
    Seed -->|"Experiment requested"| BaseExp["Head-queue #0 on experimenters pool"]
    BaseExp --> BaseConclude["Explorer analyzes #0 measurement"]
    BaseConclude -->|"In-node fix (retry / advance)"| Seed
    BaseConclude --> BasePub
    BasePub -->|"Rework"| Seed
    BasePub -->|"Approved"| OpenPool["Open explorers pool (explorer-1..K) in parallel"]
    OpenPool --> NextTask{"Ready conclusion in queue?"}
    NextTask -->|"Yes (FIFO after #0)"| Conclude["Author Explorer concludes results in its continuous warm session"]
    NextTask -->|"No"| Propose["Explorer reads frontier_brief.md and registers candidate (#ID)"]
    Propose --> Implement["Isolated checkout: implement, probe, and write record/spec .md"]
    Implement -->|"Queue async experiment"| ExpQueue["Explorer freed immediately; Experimenter leases units and runs"]
    ExpQueue -->|"Pre-measurement fault (retire=false)"| Implement
    ExpQueue --> ExpReport["Experimenter writes experiment_report.md + .json and releases units"]
    ExpReport --> ReadyQueue["Push #ID onto ready_to_conclude and refresh report.md + frontier_brief.md"]
    ReadyQueue --> NextTask
    Implement -->|"Unmeasured foundation"| Conclude
    Conclude -->|"In-node loop (retry / advance_experiment)"| Implement
    Conclude -->|"Self-checked retirement (publish=false)"| NextTask
    Conclude -->|"publish=true or finish"| PubCheck{"Batch Checker audits publication / finish"}
    PubCheck -->|"Rework"| Conclude
    PubCheck -->|"Approved"| Publish["Promote mature checkout or reclaim retired workspace"]
    Publish --> NextTask
    Start --> Watchdog["sidecar-watchdog audits deltas, requests syntheses, and compacts knowledge_base/"]
```

The default task workflow executes in four coordinated stages:

1. Task publication and live revisions: `Coordinator` publishes the initial `TaskRevision` and launches exploration, experiment, Watchdog, and reporting subflows concurrently. Requirement changes steer active turns immediately, while quota or budget updates queue cleanly without interrupting running benchmarks.
2. Baseline setup, continuous sessions, and asynchronous exploration: The lead `Explorer` adopts verified `--reference` nodes or registers `#0` and writes `shared/target_profile.md` while opening `explorers` concurrency. Each `Explorer` keeps one continuous auto-compacted conversation across nodes, implements one cohesive hypothesis per isolated worktree, frees its slot immediately after queuing `experiment_spec`, and prioritizes concluding its own completed experiments in warm context before `Checker` audits `mature` promotions.
3. Live harness evolution, menu-based selection, and early abort: The lead `Experimenter` live-verifies atomic locks, warm reuse, and progressive fast-screening before Wave 1, continuously refines `shared/` fast screens, probes, and harnesses across later waves whenever new bottlenecks or rising evaluation latency emerge, and claims high-value runs from the pending menu in a continuous conversation. Duplicate ideas retire immediately, pre-measurement startup errors bounce back to the author `Explorer`, and clear early regressions abort early to free execution resources.
   A rejected return preserves the assignment for retry. The pool restores missing completion watchers and recovers validated reports for interrupted runs. Overdue checks never interrupt an active turn. After two consecutive stalls, an idle peer can take over the run and its exclusive leases between turns. Unverified resources stay reserved until an `Experimenter` confirms release. After ten minutes, the pool requests a `Watchdog` review without interrupting cleanup.
4. Live reporting and anomaly-driven oversight: Store updates refresh `report.md`, `frontier_brief.md`, and progress charts automatically. `Watchdog` wakes on milestones and anomalies with full direct file-modification authority across `<session>/` (`shared/`, `knowledge_base/`, `workspaces/`, and `.workflow-switch`), inspecting full source files, `operator_intent.md`, and raw transcripts, benchmarking remaining headroom against external SOTA and physical/design ceilings, directly repairing broken `shared/` harnesses or `knowledge_base/` articles, invalidating truncated measurements (`invalidate_measurements`) or demoting tainted `mature` nodes (`demote_mature_nodes`), triggering cross-branch syntheses, and rebalancing quotas.

### Inference Optimization Task Workflow (`task-inference`)

`TaskInferenceWorkflow` (`--workflow task-inference`, located under `forersi/workflows/task/inference/`) subclasses `TaskDefaultWorkflow` to customize inference engines for a specific model, accelerator topology, and concurrency workload:

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

It extends `TaskDefaultWorkflow` with three domain capabilities:

- Model, silicon, and workload profiling: Distills layer shapes, memory budgets, and roofline bounds into `shared/target_profile.md`, and live-verifies GPU topology, NUMA affinity, locks, and warm weight/server startup timings in `shared/experiment_runbook.md`.
- 18-category inference knowledge base: Ships structured guidance covering attention, MoE, speculative decoding, quantization, kernel fusion, CUDA Graphs, collectives, disaggregated serving, and KV scheduling under `forersi/workflows/task/inference/knowledge_base/`.
- Tiered warm screening and parity gates: Persists compiler and weight caches across runs, explores better quantized weights/mixed-precision recipes and speculative drafters alongside kernel/graph architectures within the task's quality floor, screens local edits in seconds (`status: "reference"`), verifies completed request/token workload parity against `#0` (`status: "valid"`), and merges orthogonal wins into one clean trunk.

## Companion Sidecar Workflows (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`)

Sidecar workflows under `forersi/workflows/sidecar/` encapsulate verification, oversight, and knowledge curation as modular subworkflows:

- `SidecarCheckerWorkflow` (`--workflow sidecar-checker` in `forersi/workflows/sidecar/checker/`): Lazily attached by `TaskDefaultWorkflow` under `<session>/subworkflows/sidecar-checker/`, or runnable standalone against saved `--reference` sessions to audit nodes without mutating target checkouts.
- `SidecarWatchdogWorkflow` (`--workflow sidecar-watchdog` in `forersi/workflows/sidecar/watchdog/`): Lazily attached under `<session>/subworkflows/sidecar-watchdog/` (or standalone via `--reference`), running a 5-step highest-authority `Auditor` strategic-brain, external-ceiling, and quality-gate pipeline with full direct file-modification permissions across `<session>/` (`shared/`, `knowledge_base/`, `workspaces/`, and `.workflow-switch`), combining `observe` nudges and front-prioritized directions with primary-source-verified blind-`Checker` `intervene` repairs.
- `SidecarKnowledgeWorkflow` (`--workflow sidecar-knowledge` in `forersi/workflows/sidecar/knowledge/`): Coordinates `Coordinator`, `Curator`, and `Checker` on `LeadCheckerPoolWorkflow` to curate offline community research and consolidate empirical findings from prior sessions or evolved workflows into formal `knowledge_base/` trees:

```bash
forersi --session inference-kb \
  --workflow sidecar-knowledge \
  --reference sglang-round1
```

  - Baseline inventory and isolated batch workspaces: `#0` snapshots an existing formal workflow `knowledge_base/` (such as `task-inference` or `task-default`) or initializes clean empty indices under `workspaces/0-<slug>/knowledge_base/`, while derived nodes `#1..#K` curate cohesive thematic batches (`add`, `upgrade & merge`, and `prune`).
  - Primary-source horizon and blind verification: `Curator` verifies upstream source code, papers, and `--reference` trajectories while framing community baselines alongside their underlying assumptions and physical-limit gaps; `Checker` audits every entry diff across single- or multi-parent baselines in a fresh conversation before mirroring approved trees to `<session>/knowledge_base/` (and any authorized `sync_target_dir`).

## RSI Workflows: Built-in `rsi-default` and Directory Evolution

`RsiDefaultWorkflow` (`--workflow rsi-default`, located under `forersi/workflows/rsi/default/`) treats a task workflow directory as its `#0` codebase and coordinates three roles (`Coordinator`, `Supervisor`, `Checker`) to diagnose, author, and validate upgraded workflows:

```bash
# Diagnose prior task trajectories and evolve the task-inference workflow
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-default/rsi-inference.md

# Load any resulting mature workflow directory directly on new tasks
forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

- Zero-idle-token monitoring and direct primary-source inspection across every step: On turn 1, `Supervisor` snapshots an existing workflow (or creates a new `workspaces/0-<slug>/` directory from scratch) as `#0`. Between turns, `SessionMonitor` watches inner task progress locally at zero token cost and wakes `Supervisor` on milestones or faults with direct paths to raw main and companion-subworkflow transcripts, SQLite lineage records, raw `artifacts/`, `shared/` evaluation scripts, candidate checkouts, and workflow source files (treating `report.md`, `frontier_brief.md`, `record.md`, `experiment_report.md`, and `watchdog/` digests strictly as deliverables under audit rather than trusted evidence, and rejecting report-only inspection submissions).
- Multi-step evolution, any-issue deep excavation, historical-pitfall & principle-guided design, post-edit dead-code/ownership audit, and 3-pass `Checker` audit: `Supervisor` runs an explicit multi-step state machine (`PrimaryEvidenceCheck` -> `ResearchDynamicsDiagnosis` -> dedicated `DeepIssueExcavation` whenever any problem, anomaly, stagnation, or correction is discovered -> `WorkflowDesignPlan` verifying `git log`/inheritance invariants, downstream consumer paths, and past pitfalls alongside 6-month scalability -> `WorkflowChangeExecution` -> `WorkflowArchitectureAndCraftAudit` auditing full modules for dead/write-only/redundant code subtraction, single-owner decomposition, and deterministic `forersi.workflows.maintain.craft_audit` hygiene -> `SupervisionTurnDecision`) so finding even a single problem triggers a comprehensive sweep across untouched collaborating roles and earlier inner records, a principle-guided blank-slate design, and a post-edit dead-code and single-owner review before deploying or promoting candidate directories `workspaces/<id>-<name>/`. `Checker` wakes in a fresh conversation and executes three sequential passes (`WorkflowCodeAndCraftAudit` backed by `craft_audit` -> `InnerEvidenceAndDynamicsAudit` -> `WorkflowCheckDecision`, deterministically blocking approval whenever any pass records defects) before `mature` promotion or `finish`.
- Clean hot-switching and standalone reuse: `Supervisor` controls inner runs strictly through session boundaries, supporting live hot-switches via `<inner>/runtime/.workflow-switch` (with automatic backup under `runtime/workflow_archive/` and instant fault rollback) so every `mature` workflow directory runs identically via `forersi --workflow <dir>`.

## Repository Maintenance Workflows: Built-in `forersi-maintain`

`ForersiMaintainWorkflow` (`--workflow forersi-maintain`, located under `forersi/workflows/maintain/default/` and paired with the standalone cross-agent skill `.agents/skills/forersi-maintain/SKILL.md`) coordinates `Coordinator`, `Maintainer`, and `Checker` across four everyday Layer-3 missions: proactively discovering deep issues in `outputs/<session>` runs and the codebase (`audit` and `evolve`), polishing built-in workflows and anti-laziness state machines, consolidating reusable `knowledge_base/` articles and diagnostic tools, refining ForeRSI full-stack runtime/TUI/terminal/docs code, and executing 4-pass full-module PR reviews (`review_pr`):

```bash
forersi --session consolidate-runtime \
  --workflow forersi-maintain \
  --reference rsi-inference
```

- Eight-step isolated worktree maintenance with 3-route planning, full-module dead-code subtraction, and `craft_audit` hygiene checks: `Maintainer` executes one focused step at a time (`HistoryAndImpactAudit` -> dedicated `MaintenanceDeepIssueExcavation` whenever any defect, PR issue, or correction is discovered -> `BlankSlateDesignPlan` comparing upstream dissolution, agent autonomy, and additive mechanics while recording protected invariants and downstream consumer traces -> `WorktreeImplementationReport` -> `ModuleArchitectureSelfAudit` reading complete modules end to end for repo-wide dead/write-only/retired-concept subtraction, single-owner decomposition, and top-down symbol ordering alongside `forersi.workflows.maintain.craft_audit` hygiene checks -> `CraftAndSymmetrySelfAudit` checking 3-OS/4-harness symmetry, task-agnosticism, UI, and bilingual docs -> `WorktreeVerificationReport` checking local tests and build-artifact cleanup -> `MaintenanceTurnDecision`), checking out every candidate under an isolated Git worktree (`workspaces/<id>-<slug>/`) so uncommitted files in the primary checkout are never disturbed.
- Zero-poisoning four-pass full-module blind `Checker` and explicit PR authorization: `Checker` wakes in a fresh conversation with zero author persuasion narrative in `evolve` mode and executes four sequential passes directly over underlying worktree files, `git diff`/`git log`, and raw artifacts (`Pass1FunctionalReview` verifying raw-intent premise, zero-ceremony UX, complete modified/caller reads, and symmetric paths -> `Pass2ArchitectureAndAgnosticismReview` verifying historical invariants, causal bounds, repo-wide dead-code/retired-concept subtraction, single-owner layout, and optimization-task-agnosticism -> `Pass3CraftUiAndDocsReview` running `craft_audit` and concrete searches for `_foo`, naming, SPDX headers, docstrings, anti-buzzword prose, and bold-free EN/ZH docs -> `MaintenanceCheckDecision` verifying live worktree cleanliness and deterministically blocking approval if any earlier pass recorded defects). Remote `git push` and `gh pr` commands remain blocked by default (`allow_remote_pr_actions=false`) unless explicitly authorized by the user.
- Default Turn-1 cross-agent skill parity without launching `forersi`: Any coding agent working directly inside the `fore-rsi` repository in Antigravity, Codex, Claude Code, or Pi loads `.agents/skills/forersi-maintain/SKILL.md` by default on Turn 1 (paired 1-to-1 with `--workflow forersi-maintain`) for fast, accurate, stable work: direct fast path for clear 1–2 file fixes, and full 8-step 3-route planning, full-module dead-code subtraction, `python -m forersi.workflows.maintain.craft_audit --strict`, full local verification, and zero-poisoning fresh-context 4-pass blind `Checker` review on major structural or PR changes.

## Build a Custom Workflow

Custom workflows use the same scheduling, terminal pane management, and MCP tool infrastructure as `TaskDefaultWorkflow`. Import the public SDK symbols directly from `forersi`.

### Complete Example: Iterative Code-Review Workflow

Save the following module as `review_workflow.py` in your project directory. It pairs an interactive `Author` entry agent with a `Reviewer` workgroup that checks workspace changes and requests revisions until approved or `--max-attempts` is exhausted.

```python
import asyncio
from pathlib import Path
from typing import Literal
from forersi import (
    AgentConfig,
    BaseAgent,
    BaseWorkflow,
    ExpectedToolCalls,
    Workgroup,
    WorkflowConfig,
    WorkflowState,
    register_agent_tool,
)


async def submit_draft(summary: str, *, author: "AuthorAgent") -> dict[str, object]:
    """Submit a summary of the current workspace changes for review."""
    if author.active_step_calls is not None:
        author.require_tool_submission("submit_draft")
    author.latest_summary = summary
    author.draft_ready.set()
    return {"submitted": True}


async def submit_verdict(
    approved: bool, summary: str, *, reviewer: "ReviewerAgent"
) -> dict[str, object]:
    """Record whether the reviewed changes are approved and summarize findings."""
    reviewer.require_tool_submission("submit_verdict")
    reviewer.verdict = (approved, summary)
    return {"approved": approved}


class AuthorAgent(BaseAgent):
    role_name = "Author"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        self.draft_ready = asyncio.Event()
        self.latest_summary = ""
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[register_agent_tool(submit_draft, author=self)],
        )
        self.system_prompt = "You are the Author. Implement the request or review feedback, then call submit_draft with a concise summary."

    async def revise(self, prompt: str) -> bool:
        self.draft_ready.clear()
        return await self.request_submission(
            prompt, ExpectedToolCalls(step="draft", tools=frozenset({"submit_draft"}))
        )


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        self.verdict: tuple[bool, str] | None = None
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[register_agent_tool(submit_verdict, reviewer=self)],
        )
        self.system_prompt = "You are the Reviewer. Inspect the workspace diff and tests, then call submit_verdict with your decision."

    async def review(self, summary: str) -> tuple[bool, str] | None:
        self.verdict = None
        prompt = f"Review the current workspace changes.\n\nAuthor summary:\n{summary}"
        ok = await self.request_submission(
            prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"}))
        )
        return self.verdict if ok else None


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {AuthorAgent.role_name: AuthorAgent, ReviewerAgent.role_name: ReviewerAgent}

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.review_log = session_directory / "latest_review.md"
        self.checkpoint_file = self.workflow_runtime_directory / "checkpoint.json"

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(
            workspace_id=workspace_id, agents=(ReviewerAgent,)
        )
        reviewer = review_group.member(ReviewerAgent)
        if self.config.task is not None:
            if not await author.revise(
                f"Implement the task in {self.config.task} and call submit_draft."
            ):
                return WorkflowState.STOPPED
        else:
            await author.draft_ready.wait()

        for _ in range(self.config.max_attempts):
            verdict = await reviewer.review(author.latest_summary)
            if verdict is None:
                return WorkflowState.STOPPED
            approved, summary = verdict
            self.review_log.write_text(summary + "\n", encoding="utf-8")
            if approved:
                return None
            if not await author.revise(
                f"Address this review feedback and call submit_draft:\n\n{summary}"
            ):
                return WorkflowState.STOPPED
        return WorkflowState.STOPPED
```

### Step-by-Step Breakdown

#### 1. Define Async MCP Role Tools

Role tools are `async def` callables returning `dict[str, object]`. MCP derives the tool's JSON input schema from the function signature and docstring:

- Register MCP tools only for transactional workflow state transitions, cross-workgroup wakeups, and shared session store writes; let agents use their native Bash, Python, and file tools directly for CLI execution, directory copies, file inspection, and local verification scripts.
- Accept model-supplied arguments as typed parameters (`approved: bool`, `summary: str`) and accept private runtime state as keyword-only parameters (`*, reviewer: "ReviewerAgent"`).
- Bind private dependencies per agent instance with `register_agent_tool(submit_verdict, reviewer=self)`. `register_agent_tool` strips bound parameter names from the exposed signature so models only see the public inputs.
- Call `agent.require_tool_submission("submit_verdict")` inside workflow-driven step tools to reject calls outside the active step or duplicate submissions within the same turn. For domain validation errors that the agent should fix and retry, raise `ToolError` from `mcp.server.mcpserver.exceptions`.
- When an entry agent can also invoke a tool during an unprompted human turn (like `submit_draft` when `--task` is omitted), check `if author.active_step_calls is not None:` before calling `require_tool_submission`.

#### 2. Subclass `BaseAgent`

Each role subclasses `BaseAgent` and sets a unique class-level `role_name`:

- Match the scheduler constructor contract: `AgentScheduler.create_agent` instantiates roles via `agent_class(agent_name, workgroup, config, workflow=workflow)`. Always accept `(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: MyWorkflow)` in `__init__` and pass bound `tools` to `super().__init__(...)` (`BaseAgent` also binds `list_team_members`, `send_team_message`, and `delegate_subagent` automatically so members can inspect active teammates, broadcast across `global` / `workgroup` / `member` scopes, and delegate bounded helper tasks across any CLI harness).
- Assign `self.system_prompt` in `__init__`. The scheduler launches the native pane immediately after constructing the `BaseAgent` instance and passes `self.system_prompt` to `agent_runtime.start(...)`.
- For single-submission typed steps, declare Pydantic `BaseModel` schemas (`tool_name: ClassVar[str] = "submit_verdict"`) in `step_models = (VerdictDecision,)` on the `BaseAgent` subclass and call `decision = await self.ask(prompt, VerdictDecision, validate=...)` in one line. For multi-call or streaming tools within a turn, use `await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))` (setting `require_all=False` when any one of several tools satisfies the step, and passing `retry_prompt` when retries should avoid repeating side effects).

#### 3. Subclass `BaseWorkflow`

Each workflow subclasses `BaseWorkflow`:

- Set a non-empty `workflow_name` string and declare every role class in `agent_roles = {Role.role_name: Role, ...}`. `BaseWorkflow.__init__` registers `agent_roles` with `AgentScheduler`, giving each declared role an initial default quota of `1` slot. To change quotas dynamically at runtime, use `async with self.agent_scheduler.role_quota_update(allocations):`.
- Separate user deliverables, internal checkpoints, and cross-session caches via the paths exposed on `BaseWorkflow` (`__init__(self, config: WorkflowConfig, session_directory: Path, *, cache_directory: Path | None = None)`): write user-facing reports and artifacts under `self.session_directory` (`<output-dir>/<session>/`), place workflow checkpoints and scratch drafts under `self.workflow_runtime_directory` (`<session>/runtime/workflow/`), and store reusable cross-session repositories, compiler caches, environments, or workflow-scoped caches under `self.shared_cache` (`repos_dir`, `build_dir`, `envs_dir`, and `workflow_dir(self.workflow_name)`). `forersi delete --session <name>` removes `self.session_directory` while preserving `self.shared_cache`.
- Query live token usage and USD cost at any point with `self.collect_usage()` or persist `<session>/runtime/usage.json` via `self.flush_usage()` (`WorkflowRunner` also flushes `runtime/usage.json` automatically on exit) so custom workflows can enforce token/cost budgets or compare workflow designs across effectiveness, efficiency, and cost.
- Launch the primary user-facing agent with `await self.start_entry_agent(AuthorAgent, workspace_id)`, which applies CLI `--model` and `--effort` overrides and focuses its terminal pane.
- Launch additional role instances or multi-role teams with `await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))`, persisting shared context in files under `self.session_directory` or `self.shared_cache` so heterogeneous backends and clean conversation rotations share state without dragging chat transcripts across workgroups.
- Return `None` from `run_workflow` when the workflow completes normally (`WorkflowState.COMPLETED`), or return `WorkflowState.STOPPED` when stopping early due to an explicit stop condition or exhausted step limit. `BaseWorkflow.run` automatically awaits tasks spawned on `self.subflow_tasks` and closes all workgroups during teardown.

## Run and Package a Custom Workflow

ForeRSI loads workflows either directly by Python module path during development or by registered entry-point name when packaged.

### Run Directly from a Local Module

From the directory containing `review_workflow.py` (or the repository root), pass `module:ClassName` or `<path/to/file.py>:ClassName` to `--workflow`:

```bash
forersi --session review-1 --workflow review_workflow:ReviewWorkflow
```

ForeRSI adds the current working directory and Git project root to `sys.path`, verifies that `ReviewWorkflow` is a concrete `BaseWorkflow` subclass with a non-empty `workflow_name`, checks credentials for the selected `--harness`, and opens the terminal workspace. Supply `--task task.md` to start `AuthorAgent` immediately from a Markdown specification instead of waiting for interactive input.

### Distribute as an Installed Plugin

To expose a workflow by short name across projects, register it under the `forersi.workflows` entry-point group in your package's `pyproject.toml`:

```toml
[project.entry-points."forersi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

Install the package into the same environment as `forersi` (for example, `uv tool install --python 3.13 --with ./my-package forersi`, or `pip install -e ./my-package` inside a shared virtual environment), then start sessions using the entry-point name:

```bash
forersi --session review-1 --workflow code-review
```

## Reuse Session Stores and TaskDefaultWorkflow

Custom workflows can reuse ForeRSI's built-in persistence, reporting, and default role implementations:

- Extend `TaskDefaultWorkflow`: Import `TaskDefaultWorkflow` from `forersi` and subclass it when you want the task exploration loop (with attached `sidecar-checker` and `sidecar-watchdog`) plus custom `agent_roles`, `effective_team_roles`, `extra_role_tools`, `effective_watchdog_interval_seconds`, layered `prompts_dirs` (using `{% extends "task-default/<role>/<step>.j2" %}` to override only domain `{% block %}`s), `knowledge_base_dirs`, `extra_prompt_context()` overrides, deterministic submission policy hooks (`validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission`), or additional lifecycle hooks in `run_workflow` and `close_workflow`.
- Invoke subordinate workflows via `BaseWorkflow.run_subworkflow`: Any workflow can call `await self.run_subworkflow(workflow, task=..., node_id=...)` (passing a built-in workflow name such as `"sidecar-knowledge"`, a workflow directory path, or a `BaseWorkflow` subclass) to run a headless child workflow under `<session>/subworkflows/<name>/`. Subworkflows share the parent session's loopback `ToolMcpHost` and `SharedCache`, fold token and USD spend into the parent session and owning `node_id`, and appear directly in the `Subworkflows` section of the owning node's `Proposal` page for 1-click drill-down.
- Populate `Work progress` and `report.md` from a custom `BaseWorkflow`: Import `ExplorationPool`, `ExplorationItem`, `Task`, `ExperimentReport`, `WatchdogReports`, and `KnowledgeBase` from `forersi.workflow_runtimes`, and `write_task_report` from `forersi.reporting.task_report`. Because the built-in `Work progress` TUI reads `explorations/lineage.sqlite3`, `runtime/agent_states.json`, `runtime/task/stop.json`, `watchdog/published.json`, and `knowledge_base/` directly from `self.session_directory` (and lays out `Agent team` columns dynamically from active workgroups plus optional `BaseWorkflow.team_graph_metadata()` keys `pool_queues`, `active_links`, and `control_pools`), any custom workflow or meta-workflow automatically gains interactive lineage and team topology graphs, measurement comparisons, report browsing, and inline knowledge inspection without UI changes.
