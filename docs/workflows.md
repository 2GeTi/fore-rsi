# Workflows and Custom Extensions

English | [简体中文](workflows_zh.md)

ForeRSI separates team orchestration from native agent CLIs and session storage. A workflow defines which agent roles participate, how workgroups collaborate, which MCP tools advance each stage, and when a run finishes. You can run the built-in `default` workflow out of the box or implement custom workflows in Python using the `fore_rsi` public SDK.

For task writing and day-to-day session operation, see the [User Guide](guide.md). For command-line flags and session management commands, see the [CLI Reference](cli.md).

## Architecture Overview

Every ForeRSI session coordinates three independent layers so workflow authors write Python control flow rather than CLI-specific process or transcript adapters.

| Layer | Core types and modules | Responsibility |
| --- | --- | --- |
| Workflow orchestration | `BaseWorkflow`, `WorkflowRunner`, `Workgroups`, `Workgroup`, `AgentScheduler`, `BaseAgent`, `ForkSnapshot`, `ExpectedToolCalls`, `register_agent_tool` | Owns team roles, per-allocation backend/model/effort quotas, workgroup lifecycles, inter-agent messaging, step-scoped MCP tool submissions, and run outcomes. |
| Native agent runtimes | `AgentRuntime` implementations (`pi`, `codex`, `claude`, `antigravity`), `ToolMcpHost` | Installs and authenticates the selected CLI, opens a dedicated pane in the built-in terminal (`fore-rsi-terminal`), serves each agent's isolated loopback MCP endpoint, dispatches queued or steering prompts, detects turn settlement, and forks native conversations. |
| Session storage and views | `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `write_task_report`, `Work progress` TUI | Persists `workflow.json`, task revisions, the SQLite exploration lineage graph, per-item Markdown records, live `report.md` summaries, progress charts, and interactive TUI views under `<cache-dir>/workflows/<session>/`. |

### Lifecycle Ownership

`WorkflowRunner` owns the outer session lifecycle around a `BaseWorkflow` instance:

1. Validates the session directory (`<cache-dir>/workflows/<session>/`) and writes `workflow.json` with `WorkflowState.RUNNING` and the host process identity.
2. Starts `workflow.tool_mcp_host.serve()`, opening an ephemeral loopback HTTP router on `127.0.0.1` that mounts a unique MCP endpoint per active agent.
3. Calls `await workflow.run(workspace_id)`, which runs `run_workflow(workspace_id)` inside `self.subflow_tasks`, invokes `close_workflow()`, and closes all workgroups on exit.
4. Persists the terminal `WorkflowState` (`completed`, `stopped`, or `failed`) in `workflow.json`.

Within a workflow, `AgentScheduler` tracks role quotas (`AgentAllocation`) and assigns sequential member names (`explorer-1`, `checker-1`). Every `BaseAgent` automatically receives three team communication tools (`list_team_members`, `send_team_message`, `read_team_messages`) alongside the role tools bound to that instance. When a settled agent has prepared shared context, calling `await agent.snapshot_fork_source()` captures an immutable `ForkSnapshot` for child workgroups to fork from while letting that agent continue working in its own pane.

## Built-in Default Workflow

`DefaultWorkflow` (`workflow_name = "default"`) implements a general-purpose recursive self-improvement loop across five roles.

### Roles and Workgroup Layout

| Role | Workgroup placement | Responsibilities | Role MCP tools |
| --- | --- | --- | --- |
| `Coordinator` | `global` workgroup (entry agent, receives CLI `--model` and `--effort`) | Converts `--task` or live user conversation into typed `TaskSubmission` revisions, updates role quotas and resource budgets, pauses, stops, or resumes sessions, queues user-requested directions, and relays external experiment reports or cleanup confirmations. | `submit_task`, `resume_workflow`, `stop_workflow`, `request_exploration_direction`, `relay_experiment_result`, `confirm_experiment_cleanup` |
| `Explorer` | Paired 1:1 with `Checker` in exploration workgroups (`workgroup-1` prepares baseline `#0` first) | In `workgroup-1`, studies the repository, registers baseline `#0` with canonical `target_metrics`, captures a `ForkSnapshot` for peer workgroups, concludes `#0`'s measurement (retrying broken baseline commands in place if needed), and continues into candidate rounds; in all exploration workgroups, proposes directions, edits isolated checkouts under `code/`, stages experiments across `micro`, `probe`, and `full` tiers (`advance_experiment`), and concludes items from measured evidence. | `submit_exploration_item`, `report_no_viable_direction`, `submit_exploration_update`, `submit_next_action` |
| `Checker` | Paired 1:1 with `Explorer` in each exploration workgroup | Reviews baseline `#0` setup, direction proposals, implementation diffs, proportional `experiment_tier` plans, round-over-round progress, finish requests, and evidence for declared whole-task `stop_conditions`. | `submit_direction_check`, `submit_exploration_check`, `submit_progress_check`, `submit_finish_check` |
| `Experimenter` | One resident workgroup per active member | Resident `Experimenter` members study deployment and benchmark paths, capture per-harness `ForkSnapshot`s for teammates, lease units dynamically per experiment from the shared `experiment_resources.units` pool (with `required_units` anti-starvation coalescing), run approved `experiment_commands` (`#0` and resumed runs first, then bounded fast-lane priority `micro` < `probe` < `full`), multiplex non-conflicting background runs with automatic PID and timer status checks, verify cleanup, and write `experiment_report.json`. | `set_experiment_resources`, `track_experiment`, `list_experiments`, `submit_experiment_report` |
| `Watchdog` | Dedicated `watchdog` workgroup | Runs every `watchdog_interval_seconds`, inspects member transcripts and `ExplorationPool` records, sends actionable reminders via `send_team_message`, and publishes Markdown reviews. | `submit_watchdog_report` |

### Execution Flow

```mermaid
flowchart TD
    Start["Coordinator publishes TaskRevision (submit_task)"] --> Seed["workgroup-1 studies codebase and registers baseline #0"]
    Seed --> BaseCheck{"Checker reviews #0 setup"}
    BaseCheck -->|"Rework"| Seed
    BaseCheck -->|"Approved"| Snap1["Capture ForkSnapshot v1 (peers fork in parallel)"]
    Snap1 --> Fork["Parallel Explorer + Checker workgroups propose directions"]
    Snap1 -->|"Commands present"| BaseExp["Head-queue #0 on Experimenter team"]
    BaseExp --> BaseConclude{"workgroup-1 concludes #0"}
    BaseConclude -->|"Command error (retry_experiment)"| Seed
    BaseConclude -->|"Settled"| Snap2["Mark #0 mature, capture ForkSnapshot v2, continue in workgroup-1"]
    Snap2 --> Propose
    Fork --> Propose["Explorer proposes direction and claims checkout under code/"]
    Propose --> DirCheck{"Checker reviews direction"}
    DirCheck -->|"Rejected (attempts remain)"| Propose
    DirCheck -->|"Approved"| Implement["Explorer implements change and submits update"]
    Implement --> ImplCheck{"Checker reviews implementation"}
    ImplCheck -->|"Rework"| Implement
    ImplCheck -->|"Approved (no commands)"| Conclude["Explorer analyzes outcome and proposes next action"]
    ImplCheck -->|"Approved (with commands)"| ExpQueue["Experimenter pool leases shared resources and runs commands"]
    ExpQueue --> ExpReport["Experimenter writes experiment_report.json and confirms cleanup"]
    ExpReport --> Pool["ExplorationPool updates SQLite, progress.md, and exploration_record.md"]
    Pool --> Report["DefaultWorkflow refreshes report.md and progress charts"]
    Pool --> Conclude
    Conclude --> NextStep{"Escalate tier, continue, new round, or finish"}
    NextStep -->|"Promote tier (advance_experiment)"| Implement
    NextStep -->|"Next round"| Propose
    NextStep -->|"Branch finished"| Done["Release workgroup slot or refill"]
    Start --> Watchdog["Watchdog periodically inspects transcripts and pool records"]
```

The default workflow executes in four coordinated stages:

1. Task publication and live revisions: `CoordinatorAgent` starts in the `global` workgroup. As soon as `submit_task` publishes the first `TaskRevision` (`task_revision_1.json`) and installs role quotas on `AgentScheduler`, the workflow launches exploration, experiment, Watchdog, and reporting subflows concurrently. Later revisions steer running agents immediately when task requirements change (`mode="steer"`), or queue inbox notices when only quotas, resource pools, or deadlines change.
2. Non-blocking baseline loop, elastic backfill, and parallel exploration: `ExplorationSubflow` opens `workgroup-1` (`Explorer` + `Checker`), which studies the repository, prepares an unedited reference checkout under `<session>/code/`, registers item `#0` with routine `experiment_commands` and canonical `target_metrics`, and runs static `Checker` review. As soon as `#0` passes static review, `workgroup-1` captures a `ForkSnapshot` (`snapshot_fork_source()`) and places `#0` at the head of `ExperimentSubflow` so peer exploration workgroups fork immediately and implement candidates against `#0`'s clean checkout without waiting for `#0`'s GPU run. Whenever an exploration workgroup enters experiment wait and `ExperimentSubflow` has queue headroom, its idle panes pause lazily on demand so a backfill workgroup can keep all configured `Explorer` slots actively working; when an experiment finishes, `ExplorationSubflow` reuses its queue order (`exploration_items_ready_for_analysis` ahead of `resumed_rounds` and `directions_to_select`) and cooperatively preempts a `select_direction` workgroup at pre-proposal boundaries (preferring lock waiters and newest backfills) without interrupting active coding turns. When `#0`'s run finishes, `workgroup-1` concludes `#0`—fixing and retrying `#0` in place via `retry_experiment` if a baseline command errored, or marking `#0` `mature`, refreshing the `ForkSnapshot` with measured baseline context, notifying active peers, and continuing into candidate rounds in its own pane.
3. Hierarchical, shared-pool leased, and multiplexed experimentation: Candidate experiments progress through three tiers—`micro` (standalone operator or module correctness and microbenchmarks without booting the full service), `probe` (single-slice or short-window service checks), and `full` (complete apples-to-apples evaluation against `#0`). When a `micro` or `probe` screen succeeds, the `Explorer` selects `advance_experiment` to archive `experiment_report.stage-<k>-<tier>.json` and promote the same lineage node in place to `probe` or `full`; only `full` runs record `valid` measurements eligible for `publish: true`, `adopted_conditions`, and task-wide `stop_conditions`. Resource units declared in `experiment_resources.units` live in a shared free pool and are leased dynamically per experiment—respecting each item's `required_units` with anti-starvation coalescing for multi-unit jobs, allowing active runs to expand or shrink leases directly from free units via `set_experiment_resources`, and returning leased units automatically to the shared pool once `submit_experiment_report` confirms `resources_released: true`. Resident `Experimenter` agents dispatch `#0` and resumed runs first followed by bounded fast-lane priority (`micro` ahead of `probe` ahead of `full`, with anti-starvation caps for waiting `full` runs), and call `track_experiment` (`state="running"`) to end launch turns immediately for parallel execution (or `state="waiting_for_capacity"` when active runs across the team occupy needed units) while `ExperimentSubflow` wakes owners automatically on local PID exit or scheduled check intervals (`list_experiments` queries live status at any time). Once resource release is confirmed, the waiting `Explorer` + `Checker` workgroup resumes analysis (parking only if a candidate with valid metrics finishes before `#0` settles).
4. Lineage storage, reporting, and oversight: Every update to `ExplorationPool` commits atomically to `exploration_pool/exploration_status.sqlite3` alongside the item's `progress.md` and `exploration_record.md`, waking `DefaultWorkflow` to regenerate `report.md`, CSV tables, and Matplotlib charts under `figures/progress/` (keeping one-off `reference` screening metrics inside per-item records so global charts compare canonical and `valid` series cleanly). In parallel, `WatchdogAgent` periodically audits conversation transcripts and pool records, messaging stalled or drifting teammates and publishing reports under `watchdog_reports/`.

## Build a Custom Workflow

Custom workflows use the same scheduling, terminal pane management, and MCP tool infrastructure as `DefaultWorkflow`. Import the public SDK symbols directly from `fore_rsi`.

### Complete Example: Iterative Code-Review Workflow

Save the following module as `review_workflow.py` in your project directory. It pairs an interactive `Author` entry agent with a `Reviewer` workgroup that checks workspace changes and requests revisions until approved or `--max-attempts` is exhausted.

```python
import asyncio
from pathlib import Path
from typing import Literal
from fore_rsi import (
    AgentConfig, BaseAgent, BaseWorkflow, ExpectedToolCalls,
    Workgroup, WorkflowConfig, WorkflowState, register_agent_tool,
)


async def submit_draft(summary: str, *, author: "AuthorAgent") -> dict[str, object]:
    """Submit a summary of the current workspace changes for review."""
    if author.active_step_calls is not None:
        author.require_tool_submission("submit_draft")
    author.latest_summary = summary
    author.draft_ready.set()
    return {"submitted": True}


async def submit_verdict(approved: bool, summary: str, *, reviewer: "ReviewerAgent") -> dict[str, object]:
    """Record whether the reviewed changes are approved and summarize findings."""
    reviewer.require_tool_submission("submit_verdict")
    reviewer.verdict = (approved, summary)
    return {"approved": approved}


class AuthorAgent(BaseAgent):
    role_name = "Author"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.draft_ready = asyncio.Event()
        self.latest_summary = ""
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_draft, author=self)])
        self.system_prompt = "You are the Author. Implement the request or review feedback, then call submit_draft with a concise summary."

    async def revise(self, prompt: str) -> bool:
        self.draft_ready.clear()
        return await self.request_submission(prompt, ExpectedToolCalls(step="draft", tools=frozenset({"submit_draft"})))


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.verdict: tuple[bool, str] | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_verdict, reviewer=self)])
        self.system_prompt = "You are the Reviewer. Inspect the workspace diff and tests, then call submit_verdict with your decision."

    async def review(self, summary: str) -> tuple[bool, str] | None:
        self.verdict = None
        prompt = f"Review the current workspace changes.\n\nAuthor summary:\n{summary}"
        ok = await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))
        return self.verdict if ok else None


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {AuthorAgent.role_name: AuthorAgent, ReviewerAgent.role_name: ReviewerAgent}

    def __init__(self, config: WorkflowConfig, session_directory: Path) -> None:
        super().__init__(config, session_directory)
        self.review_log = session_directory / "latest_review.md"

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))
        reviewer = review_group.member(ReviewerAgent)
        if self.config.task is not None:
            if not await author.revise(f"Implement the task in {self.config.task} and call submit_draft."):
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
            if not await author.revise(f"Address this review feedback and call submit_draft:\n\n{summary}"):
                return WorkflowState.STOPPED
        return WorkflowState.STOPPED
```

### Step-by-Step Breakdown

#### 1. Define Async MCP Role Tools

Role tools are `async def` callables returning `dict[str, object]`. MCP derives the tool's JSON input schema from the function signature and docstring:

- Accept model-supplied arguments as typed parameters (`approved: bool`, `summary: str`) and accept private runtime state as keyword-only parameters (`*, reviewer: "ReviewerAgent"`).
- Bind private dependencies per agent instance with `register_agent_tool(submit_verdict, reviewer=self)`. `register_agent_tool` strips bound parameter names from the exposed signature so models only see the public inputs.
- Call `agent.require_tool_submission("submit_verdict")` inside workflow-driven step tools to reject calls outside the active step or duplicate submissions within the same turn. For domain validation errors that the agent should fix and retry, raise `ToolError` from `mcp.server.mcpserver.exceptions`.
- When an entry agent can also invoke a tool during an unprompted human turn (like `submit_draft` when `--task` is omitted), check `if author.active_step_calls is not None:` before calling `require_tool_submission`.

#### 2. Subclass `BaseAgent`

Each role subclasses `BaseAgent` and sets a unique class-level `role_name`:

- Match the scheduler constructor contract: `AgentScheduler.create_agent` instantiates roles via `agent_class(agent_name, workgroup, config, workflow=workflow)`. Always accept `(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: MyWorkflow)` in `__init__` and pass bound `tools` to `super().__init__(...)`.
- Assign `self.system_prompt` in `__init__`. The scheduler launches the native pane immediately after constructing the `BaseAgent` instance and passes `self.system_prompt` to `agent_runtime.start(...)`.
- Drive structured turns with `await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))`. Set `require_all=False` on `ExpectedToolCalls` when any one of several tools (such as submitting a proposal or reporting no remaining work) satisfies the step, and pass `retry_prompt` when retries should avoid repeating side effects.

#### 3. Subclass `BaseWorkflow`

Each workflow subclasses `BaseWorkflow`:

- Set a non-empty `workflow_name` string and declare every role class in `agent_roles = {Role.role_name: Role, ...}`. `BaseWorkflow.__init__` registers `agent_roles` with `AgentScheduler`, giving each declared role an initial default quota of `1` slot. To change quotas dynamically at runtime, use `async with self.agent_scheduler.role_quota_update(allocations):`.
- Launch the primary user-facing agent with `await self.start_entry_agent(AuthorAgent, workspace_id)`, which applies CLI `--model` and `--effort` overrides and focuses its terminal pane.
- Launch additional role instances or multi-role teams with `await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))` (optionally passing `fork_source=snapshot` to branch from an immutable `ForkSnapshot` captured with `await agent.snapshot_fork_source()`).
- Return `None` from `run_workflow` when the workflow completes normally (`WorkflowState.COMPLETED`), or return `WorkflowState.STOPPED` when stopping early due to an explicit stop condition or exhausted step limit. `BaseWorkflow.run` automatically awaits tasks spawned on `self.subflow_tasks` and closes all workgroups during teardown.

## Run and Package a Custom Workflow

ForeRSI loads workflows either directly by Python module path during development or by registered entry-point name when packaged.

### Run Directly from a Local Module

From the directory containing `review_workflow.py` (or the repository root), pass `module:ClassName` to `--workflow`:

```bash
fore-rsi --session review-1 --workflow review_workflow:ReviewWorkflow
```

ForeRSI adds the current working directory and Git project root to `sys.path`, verifies that `ReviewWorkflow` is a concrete `BaseWorkflow` subclass with a non-empty `workflow_name`, checks credentials for the selected `--harness`, and opens the terminal workspace. Supply `--task task.md` to start `AuthorAgent` immediately from a Markdown specification instead of waiting for interactive input.

### Distribute as an Installed Plugin

To expose a workflow by short name across projects, register it under the `fore_rsi.workflows` entry-point group in your package's `pyproject.toml`:

```toml
[project.entry-points."fore_rsi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

Install the package into the same environment as `fore-rsi` (for example, `uv tool install --python 3.13 --with ./my-package fore-rsi`, or `pip install -e ./my-package` inside a shared virtual environment), then start sessions using the entry-point name:

```bash
fore-rsi --session review-1 --workflow code-review
```

## Reuse Lineage Stores and DefaultWorkflow

Custom workflows can reuse ForeRSI's built-in persistence, reporting, and default role implementations:

- Extend `DefaultWorkflow`: Import `DefaultWorkflow` from `fore_rsi` and subclass it when you want the five-role RSI loop with custom `agent_roles`, specialized prompts, or additional lifecycle hooks in `run_workflow` and `close_workflow`.
- Populate `Work progress` and `report.md` from a custom `BaseWorkflow`: Import `ExplorationPool`, `ExplorationItem`, `Task`, `ExperimentReport`, and `WatchdogReports` from `fore_rsi.workflow_runtimes`, and `write_task_report` from `fore_rsi.reporting.task_report`. Because the built-in `Work progress` TUI reads `exploration_pool/exploration_status.sqlite3`, `task_stop.json`, and `watchdog_reports/published.json` directly from `self.session_directory`, any custom workflow that records nodes in `ExplorationPool` and reviews in `WatchdogReports` automatically gains interactive lineage graphs, measurement comparisons, and Watchdog report browsing when reopened with `fore-rsi --session <name>`.
