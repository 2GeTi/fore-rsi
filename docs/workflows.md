# Workflows and Custom Extensions

English | [简体中文](workflows_zh.md)

ForeRSI separates team orchestration from native agent CLIs and session storage. A workflow defines which agent roles participate, how workgroups collaborate, which MCP tools advance each stage, and when a run finishes. You can run the built-in `default`, `inference`, `meta_default`, or `meta_inference` workflows out of the box or implement custom workflows in Python using the `forersi` public SDK.

For task writing and day-to-day session operation, see the [User Guide](guide.md). For command-line flags and session management commands, see the [CLI Reference](cli.md).

## Architecture Overview

Every ForeRSI session coordinates three independent layers so workflow authors write Python control flow rather than CLI-specific process or transcript adapters.

| Layer | Core types and modules | Responsibility |
| --- | --- | --- |
| Workflow orchestration | `BaseWorkflow`, `SharedCache`, `WorkflowRunner`, `Workgroups`, `Workgroup`, `AgentScheduler`, `BaseAgent`, `ExpectedToolCalls`, `register_agent_tool` | Owns team roles, per-allocation backend/model/effort quotas, workgroup lifecycles, inter-agent messaging, step-scoped MCP tool submissions, shared reusable caches, and run outcomes. |
| Native agent runtimes | `AgentRuntime` implementations (`pi`, `codex`, `claude`, `agy`), `ToolMcpHost`, `collect_session_usage`, `TokenUsage`, `ModelPricing` | Installs and authenticates the selected CLI, opens a dedicated pane in the built-in terminal (`forersi-terminal`), serves each agent's isolated loopback MCP endpoint, dispatches queued or steering prompts, detects turn settlement, rotates bloated conversations cleanly, and aggregates deduplicated token usage and USD cost estimates. |
| Session storage and views | `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`, `SharedDocs`, `MetaWorkflowStore`, `write_task_report`, `Work progress` TUI | Persists `runtime/workflow.json`, `runtime/usage.json`, task revisions, the SQLite exploration lineage graph, per-item Markdown records, cross-node shared architecture/profiling documents (`shared/`), structured session `knowledge_base/` entries (`knowledge/` and `meta-knowledge/`), session-scoped evolved workflow packages (`meta_workflow/`), live `report.md` summaries, progress charts, and interactive TUI views under `<output-dir>/<session>/`, while sharing reusable repositories, build caches, and environments under `<cache-dir>/`. |

### Lifecycle Ownership

`WorkflowRunner` owns the outer session lifecycle around a `BaseWorkflow` instance:

1. Validates the session output directory (`<output-dir>/<session>/`), binds the shared cache (`--cache-dir`), and writes `runtime/workflow.json` with `WorkflowState.RUNNING` and the host process identity.
2. Starts `workflow.tool_mcp_host.serve()`, opening an ephemeral loopback HTTP router on `127.0.0.1` that mounts a unique MCP endpoint per active agent.
3. Calls `await workflow.run(workspace_id)`, which runs `run_workflow(workspace_id)` inside `self.subflow_tasks`, invokes `close_workflow()`, and closes all workgroups on exit.
4. Persists the terminal `WorkflowState` (`completed`, `stopped`, or `failed`) in `runtime/workflow.json`.

Within a workflow, `AgentScheduler` tracks role quotas (`AgentAllocation`, including per-role `max_subagents` concurrency caps defaulting to `5`), balances active dispatch proportionally across multi-model allocations, assigns sequential member names (`explorer-1`, `checker-1`), and automatically fails over exhausted `(harness, model)` allocations onto remaining healthy active or `quota: 0` fallback models configured on the same role so team concurrency stays steady. Each `BaseAgent` binds its role-specific MCP tools alongside shared `list_team_members` and `delegate_subagent` tools and drives turns natively through its CLI adapter (`AgentRuntime`, executing unviewed background turns headlessly across `pi`, `codex`, `claude`, and `agy`), while `collect_session_usage` attributes parent turns, native subagents, and headless `delegate_subagent` runs (`agy`, `codex`, `claude`, `pi`) to the owning member, role, and exploration node.

## Built-in Default Workflow

`DefaultWorkflow` (`workflow_name = "default"`) implements a general-purpose recursive self-improvement loop across five roles.

### Roles and Workgroup Layout

| Role | Workgroup placement | Responsibilities | Role MCP tools |
| --- | --- | --- | --- |
| `Coordinator` | `global` workgroup (entry agent, receives CLI `--model` and `--effort`) | Converts `--task` or live user conversation into typed `TaskSubmission` revisions, updates role quotas and resource budgets, pauses, stops, or resumes sessions, queues user-requested directions, and relays external experiment reports or cleanup confirmations. | `submit_task`, `resume_workflow`, `stop_workflow`, `request_exploration_direction`, `relay_experiment_result`, `confirm_experiment_cleanup`, `query_explorations` |
| `Explorer` | Persistent exploration workgroups `workgroup-1..K` (`workgroup-1` prepares baseline `#0` first) | In `workgroup-1`, selectively adopts compatible `#0` and `mature` frontier nodes (plus `shared/` profile/runbook docs) from `--reference` sessions or distills `shared/target_profile.md` once and registers a fresh baseline `#0`, concludes `#0`'s measurement, and continues into candidate rounds; across all zero-context exploration workgroups, consults `explorations/frontier_brief.md`, `query_explorations`, `shared/`, and `knowledge_base/` on demand, writes long Markdown notes (`record`, `experiment_spec`) directly to `.md` draft files while passing lightweight metadata via MCP parameters, iterates across multi-stage unmeasured or empirical milestones on the same node via `advance_experiment`, concludes items from observed evidence, and optionally records standout domain findings in `<session>/knowledge_base/knowledge/`. | `submit_exploration_item`, `submit_reference_adoption` (with `--reference`), `report_no_viable_direction`, `submit_exploration_update`, `submit_next_action`, `query_explorations`, `record_knowledge_entry` |
| `Checker` | Shared elastic `checkers` review pool leased on demand across workgroups | Spawns lazily within `Checker` quota (preferring cross-model-family reviewers over same-family `Explorer` pairings and resetting conversations to a clean zero-context state between reviews), coalesces concurrent direction proposals dynamically into bounded side-by-side review batches without delaying lone proposers, and consults `explorations/frontier_brief.md`, `query_explorations`, `shared/target_profile.md`, `shared/experiment_runbook.md`, `knowledge_base/` indexes, source diffs, and evaluation scripts on demand; reviews `--reference` frontier adoption or baseline `#0` setup, direction proposals and frontier parent selection, research or implementation submissions, local pre-flight verification, proportional evaluation scope, round-over-round progress, finish requests, and evidence for declared whole-task `stop_conditions`. | `submit_direction_check`, `submit_exploration_check`, `submit_progress_check`, `submit_finish_check`, `submit_reference_check` (with `--reference`), `query_explorations` |
| `Experimenter` | Shared `experiments` pool of resident workers | Reuses `shared/experiment_runbook.md` when already persisted (or prepares shared native host environments/caches and `experiment_runbook.md` once on the first resident `Experimenter`); starts from clean zero-context conversations, leases units dynamically from `experiment_resources.units`, estimates runtime (`estimated_seconds`) before launching, translates each item's `experiment_spec` into concrete `experiment_commands` while reusing warm processes and caches, proactively advertises spare concurrent headroom via `set_experiment_capacity`, clears verified host `cleanup-pending` holds via `confirm_experiment_cleanup`, publishes `experiment_report.md` + `experiment_report.json` with executed commands and wall-clock turnaround notes, and optionally records portable measurement findings in `<session>/knowledge_base/`. | `set_experiment_resources`, `set_experiment_capacity`, `track_experiment`, `list_experiments`, `confirm_experiment_cleanup`, `submit_experiment_report`, `query_explorations`, `record_knowledge_entry` |
| `Watchdog` | Dedicated `watchdog` workgroup | Runs on `watchdog_interval_seconds` (capped to at most `time_budget / 3` on bounded runs so early preflight audits and pre-deadline syntheses both run, and waking early on repeated experiment or cold-group anomalies) from a clean zero-context conversation as an objective cross-branch reviewer: critiques hidden regressions, mechanism clustering, and systemic waste, delivers targeted `nudges` natively to active internal teammates or queues overlooked high-value directions via `requested_directions`, publishes Markdown reviews, and serves as the primary curator of `<session>/knowledge_base/` (`knowledge/` and `meta-knowledge/`). | `submit_watchdog_report`, `query_explorations`, `record_knowledge_entry` |

### Execution Flow

```mermaid
flowchart TD
    Start["Coordinator publishes TaskRevision (submit_task)"] --> Seed["workgroup-1 adopts --reference frontier or distills target_profile.md and registers #0"]
    Seed --> BaseCheck{"Checker reviews #0 setup"}
    BaseCheck -->|"Rework"| Seed
    BaseCheck -->|"Approved"| OpenPool["Open zero-context workgroup-2..K in parallel"]
    OpenPool --> Propose["Explorer writes record .md draft and proposes direction"]
    OpenPool -->|"Experiment requested"| BaseExp["Head-queue #0 on Experimenter team"]
    BaseExp --> BaseConclude{"workgroup-1 + Checker conclude #0"}
    BaseConclude -->|"In-node config fix (retry / advance)"| Seed
    BaseConclude -->|"Settled"| Settle["Mark #0 mature, notify peers, continue in workgroup-1"]
    Settle --> Propose
    Propose --> DirCheck{"Checker reviews direction"}
    DirCheck -->|"Rejected (attempts remain)"| Propose
    DirCheck -->|"Approved"| Implement["Explorer implements work and writes record/spec .md drafts"]
    Implement --> ImplCheck{"Checker reviews work and anti-loop convergence"}
    ImplCheck -->|"Rework"| Implement
    ImplCheck -->|"Approved or loop stopped (conclude_item)"| Conclude["Explorer analyzes outcome and proposes next action"]
    ImplCheck -->|"Approved (with experiment_spec)"| ExpQueue["Experimenter estimates runtime, builds commands, and runs"]
    ExpQueue --> ExpReport["Experimenter writes experiment_report.md + experiment_report.json and confirms cleanup"]
    ExpReport --> Pool["ExplorationPool updates SQLite, progress.md, and record.md"]
    Pool --> Report["DefaultWorkflow refreshes report.md and report_assets/"]
    Pool --> Conclude
    Conclude --> NextStep{"Explorer analyzes and self-checks"}
    NextStep -->|"In-node loop (retry / advance_experiment)"| Implement
    NextStep -->|"Exit rejected by Checker (premature)"| Conclude
    NextStep -->|"Routine retirement after self-check"| Propose
    NextStep -->|"Next round"| Propose
    NextStep -->|"Branch finished"| Done["Release workgroup slot or refill"]
    Start --> Watchdog["Watchdog periodically audits transcripts, shared docs, and pool on demand"]
```

Explorers use applicable skills from their harness to check proposals, implementation, and conclusions. Single-parent, single-unit fast screening probes (`evaluation_mode="screen"`) inside isolated candidate checkouts that pass host preflight dispatch directly to `ExperimentSubflow`, and an Explorer can explicitly request routine retirement for a diagnostic item with no substantive finding or follow-up fix. If the workgroup is starting a fresh round and the item is eligible, the workflow records the Explorer's self-check in `record.md`, retires the item, and counts the round as no new progress. The Checker still independently reviews baseline and reference adoption, direction proposals, multi-unit or full evaluations, rework after prior review feedback, formal measurements, publication, multi-parent synthesis, and finish or whole-task stop decisions. A continuation that could trigger a stall pivot also requires independent review.

The default workflow executes in four coordinated stages:

1. Task publication and live revisions: `CoordinatorAgent` starts in the `global` workgroup. As soon as `submit_task` publishes the first `TaskRevision` (`runtime/task/revision_1.json`) and installs role quotas on `AgentScheduler`, the workflow launches exploration, experiment, Watchdog, and reporting subflows concurrently. Later revisions steer running agents immediately when task requirements change (`mode="steer"`), or queue inbox notices when only quotas, resource pools, or deadlines change.
2. Reusable shared profiles, zero-context startup, and decoupled parallel exploration: `ExplorationSubflow` opens `workgroup-1` (`Explorer-1`) while `CheckerPool` spawns `Checker` reviewers on demand inside the shared `checkers` workgroup. When `--reference` sessions are attached and compatible, `workgroup-1` adopts `#0` plus curated `mature` frontier nodes and copies reusable `shared/` documents (`target_profile.md`, `experiment_runbook.md`, `profiles/`, `benchmarks/`) so cold study is skipped completely; otherwise `Explorer-1` distills `shared/target_profile.md` once, prepares an unedited reference checkout under `<session>/workspaces/` (reusing `<cache-dir>/repos/` via linked Git worktrees when cloning), and registers item `#0` for static `Checker` review. As soon as `#0` passes static review (or `--reference` adoption commits), `ExplorationSubflow` places `#0` at the head of `ExperimentSubflow` (when `#0` has an `experiment_spec`) and opens peer workgroups `workgroup-2..K` up to the `Explorer` quota from clean zero-context conversations so every `Explorer` and pooled `Checker` consults `explorations/frontier_brief.md` (with its multi-hop `Lineage Graph`, full Pareto-ranked `mature` index, and advisory `Synthesis Reference` section surfacing unmerged `mature` leaves and prior multi-parent attempt outcomes without forcing merges), `query_explorations`, `shared/target_profile.md`, `shared/experiment_runbook.md`, `report.md`, and `knowledge_base/*/index.md` on demand rather than carrying forked seed transcripts across turns. When multiple workgroups submit direction proposals concurrently, `CheckerPool` coalesces them into bounded side-by-side batches (dispatching immediately when a single proposer is active) so one `Checker` loads shared session context once, calibrates ambition across contenders, and approves only the strongest design on duplicate mechanisms. Explorers write multi-paragraph Markdown (`record`, `experiment_spec`, and conclusion diagnostics) directly to `.md` draft files and pass concise metadata via MCP tool parameters, avoiding JSON string-escaping errors and token overhead. Candidate proposals with `code_workspace_path: null` automatically receive `<session>/workspaces/<id>-<name>` matching `<session>/explorations/<id>-<name>`, and once approved, the host provisions that checkout automatically from the primary parent via a locked detached `git worktree` (plus uncommitted-file overlay) or Copy-on-Write clone before `explore_item` begins. Whenever an exploration workgroup enters experiment wait, its pane remains in `SLEEPING` without tying up a `Checker` slot, and when the experiment returns the same `Explorer` analyzes `conclude_item` and leases a `Checker` only when independent review is needed. When `#0`'s run finishes, `workgroup-1` concludes `#0`—revising a mistaken specification in place via `retry_experiment` if needed, or marking `#0` `mature`, notifying active peers, and continuing into candidate rounds.
3. Requirement-driven, flexibly estimated, and multi-slot orchestrated experimentation: Explorers state what to evaluate (`experiment_spec`, `required_units`, and optional `evaluation_mode: "screen" | "full"`), leaving pre-run duration estimation (`estimated_seconds`), concrete `experiment_commands`, native host environment reuse, warm process/cache reuse, and device/port isolation to `Experimenter`. When `shared/experiment_runbook.md` does not yet exist on disk, the first resident `Experimenter` audits the host setup and writes `experiment_runbook.md` once; all resident `Experimenter`s start from clean zero-context conversations and read `experiment_runbook.md` on demand. Before starting any job, `Experimenter` estimates wall-clock duration and adapts execution pragmatically—eliminating non-measurement overhead via persistent caches and warm service reuse, running a fast slice check (`status: "reference"`) first when screening an unverified change before a long benchmark, and executing full task evaluations (`status: "valid"`) directly whenever full comparison is warranted. Experimenters write detailed narrative notes directly to `experiment_report.md` and structured metrics to `experiment_report.json`. A single exploration node can iterate across multiple unmeasured architectural milestones or exploratory (`reference`) runs in place via `advance_experiment` (archiving completed reports to `experiment_report.stage-<k>-<seconds>s.{md,json}`) or publish a verified checkout as `mature` (`publish: true`, `adopted_conditions: []`—including clean zero-metric-delta architectural foundations and fast-screened winners) so parallel branches can build on or combine them before running a full evaluation, while `adopted_conditions` and whole-task `stop_conditions` remain backed by `valid` measurements. Unreferenced `retired` checkouts under `<session>/workspaces/` archive `workspace.patch` inside the exploration item directory, prune stale Git worktree links, and reclaim disk space automatically. Resource units declared in `experiment_resources.units` live in a shared free pool and are leased dynamically per experiment—batching multiple free-unit items across a smaller `Experimenter` team in one dispatch wave when extra units are free, coalescing multi-unit (`2, 3, 4+` unit) jobs without starvation alongside live peer placement visibility (`peer_active_runs`), allowing active runs to adjust leases from free units via `set_experiment_resources`, and returning leased units automatically once `submit_experiment_report` confirms `resources_released: true`. Resident `Experimenter` agents dispatch `#0` and resumed runs first, then order queued candidates deterministically across anti-starvation (`MAX_FAST_LANE_BYPASSES`), per-unit warm lineage affinity (`unit_warm_states` on free physical units before transient services or caches are overwritten), queue hints (`priority` and `evaluation_mode: "screen" | "full"`), and structural leverage (multi-parent syntheses, in-node stage promotions, and coalescing multi-unit runs). Background runs detach immediately via `track_experiment` (`state="running"`, recording `experiment_commands`, `estimated_seconds`, and local wrapper `pid`) with 2-second PID-exit wakeups plus early `stalled_process_tree` (recursive process-tree CPU and `artifacts/` inactivity with exponential backoff) and `overran_estimate` inspection wakeups, cross-harness turn settlement, and dual-boundary conversation rotation (`90k` prompt tokens between drained waves or `180k` during continuous PID-detached pipelining) so hung processes never strand leased devices and a compact `Experimenter` pool immediately picks up the next queued item whenever dedicated free units remain; already-leased units are never multiplexed passively, accepting an extra concurrent 1-unit run only via `set_experiment_capacity(accept_additional=True, ...)` while host-wide saturation holds use explicit `pause_member=True`. Role turns receive factual O(1) session resource and per-node usage telemetry (`pace_telemetry` and `node_spend`) to eliminate process waste without countdown wind-down, while `Watchdog` audits configured `budget_status` and overdue syntheses across the pool.
4. Lineage storage, cross-node evidence reuse, knowledge distillation, reporting, and oversight: Every update to `ExplorationPool`, `KnowledgeBase`, or `WatchdogReports` refreshes `<session>/report.md` (flushed before agent turns so Explorers, Checkers, Experimenters, and Watchdog always inspect an up-to-date overview of all nodes, parent lineages, statuses, outcomes, latest Watchdog review link, and side-by-side measurements alongside per-node `record.md`, `experiment_report.md`, `experiment_report.json`, and `artifacts/` files on disk instead of re-measuring completed work, plus Matplotlib charts under `report_assets/`). `KnowledgeBase` pairs read-only built-in workflow entries (`forersi/rsi_workflows/default/knowledge_base/`) with an identically structured writable `<session>/knowledge_base/` directory split into `knowledge/` (verified domain mechanisms, empirical laws, and rigorously diagnosed falsifications) and `meta-knowledge/` (research, evaluation, and coordination practices)—both curated primarily by `WatchdogAgent` from its objective cross-branch perspective alongside optional standalone entries from Explorers and Experimenters. Any indexed `<kind>/<category>/<slug>.md` entry may also carry a companion `<kind>/<category>/<slug>/` directory containing reusable scripts, kernels, benchmarks, patches, or multi-file tools of any file type, preserved automatically across `--reference` adoption and browsable inline in `Work progress -> Task knowledge`. Both branches follow standalone packaged 5-section Markdown templates (`forersi/workflow_runtimes/templates/knowledge_base/`, exposed via `knowledge_template_path` and validated end-to-end by `validate_knowledge_tree`) with a detailed `Motivation` section (`Motivation` -> `Principles and Analysis` -> `Method` -> `Results and Boundaries` -> `References` for `knowledge`; `Motivation` -> `Principles and Judgment` -> `Practice` -> `Boundaries and Exceptions` -> `Examples and References` for `meta-knowledge`) so sibling branches share verified findings and companion code within the session and humans or outer-loop RSI workflows can promote high-value session entries directly into built-in workflow baselines.

## Built-in Inference Workflow

`InferenceWorkflow` (`workflow_name = "inference"`, launched with `--workflow inference`) subclasses `DefaultWorkflow` around one thesis—one model × one chip × one specific cluster workload state, delivering one deeply customized inference codebase: instead of sweeping generic server flags, the team locks onto exact model tensor shapes, live silicon microarchitecture and interconnect topology, and concrete concurrency/workload regimes, strips away general-purpose dispatch and compatibility overhead across fused kernels, CUDA Graphs, KV/recurrent state pools, scheduling, and collectives, and converges verified branch wins into one deliverable inference codebase and launch configuration.

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput.md
```

`InferenceWorkflow` reuses all five role classes, dynamic GPU/resource leasing, `ExplorationPool` lineage tracking, and `Work progress` reporting from `DefaultWorkflow` while layering domain-specific prompts, shared artifacts, and an on-demand inference knowledge base:

- Three-axis target lock (`Model x Chip x Cluster State`) and session message space: When not already reused from a compatible `--reference` session, `workgroup-1`'s `Explorer` inspects `config.json` and engine hot paths to write `shared/target_profile.md` (exact layer shapes, VRAM footprint, hardware specs, generality overheads, physical roofline bounds, and open steady-state stage-share questions), and the first resident `Experimenter` queries live GPU SKUs, `nvidia-smi topo -m` NVLink/PCIe interconnects, NUMA affinity, and warm weight/server startup timings into `shared/experiment_runbook.md`. Zero-context Explorers, Checkers, Experimenters, and Watchdogs consult those shared documents on demand alongside steady-state breakdowns (`shared/profiles/`) and reusable microbenchmarks (`shared/benchmarks/`), all browsable directly in `Work progress -> Message space`.
- Built-in inference knowledge base (`forersi/rsi_workflows/inference/knowledge_base/`): `InferenceWorkflow` layers 18 categories of inference `knowledge/` (covering attention and recurrent state, MoE execution, speculative decoding, quantization, multimodal generation, multi-model adapters, kernel design and fusion, compiler/graph runtime, parallelism and collectives, heterogeneous hardware, engine scheduling, KV caching, routing and admission, disaggregated serving, autoscaling and placement, model loading, host streaming, and measurement/simulation) plus inference `meta-knowledge/` (bespoke `(Model x Chip x Cluster State)` co-design, cross-layer serving architecture, upstream ecosystem/profiler navigation, and steady-state attribution / warm evaluation / anti-gaming practices) ahead of `default/knowledge_base/` in `KnowledgeBase` so agents consult relevant entries via `index.md` on demand and extend `<session>/knowledge_base/` via `record_knowledge_entry`.
- Fast warm evaluation and anti-gaming checks: Experimenters persist shared native host compiler and weight caches (`HF_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`) under `<cache-dir>/workflows/inference/`, screen kernel edits in 5–20s standalone 1-GPU numerical/latency harnesses (`status: "reference"`) before booting full servers, reuse warm model servers across sequential concurrencies via `/flush_cache`, verify zero request errors and output token length parity against `#0`, and synthesize orthogonal `mature` branches into one unified customized inference checkout.

## Built-in Meta Workflows (Layer-2 Workflow RSI)

`MetaDefaultWorkflow` (`workflow_name = "meta_default"`) and `MetaInferenceWorkflow` (`workflow_name = "meta_inference"`, plus dynamic `meta_<plugin>` and `meta:<target>` wrappers via `build_meta_workflow_class`) implement Layer-2 online workflow evolution on top of `DefaultWorkflow` and `InferenceWorkflow`:

```bash
forersi --session sglang-meta \
  --workflow meta_inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput.md
```

- Orthogonal supervision and sample-efficient co-evolution (`MetaEvolutionSubflow`): While `Watchdog` supervises execution within the current workflow (teammate reminders, queued exploration directions, and empirical session `knowledge_base/`), Layer 2 pairs `MetaArchitect` and `MetaChecker` in the `meta` workgroup to treat the inner workflow itself as the codebase under optimization. Workflow updates are bounded at `<= 3` information-driven revisions (`v1` task-calibrated bootstrap on unseeded `meta_default` or Layer-1 `--reference` runs—transitioning directly to full-concurrency observation when `--reference` already carries settled trajectories—while specialized workflows such as `meta_inference` and sessions seeded from a prior evolved `meta_workflow` skip zero-evidence `t=0` bootstrap until live trajectories settle -> post-probe calibration -> subsequent `co_evolve` refinements or early `converged=True`), persisting live `active_stage` transitions and parking `meta` dormant between rounds.
- Trajectory forensics (`build_trajectory_digest` and `inspect_session_trajectories`): `MetaArchitect` and `MetaChecker` receive compact headline forensics alongside `<session>/meta_workflow/latest_digest.json`—role/member token and USD breakdowns, budget horizon, `compute_occupancy_ratio`, `multi_stage_screened_items`, per-node cost/turn/failed-attempt sinks (`high_cost_or_retry_items`), Checker rejections, retired/failed outcomes, `runtime/workflow.log` tool rejections, retries, and evolved-hook errors, plus `--reference` session digests—and zoom into filtered slices of any member or ephemeral subagent transcript (`mode="transcript"`).
- Hot-mountable architecture, mechanisms, harness, and cross-session lineage (`MetaWorkflowStore`): Evolved workflow packages (`workflow.py` and optional sibling `.py` modules, `.j2` `prompts/` overlays, and curated `knowledge_base/` entries + companion scripts) require explicit `MetaChecker` approval, validate signatures, role backend/pricing readiness, and template targets before commit, and hot-mount live from immutable `revisions/v0..v3/` snapshots with fault-isolated fallback across three pillars:
  - Working architecture: `effective_team_roles` (live quota, heterogeneous review/dispatch pairing, and standby failover updates across `Explorer`, `Checker`, `Experimenter`, and `Watchdog`, applied non-disruptively at turn boundaries) and `explorer_quota_cap`.
  - Mechanisms: deterministic stage gates (`validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission`, `can_fast_track_screen` with full `super()` inheritance), custom workflow-bound MCP tools (`extra_role_tools`), Watchdog audit cadence (`effective_watchdog_interval_seconds`), `evolved_prompt_context` / `extra_prompt_context`, `.j2` overlays, and `knowledge_base/` entries.
  - Harness & turn mechanics: per-role CLI `harness` (`pi`, `codex`, `claude`, `agy`), `model`, `effort`, `max_subagents`, and conversation rotation thresholds (`role_conversation_reset_tokens`).
  Every evolved package runs identically standalone via `--workflow <session>/meta_workflow`, continues evolving on new tasks via `--workflow meta:<session>/meta_workflow` (copied self-contained into the new session's `revisions/v0/`), and is inherited automatically at `t=0` when launching `meta_*` with `--reference <prior_meta_session>`. ForeRSI's installed `base` files are verified untouched; proposed `base` runtime improvements are recorded under `<session>/meta_workflow/base_patches/` via `propose_base_patch`.

## Build a Custom Workflow

Custom workflows use the same scheduling, terminal pane management, and MCP tool infrastructure as `DefaultWorkflow`. Import the public SDK symbols directly from `forersi`.

### Complete Example: Iterative Code-Review Workflow

Save the following module as `review_workflow.py` in your project directory. It pairs an interactive `Author` entry agent with a `Reviewer` workgroup that checks workspace changes and requests revisions until approved or `--max-attempts` is exhausted.

```python
import asyncio
from pathlib import Path
from typing import Literal
from forersi import (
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

    def __init__(self, config: WorkflowConfig, session_directory: Path, *, cache_directory: Path | None = None) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.review_log = session_directory / "latest_review.md"
        self.checkpoint_file = self.workflow_runtime_directory / "checkpoint.json"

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

- Match the scheduler constructor contract: `AgentScheduler.create_agent` instantiates roles via `agent_class(agent_name, workgroup, config, workflow=workflow)`. Always accept `(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: MyWorkflow)` in `__init__` and pass bound `tools` to `super().__init__(...)` (`BaseAgent` also binds a read-only `list_team_members` tool automatically so members can inspect active teammates, steps, node IDs, and `native_session_id` values for native CLI coordination).
- Assign `self.system_prompt` in `__init__`. The scheduler launches the native pane immediately after constructing the `BaseAgent` instance and passes `self.system_prompt` to `agent_runtime.start(...)`.
- Drive structured turns with `await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))`. Set `require_all=False` on `ExpectedToolCalls` when any one of several tools (such as submitting a proposal or reporting no remaining work) satisfies the step, and pass `retry_prompt` when retries should avoid repeating side effects.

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

## Reuse Lineage Stores and DefaultWorkflow

Custom workflows can reuse ForeRSI's built-in persistence, reporting, and default role implementations:

- Extend `DefaultWorkflow`: Import `DefaultWorkflow` from `forersi` and subclass it when you want the five-role RSI loop with custom `agent_roles`, `effective_team_roles`, `extra_role_tools`, `role_conversation_reset_tokens`, `effective_watchdog_interval_seconds`, layered `prompts_dirs` (using `{% extends "default/<role>/<step>.j2" %}` to override only domain `{% block %}`s), `knowledge_base_dirs`, `extra_prompt_context()` overrides, deterministic submission/fast-track policy hooks (`validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission`, `can_fast_track_screen`), or additional lifecycle hooks in `run_workflow` and `close_workflow`.
- Populate `Work progress` and `report.md` from a custom `BaseWorkflow`: Import `ExplorationPool`, `ExplorationItem`, `Task`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`, `query_explorations`, and `record_knowledge_entry` from `forersi.workflow_runtimes`, and `write_task_report` from `forersi.reporting.task_report`. Because the built-in `Work progress` TUI reads `explorations/lineage.sqlite3`, `runtime/task/stop.json`, `watchdog/published.json`, and `knowledge_base/` directly from `self.session_directory`, any custom workflow that records nodes in `ExplorationPool`, reviews in `WatchdogReports`, or entries in `KnowledgeBase` automatically gains interactive lineage graphs, measurement comparisons, Watchdog report browsing, and inline knowledge inspection when reopened with `forersi --session <name>`.
