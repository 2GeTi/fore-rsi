<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Custom Workflows

English | [简体中文](workflows_zh.md)

ForeRSI workflows are written in plain Python. You can run a built-in workflow directly from the CLI, or write a custom `BaseWorkflow` subclass to define your own roles and handoff loop.

For everyday session commands, see the [User Guide](guide.md) and [CLI Reference](cli.md).

## Built-in workflows

Omitting `--workflow` starts `rsi-default`, which launches a managed inner task session (or adopts an existing mid-run Layer-1 session directly via `--attach-inner <session>`) while an outer supervisor evolves workflow code and prompts when recurring process bottlenecks appear. Pass `--workflow task-default` or `--workflow task-inference` when you want a direct single-layer task run.

Each built-in workflow documents its own roles, directory conventions, and extension points in a `README.md` next to its `workflow.py` source:

| Layer | `--workflow` value | What it does | Guide |
| --- | --- | --- | --- |
| Workflow | `rsi-default` | Default entry workflow that supervises inner task runs and evolves a workflow directory live | [rsi/default/README.md](../src/forersi/workflows/rsi/default/README.md) |
| Task | `task-default` | Direct single-layer workflow for parallel exploration, benchmark runs, and blind verification | [task/default/README.md](../src/forersi/workflows/task/default/README.md) |
| Task | `task-inference` | Direct single-layer workflow that profiles GPU limits and optimizes LLM serving engines | [task/inference/README.md](../src/forersi/workflows/task/inference/README.md) |
| Infrastructure | `forersi-maintain` | Updates ForeRSI runtimes, terminal, workflows, and docs in Git worktrees | [maintain/default/README.md](../src/forersi/workflows/maintain/default/README.md) |
| Sidecar | `sidecar-checker` | Reviews baselines, imports, candidate promotions, and knowledge diffs in a fresh session | [sidecar/checker/README.md](../src/forersi/workflows/sidecar/checker/README.md) |
| Sidecar | `sidecar-watchdog` | Runs incremental circuit-breaker checks and periodic strategic reflections to steer or reset drifted workers | [sidecar/watchdog/README.md](../src/forersi/workflows/sidecar/watchdog/README.md) |
| Sidecar | `sidecar-knowledge-live` | Curates settled empirical trajectories and scouts uncovered primary blind spots into `<session>/knowledge/` | [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md) |
| Sidecar | `sidecar-knowledge-distill` | Distills transferable mechanisms and boundaries from `--reference` sessions into a knowledge package | [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md) |
| Sidecar | `sidecar-knowledge-survey` | Cross-verifies upstream repositories, full papers, and issues into a domain knowledge package | [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md) |

## How a workflow runs

Every workflow coordinates native CLI agents through three building blocks:

```text
BaseWorkflow (async Python loop)
  |-- agent.ask(prompt, DraftSubmission) --> BaseAgent in a Workgroup (shell & files)
  |<-- validated Pydantic object ----------- calls submit_draft MCP tool to end turn
```

- `BaseWorkflow`: Controls the loop in async Python, deciding when to start roles, what prompt to send next, and when the run finishes.
- `Workgroup`: Groups collaborating agent instances with terminal panes, `runtime/messages/` team boards and point-to-point `scope="member"` inbox delivery, saved member identities and inboxes, and shared teardown (isolate code branches on disk with separate directories or `ExplorationPool` checkouts as needed).
- `step_models`: Pydantic schemas attached to a `BaseAgent`. ForeRSI exposes the active schema as a loopback MCP tool for that turn, validates the agent's submission, and returns the typed object to `await agent.ask(...)`.

## Write and run a workflow

Save the file below as `review_workflow.py`. It pairs an `Author` agent that edits code with a `Reviewer` agent that checks the workspace diff until the change is approved:

```python
from typing import ClassVar, Literal
from pydantic import BaseModel
from forersi import AgentConfig, BaseAgent, BaseWorkflow, Workgroup, WorkflowState


class DraftSubmission(BaseModel):
    tool_name: ClassVar[str] = "submit_draft"
    summary: str


class VerdictDecision(BaseModel):
    tool_name: ClassVar[str] = "submit_verdict"
    approved: bool
    summary: str


class AuthorAgent(BaseAgent):
    role_name = "Author"
    step_models = (DraftSubmission,)

    def __init__(
        self,
        name: str,
        workgroup: Workgroup,
        config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        super().__init__(name, workgroup, config, workflow=workflow)
        self.system_prompt = (
            "Implement the request or review feedback, then call submit_draft."
        )


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"
    activity_kind = "reviewing"
    step_models = (VerdictDecision,)

    def __init__(
        self,
        name: str,
        workgroup: Workgroup,
        config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        super().__init__(name, workgroup, config, workflow=workflow)
        self.system_prompt = (
            "Inspect the workspace diff and tests, then call submit_verdict."
        )


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {
        AuthorAgent.role_name: AuthorAgent,
        ReviewerAgent.role_name: ReviewerAgent,
    }

    async def run_workflow(
        self, workspace_id: str
    ) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(
            workspace_id=workspace_id, agents=(ReviewerAgent,)
        )
        reviewer = review_group.member(ReviewerAgent)
        task_text = self.config.task or "the user request"
        prompt = f"Implement {task_text} and call submit_draft."
        review_log = self.session_directory / "latest_review.md"

        for _ in range(self.config.max_attempts):
            draft = await author.ask(prompt, DraftSubmission, allow_incomplete=True)
            if draft is None:
                return WorkflowState.STOPPED
            verdict = await reviewer.ask(
                f"Review the workspace changes.\n\nAuthor summary:\n{draft.summary}",
                VerdictDecision,
                allow_incomplete=True,
            )
            if verdict is None:
                return WorkflowState.STOPPED
            review_log.write_text(verdict.summary + "\n", encoding="utf-8")
            if verdict.approved:
                return None
            prompt = (
                "Address this review feedback and call submit_draft:\n\n"
                f"{verdict.summary}"
            )
        return WorkflowState.STOPPED
```

Launch it from the same directory by passing `module:ClassName` (or a file path) to `--workflow`:

```bash
forersi --session review-1 --workflow review_workflow:ReviewWorkflow --task task.md
```

ForeRSI opens the terminal workspace focused on Author, runs the implementation turn, and wakes Reviewer in the background with the draft summary. Once Reviewer approves, `run_workflow` returns `None` and the session finishes as completed. Returning `WorkflowState.STOPPED` instead saves the checkpoint so you can continue later with `forersi resume`.

Each `BaseAgent` subclass can also set `activity_kind` (default `"working"`) so active-runtime progress charts order and color member activity lanes without hardcoding role names:

| `activity_kind` | Typical role responsibility |
| --- | --- |
| `coordinating` | Task intake, team setup, and final wrap-up |
| `supervising` | Outer workflow diagnosis and live overlay evolution |
| `working` | Implementation, exploration, and drafting (default) |
| `measuring` | Benchmark execution and evaluation windows |
| `reviewing` | Blind verification and promotion checks |
| `oversight` | Anomaly-triggered health checks and circuit-breaker interventions |

## Add custom MCP tools

Agents already have native shell and file tools for editing code and running tests. Add MCP tools only when an agent needs to submit structured decisions or update shared workflow state during a turn.

While `step_models` handle single turn-ending submissions, `register_agent_tool` binds an async Python handler that an agent can call one or more times within a turn:

```python
from forersi import register_agent_tool
from mcp.server.mcpserver.exceptions import ToolError


async def record_note(note: str, *, author: AuthorAgent) -> dict[str, object]:
    if not note.strip():
        raise ToolError("Provide a non-empty note.")
    author.notes.append(note.strip())
    return {"recorded": True, "count": len(author.notes)}


# Inside AuthorAgent.__init__:
self.notes: list[str] = []
super().__init__(
    name,
    workgroup,
    config,
    workflow=workflow,
    tools=[register_agent_tool(record_note, author=self)],
)
```

Keyword-only parameters bound in `register_agent_tool` (`author=self`) stay in Python, so the model sees only `note: str` in the MCP tool schema. Raising `ToolError` asks the agent to fix its arguments and retry in the same turn, and standard validation, lookup, or OS errors raised inside `register_agent_tool` convert automatically with their exception class and message intact.

## Where to write files

`BaseWorkflow` exposes three directories with distinct cleanup lifetimes:

- `self.session_directory`: User-facing deliverables and reports under `<output-dir>/<session>/`.
- `self.workflow_runtime_directory`: Internal workflow checkpoints under `<session>/runtime/workflow/`.
- `self.shared_cache`: Cloned repositories (`SharedCache.repos_dir`), unpacked full-text papers (`SharedCache.literature_dir`), weights, and build caches shared across sessions. Running `forersi delete` removes the session directory and isolated session working directory while keeping `self.shared_cache`.

By default, agent panes start in an isolated `self.agent_working_directory` inside the ForeRSI state directory so parent repositories' `AGENTS.md` or `CLAUDE.md` instructions do not leak into task runs, while `self.working_directory` points to the host launch directory for relative path resolution and workspace provisioning. Set `binds_launch_repository_cwd = True` on a `BaseWorkflow` subclass only when agents are meant to work directly inside the launch repository and inherit its instructions, as `forersi-maintain` does.

When passing large artifacts or evaluations between workgroups, write them to files on disk and pass the file path in the next prompt rather than pasting long transcripts into chat history. Loopback MCP tools, `delegate_subagent`, and Pi's native tool hook fold outputs above 16 KB inline to head lines, middle diagnostics, and tail lines while saving full logs under `<session>/runtime/tool_outputs/` (retaining up to 128 files or 64 MB), while Codex, Claude Code, and Antigravity pair loopback MCP folding with their native CLI shell output caps.

Once a unit of work settles at a clean step boundary, call `await author.rotate_conversation_if_needed()` (or `retire_agent_onto_successor_seat` on pooled seats). ForeRSI auto-compacts at 512,000 tokens, keeps conversations alive across uncompacted turns and after the first compaction (never cutting mid-window on TTL expiry) so prompt KV caches stay warm, and rotates onto a `-2` or `-3` successor seat with lossless raw-archive handoff only after two auto-compactions have fired and context usage rebounds to the 55% high-water mark (decoupling seat shift rotation from candidate non-adoption and keeping active nodes, worktrees, and in-flight experiments bound to the logical seat). After any same-window compaction below the rotation threshold, ForeRSI appends a plain-language tail reminder pointing the agent to its full raw transcript and core anchor files so it re-reads firsthand context from start to finish without touching the cached system prefix. Anchor turns (Turn 1, post-2-compaction 55% boundary rotation, model-quota failover, and task updates) deliver a single-source Turn-1 briefing under 12 KB with stable prefix bytes pointing directly to the latest 3 shifts' lossless raw transcripts, the shift directory index, and persistent working registers, whereas in-place credential switches and `preempt_steer` preserve the live session without re-injecting `Turn1Briefing`. `Checker` blind reviews remain zero-context and `kick_and_respawn` isolates poisoned reasoning:

| Lifecycle transition | Persisted files under `<session>/runtime/` | What carries forward |
| --- | --- | --- |
| Same-window auto-compaction (`< 2` compactions or `< 55%` refill) | Active raw transcript under `harnesses/` + `workflow/heritage/<workgroup>--<seat_base>_index.md` | Same-window KV prefix stays untouched; a plain-language tail note points to the full raw transcript, active `operator_intent.md`, and working register so the agent re-reads firsthand context from start to finish |
| Post-2-compaction 55% boundary rotation or model-quota failover | Latest 3 shifts' raw transcripts under `harnesses/`, `workflow/heritage/<workgroup>--<seat_base>_index.md`, `registers/<seat>.md` | Zero lossy handoff summaries: direct full-read paths to the latest 3 shifts' raw transcripts, a chronological index for browsing earlier shifts on demand, complete seat register (with its protected bottom scratchpad section), and `< 12 KB` single-source live pointers |

## Extend `TaskDefaultWorkflow`

If your domain fits parallel exploration, benchmark evaluation, and blind promotion, subclass `TaskDefaultWorkflow` instead of writing worker pools from scratch. Subclasses inherit the 5-step nonlinear `Explorer` StateGraph (`STUDY <-> SELECT_DIRECTION <-> WORK <-> AWAIT_EXPERIMENT`, with `WORK -> BLIND_CHECK -> SELECT_DIRECTION | WORK | STUDY` as the sole exit gate) plus dual-engine primary research across mounted `knowledge/` packages (reading full nine-section `<category>/<slug>.md` articles and `<category>/<slug>/` companion scripts beyond `index.md`) and external repositories or papers cached in `SharedCache`. Every role treats knowledge articles, companion probes, skills, papers, upstream or vendor libraries, and prior records as falsifiable hypotheses verified against current code; whenever a settled node disproves a cited knowledge card, `sidecar-knowledge-live` wakes asynchronously right away to revise or delete that card in place instead of waiting for a full curation batch. Breaking ceilings relies equally on first-principles modeling from problem structure and raw error cases, clean architectural simplification or rebuilds from a clean parent or `#0`, combining complementary wins across branches, and lock-free `STUDY` research. In `SELECT_DIRECTION`, each branch writes a plain-human plan and expectation (`description` / `expected_outcome`), picks any settled parent anchor (`#0`, current leader, historical node, multi-parent merge, or greenfield root), and enters `WORK` with an isolated CoW checkout. Inside `WORK`, explorers test risky assumptions cheaply when practical (without a rigid mandatory pre-coding slice ritual), queue verification questions via `submit_experiment`, read complete raw logs and `artifacts/` on return, and route every acceptance or retirement through `submit_for_check` (`BLIND_CHECK`) so independent `Checker` writes the official node conclusion and expectation reconciliation. Retired checkouts are reclaimed automatically after exporting `workspace.patch`. `ExplorationPool` renders a structured `record.md` under 8 KB directly from SQLite and projects the whole-tree causal overview table into `explorations/exploration_map.md`. Subclasses also inherit open-queue `Experimenter` orchestration with per-seat `runtime/eval/workers/<seat>/` workspaces, multi-label `ExperimentResultRecord` reporting via `submit_result`, and physical `<output-dir>/.private_eval/<session>/` (`private_eval_dir`) holdout isolation while letting you layer domain prompts, knowledge packages, and validation hooks in a small package:

```python
from pathlib import Path
from typing import ClassVar
from forersi import TaskDefaultWorkflow, WorkflowValidationError
from forersi.workflow_runtimes import ExperimentReport, ExplorationItem

PACKAGE_DIR = Path(__file__).resolve().parent


class KernelTaskWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-kernel"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "prompts",
        *TaskDefaultWorkflow.prompts_dirs,
    )
    knowledge: ClassVar[tuple[str | Path, ...]] = (
        *TaskDefaultWorkflow.knowledge,
    )
    knowledge_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "knowledge",
        *TaskDefaultWorkflow.knowledge_dirs,
    )
    skills: ClassVar[tuple[str | Path, ...]] = ()

    def extra_prompt_context(self) -> dict[str, object]:
        return {
            **super().extra_prompt_context(),
            "kernel_cache_dir": str(self.shared_cache.root),
        }

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        super().validate_experiment_report(item, report)
        if any(m.status == "valid" for m in report.measurements) and not report.summary:
            raise WorkflowValidationError("Include a concise measured outcome summary.")
```

Templates in `PACKAGE_DIR / "prompts"` override named blocks from `task-default` via `{% extends "task-default/explorer/work.j2" %}` (or `study.j2` / `select_direction.j2`). Built-in Screen-1 briefings and hot indexes summarize frontier line-count deltas against `#0`, largest modified module sizes, evaluation turnaround ratios, active search-tree cadence settings in `TaskConstraints`, candidate expected net gains over their strongest parent, unabsorbed stepping stones awaiting synthesis, top unclosed bottleneck shares, and verified dead-end triples.

`Experimenter` seats own evaluation orchestration directly inside per-seat `runtime/eval/workers/<seat>/` directories (isolated writes, peer-readable, and direct peer messaging when running multiple seats). Each seat inspects the full queue with `list_experiment_queue()`, runs single candidates, concurrent batches, or tiered fast-then-full checks as the workload demands, schedules its own check-in timer (`schedule_checkin`) while background jobs run so stalled or clearly failing runs stop early, and sleeps at zero tokens when idle. Every `submit_result(...)` call appends a verdict-free `ExperimentResultRecord` under a free-form `label` into `lineage.sqlite3` and wakes the owning `Explorer` immediately; for tasks with a blind holdout set, per-item raw logs live outside `<session>` under `<output-dir>/.private_eval/<session>/` (`private_eval_dir`, visible only to `Experimenter`, `Checker`, and `Watchdog`) while aggregate metrics and checks remain open to `Explorer`. Pausing a session (including `--pause-after-cost`) leaves running background experiments and warm services untouched; only explicit stop or deletion runs optional per-seat `cleanup.sh` scripts. Aligned canonical evaluation and cross-family blind review remain mandatory before any derived node adopts global `mature` conditions, while non-scalar or stepping-stone wins promote with `adopted_conditions=[]`.

Candidates that verify an orthogonal sub-module gain on an older parent after a sibling trunk advances, fix a verified correctness or evaluation bug, add reusable evaluation tooling, or establish a clean higher-ceiling solver foundation promote to `mature` with empty `adopted_conditions` as stepping stones. Both `starting_anchors` and `explorations/exploration_map.md` surface diverse mature anchors alongside unabsorbed stepping stones and reconstructible retired nodes until a new mature trunk merges them.

Base submission hooks check parent anchors, released hardware resources, non-empty `artifacts/` directories on valid measurements, and valid-backed adopted conditions before calling your overrides. Call `super()` first and raise `WorkflowValidationError` to ask an agent to fix invalid arguments in the same turn; unexpected runtime exceptions roll back a live-switched workflow overlay to the previous verified snapshot in under 1 ms.

### Bundle skills and knowledge packages

Declare optional skills and read-only knowledge packages on any `BaseWorkflow` subclass, or pass `--skill` and `--knowledge` on the CLI. Knowledge packages under `knowledge/` and `local/knowledge/` pair `index.md` with nine-section cognitive articles at `<category>/<slug>.md`, while companion source coordinates (`code_refs.md`), multi-file implementations, 15-second probes, and private local overlays live in the matching `<category>/<slug>/` directory (see the [Knowledge Guide](../knowledge/README.md)). Across live curation, distillation, and external surveys, `sidecar-knowledge-*` mounts `general/research-and-learning` meta-knowledge by default, recording exact measurement provenance in Section 5 while parameterizing host constants and stratifying cross-platform applicability into three tiers in Sections 2 and 6. ForeRSI snapshots mounted packages and merged local overlays into `<session>/runtime/knowledge/`, keeping them separate from the live `<session>/knowledge/` folder curated by `sidecar-knowledge-live`:

| Capability | Class attribute or hook | Runtime behavior |
| --- | --- | --- |
| Domain skills and knowledge | `skills`, `knowledge`, `knowledge_dirs` | Resolves explicit paths, `local/`, project, user config, and packaged built-ins; Coordinator can shard slices per seat across rotations while `Checker` stays unmounted |
| Attached sidecar tools | `extra_role_tools(agent)` | Exposes read-only inspection tools to attached Watchdog, Checker, and Knowledge sidecars alongside cross-subworkflow `send_team_message` |

See `TaskDefaultWorkflow` in `src/forersi/workflows/task/default/workflow.py` for all overridable hooks.

## Run a subworkflow

Any workflow can invoke a built-in sidecar or another workflow inside `<session>/subworkflows/<name>/` with `self.run_subworkflow(...)`:

```python
result = await self.run_subworkflow(
    "sidecar-knowledge-distill",
    task="Distill verified kernel mechanisms from this session into local/knowledge/inference.",
    node_id="3",
)
```

Token usage and cost roll up into the parent session automatically, and the child run appears on node `#3` in `Work progress`.

## Check workflow contracts

Before starting a multi-hour session, verify your workflow package, task file, and any `--reference` sessions with `forersi check`. Layer 1 finishes in under a second at zero LLM tokens, checking `StateGraph` reachability and reset-origin liveness, `.j2` template syntax, links, and block overrides, live FastMCP tool schemas, and package hygiene (`__all__` exports, orphan `__pycache__` directories, and knowledge trees).

Layer 2 starts a zero-history read-only reviewer and passes the real on-disk workflow Python modules, `.j2` templates, inherited base packages, companion sidecars, coupled inner task workflow (for `rsi-default`), `--task`, and `--reference` directories directly through read-only tool permissions without copying files or modifying `--output-dir` or `--reference`. The reviewer reads complete source files firsthand to catch concurrency races, state-machine deadlocks, rollback or isolation gaps, prompt-to-code contradictions, and principle violations.

Run a full pre-flight check or add `--static-only` in CI hooks for the zero-token static check. Use `--timeout` to cap wall-clock seconds, `--budget` on `pi` to cap estimated USD spend, or `--allow-risk` after reviewing conditional `RISK` findings:

```bash
forersi check --workflow ./my_workflow --static-only
forersi check --workflow ./my_workflow --task task.md --timeout 600 --budget 0.50
forersi check --workflow ./my_workflow --task task.md --allow-risk
```

The Layer 2 output prints a three-pillar verdict table with token and USD estimates to standard output and saves the full report under `check-reports/` in the ForeRSI state directory:

| Outcome | Exit code | Meaning |
| --- | --- | --- |
| All three pillars `READY` | `0` | Static contracts and read-only source walkthrough passed |
| Conditional `RISK` (no `BLOCKED`) | `3` (`0` with `--allow-risk`) | Core path works, with non-blocking risks noted for review |
| Any `BLOCKED`, incomplete table, or budget/timeout stop | `1` | Prints `Workflow check BLOCKED` and halts before launch |

## Package as a plugin

To make a custom workflow runnable by short name across projects, register an entry point under `forersi.workflows` in `pyproject.toml`:

```toml
[project.entry-points."forersi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

Install the plugin alongside `forersi` and invoke it by name:

```bash
uv tool install --python 3.13 --with ./my-package forersi
forersi --session review-1 --workflow code-review
```
