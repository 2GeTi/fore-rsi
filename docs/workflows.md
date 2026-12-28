<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Custom Workflows

English | [简体中文](workflows_zh.md)

ForeRSI workflows are written in plain Python. You can run a built-in workflow directly from the CLI, or write a custom `BaseWorkflow` subclass to define your own roles and handoff loop.

For everyday session commands, see the [User Guide](guide.md) and [CLI Reference](cli.md).

## Built-in workflows

Omitting `--workflow` starts `rsi-default`, which launches a managed inner task session while an outer supervisor evolves workflow code and prompts when recurring process bottlenecks appear. Pass `--workflow task-default` or `--workflow task-inference` when you want a direct single-layer task run.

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
- `Workgroup`: Groups collaborating agent instances with terminal panes, `shared/messages/` team boards and point-to-point `scope="member"` inbox delivery, saved member identities and inboxes, and shared teardown (isolate code branches on disk with separate directories or `ExplorationPool` checkouts as needed).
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

Once a unit of work settles at a clean step boundary, call `await author.rotate_conversation_if_needed()` (or `retire_agent_onto_successor_seat` on pooled seats). ForeRSI auto-compacts at 512,000 tokens, keeps conversations alive across uncompacted turns and after the first compaction (using lightweight same-window `_live_heritage.md` re-anchoring) so prompt KV caches stay warm, and rotates onto a `-2` or `-3` successor seat with a four-dimensional lossless handoff only after two auto-compactions have fired and context usage rebounds to the 55% high-water mark (decoupling seat shift rotation from candidate non-adoption). Anchor turns (Turn 1, post-2-compaction 55% boundary rotation, model-quota failover, compaction, and task updates) deliver a single-source Turn-1 briefing under 12 KB with stable prefix bytes alongside newest-first cross-generation lineage heritage (with a full-generation table of contents and autonomous `Coordinator` turns preserved) and full multi-stream working registers, whereas in-place credential switches and `preempt_steer` preserve the live session without re-injecting `Turn1Briefing`. `Checker` blind reviews remain zero-context and `kick_and_respawn` isolates poisoned reasoning:

| Lifecycle transition | Persisted files under `<session>/runtime/` | What carries forward |
| --- | --- | --- |
| 1st intra-seat auto-compaction | `workflow/heritage/<workgroup>--<seat_base>_live_heritage.md` | Lightweight same-window re-anchor with pre-compaction final settled conclusion or Q&A, cross-generation line spans, active `shared/operator_intent.md`, and full working register |
| Post-2-compaction 55% boundary rotation or model-quota failover | `workflow/heritage/<workgroup>--<seat_base>/shift_<NN>_<gen>.md`, `workflow/heritage/<workgroup>--<seat_base>_lineage_heritage.md`, `registers/<seat>.md` | Full predecessor visible Q&A, newest-first cross-generation (`-k..-1`) TOC, decisions, and dead ends, complete seat register (with its protected bottom scratchpad section), and `< 12 KB` single-source live pointers |

## Extend `TaskDefaultWorkflow`

If your domain fits parallel exploration, benchmark evaluation, and blind promotion, subclass `TaskDefaultWorkflow` instead of writing worker pools from scratch. Subclasses inherit dual-engine primary research across mounted `knowledge/` packages (reading full nine-section `<category>/<slug>.md` articles and `<category>/<slug>/` companion scripts beyond `index.md`) and external repositories or papers cached in `SharedCache`. Every role treats all knowledge articles, companion probes, skills, papers, upstream or vendor libraries, and prior records as falsifiable hypotheses tested with a local probe under 15 seconds on current code; whenever a settled node disproves a cited knowledge card, `sidecar-knowledge-live` wakes asynchronously right away to revise or delete that card in place instead of waiting for a full curation batch. When external landmarks in `shared/reference_landmarks.json` sit far ahead of the current `mature` leader or sibling lower-bound probes expose a local representation asymptote, explorers pivot to replacing the dominant representation or algorithmic family rather than micro-tuning exhausted local stages. Each non-merge branch scopes theoretical headroom quickly in `SELECT_DIRECTION` to register one cohesive hypothesis and claim its pre-provisioned isolated CoW checkout right away, runs a lower-bound probe under 15 seconds as Step 1 inside `IMPLEMENT_AND_PROBE` before heavy implementation, banks verified sub-mechanism gains or zero-regression decoupled infrastructure into `mature` before opening riskier child nodes, and automatically reclaims retired CoW workspace directories after exporting `workspace.patch`. `ExplorationPool` renders a structured `record.md` under 8 KB directly from submission fields, listing grounded and disproved `knowledge/` card paths alongside external references while preserving full `causal_notes`. Substantive local-probe falsifications retired without shared benchmark runs still count toward `impasse_restudy_streak`, Watchdog stall checks, and `sidecar-knowledge-live` curation batches while unprobed draft cancellations are ignored. Subclasses also inherit optional multi-tier scoped `EvaluationLadder` execution, multi-candidate co-leasing, fast JSON report settlement, and `shared/` probe conventions while letting you layer domain prompts, knowledge packages, and validation hooks in a small package:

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

Templates in `PACKAGE_DIR / "prompts"` override named blocks from `task-default` via `{% extends "task-default/explorer/exploration.j2" %}`. Across `task-default` (baseline `#0` setup, `--reference` adoption, and mature trunk or stepping-stone promotions) and `forersi-maintain` candidate worktrees, ForeRSI scans Python, Rust, Go, Java, Kotlin, Scala, C#, Swift, TypeScript, JavaScript, C/C++/CUDA, Zig, Ruby, Lua, and SQL sources with domain-neutral structural scoring to write a `< 4 KB` symbol span map at `shared/codebase_hotspots.md` so roles jump straight to `Lstart-Lend` ranges. Built-in Screen-1 briefings and hot indexes summarize frontier line-count deltas against `#0`, largest modified module sizes, evaluation turnaround ratios, active search-tree cadence settings in `TaskConstraints`, candidate expected net gains over their strongest parent, unabsorbed stepping stones awaiting synthesis, top unclosed bottleneck shares, and verified dead-end triples.

Teams configure an optional progressive `EvaluationLadder` (`DeterministicEvalContract.ladder`) matched to each task's measured startup and runtime split: single-rung canonical evaluation runs directly when full benchmarks are fast (zero forced `#0` double-run), while multi-rung ladders pair `< 15 s` micro-probes and scoped proxy screens (`scope` such as `invsqrt`, `dqi`, `prefill`, or `fold-0`) with top-level `canonical` formal evaluation. Standard benchmark commands pass straight through to the 0-token `DeterministicEvalScheduler`, sealing evaluator scripts and reference splits with read-only permissions and SHA-256 digests, bouncing broken syntax or builds off-lease in `< 0.1 s`, ordering co-leased waves by resident topology affinity, and settling `experiment_report.json` in `< 5 s` while keeping `Experimenter` asleep at zero idle tokens. On tasks without an exclusive resident service where fast screens finish in 60 seconds or less on free units, explorers run screening rungs in-process, inspect baseline deltas immediately, and promote unchanged winners to canonical runs in the same turn. Aligned canonical evaluation and cross-family blind review remain mandatory before any derived node adopts global `mature` conditions, while scoped-rung wins can promote as `adopted_conditions=[]` orthogonal stepping stones.

Candidates that verify an orthogonal sub-module gain on an older parent after a sibling trunk advances, fix a verified correctness or evaluation bug, add reusable evaluation tooling, or establish a clean higher-ceiling solver foundation promote to `mature` with empty `adopted_conditions` as stepping stones. Both `starting_anchors` and `explorations/frontier_brief.md` surface diverse mature anchors alongside unabsorbed stepping stones and reconstructible retired nodes until a new mature trunk merges them.

Base submission hooks check parent anchors, released hardware resources, non-empty `artifacts/` directories on valid measurements, and valid-backed adopted conditions before calling your overrides. Call `super()` first and raise `WorkflowValidationError` to ask an agent to fix invalid arguments in the same turn; unexpected runtime exceptions roll back a live-switched workflow overlay to the previous verified snapshot in under 1 ms.

### Bundle skills, knowledge packages, and promotion hooks

Declare optional skills and read-only knowledge packages on any `BaseWorkflow` subclass, or pass `--skill` and `--knowledge` on the CLI. Knowledge packages under `knowledge/` and `local/knowledge/` pair `index.md` with nine-section cognitive articles at `<category>/<slug>.md`, while companion source coordinates (`code_refs.md`), multi-file implementations, 15-second probes, and private local overlays live in the matching `<category>/<slug>/` directory (see the [Knowledge Guide](../knowledge/README.md)). Across live curation, distillation, and external surveys, `sidecar-knowledge-*` mounts `general/research-and-learning` meta-knowledge by default, recording exact measurement provenance in Section 5 while parameterizing host constants and stratifying cross-platform applicability into three tiers in Sections 2 and 6. ForeRSI snapshots mounted packages and merged local overlays into `<session>/runtime/knowledge/`, keeping them separate from the live `<session>/knowledge/` folder curated by `sidecar-knowledge-live`:

| Capability | Class attribute or hook | Runtime behavior |
| --- | --- | --- |
| Domain skills and knowledge | `skills`, `knowledge`, `knowledge_dirs` | Resolves explicit paths, `local/`, project, user config, and packaged built-ins; Coordinator can shard slices per seat across rotations while `Checker` stays unmounted |
| Attached sidecar tools | `extra_role_tools(agent)` | Exposes read-only inspection tools to attached Watchdog, Checker, and Knowledge sidecars alongside cross-subworkflow `send_team_message` |
| Post-promotion deliverable export | `shared/on_mature_promoted.py` or `on_mature_promoted(item)` | Runs after `Checker` approves a condition-adopting `mature` leader (background mid-run, synchronous on final `finish`), logging to `runtime/hooks/on_mature_promoted-<id>.log` |

When `shared/on_mature_promoted.py` runs, ForeRSI resolves the task Python environment automatically (from a concrete `#!` shebang, observed `experiment_commands` or `DeterministicEvalContract`, `shared/experiment_runbook.md`, or a sole `<cache_dir>/envs/` virtualenv, falling back to `sys.executable`), passes `--session-dir`, `--exploration-id`, and `--workspace` alongside `FRSI_SESSION_DIR`, `FRSI_EXPLORATION_ID`, `FRSI_WORKSPACE`, `FRSI_ITEM_DIR`, `FRSI_ARTIFACTS_DIR`, and `FRSI_ADOPTED_CONDITIONS`. Pure stepping-stone promotions skip global deliverable export once a condition-adopting leader exists, and non-zero hook exits preserve the `mature` record while alerting `Watchdog` and `Experimenter`. See `TaskDefaultWorkflow` in `src/forersi/workflows/task/default/workflow.py` for all overridable hooks.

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

Before starting a multi-hour session, verify your workflow package, task file, and any `--reference` sessions with `forersi check`. Layer 1 finishes in about a second at zero LLM tokens, checking package layout, `StateGraph` reachability, companion sidecars, FastMCP tool parity, Jinja2 variable bindings, multi-turn prompt growth, checkpoint closure, slot capacity, and blocking calls inside async functions. When `--reference` is passed, Layer 1 checks `shared/*.py` syntax and inspects sandbox copies of exploration databases without touching a single byte or timestamp in the referenced directories.

Layer 2 mounts a read-only snapshot of workflow Python and Jinja2 files, base classes, runtime helpers, unfolded prompt cross-sections, `prompt_growth.md`, and `--reference` context alongside `INDEX.md`, pairing `rsi-default` automatically with its inner task workflow so a read-only reviewer can inspect exact implementation lines.

Open the interactive TUI inspector to browse the gate report, `StateGraph` steps, static check tables, MCP signatures, `INDEX.md`, and full unfolded prompts while Layer 2 runs in the background:

```bash
forersi check --workflow ./my_workflow --task task.md
```

Use `--static-only` in CI hooks or `--detach` for headless plain-text output with token and USD cost estimates. Add `--timeout` to cap wall-clock seconds, `--budget` on `pi` to cap estimated USD spend, or `--allow-risk` after reviewing conditional `RISK` findings:

```bash
forersi check --workflow ./my_workflow --static-only
forersi check --workflow ./my_workflow --task task.md --detach --timeout 600 --budget 0.50
forersi check --workflow ./my_workflow --task task.md --detach --allow-risk
```

The Layer 2 report opens with a three-pillar gate table rating each pillar against exact `path.py:line` citations in the read-only mount, and saves every full report under `check-reports/` in the ForeRSI state directory without modifying `--output-dir` or `--reference`:

| Gate outcome | Exit code | Meaning |
| --- | --- | --- |
| All three pillars `READY` | `0` | Contracts, prompts, and concurrency paths are verified ready to launch |
| Conditional `RISK` (no `BLOCKED`) | `3` (`0` with `--allow-risk`) | Core path works, with throughput, startup, or herding risks noted for review |
| Any `BLOCKED` or invalid citation | `1` | Prints `Workflow pre-flight check BLOCKED` and halts before spending run budget |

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
