<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center">A Recursive Self-Improvement (RSI) framework for Agent Teams.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a></p>

ForeRSI organizes multiple agents into role-specialized Agent Teams for complex tasks that require multi-round exploration and real-world experiments, driving continuous improvement across three layers:

- Task layer: Following a Workflow, the team collaborates on a concrete objective—exploring ideas in parallel, implementing changes, and running real experiments so measured results guide each next step, while independent review, Watchdog oversight, and optional human input keep work on track and accumulate proven solutions and domain knowledge.
- Workflow layer: Because a Workflow is itself code and accumulated know-how, recurring shortcomings across runs are addressed by drafting a candidate Workflow and validating it on the same real tasks—committing improvements for reuse once they demonstrate better results, faster convergence, or lower cost.
- Infrastructure layer: When proven workflow mechanisms generalize across domains or require new capabilities underneath, humans and agents extend ForeRSI's core modules, re-engineer experimental logic into clean foundations, and land changes with human confirmation.

## Quick start

### Install

Install `forersi` with [uv](https://docs.astral.sh/uv/), which prepares an isolated Python 3.13 environment and places `forersi` (along with the `fore-rsi` and `frsi` command aliases) on your `PATH`:

```bash
uv tool install --python 3.13 forersi
```

<details>
<summary>Install with pip</summary>

Run in a Python 3.13 or later environment:

```bash
pip install forersi
```

</details>

<details>
<summary>Editable install from source</summary>

Building from source compiles the built-in ForeRSI terminal and requires [Rustup](https://rustup.rs/) plus your platform's C/C++ build tools.

From the ForeRSI directory, install in editable mode with uv:

```bash
uv tool install --python 3.13 -e .
```

Changes to Python files under `src/` take effect immediately without activating a virtual environment.

To use `pip` instead, create a virtual environment first. On macOS, place the virtual environment outside protected folders such as `Desktop` so the background terminal server can start:

```bash
python3.13 -m venv "$HOME/.venvs/forersi"
source "$HOME/.venvs/forersi/bin/activate"
pip install -e .
```

Keep that environment active when running `forersi`.

</details>

<details>
<summary>Update or uninstall</summary>

[Stop running sessions](#stop-resume-or-delete-a-session) before updating or uninstalling. Uninstalling preserves saved session data.

For a release installed with uv:

```bash
# Update
uv tool upgrade forersi

# Uninstall
uv tool uninstall forersi
```

For a release installed with pip:

```bash
# Update
pip install --upgrade forersi

# Uninstall
pip uninstall forersi
```

After changing dependencies, native terminal code, or build settings in an editable source checkout, reinstall from the ForeRSI root:

```bash
uv tool install --python 3.13 --reinstall -e .
```

For an editable `pip` environment, rerun `pip install -e .` inside that virtual environment.

</details>

<details>
<summary>Use an HTTP proxy</summary>

If your network requires a proxy to download harness CLIs or reach model APIs, export proxy variables before installing or starting a session. Replace `http://127.0.0.1:7890` with your proxy address:

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### Start a task

Open an interactive terminal in your target project directory and launch a named session with your workflow, backend, model, and Markdown task file. For example, run the [SGLang throughput task](tasks/inference-optimization/sglang-throughput.md) with the built-in `inference` workflow from the ForeRSI root:

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput.md
```

Each startup option can be customized or omitted to use its default:

- `--workflow`: Workflow to run (`inference` for inference optimization, `meta-default` for Layer-2 workflow creation, supervision, and evolution, a workflow directory or `.py` file for custom/evolved workflows, or omit for the general-purpose `default` workflow).
- `--harness`: Native agent CLI backend (`pi` by default, or `codex`, `claude`, or `agy`).
- `--model` (and optional `--effort`): Entry Coordinator model (such as `gpt-5.4`, `claude-opus-4-6`, or `gemini-4-neon`; defaults to the backend's configured model) and reasoning effort (such as `high`).

Before opening a new session, ForeRSI installs the selected backend CLI if missing, checks authentication, guides you through native sign-in right in the terminal when needed, and starts the Agent Team automatically.

To describe your task interactively instead of passing a file, omit `--task`:

```bash
forersi --session my-task
```

This opens a new session focused on the entry chat pane so you can state your objective, constraints, and evaluation commands directly. See the [User Guide](docs/guide.md) for task templates, mixing harnesses and models, and runtime steering.

### Detach and inspect progress

To leave the task running in the background and return to your shell, click `detach` in the bottom-left sidebar or press `Ctrl+B`, release, then press `q`. Pressing `Ctrl+C` twice inside a running session (or once after it finishes) stops the entire session while keeping its saved data.

Check session status or reopen the workspace from your shell:

```bash
forersi list
forersi --session sglang-throughput
```

When `sglang-throughput` already exists, `forersi --session sglang-throughput` opens `Work progress` in the terminal while continuously updating `outputs/sglang-throughput/report.md`.

### Stop, resume, or delete a session

Pause a running session while retaining its checkpoints, reports, and logs, resume it later from saved checkpoints, or delete it completely when you no longer need its records:

```bash
# Stop the workflow and terminal server, keeping checkpoints and session data
forersi stop --session sglang-throughput

# Resume a stopped, interrupted, failed, or completed session
forersi resume --session sglang-throughput

# Stop the session and remove its session outputs and agent conversations (preserving shared cache)
forersi delete --session sglang-throughput
```

## How ForeRSI works

<p align="center">
  <img src="docs/assets/improvement-loop.png" alt="At the task layer, an Agent Team explores approaches, executes work, and runs experiments under Watchdog oversight; at the workflow layer, candidate workflows are drafted and validated on real tasks for reuse; at the infrastructure layer, humans and agents extend core modules and complete re-engineering and human confirmation." width="720">
</p>

Across both task execution and workflow iteration, ForeRSI evaluates progress by three practical standards:

- Effectiveness: Deliver measurable gains in accuracy and target metrics.
- Efficiency: Shorten end-to-end turnaround across exploration, validation, and branch integration.
- Cost: Keep model calls and experimental compute in proportion to actual progress.

### Task layer: execute concrete tasks

For a given objective, the team works through a three-step loop:

1. Explore: Use problem context, initial baselines, and accumulated experience to propose concrete, testable ideas within the task constraints.
2. Execute: Implement the approach in an isolated workspace and specify what needs to be measured.
3. Experiment: Run the evaluation, confirm the environment is clean afterward, compare measured results against the baseline, record what worked, and decide the next step.

In the built-in general workflow, five roles divide the work:

| Role | Responsibility |
| --- | --- |
| Coordinator | Understands task goals and constraints, coordinates budgets and team size during a run, and responds to user input |
| Explorer | Researches the problem and prior evidence, proposes and implements candidates, and concludes each branch from measured results |
| Checker | Independently checks proposed ideas, code changes, test plans, and stop conditions against task constraints and evidence |
| Experimenter | Manages test resources, runs evaluations, confirms cleanup, and reports structured measurements |
| Watchdog | Independently critiques cross-branch regressions, blind spots, and process waste, nudges teammates when needed, and curates the session knowledge base |

### Workflow evolution layer: supervise and evolve workflows

Built on the exact same runtime stores as Layer-1 task execution, the workflow evolution layer (`--workflow meta-default`) runs a focused 3-role flagship meta-workflow team (`Coordinator`, `Designer`, `Supervisor`) without Task-Layer `Explorer`, `Experimenter`, or separate `Checker` roles—handling both cold-start workflow creation when no initial workflow exists and iterative evolution from an existing `#0` workflow directory (`workflow.py`, sibling `.py` modules, `prompts/`, and `knowledge_base/`):

1. Concurrent supervision, review, and workflow authoring: `Designer` exclusively authors initial `v1` (`#0`) or refactored candidate workflow directories (`workspaces/<id>-<name>/`), sweeps caller/consumer impact surfaces and symmetric paths, passes `<5s` `preflight_workflow_directory` checks and historical replay, and automatically archives prior code revisions (`explorations/<id>-<name>/archive/rev-<k>/` and `workspace.patch`) whenever workflow code is modified; `Supervisor` (preferentially a distinct model family, never directly editing candidate workflow code) inspects live Wave-1 transcripts and modules via `inspect_session_trajectories`, operates the full inner-session runtime (`manage_inner_session`: `start`, `steer`, `hot_switch`, `resume`, `relaunch_with_reference`, `stop`), dispatches non-blocking `DesignOrder`s to `Designer`, and serves as the independent reviewer (`review_workflow_candidate` and post-run `mature` settlement).
2. Full inner lifecycle switching, prior-code archival, and reusable workflow directories: Approved candidates activate via zero-downtime `hot_switch` (archiving the inner session's previous workflow directory under `runtime/workflow_archive/`, keeping in-flight branches on their starting snapshot, and rolling back in `<1ms` on faults), experiment-draining `resume` (`forersi resume --detach --workflow <dir>`), or clean `relaunch_with_reference` (`--detach --reference`), and promote to `mature` only after closing defects across primary and symmetric paths—ready to run standalone via `forersi --workflow <dir>`.

### Infrastructure layer: evolve underlying infrastructure

When workflow evolution surfaces broadly reusable mechanisms or calls for new building blocks underneath, work moves down to the infrastructure layer where humans and agents evolve ForeRSI itself:

1. Extend core modules: Build shared capabilities across multi-agent scheduling, cross-tool coordination, workspace management, and knowledge storage so individual workflows do not reinvent infrastructure piecemeal.
2. Re-engineer and confirm with humans: Strip away temporary experimental scaffolding, consolidate proven mechanisms into clean, maintainable implementations, and merge them into the core after human confirmation to support and simplify upper-layer workflows.

## Built-in and custom workflows

- `default` (general-purpose workflow): Five-role RSI workflow for software engineering, algorithm design, and open-ended research tasks.
- `inference` (bespoke inference workflow): Built around the thesis of one model × one chip × one specific cluster workload state, delivering one deeply customized inference codebase. General-purpose serving engines pay recurring runtime dispatch, compatibility-branch, and conservative tiling costs to support hundreds of models, chips, and cluster layouts; `inference` locks onto the exact model dimensions, accelerator microarchitecture and physical interconnect, and live concurrency/traffic regime up front, strips unused generality across fused kernels, CUDA Graphs, KV/recurrent state pools, scheduling, and collectives, and merges proven branches into a single deliverable inference codebase and launch configuration.
- `meta-default` (general-purpose meta-workflow): Dedicated 3-role flagship meta-workflow (`Coordinator`, `Designer`, `Supervisor`, replacing Task-Layer `Explorer`, `Experimenter`, and separate `Checker` pools) for designing initial `v1` workflows or evolving existing `#0` workflows, supervising and operating live Layer-1 sessions (`start`, `steer`, `hot_switch`, `resume`, `relaunch_with_reference`, `stop`), running `<5s` deterministic preflights and counterfactual replays, archiving modified workflow revisions automatically, and delivering verified `mature` workflow directories (extensible into domain-specialized `meta-<domain>` subclasses).
- Custom and evolved workflow directories: Pass any directory containing `workflow.py` (with optional sibling `.py` modules, `prompts/`, and `knowledge_base/`), `<file.py>[:ClassName]`, or `module:ClassName` to `--workflow`—including `mature` workflow directories (`workspaces/<id>-<name>/`) produced by evolving an existing workflow; see [Custom Workflows](docs/workflows.md) for architecture and extension guides.

## Documentation

Browse the [Documentation Index](docs/README.md) or jump directly to a guide:

| Guide | Contents |
| --- | --- |
| [User Guide](docs/guide.md) | Task authoring, supported harnesses (`pi`, `codex`, `claude`, `agy`), steering a running team, and reading `Work progress` and `report.md` |
| [CLI Reference](docs/cli.md) | Command synopsis, `list` state tables, startup and logging options, exit codes, and session directory layout |
| [Custom Workflows](docs/workflows.md) | Designing and registering custom RSI workflows, roles, subflows, and MCP tools |
| [Example Tasks](tasks/README.md) | Maintained inference optimization tasks ready to run with `--task` |
| [Contributing](CONTRIBUTING.md) | Editable development setup, pre-commit checks, wheel builds, and pull request guidelines |

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for local build prerequisites, verification steps, and pull request conventions, and thank you to all [contributors](https://github.com/shiweijiezero/fore-rsi/graphs/contributors).

## License

[Apache License 2.0](LICENSE).
