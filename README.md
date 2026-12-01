<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fore-rsi-dark.png">
    <img src="docs/assets/fore-rsi-light.png" alt="ForeRSI" width="720">
  </picture>
</h1>

<p align="center">A Recursive Self-Improvement (RSI) framework for Agent Teams.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a></p>

ForeRSI organizes multiple agents into role-specialized Agent Teams for complex tasks that require multi-round exploration and real-world experiments, driving continuous improvement across three layers:

- Task layer: Following a Workflow, the team collaborates on a concrete objective—exploring ideas in parallel, implementing changes, and running real experiments so measured results guide each next step, while independent review, Watchdog oversight, and optional human input keep work on track and accumulate proven solutions and domain knowledge.
- Workflow layer: Because a Workflow is itself code and accumulated know-how, humans and agents refine workflow designs whenever the same shortcomings recur across runs—testing changes on real tasks to confirm better results, faster convergence, or lower cost, then cleaning up the implementation and committing it for reuse with human confirmation.
- Infrastructure layer: As evolving workflows call for new capabilities underneath, humans and agents collaborate to improve ForeRSI's underlying infrastructure, expanding the foundations available to every workflow.

## Quick start

### Install

Install `fore-rsi` with [uv](https://docs.astral.sh/uv/), which prepares an isolated Python 3.13 environment and places `fore-rsi` on your `PATH`:

```bash
uv tool install --python 3.13 fore-rsi
```

<details>
<summary>Install with pip</summary>

Run in a Python 3.13 or later environment:

```bash
pip install fore-rsi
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
python3.13 -m venv "$HOME/.venvs/fore-rsi"
source "$HOME/.venvs/fore-rsi/bin/activate"
pip install -e .
```

Keep that environment active when running `fore-rsi`.

</details>

<details>
<summary>Update or uninstall</summary>

[Stop running sessions](#stop-resume-or-delete-a-session) before updating or uninstalling. Uninstalling preserves saved session data.

For a release installed with uv:

```bash
# Update
uv tool upgrade fore-rsi

# Uninstall
uv tool uninstall fore-rsi
```

For a release installed with pip:

```bash
# Update
pip install --upgrade fore-rsi

# Uninstall
pip uninstall fore-rsi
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

Open an interactive terminal in your target project directory and launch a named session with a Markdown task file. For example, run the [SGLang throughput task](tasks/inference-optimization/sglang-throughput.md) with the built-in `inference` workflow from the ForeRSI root:

```bash
fore-rsi --session sglang-throughput \
  --workflow inference \
  --task tasks/inference-optimization/sglang-throughput.md
```

Before opening a new session, ForeRSI installs the selected harness (`pi` by default, or `codex`, `claude`, or `antigravity` via `--harness`) if missing, checks authentication, guides you through native sign-in right in the terminal when needed, and starts the Agent Team automatically. Omit `--workflow` to use the domain-general `default` workflow.

To describe your task interactively instead of passing a file, omit `--task`:

```bash
fore-rsi --session my-task
```

This opens a new session focused on the entry chat pane so you can state your objective, constraints, and evaluation commands directly. See the [User Guide](docs/guide.md) for task templates, mixing harnesses and models, and runtime steering.

### Detach and inspect progress

To leave the task running in the background and return to your shell, press `Ctrl+B`, release, then press `q`. Pressing `Ctrl+C` twice inside a running session (or once after it finishes) stops the entire session while keeping its saved data.

Check session status or reopen the workspace from your shell:

```bash
fore-rsi list
fore-rsi --session sglang-throughput
```

When `sglang-throughput` already exists, `fore-rsi --session sglang-throughput` opens `Work progress` in the terminal while continuously updating `outputs/sglang-throughput/report.md`.

### Stop, resume, or delete a session

Pause a running session while retaining its checkpoints, reports, and logs, resume it later from saved checkpoints, or delete it completely when you no longer need its records:

```bash
# Stop the workflow and terminal server, keeping checkpoints and session data
fore-rsi stop --session sglang-throughput

# Resume a stopped, interrupted, failed, or completed session
fore-rsi resume --session sglang-throughput

# Stop the session and remove its session outputs and agent conversations (preserving shared cache)
fore-rsi delete --session sglang-throughput
```

## How ForeRSI works

<p align="center">
  <img src="docs/assets/improvement-loop.png" alt="At the task layer, an Agent Team explores approaches, executes work, and runs experiments under Watchdog oversight; at the workflow layer, validated and clean workflows are committed for reuse; at the infrastructure layer, humans and agents evolve ForeRSI infrastructure." width="720">
</p>

Across both task execution and workflow iteration, ForeRSI evaluates progress by three practical standards:

- Effectiveness: Judge candidates by reproducible comparisons against baselines, keeping and combining changes that genuinely move the target metric while turning verified approaches and dead-end lessons into reusable knowledge.
- Efficiency: Shorten per-round turnaround and overall convergence time by exploring in parallel, reusing prepared environments and intermediate work, and running quick checks before full evaluations.
- Cost: Keep model calls and experimental compute in proportion to actual gains by matching model capability and benchmark scale to each role's job.

### Task layer: execute concrete tasks

For a given objective, the team works through a three-step loop:

1. Explore: Use problem context, initial baselines, and accumulated experience to propose concrete, testable ideas within the task constraints.
2. Execute: Implement the approach in an isolated workspace and specify what needs to be measured.
3. Experiment: Run the evaluation, confirm the environment is clean afterward, compare measured results against the baseline, record what worked, and decide the next step.

In the built-in general workflow, five roles divide the work:

| Role | Responsibility |
| --- | --- |
| Coordinator | Understands task goals and constraints, coordinates budgets and team size during a run, and responds to user input |
| Explorer | Studies the problem and prior data, proposes and implements candidates, summarizes findings, and records domain knowledge |
| Checker | Independently checks proposed ideas, code changes, test plans, and stop conditions against task constraints and evidence |
| Experimenter | Manages test resources, runs evaluations, confirms cleanup, and reports structured measurements |
| Watchdog | Periodically checks overall progress and collaboration across effectiveness, efficiency, and cost, nudging teammates when work stalls or drifts and summarizing lessons across branches |

### Workflow layer: evolve workflows

A single run on a complex task takes time, spends real compute, and follows a path with natural randomness. Changing the process or adding rules after just one run easily turns a fluke into red tape that gets in the team's way. One-off mistakes inside a run are therefore handled on the spot by the Checker and Watchdog, while only recurring issues seen across multiple runs move to the workflow layer to improve the Workflow:

1. Draft candidate workflow: Address one clear recurring issue at a time; put broadly useful improvements into the default workflow and keep stack-specific practices and knowledge in dedicated domain workflows so the default process stays simple.
2. Validate on real tasks: Compare before and after under the same task and constraints across final results, convergence speed, and resource spend; stop early when regressions are obvious and drop changes that add complexity without real benefit.
3. Re-engineer and confirm with humans: Clean up temporary experimental code, organize proven workflow logic and knowledge into a clear, maintainable implementation, and commit it for reuse after human confirmation.

### Infrastructure layer: evolve underlying infrastructure

When workflow improvements require new building blocks underneath, humans and agents work together to upgrade ForeRSI's underlying infrastructure—such as multi-agent scheduling, cross-tool coordination, workspace management, and knowledge storage—landing verified changes so upper-layer workflows can express richer ways of working.

## Built-in and custom workflows

ForeRSI includes a general-purpose workflow (`default`) and a target-specialized inference optimization workflow (`inference`), and supports defining custom roles, collaboration logic, and tools in Python for domain-specific workflows. See [Custom Workflows](docs/workflows.md) for architecture and extension guides.

## Documentation

Browse the [Documentation Index](docs/README.md) or jump directly to a guide:

| Guide | Contents |
| --- | --- |
| [User Guide](docs/guide.md) | Task authoring, supported harnesses (`pi`, `codex`, `claude`, `antigravity`), steering a running team, and reading `Work progress` and `report.md` |
| [CLI Reference](docs/cli.md) | Command synopsis, `list` state tables, startup and logging options, exit codes, and session directory layout |
| [Custom Workflows](docs/workflows.md) | Designing and registering custom RSI workflows, roles, subflows, and MCP tools |
| [Example Tasks](tasks/README.md) | Maintained inference optimization tasks ready to run with `--task` |
| [Contributing](CONTRIBUTING.md) | Editable development setup, pre-commit checks, wheel builds, and pull request guidelines |

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for local build prerequisites, verification steps, and pull request conventions, and thank you to all [contributors](https://github.com/shiweijiezero/fore-rsi/graphs/contributors).

## License

[Apache License 2.0](LICENSE).
