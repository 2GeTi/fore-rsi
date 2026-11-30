<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fore-rsi-dark.png">
    <img src="docs/assets/fore-rsi-light.png" alt="ForeRSI" width="720">
  </picture>
</h1>

<p align="center">An open-source Recursive Self-Improvement (RSI) framework for agent teams that explore, implement, and run experiments in parallel.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a></p>

ForeRSI coordinates teams of coding agents in a feedback-driven improvement loop. Given an objective, resource budget, and evaluation commands, the team proposes approaches in parallel, implements changes in isolated workspaces, runs benchmarks or tests, and feeds measured results into the next round.

Agents run in native CLI sessions inside the ForeRSI terminal and communicate directly without routing every message through a single bottleneck. At any point, you can inspect the exploration lineage graph, read live agent conversations, or message the Coordinator to refine goals and resource quotas.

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

If your network requires a proxy to download agent CLIs or reach model APIs, export proxy variables before installing or starting a session. Replace `http://127.0.0.1:7890` with your proxy address:

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### Start a task

Open an interactive terminal in your project directory and launch a named session with a Markdown task file. For example, run the [SGLang throughput task](tasks/inference-optimization/sglang-throughput.md) from the ForeRSI root:

```bash
fore-rsi --session sglang-throughput \
  --task tasks/inference-optimization/sglang-throughput.md
```

Before opening a new session, ForeRSI installs the selected agent CLI (`pi` by default, or `codex`, `claude`, or `antigravity` via `--harness`) if missing, checks authentication, and walks you through native sign-in right in the terminal when needed. Once the workspace opens, ForeRSI sends the task file to the Coordinator and starts the team automatically.

To describe your task interactively instead of passing a file, omit `--task`:

```bash
fore-rsi --session my-task
```

This opens a new session with the Coordinator in focus so you can state your objective, constraints, evaluation commands, and team concurrency in chat. See the [User Guide](docs/guide.md) for task templates, backend options, and runtime steering.

### Detach and inspect progress

To leave the workflow running in the background and return to your shell, press `Ctrl+B`, release, then press `q`. Pressing `Ctrl+C` twice inside a running ForeRSI session (or once after it finishes) stops the entire session while keeping its saved data.

Check session status or reopen the workspace from your shell:

```bash
fore-rsi list
fore-rsi --session sglang-throughput
```

When `sglang-throughput` already exists, `fore-rsi --session sglang-throughput` opens `Work progress` in the ForeRSI terminal (with the Coordinator mounted in standby when authenticated, so you can browse the exploration lineage graph, measured gains over baseline `#0`, and Watchdog reviews, then press `R` or message the Coordinator to resume execution). ForeRSI also updates a Markdown report at `cache/workflows/sglang-throughput/report.md`.

### Stop, resume, or delete a session

Pause a running session while retaining its checkpoints, reports, and logs, resume it later from where it stopped, or delete it completely when you no longer need its records:

```bash
# Stop the workflow and terminal server, keeping checkpoints and session data
fore-rsi stop --session sglang-throughput

# Resume a stopped, interrupted, failed, or completed session
fore-rsi resume --session sglang-throughput

# Stop the session and remove its workflow directory and agent conversations
fore-rsi delete --session sglang-throughput
```

## How ForeRSI works

<p align="center">
  <img src="docs/assets/improvement-loop.png" alt="Agent teams explore approaches, execute changes, and run experiments in a feedback loop; the Watchdog audits progress and reminds teammates; humans and agents refine both the task workflow and the Watchdog." width="720">
</p>

Each task progresses through an iterative loop:

1. Explore: Study the codebase, baseline, and prior measurements to propose a concrete candidate direction within the task constraints.
2. Execute: Implement code, configuration, or analysis changes in an isolated candidate workspace and prepare reproducible experiment commands.
3. Experiment: Run approved benchmarks, tests, or evaluations, verify resource cleanup, and compare results against baseline `#0` and ancestor nodes to guide subsequent branches.

In the built-in `default` workflow, five specialized roles collaborate on the loop:

| Role | Responsibility |
| --- | --- |
| Coordinator | Converts user prompts or `--task` files into versioned task declarations, updates quotas or constraints during execution, and relays external operator reports |
| Explorer | Analyzes code and prior evidence, proposes candidate directions, implements changes, and decides which measured conditions to adopt |
| Checker | Reviews proposed directions, implementations, experiment commands, progress claims, and task-wide stop conditions against concrete evidence |
| Experimenter | Claims authorized test resources, runs approved experiment commands, confirms cleanup, and records structured metric reports |
| Watchdog | Periodically inspects exploration records and agent transcripts, alerts teammates when branches stall or repeat failed ideas, and publishes review reports |

Humans and agents can also use completed session reports and Watchdog findings to refine both the task workflow and Watchdog rules for future runs.

## Custom workflows

A ForeRSI workflow is a Python class that defines roles, MCP tools, prompt templates, and scheduling subflows for domains such as software development, inference system optimization, and scientific research. You can pass a local class directly with `--workflow module:ClassName` or register reusable workflows via Python entry points. See [Custom Workflows](docs/workflows.md) for architecture and implementation details.

## Documentation

Browse the [Documentation Index](docs/README.md) or jump directly to a guide:

| Guide | Contents |
| --- | --- |
| [User Guide](docs/guide.md) | Task authoring, agent backends (`pi`, `codex`, `claude`, `antigravity`), steering a running team, and reading `Work progress` and `report.md` |
| [CLI Reference](docs/cli.md) | Command synopsis, `list` state tables, startup and logging options, exit codes, and session directory layout |
| [Custom Workflows](docs/workflows.md) | Designing and registering custom RSI workflows, roles, subflows, and MCP tools |
| [Example Tasks](tasks/README.md) | Maintained inference optimization tasks ready to run with `--task` |
| [Contributing](CONTRIBUTING.md) | Editable development setup, pre-commit checks, wheel builds, and pull request guidelines |

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for local build prerequisites, verification steps, and pull request conventions, and thank you to all [contributors](https://github.com/shiweijiezero/fore-rsi/graphs/contributors).

## License

[Apache License 2.0](LICENSE).
