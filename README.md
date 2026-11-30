<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fore-rsi-dark.png">
    <img src="docs/assets/fore-rsi-light.png" alt="ForeRSI" width="720">
  </picture>
</h1>

<p align="center">An open-source Recursive Self-Improvement (RSI) framework for Agent Teams.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a></p>

ForeRSI organizes multiple agents into an autonomous Agent Team that improves across nested feedback loops. In the inner task loop—where a single run often spans hours of sustained work—the team explores ideas in parallel, implements changes, and tests them on real experiments, using measured feedback to drive each next round while an independent Watchdog oversees progress and flags stalls or repeated mistakes.

Because each inner run is long-running, compute-intensive, and subject to natural exploration variance, the outer loop avoids reacting to one-off outcomes and instead cautiously targets recurring bottlenecks across runs to evolve the workflow itself (the task loop and Watchdog rules): candidate workflow code must prove clear net gains on real tasks, undergo clean re-engineering, and receive human confirmation before being committed to the repository as reusable workflows; at the underlying framework layer, humans and agents also evolve ForeRSI itself. Agents in the same team can run across `Pi`, `Codex`, `Claude Code`, and `Antigravity` harnesses and different models for long-horizon work in inference optimization, software engineering, and scientific research.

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

Open an interactive terminal in your target project directory and launch a named session with a Markdown task file. For example, run the [SGLang throughput task](tasks/inference-optimization/sglang-throughput.md) from the ForeRSI root:

```bash
fore-rsi --session sglang-throughput \
  --task tasks/inference-optimization/sglang-throughput.md
```

Before opening a new session, ForeRSI installs the selected harness (`pi` by default, or `codex`, `claude`, or `antigravity` via `--harness`) if missing, checks authentication, guides you through native sign-in right in the terminal when needed, and starts the Agent Team automatically.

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

When `sglang-throughput` already exists, `fore-rsi --session sglang-throughput` opens `Work progress` in the terminal while continuously updating the summary report at `cache/workflows/sglang-throughput/report.md`.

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
  <img src="docs/assets/improvement-loop.png" alt="In the inner loop, an Agent Team explores approaches, executes work, and runs experiments under Watchdog oversight; in the outer loop, validated and engineered workflows are committed to the repository; at the framework layer, humans and agents evolve ForeRSI itself." width="720">
</p>

ForeRSI evolves across the inner task loop, the outer workflow loop, and the framework layer:

### Inner loop: task iteration and live oversight

For a target problem, the Agent Team iterates through three stages:

1. Explore: Study the problem, baseline, and prior measurements to propose a concrete candidate direction within the task constraints.
2. Execute: Implement code, configuration, or design changes in an isolated candidate workspace and prepare reproducible evaluation commands.
3. Experiment: Run approved benchmarks or checks, confirm resource cleanup, and compare measured results against the baseline and prior versions to retain real improvements and guide the next iteration.

In the built-in `default` workflow, five roles divide the work:

| Role | Responsibility |
| --- | --- |
| Coordinator | Parses task requirements and updates objectives, budgets, or team settings as needed during a run |
| Explorer | Analyzes the problem and prior evidence, proposes directions, implements candidates, and summarizes conclusions from data |
| Checker | Independently checks proposed directions, changes, experiment plans, and stop conditions against constraints and evidence |
| Experimenter | Manages test resources, runs approved experiments, verifies cleanup, and records structured metric reports |
| Watchdog | Periodically oversees exploration records and transcripts, reminds teammates when work stalls or repeats mistakes, and publishes review reports |

### Outer loop: evolve workflows

Inner-loop tasks typically run for hours on real hardware or clusters, leaving few repeated samples and significant run-to-run exploration variance. Reacting to every single run by adding rules or gates turns chance events into rigid overhead that slows collaboration and restricts model exploration. Incidental mistakes within a run are therefore handled on the spot by the inner-loop Checker and Watchdog, while the outer loop intervenes conservatively only when a structural bottleneck recurs across multiple long-horizon runs:

1. Targeted iteration and separation: Test one attributable mechanism change at a time. Domain-agnostic improvements go to the default workflow, while stack-specific strategies are separated into dedicated domain workflows so the core loop stays lean.
2. Real-task validation against prior runs: Reuse archived long-horizon runs as baselines and evaluate candidate workflows under matching task constraints across convergence speed, final results, and resource cost—stopping early when regressions appear up front and discarding changes that add complexity without clear net gains.
3. Re-engineer and commit: Strip temporary experimental scaffolding, refactor validated workflow code into a clean, maintainable implementation alongside updated documentation, and commit it to the repository after human confirmation.

### Framework layer: evolve ForeRSI itself

When evolving workflows call for stronger foundational capabilities, humans and agents collaborate to improve the ForeRSI framework itself—such as multi-agent scheduling primitives, harness adapters, the terminal workspace, and session storage—expanding what upper-layer workflows can express.

## Custom workflows

Beyond the built-in workflow, you can adapt or write workflows in Python to define custom roles, tools, and prompt templates for your domain, and run them via `--workflow module:ClassName` or Python entry points. See [Custom Workflows](docs/workflows.md) for details.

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
