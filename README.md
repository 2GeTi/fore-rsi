<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center"><strong>The best user of AI is AI itself.</strong><br>A Recursive Self-Improvement (RSI) framework for Agent Teams.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a> | <a href="https://shiweijiezero.github.io/fore-rsi/">Website</a> | <a href="https://shiweijiezero.github.io/fore-rsi/docs/">Documentation</a> | <a href="https://discord.gg/kqXHuqgfhU">Discord</a> | <a href="https://github.com/shiweijiezero/fore-rsi/discussions">Discussions</a> | <a href="#community-and-contributing">WeChat Group</a></p>

ForeRSI organizes multiple agents into role-specialized Agent Teams for complex tasks that require multi-round exploration and real-world experiments, driving continuous improvement across three layers:

- Task layer (`--workflow task-default`, `--workflow task-inference`, or custom `--workflow <dir>`): Following a Workflow, the team collaborates on a concrete objective by exploring ideas in parallel, implementing changes, and running real experiments so measured results guide each next step, while independent review, Watchdog oversight, and optional human input keep work on track and accumulate proven solutions and domain knowledge.
- Workflow layer (`--workflow rsi-default`): Because a Workflow is itself code and accumulated know-how, recurring shortcomings across runs are addressed by drafting a candidate Workflow (`.py`, `.j2`, and built-in knowledge) and validating it on the same real tasks, switching live via `.workflow-switch` and saving improvements as reusable workflow directories once they demonstrate better results, faster convergence, or lower cost.
- Infrastructure layer (interactive `forersi-maintain` skill or `--workflow forersi-maintain`): When proven workflow mechanisms generalize across domains or require new capabilities underneath, humans and agents extend ForeRSI's core runtimes, terminal, and built-in workflows inside isolated Git worktrees and land verified changes into the repository.

<p align="center">
  <img src="docs/assets/forersi-demo.svg" alt="ForeRSI terminal workspace showing task launch, exploration graph, agent team collaboration, and task knowledge" width="840">
</p>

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

Run the built-in CPU-only [House Prices Regression](tasks/kaggle/house-prices-cpu.md) starter task directly from any directory on any laptop with no GPU, no repository clone, and no website signup required:

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

Common startup options can be added or omitted to use their defaults:

- `--workflow`: Workflow to run (`task-default`, `task-inference`, `rsi-default`, `forersi-maintain`, `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`, or a custom workflow path; defaults to `task-default`).
- `--task`: Built-in starter task name (`house-prices-cpu`, `house-prices-cpu_zh`) or a local Markdown task file.
- `--harness`: Agent CLI backend (`pi` by default, or `codex`, `claude`, or `agy`).
- `--model` (and optional `--effort`): Entry Coordinator model and reasoning effort (defaults to the backend's configured model).

Before opening a new session, ForeRSI installs the selected backend CLI if missing, checks authentication, guides you through native sign-in right in the terminal when needed, and starts the Agent Team automatically.

To run ForeRSI on your own repository without a task file, open that project directory and omit `--task`:

```bash
forersi --session my-task
```

This opens a new session focused on the entry chat pane so you can state your objective, constraints, and evaluation commands directly. For GPU workloads, see the [SGLang throughput task](tasks/inference/sglang-throughput.md) (`forersi --session sglang-throughput --workflow task-inference --task tasks/inference/sglang-throughput.md`) and [Example Tasks](tasks/README.md). See the [User Guide](docs/guide.md) for task templates, mixing harnesses and models, and runtime steering.

### Detach and inspect progress

To leave the task running in the background and return to your shell, click `detach` in the bottom-left sidebar or press `Ctrl+B`, release, then press `q`. Pressing `Ctrl+C` twice inside a running session (or once after it finishes) stops the entire session while keeping its saved data.

Check session status or reopen the workspace from your shell:

```bash
forersi list
forersi --session house-prices
```

When `house-prices` already exists, `forersi --session house-prices` opens `Work progress` in the terminal while continuously updating `outputs/house-prices/report.md`.

### Stop, resume, or delete a session

Pause a running session while retaining its checkpoints, reports, and logs, resume it later from saved checkpoints, or delete it completely when you no longer need its records:

```bash
# Stop the workflow and terminal server, keeping checkpoints and session data
forersi stop --session house-prices

# Resume a stopped, interrupted, failed, or completed session
forersi resume --session house-prices

# Stop the session and remove its session outputs and agent conversations (preserving shared cache)
forersi delete --session house-prices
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
| Watchdog | Monitors raw trajectories, task rules, and measurement parity, sends targeted teammate guidance, fixes current-session shared scripts and pool state via isolated staging plus blind Checker review, and maintains the session knowledge base |

### Workflow layer: supervise and refine workflows

Running on the same runtime as task sessions, `--workflow rsi-default` coordinates three roles to build a new workflow from scratch or refine an existing one against real task runs:

| Role | Responsibility |
| --- | --- |
| Coordinator | Clarifies workflow goals, validation tasks, and budgets, and responds to user input |
| Supervisor | Audits live task runs, designs and edits candidate workflows in isolated workspaces, and validates changes on real sessions |
| Checker | Independently verifies candidate workflow code and measured inner-task outcomes before promotion or completion |

Validated workflows can switch onto a running task session or run standalone via `forersi --workflow <dir>`. Unlike Watchdog, which repairs one running session's state under its active workflow without editing workflow `.py` or `.j2` files, the workflow layer updates reusable workflow code and prompts when recurring bottlenecks come from the workflow rules themselves.

### Infrastructure layer: evolve underlying infrastructure

When workflow iteration uncovers broadly useful capabilities, humans and agents evolve ForeRSI itself:

- Extend core modules: Add shared scheduling, backend integration, workspace isolation, and storage capabilities once instead of reimplementing them per workflow.
- Consolidate with human review: Replace experimental scaffolding with clean, maintainable implementations and merge them after human confirmation.

## Built-in and custom workflows

| `--workflow` | Layer or role | Use case |
| --- | --- | --- |
| `task-default` | Task layer | General-purpose task workflow (`Coordinator`, `Explorer`, `Experimenter`, mounting `sidecar-checker` and `sidecar-watchdog` subworkflows) for software engineering, algorithm design, and research tasks |
| `task-inference` | Task layer | Inference optimization task workflow tailored to a target model, accelerator, and workload across weights/drafters, kernels, scheduling, memory management, and communication |
| `rsi-default` | Workflow layer | Three-role RSI workflow (`Coordinator`, `Supervisor`, `Checker`) for creating, supervising, and refining workflows into reusable workflow directories (exclusively owning live `.workflow-switch`) |
| `forersi-maintain` | Infrastructure layer | Three-role repository maintenance workflow (`Coordinator`, `Maintainer`, `Checker`, paired with `.agents/skills/forersi-maintain/SKILL.md` and `scripts/verify_local.py`) for consolidating discoveries into clean ForeRSI code or executing blind PR reviews |
| `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge` | Cross-cutting sidecars | General-purpose blind verification, single-session oversight/repair, and knowledge-curation subworkflows usable by any workflow (`subworkflows/` or `run_subworkflow`) or standalone from the CLI (with `--reference`, or without `--reference` for `sidecar-knowledge`) |
| `<dir>` or `<file.py>` | Custom / evolved | Custom or refined workflow loaded from a local directory, Python file, or `module:ClassName` target; see [Workflows and Custom Extensions](docs/workflows.md) |

## Documentation

Browse the [Documentation Index](docs/README.md) or jump directly to a guide:

| Guide | Contents |
| --- | --- |
| [User Guide](docs/guide.md) | Task authoring, supported harnesses (`pi`, `codex`, `claude`, `agy`), steering a running team, and reading `Work progress` and `report.md` |
| [CLI Reference](docs/cli.md) | Command synopsis, `list` state tables, startup and logging options, exit codes, and session directory layout |
| [Workflows and Custom Extensions](docs/workflows.md) | Three-layer and sidecar architecture, built-in workflows, and custom RSI workflow SDK |
| [Example Tasks](tasks/README.md) | Ready-to-run tasks covering bundled CPU House Prices tabular modeling, SGLang GPU inference optimization, and RSI workflow evolution |
| [Contributing](CONTRIBUTING.md) | Editable development setup, pre-commit checks, wheel builds, and pull request guidelines |

## Community and Contributing

- Discord: Join the [ForeRSI Discord](https://discord.gg/kqXHuqgfhU) to chat with maintainers and other users.
- Discussions: Ask questions, propose workflow ideas, or share runs in [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions).
- WeChat Group: Scan the QR code below to join the ForeRSI WeChat community group.
- Issues and Showcase: File structured bug reports, feature or workflow proposals, or reproducible benchmark reports via [GitHub Issues](https://github.com/shiweijiezero/fore-rsi/issues/new/choose).
- Release history: Track changes across versions in [CHANGELOG.md](CHANGELOG.md).
- Contributing and policies: Read [CONTRIBUTING.md](CONTRIBUTING.md) for local build prerequisites, verification steps, and pull request conventions, review the [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md), and thank you to all [contributors](https://github.com/shiweijiezero/fore-rsi/graphs/contributors).

<p align="center">
  <img src="docs/assets/wechat-group.png" alt="ForeRSI WeChat community group QR code" width="220">
</p>

## Citation

```bibtex
@software{forersi2026,
  title   = {ForeRSI: Recursive Self-Improvement for Agent Teams},
  author  = {Weijie Shi and Yehong Xu and Xiaochuan Tian and Qiang Xu and
             Haolun Ma and Jiarun Liu and Jiayao Gong and Ting Zhu and
             Senyu Yang and Xinlei Pu and Kehao Miao and Junle Chen and
             Jounghoon Kim and Jia Zhu and Jiajie Xu and Yaguang Wu and
             Xiaofang Zhou},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/shiweijiezero/fore-rsi}
}
```

## License

[Apache License 2.0](LICENSE).
