<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center"><strong>The best user of AI is AI itself.</strong><br>A Recursive Self-Improvement (RSI) framework for Agent Teams.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a> | <a href="https://shiweijiezero.github.io/fore-rsi/">Website</a> | <a href="https://shiweijiezero.github.io/fore-rsi/docs/">Documentation</a> | <a href="https://discord.gg/kqXHuqgfhU">Discord</a> | <a href="https://github.com/shiweijiezero/fore-rsi/discussions">Discussions</a> | <a href="#community-and-contributing">WeChat Group</a></p>

ForeRSI organizes multiple coding agents into role-specialized teams that explore ideas in parallel, test code against real evaluations, and evolve their own workflows across three connected layers:

- Task layer: Agent teams branch out on a codebase or model, run real evaluations, and keep changes that improve measured results.
- Workflow layer: A supervisor team audits task traces and updates the workflow itself when the process creates recurring bottlenecks.
- Infrastructure layer: Engineers and agents fold validated workflow capabilities back into ForeRSI's core runtime, terminal, and built-in workflows.

<p align="center">
  <img src="docs/assets/forersi-demo.svg" alt="ForeRSI terminal workspace showing task launch, exploration graph, agent team collaboration, and task knowledge" width="840">
</p>

## Quick start

Follow the steps below to install ForeRSI, launch your first session, and manage running workspaces.

### Install

Install ForeRSI with [uv](https://docs.astral.sh/uv/) to prepare an isolated Python 3.13 environment and register `forersi` along with aliases `fore-rsi` and `frsi` on your `PATH`:

```bash
uv tool install --python 3.13 forersi
```

<details>
<summary>Install with pip</summary>

In Python 3.13 or later, install from PyPI:

```bash
pip install forersi
```

</details>

<details>
<summary>Editable install from source</summary>

Building from source compiles the built-in Rust terminal and requires [Rustup](https://rustup.rs/) alongside your platform's C/C++ build tools. From the repository root, install in editable mode with `uv`:

```bash
uv tool install --python 3.13 -e .
```

Python edits under `src/forersi/` take effect immediately. If you prefer `pip`, create a virtual environment outside macOS-protected folders such as `Desktop` so the background terminal server can start:

```bash
python3.13 -m venv "$HOME/.venvs/forersi"
source "$HOME/.venvs/forersi/bin/activate"
pip install -e .
```

Keep that virtual environment activated when running `forersi`.

</details>

<details>
<summary>Update or uninstall</summary>

Before updating or uninstalling, [stop any running sessions](#inspect-progress-and-control-sessions). Uninstalling keeps your saved session outputs.

Update a release installed with `uv` or `pip`:

```bash
uv tool upgrade forersi
```

```bash
pip install --upgrade forersi
```

Uninstall ForeRSI cleanly:

```bash
uv tool uninstall forersi
```

```bash
pip uninstall forersi
```

After changing dependencies, `setup.py`, or Rust code under `terminal/` in a source checkout, reinstall in editable mode from the repository root:

```bash
uv tool install --python 3.13 --reinstall -e .
```

</details>

<details>
<summary>Use an HTTP proxy</summary>

If your network uses a proxy to download agent CLIs or reach model APIs, export these variables before installing or starting a session, replacing `http://127.0.0.1:7890` with your proxy address:

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### Launch your first session

Run the bundled CPU-only [House Prices Regression](tasks/kaggle/house-prices-cpu.md) starter task from any directory with no GPU, repository clone, or manual dataset download:

```bash
forersi --session house-prices --task house-prices-cpu
```

ForeRSI defaults to `--workflow task-default` and `--harness pi`. Before opening the workspace, it installs the chosen backend CLI if missing, walks you through sign-in in the terminal when needed, and launches the agent panes alongside the live `Work progress` view.

Add `--harness` and `--model` to use another backend such as `codex`, `claude`, or `agy`. To work directly on your own repository without a task file, change into that folder and omit `--task`:

```bash
forersi --session my-task --harness claude
```

This opens the Coordinator chat pane where you type your goal, constraints, and evaluation command directly. For GPU workloads, try the [SGLang throughput task](tasks/inference/sglang-throughput.md) or browse [Example Tasks](tasks/README.md). See the [User Guide](docs/guide.md) for custom task files, mixing models per role, and steering a running team.

### Inspect progress and control sessions

While inside a running ForeRSI workspace, click `detach` in the bottom-left footer or press `Ctrl+B` then `q` to return to your shell while agents continue in the background. Inside a running session, press `Ctrl+C` twice to stop all agents and preserve checkpoints and logs; when viewing a paused, finished, or offline session, press `Ctrl+C` once to exit.

Check active and saved sessions from your shell:

```bash
forersi list
```

The command prints one row per session across four status columns:

```text
SESSION       WORKFLOW      WORKFLOW_STATE  TERMINAL_SERVER
house-prices  task-default  running         running
```

Reopen an active or paused session anytime:

```bash
forersi --session house-prices
```

Reopening an existing session focuses `Work progress` in the terminal while updating `outputs/house-prices/report.md` on disk.

From your shell, stop a running session while keeping its checkpoints and logs:

```bash
forersi stop --session house-prices
```

Resume a stopped or paused session from saved checkpoints:

```bash
forersi resume --session house-prices
```

Delete a session's outputs and agent logs while preserving your cross-session cache:

```bash
forersi delete --session house-prices
```

## How ForeRSI works

<p align="center">
  <img src="docs/assets/improvement-loop.png" alt="At the task layer, an Agent Team explores approaches, executes work, and runs experiments under Watchdog oversight; at the workflow layer, candidate workflows are drafted and validated on real tasks for reuse; at the infrastructure layer, humans and agents extend core modules and complete re-engineering and human confirmation." width="720">
</p>

Across tasks and workflow evolution alike, ForeRSI evaluates progress along three practical dimensions:

- Effectiveness: Achieve verified gains on target accuracy or latency metrics.
- Efficiency: Cut end-to-end time across ideation, implementation, evaluation, and branch merging.
- Cost: Keep token usage and hardware compute proportional to genuine progress.

### Task execution loop and roles

For a concrete task, the default team cycles through three stages:

1. Explore: Inspect prior evidence and baseline scores, then propose a testable change within task constraints.
2. Execute: Implement the change inside an isolated workspace and specify what must be verified.
3. Experiment: Run real evaluations, confirm hardware cleanup, compare against the `#0` baseline, and decide what merges forward.

Five built-in roles divide that work:

| Role | Scope | Responsibility |
| --- | --- | --- |
| Coordinator | Session entry | Parses goals and constraints, updates team size and budgets on the fly, and relays user directions |
| Explorer | Exploration pool | Researches prior runs, implements one hypothesis per branch, and concludes branches from measured results |
| Checker | Blind verification | Independently checks baselines, code edits, evaluation parity, and completion criteria in a fresh context |
| Experimenter | Experiment pool | Manages shared hardware slots, screens queued branches, runs evaluations, and confirms cleanup |
| Watchdog | Session oversight | Wakes on physical progress anomalies to audit raw diffs and exit codes, preempt-steers healthy slots, resets poisoned turns with clean Turn-1 briefings, and repairs invalid pool records |

### Built-in workflows and sidecars

Every built-in workflow runs on the same scheduler, pane manager, and lineage store. Workflow-layer `rsi-default` drafts and swaps candidate workflow directories live on real inner sessions, while infrastructure-layer `forersi-maintain` lands reusable improvements back into `fore-rsi` inside isolated Git worktrees:

| `--workflow` | Layer | When to use it |
| --- | --- | --- |
| `task-default` | Task layer | Default multi-role workflow for software engineering, tabular ML, and open-ended research tasks |
| `task-inference` | Task layer | Domain workflow for LLM inference optimization across kernels, scheduling, KV cache, weights, and multi-GPU concurrency |
| `rsi-default` | Workflow layer | `Coordinator`, `Supervisor`, and `Checker` loop that audits real task traces and evolves a workflow directory into a reusable candidate |
| `forersi-maintain` | Infrastructure layer | Repository maintenance workflow paired with `.agents/skills/forersi-maintain/SKILL.md` and `scripts/verify_local.py` |
| `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge` | Reusable sidecars | Standalone or embedded subworkflows for blind review, single-session oversight, and knowledge curation; pair `checker` or `watchdog` with `--reference`, while `sidecar-knowledge` also runs standalone |
| `<dir>` or `<file.py>` | Custom workflow | Custom Python workflow directory, script, or `module:ClassName` built on top-level `forersi` SDK exports |

See [Custom Workflows](docs/workflows.md) for the built-in workflow package map and the complete custom workflow tutorial.

## Documentation

Browse the [Documentation Index](docs/README.md) or jump straight to a guide:

| Guide | Contents |
| --- | --- |
| [User Guide](docs/guide.md) | Task authoring, backend authentication (`pi`, `codex`, `claude`, `agy`), steering a live team, and reading reports |
| [CLI Reference](docs/cli.md) | Command syntax, `list` states, startup and logging options, exit codes, and session directory layout |
| [Custom Workflows](docs/workflows.md) | Built-in workflow package map and tutorial for writing, running, and packaging custom Python workflows |
| [Example Tasks](tasks/README.md) | Runnable tasks for CPU House Prices, GPU SGLang inference, and RSI workflow evolution |
| [Contributing](CONTRIBUTING.md) | Source build prerequisites, verification checks, packaging, and pull request workflow |

## Community and contributing

- Discord: Join the [ForeRSI Discord](https://discord.gg/kqXHuqgfhU) to chat with maintainers and users.
- Discussions: Ask questions, propose workflow designs, or share results in [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions).
- WeChat Group: Scan the QR code below to join the ForeRSI WeChat community group.
- Issues and Showcase: File bug reports, workflow proposals, or reproducible benchmarks via [GitHub Issues](https://github.com/shiweijiezero/fore-rsi/issues/new/choose).
- Release history: Read [CHANGELOG.md](CHANGELOG.md) for version updates.
- Contributing and policies: Read [CONTRIBUTING.md](CONTRIBUTING.md), [Code of Conduct](CODE_OF_CONDUCT.md), and [Security Policy](SECURITY.md). Thanks to all [contributors](https://github.com/shiweijiezero/fore-rsi/graphs/contributors).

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
