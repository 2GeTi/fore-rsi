<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center">The best user of AI is AI itself.<br>A Recursive Self-Improvement (RSI) framework for Agent Teams.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a> | <a href="https://shiweijiezero.github.io/fore-rsi/">Website</a> | <a href="https://shiweijiezero.github.io/fore-rsi/docs/">Documentation</a> | <a href="https://discord.gg/kqXHuqgfhU">Discord</a> | <a href="https://github.com/shiweijiezero/fore-rsi/discussions">Discussions</a> | <a href="#community-and-contributing">WeChat Group</a></p>

ForeRSI is a command-line tool and built-in terminal workspace that coordinates your local Claude Code, Codex, Antigravity, and Pi installations as one team. Agents work in isolated Git worktrees to research primary sources, edit code, and run real benchmarks, advancing only after an independent blind reviewer confirms the measured gains. It is built for unattended multi-hour or multi-day algorithm competitions, LLM serving optimization, and large-scale engineering refactors.

<p align="center">
  <img src="docs/assets/forersi-demo.svg" alt="ForeRSI terminal workspace showing task launch, exploration graph, agent team collaboration, and task knowledge" width="840">
</p>

## Quick start

Follow the three steps below to install ForeRSI, launch your first session, and manage running workspaces.

### Install

Install ForeRSI with [uv](https://docs.astral.sh/uv/) to prepare an isolated Python 3.13 environment and register `forersi` on your PATH (with aliases fore-rsi and frsi):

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

Python edits under `src/forersi/` take effect immediately. If you prefer `pip`, create a virtual environment outside macOS-protected folders such as Desktop so the background terminal server can start:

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

After changing dependencies, `setup.py`, or Rust terminal code in a source checkout, reinstall in editable mode from the repository root:

```bash
uv tool install --python 3.13 --reinstall -e .
```

</details>

<details>
<summary>Use an HTTP proxy</summary>

If your network uses a proxy to download agent CLIs or reach model APIs, export these variables before installing or starting a session and replace the address with your proxy endpoint:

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

ForeRSI defaults to `rsi-default` on the `pi` backend, pairing an inner task team with an outer supervisor that updates workflow prompts and logic when recurring bottlenecks appear. Pass `--workflow task-default` (or `--workflow task-inference` for LLM serving) when you want a direct single-layer task run with no outer workflow supervisor. Before opening the workspace, ForeRSI installs the chosen CLI if missing, walks you through sign-in in the terminal when needed, and opens the agent panes alongside the live `Work progress` view.

Pass `--harness` and `--model` to run on Claude Code, Codex, or Antigravity instead:

```bash
forersi --session house-prices --task house-prices-cpu --harness codex --model gpt-5.4
```

To work directly on your own repository without writing a task file first, change into that folder and omit `--task`:

```bash
forersi --session my-task --harness claude
```

Omitting the task file opens the Coordinator chat pane where you enter your goal, constraints, and evaluation command directly. Pass `--skill` to mount optional Agent Skills from `local/skills/`, `~/.config/forersi/skills/`, `skills/`, or any local folder while keeping your CLI's own default skills intact. For GPU workloads, try the [SGLang throughput task](tasks/inference/sglang-throughput.md) or browse [Example Tasks](tasks/README.md). See the [User Guide](docs/guide.md) for custom task files, mixing models per role, and steering a running team.

### Inspect progress and control sessions

Inside a running workspace, click the detach button in the bottom-left footer or press `Ctrl+B` then `q` to return to your shell while agents continue in the background. To stop all active agents and save checkpoints, press `Ctrl+C` twice inside a running session; when viewing a paused or finished session, press `Ctrl+C` once to exit.

Check active and saved sessions from your shell:

```bash
forersi list
```

The command prints one row per session across four status columns:

```text
SESSION       WORKFLOW     WORKFLOW_STATE  TERMINAL_SERVER
house-prices  rsi-default  running         running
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

Before launching a long run, use `forersi check` to inspect the workflow state graph, tool schemas, and full rendered prompts. By default it verifies `rsi-default` alongside its coupled inner task workflow and sidecars in an interactive inspector with a background read-only source-mounted walkthrough. You can also run a sub-second 0-token static check, print plain-text output with optional time and USD caps, or target a single task workflow directly:

```bash
forersi check --task house-prices-cpu
forersi check --static-only
forersi check --task house-prices-cpu --detach --timeout 600 --budget 0.50
forersi check --workflow task-default --static-only
```

## How ForeRSI works

<p align="center">
  <img src="docs/assets/improvement-loop.png" alt="At the task layer, an Agent Team explores approaches, executes work, and runs experiments under Watchdog oversight; at the workflow layer, candidate workflows are drafted and validated on real tasks for reuse; at the infrastructure layer, humans and agents extend core modules and complete re-engineering and human confirmation." width="720">
</p>

ForeRSI separates improvement across three connected layers and measures every advance across effectiveness (verified gains on target metrics), efficiency (end-to-end turnaround from idea to merged code), and cost (token spend and hardware compute matched to real progress):

- Task layer: Agent teams branch out on a codebase or research problem, run real evaluations, and keep changes verified by independent blind review.
- Workflow layer: A supervisor team inspects raw task trajectories and updates workflow code and prompts directly on live inner runs when the process itself causes recurring bottlenecks.
- Infrastructure layer: Engineers and the maintenance workflow fold reusable capabilities back into ForeRSI's core runtimes, built-in terminal, and documentation inside isolated Git worktrees.

### Task execution loop and roles

Inside each task session, the team cycles through three stages:

1. Explore: Compare `#0`, permissible strong open-source implementations, and target expectations, read complete upstream code and papers, and propose one focused change (reproducing stronger external implementations before inventing from scratch).
2. Execute: Implement the change in an isolated workspace, test its capability headroom and intermediate observables with a fast local probe beyond basic smoke checks, and define full benchmark conditions.
3. Experiment: Train and run full evaluations on shared hardware slots to the expected target level, dissect raw output behavior and loss breakdowns across stages or sample buckets, and promote only after blind review.

Five built-in roles divide that work:

| Role | Scope | Responsibility |
| --- | --- | --- |
| Coordinator | Session entry | Parses goals and constraints, updates team size and budgets live, and relays user directions |
| Explorer | Exploration pool | Studies external primary sources, implements one hypothesis per branch, and concludes branches from measurements |
| Checker | Blind verification | Independently checks baselines, code edits, evaluation parity, and stop conditions in a fresh context |
| Experimenter | Experiment pool | Manages shared hardware slots, runs benchmarks, and confirms processes and devices are released |
| Watchdog | Session oversight | Wakes on physical progress anomalies to check raw diffs and exit codes, steer healthy slots, reset drifted turns with clean handoff briefings, and repair invalid pool records |

### Built-in workflows and sidecars

Every built-in workflow shares the same scheduler, pane manager, and exploration graph store:

| `--workflow` | Layer | When to use it |
| --- | --- | --- |
| `rsi-default` | Workflow layer | Default entry workflow that launches and supervises an inner task session while evolving workflow code and prompts live |
| `task-default` | Task layer | Direct single-layer workflow for software engineering, tabular ML, competitions, and research tasks |
| `task-inference` | Task layer | Direct single-layer workflow for LLM serving optimization across kernels, scheduling, KV cache, and multi-GPU concurrency |
| `forersi-maintain` | Infrastructure layer | Repository maintenance workflow for evolving ForeRSI runtimes, terminal, built-in workflows, and docs in Git worktrees |
| `sidecar-checker` | Reusable sidecar | Fresh-context cross-family blind verification (attached automatically or run standalone with `--reference`) |
| `sidecar-watchdog` | Reusable sidecar | Anomaly-triggered oversight and pool repair for live or saved sessions (attached or standalone with `--reference`) |
| `sidecar-knowledge` | Reusable sidecar | Curates papers, upstream repositories, and prior session findings into deduplicated knowledge articles |
| Local directory or Python target | Custom workflow | Custom Python workflow package, script file, or `module:ClassName` built on top-level `forersi` exports |

See [Custom Workflows](docs/workflows.md) for the built-in workflow package map and the complete custom workflow tutorial.

## Documentation

Browse the [Documentation Index](docs/README.md) or jump straight to a guide:

| Guide | Contents |
| --- | --- |
| [User Guide](docs/guide.md) | Choosing workflows, authoring task files, signing in to all four CLI backends, steering live runs, and reading reports |
| [CLI Reference](docs/cli.md) | Command syntax, `list` states, startup and logging options, exit codes, and session directory layout |
| [Custom Workflows](docs/workflows.md) | Built-in workflow package map and tutorial for writing, checking, running, and packaging custom Python workflows |
| [Example Tasks](tasks/README.md) | Runnable tasks for CPU House Prices, GPU SGLang inference, and RSI workflow evolution |
| [Optional Skills](skills/README.md) | Public `skills/` and private `local/skills/` layout for mounting Agent Skills via `--skill` |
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
