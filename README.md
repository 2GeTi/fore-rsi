<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center">The best user of AI is AI itself.<br>A Recursive Self-Improvement (RSI) framework for Agent Teams.</p>

<p align="center">English | <a href="README_zh.md">简体中文</a> | <a href="https://shiweijiezero.github.io/fore-rsi/">Website</a> | <a href="https://shiweijiezero.github.io/fore-rsi/docs/">Documentation</a> | <a href="https://discord.gg/kqXHuqgfhU">Discord</a> | <a href="https://github.com/shiweijiezero/fore-rsi/discussions">Discussions</a> | <a href="#community-and-contributing">WeChat Group</a></p>

ForeRSI is an open-source CLI and built-in terminal workspace that coordinates your local Claude Code, Codex, Antigravity, and Pi installations as one engineering team. Model weights stay frozen; ForeRSI recursively evolves three layers of code inside isolated Git worktrees: target task code, Python workflow and verification hooks, and ForeRSI's own runtime infrastructure. Agents study primary sources, run fast local probes and real benchmarks, and promote changes only after a fresh zero-context blind reviewer (on a different model family whenever one is available) verifies the measured gains.

<p align="center">
  <img src="docs/assets/forersi-demo.svg" alt="ForeRSI terminal workspace showing 24x MetaX C500X 1P2D SGLang evolution, exploration graph, agent team collaboration, and knowledge" width="840">
</p>

## Quick start

Install ForeRSI with [uv](https://docs.astral.sh/uv/) (Python 3.13 isolated tool environment, registering `forersi`, `fore-rsi`, and `frsi`):

```bash
uv tool install --python 3.13 forersi
```

Run the bundled CPU-only [House Prices Regression](tasks/kaggle/house-prices-cpu.md) starter from any directory with no GPU or dataset signup. Omitting `--workflow` runs default two-layer `rsi-default`, while `--workflow task-default` runs a direct single-layer 10-minute session. You can also launch inside your own Git repository without a task file:

```bash
forersi --session house-prices --task house-prices-cpu
forersi --session my-task --harness claude
```

ForeRSI installs missing agent CLIs, guides terminal sign-in when needed, and opens the agent panes beside `Work progress`. Sessions default to the `pi` backend; pass `--harness` and `--model` to choose `claude`, `codex`, or `agy` instead. When `--model` is omitted, each CLI uses its own account default; when `--effort` is omitted, the entry `Coordinator` starts at `low` effort for fast intake while workers default to `high` on effort-capable `agy` models and `medium` elsewhere.

Sessions default to an $80 USD budget cap covering both outer and inner layers under `rsi-default`. To run a smaller trial such as $5 or 10 minutes, pass `--budget 5 --timeout 600` on `forersi run`, state that limit in your task file or Coordinator chat, or press `b` once the workspace opens to lower caps live.

<details>
<summary>More install options (pip, editable source build, update, HTTP proxy)</summary>

Install from PyPI in Python 3.13 or later:

```bash
pip install forersi
```

Build from source (requires [Rustup](https://rustup.rs/) and platform C/C++ tools for the built-in Rust terminal):

```bash
uv tool install --python 3.13 -e .
```

If you prefer `pip` from source, create a virtual environment outside macOS-protected folders such as Desktop so the background terminal server can start:

```bash
python3.13 -m venv "$HOME/.venvs/forersi"
source "$HOME/.venvs/forersi/bin/activate"
pip install -e .
```

Update or uninstall (first [stop any running sessions](#inspect-progress-and-control-sessions); uninstalling preserves saved session outputs). Use the `pip` lines if you installed with `pip`:

```bash
uv tool upgrade forersi
uv tool uninstall forersi
pip install --upgrade forersi
pip uninstall forersi
```

After editing dependencies, `setup.py`, or `terminal/` in a source checkout, reinstall in editable mode:

```bash
uv tool install --python 3.13 --reinstall -e .
```

Configure an HTTP proxy before installing or starting a session when required by your network:

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

## Verified case studies

All published results below come from independent benchmark runs inside isolated Git worktrees, read-only evaluator harnesses, and fresh zero-context blind reviews (clean-slate `Checker` sessions).

| Case study | Hardware and baseline | Verified outcome | Anti-reward-hacking guard |
| --- | --- | --- | --- |
| LLM serving (`24x C500X`) | 24x MetaX C500X `1P2D` (`GLM-5.3-Flash-W8A8` + NextN on SGLang); `#0` enables W8A8, CP8, DeepEP LL, decode graphs, and NextN 5-step drafting (`accept_len 4.78`) | `c=128`: `3633.46` to `6465.21 tok/s` (`+77.94%`, node `#81`); `c=64`: `2978.59` to `4779.39 tok/s` (`+60.46%`, node `#43`); `c=32`: `1818.70` to `3052.80 tok/s` (`+67.86%`, TPOT `8.96 ms`, node `#69`) | 1,792 full ShareGPT requests (`#cached-token=0`), cold-start `--hot-hook 0` (`#69/#73`) and clean `#69` container (`#81`), dual-state KL + GSM8K 29/30 parity (`96.67%`), read-only harness, zero-context blind diff audit |
| Quantum compilation | Kaggle Google Quantum AI reference circuits under exact algebraic equivalence and salted holdout verification | Official overall score lifted from `1.00x` to `33.58x` across 50+ branches via tower-field arithmetic, windowed Bezout decoding, and C99 GVN + IR cancellation | `Checker` blocked approximate small-angle gate pruning (`#14`) on salted holdout exactness |
| Local CPU starter | 4-thread laptop CPU, bundled MIT Ames Housing dataset (`--task house-prices-cpu`) | Locked holdout log-RMSE lowered by 21.9% (`0.1462` to `0.1142`) in under 10 minutes | `Checker` blocked pre-split target encoding (`#2`) for fold leakage before merge |

<p align="center">
  <img src="docs/assets/sglang-1p2d-3stage-evolution.png" alt="24x MetaX C500X 1P2D SGLang 3-stage 61.9-hour throughput evolution frontier and 5-role activity timeline" width="840">
</p>

<details>
<summary>24x MetaX C500X 1P2D attribution, anti-reward-hacking guards, and transparent boundaries</summary>

Starting from baseline #0 (1,792 full-length ShareGPT requests with 3072 input and 1024 output tokens: c=32 at 1818.70 tok/s, c=64 at 2978.59 tok/s, c=128 at 3633.46 tok/s, and GSM8K 29/30 = 96.67%), ForeRSI evolved kernels, graph capture, communication, and scheduling across three stages totaling 61.9 hours of active runtime.

Seven verified mechanisms drove the throughput jump and merged cleanly into promoted trunk #81 (c=128 at 6465.21 tok/s, c=64 at 4768.76 tok/s, c=32 at 3046.75 tok/s, TPOT 8.95 ms):

- Linear-attention verify kernel: 64-lane `WY6` parallel KDA kernel matched to the hardware wavefront geometry.
- Pre-quantized FFN collective: INT8 quantization moved ahead of all-45-layer FFN collective communication.
- Multi-NIC KV transfer: dual-PCIe-root 4-NIC 200 Gb/s RoCEv2 Mooncake contiguous-page striping.
- Head sharding and exact argmax: 4-GPU `MX1` island head sharding paired with bit-exact int64 argmax.
- Draft activation pruning: early 6x to 1x post-KV activation pruning inside NextN speculative decoding.
- Dual-stream expert dispatch: lossless expert doorbell with in-place counter zeroing (#69, c=32 peak 3052.80 tok/s, TPOT 8.96 ms, `k3_kl_max = 3.350301` with zero drift vs #43).
- Prefill replay and full-bucket merge: replay slot alignment with `POST_REPLAY` double-buffer desync (#73, 6446.34 tok/s), unified with #69 via full-bucket prefill barrier gating into #81.

Four physical anti-reward-hacking guards back every promoted score. Formal evaluations disable prefix caching (`--disable-radix-cache` plus explicit `/flush_cache` between stages, confirming 1792/1792 completions and zero cached tokens), with cold-start `--hot-hook 0` scoring on #69 and #73 and clean-server `hot_reload` verification on merged trunk #81. Output parity checks dual-state teacher-forced KL divergence, GSM8K accuracy parity (#0 and Stage 3 trunk both 29/30 = 96.67%), and retokenized token counts within 0.034% of #0. Evaluator scripts stay OS read-only with SHA-256 locks, and a fresh zero-context `Checker` session audits cumulative diffs against #0 with zero invalidated cheat nodes. This run used the same `gemini-4-carbon` model for authors and `Checker`; cross-family pairing is configurable.

Two boundaries stay disclosed upfront. Switching the `bfloat16` KDA recurrent state pool halves HBM and cross-node state bandwidth compared to #0's `float32` fallback, introducing minor rounding drift that still requires 32K to 64K long-context validation. On networking, #0 ran on single-NIC default `mlx5_2` while tuned multi-NIC runs used four PCIe-aligned NICs. A matched-code 1-NIC vs 4-NIC ablation (#184, 5490.49 vs 5770.30 tok/s) attributes +279.81 tok/s (+5.10%) at c=128 to 4-NIC striping, with the rest coming from kernel, graph, and scheduler gains.

</details>

ForeRSI also ships 57 nine-section Markdown knowledge articles under `knowledge/` (18 general, 19 inference, 14 quantum, and 6 workflows), each paired with a runnable `verify_probe.py` script checked under 15 seconds (see [Knowledge Packages](knowledge/README.md)).

## Run your own tasks and control sessions

### Run custom tasks and private skills

To run an unattended engineering or cluster optimization job with your own task specification and private diagnostic skills:

```bash
forersi --session my-serving \
  --workflow task-inference \
  --task my-task.md \
  --skill ./my-skills \
  --harness codex \
  --elastic-slots \
  --detach
```

Four choices shape how your run executes:

- Choose a workflow: Omit `--workflow` to run default two-layer `rsi-default`, which launches the inner task session with zero outer cold-start LLM overhead and keeps outer supervision asleep at 0 tokens unless workflow-level friction or a full settled wave wakes it. Pass `--workflow task-default` for single-layer coding, competition, or ML tasks, or `--workflow task-inference` for single-layer LLM serving optimization where built-in inference skills mount automatically.
- Write `my-task.md`: State the target metric and fairness rules, the evaluation command writing outputs to `$ARTIFACTS_DIR`, local GPU limits or remote SSH plus `rsync` container access, and role concurrency with runtime or USD budgets (see [Write a task](docs/guide.md#write-a-task) and [Example Tasks](tasks/README.md)).
- Mount skills and knowledge: Pass `--skill` or `--knowledge` with a directory path or a name from Git-ignored `local/` or your user config directory. ForeRSI snapshots them into the session runtime directory and isolates seats from unrelated host personal skills across all four CLI backends (see [Mount custom and private skills](docs/guide.md#mount-custom-and-private-skills) and [Mount custom and private knowledge](docs/guide.md#mount-custom-and-private-knowledge)).
- Enable `--elastic-slots` on shared queues: When multiple `Explorer` directions share one bottleneck `Experimenter` rig or remote container, `--elastic-slots` opens up to 2x role slots so new branches keep coding while earlier branches wait for benchmarks.

### Scale up concurrency, accounts, and clusters

When you are ready to move from a small local trial to sustained multi-branch runs, scale along three axes without changing your workflow:

- Pool multiple subscription accounts: Press `b` in any session to add and enable multiple signed-in accounts per backend so ForeRSI shards seats and relays across rolling limits, or pass `--account-profile` on launch and resume (see [Shard seats across multiple subscription accounts](docs/guide.md#shard-seats-across-multiple-subscription-accounts)).
- Raise concurrency: Increase `Explorer` and `Experimenter` role counts in `my-task.md` or live inside `b`, and add `--elastic-slots` whenever branches share a single benchmark rig.
- Target remote multi-GPU clusters: Drive remote SSH plus `rsync` containers from your task specification, or launch and inspect sessions directly on a remote host with `forersi --ssh <host>` (see [Write a task](docs/guide.md#write-a-task) and [Example Tasks](tasks/README.md)).

### Inspect progress and control sessions

Inside a running workspace, click the detach button in the bottom-left footer or press `Ctrl+B` then `q` to return to your shell while agents keep running in the background. Press `Ctrl+C` twice inside a running session to stop all active agents and save checkpoints; press `Ctrl+C` once to exit a paused or finished view.

List, reconnect, stop, resume, or delete local sessions from your shell (there is no `forersi attach` subcommand; `forersi --session` reconnects live when running, or opens `Work progress` when paused or finished):

```bash
forersi list
forersi --session house-prices
forersi stop --session house-prices
forersi resume --session house-prices
forersi delete --session house-prices
```

Sample output from `forersi list`:

```text
SESSION       WORKFLOW     WORKFLOW_STATE  TERMINAL_SERVER
house-prices  rsi-default  running         running
```

When a runtime, USD (default $80), or token budget cap pauses a session, reopen `forersi --session house-prices` and click `[+2h & Resume]` or `[+$80 & Resume]` in the top alert bar, or press `b` to edit budgets. For long runs you want to review in fixed spend tranches without shrinking the total budget, pass `--pause-after-cost USD` on launch or `resume` (or set Pause after next in `b`). To start a fresh round inheriting verified frontier nodes read-only from an earlier run, pass `--reference house-prices`.

Before launching a long run, run `forersi check` to verify workflow state graphs, tool schemas, and rendered prompts with a sub-second 0-token static check or an interactive read-only walkthrough (see [CLI Reference](docs/cli.md) for headless `--timeout` and `--budget` flags):

```bash
forersi check --task house-prices-cpu --static-only
forersi check --workflow task-default --task house-prices-cpu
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

Six built-in roles divide that work:

| Role | Scope | Responsibility |
| --- | --- | --- |
| Coordinator | Session entry | Parses goals and constraints, updates team size and budgets live, and relays user directions |
| Explorer | Exploration pool | Studies external primary sources and mounted knowledge, probes hypotheses in isolated workspaces, and concludes branches from measurements |
| Checker | Blind verification | Independently checks baselines, code edits, evaluation parity, knowledge diffs, and stop conditions in a fresh context |
| Experimenter | Experiment pool | Manages shared hardware slots, runs benchmarks, and confirms processes and devices are released |
| Watchdog | Session oversight | Wakes on physical progress anomalies to check raw diffs and exit codes, steer healthy slots, reset drifted turns with clean handoff briefings, and repair invalid pool records |
| Knowledge | Knowledge pool | Synthesizes empirical trajectories and primary sources into verified 9-section articles, prunes disproved claims at write time, and scouts uncovered primary bottlenecks non-blockingly |

### Built-in workflows and sidecars

Every built-in workflow shares the same scheduler, pane manager, and exploration graph store:

| `--workflow` | Layer | When to use it |
| --- | --- | --- |
| `rsi-default` | Workflow layer | Default entry workflow that launches and supervises an inner task session while evolving workflow code and prompts live |
| `task-default` | Task layer | Direct single-layer workflow for software engineering, tabular ML, competitions, and research tasks |
| `task-inference` | Task layer | Direct single-layer workflow for LLM serving optimization across kernels, scheduling, KV cache, and multi-GPU concurrency |
| `forersi-maintain` | Infrastructure layer | Repository maintenance workflow for evolving ForeRSI runtimes, terminal, built-in workflows, and docs in Git worktrees |
| `sidecar-checker` | Reusable sidecar | Fresh-context blind verification, preferring a different model family when available (attached automatically or run standalone with `--reference`) |
| `sidecar-watchdog` | Reusable sidecar | Anomaly-triggered oversight and pool repair for live or saved sessions (attached or standalone with `--reference`) |
| `sidecar-knowledge-live` | Reusable sidecar | Curates settled empirical trajectories and scouts uncovered primary blind spots into `<session>/knowledge/` during live runs |
| `sidecar-knowledge-distill` | Reusable sidecar | Distills transferable mechanisms and boundaries from a `--reference` session into a reusable knowledge package |
| `sidecar-knowledge-survey` | Reusable sidecar | Surveys upstream source repositories, papers, and issue histories into a verified domain knowledge package |
| Local directory or Python target | Custom workflow | Custom Python workflow package, script file, or `module:ClassName` built on top-level `forersi` exports |

See [Custom Workflows](docs/workflows.md) for the built-in workflow package map and the complete custom workflow tutorial.

## Documentation

Browse the [Documentation Index](docs/README.md) or jump straight to a guide:

| Guide | Contents |
| --- | --- |
| [User Guide](docs/guide.md) | Choosing workflows, writing task files, mounting custom skills and knowledge, configuring backends, and managing detached or elastic sessions |
| [CLI Reference](docs/cli.md) | Command syntax, `list` states, startup and logging options, exit codes, and session directory layout |
| [Custom Workflows](docs/workflows.md) | Built-in workflow package map and tutorial for writing, checking, running, and packaging custom Python workflows |
| [Example Tasks](tasks/README.md) | Runnable tasks for CPU House Prices, GPU SGLang inference, and RSI workflow evolution |
| [Optional Skills](skills/README.md) | Public `skills/` and private `local/skills/` layout for mounting Agent Skills via `--skill` |
| [Knowledge Packages](knowledge/README.md) | Public `knowledge/` and private `local/knowledge/` layout for mounting read-only knowledge packages via `--knowledge` |
| [Contributing](CONTRIBUTING.md) | Source build prerequisites, verification checks, packaging, and pull request workflow |

## Community and contributing

- Discord: Join the [ForeRSI Discord](https://discord.gg/kqXHuqgfhU) to chat with maintainers and users.
- Discussions: Ask questions, propose workflow designs, or share results in [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions).
- WeChat Group: Scan the QR code below to join the ForeRSI WeChat community group.
- Issues and Showcase: File bug reports, workflow proposals, or reproducible benchmarks via [GitHub Issues](https://github.com/shiweijiezero/fore-rsi/issues/new/choose).
- Release history: Read [CHANGELOG.md](CHANGELOG.md) for version updates.
- Contributing and policies: Read [CONTRIBUTING.md](CONTRIBUTING.md), [Code of Conduct](CODE_OF_CONDUCT.md), and [Security Policy](SECURITY.md).

<p align="center">
  <img src="docs/assets/wechat-group.png" alt="ForeRSI WeChat community group QR code" width="220">
</p>

### Contributors

Thank you to everyone who has contributed code, workflows, issue reports, reproducible benchmarks, and documentation to ForeRSI. Every pull request helps make autonomous agent teams sharper and more reliable for the community.

<p>
  <a href="https://github.com/shiweijiezero/fore-rsi/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=shiweijiezero/fore-rsi&columns=16" height="44" alt="ForeRSI contributors">
  </a>
</p>

## Citation

```bibtex
@software{forersi2026,
  title   = {ForeRSI: Recursive Self-Improvement for Agent Teams},
  author  = {Weijie Shi and Yehong Xu and Qiang Xu and Xiaochuan Tian and
             Jiarun Liu and Xinyu Mao and Heng Tao and Kaicheng Sun and
             Jiayao Gong and Ting Zhu and Senyu Yang and Haolun Ma and
             Xinlei Pu and Kehao Miao and Junle Chen and Jounghoon Kim and
             Jia Zhu and Jiajie Xu and Yaguang Wu and Xiaofang Zhou},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/shiweijiezero/fore-rsi}
}
```

## License

[Apache License 2.0](LICENSE).
