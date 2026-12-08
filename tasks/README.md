# Example Tasks

English | [简体中文](README_zh.md)

Maintained task definitions that you can pass directly to `forersi` with `--task`, or copy and adapt to your hardware and target repository. Each inference task follows the `inference` workflow thesis—one model × one chip × one specific cluster workload state, delivering one deeply customized inference codebase—by locking exact model weights and precision, target silicon and cluster experiment capacity, and concrete workload concurrencies.

## Run an example task

From an interactive terminal in the ForeRSI root directory, start a named session with `--workflow inference` and `--task`:

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput.md
```

Customize or omit `--harness` (`pi`, `codex`, `claude`, or `agy`; `pi` by default) and `--model` (backend default when omitted). ForeRSI verifies your agent CLI installation and credentials, opens the workspace, sends the task file to the Coordinator, and starts the team automatically. To customize GPU counts, model paths, or time budgets for your cluster, either edit a copy of the Markdown file before launching or tell the Coordinator in chat after startup.

To write a new task for your own codebase, see [Write a task](../docs/guide.md#write-a-task) in the User Guide.

## Inference optimization

| Task | Target and hardware | Team and budget |
| --- | --- | --- |
| [SGLang Throughput Optimization (TP2)](inference-optimization/sglang-throughput.md) | BF16 `Qwen/Qwen3.5-35B-A3B` on SGLang at concurrency 1 and 16; up to 2 NVIDIA A100 GPUs per service (4 A100 GPUs across parallel experiments), evaluated with `foretoken perf` and `foretoken eval` | 4 Explorers, elastic Checker pool, up to 4 Experimenters, 1 Watchdog · 24 hours |
| [SGLang Single-A100 Optimization (AgentX)](inference-optimization/sglang-single-a100.md) | BF16 streaming inference for `Qwen/Qwen3.5-35B-A3B` (native 256K context) delivered for 1 NVIDIA A100 80GB (`TP=1`, up to 4 concurrent idle A100 GPUs selected dynamically on a shared cluster) evaluated on AgentX `_256k` multi-turn replay at session concurrency 1 and 16 on SGLang `v0.5.23` | 4 Explorers, elastic Checker pool, up to 4 Experimenters, 1 Watchdog (`agy` `gemini-4-neon` `high`) · 8 hours |

## Workflow evolution (Layer-2 / dual-layer RSI)

| Task | Target and evaluation | Team and budget |
| --- | --- | --- |
| [Evolve the Inference Workflow](workflow-evolution/evolve-inference.md) | Run `--workflow meta-default` treating a snapshot of `src/forersi/rsi_workflows/inference` as baseline `#0` (or designing `v1` from scratch), combine continuous primary trajectory penetration (`inspect_session_trajectories`), asynchronous `Designer` refactoring with automatic prior-code archival (`preflight_workflow_directory` + historical replay), and full `Supervisor` review & inner-session lifecycle switching (`hot_switch`, `resume`, `relaunch_with_reference`), delivering a standalone `--workflow <dir>` directory | 1 Designer (`high`), 1 cross-family Supervisor (`high`) |
