# Example Tasks

English | [简体中文](README_zh.md)

Maintained task definitions that you can pass directly to `forersi` with `--task`, or copy and adapt to your hardware and target repository. Run the zero-GPU Kaggle House Prices task locally on any machine, or launch the GPU inference and RSI workflow tasks on your cluster.

## Run an example task

From an interactive terminal in the ForeRSI root directory, start a named session with `--workflow inference` and `--task`:

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

Customize or omit `--harness` (`pi`, `codex`, `claude`, or `agy`; `pi` by default) and `--model` (backend default when omitted). ForeRSI verifies your agent CLI installation and credentials, opens the workspace, sends the task file to the Coordinator, and starts the team automatically. To customize GPU counts, model paths, or time budgets for your cluster, either edit a copy of the Markdown file before launching or tell the Coordinator in chat after startup.

To write a new task for your own codebase, see [Write a task](../docs/guide.md#write-a-task) in the User Guide.

## Task workflows: tabular modeling

| Task | Target and hardware | Team and budget |
| --- | --- | --- |
| [Kaggle House Prices Regression](kaggle/house-prices-cpu.md) | Minimize 5-fold out-of-fold `cv_log_rmse` and locked anti-leakage `holdout_log_rmse` on Kaggle `house-prices-advanced-regression-techniques` (`train.csv` / `test.csv`), delivering a leak-free pipeline and verified `submission.csv` on local CPU (up to 4 threads, no GPU required) | 2 Explorers, elastic Checker pool, 1 Experimenter, 1 Watchdog · 10 minutes |

## Task workflows: inference optimization

| Task | Target and hardware | Team and budget |
| --- | --- | --- |
| [SGLang Throughput Optimization (TP2)](inference/sglang-throughput.md) | BF16 `Qwen/Qwen3.5-35B-A3B` on SGLang at concurrency 1 and 16; up to 2 NVIDIA A100 GPUs per service (4 A100 GPUs across parallel experiments), evaluated with `foretoken perf` and `foretoken eval` | 4 Explorers, elastic Checker pool, up to 4 Experimenters, 1 Watchdog · 24 hours |
| [SGLang Single-A100 Optimization (AgentX)](inference/sglang-single-a100.md) | BF16 streaming inference for `Qwen/Qwen3.5-35B-A3B` (native 256K context) delivered for 1 NVIDIA A100 80GB (`TP=1`, up to 4 concurrent idle A100 GPUs selected dynamically on a shared cluster) evaluated on AgentX `_256k` multi-turn replay at session concurrency 1 and 16 on SGLang `v0.5.23` | 4 Explorers, elastic Checker pool, up to 4 Experimenters, 1 Watchdog (`agy` `gemini-4-neon` `high`) · 8 hours |

## RSI workflows

| Task | Target and evaluation | Team and budget |
| --- | --- | --- |
| [Refine the Inference Workflow](rsi-default/rsi-inference.md) | Run `--workflow rsi-default` on a snapshot of `src/forersi/workflows/inference` as `#0` (or build `v1` from scratch), pairing unified `Supervisor` trajectory diagnosis, direct workspace editing & Bash verification, and Bash-native inner switching (`runtime/.workflow-switch`, `forersi resume`, `--reference` launch) with independent `Checker` `mature` verification to deliver a reusable `--workflow <dir>` directory | 1 Supervisor (`high`), 1 cross-vendor Checker (`high`) |
