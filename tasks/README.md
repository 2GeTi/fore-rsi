# Example Tasks

English | [简体中文](README_zh.md)

Ready-to-run task definitions for `--task`. Start from any directory with the built-in CPU-only House Prices starter task (`--task house-prices-cpu`, no repository clone, GPU, or website signup required), or copy and adapt the GPU inference and workflow evolution templates to your cluster.

## Run a task

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

Optionally add `--harness` (`pi`, `codex`, `claude`, or `agy`) and `--model`. Edit a copy of the task file before launch or steer the Coordinator in chat to change hardware limits, paths, or budgets. For custom tasks, see [Write a task](../docs/guide.md#write-a-task).

## Tabular modeling (`--workflow task-default`)

| Task | Goal and hardware | Team and budget |
| --- | --- | --- |
| [House Prices Regression (Local CPU)](kaggle/house-prices-cpu.md) | Minimize 5-fold and locked-holdout log-RMSE on the bundled MIT-licensed `tidymodels/modeldata` Ames Housing dataset (`--task house-prices-cpu`, no clone or signup required) using local CPU (4 threads), with optional Kaggle `submission.csv` support | 2 Explorers, 1 Experimenter, 1 Checker, 1 Watchdog · 10 min |

## Inference optimization (`--workflow task-inference`)

| Task | Goal and hardware | Team and budget |
| --- | --- | --- |
| [SGLang Throughput Optimization (TP2)](inference/sglang-throughput.md) | Optimize BF16 `Qwen/Qwen3.5-35B-A3B` on SGLang at concurrency 1 and 16 (up to 2 A100s per instance, 4 A100s across parallel runs) | 4 Explorers, 4 Experimenters, 1 Checker, 1 Watchdog · 24 h |
| [SGLang Single-A100 Optimization (AgentX)](inference/sglang-single-a100.md) | Optimize 256K-context BF16 `Qwen/Qwen3.5-35B-A3B` streaming inference on 1 A100 80GB (up to 4 idle cluster A100s in parallel) under AgentX coding traces | 4 Explorers, 4 Experimenters, 1 Checker, 1 Watchdog · 8 h |

## Workflow evolution (`--workflow rsi-default`)

| Task | Goal and verification | Team |
| --- | --- | --- |
| [Refine the Task-Inference Workflow](rsi-default/rsi-inference.md) | Evolve `src/forersi/workflows/task/inference` from inner-session records and deliver a verified workflow directory runnable via `--workflow <dir>` | 1 Supervisor, 1 cross-family Checker |
