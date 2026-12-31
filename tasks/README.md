# Example Tasks

English | [简体中文](README_zh.md)

Ready-to-run task specifications for `--task`. Launch the bundled CPU House Prices starter task from any directory (`--task house-prices-cpu`, with no repository clone, GPU, or account signup required), or copy and adapt the GPU inference and workflow-evolution templates for your cluster. For verified benchmark outcomes across distributed disaggregated SGLang serving, Google Quantum AI compilation, and local CPU modeling, see [Verified case studies](../README.md#verified-case-studies).

## Launch a starter task

Start the bundled CPU tabular modeling task with the default `rsi-default` workflow (add `--workflow task-default` when you want a direct 10-minute single-layer run without the outer workflow supervisor):

```bash
forersi --session house-prices --task house-prices-cpu
```

Pass `--harness` (to select your CLI backend) and `--model` as needed. Edit a local copy of any task file before launch or steer the Coordinator in chat to adjust hardware limits, paths, or budgets. To write your own task specification, see [Write a task](../docs/guide.md#write-a-task).

## Tabular modeling (inner workflow: `task-default`)

| Task | Goal and hardware | Team and budget |
| --- | --- | --- |
| [House Prices Regression (Local CPU)](kaggle/house-prices-cpu.md) | Minimize 5-fold and locked-holdout log-RMSE on the bundled MIT-licensed `tidymodels/modeldata` Ames Housing dataset (`--task house-prices-cpu`) on a 4-thread laptop CPU, with optional Kaggle `submission.csv` output | 2 Explorers, 1 Experimenter, 1 Checker, 1 Watchdog, 10 min |

## Inference optimization (inner workflow: `task-inference`)

| Task | Goal and hardware | Team and budget |
| --- | --- | --- |
| [SGLang Throughput Optimization (TP2)](inference/sglang-throughput.md) | Optimize BF16 `Qwen/Qwen3.5-35B-A3B` serving throughput and TPOT on SGLang at concurrency 1 and 16 (2 A100 GPUs per server, up to 4 A100 GPUs across parallel runs) | 4 Explorers, 4 Experimenters, 1 Checker, 1 Watchdog, 24 h |
| [SGLang Single-A100 Optimization (AgentX)](inference/sglang-single-a100.md) | Optimize 256K-context BF16 `Qwen/Qwen3.5-35B-A3B` streaming inference on 1 A100 80GB GPU (up to 4 idle cluster A100s in parallel) under AgentX coding traces | 4 Explorers, 4 Experimenters, 1 Checker, 1 Watchdog, 8 h |

## Workflow evolution (`--workflow rsi-default`)

| Task | Goal and verification | Team |
| --- | --- | --- |
| [Refine the Task-Inference Workflow](rsi-default/rsi-inference.md) | Evolve `src/forersi/workflows/task/inference` from inner-session records and deliver a verified workflow directory runnable via `--workflow <dir>` | 1 Supervisor, 1 cross-family Checker |
