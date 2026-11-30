# SGLang 单卡 A100 推理优化（AgentX）

[English](sglang-single-a100.md) | 简体中文

在单张 NVIDIA A100 80GB GPU（`TP=1`）上优化 BF16 `Qwen/Qwen3.5-35B-A3B` 在 AgentX 多轮编码会话负载下的流式推理性能。

## 任务要求

- 目标模型：`Qwen/Qwen3.5-35B-A3B`，保持原始模型权重与 BF16 精度。[固定]
- 推理引擎：SGLang `v0.5.23`（提交 `297e54fd105e974cdf401e5b4d20253a22c16f90`），单实例 `TP=1`。[固定]
- 评测负载：使用 `agentx-harness==1.0.12` 回放与模型原生 `262,144`（256K）上下文窗口匹配的官方数据集 `semianalysis_cc_traces_weka_062126_256k`（默认全量集含最高 1M 上下文，超出模型原生 256K 窗口），分别评测活跃会话并发 `1` 和 `16`，将单档正式计时窗口控制在 `180` 秒。[固定]
- 优化指标：提高输出吞吐（`output_token_throughput`，tokens/s）与 P95 交互速度（由 `full_response_inter_token_latency` 换算的 tok/s），降低平均与 P95 首 token 延迟（TTFT，ms）及 token 间延迟（ITL，ms/token）。并发 `1` 与 `16` 分别报告结果。[固定]
- 允许修改的范围：在单卡 80GB 与固定约束内，可修改 SGLang 任意层级的实现与启动参数（前缀缓存、注意力与线性层算子、CUDA Graph、调度批处理、内存池、推测解码等）。
- 实验资源：每个候选服务使用 1 张空闲 NVIDIA A100 80GB；全队同时最多运行 2 个单卡实验实例。[固定]
- 时间预算：总计 8 小时。[固定]

## Agent 团队

2 个 Explorer、2 个 Checker、最多 2 个 Experimenter。

## 启动候选服务

在任务工作目录初始化公共结果目录，并在候选 SGLang 源码目录及分配的单张空闲 GPU 上启动服务（并行实例使用不同端口与 `ITERATION`）：

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export RESULTS_DIR="$PWD/results/qwen3.5-35b-a3b-single-a100-agentx"
export ITERATION="tp1-bf16-baseline"
export CUDA_VISIBLE_DEVICES=0
export SGLANG_PORT=30000
export SERVER_ORIGIN="http://127.0.0.1:${SGLANG_PORT}"
mkdir -p "$RESULTS_DIR"

PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  python -m sglang.launch_server \
  --model-path "$MODEL_ID" --served-model-name "$MODEL_ID" \
  --dtype bfloat16 --tp-size 1 --context-length 262144 \
  --host 127.0.0.1 --port "$SGLANG_PORT"
```

## 运行评测

从导出的 `profile_export_aiperf.json` 读取正式计时阶段的吞吐、TTFT 与 ITL 指标，并核对 `error_request_count` 为 `0`。探索阶段快速筛选假设时可只跑单档短窗（例如 `--concurrency 16 --benchmark-duration 90 --warmup-requests-per-lane 1`）；基线 `#0` 与正式验收须覆盖并发 `1` 和 `16`：

```bash
for concurrency in 1 16; do
  uv tool run --python 3.13 --from agentx-harness==1.0.12 agentx profile \
    --url "$SERVER_ORIGIN" --endpoint /v1/chat/completions \
    --model "$MODEL_ID" --tokenizer "$MODEL_ID" \
    --public-dataset semianalysis_cc_traces_weka_062126_256k \
    --concurrency "$concurrency" \
    --benchmark-duration 180 --warmup-requests-per-lane 2 \
    --agentic-warmup-grace-period 60 --benchmark-grace-period 60 \
    --random-seed 42 --record-processors 1 --unsafe-override \
    --export-level records --ui none --no-auto-plot --use-legacy-max-tokens \
    --output-artifact-dir "${RESULTS_DIR}/${ITERATION}-agentx-c${concurrency}"
done
```
