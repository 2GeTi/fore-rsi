# SGLang 单卡 A100 推理优化（AgentX）

[English](sglang-single-a100.md) | 简体中文

在单张 NVIDIA A100 80GB GPU（`TP=1`）上优化 BF16 `Qwen/Qwen3.5-35B-A3B` 在 256K 上下文 AgentX 多轮编码负载下的流式推理性能。

## 任务要求

- 模型与引擎：`Qwen/Qwen3.5-35B-A3B`（保持原始 BF16 权重），基于 SGLang v0.5.23（`297e54fd105e974cdf401e5b4d20253a22c16f90`），单实例 `TP=1`，上下文窗口 262,144。
- 负载与有效规则：使用 `agentx-harness==1.0.12` 回放 `semianalysis_cc_traces_weka_062126_256k`，测试并发 1 与 16（每档正式计时 300 秒，零错误请求且无宽限期截断）。
- 优化指标：提高输出吞吐（`output_token_throughput`，tokens/s）与 P95 交互速度（tok/s，由 `full_response_inter_token_latency` 换算），降低平均及 P95 首 token 延迟（TTFT，ms）与 token 间延迟（ITL，ms/token），两档并发分别报告。
- 硬件预算：单服务使用 1 张 NVIDIA A100 80GB GPU；在共享集群上最多并行动态借用 4 张空闲 A100 80GB，不绑定固定卡号，不干扰外部任务。
- 可改范围：单卡 80GB 容量内的执行图架构、调度策略、分层缓存与循环状态管理、CUDA/Triton/CUTLASS 算子、投机机制及启动参数。
- 时间与费用预算：8 小时，模型预估费用上限 $80。

## Agent 团队

4 个 Explorer、最多 4 个 Experimenter、1 个 Checker 与 1 个 Watchdog（`agy`，`gemini-4-carbon` `medium`）。

## 启动候选服务

直接在宿主机共享 Python 环境中运行（跨节点复用 Hugging Face、Triton、TorchInductor 与 FlashInfer 缓存），在动态锁定的空闲单卡上启动服务：

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?设为当前探索节点的 artifacts/ 目录}"
export ITERATION="tp1-bf16-baseline"
export CUDA_VISIBLE_DEVICES=0  # 运行前替换为动态锁定的空闲 GPU 卡号
export SGLANG_PORT=30000
export SERVER_ORIGIN="http://127.0.0.1:${SGLANG_PORT}"
mkdir -p "$ARTIFACTS_DIR"

PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  python -m sglang.launch_server \
  --model-path "$MODEL_ID" --served-model-name "$MODEL_ID" \
  --dtype bfloat16 --tp-size 1 --context-length 262144 \
  --mem-fraction-static 0.90 \
  --host 127.0.0.1 --port "$SGLANG_PORT"
```

## 运行评测

从 `profile_export_aiperf.json` 读取指标；在同一热实例上依次评测并发 `16` 与 `1`，两档之间清空缓存：

```bash
command -v agentx >/dev/null || uv tool install --python 3.13 agentx-harness==1.0.12

for concurrency in 16 1; do
  curl -fsS -X POST "${SERVER_ORIGIN}/flush_cache" >/dev/null
  agentx profile \
    --url "$SERVER_ORIGIN" --endpoint /v1/chat/completions \
    --model "$MODEL_ID" --tokenizer "$MODEL_ID" \
    --public-dataset semianalysis_cc_traces_weka_062126_256k \
    --concurrency "$concurrency" \
    --benchmark-duration 300 --warmup-requests-per-lane 1 \
    --agentic-warmup-grace-period 300 --benchmark-grace-period 30 \
    --random-seed 42 --record-processors 1 --unsafe-override \
    --export-level records --ui none --no-auto-plot --use-legacy-max-tokens \
    --output-artifact-dir "${ARTIFACTS_DIR}/${ITERATION}-agentx-c${concurrency}"
done
```
