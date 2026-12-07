# SGLang 单卡 A100 推理优化

[English](sglang-single-a100.md) | 简体中文

在单张 NVIDIA A100 80GB GPU（`TP=1`）上优化 BF16 `Qwen/Qwen3.5-35B-A3B` 在 AgentX 多轮编码会话负载下的流式推理性能。

## 任务要求

- 目标模型：`Qwen/Qwen3.5-35B-A3B`，保持原始模型权重与 BF16 精度。[固定]
- 推理引擎：SGLang `v0.5.23`（`297e54fd105e974cdf401e5b4d20253a22c16f90`），单服务实例 `TP=1`。[固定]
- 评测负载：使用 `agentx-harness==1.0.12` 回放官方 256K 数据集 `semianalysis_cc_traces_weka_062126_256k`（匹配模型原生 `262,144` 上下文窗口），分别评测并发 `1` 和 `16`，每档正式计时最多 `300` 秒。[固定]
- 优化指标：提高输出吞吐（`output_token_throughput`，tokens/s）与 P95 交互速度（tok/s，由 `full_response_inter_token_latency` 换算），降低平均及 P95 首 token 延迟（TTFT，ms）和 token 间延迟（ITL，ms/token）；并发 `1` 与 `16` 分别报告。[固定]
- 允许修改的范围：在单卡 80GB 与固定约束内，可修改 SGLang 任意层级的执行架构、调度策略、显存/状态组织、算子实现与启动参数。
- 正式交付规格（单实例部署上限）：最终交付一套面向单张 NVIDIA A100 80GB GPU（`TP=1`）定制的推理代码与启动配置；每个候选服务实例仅能使用 1 张 A100 80GB。[固定]
- 实验可用资源（共享集群动态选卡）：运行于多人共享集群，全队并行实验最多同时使用 4 张空闲 NVIDIA A100 80GB GPU（如同时跑 4 个单卡服务或算子评测），不绑定固定物理卡号，每次运行前动态选用当前无他人任务占用的空闲卡，不同轮次可随时切换卡位。[固定]
- 时间预算：总计 8 小时。[固定]
- 记录语言：所有面向读者的文本（任务目标、候选方案说明与结论、实验摘要与报告、巡查报告）均使用简洁易懂的简体中文撰写；命令行参数、指标键名、代码符号与路径保留原样。

## Agent 团队

所有角色使用 `agy` 后端、主力模型 `gemini-4-neon` 与 `high` 推理强度：4 个 Explorer、共享弹性 Checker 审查池（`quota = "unlimited"`）、最多 4 个 Experimenter（与 4 个并发 GPU 槽位一一对应）与 1 个 Watchdog；单成员上下文窗口设为 500K token（`context_window_tokens = 500000`），80% 自动压缩（`auto_compact_percent = 80`）。

## 启动候选服务

直接在宿主机共享原生 Python 虚拟环境中运行（不使用 Docker 容器），在宿主机持久化复用 Hugging Face、Triton、TorchInductor 与 FlashInfer 缓存；通过 `PYTHONPATH` 挂载候选 SGLang 源码目录并在分配的单张空闲 GPU 上启动服务（并行实例使用不同端口与 `ITERATION`）：

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?请设为当前探索条目的 artifacts/ 目录}"
export ITERATION="tp1-bf16-baseline"
export CUDA_VISIBLE_DEVICES=0  # 运行前按实测空闲情况替换为当前选定的空闲 GPU 卡号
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

从导出的 `profile_export_aiperf.json` 读取正式计时阶段的吞吐、TTFT 与 ITL 指标，并确认 `error_request_count` 为 `0`。算子与内核改动可先通过免起服务的独立脚本快速验证正确性与耗时，服务层改动可先做单并发短窗筛查（如 `--concurrency 16 --benchmark-duration 60 --warmup-requests-per-lane 1`）；基线 `#0` 与完整候选评测可在同一个已启动服务实例上依次测试并发 `1` 和 `16`（两档之间调用 `POST /flush_cache` 清空缓存）：

```bash
command -v agentx >/dev/null || uv tool install --python 3.13 agentx-harness==1.0.12

for concurrency in 1 16; do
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
