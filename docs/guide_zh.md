<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 用户指南

[English](guide.md) | 简体中文

本指南按实际上手顺序说明如何选对工作流、编写可复现的任务书、挂载自定义或私有技能与知识包、配置四个 CLI 后端、管理后台会话与弹性并发，以及阅读 `Work progress` 与 `report.md`。

- 初次安装与示例试跑：见[快速开始](../README_zh.md#快速开始)
- 命令语法、参数默认值、退出码与目录结构：见 [CLI 参考](cli_zh.md)
- 内置工作流导航与 Python 工作流开发教程：见[自定义工作流](workflows_zh.md)

## 选择工作流

按优化目标以及是否需要外层在线演进工作流，在以下三个主力工作流之间选择：

| `--workflow` | 什么时候选它 | 启动后的行为 |
| --- | --- | --- |
| `task-default` | 软件工程、算法竞赛、表格建模与通用科研课题的单层直跑 | 直接运行探索、实验、独立 `Checker` 审查与 `Watchdog` 巡检循环，全部预算直接投入解题 |
| `task-inference` | 针对固定模型、加速卡芯片与负载的大模型或深度学习推理优化单层直跑 | 先建立分阶段热点与 Roofline 画像（`target_profile.md` 与各席位 `runtime/eval/workers/<seat>/`），持久化编译缓存至 `<cache-dir>/workflows/task-inference/`，并自动挂载内置 `skills/inference/` 五项加速技能 |
| `rsi-default`（省略时默认） | 常规及数小时以上的无人值守任务，或基于 `--reference` 历史会话演进独立 `--workflow` 目录 | 无需额外的外层冷启动推理开销即可直接拉起预置好的内层 `task-default` 或 `task-inference` 会话（共享同一总预算），内层健康推进期外层保持 0 Token 静默休眠，仅在浮现流程摩擦或整波结算时唤醒演进工作流 |

此外，仓库自维护使用 `forersi-maintain`，独立审查、会话体检修复、运行期轨迹入库、跨会话经验提炼与多源领域调研可分别调用 `sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge-live`、`sidecar-knowledge-distill` 与 `sidecar-knowledge-survey`。

希望把全部 Token 预算直接用于推理集群攻坚时，单层启动 `task-inference`：

```bash
forersi --session vllm-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput_zh.md
```

命令会创建 `outputs/vllm-opt/`，先摸底目标模型与加速卡拓扑，再展开多分支并行优化。

基于已跑完的历史会话复盘流程瓶颈，演进出可独立复用的工作流目录：

```bash
forersi --session refine-task-flow \
  --workflow rsi-default \
  --reference vllm-opt \
  --task tasks/rsi-default/rsi-inference_zh.md
```

ForeRSI 会在真实内层任务运行中验证改版效果，并将通过审查的工作流包保存在 `outputs/refine-task-flow/workspaces/`。

## 编写任务说明

省略 `--task` 可直接在 Coordinator 对话窗输入需求。写三五句目标说明搭配默认 `$80` 单场预算就能直接开跑，Coordinator 会自动在 `operator_intent.md` 补全正向预期、早期 `screen` 快筛节点与公平边界。

对于持续数小时的可复现长跑任务，在 Markdown 任务书中写清下面四件事并通过 `--task my-task.md` 传入：

1. 目标与公平边界：写清基线参考值、达标线与冲刺目标，同时注明不可妥协的硬约束及其保护目的（如 BF16 精度、上下文长度、留出集标签只读或生成质量一致）。
2. 评测命令与指标优先级：给出把结果写进 `$ARTIFACTS_DIR` 的完整评测命令，写明快筛与正式评测的分层标准，以及多指标并存时的主判据。
3. 硬件配额与远端机器连接方式：写明本机 CPU 或显卡限制，或说明本机 ForeRSI 如何通过 `rsync` 与免密 `ssh` 驱动远端常驻容器（写清 SSH 别名、容器名、权重与编译缓存路径、可用卡号与端口）。
4. 团队并发与预算上限：给出各角色并发数与模型（通常 2 到 4 名 `Explorer`、每条独立队列 1 名 `Experimenter`、1 名跨家族 `Checker` 与 1 名 `Watchdog`）；共用实验队列时开启 `--elastic-slots`，并把停止指标与时长或美元预算（默认 `$80`）分开写。

运行期间，`Experimenter` 在各自 `runtime/eval/workers/<seat>/` 目录下编排单跑或批跑，通过 `submit_result` 提交客观 `ExperimentResultRecord` 事实。带隐藏留出集的任务将原题、答案与逐题日志物理隔离在 `<output-dir>/.private_eval/<session>/`，仅 `Experimenter`、`Checker` 与 `Watchdog` 可见。

本地 CPU 建模任务书示例：

```markdown
# 降低表格数据五折交叉验证 RMSE

## 优化目标
基于 data/train.csv 开展特征工程与梯度提升树调优，降低五折交叉验证 RMSE。
五折 RMSE <= 0.120 为合格达标线，继续向 <= 0.112 冲刺。

## 约束与预算
- 仅使用 CPU，最多 8 线程，单次评测耗时控制在 120 秒以内
- 保持 data/test.csv 只读且不读取测试标签，防止留出集信息泄漏
- 停止条件：保留折交叉验证 RMSE <= 0.112
- 全局预算：活跃运行时长上限 2 小时，总 API 预估花费上限 $80
- 分后端上限：claude 累计费用达到 $40 后自动切向 codex 继续跑

## 团队分工
- Explorer：1 名 claude (claude-opus-4-6, medium)，1 名 codex (gpt-5.4, medium)
- Experimenter：1 名，codex (gpt-5.4, medium)
- Checker：1 名，pi (deepseek-chat, medium)
- Watchdog：1 名，codex (gpt-5.4-mini, low)

## 评测命令
评测结果写入节点对应的 ARTIFACTS_DIR 目录：

python eval.py --output-dir "$ARTIFACTS_DIR"
```

<details>
<summary>远端常驻容器推理任务书模板（本机运行 ForeRSI + 免密 SSH 与 rsync）</summary>

```markdown
# 优化远端 GPU 节点 SGLang TP2 吞吐与首字后延迟

## 优化目标
在 262144 上下文长度下提升 BF16 Qwen3.5-35B-A3B 在 SGLang 上的 c=16 输出吞吐（tok/s），
并降低 c=1 平均 TPOT（ms/token）。优先晋级在不退化 c=1 TPOT 与 GSM8K 准确率前提下
提升 c=16 输出吞吐的改动。

## 远端集群与公平边界
- 本机运行 ForeRSI，经免密 SSH 连接远端主机 `gpu-box` 的常驻容器 `sglang-dev`
- 每次评测前用 `rsync -az --delete` 将候选代码同步至远端
  `/workspace/candidates/$EXPLORATION_ID/`，再进入 `sglang-dev` 执行
- 可用硬件：0,1 号卡与 30000 端口（单条实验队列）；只读权重位于
  `/models/Qwen3.5-35B-A3B`，持久编译缓存位于 `/cache/forersi-jit`
- 保持 BF16 权重精度、262144 上下文窗口及采样输出一致性
- 停止条件：c=16 输出吞吐 >= 2200 tok/s 且 GSM8K 准确率不退化
- 资源预算：活跃运行时长上限 12 小时，API 预估花费上限 $120

## 团队分工
- Explorer（共 4 槽位，开启弹性并发槽位）：
    - 1 名通用槽位 codex (gpt-5.4, medium)：挂载会话全部技能
    - 1 名第一性原理槽位 agy (gemini-4-neon, high)：仅挂载
      `profile-stage-bottlenecks` 与 `replay-layer-in-seconds`
    - 2 名专项槽位 codex (gpt-5.4, medium)：分别聚焦 `kernel-and-attention`
      与 `scheduler-and-ipc`，挂载对应子系统技能
- Experimenter：1 名 codex (gpt-5.4-mini, medium)，仅挂载
  `cache-compile-and-warm-load`、`hot-reload-live-server` 与 `cluster-eval`
- Checker：1 名 agy (gemini-4-neon, high)
- Watchdog：1 名 codex (gpt-5.4-mini, low)

## 评测命令
同步候选目录后，在 `sglang-dev` 内执行 15 秒快筛或完整 c=1/c=16 压测，
并将 JSON 结果拷回本机 `"$ARTIFACTS_DIR"`：

./scripts/run_remote_eval.sh --host gpu-box --output-dir "$ARTIFACTS_DIR"
```

</details>

正式开跑前，可对任务书与准备挂载的技能跑一次半秒级零 Token 静态校验或交互式只读走查：

```bash
forersi check --workflow task-inference --task my-task.md --skill ./my-skills --static-only
forersi check --workflow task-inference --task my-task.md --skill ./my-skills
```

## 挂载自定义与私有技能

启动时传入 `--skill`，ForeRSI 会将对应叶子 `SKILL.md` 目录快照到 `<session>/runtime/skills/`。你也可以在任务书团队分工中点名 `local/skills/` 或 `skills/` 下的技能由 Coordinator 启动快照；`--reference` 接力会话与受管内层会话会自动继承快照，自定义工作流则通过 `BaseWorkflow.skills` 预挂载（如 `task-inference`）。

在 `pi`、`codex`、`claude` 与 `agy` 四个后端上，ForeRSI 均会将工作流席位与宿主机个人技能隔离，仅挂载分配给该席位的技能。在 `agy` 上，宿主机 `~/.agents` 与 `~/.gemini/config/{skills,plugins}` 始终被屏蔽（无技能无头运行附带 `--disable-slash-commands`），而已有仓库工作目录的交互窗格仍遵循 `agy` 原生的仓库内 `.agents/` 发现机制。

ForeRSI 按以下优先级查找 `--skill` 目标（`SKILL.md` 头部写法与内置五项推理加速技能说明见[可选技能目录](../skills/README_zh.md)）：

| 存放位置 | Git 跟踪策略 | 典型用途 |
| --- | --- | --- |
| 显式路径（`./my-skill` 或 `/abs/path/to/skills`） | 由调用方管理 | 直接挂载本地技能目录，或传入父级目录自动展开其下全部含 `SKILL.md` 的叶子技能 |
| `local/skills/` | 已由 `.gitignore` 忽略 | 在项目工作区内放置含内部集群地址、SSH 脚本与私有硬件剖析经验的技能，避免误提交 |
| `~/.config/forersi/skills/`（Windows 为 `%APPDATA%\forersi\skills`） | 仓库外部 | 在同一台机器的多个项目间复用个人或团队私有技能 |
| `skills/` | 随仓库或安装包发行 | 项目公共技能及 ForeRSI 随包发行的 `skills/inference/` 推理加速技能 |

启动时可按技能名（自动检索 `local/skills/` 或 `~/.config/forersi/skills/`）或本地目录路径同时挂载多项技能，也可在 `forersi resume` 恢复时向已有会话增量追加新技能：

```bash
forersi --session serving-opt \
  --workflow task-inference \
  --task my-task.md \
  --skill cluster-ops \
  --skill ./team-kernel-playbooks \
  --elastic-slots \
  --detach
```

```bash
forersi resume --session serving-opt --skill ./new-trace-skill --detach
```

### 按角色与 Explorer 分组差异化挂载技能

技能快照进 `<session>/runtime/skills/` 后，Coordinator 会根据 `my-task.md` 团队分工小节的说明为各槽位分配技能子集（独立审查 `Checker` 与 `forersi check` 只读走查始终不挂载任务技能）：

- 未指定过滤清单的槽位默认全挂：角色或某组 `Explorer` 未限定技能范围时，默认挂载当前会话快照中的全部技能。
- 指定技能清单的槽位按列表精挂：点名列出技能短名后，该槽位只挂载列出的子集。若要让第一性原理 `Explorer` 避开私有调优预设，显式只列中性剖析与回放工具即可，不要把列表留空。

在 `my-task.md` 的团队分工小节直接写明各分组的职责焦点与技能范围即可：

```markdown
## 团队分工
- Explorer（共 4 槽位）：
    - 1 名全量工具槽位：挂载全部会话技能
    - 1 名第一性原理槽位：仅挂载 `profile-stage-bottlenecks` 与
      `replay-layer-in-seconds`（不挂私有预设技能）
    - 1 名 `attention-kernels` 专项槽位：挂载 `replay-layer-in-seconds`
      与 `priv-kernel-diag`
    - 1 名 `scheduler-batching` 专项槽位：挂载 `profile-stage-bottlenecks`
      与 `priv-sched-trace`
- Experimenter（1 槽位）：仅挂载 `cache-compile-and-warm-load`、
  `hot-reload-live-server` 与 `priv-cluster-runner`
- Checker（1 槽位，跨家族模型）与 Watchdog（1 槽位）
```

## 挂载自定义与私有知识包

启动时传入 `--knowledge`，ForeRSI 会将对应只读知识包或 `<pkg>/<category>` 子专题切片快照至 `<session>/runtime/knowledge/`。这与 `sidecar-knowledge-live` 运行期写入九小节卡片的 `<output-dir>/<session>/knowledge/` 清晰隔开，该子工作流自身状态存放在 `<session>/subworkflows/sidecar-knowledge-live/`。

Coordinator 也会自动发现 `local/knowledge/` 与 `knowledge/` 下的可选知识包，`--reference` 接力会话则自动继承快照。

内置工作流通过 `BaseWorkflow.knowledge` 预挂载对应包：`task-default` 挂 `general`，`task-inference` 挂 `general` 与 `inference`，`rsi-default` 与 `forersi-maintain` 挂 `workflows`，`sidecar-knowledge-*` 挂 `general/research-and-learning` 并继承宿主快照。

各角色会从 `index.md` 深入打开九小节 `<category>/<slug>.md` 正文与同名 `<category>/<slug>/` 配套脚本。所有知识文章、探针、技能、论文、第三方库与前序记录都被视为可证伪假设：借鉴前先核对环境前提并在当前源码上用 15 秒内本地探针验证，前提变化时重新探验历史死路，推翻旧判断时记录反证交由 `knowledge-1` 原地修订或删除。

ForeRSI 按以下五级顺序查找 `--knowledge` 目标（扁平零 Frontmatter 九小节 `index.md` 结构说明见[知识包目录](../knowledge/README_zh.md)）：

| 存放位置 | Git 跟踪策略 | 典型用途 |
| --- | --- | --- |
| 显式路径（`./my-kb` 或 `/abs/path/to/kb`） | 由调用方管理 | 直接挂载本地知识包目录 |
| `local/knowledge/` | 已由 `.gitignore` 忽略 | 存放完整私有知识包（含 `index.md` 时覆盖同名公开包），或在不建 `index.md`、不分叉公开 `.md` 的前提下在 `<pkg>/<cat>/<slug>/` 叠加本地私有配套文件 |
| 项目 `knowledge/` | 由调用方管理 | 在自有项目仓库内共享团队公共知识包 |
| `~/.config/forersi/knowledge/`（Windows 为 `%APPDATA%\forersi\knowledge`） | 仓库外部 | 在同一台机器的多个项目间复用个人或团队私有知识包 |
| 随包内置 `knowledge/` | 随仓库或安装包发行 | ForeRSI 内置的 `general`、`inference`、`quantum` 与 `workflows` 四套领域知识包 |

启动时可按包名、`<pkg>/<category>` 子专题切片或目录路径挂载多个知识目标，也可在 `forersi resume` 恢复时向已有会话增量追加：

```bash
forersi --session serving-opt \
  --workflow task-inference \
  --task my-task.md \
  --knowledge inference/kernel-design \
  --knowledge ./project-kb \
  --detach
```

```bash
forersi resume --session serving-opt --knowledge ./new-comm-kb --detach
```

### 按角色与 Explorer 分组差异化挂载知识包

与技能分流对称，Coordinator 支持将已快照的知识包及 `<pkg>/<category>` 子专题切片按探索席位差异化分配（独立审查 `Checker` 与 `forersi check` 只读走查始终不挂载知识包）：

- 未限定范围的席位默认全挂：角色或某组 `Explorer` 未指定知识列表时，可读取当前会话挂载的全部知识索引与 `<session>/knowledge/`。
- 指定切片的席位聚焦对应子集：为某组 `Explorer` 点名列出包名或 `<pkg>/<category>` 子专题后，该席位在首轮简报与各执行步骤只看到所分配切片的索引加 `<session>/knowledge/`，并在轮换至 `-2`、`-3` 继任席位时完整继承绑定。

在 `my-task.md` 的团队分工小节与技能一并写明即可：

```markdown
## 团队分工
- Explorer（共 3 槽位）：
    - 1 名第一性原理槽位：仅挂载 `general` 知识包
    - 1 名算子专项槽位：挂载 `inference/kernel-design` 与 `sm90-serving` 知识
    - 1 名全局综合槽位：挂载会话全部知识包
```

## 配置 Agent 后端

ForeRSI 原生调度 Pi、OpenAI Codex、Claude Code 与 Google Antigravity 四个 CLI 后端。未在任务中按角色单独指定时，全队默认使用 `--harness` 选定的后端。

### 首次登录与无头环境凭据

在前景终端启动 `forersi` 时，尚未登录的后端会在终端内引导完成认证。在远程服务器或 `--detach` 后台模式下运行前，可提前准备好环境变量或配置目录：

| 后端参数 | 前景交互登录方式 | 无头环境常用凭据变量 | 配置目录覆盖变量 |
| --- | --- | --- | --- |
| `pi` | 内置供应商选择界面（支持 Google AI Ultra、ChatGPT Codex 等订阅 OAuth 与各家 API Key） | `PI_API_KEYS`（`provider:key` 多密钥池）或 `DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY` 等单供应商变量 | `PI_CODING_AGENT_DIR` |
| `codex` | 浏览器登录、设备码或 API Key | `OPENAI_API_KEY`、`OPENAI_API_KEYS` 或先执行 `codex login --with-api-key` | `CODEX_HOME` |
| `claude` | Claude 订阅账号或 Console OAuth | `ANTHROPIC_API_KEY`、`ANTHROPIC_API_KEYS` 或 `CLAUDE_CODE_OAUTH_TOKEN` | `CLAUDE_CONFIG_DIR` |
| `agy` | Antigravity 登录（`agy login`）或 Gemini Key | `GEMINI_API_KEY`、`GEMINI_API_KEYS`，或设 `AGY_ADC_AUTH=true` 使用 `gcloud` ADC | 面板多账号隔离目录（文件令牌） |

在 `pi` 后端下，若订阅计划与按量 API 同时提供同名模型，建议写成 `google-ai-ultra/gemini-4-neon` 或 `openai-codex/gpt-5.4` 这类带供应商前缀的标识。启动前核验凭据时会直接定位到对应订阅通道，避免多供应商同名模型产生歧义。

以 Codex 作为入口默认后端启动混合团队任务，各角色混用 Claude 或 Pi 的明细写在任务文件或首条消息里：

```bash
forersi --session mixed-team \
  --harness codex \
  --task path/to/task.md
```

若本机 `claude` 命令封装在自定义脚本里且不在系统 PATH 中，启动前先导出可执行文件路径：

```bash
export FORERSI_CLAUDE_EXECUTABLE="$HOME/.local/bin/claude-work"
forersi --session work --harness claude
```

### 自定义模型网关、上下文自动压缩与计费单价

在 `pi` 后端下接入自建 OpenAI 兼容端点（如内部 LiteLLM 网关或 vLLM 服务）时，将其写入 `${PI_CODING_AGENT_DIR:-~/.pi/agent}/models.json`，随后在任务中按 `litellm/<model-id>` 引用即可：

```json
{
  "providers": {
    "litellm": { "baseUrl": "http://litellm.internal:4000/v1", "api": "openai-completions", "apiKey": "$LITELLM_API_KEY", "models": [{ "id": "qwen3-coder" }] }
  }
}
```

默认配置下，四个后端均沿用各自 CLI 的原生默认模型，推理强度在 `agy` 上默认 `high`，在 `codex`、`claude` 与 `pi` 上默认 `medium`。四个后端统一在上下文满 512K Token 时触发自动压缩（小窗口模型在接近自身物理上限处触发）。

第 1 次压缩后，席位留在原窗口继续复用热 KV 缓存；仅在满 2 次压缩且上下文回涨达到 55% 水位时，才于干净边界带着无损首轮简报轮换至 `-2`、`-3` 继任席位。你可以在任务文件中或通过 Coordinator 消息调整压缩阈值。

如果会话使用了自建网关模型或内置价目表未收录的模型，并启用了美元费用预算，可在 `~/.config/forersi/pricing.toml` 补充每百万 Token 的美元单价：

```toml
[models."deepseek/deepseek-reasoner"]
input = 0.55
cache_read = 0.07
output = 2.19
```

<details>
<summary>四后端上下文窗口、压缩环境变量与联网默认项对照</summary>

| 后端 | 默认窗口与压缩行为 | 常用覆盖项与联网说明 |
| --- | --- | --- |
| `codex` | 未在 `config.toml` 指定窗口时启用模型目录完整容量，并将 `model_auto_compact_token_limit` 设为任务压缩阈值（不超过模型有效窗口上限） | 可在 `config.toml` 中设置 `model_context_window` 或 `model_auto_compact_token_limit`；未显式关闭搜索且策略允许时默认开启 `web_search = "live"`，沙箱内执行联网命令可设 `sandbox_workspace_write.network_access = true` |
| `claude` | 凭据支持 1M 上下文时自动为 Opus 4.6 与 Sonnet 4.6 / 4.5 开启 `[1m]` 窗口，并按任务压缩阈值换算 `--autocompact`（200K 模型在接近自身容量上限处压缩） | 设 `CLAUDE_CODE_DISABLE_1M_CONTEXT=1` 关闭 1M；用 `CLAUDE_CODE_AUTO_COMPACT_WINDOW`、`CLAUDE_CODE_MAX_CONTEXT_TOKENS` 或 `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` 覆盖上限与压缩比例；默认允许只读网页检索并遵循本机权限规则 |
| `pi` | 将会话模型窗口设为 `min(物理容量, 目标阈值 + reserveTokens)`，使 Pi 原生 `contextWindow - reserveTokens` 在任务目标 Token 数处触发压缩（小窗口模型在接近自身物理上限处压缩） | 在 `$PI_CODING_AGENT_DIR/models.json` 中配置 `modelOverrides.<id>.contextWindow` 或在 `settings.json` 中调整 `compaction.reserveTokens` 可自定义阈值 |
| `agy` | 成员运行时配置写入会话 `runtime/harnesses/agy/`，将自动压缩阈值设为任务目标 Token 数（小窗口模型按物理容量封顶） | 导出 `AGY_CLI_AUTO_COMPACT_OVERRIDE` 可显式覆盖自动压缩 Token 阈值 |

</details>

## 监控额度、暂停恢复与跨机迁移

ForeRSI 将单场会话的账单消耗与账号剩余额度分开记录，支持随时暂停、额度耗尽后轮换账号续跑、后台托管以及整目录跨机搬迁。

### 多账号管理与查看账号额度

在本地或 `--ssh` 远端连接的运行中及可恢复会话里，切到 `Work progress` 按 `b` 或 `a` 打开账号与预算面板。`--ssh` 模式直接同步并在远端操作多账号并发池与席位绑号，不把 OAuth 令牌拉回本机；已结束的根会话与跨机拷回目录直接展示落盘快照，不读取本机凭据：

- 目录隔离多账号：点击 `[+ 账号]` 在独立配置目录调用原生 CLI 登录，不覆盖宿主机凭据。隔离账号共享本地会话存储，同模型换号时保留原席位名与完整对话历史原地续跑。
- 桌面 Antigravity 一键收录：Antigravity CLI 采用文件令牌，与桌面 `Antigravity.app` 钥匙串独立并共享 SSH 与点文件。若桌面端登录了池外账号，面板直接提供 `[+ 收录并入并发池]` 与 `[⇄ 收录并设为主号]`，无需重开浏览器。
- 并发池平权额度与到期跑道：并列展示默认主号与已保存账号的 `[✓ 并发池]` 开关、剩余比例、重置倒计时与具体时刻（7 天周窗口排在 5 小时窗口之前）以及承载的逻辑席位，并在 Pi 展示 API 余额或订阅状态。
- 本地缓存与按需查询：每个账号本地带随机抖动缓存约 5 分钟，无后台轮询。打开面板先读磁盘快照并仅刷新过期主号，点击 `[↻ 刷新状态]` 才会错峰依次重查全部账号。

四个后端行右侧均提供 `[API Key]` 入口，用于按当前会话配置按量付费密钥池（以 `0600` 权限保存在 `<session>/runtime/harnesses/<agy|codex|claude|pi>/api_keys.json`）：

- 显式人工授权：OAuth 订阅额度耗尽时不会自动滑落到付费密钥池。只有显式填入并启用密钥（或传入 `GEMINI_API_KEYS`、`OPENAI_API_KEYS`、`ANTHROPIC_API_KEYS`、`PI_API_KEYS`）才走按量密钥；点 `[用 OAuth 订阅]` 或 `[用本机账号]` 可在下一轮切回。
- 按成员槽位固定分流：填入多把以逗号或空格分隔的密钥时（`pi` 后端可写 `deepseek:sk-...`），每个成员槽位跨轮次固定绑定同一把密钥，既保留提示词缓存，又成倍放大单把密钥的速率上限。
- 1-Token 生成验活与限流隔离：保存密钥或预检时并发向每把密钥发 1-Token 最小生成请求。遇到 `401` 或 `403` 会拦截并提示原因；部分密钥触发 `429` 月度封顶而其余正常时，自动将触顶密钥移入 `disabled_keys` 隔离。

### 多订阅账号按席位并发分流

当前会话启用两个及以上已保存 OAuth 账号时，ForeRSI 会将并发席位分配到不同账号，并把租约记录在 `<session>/runtime/harnesses/<harness>/oauth_profiles.json`。同一基础席位（`explorer-1` 及其 `-2`、`-3` 继任成员）在连续对话期间固定在同一健康账号上，保护本地连续性与云端提示词缓存。

单个账号触发 `429` 限流时，系统只冷却对应模型家族配额桶（如 Antigravity 的 Gemini Pro、Gemini Flash 与 Claude 独立冷却），并将受影响席位原地切到池内健康账号，保持原席位名与会话 ID 不变。若整个账号的 OAuth 凭证过期，该账号下跨模型家族的全部席位会一并切到健康备用账号，重新登录后恢复。

开启 `-2` 继任席位并注入首轮简报的代际换班，仅用于上下文达到高水位的干净节点边界，或当前模型在全部已启用账号上均耗尽而切换后备模型的场景。

点击账号与预算面板上的 `[✓ 并发池]` 可在线增减启用的账号。当某后端已保存两个及以上账号且存在团队席位时，下方会展开按席位分配列表，涵盖单层会话、`rsi-default` 受管内层会话与活跃伴随子工作流的全部逻辑席位。

点击任意行的 `[⇄ 换号]` 可在自动最优分流与已保存账号间切换，点击 `[全部恢复自动分流]` 清空固定绑定。空闲席位立即切换；有在途节点的席位先做完当前节点、礼让终端输入，并在下一个干净边界保留上下文原地重连。

外层 `rsi-default` 与受管内层会话共享已启用账号池，同时各自独立保存按席位绑号。你也可以在启动或 `forersi resume` 时通过 `--account-profile` 预设：

```bash
forersi --session multi-acct --harness agy \
  --account-profile agy:explorers/explorer-1=alice@example.com \
  --account-profile codex:default,bob@example.com
```

在自动分流模式下为新对话选号时，调度器优先消耗更早到期重置的临期账号额度。某个账号跨过 7 天周重置启动新周期后，正在节点中途对话的成员会平稳做完当前对话，到下次开启新对话的边界再让位给更早到期的账号。

### 后台启动、重连面板与开启弹性槽位

使用 `--detach` 在后台无人值守启动长任务；当多条 `Explorer` 分支共用单台实验机或单个远端容器排队评测时，一并加上 `--elastic-slots`：

```bash
forersi --session nightly-run \
  --workflow task-inference \
  --task path/to/task.md \
  --skill ./my-skills \
  --elastic-slots \
  --detach
```

命令会打印会话名与产物路径并立即返回 Shell。随时查看状态或重新连回实时 TUI 面板（注意没有 `forersi attach` 子命令；`forersi --session` 在会话运行中时直接接入实时面板，已暂停或结束时打开 `Work progress` 待命视图）：

```bash
forersi list
forersi --session nightly-run
```

连接面板后，先按 `Ctrl+B` 松开再按 `q`（或点击左下角 `[后台运行]` 按钮）即可关闭当前查看窗口并保持后台继续运行。在运行中的会话内连按两次 `Ctrl+C` 会安全停止所有成员并保存断点（等同于在 Shell 执行 `forersi stop --session nightly-run`）；浏览已暂停、待命或已结束的视图时按一次 `Ctrl+C` 即可退出。

未开启 `--elastic-slots` 时，排队等待 `Experimenter` 跑评测的 `Explorer` 分支会占住原有槽位。在启动、`forersi resume` 或聊天窗开启 `--elastic-slots` 后，角色在前序分支被动等待下游评测或审查期间可扩展至最高 2 倍并发槽位，避免单条硬件队列卡住新探索。

### 暂停、追加预算与断点恢复

连接交互工作区时，左侧栏底部提供状态指示与快捷控制，顶部提示栏也会在触发预算上限、额度限流或登录过期时给出单步恢复按钮：

| 界面按钮或开关 | 作用 |
| --- | --- |
| `[|| 暂停]` / `[▶ 恢复运行]` | 暂停新回合调度并保存断点，同时保留健康运行中的后台实验租约，恢复后直接无缝续接 |
| `[■ 终止]` | 停止所有成员与后台在跑实验进程，结束会话并整理最终报告 |
| `[后台运行]`（英文 `detach`） | 仅关闭当前终端查看窗口，让工作流留在后台继续运行 |
| `[+2h 并恢复]`、`[+$80 并恢复]`、`[+500M 并恢复]` | 遇到时长、美元或 Token 预算上限暂停时，一键追加额度并立即续跑 |
| `[去登录 / 换号]` | 登录态失效或单账号限流时，直接打开账号面板完成登录或切换备选账号 |
| `[○ 自动续跑]` | 开启后在服务商返回的确定性额度重置时刻到期后自动恢复，与命令行 `--auto-resume-on-quota-reset` 对应 |
| `[详情]`（或点击顶部告警文字） | 按需展开未截断的完整暂停或异常原因、日志尾部摘录、报错成员定位与一键复制面板 |

点击 `[|| 暂停]`（或因预算、额度上限暂停）时，系统只停止新模型回合，不触发 `cleanup_command` 强杀健康的后台压测；恢复后 `Experimenter` 直接检查原进程与 `artifacts/`。执行 `forersi stop`、`forersi delete`、连按两次 `Ctrl+C` 或点 `[■ 终止]` 则会立即终止本地与远端实验进程，释放加速卡。

会话触达活跃时长、美元（默认 `$80`）或 Token 预算上限暂停后，打开 `forersi --session nightly-run` 点击顶栏一键追加按钮（或按 `b` 修改上限）即可续跑。也可以在 `forersi resume` 传入 `--budget`、`--timeout` 或对智能体不可见的 `--pause-after-cost`，或在聊天窗让 Coordinator 上调预算。

当后端账号触发额度上限或 OAuth 授权到期时，ForeRSI 先把受影响席位切到池内健康账号，池内耗尽再递补后备模型。若无可用账号或模型，会话保留各成员原名称、对话历史与在途租约原地暂停，恢复后在原槽位继续。

自动续跑默认关闭。开启 `--auto-resume-on-quota-reset` 或面板开关后，系统在重置时刻加随机抖动宽限期后自动恢复，并可在宿主进程意外强杀后从断点拉起，但不会误重启手动暂停或 `forersi stop` 停下的会话。

在本机桌面从不支持 Kitty 内联 PNG 图表的终端启动交互会话时，若系统装有 Ghostty、Kitty 或 WezTerm（Windows 下为 WezTerm），ForeRSI 会自动切到该图形终端以支持顺滑鼠标操作与内联图表；希望留在当前终端时，启动前设置 `FORERSI_HOST_TERMINAL=current`。

### 延续历史会话与跨机迁移

你既可以用 `--reference` 让新会话站在历史探索成果上继续推进，也可以直接把整个会话目录拷到另一台机器续跑。

基于既有会话开启新一轮优化：

```bash
forersi --session sglang-round2 \
  --reference sglang-round1 outputs/other-run \
  --task tasks/inference/sglang-throughput_zh.md
```

传入 `--reference` 后，原会话目录始终以只读方式挂载，不会被新团队改动：

- 任务工作流接力：约束与评测标准一致时，新团队可沿用历史已验证的最优节点作为 `#0`，或以只读快照导入互补 `mature` 分支继续推进，不盲拷旧运行画像与草稿（需跨场提炼经验请运行 `sidecar-knowledge-distill`）。
- 工作流演进与独立复核：`rsi-default` 与各 `sidecar-*` 子工作流会直接读取参考会话的探索图、代码差异与原始日志，用于定位流程瓶颈、审查节点或提炼持久知识。

需要把会话搬到算力更强的机器时，直接复制整个 `<output-dir>/<session>/` 目录并在新机器上按路径恢复：

```bash
forersi resume --session /data/runs/sglang-round1
```

如果目录内的评测脚本仍写着旧机器的数据集或权重路径，在 Coordinator 对话窗发一句话提示更新为新机器路径即可继续。

## 在运行中调控团队

会话启动后无需等整轮跑完，随时切到 Coordinator 对话窗用日常语言下达指令即可调整方向或资源：

- 调整探索方向：通知 Coordinator 停掉低收益分支、补充新的技术线索（空闲的 Explorer 会按序接手），或开关弹性并发槽位。
- 热更新预算与团队规模：在 `Work progress` 按 `b` 打开账号与预算面板，可在不中断在跑成员的前提下修改时长、Token 与美元上限、各后端分项限额、角色并发数与模型，也可直接在聊天窗让 Coordinator 修改。

### 异常巡检与知识子工作流

已启用的伴随子工作流（`sidecar-checker`、`sidecar-watchdog` 与 `sidecar-knowledge-live`）在任务发布时即以零 Token 预挂载到 `<session>/subworkflows/<sidecar>/`，各自保存运行状态与轨迹，并将核验通过的九小节知识卡片写入 `<session>/knowledge/`：

- Watchdog 增量熔断：运行平稳时零 Token 休眠。常规唤醒核对代码差异、退出码、待测队列积压、算力空置下的干磨以及预期对比测量轨迹，健康回合保持 `normal` 免打扰，偏航回合即时纠偏或重开。
- Watchdog 周期反思：每满 `watchdog_reflection_interval` 周期（默认 5 轮，0 为关闭，可动态调整并同步至 `rsi-default` 内层会话），对照头号瓶颈、单节点增幅、波次迭代速度、Token/美元效率、树多样性与监督花费占比做全局反思。
- 实时知识整理：`sidecar-knowledge-live` 在 `#0` 结算后运行首轮整理，随后按新进展定时唤醒或响应队友消息。`knowledge-1` 在隔离的私有草稿目录（`runtime/workflow/draft/`）内修订卡片，校验路径与相对链接并重建各级 `index.md`，再原子发布到 `<session>/knowledge/`，由 `Watchdog` 异步对照原始证据抽查已发布卡片。
- 非阻塞盲区拓荒：`#0`、`target_profile.md` 与 `reference_landmarks.json` 就绪后触发一次有界首轮拓荒（自包含或极短任务保持休眠），并在前沿停滞、探针连续证伪或收到 Coordinator / Watchdog 请求时再次拓荒（`rsi-default` 外层请求路由至 `<inner_session>/knowledge/`，未全量评测先验在第 5、6 节注明）。
- 外部独立运行：可用 `sidecar-watchdog --reference` 体检任意会话，用 `sidecar-knowledge-distill` 提炼持久知识包，或运行 `sidecar-knowledge-survey` 交叉调研外部源码与论文。

<details>
<summary>手动执行外部集群实验与解除资源清理受阻状态</summary>

如果评测必须在隔离集群上由人工手动运行，可在当前在跑实验结束后让 Coordinator 将 Experimenter 配额设为 0。候选节点进入排队中状态后，打开 `<output-dir>/<session>/explorations/<id>-<name>/record.md` 查看其代码目录与评测要求。

跑完评测并确认测试进程退出后，在同目录写入结构化数据 `experiment_report.json`（可选补充不超过 1 MiB 的 `experiment_report.md`），随后在聊天窗通知 Coordinator 录入结果。

`experiment_report.json` 中每条测量记录的 `status` 取值含义如下：

| `status` 取值 | 适用场景 |
| --- | --- |
| `"valid"` | 与 `#0` 基线同等工作量且零报错完成的正式评测 |
| `"reference"` | 缩小样本或单算子级别的快速筛查数据 |
| `"failed"` | 评测崩溃、超时或请求被截断（此时 `value` 填 `null`） |
| 空数组 `[]` | 仅做定性编译或功能核验、无数值指标时将 `measurements` 设为空数组 |

若某次实验中断时上报了 `resources_released: false`，系统会保留硬件占用标记并将节点标为待确认资源清理，防止后续实验撞上残留进程。登录机器确认进程、显卡与端口均已释放后，在聊天窗告知 Coordinator 已清理完毕即可放行排队实验，已有合格数据无需重跑。

包含启动复用模式、加载与有效压测耗时、磁盘剖析文件路径及实际执行命令的 `experiment_report.json` 示例：

```json
{
  "exploration_id": "1",
  "experiment_summary": "C16 吞吐较 #0 提升 +14.2%",
  "resources_released": true,
  "execution_mode": "hot_reload",
  "startup_load_seconds": 3.2,
  "active_eval_seconds": 28.5,
  "profile_paths": ["artifacts/iter-1/trace_summary.json"],
  "experiment_commands": ["python runtime/eval/workers/experimenter-1/run_bench.py --concurrency 16"],
  "measurements": [
    {
      "condition": "random, concurrency 16",
      "metric": "output throughput",
      "unit": "tok/s",
      "direction": "higher",
      "status": "valid",
      "value": 1485.4,
      "evidence": "artifacts/iter-1/summary.json#output_throughput",
      "parents": [
        {
          "exploration_id": "0",
          "value": 1300.6,
          "evidence": "../0-baseline/artifacts/summary.json#output_throughput"
        }
      ]
    }
  ]
}
```

</details>

## 查看 Work progress 与 report.md

连接任意运行中或已保存的会话，既可在终端交互式 `Work progress` 界面浏览全局进展，也可直接打开磁盘上的 Markdown 汇总报告。

### Work progress 界面与快捷键

左侧边栏列出所有成员窗格、运行控制按钮、账号与预算入口以及嵌套子会话，右上角徽标实时对照预算上限显示累计花费与活跃运行时长：

- 实验主机与资源摘要：概览页在优化目标下方列出实验宿主的 CPU 核数与负载、内存、GPU、磁盘可用空间及在用实验槽位（`--ssh` 远端会话直接透传远端资源，详细逐槽规格表在成本与用量页）。
- 团队视图与阶段池连线：每个逻辑席位归并为一张在任卡片，标明接力棒次与累计交付或审查数，历史换班折叠在左侧边栏。探索、实验与审查池围绕在途 `#ID` 水平对齐并以总线标注，附着的 Watchdog 与 Knowledge 同步展示巡检与成卡进度。
- 状态清晰与带单位步数：活跃席位高亮，等待下游的席位零 Token 静候，暂停待命席位呈钢蓝灰 `‖`，已退出席位淡化为 `○`。左侧边栏只留图标、完整角色名与对齐状态词，右侧团队卡片与成员顶栏在调用工具后显示带单位步数（如 `63 步`）。
- 多账号徽章与直连查看：多账号并发时，团队卡片、成本与用量页、概览行与节点页首同步显示 `@账号` 徽章，并按在用模型家族展示绿色池内接力状态。首轮零步遇耗尽账号会原地换绑不留空壳；点击休眠成员可从第 1 轮浏览完整记录，点击子会话或 `--ssh` 的 Coordinator 可直接连入交互终端。

切入 `sidecar-*` 子工作流时，上方两页画布会随边车职责切换形态。知识边车绘制按专题分组的知识图谱并标出第 8 节连线与配套脚本，审查边车展示节点审查裁决与报告全文入口，巡检边车则按轮次串联巡检脉络并标出周期战略反思里程碑。

切到团队页即可查看各边车的上游输入源、在任席位以及下游核验或目标会话连接。点击目标会话卡片可进入只读视图浏览参考会话详情。

琥珀色与玫红标记只落在触发额度耗尽、需登录或运行报错的源头席位上，手动暂停整支团队时界面依然清爽。代码异常、多分支故障、CLI 登录失效或 `--ssh` 断流导致暂停时，顶部提示栏保持一到两行紧凑排布。

在任意终端窗格点击告警标题或 `[详情]`，或在 `Work progress` 按 `d`，即可打开完整折行的诊断弹窗，查看未截断原因与 `runtime/workflow.log` 尾部错误摘录，支持一键复制或直跳报错成员窗格。

探索图每张卡片在顶框标注 `#ID`，下方列出探索、排队、实验和审查耗时。被动等待直接写明对象：排队中、已测待结项、观察内层运行（`rsi-default`）、待审查、审查中、待结项确认、待配额或需登录。

每个有资格启动的探索席位从零时刻起即展示真实 `#ID` 卡片（`选方向中`，并实时反映调研学习、反思复盘、选方向或实验中的当前阶段与分钟计时），不再生成虚拟占位卡。双击任意活跃卡片，或选中后按 `Enter`，即可切到该席位的实时终端对话窗格。

卡片按 `#0` 工况顺序对齐展示最多三项指标，优先列出相对最强已测父节点的净变化：全量 `"valid"` 提升为绿、回退为玫红、持平为青，快筛 `"reference"` 保持琥珀色并在回退时将涨跌幅标为玫红。父节点非 `#0` 时宽屏附列相对 `#0` 的累计变化，方案页与实验数据页共用同一多工况表格并汇总角色归属与花费。

在 `Work progress` 焦点下可直接使用的快捷键：

| 按键 | 作用 |
| --- | --- |
| `1` / `2` / `3` | 在顶部切换探索图、团队与进展曲线（工作流支持进展曲线且终端支持 Kitty 图形协议时显示曲线页） |
| `-`、`0`、`+` 或 `=` | 缩小、还原 100% 比例或放大上方图谱（也可点击分隔横线上的缩放按钮） |
| `h` / `l` 或 `[` / `]` | 左右平移探索图；按大写 `H` / `L` 以大步长快速平移 |
| `y` / `Y` | 在原始值、提升 % 与倍数 × 三种纵轴量纲之间循环切换（曲线图、里程碑条与概览实验对比表同步更新） |
| `x` / `X` | 在进展曲线页循环切换活跃时间、评测步数、美元花费、调用次数、Token 与实验算力横轴 |
| `o` / `c` / `m` / `k` | 在下方详情区切换概览、成本与用量、消息空间与知识（选中卡片时额外展示节点方案、实验数据、巡查报告或审查报告页） |
| `b` 或 `a` | 打开账号与预算管理面板 |
| `d` | 当会话存在完整暂停或故障说明时，打开或关闭完整异常与暂停诊断弹窗 |
| `r` 或 `R` | 从断点恢复已暂停或意外中断的会话；当运行中且空闲的 Coordinator 达到多次压缩换新水位时，按 `R` 可在确认后原位无损换新对话窗口 |
| `Esc` 或 `Backspace` | 从子会话视图返回上一级父会话 |
| `Ctrl+B` 松开再按 `q` | 退回当前 Shell 并保持运行中的团队继续在后台工作 |

在进展曲线页中，默认的活跃时间视图在得分曲线下方对齐展示各成员活动泳道（同一席位换班后仍在同一泳道连续绘制）。泳道直观呈现节点负责区间、实验算力窗口、Watchdog 干预与暂停边界，宽屏右上角补充摘要栏，底边附带可点击跳转的里程碑链。

按 `y` 或点击原始值、提升 % 与倍数 × 按钮，曲线纵轴、参考线、里程碑链与概览实验对比表同步切换。提升 % 与倍数 × 均以 `#0` 为 0% 和 1.00× 起点，无论指标越大越好还是越小越好都统一向上代表改善（`#0` 基线为 0 或负数的指标保持原始值）。

按 `x` 可将横轴切换为评测步数、美元花费、调用次数、Token 总量或实验算力耗时，点右上角高清图按钮可打开当前量纲的高清 PNG。不支持内联图形的终端（如 Terminal.app 或 iTerm2）可在概览对比表顶栏切量纲并点指标名开图；对比表始终把 `#0` 放首位，随节点数增多自动由横向切为竖排。

### 实时 report.md 与进展图表

每当节点测出新数据或分支结项时，ForeRSI 都会自动更新 `<output-dir>/<session>/report.md` 与 `report_assets/` 目录：

- 任务概览与核心指标进展：汇总当前优化目标、最新巡查报告链接，以及各评测工况相对基线 `#0` 的最优成绩。
- 效率与成本明细：按角色、模型与探索节点统计活跃运行时长、实验算力耗时、热加载与常驻热复用相对冷启动的命中次数、启动加载与有效压测耗时占比、跨分支去重后的 Token 消耗、调用次数和预估美元花费。
- 探索节点、知识与实验对比：列出基线、活跃、领先、已晋升及近期尝试的关键节点（完整未裁剪历史保存在 `explorations/lineage.sqlite3`），连同已入库的知识文章、按工况分组的测量对比表，以及待确认资源清理提示。
- 里程碑与搜索轨迹图：同时生成动态 SVG 与高清 PNG 图表，对比采纳主干里程碑与全量搜索轨迹，在按活跃时间展开的曲线下方同步绘出各成员工作区间与花费泳道，并在折叠块内附带按活跃时间和按评测步数排列的双横轴视图。
