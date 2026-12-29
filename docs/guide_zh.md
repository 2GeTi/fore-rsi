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
| `task-default` | 软件工程、算法竞赛、表格建模与通用科研课题的单层直跑 | 直接运行探索、实验、独立 `Checker` 盲审与 `Watchdog` 巡检循环，全部预算直接投入解题 |
| `task-inference` | 针对固定模型、加速卡芯片与负载的大模型或深度学习推理优化单层直跑 | 先建立分阶段热点与 Roofline 画像（`shared/target_profile.md` 与 `shared/experiment_runbook.md`），持久化编译缓存至 `<cache-dir>/workflows/task-inference/`，并自动挂载内置 `skills/inference/` 五项加速技能 |
| `rsi-default`（省略时默认） | 常规及数小时以上的无人值守任务，或基于 `--reference` 历史会话演进独立 `--workflow` 目录 | 无需额外的外层冷启动推理开销即可直接拉起预置好的内层 `task-default` 或 `task-inference` 会话（共享同一总预算），内层健康推进期外层保持 0 Token 静默休眠，仅在浮现流程摩擦或整波结算时唤醒演进工作流 |

此外，仓库自维护使用 `forersi-maintain`，独立盲审、会话体检修复、运行期轨迹入库、跨会话经验提炼与多源领域调研可分别调用 `sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge-live`、`sidecar-knowledge-distill` 与 `sidecar-knowledge-survey`。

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

ForeRSI 会在真实内层任务运行中验证改版效果，并将通过盲审的工作流包保存在 `outputs/refine-task-flow/workspaces/`。

## 编写任务说明

省略 `--task` 可直接在 Coordinator 对话窗输入需求。写三五句目标说明搭配默认 `$80` 单场预算就能直接开跑，Coordinator 会自动在 `shared/operator_intent.md` 补全正向预期、早期 `screen` 快筛节点与公平边界。

对于持续数小时的可复现长跑任务，在 Markdown 任务书中写清下面四件事并通过 `--task my-task.md` 传入：

1. 目标与公平边界：写清基线参考值、达标线与冲刺目标，同时注明不可妥协的硬约束及其保护目的（例如保持 BF16 精度、上下文长度、生成质量一致，或落实盲测留出集只读隔离：将未见留出源题面、真实标签与逐题轨迹存放在私有评测目录 `$FRSI_PRIVATE_EVAL_DIR` 或外部只读路径，不放入 `shared/` 或 `$ARTIFACTS_DIR`，对探索者仅暴露聚合留出分）。
2. 评测命令与指标优先级：给出把结果写进 `$ARTIFACTS_DIR` 的完整评测命令，完整评测很快时直接跑单层正式评测（免去 `#0` 重复双跑），完整评测较慢或包含多子题时可按需配置带明确适用范围 `scope`（如 `invsqrt`、`dqi`、`prefill`、`fold-0`）的 `EvaluationLadder` 分级快筛与顶层正式评测，并写明多并发或多指标并存时以哪项指标作为主判据。常规评测命令默认直通零 Token 的 `DeterministicEvalContract` 调度器并对 `shared/` 评测脚本与真值文件加只读防篡改锁。不依赖独占常驻服务且耗时在 300 秒内的快筛可在探索回合内直接执行，跑赢且未改码的候选当轮直通正式评测；共享常驻集群则按拓扑亲和度自动重排共租批次。
3. 硬件配额与远端机器连接方式：写明本机 CPU 或显卡限制，或说明本机 ForeRSI 如何驱动远端集群。常见实用范式是在本机开发机运行 `forersi`，由 Agent 通过 `rsync` 将候选代码同步到远端 GPU 机器，再经免密 `ssh` 在远端常驻容器内执行评测（写清 SSH 主机别名、常驻容器名、预挂载的只读权重与持久编译缓存路径，以及可用卡号与端口）。
4. 团队并发与预算上限：给出初始角色并发数与模型（通常设 2 到 4 名 `Explorer`、单机小规模直通零 Token `DeterministicEvalContract` 时设 1 名 `Experimenter`，多机大资源高并发集群或交互评测队列按主机规模与并发剖析运维需求弹性配置多席且空闲零 Token 休眠、1 名及以上可随盲审积压弹性扩展且空闲零 Token 休眠的跨家族 `Checker`，以及 1 名 `Watchdog`）；多条探索分支共用单条实验队列时开启 `--elastic-slots`；把代表最终达标的指标写进停止条件，把时长、Token 与美元限额（默认 `$80`）写进预算，后续追加预算不会改变优化目标。`#0` 基准落盘及后续阶段切换时，Coordinator 会依据物理排队耗时比自主微调 `Explorer`、`Experimenter` 与 `Checker` 配比。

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
    - 1 名第一性原理槽位 agy (gemini-2.5-pro)：仅挂载
      `profile-stage-bottlenecks` 与 `replay-layer-in-seconds`
    - 2 名专项槽位 codex (gpt-5.4, medium)：分别聚焦 `kernel-and-attention`
      与 `scheduler-and-ipc`，挂载对应子系统技能
- Experimenter：1 名 codex (gpt-5.4-mini, medium)，仅挂载
  `cache-compile-and-warm-load`、`hot-reload-live-server` 与 `cluster-eval`
- Checker：1 名 agy (gemini-2.5-pro)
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

启动时在命令行传入 `--skill`，ForeRSI 会将对应叶子技能目录快照到 `<session>/runtime/skills/`。在全部四个 CLI 后端（`pi`、`codex`、`claude` 与 `agy`）上，工作流席位都会与宿主机无关个人技能隔离，只挂载该席位显式分配的会话技能。

在 `agy` 上，宿主机 `~/.agents` 与 `~/.gemini/config/` 下的技能和插件始终屏蔽，无技能的无头与临时子代理还会附带 `--disable-slash-commands`。交互 TUI 与已挂载技能的现有仓库工作目录仍遵循 `agy` 原生的仓库 `.agents/` 发现机制，因为该 CLI 目前没有独立于 `/mcp` 的仓库技能关闭开关。

你也可以在任务书的团队分工中点名分配 `local/skills/` 或 `skills/` 下的可发现技能，由 Coordinator 在启动时自动快照；通过 `--reference` 接力的新会话与托管内层会话也会自动继承已有快照。自定义 Python 工作流可通过 `BaseWorkflow.skills` 预挂载技能，`task-inference` 就是用这种方式自动带上内置推理加速技能的。

ForeRSI 按以下五级优先级查找 `--skill` 目标（`SKILL.md` 头部写法与内置五项推理加速技能说明见[可选技能目录](../skills/README_zh.md)）：

| 存放位置 | Git 跟踪策略 | 典型用途 |
| --- | --- | --- |
| 显式路径（`./my-skill` 或 `/abs/path/to/skills`） | 由调用方管理 | 直接挂载本地技能目录，或传入父级目录自动展开其下全部含 `SKILL.md` 的叶子技能 |
| `local/skills/` | 已由 `.gitignore` 忽略 | 在项目工作区内放置含内部集群地址、SSH 脚本与私有硬件剖析经验的技能，避免误提交 |
| 项目 `skills/` | 由调用方管理 | 在自有项目仓库内共享团队公共技能 |
| `~/.config/forersi/skills/`（Windows 为 `%APPDATA%\forersi\skills`） | 仓库外部 | 在同一台机器的多个项目间复用个人或团队私有技能 |
| 随包内置 `skills/` | 随仓库或安装包发行 | ForeRSI 随包发行的 `skills/inference/` 推理加速技能 |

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

技能快照进 `<session>/runtime/skills/` 后，Coordinator 会根据 `my-task.md` 团队分工小节的说明为各槽位分配技能子集（独立盲审 `Checker` 与 `forersi check` 只读走查始终不挂载任务技能）：

- 未指定过滤清单的槽位默认全挂：角色或某组 `Explorer` 未限定技能范围时，默认挂载当前会话快照中的全部技能。
- 指定技能清单的槽位按列表精挂：为某组 `Explorer` 或 `Experimenter` 点名列出技能短名后，该槽位只挂载列出的技能。当会话同时挂载了私有调优预设和中性剖析执行工具时，若希望保留一路不受预设思路束缚的第一性原理 `Explorer`，应为该组显式指定只挂中性剖析与回放工具，不要留空技能列表（留空会挂载全部会话技能，显式只列中性工具才能排除私有预设）。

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

启动时在命令行传入 `--knowledge`，ForeRSI 会将对应只读知识包或 `<pkg>/<category>` 子专题切片快照至 `<session>/runtime/knowledge/`。跨场输入与单场运行期间经盲审后发布到 `<output-dir>/<session>/knowledge/` 的九小节知识卡片清晰隔开，维护卡片的 `sidecar-knowledge-live` 则把自己的运行状态、对话轨迹与草稿暂存目录留在 `subworkflows/sidecar-knowledge-live/`。本场发布的知识卡片会在 `KnowledgeStore` 中覆盖同名 `<category>/<slug>.md` 旧卡，同时从 `<session>/runtime/knowledge/<pkg>/` 物理清理被覆盖的旧副本、配套目录与索引条目（并在 `manifest.json` 的 `shadowed_cards` 中留存来源归属），并在 `explorations/frontier_brief.md` 中标出覆盖标记与可运行探针入口。

Coordinator 在解析任务书时也会自动发现 `local/knowledge/` 与 `knowledge/` 下尚未挂载的可选知识包按需快照，`--reference` 接力会话则自动继承前序快照。内置工作流通过 `BaseWorkflow.knowledge` 默认挂载配套知识包：`task-default` 挂载 `general`，`task-inference` 挂载 `general` 与 `inference`，`rsi-default` 与 `forersi-maintain` 挂载 `workflows`，`sidecar-knowledge-*` 默认挂载 `general/research-and-learning` 元知识切片并继承宿主会话已挂载的领域知识包。

全角色查阅知识库时会越过 `index.md` 直接打开九小节 `<category>/<slug>.md` 正文与同名 `<category>/<slug>/` 配套脚本，把一切知识文章、配套探针、技能手册、外部论文、开源或厂商库与前序记录都视为带前提的可证伪假说。采纳前先核对环境与边界前提并在当前源码上跑 15 秒内本地探针验证；原有失效前提改变时重新验证旧死路，一旦实验推翻旧结论就记录一手反证，由 `Knowledge`（`knowledge-1`）原地修订或删除过时卡片。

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

与技能分流对称，Coordinator 支持将已快照的知识包及 `<pkg>/<category>` 子专题切片按探索席位差异化分配（独立盲审 `Checker` 与 `forersi check` 只读走查始终不挂载知识包）：

- 未限定范围的席位默认全挂：角色或某组 `Explorer` 未指定知识列表时，可读取当前会话挂载的全部知识索引与 `<session>/knowledge/`。
- 指定切片的席位聚焦对应子集：为某组 `Explorer` 点名列出包名或 `<pkg>/<category>` 子专题后，该席位在首轮简报与各执行步骤只看到所分配切片的索引加本场 `<session>/knowledge/`，避免其他无关目录分散注意力，并在上下文达到水位轮换至 `-2`、`-3` 继任席位时完整继承绑定。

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

在 `pi` 后端下，若订阅计划与按量 API 同时提供同名模型，建议写成 `google/gemini-2.5-pro` 或 `openai-codex/gpt-5.4` 这类带供应商前缀的标识。启动前核验凭据时会直接定位到对应供应商通道，避免多供应商同名模型产生歧义。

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

默认配置下，省略 `--model` 时各后端直接沿用当前账号的原生默认模型；未传 `--effort` 时入口 `Coordinator` 在模型支持的前提下默认使用 `low` 档加速冷启动建档，工作角色在支持推理强度的 `agy` 模型上默认使用 `high`（standalone 模型不附带推理强度）、在 `codex`、`claude` 与 `pi` 上默认使用 `medium`。四个后端上已建立的活跃或恢复对话都会冻结磁盘系统提示词前缀，并避免因可访问目录变化重启在途对话（其中 `agy` 还会跨恢复持久冻结 `--add-dir` 目录列表，而 `pi` 本身没有 `--add-dir` 参数），后续引导变更通过排队用户消息一次性递送以保护提示词 KV 缓存。团队成员统一在上下文满 512K Token 时触发自动压缩（物理窗口不足 512K 的模型在接近自身物理上限处触发），第 1 次压缩后留在原窗口走轻量同窗重锚以继续复用热 KV 缓存，满 2 次压缩且上下文回涨达到 55% 水位、或已满 3 次及以上压缩（即便刚压完水位暂时低于 55%）时，于干净边界带着四维无损首轮简报轮换至 `-2`、`-3` 继任席位。你可以在任务文件中说明，或在运行中向 Coordinator 发送消息调整自动压缩的 Token 阈值。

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

在本地或 `--ssh` 远端连接的运行中及可恢复会话里，切到 `Work progress` 按 `b` 或 `a` 可打开账号与预算面板。在 `--ssh` 远端模式下，面板实时同步远端非敏感多账号并发池、配额缓存与按席位绑号状态，并直接把并发池开关、主号切换与席位分配下发到远端宿主机，不会把远端 OAuth 令牌拉回本机。已结束的根会话与跨机拷回目录则直接展示落盘快照，不读取查看端本机凭据：

- 目录隔离多账号与桌面一键收录：在 Antigravity、Codex、Claude Code 与 Pi 下点击 `[+ 账号]`，会在独立配置目录中调用原生 CLI 登录，不覆盖宿主机默认凭据。其中 Antigravity 采用文件存储 CLI 令牌，与桌面端 `Antigravity.app` 的系统钥匙串相互独立，同时继续共享本机 SSH 配置与点文件，并将工作流席位与宿主机全局/个人技能隔离，方便你在桌面客户端保持常用账号在线的同时让 ForeRSI 独立运行其他已保存账号。当桌面端登录了尚未加入当前并发池的账号时，面板直接提供 `[+ 收录并入并发池]` 与 `[⇄ 收录并设为主号]` 按钮，省去重复打开浏览器授权。四个后端的隔离账号共享本地会话存储，同模型换号时可在原席位名与原会话 ID 上直接原地续跑，保留完整多轮对话历史。
- 并发池平权额度与到期跑道：面板将默认主号与所有已保存账号并列展示，统一列出 `[✓ 并发池]` 开关、各窗口剩余比例、距过期时长与具体重置时刻（7 天周窗口排在 5 小时短窗口之前，方便对比临期余量）以及当前承载的逻辑席位名单，并在 Pi 后端展示 DeepSeek、OpenRouter、Moonshot 可用余额或已配置订阅通道状态。
- 本地持久化冷却与按需错峰查询：每个账号的查询结果在本地带随机抖动持久化缓存约 5 分钟，无后台定时轮询；返回空窗口或等待首轮请求起算倒计时的闲置账号同样遵守磁盘冷却，不会周期性重查。打开面板时直接读取磁盘缓存快照并仅在主号过期时刷新，点击右上角 `[↻ 刷新状态]` 才会按随机错峰间隔依次重查全部已保存账号。

四个后端行右侧均提供 `[API Key]` 入口，用于按当前会话配置按量付费密钥池（以 `0600` 权限保存在 `<session>/runtime/harnesses/<agy|codex|claude|pi>/api_keys.json`）：

- 显式人工授权：OAuth 订阅额度耗尽时，ForeRSI 不会自动滑落到付费 API 密钥池。默认 OAuth 模式下，四个后端会剥离各自对应的环境 API 密钥变量（`codex` 剥离 `OPENAI_API_KEY`、`claude` 剥离 `ANTHROPIC_API_KEY`、`agy` 剥离 `GEMINI_API_KEY` 与 `GOOGLE_API_KEY`、`pi` 剥离各供应商密钥）及自定义 `*_BASE_URL` 网关变量（`OPENAI_BASE_URL`、`ANTHROPIC_BASE_URL`、`GOOGLE_GEMINI_BASE_URL`、`GEMINI_API_BASE_URL`），避免订阅会话静默走按量计费或误连外部网关。付费密钥与自定义网关只在当前会话显式填入并启用（或在命令行传入 `GEMINI_API_KEYS`、`OPENAI_API_KEYS`、`ANTHROPIC_API_KEYS`、`PI_API_KEYS`）时生效；点击 `[用本机账号]` 可在下一轮直接切回订阅或本地账号。
- 按成员槽位固定分流：填入多把以逗号或空格分隔的密钥时（`pi` 后端可写成 `deepseek:sk-...` 这类带供应商前缀的形式），每个成员槽位跨轮次固定绑定同一把密钥，既保留各成员的提示词缓存，又成倍放大单把密钥的每分钟请求与消费速率上限。
- 1-Token 真实生成验活与限流隔离：保存密钥或启动预检时，系统会并发向每把密钥发送 1 个 Token 的最小生成请求，替代免配额的模型列表检查。遇到 `401`（密钥无效）或 `403`（未开启计费或无权限）会按序号与尾号掩码提示具体原因并拦截保存；若多把密钥中有部分触发 `429` 月度消费封顶而其余密钥正常，系统会自动将触顶密钥记入 `disabled_keys` 隔离并启用剩余可用密钥分流，防止探索槽位分到失效密钥。

### 多订阅账号按席位并发分流

当前会话启用两个及以上已保存 OAuth 账号时，ForeRSI 会将并发席位分配到不同账号，并把基于稳定账号指纹的租约记录在 `<session>/runtime/harnesses/<harness>/oauth_profiles.json` 中。同一基础席位（如 `explorer-1` 及其 `-2`、`-3` 上下文换班继任成员）在连续多轮对话期间始终固定在同一健康账号上，保护本地会话连续性与云端提示词缓存。当单个账号触发 `429` 限流时，系统只冷却这个账号对应的模型家族配额桶（例如 Antigravity 下 Gemini Pro、Gemini Flash 与 Claude 三套配额桶各自独立冷却，互不影响），并将受影响席位原地切到池内其他健康账号继续运行，保持原席位名与底层会话 ID 不变，不改写全局 `active.json`，也不打扰其他健康席位。如果整个账号的 OAuth 登录凭证过期，系统会把同账号下跨模型家族的全部席位一并切到健康备用账号，重新登录后自动恢复。开启 `-2` 继任席位并注入四维首轮简报的代际换班，仅用于上下文达到高水位的干净节点边界，或当前模型在全部已启用账号上均耗尽而跨模型故障转移的场景。

你可以在账号与预算面板的并发账号池卡片上点击 `[✓ 并发池]` 在线增减本场会话启用的账号。当某后端已保存两个及以上账号且会话存在团队席位时，账号池下方会展开按席位分配账号列表，涵盖单层会话、`rsi-default` 受管内层会话与活跃伴随子工作流的全部逻辑席位。点击任意席位行的 `[⇄ 换号]` 可在自动最优分流与已保存账号之间循环切换，点击顶栏 `[全部恢复自动分流]` 可一键清空固定绑定。空闲席位会立即切换租约；正在推进在途工作单元的席位会先把当前节点在原健康账号上做完、礼让终端输入框草稿，并在到达干净边界时带着原对话上下文原地重连到新账号。外层 `rsi-default` 与受管内层会话共享已启用的并发账号池，同时各自独立保存按席位固定绑号，互不覆盖；你也可以在启动及 `forersi resume` 时通过 `--account-profile` 限定账号子集与固定席位：

```bash
forersi --session multi-acct --harness agy \
  --account-profile agy:explorers/explorer-1=alice@example.com \
  --account-profile codex:default,bob@example.com
```

在自动最优分流模式下为新席位选号时，调度器严格按真实物理作废时间 `min(周刷时间, subscription_expires_at)` 与剩余时间裕度排序（永久断续日可来自账号元数据、`--account-profile <harness>:<profile>@expires=YYYY-MM-DD`，未显式覆盖时对 `agy` 账号可选兜底读取本机 `~/.gemini/antigravity/agy_membership_ledger.json`）。今晚周刷作废的额度与明天会员到期作废的额度价值等价，永久断续只在相差不到 1 小时的同一紧迫小时内作为平手决胜，不会跨日插到今晚重置的账号前面。

为集中消耗最紧迫账号的 5 小时配额桶并规避单号并发过高触发风控，调度器按模型为单号设置防风控软上限（普通与默认模型如 `neon` 约 25 权重席，重推理模型如 `carbon` 收紧至 15 权重席），通过 `<user_state_dir>/account_profiles/<harness>/active_occupancy.json` 在同宿主机多场并发会话间共享实时占用，并给 `Coordinator`、`Watchdog`、`Knowledge`、`Checker` 等低耗控制席赋 0.15 轻权重，避免轻控制席挤占主力工人名额。只有当前本机桌面端 `Antigravity.app` 在线交互账号会在 5 小时桶跌破 20% 时保留交互缓冲；其余非桌面账号（包括远端服务器上的全部会话账号）不做 20% 提前限速，按真实截止日优先级一路满额消耗到自然耗尽或触发真实 `429` 冷却。只要第 1 紧迫号未达软上限、未进入 `429` 冷却（若为本机桌面在线号则 5 小时桶不低于 20%），新席位与干净换班边界优先集中绑定它；一旦达到软上限、触底冷却或本机桌面号触及 20% 交互缓冲，新席位顺滑溢流到第 2、第 3 个次紧迫账号，不平摊给长周期号。活跃消耗中的账号每 15 至 20 分钟自动轻刷配额快照，遇到瞬时超时保留上次有效读数；在途连续对话保持粘性以护住提示词缓存，仅在干净对话边界按同一瀑布顺位上移。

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

未开启 `--elastic-slots` 时，排队等待 `Experimenter` 跑评测的 `Explorer` 分支会一直占住原有槽位。在启动或 `forersi resume` 时加上 `--elastic-slots`（或在聊天窗通知 Coordinator 开启），角色在前序分支被动等待下游评测或审查期间可按需扩展至最高 2 倍并发槽位，避免单条硬件实验队列卡住新方向编码。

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

点击 `[|| 暂停]` 或因触达预算、API 额度上限进入暂停时，系统只停止发起新的模型回合，不会触发 `cleanup_command` 强杀正在健康运行的后台压测；恢复运行后，`Experimenter` 会直接检查原进程与已落盘的 `artifacts/` 结果，避免多卡长实验因暂停或换号作废。显式执行 `forersi stop`、`forersi delete`、连按两次 `Ctrl+C` 或点击 `[■ 终止]` 时，则会立即终止本地与远端实验进程以释放加速卡。

当会话因触达活跃时长、美元（默认 `$80`）或 Token 预算上限而暂停时，运行 `forersi --session nightly-run` 打开面板点击顶部提示栏的一键追加恢复按钮（或按 `b` 在账号与预算面板输入新上限并恢复）；也可以运行 `forersi resume --session nightly-run` 搭配 `--pause-after-cost` 或在聊天窗让 Coordinator 上调预算。

如果希望在保持大预算探索的同时分段复盘，可在本地启动或 `forersi resume` 时传入 `--pause-after-cost USD`，或在按 `b` 打开的账号与预算面板里填写再花自动暂停金额（本地与 `--ssh` 远端会话均支持）。宿主按当前累计花费加上该金额记下一次性暂停水位（`rsi-default` 上按内外层合并花费计算），且该水位对场内所有角色完全不可见。花满后会触发无损暂停并保留全部在途对话、工作树、排队评测与检查点，同时自动清零本次水位；之后执行不带参数的 `forersi resume` 不会自动再装一段，而中途因配额耗尽触发 `--auto-resume-on-quota-reset` 自动续跑时会继续沿用未走完的原水位。

当 Antigravity、Codex、Claude Code 或 Pi 的已保存账号触发额度上限或短期 OAuth 授权到期时，ForeRSI 会仅将受影响席位平滑切换到会话并发池中下一个健康账号，全部启用账号不可用后再递补同角色的后备模型；若当前没有可用的后备账号或后备模型，整场会话会保留各成员原有的名称、对话历史与在途实验租约原地暂停，换号或额度重置后恢复运行时直接在原成员槽位上接着往下跑。自动续跑默认关闭；开启 `--auto-resume-on-quota-reset` 或面板开关后，系统会在重置时刻到达并经过一段随机抖动宽限期后自动恢复，同时在宿主进程遭遇意外强杀时从最新断点自动拉起，但不会误重启你手动暂停或用 `forersi stop` 停下的会话。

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

- 任务工作流接力：在任务约束与评测标准一致时，新团队可以直接沿用历史会话中已验证的最优节点作为新基线 `#0`，也可以将多条互补的 `mature` 分支作为只读快照导入并在其上拉出干净子分支继续推进，不会自动盲拷旧会话的单场运行画像与零散草稿（需要跨场保留可迁移经验时，运行 `sidecar-knowledge-distill` 提炼至持久知识包即可）。
- 工作流演进与独立复核：`rsi-default` 与各 `sidecar-*` 子工作流会直接读取参考会话的探索图、代码差异与原始日志，用于定位流程瓶颈、盲审节点或提炼持久知识。

需要把会话搬到算力更强的机器时，直接复制整个 `<output-dir>/<session>/` 目录并在新机器上按路径恢复：

```bash
forersi resume --session /data/runs/sglang-round1
```

如果目录内的评测脚本仍写着旧机器的数据集或权重路径，在 Coordinator 对话窗发一句话提示更新为新机器路径即可继续。

## 在运行中调控团队

会话启动后无需等整轮跑完，随时切到 Coordinator 对话窗用日常语言下达指令即可调整方向或资源：

- 调整探索方向：通知 Coordinator 停掉低收益分支、补充新的技术线索（空闲的 Explorer 会按序接手），或开关弹性并发槽位。
- 自适应团队配比：`#0` 基准测试落地及阶段切换时，Coordinator 会读取实时物理供需账单（探索与评测耗时比 `t_explore / t_eval`、硬件槽利用率、待测队列与空闲槽位比、探索空闲等待占比、零 Token 确定性评测契约状态及待盲审积压数），在你授权的总并发范围内自主平衡 `Explorer`、`Experimenter` 与 `Checker` 数量。待盲审积压超过 1 项时自动拉起多席 `Checker` 并行清队，审完即回零 Token 休眠；`Experimenter` 按主机规模、退回交互队列负载与并发基建剖析需求弹性配置（多机集群可保留多席并行，仅裁去超出物理单元数的零回合闲置席位）；评测长尾塞队时收缩过剩 `Explorer` 减少空等与重复碰撞；算力槽持续空置且探索偏慢时适度增补 `Explorer`。配比调整默认遵循至少一个完整探索或评测物理周期的滞回冷却防震荡，缩容一律优雅排空，等在途探索节点和硬件实验自然跑完再退席，不中断单节点上下文。
- 热更新预算与团队规模：在 `Work progress` 按 `b` 打开账号与预算面板，可在不中断在跑成员的前提下修改时长、Token 与美元上限、各后端分项限额、单次再花自动暂停水位、角色并发数与模型，任务级预算与角色也可直接在聊天窗让 Coordinator 修改。

### 异常巡检与知识子工作流

已启用的伴随子工作流（`sidecar-checker`、`sidecar-watchdog` 与 `sidecar-knowledge-live`）在任务发布时即以零 Token 预挂载到 `<session>/subworkflows/<sidecar>/`，在各自子目录下保存运行状态、对话轨迹与工作区，并将核验通过的九小节知识卡片写入外层 `<session>/knowledge/`。

- Watchdog 增量熔断与周期反思：内置 Watchdog 在运行平稳时保持零 Token 休眠，常规唤醒只核对代码差异、退出码、待测队列积压、算力空置下的长回合空转与碎读，以及各席位预期对比测量轨迹；方向健康时保持 `normal` 免打扰姿态，跑偏或空转时即时纠偏或以干净交接书重开。每满 `watchdog_reflection_interval` 周期（默认 5 轮，设为 0 关闭，可随时动态调整并同步至 `rsi-default` 托管内层），Watchdog 会对照头号瓶颈、单节点净进展幅度、波次迭代提速趋势、单节点费用效率、搜索树多样性与监督花费占比做一次全局战略反思。
- 实时知识提炼与主动拓荒：`sidecar-knowledge-live` 在未指定 `knowledge_curation_interval` 时，按任务时长、活跃 `Explorer` 槽位数与花费膨胀比例平滑缩放已结算节点批次步长（从 2 个节点过渡至 `max(6, explorer_slots)`），被证伪卡片随正常节流批次一并修订（仅当 Coordinator 或 Watchdog 显式请求立即刷新时才加急）。在 `#0`、`target_profile.md` 与 `reference_landmarks.json` 就绪后（长评测任务在 `#0` 工作区与运行手册或语料就绪时即可提前触发），它会按剩余周期触发一次受控首轮拓荒，后续定向补盲统一由 Coordinator 或 Watchdog 携带具体盲区通过 `knowledge_scout_focus` 显式派发，无外部基准的自包含任务或极短任务保持休眠。所有草稿都会留在私有暂存区，直到通过结构校验、精炼 `code_refs.md` 坐标索引上限（`<= 8 KiB`）、按需附带的 15 秒探针验证以及 `sidecar-checker` 整批或逐卡盲审（裁决即时原子落盘防恢复重审，含 1 轮返工机会，部分批复时自动剥离指向未发布卡片的跨卡链接）后，才会原子发布至 `<session>/knowledge/`、从 `runtime/knowledge/<pkg>/` 物理清理被覆盖旧卡并立即刷新 `explorations/frontier_brief.md`；每完成 3 轮整理或上下文达到压缩上限的 85% 时，它会在干净结算边界原地清空对话并从磁盘真源（`knowledge/index.md`、`processed_node_ids` 与最新增量卷宗）轻装接力，平时保住暖 KV 缓存，同时遇到瞬时故障时按封顶指数退避定时自愈，不会永久锁死（暂存与探针环境细节见 [sidecar-knowledge-live](../src/forersi/workflows/sidecar/knowledge/live/README.md)）。
- 外部独立运行：你也可以用 `sidecar-watchdog` 搭配 `--reference` 在外部体检任意会话，用 `sidecar-knowledge-distill` 从已完成会话提炼持久知识包，或运行 `sidecar-knowledge-survey` 交叉调研外部源码与论文构建领域知识包。

<details>
<summary>手动执行外部集群实验与解除资源清理受阻状态</summary>

如果评测必须在隔离集群上由人工手动运行，可在当前在跑实验结束后让 Coordinator 将 Experimenter 配额设为 0。候选节点进入排队中状态后，打开 `<output-dir>/<session>/explorations/<id>-<name>/record.md` 查看其代码目录与评测要求。跑完评测并确认测试进程退出后，在同目录写入结构化数据 `experiment_report.json`（可选补充不超过 1 MiB 的实验说明 `experiment_report.md`），随后在聊天窗通知 Coordinator 录入结果。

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
  "experiment_commands": ["python shared/run_bench.py --concurrency 16"],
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

左侧边栏列出所有成员窗格、运行控制按钮、账号与预算入口以及关联的子会话，右上角徽标实时对照预算上限显示累计花费与活跃运行时长。概览页在优化目标下方展示紧凑的实验主机与资源摘要，列出 CPU 核数与负载、内存、GPU、磁盘可用空间及当前占用的实验槽位（`--ssh` 远端会话直接透传远端服务器资源，详细的逐槽规格表保留在成本与用量页）。

在团队视图中，每个逻辑席位归并为一张在任卡片，标明当前接力棒次与累计交付或审查数，历史换班会话继续折叠保留在左侧边栏。探索池、实验池与审查池围绕在途流转的 `#ID` 自动就近水平对齐并以总线标注编号，附着的 Watchdog 与 Knowledge 席位同步展示巡检节律与成卡进度。正在推理的席位保持高亮，零 Token 等待实验或盲审结果的席位显示为等待态，会话暂停时仍在编制的待命席位以钢蓝灰 `‖` 保持清晰可读，已完结退出的席位以 `○` 淡化。左侧边栏成员行只保留图标、完整角色名与对齐状态词，不再在名字后贴裸数字；右侧团队卡片与成员窗格固定顶栏会在成员执行工具后以带单位的柔和灰字显示步数（如 `63 步`，0 步不显示），方便随时掌握推进节奏又不挤占侧栏空间。

多账号并发运行时，团队席位卡片、成本与用量页、概览探索行以及节点方案与实验数据页首归属栏同步展示各席位绑定的 `@账号` 标识（同前缀多邮箱自动保留可区分尾缀），并按本场在用的模型家族统计可用账号与重置时间。若某个席位在首轮尚未调用工具前撞上刚耗尽额度的账号，系统会直接原地换绑健康账号并以原席位名重发首轮请求，不留下零步退役空壳。点击任意休眠成员可从第 1 轮起折叠浏览完整对话与工具记录，点击运行中子会话或 `--ssh` 远端会话的 Coordinator 则直接接入其实时交互终端。

切入 `sidecar-*` 子工作流时，上方两页画布会随边车职责切换形态。知识边车在知识图谱页按专题分泳道排布卡片，绘制第 8 节跨卡关联连线并标出配套脚本；审查边车在审查裁决页展示节点盲审通过或未通过结论，独立盲审会话还可在下方直接打开盲审报告全文；巡检边车在巡检脉络页按真实轮次串联干预记录并标出周期性战略反思里程碑。切到团队页即可查看各边车从上游输入源、在任席位到下游核验或被监督目标会话的协作连接，点击目标会话卡片可进入只读视图浏览参考会话详情。

琥珀色与玫红标记只落在真正触发额度耗尽、需登录或运行报错的源头席位上，手动暂停整支团队时界面依然安静清爽。当代码异常、并发多分支故障、CLI 登录失效或 `--ssh` 断流导致暂停时，顶部提示栏保持一到两行紧凑排布，不挤占下方工作区。在任意终端窗格点击告警标题或 `[详情]`，或在 `Work progress` 按 `d`，即可打开完整折行的诊断弹窗，查看未截断原因与 `runtime/workflow.log` 尾部错误摘录，并支持一键复制或直跳报错成员窗格。

探索图每张节点卡片在顶框标注 `#ID`，并在状态行下方按分钟与小时列出已发生的探索、排队、实验和审查耗时。节点进入被动等待时直接写明等待对象：排队等实验、已测待结项、观察内层运行、待盲审、审查中、待结项确认、待配额或需登录。正在调研一手资料或拟定下一轮方向的席位，在登记正式 `#ID` 前会在前沿右侧显示为新节点暂定卡片并按分钟推进计时；双击任意活跃或暂定卡片，或选中后按 `Enter`，即可切到该席位的实时终端对话窗格。

卡片按 `#0` 的工况顺序对齐展示最多三项指标，每行优先列出相对最强已测父节点的净变化：全量 valid 评测提升为绿色、回退为玫红、持平为青色，快筛 reference 数据保持琥珀色并在回退时将涨跌幅标为玫红。父节点不是 `#0` 时，宽屏卡片右侧会附列相对 `#0` 的累计变化；选中卡片后，下方方案页与实验数据页共用同一套多工况对齐表格，并在页首汇总角色归属、花费与各阶段耗时。

在 `Work progress` 焦点下可直接使用的快捷键：

| 按键 | 作用 |
| --- | --- |
| `1` / `2` / `3` | 在顶部切换探索图、团队与进展曲线（工作流支持进展曲线且终端支持 Kitty 图形协议时显示曲线页） |
| `-`、`0`、`+` 或 `=` | 缩小、还原 100% 比例或放大上方图谱（也可点击分隔横线上的缩放按钮） |
| `h` / `l` 或 `[` / `]` | 左右平移探索图；按大写 `H` / `L` 以大步长快速平移 |
| `y` / `Y` | 在原始值、提升 % 与倍数 × 三种纵轴量纲之间循环切换（曲线图、里程碑条与概览实验对比表同步更新） |
| `x` / `X` | 在进展曲线页循环切换活跃时间、评测步数、美元花费、调用次数、Token 与实验算力横轴 |
| `o` / `c` / `m` / `k` | 在下方详情区切换概览、成本与用量、消息空间与知识（选中卡片时额外展示节点方案、实验数据、巡查报告或盲审报告页） |
| `b` 或 `a` | 打开账号与预算管理面板 |
| `d` | 当会话存在完整暂停或故障说明时，打开或关闭完整异常与暂停诊断弹窗 |
| `r` 或 `R` | 从断点恢复已暂停或意外中断的会话；当运行中且空闲的 Coordinator 达到多次压缩换新水位时，按 `R` 可在确认后原位无损换新对话窗口 |
| `Esc` 或 `Backspace` | 从子会话视图返回上一级父会话 |
| `Ctrl+B` 松开再按 `q` | 退回当前 Shell 并保持运行中的团队继续在后台工作 |

在进展曲线页中，默认的活跃时间视图会在得分曲线下方对齐展示各角色成员的活动泳道，同一席位轮换后仍在同一条泳道上连续绘制，直观呈现每位成员负责的节点区间、实验评测占用窗口、Watchdog 巡查与干预时刻以及离线暂停恢复边界。宽屏下曲线右上角对齐列出当前最优成绩、基线对比、外部参考线与有效点数，卡片底边附带可点击跳转节点实验页的里程碑跃升链。

按 `y` 或点击卡片顶栏的原始值、提升 % 与倍数 × 按钮，曲线纵轴刻度、基线与外部参考线、底部里程碑跃升链以及下方概览实验对比表会同步切到同一量纲。提升 % 与倍数 × 分别以 `#0` 基线作为 0% 和 1.00× 起点，无论原始指标是越大越好还是越小越好，向上都统一代表改善（正值越小越好的耗时或误差按基线除以当前值换算改善倍数；若某条指标的 `#0` 基线为 0 或负数，界面会自动置灰相对模式并保留原始值）。按 `x` 可将横轴切换为评测步数、美元花费、模型调用次数、Token 总量或实验算力耗时，点击右上角高清图按钮可在系统看图工具中打开当前纵轴量纲下的高清 PNG 图表。若当前终端不支持内联图形（如 macOS 自带 Terminal.app 或 iTerm2），可直接在概览页实验对比表标题栏切换纵轴量纲，再点击任意指标名打开对应 PNG 图表。实验对比表始终把 `#0` 放在第一位：节点少时横向排成列，节点多到横排放不下时改为按节点竖排成行、每个指标一列，并随终端尺寸变化自动重排。

### 实时 report.md 与进展图表

每当节点测出新数据或分支结项时，ForeRSI 都会自动更新 `<output-dir>/<session>/report.md` 与 `report_assets/` 目录：

- 任务概览与核心指标进展：汇总当前优化目标、最新巡查报告链接，以及各评测工况相对基线 `#0` 的最优成绩。
- 效率与成本明细：按角色、模型与探索节点统计活跃运行时长、实验算力耗时、热加载与常驻热复用相对冷启动的命中次数、启动加载与有效压测耗时占比、跨分支去重后的 Token 消耗、调用次数和预估美元花费。
- 探索节点、知识与实验对比：列出基线、活跃、领先、已晋升及近期尝试的关键节点（完整未裁剪历史保存在 `explorations/lineage.sqlite3`），连同已入库的知识文章、按工况分组的测量对比表，以及待确认资源清理提示。
- 里程碑与搜索轨迹图：在低优先级后台子进程中同时渲染动态 SVG 与高清 PNG 图表，不拖慢主工作流节奏；图表对比采纳主干里程碑与全量搜索轨迹，在按活跃时间展开的曲线下方同步绘出各成员工作区间与花费泳道，并在折叠块内附带按活跃时间和按评测步数排列的双横轴视图。
