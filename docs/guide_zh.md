<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 用户指南

[English](guide.md) | 简体中文

本指南按日常操作目标说明如何选用工作流、编写任务说明、登录与配置四个 CLI 后端、管理多账号额度与跨机迁移，以及在运行中调控团队和阅读 `Work progress` 与 `report.md`。

- 初次安装与示例试跑：见[快速开始](../README_zh.md#快速开始)
- 命令语法、参数默认值、退出码与目录结构：见 [CLI 参考](cli_zh.md)
- 内置工作流导航与 Python 工作流开发教程：见[自定义工作流](workflows_zh.md)

## 选择工作流

命令行省略 `--workflow` 时默认启动 `rsi-default`，它会自动拉起内层任务会话（默认 `task-default`，推理优化任务可选 `task-inference`），并配备外层 `Supervisor` 复盘原始轨迹，在流程自身造成瓶颈时在线修改工作流代码与提示词。如果只需要直接运行单层任务、不需要外层工作流演进，启动时显式传入 `--workflow task-default` 或 `--workflow task-inference` 即可。

| 目标 | 内置工作流 | 典型场景 |
| --- | --- | --- |
| 边解题边在线优化工作流（默认） | `rsi-default`（省略 `--workflow`） | 运行数小时以上的工程重构、科研或推理优化任务，由外层监督在线改进工作流 |
| 单层直接运行具体任务 | `task-default`、`task-inference` | 短周期试跑、预算紧凑或工作流已调优时，直接跑通代码、模型或推理优化 |
| 基于历史记录改进现有工作流包 | `rsi-default` 搭配 `--reference` | 复盘已有会话轨迹与代码，交付可独立复用的 `--workflow <dir>` 目录 |
| 维护 ForeRSI 本身 | `forersi-maintain` | 在隔离 Git 工作树中演进 ForeRSI 运行时、CLI、TUI、内置终端、工作流或文档 |
| 独立盲审、巡检或整理知识 | `sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge` | 盲审候选节点、诊断并修复运行中会话或整理知识库 |

单层直接运行代码重构、算法竞赛与基准调优任务时选用 `--workflow task-default`。目标围绕大模型推理延迟、并发吞吐或显存利用率展开时选用 `--workflow task-inference`，先摸底模型架构与集群拓扑再进入迭代。

启动单层推理优化工作流运行任务文件：

```bash
forersi --session vllm-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput_zh.md
```

命令会创建名为 `vllm-opt` 的会话，先建立模型与硬件画像再展开多分支优化，所有产物保存在 `outputs/vllm-opt/`。

基于历史会话改进现有工作流包，交付可独立复用的工作流目录：

```bash
forersi --session refine-task-flow \
  --workflow rsi-default \
  --reference vllm-opt \
  --task tasks/rsi-default/rsi-inference_zh.md
```

ForeRSI 会在真实内层任务运行中验证改版效果，并将通过盲审的候选工作流目录保存在 `outputs/refine-task-flow/workspaces/`。

## 编写任务说明

省略 `--task` 可直接在 Coordinator 对话窗输入需求。随手写三五句简短目标搭配默认 `$80` 单场预算就能直接开跑，Coordinator 会自动在 `shared/operator_intent.md` 中补全正向预期、早期 `screen` 快筛节点与常见假合规提醒。对于持续数小时的可复现长任务，可以把要解决谁的什么问题、满意线与冲刺上限、真正在乎与不在乎的取舍、带保护原因的硬边界、预算上限与评测命令写进 Markdown 文件并通过 `--task` 传入：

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
- Explorer：1 名 claude (claude-opus-4-6, medium)，1 名 codex (gpt-5.3-codex, medium)
- Experimenter：1 名，codex (gpt-5.3-codex, medium)
- Checker：1 名，pi (deepseek-chat, medium)
- Watchdog：1 名，codex (gpt-5.4-mini, low)

## 评测命令
评测结果写入节点对应的 ARTIFACTS_DIR 目录：

python eval.py --output-dir "$ARTIFACTS_DIR"
```

编写任务文件时把握好以下四点，能显著减少无效排队与返工：

- 用正向预期和渐进 `screen` 快筛代替矛盾禁令：鼓励先用十余秒小探针验明思路，再尽早将首个可运行切片交由 `Experimenter` 跑 `screen` 快筛看真实输出分布，对确需设立的硬边界一并写清保护原因。
- 控制并发规模并搭配跨家族盲审：通常安排 2 到 4 名 Explorer 并行探索正交方向，搭配 1 名 Experimenter 统一调度实验硬件，并让 Checker 使用与 Explorer 不同的模型家族在全新上下文把关。入口 Coordinator 的后端与模型由命令行的 `--harness` 与 `--model` 指定，其余角色写在团队分工小节。
- 区分停机条件与资源预算：只有代表最终达标的科学或工程指标才写进停止条件；时间、Token 和费用上限（默认 `$80`）写在预算里，后续追加预算时不会改动任务目标。
- 隔离评测产物：将预测文件、日志与临时构建目录统一写进 `$ARTIFACTS_DIR`，保持节点代码工作区干净。

正式开跑前，可先运行 `forersi check` 预检默认 `rsi-default` 及其联动的底层任务工作流，在交互式页面里翻看未折叠渲染提示词、状态图与只读真源码挂载 `READY` / `RISK` / `BLOCKED` 三支柱预检报告；加上 `--static-only` 可跑零开销静态核验，加上 `--workflow task-default` 则只校验或单层运行任务本身：

```bash
forersi check --task house-prices-cpu_zh
forersi --session house-prices --task house-prices-cpu_zh
```

## 配置 Agent 后端

ForeRSI 原生调度 Pi、OpenAI Codex、Claude Code 与 Google Antigravity 四个 CLI 后端。未在任务中按角色单独指定时，全队默认使用 `--harness` 选定的后端。

### 首次登录与无头环境凭据

在前景终端启动 `forersi` 时，尚未登录的后端会在终端内引导完成认证。在远程服务器或 `--detach` 后台模式下运行前，可提前准备好环境变量或配置目录：

| 后端参数 | 前景交互登录方式 | 无头环境常用凭据变量 | 配置目录覆盖变量 |
| --- | --- | --- | --- |
| `pi` | 内置供应商选择界面（支持 Google AI Ultra、ChatGPT Codex 等订阅 OAuth 与各家 API Key） | `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY`、`MOONSHOT_API_KEY`、`GEMINI_API_KEY`、`GOOGLE_API_KEY`、`XAI_API_KEY`、`MISTRAL_API_KEY`、`GROQ_API_KEY` | `PI_CODING_AGENT_DIR` |
| `codex` | 浏览器登录、设备码或 API Key | `OPENAI_API_KEY` 或先执行 `codex login --with-api-key` | `CODEX_HOME` |
| `claude` | Claude 订阅账号或 Console OAuth | `ANTHROPIC_API_KEY` 或 `CLAUDE_CODE_OAUTH_TOKEN` | `CLAUDE_CONFIG_DIR` |
| `agy` | Antigravity 登录或 Gemini Key | `GEMINI_API_KEY`，或设 `AGY_ADC_AUTH=true` 使用 `gcloud` ADC | 默认用户配置目录 |

在 `pi` 后端下，若订阅计划与按量 API 同时提供同名模型，建议写成 `google-ai-ultra/gemini-4-carbon` 或 `openai-codex/gpt-5.4` 这类带供应商前缀的标识。启动前核验凭据时会直接定位到对应订阅通道，避免多供应商同名模型产生歧义。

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

### 上下文自动压缩与自定义计费单价

团队成员默认在上下文达到 512,000 Token 时开始自动压缩早期对话（物理窗口不足 512K 的模型则在接近自身物理上限处触发压缩）。你可以在任务文件中说明，或在运行中向 Coordinator 发送消息调整自动压缩的 Token 阈值。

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

在本地运行中或可恢复的会话里，切到 `Work progress` 按 `b` 可打开账号与预算面板（已结束的根会话与 `--ssh` 远程镜像不查本机账号余量）：

- 目录隔离多账号：在 Codex、Claude Code 与 Pi 下点击新增账号按钮，会在独立配置目录中调用原生 CLI 登录，不会覆盖宿主机全局默认凭据。登录成功才启用新账号，中途按 `Ctrl+C` 取消不影响原账号；运行中的成员会在回合边界平滑切换并保留对话上下文。
- Antigravity 换号：桌面端使用操作系统钥匙串保存单实例登录态，点击换号按钮会原地运行 `agy acp --login`。
- 额度与 API 余额：面板展示 Codex、Claude Code 与 Antigravity 的滚动窗口剩余比例与重置时刻；当 Pi 启用标准 DeepSeek、OpenRouter 或 Moonshot 密钥时，同步展示可用余额。
- 本地缓存刷新：查询结果在本地缓存 5 分钟，关闭面板后不会在后台轮询；需要最新读数时点击面板内的刷新按钮。

### 暂停、恢复与后台托管

连接交互工作区时，左侧栏底部提供状态指示与快捷控制，顶部提示栏也会在触发预算上限、额度限流或登录过期时给出单步恢复按钮：

| 界面按钮或开关 | 作用 |
| --- | --- |
| `[|| 暂停]` / `[▶ 恢复运行]` | 安全暂停所有成员并保存断点，或从最新断点恢复执行 |
| `[■ 终止]` | 结束当前会话并整理最终报告 |
| `[后台运行]`（英文 `detach`） | 仅关闭当前终端查看窗口，让工作流留在后台继续运行 |
| `[+2h 并恢复]`、`[+$80 并恢复]`、`[+500M 并恢复]` | 遇到时长、美元或 Token 预算上限暂停时，一键追加额度并立即续跑 |
| `[去登录 / 换号]` | 登录态失效或单账号限流时，直接打开账号面板完成登录或切换备选账号 |
| `[○ 自动续跑]` | 开启后在服务商返回的确定性额度重置时刻到期后自动恢复，与命令行 `--auto-resume-on-quota-reset` 对应 |

当 Codex、Claude Code 或 Pi 的隔离账号触发额度上限或短期 OAuth 授权到期时，ForeRSI 会优先切换到同一后端仍有余量的备选账号，全部备选账号不可用后再递补同角色的后备模型。自动续跑默认关闭；开启 `--auto-resume-on-quota-reset` 或面板开关后，若宿主进程遭遇意外强杀也会从最新断点自动拉起，但不会误重启你手动暂停或用 `forersi stop` 停下的会话。

在本机桌面从不支持 Kitty 内联 PNG 图表的终端启动交互会话时，若系统装有 Ghostty、Kitty 或 WezTerm（Windows 下为 WezTerm），ForeRSI 会自动切到该图形终端以支持顺滑鼠标操作与内联图表；希望留在当前终端时，启动前设置 `FORERSI_HOST_TERMINAL=current`。

在无人值守环境下后台启动长任务：

```bash
forersi --session nightly-run --task path/to/task.md --detach
```

命令启动后会打印会话名和目录路径并立即返回 Shell，随时可查看状态或重新挂接界面：

```bash
forersi list
forersi --session nightly-run
```

### 延续历史会话与跨机迁移

你既可以用 `--reference` 让新会话站在历史探索成果上继续推进，也可以直接把整个会话目录拷到另一台机器续跑。

基于既有会话开启新一轮优化：

```bash
forersi --session sglang-round2 \
  --reference sglang-round1 outputs/other-run \
  --task tasks/inference/sglang-throughput_zh.md
```

传入 `--reference` 后，原会话目录始终以只读方式挂载，不会被新团队改动：

- 任务工作流接力：在任务约束与评测标准一致时，新团队可以直接沿用历史会话中已验证的最优节点作为新基线 `#0`，也可以把多条有价值的候选分支作为只读快照导入，在其上拉出干净的新子分支继续深挖，同时跨多个参考会话吸收 `shared/` 手册与 `knowledge_base/` 经验。
- 工作流演进与独立复核：`rsi-default` 与各 `sidecar-*` 子工作流会直接读取参考会话的探索图、代码差异与原始日志，用于定位流程瓶颈、盲审节点或提炼知识库。

需要把会话搬到算力更强的机器时，直接复制整个 `<output-dir>/<session>/` 目录并在新机器上按路径恢复：

```bash
forersi resume --session /data/runs/sglang-round1
```

如果目录内的评测脚本仍写着旧机器的数据集或权重路径，在 Coordinator 对话窗发一句话提示更新为新机器路径即可继续。

## 在运行中调控团队

会话启动后无需等整轮跑完，随时切到 Coordinator 对话窗用日常语言下达指令即可调整方向或资源：

- 调整探索方向：通知 Coordinator 停掉低收益分支、补充新的技术线索，或开关弹性并发槽位。
- 热更新预算与团队规模：在 `Work progress` 按 `b` 打开账号与预算面板，可在不中断在跑成员的前提下修改时长、Token 与美元上限、各后端分项限额、角色并发数与模型，也可直接在聊天窗让 Coordinator 修改。
- 异常巡检与按需子工作流：内置 Watchdog 在运行平稳时保持零 Token 休眠，仅在捕获物理进度异常时唤醒，核对代码差异与退出码、向健康槽位同步新事实、秒级打断跑偏回合并用干净交接书重开，以及修正无效测量记录；节点突破经验则在晋升时由 Checker 一并核验入库。你也可以随时用 `sidecar-watchdog` 搭配 `--reference` 在外部对任意会话做体检，或单独运行 `sidecar-knowledge` 整理知识库。

<details>
<summary>手动执行外部集群实验与解除资源清理受阻状态</summary>

如果评测必须在隔离集群上由人工手动运行，可在当前在跑实验结束后让 Coordinator 将 Experimenter 配额设为 0。候选节点进入排队待测状态后，打开 `<output-dir>/<session>/explorations/<id>-<name>/record.md` 查看其代码目录与评测要求。跑完评测并确认测试进程退出后，在同目录写入实验说明 `experiment_report.md`（不超过 1 MiB）与结构化数据 `experiment_report.json`，随后在聊天窗通知 Coordinator 录入结果。

`experiment_report.json` 中每条测量记录的 `status` 取值含义如下：

| `status` 取值 | 适用场景 |
| --- | --- |
| `"valid"` | 与 `#0` 基线同等工作量且零报错完成的正式评测 |
| `"reference"` | 缩小样本或单算子级别的快速筛查数据 |
| `"failed"` | 评测崩溃、超时或请求被截断（此时 `value` 填 `null`） |
| 空数组 `[]` | 仅做定性编译或功能核验、无数值指标时将 `measurements` 设为空数组 |

若某次实验中断时上报了 `resources_released: false`，系统会保留硬件占用标记并将节点标为待确认资源清理，防止后续实验撞上残留进程。登录机器确认进程、显卡与端口均已释放后，在聊天窗告知 Coordinator 已清理完毕即可放行排队实验，已有合格数据无需重跑。

`experiment_report.json` 示例：

```json
{
  "exploration_id": "1",
  "experiment_summary": "C16 吞吐较 #0 提升 +14.2%",
  "resources_released": true,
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

左侧边栏列出所有角色对话窗格、运行状态按钮、账号与预算入口，以及内嵌或关联的子会话列表。点击任意条目即可切换窗格；选中运行中的子会话或 `--ssh` 远端会话的 Coordinator 时，会按需直连其原生交互终端。

在 `Work progress` 焦点下可直接使用的快捷键：

| 按键 | 作用 |
| --- | --- |
| `1` / `2` / `3` | 在顶部切换探索图、Agent 团队与进展曲线（支持 Kitty 图形协议的终端常驻显示曲线页） |
| `-`、`0`、`+` 或 `=` | 缩小、还原 100% 比例或放大上方图谱（也可点击分隔横线上的缩放按钮） |
| `h` / `l` 或 `[` / `]` | 左右平移探索图；按大写 `H` / `L` 以大步长快速平移 |
| `o` / `c` / `m` / `k` | 在下方详情区切换概览、成本与用量、消息空间与任务知识库（选中节点卡片时额外展示方案、实验或巡查报告页） |
| `b` | 打开账号与预算管理面板 |
| `r` 或 `R` | 从断点恢复已暂停或意外中断的会话；当运行中且空闲的 Coordinator 达到多次压缩换新水位时，按 `R` 可在确认后原位无损换新对话窗口 |
| `Esc` 或 `Backspace` | 从子会话视图返回上一级父会话 |
| `Ctrl+B` 松开再按 `q` | 退回当前 Shell 并保持运行中的团队继续在后台工作 |

在进展曲线页中，默认的活跃时间视图会在得分曲线正下方对齐展示各角色成员的活动泳道，直观呈现每位成员负责的节点区间、实验评测占用窗口、已配置但未运行的角色、Watchdog 定期巡查与干预节点、离线暂停恢复边界，以及双层演进会话中的外层监督与内层任务联动轨迹。你也可以将横轴切换为评测步数、美元花费、模型调用次数、Token 总量或实验算力耗时，点击右上角高清图按钮即可用系统看图工具打开高清 PNG 图表。若当前终端不支持内联图形（如 macOS 自带 Terminal.app 或 iTerm2），点击概览页实验对比表的任意指标列标题即可直接打开对应 PNG 图表。

### 实时 report.md 与进展图表

每当节点测出新数据或分支结项时，ForeRSI 都会自动更新 `<output-dir>/<session>/report.md` 与 `report_assets/` 目录：

- 任务概览与核心指标进展：汇总当前优化目标、最新巡查报告链接，以及各评测工况相对基线 `#0` 的最优成绩。
- 效率与成本明细：按角色、模型与探索节点统计活跃运行时长、实验算力耗时、跨分支去重后的 Token 消耗、调用次数和预估美元花费。
- 探索节点、知识库与实验对比：列出基线、活跃、领先、已晋升及近期尝试的关键节点（完整未裁剪历史保存在 `explorations/lineage.sqlite3`），连同已入库的知识条目、按工况分组的测量对比表，以及待确认资源清理提示。
- 里程碑与搜索轨迹图：同时生成动态 SVG 与高清 PNG 图表，对比采纳主干里程碑与全量搜索轨迹，在按活跃时间展开的曲线下方同步绘出各成员工作区间与花费泳道，并在折叠块内附带按活跃时间和按评测步数排列的双横轴视图。
