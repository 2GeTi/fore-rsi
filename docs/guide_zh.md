# ForeRSI 用户指南

[English](guide.md) | 简体中文

本指南介绍如何编写任务说明、配置各类 Agent 后端、通过 Coordinator 实时调控运行中的团队，以及通过 `Work progress` 和 `report.md` 查看进展与实验数据。安装与首次运行见[快速开始](../README_zh.md#快速开始)；完整命令语法、退出码与目录结构见 [CLI 参考](cli_zh.md)。

## 编写任务说明

你可以在启动后直接在 Coordinator 对话窗格中描述任务，也可以通过 `--task FILE` 传入 Markdown 任务文件。明确给出优化目标、固定约束与可复现的评测命令，能让团队直接建立根基线 `#0` 并开展可对比的迭代。

| 要素 | 建议写明的内容 |
| --- | --- |
| 目标与指标 | 目标系统或模型、量化指标、优化方向（越大越好或越小越好）以及目标评测工况 |
| 固定约束 | 所有候选方案必须保持不变的前提，例如模型权重、数值精度、接口兼容性或部署资源上限 |
| 实验资源 | 可用硬件或集群总容量、可独立分配的设备槽位或并发名额（permits），以及作业清理核验要求 |
| 评测方式 | 建立基线 `#0` 和完整候选验收所用的参考命令、数据集、随机种子、预热设置及质量检查方法，以及可选的快速探索验证方式（如独立脚本或单工况切片；Experimenter 会在启动初期将宿主机共享原生环境、只读资产与持久化缓存准备一次并在各分支间直接复用） |
| 团队与排期 | 独立伸缩的各角色池配额（`Explorer`、`Checker`、`Experimenter` 以及默认每 1 小时巡检一次的 `Watchdog`，可按需调整或关闭）、可选的角色后端（`harness`）、模型、推理强度与单成员并发子代理上限（`max_subagents`，默认每成员 `5` 个）、巡检间隔、时间/Token/美元金额预算或全任务停止条件 |

### 最小可用任务模板

将以下内容保存为 `task.md`，按你的项目修改命令与资源范围后，执行 `forersi --session my-task --task task.md` 即可启动团队：

````markdown
# 优化服务吞吐与请求延迟

## 目标与约束

- 目标对象：当前仓库中的服务端实现，保持现有接口返回格式与单元测试全部通过。
- 优化指标：在请求并发 16 下提高吞吐量（req/s，越高越好），降低 P95 延迟（ms，越低越好）。
- 固定约束：不修改外部协议格式，不关闭请求参数校验。
- 时间预算：总计 4 小时。

## Agent 团队

2 个 Explorer、1 个 Checker、1 个 Experimenter，并配置 1 个 Watchdog 每 20 分钟巡检一次进展。

## 实验资源

- 在本机使用 18000-18010 端口范围运行压测，同一时间只运行一个候选服务实例。
- 每次实验结束前停止候选服务进程，并确认端口已释放。

## 基线与评测命令

为每个候选方案准备独立的 Git worktree，先测量未修改基线 `#0` 再评估改动：

```bash
pytest -q
python benchmarks/run_load.py --concurrency 16 --requests 200 --seed 0
```
````

面向 SGLang 大模型推理优化的完整任务文件见[示例任务](../tasks/README_zh.md)。

## 选择 Agent 后端

启动新会话时通过 `--harness` 选择默认原生 Agent CLI（供入口 Coordinator 以及未单独指定后端的角色使用），并可按需指定入口 Agent 的模型与推理强度：

```bash
forersi --session my-task --harness claude --model sonnet --effort high
```

同一个会话内的不同角色——甚至同一角色下的不同并发配额——也可以在任务文件或 Coordinator 对话中各自指定不同的后端（`pi`、`codex`、`claude` 或 `agy`）协同运行。创建新会话前，ForeRSI 会检查启动后端 CLI 是否已安装，缺失时自动运行官方用户级安装脚本，并在当前终端引导完成原生登录；当任务声明为团队角色分配了其他后端时，ForeRSI 也会在采纳修订前自动准备对应 CLI 并校验凭据。进入会话后，ForeRSI 会在全部后端禁用交互式问卷提问与计划审批弹窗，确保工作流自动推进不被阻塞。

| `--harness` | 原生 CLI | 支持的认证方式 | 说明 |
| --- | --- | --- | --- |
| `pi`（默认） | Pi (`pi`) | 通过 `pi auth login` 登录提供商订阅或配置 API Key | 读取 `PI_CODING_AGENT_DIR` 或 `~/.pi/agent`，不改动个人默认配置 |
| `codex` | OpenAI Codex (`codex`) | ChatGPT 浏览器登录、设备码登录、OpenAI API Key 或自定义 `model_provider` | 复用已有 Codex 配置，项目 hook 变更时弹出原生审核提示 |
| `claude` | Claude Code (`claude`) | Claude 订阅（`--claudeai`）、Anthropic Console（`--console`）或云厂商配置 | 支持通过 `FORERSI_CLAUDE_EXECUTABLE` 指定封装启动脚本 |
| `agy` | Google Antigravity (`agy`) | Google / Gemini Enterprise 账号登录、`GEMINI_API_KEY` 或 ADC（`AGY_ADC_AUTH=true`） | 兼容 `antigravity` 别名；首次目录信任确认直接在入口 Coordinator 窗格内完成 |

### 各后端使用说明

- Pi（`--harness pi`）：未检测到可用模型凭据，或 `--model` 指定的提供商尚未配置认证时，ForeRSI 会在启动前打开 Pi 提供商选择界面并调用 `pi auth login` 完成配置。
- Codex（`--harness codex`）：各成员沿用你现有的 Codex 配置与 hook 授权记录；遇到新增或变更的项目 hook 时，在原生界面确认即可。若自定义 `model_provider` 声明了必需的环境变量（`env_key`）但当前环境未设置，ForeRSI 会在启动前直接提示缺失的变量名。
- Claude Code（`--harness claude`）：默认启动 `claude`；若使用会将参数转发给 Claude Code 的封装命令，可将 `FORERSI_CLAUDE_EXECUTABLE` 设为该命令在 `PATH` 中的名称或绝对路径。工作流消息会直接注入成员会话，不占用底部输入框。如果在某个 Claude Code 窗格中按 `Esc` 手动中断了回合，Claude Code 会暂停接收插件派工；在该窗格手动发送一条消息后即可恢复自动派工。
- Antigravity（`--harness agy`）：默认复用已登录的 Google 或 Gemini Enterprise 账号，未登录时运行 `agy acp --login` 引导登录；也可直接设置 `GEMINI_API_KEY`，或开启 `AGY_ADC_AUTH=true` 使用 [Google Cloud 应用默认凭据](https://antigravity.google/docs/install/#application-default-credentials-adc)（未配置时会引导执行 `gcloud auth application-default login`）。首次在目录中运行的信任确认直接在聚焦的入口 Coordinator 窗格内完成；未聚焦后台回合以无头模式执行，点击聚焦成员窗格时运行原生 `agy` 交互式界面并保留你配置的状态栏。

### 上下文窗口与自动压缩

ForeRSI 默认按 500K token 上下文窗口配置各成员（支持在任务中通过 `agent_team.context_window_tokens` 按需指定），并在使用率达到有效窗口 80%（`agent_team.auto_compact_percent`）时自动将较早历史压缩为摘要：

- Pi 按工作流会话解析各模型的物理上限（含 OpenAI API 与 ChatGPT Codex 的长上下文上限），在默认 500K 目标内配置窗口并按 80% 阈值自动压缩，不修改个人配置文件；若你在 `models.json` 中显式定义模型或覆盖窗口大小，以显式配置为准。
- Codex 从 `model_catalog_json`、`models_cache.json` 或已知模型上限自动解析各模型支持的最大窗口（默认上限 500K），并在未手动覆盖窗口或压缩配置时设置 80% 回合后自动压缩阈值。
- Claude Code 在目标窗口超过 200K 且当前账号或提供商具备权限时自动选用 `[1m]` 变体，通过 `--autocompact` 将自动压缩窗口限制在目标窗口（默认 500K）与模型自身上限的较小值，为非 Claude 网关模型按实际限制注入 `CLAUDE_CODE_MAX_CONTEXT_TOKENS`，并在未预先配置时注入 `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=80`。
- Antigravity 使用各模型原生的最大上下文窗口，并在未预先设置时将 `AGY_CLI_AUTO_COMPACT_OVERRIDE` 设为目标窗口预算的 80%（默认 500K 窗口对应 400K token）。

## 在运行中调整任务

任务运行期间，随时在 ForeRSI 终端侧栏切换到 Coordinator 窗格并用自然语言发送指令。每次修订通过后都会在会话目录下生成新的 `runtime/task/revision_<N>.json`，同时完整保留历史版本。

### 修改任务要求与约束

当优化指标、允许改动的范围或评测口径变化时，直接在对话中告知 Coordinator。需求变更会立即引导（steer）正在执行的成员回合；Experimenter 不会重跑已发出的测试，仅在资源授权或配额上限变动波及当前作业时停止受影响任务并汇报清理状态。

### 调整团队规模、混搭后端与模型，或配置 Watchdog 巡检频率

你可以随时让 Coordinator 增减各角色并发数、为不同角色（或同一角色的不同槽位）指定后端（`pi`、`codex`、`claude`、`agy`）、模型、推理强度及单成员并发子代理上限（`max_subagents`，默认 `5`，设为 `0` 可禁用子代理），或启用及调整 Watchdog 巡检周期。系统不再把模型机械划分为二元档位，而是由 `Coordinator` 结合任务复杂度、本机可用后端、延迟/成本权衡与跨厂商交叉审查需求，自主决定每个角色的具体 `(harness, model, effort, quota, max_subagents)` 组合（将主导 `Explorer` 模型排在首位以负责 `#0` 与 `target_profile.md`，并可在 `Explorer`、`Checker`、`Experimenter` 内自由混搭不同模型与推理强度）；运行过程中，`Watchdog` 也会对照各模型实测产出率（`explorer_model_yield` 与 `usage_summary.by_model`）通过 `role_allocations` 或 `role_quotas` 动态调配各模型配额与推理强度。全部四个后端（`pi`、`codex`、`claude` 与 `agy`）的未聚焦后台回合均以零 PTY 无头模式执行，在侧栏点击聚焦时原地切换为交互式 CLI。在 `max_subagents` 上限内，每个 Agent 可按子任务难度动态匹配子代理的模型与推理强度（日志筛查与广度检索选用轻量低延迟模型，独立深度推导或跨厂商代码审计选用深度推理模型），也可在需要跨后端调用、精确指定 `model` 与 `effort`、或所处 CLI 不自带子代理工具时调用带 `timeout_seconds` 超时保护的 `delegate_subagent`（支持 `agy`、`codex`、`claude`、`pi`）。例如：

> 配置 3 个 Explorer 使用 claude 的 opus（每个最多 3 个子代理）、3 个 Explorer 使用 codex 的 gpt-5.4（均为 high 推理强度），2 个 Checker（1 个 claude opus、1 个 codex gpt-5.4），2 个 Experimenter 使用 pi 共用 4 张 GPU，并让 Watchdog 每 20 分钟巡检一次进展。

当 Experimenter 人数或实验资源池发生变更时，ForeRSI 会先暂停新实验派发，等待正在运行的测试收尾后刷新共享资源池并调整团队规模，随后恢复执行队列中的实验。

### 暂停启动新实验

如果希望让在途测试自然跑完但暂时不启动新实验，可以告诉 Coordinator：

> 把 Experimenter 配额设为 0，暂停启动新实验。

当前正在执行的实验完成后会正常释放资源，新获批的候选方案将留在队列中等待，直到你将 Experimenter 配额恢复为正整数。

### 指定特定探索方向

探索池默认自主选择下一轮方向；如果你想验证某个具体假设，可以直接向 Coordinator 提出：

> 新增一条独立探索分支，测试开启 CUDA Graph 并将 chunked prefill 设为 4096 的效果。

Coordinator 会将该方向加入待探索队列，交给 `explorers` 探索池中下一名空闲的 Explorer 推进，不会改变既有的团队并发配额。

### 设置或修改时间、Token、金额预算与停止条件

你可以通过总时长、累计 Token 总量、估算美元金额、可核验的指标条件或它们的任意组合来控制整个任务的结束时机（任一上限先达到即平稳收尾停机）：

- 时间预算（`time_budget`）：例如告诉 Coordinator「总时间预算设为 6 小时」。系统从首个任务版本获批起累计活跃运行时间，会话停止离线期间不消耗预算。
- Token 预算（`token_budget`）：例如告诉 Coordinator「总模型用量上限设为 5000 万 Token」。系统按全角色去重后的累计输入加输出 Token 封顶，适用于包月订阅计划、内网自建端点或未配置单价的模型。
- 金额预算（`cost_budget`）：例如告诉 Coordinator「模型总开销控制在 $50 以内」。系统按未缓存输入、提示词缓存读写、输出及长上下文分段阶梯价实时计算累计美元成本；启用金额预算时，所有活跃角色的模型均需具备美元单价（内置或通过 `pricing.toml` 配置），否则 `submit_task` 会直接提示补充单价或改用 `token_budget`。
- 动态调整与续跑：修订任务不会清零已消耗的时长、Token 或金额。运行中可随时上调、下调（高于当前已消耗量）或取消（设为 `null`）任一预算；预算耗尽停机后，执行 `forersi resume` 并在 Coordinator 中调高预算即可从已有检查点继续推进。
- 基于证据的停止条件（`stop_conditions`）：例如告诉 Coordinator「当某个候选方案在通过 GSM8K 质量检查的前提下，将 C16 输出吞吐相对基线 #0 提升 15% 时结束整个任务」。整项任务的停止条件须由 Checker 核对实测证据确认后，才会停止所有探索分支。

### 暂停、终止与网络及额度异常恢复

运行过程中可随时通过 Coordinator 对话或终端停止会话，系统也会对网络波动与模型额度耗尽做自动保护：

- 通过 Coordinator 暂停或终结任务：在对话中告诉 Coordinator「先暂停工作流」，系统会停下当前执行并完整保留在途探索与断点以便后续恢复；告诉 Coordinator「结束并终止整个任务」，系统会归档未完成分支并生成最终 `report.md`。
- 网络中断与配额自动递补：遇到瞬时网络抖动、流连接断开或短时限流（`429`）时，Agent 会自动按指数退避等待并重连原有本地对话，不丢失在途上下文。若某个角色配置了多个 `(harness, model)` 槽位（或声明了 `quota: 0` 的后备递补模型），当其中某一模型触发订阅上限或余额耗尽（`402` / 配额上限）时，ForeRSI 会自动将该模型的槽位递补至其余可用模型并原地接续在途分支与后台实验，保持工作 Agent 数量不降级；仅当必选角色的所有配置模型均耗尽或长时间断网时，系统才会暂停计时、落盘全部在途分支断点，并在 `Work progress` 顶栏与 `report.md` 记录原因后平稳进入 `stopped` 状态，待额度恢复或通过 `forersi resume --model <新模型>`（或让 Coordinator 调整角色模型）后即可原地续跑。

### 参考历史会话开启新实验

如果上一轮会话已经迭代了很多分支，你希望干干净净新开一组实验而不是原地 `resume`，可以通过 `--reference` 传入一个或多个历史会话名：

```bash
forersi --session sglang-round2 \
  --workflow inference \
  --reference sglang-round1 sglang-exp-alt \
  --task tasks/task-workflows/inference-optimization/sglang-throughput_zh.md
```

ForeRSI 会把每个被引用会话的 `report.md`、`explorations/`、`workspaces/`、`knowledge_base/` 与 `shared/` 目录以只读方式暴露给新团队，同时完全不改动原会话。开局阶段，`explorers` 池的首名 `Explorer` 与 `checkers` 池的 `Checker` 会核对历史会话与当前任务的约束及评测协议是否一致：若完全兼容，可直接将前序会话中最强的已验证节点立为新会话的已结项 `mature` `#0`（即便原目录已回收也可从归档 `workspace.patch` 自动还原提交，免去重跑基线），并一并迁入互补 `mature` 前沿节点、直接复用 `shared/` 下的目标画像与实验手册及按需导入 `knowledge_base/` 条目；若约束或评测口径已变，则新建 `#0` 基线，同时保留原会话全部资料供团队只读查阅、移植代码与复用经验。

### 监督、改进并直接复用工作流目录

通过内置的 `--workflow rsi-default` 第二层 RSI 工作流（采用 `Coordinator`、`Designer`、`Supervisor` 三角色分工，不设任务层的 `Explorer`、`Experimenter` 与独立 `Checker` 池），既可以在尚无起始工作流时从零设计首版 `v1` 工作流，也可以伴随在跑或 `--reference` 第一层会话持续改进已有 `#0` 工作流：`Designer` 先设计角色协作流程与模块边界，在独立候选目录（`workspaces/<id>-<name>/`）中编写重构、执行 `<5s` `forersi.preflight_workflow_directory` 检查与历史节点回放，并在每次提交时自动将旧版代码归档至 `explorations/<id>-<name>/archive/rev-<k>/`；`Supervisor` 负责候选审查（`review_workflow_candidate`），并通过原生 Bash 与运行时控制文件直接管理内层会话：

```bash
# 启动第二层 RSI 工作流监督与改进会话
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-workflows/rsi-inference_zh.md

# 将产出的任意 mature 候选工作流目录直接用于新任务
forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/task-workflows/inference-optimization/sglang-throughput_zh.md
```

- 目录即工作流、开箱即用：任意包含 `workflow.py`（及可选 `agents/`、`subflows/`、同级 `.py` 模块、`prompts/` 覆盖模板与 `knowledge_base/` 条目）的目录均可通过 `--workflow <dir>` 直接加载，无需额外包装清单，也可直接作为下一轮 RSI 工作流的 `#0` 代码空间。
- 全生命周期切换与自动归档：通过预检与 `Supervisor` 审查的候选工作流可写入 `runtime/.workflow-switch` 在线热切换（自动将旧版内层工作流归档至 `runtime/workflow_archive/`，在途节点按启动版本收尾，未捕获异常毫秒级自动回退），通过 `forersi resume --detach --workflow <dir>` 在保留已有探索谱系与热缓存的前提下重载完整工作流类，或通过 `forersi run --detach --session <new> --reference <old> --workflow <dir>` 直接基于前序最强节点重开干净会话。

### 由外部操作员手动执行实验

如果基准测试需要在外部受控环境中由人工执行，可让 Coordinator 在团队配置中省略 `Experimenter` 角色（若当前已有 Experimenter 正在运行或排队，需先等队内实验收尾后再切换）。

当候选方案通过审核进入 `queued_for_experiment` 状态时，其 `record.md` 会写明候选工作目录（`Working directory`）、实验需求说明以及外部报告文件路径（`<output-dir>/<session>/explorations/<id>-<name>/experiment_report.json`）。

1. 按记录中的需求完成评测，停止测试服务并确认硬件资源已释放。
2. 将详细实验说明直接写入同目录下的 `experiment_report.md`，并将结构化指标写入 `experiment_report.json`（`resources_released` 设为 `true`）：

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

3. 在对话中通知 Coordinator（例如「探索项 #1 的实验报告已写好，请转交结果」），Coordinator 校验通过后会将报告发回对应的 Explorer 继续分析。完整对齐任务约束与基线 `#0` 的正式评测填 `"status": "valid"`，局部或探索性筛查填 `"status": "reference"`（定性检查可填 `"measurements": []`），执行失败填 `"status": "failed"` 且 `"value": null`。

## 查看进展与实验结果

### 浏览终端与工作进展页

在 ForeRSI 侧栏顶部点击 `工作进展`（`Work progress`），在 Shell 中执行 `forersi --session NAME` 重新打开已有会话，或执行 `forersi resume --session NAME` 直接从断点恢复运行。ForeRSI 将会话内的所有窗格统一管理：可通过侧栏或导航快捷键在工作进展与各成员窗格之间切换（按 `全局`、`巡检池`、`探索池`、`审查池` 与 `实验池` 分组，后台与待命窗格均在首次选中查看时按需激活交互 CLI 以减轻大规模并发与历史浏览时的本机负载）；点击左下角侧栏底部的 `EN/中文` 可随时切换整个终端与进展页的中英文界面，点击底栏中间的 `后台运行`（或按 `Ctrl+B` 松开再按 `q`）可退回终端并让处于 `running` 状态的团队继续在后台运行（若仅浏览未恢复运行的待命或归档会话则会自动关闭空闲后台服务），在活跃或待命工作区连按两次 `Ctrl+C`（离线归档视图按一次 `Ctrl+C`）则停止整个会话。左侧边栏底部上方集中显示当前工作流状态标识（`● 运行中`、`⏸ 已暂停`、`■ 已停止`、`✓ 已完成` 或 `✕ 运行失败`）以及 `⏸ 暂停`、`▶ 恢复运行` 与 `■ 终止` 操作按钮。

`工作进展` 界面由上下两部分组成：

- 顶栏状态、过滤与成本摘要：左侧展示活跃 `探索池` 配额（如 `3/4`，配额为 `0` 时显示 `已暂停`）、实验受阻提示，以及可点击切换显隐的状态圆点（`● 探索中`、`● 实验中`、`○ 未采纳`）；右侧常驻成本与用量徽标（如 `$1.52 · 567K Token (55% 缓存)`，设置预算时同步显示 `/ $上限` 或 `/ 上限`），点击可直接打开 `成本与用量`。
- 上方双图区域（`探索图` 与 `Agent 团队`）：
  - `探索图` 按代数从左向右排列根基线 `#0` 与派生节点，通过跨层虚线桥（`┄ #ID ┄`）、多父汇流器（`├►`）与选中父子链路高亮呈现继承与合入关系，并在下方展示 `巡查报告 #1` ──► `巡查报告 #2` 横向链。可通过分隔栏上的 `−` / `+` 在 50% 至 150% 间缩放（点击百分比恢复 100%，或在图聚焦时按 `-`、`+`/`=`、`0`），并支持触控板/滚轮二维滚动与按住拖拽平移画布。
  - `Agent 团队` 按 `全局与巡检`（含 `coordinator`、`watchdogs` 巡检池以及共享 `审查池` 中的 `checker`）、`探索池`（各 `explorer-k` 卡片、待结项节点与待启动探索者槽位）与 `实验池`（`experimenter`、已租用单元及在跑 `#ID` 连线）三栏实时展示执行状态与在跑子代理计数（`子代理 K/M`），并在 `#0` 注册前的初始化阶段默认打开。
  - 支持鼠标点击或方向键切换选中卡片，点击分隔栏箭头收起或展开下半区，拖动分隔条调整上下高度。
- 下方详情标签页：
  - 左侧常驻会话级标签：`概览`（任务目标、不折叠展示全部分支且按状态与父链进退着色的工况对比表与探索列表）、`成本与用量`（总成本与缓存命中率、预算进度、按角色/模型/节点拆分及可展开成员明细）、`消息空间`（按目录分组展开 `<session>/shared/` 下的共享文档与脚本）与 `任务知识库`（原地展开 `<session>/knowledge_base/` 下沉淀的条目）。
  - 选中探索节点后右侧显示 `节点方案` 与 `实验数据`（含归属角色池、实验成员、父节点、耗时、单节点成本，以及可折叠的执行命令、实验需求、工程记录与父节点对照）；选中巡查卡片则打开 `巡查报告`。在下半区任意详情页拖拽框选文字即可直接复制到系统剪贴板。

### 处理受阻项与资源清理确认

当节点显示 `Blocked`（`受阻`）标记时，说明存在需要人工核实或 Coordinator 介入处理的阻塞：

- 实验资源清理未确认：若实验因中断等原因未能确认资源释放（`resources_released: false`），ForeRSI 会保留该项占用，防止其他成员误用残留进程或未释放的 GPU 租约。请检查宿主机或集群，确认相关作业已退出、设备已释放；若任务仍在运行，将核实情况告知 Coordinator，由其调用清理确认工具即可放行原有实验报告，无需重跑测试。
- 共享资源容量不足：若排队实验所需的单元被未确认清理的旧实验锁住，或任务配置的 `experiment_resources.units` 总数少于多卡评测需求，请先完成清理确认，或让 Coordinator 更新任务中的 `experiment_resources` 配置。

### 阅读任务报告与趋势图

内置 `default` 工作流会在 `<output-dir>/<session>/report.md` 实时生成汇总报告，并在 `<output-dir>/<session>/report_assets/` 下输出配套趋势图表：

- 任务概览、核心指标进展、效率成本与知识沉淀：汇总任务目标、终止原因（任务停止或完成时）、最新独立巡查报告链接、并排展示初始基线 `#0` / 当前最强节点（含后续连续未刷新节点数）/ 预期目标的 `核心指标进展` 表、累计活跃运行时长、实验墙钟耗时与设备单元时长、去重后的模型 Token 用量（未缓存输入、缓存读取、缓存写入、输出及缓存命中率）与按角色/模型/节点拆分的估算美元成本及单节点耗时、提前停止分支说明、清理未确认实验链接、包含各节点耗时的 `Explorations` 总表（直接链接至各节点的 `progress.md` 与 `record.md`），以及汇总 `<session>/knowledge_base/` 下主要由 Watchdog 沉淀整编的领域知识与元知识条目的 `知识库沉淀` 索引。
- 根基线 `#0` 与收益百分比：`实测对比`（`Measurements`）按评测工况（`condition`）分组渲染对比表（每表最多 6 个指标列），将实测值与较 `#0` 的涨跌百分比合并在同一单元格（如 `1250 (+25%)`），仅列出 `#0` 与在该工况下有测量记录的分支（探索阶段产生的局部筛查保留在节点自身的 `progress.md`、`record.md` 与 `experiment_report.stage-<k>-<seconds>s.json` 中）。收益率仅在相同工况、指标、单位与优化方向下将 `valid` 实测结果与根基线 `#0` 对比；正百分比始终代表指标改善（`↑` 越高越好，`↓` 越低越好）。
- 采纳里程碑图与搜索历史图（同时支持 `时间` 与 `步数` 横轴）：每个评测指标小节均内嵌 `Adopted milestones`（按实测突破达成顺序排列，在节点卡片上标注单节点耗时并在步序刻度附上达成时刻）与 `Search history`（默认以会话累计活跃耗时为横轴绘制有效评测、阶段筛查、`advance_experiment` 多阶段演进与失败实验轨迹，并附可展开的折叠视图切换为按活跃时间的里程碑图与按评测完成步数的搜索历史图）。

### 模型价格表与自定义单价配置

ForeRSI 自动统计 `pi`、`codex`、`claude` 与 `agy` 四个后端的当前及归档会话记录（含原生子代理与 `delegate_subagent` 调用），并结合内置主流模型公开单价（含长上下文分段阶梯价）与本地 Pi 模型目录计算等价 API 美元成本。当任务使用无公开单价的内部模型或自建网关模型时，系统仍会精确统计各类 Token 数量并标注未定价模型名称。

如需为内部模型、网关别名或协议折扣价配置每百万 Token 美元单价，可在 `~/.config/forersi/pricing.toml`（设置了 `$XDG_CONFIG_HOME` 时位于 `$XDG_CONFIG_HOME/forersi/pricing.toml`，Windows 下位于 `%APPDATA%\forersi\pricing.toml`）中添加配置：

```toml
[models."internal-coder-70b"]
input = 2.0
output = 10.0
cache_read = 0.2
cache_write = 0.0
```
