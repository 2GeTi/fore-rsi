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
| 评测命令 | 建立基线 `#0` 和评估候选方案所用的完整命令、数据集、随机种子、预热请求数及质量检查方法 |
| 团队与排期 | 各角色配额（`Explorer`、`Checker`、`Experimenter` 及可选 `Watchdog`）、可选的角色模型与推理强度、巡查间隔、总时间预算或全任务停止条件 |

### 最小可用任务模板

将以下内容保存为 `task.md`，按你的项目修改命令与资源范围后，执行 `fore-rsi --session my-task --task task.md` 即可启动团队：

````markdown
# 优化服务吞吐与请求延迟

## 目标与约束

- 目标对象：当前仓库中的服务端实现，保持现有接口返回格式与单元测试全部通过。
- 优化指标：在请求并发 16 下提高吞吐量（req/s，越高越好），降低 P95 延迟（ms，越低越好）。
- 固定约束：不修改外部协议格式，不关闭请求参数校验。
- 时间预算：总计 4 小时。

## Agent 团队

2 个 Explorer、2 个 Checker、1 个 Experimenter，并配置 1 个 Watchdog 每 20 分钟巡查一次进展。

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

启动新会话时通过 `--harness` 选择原生 Agent CLI，并可按需指定入口 Agent 的模型与推理强度：

```bash
fore-rsi --session my-task --harness claude --model sonnet --effort high
```

创建新会话前，ForeRSI 会检查所选后端 CLI 是否已安装，缺失时自动运行官方用户级安装脚本；随后检测订阅或 API 凭据状态，未就绪时直接在当前终端引导完成原生登录，再打开工作区。进入会话后，ForeRSI 会在全部后端禁用交互式问卷提问与计划审批弹窗，确保工作流自动推进不被阻塞。

| `--harness` | 原生 CLI | 支持的认证方式 | 说明 |
| --- | --- | --- | --- |
| `pi`（默认） | Pi (`pi`) | 通过 `pi auth login` 登录提供商订阅或配置 API Key | 读取 `PI_CODING_AGENT_DIR` 或 `~/.pi/agent`，不改动个人默认配置 |
| `codex` | OpenAI Codex (`codex`) | ChatGPT 浏览器登录、设备码登录、OpenAI API Key 或自定义 `model_provider` | 复用已有 Codex 配置，项目 hook 变更时弹出原生审核提示 |
| `claude` | Claude Code (`claude`) | Claude 订阅（`--claudeai`）、Anthropic Console（`--console`）或云厂商配置 | 支持通过 `FORE_RSI_CLAUDE_EXECUTABLE` 指定封装启动脚本 |
| `antigravity` (`agy`) | Google Antigravity (`agy`) | Google / Gemini Enterprise 账号登录、`GEMINI_API_KEY` 或 ADC（`AGY_ADC_AUTH=true`） | 在未授权目录首次启动前会引导确认工作区信任 |

### 各后端使用说明

- Pi（`--harness pi`）：未检测到可用模型凭据，或 `--model` 指定的提供商尚未配置认证时，ForeRSI 会在启动前打开 Pi 提供商选择界面并调用 `pi auth login` 完成配置。
- Codex（`--harness codex`）：各成员沿用你现有的 Codex 配置与 hook 授权记录；遇到新增或变更的项目 hook 时，在原生界面确认即可。若自定义 `model_provider` 声明了必需的环境变量（`env_key`）但当前环境未设置，ForeRSI 会在启动前直接提示缺失的变量名。
- Claude Code（`--harness claude`）：默认启动 `claude`；若使用会将参数转发给 Claude Code 的封装命令，可将 `FORE_RSI_CLAUDE_EXECUTABLE` 设为该命令在 `PATH` 中的名称或绝对路径。工作流消息会直接注入成员会话，不占用底部输入框。如果在某个 Claude Code 窗格中按 `Esc` 手动中断了回合，Claude Code 会暂停接收插件派工；在该窗格手动发送一条消息后即可恢复自动派工。
- Antigravity（`--harness antigravity`）：默认复用已登录的 Google 或 Gemini Enterprise 账号，未登录时运行 `agy acp --login` 引导登录；也可直接设置 `GEMINI_API_KEY`，或开启 `AGY_ADC_AUTH=true` 使用 [Google Cloud 应用默认凭据](https://antigravity.google/docs/install/#application-default-credentials-adc)（未配置时会引导执行 `gcloud auth application-default login`）。若当前工作目录尚未在 Antigravity 中完成信任确认，启动前会先打开一次 `agy`，确认信任后退出（输入 `/exit` 或连按两次 `Ctrl+D`）即可继续。进入会话后，每个成员窗格均配有独立消息框：`Enter` 发送消息，`Shift+Enter` 换行，`Esc` 中断当前回合并保留编辑框中的草稿。

### 上下文窗口与自动压缩

ForeRSI 会根据所选模型的容量上限尽可能按最大窗口自动配置——默认目标为 100 万 token——并在使用率达到有效窗口 80% 时自动将较早历史压缩为摘要：

- Pi 按工作流会话（含分叉出的子成员）解析各模型的物理上限（含 OpenAI API 与 ChatGPT Codex 的长上下文上限），在最高 100 万目标内配置窗口并按 80% 阈值自动压缩，不修改个人配置文件；若你在 `models.json` 中显式定义模型或覆盖窗口大小，以显式配置为准。
- Codex 从 `model_catalog_json`、`models_cache.json` 或已知模型上限自动解析各模型支持的最大窗口（上限 100 万），并在未手动覆盖窗口或压缩配置时设置 80% 回合后自动压缩阈值。
- Claude Code 在模型需要且当前账号或提供商具备权限时自动选用 `[1m]` 变体，通过 `--autocompact` 将自动压缩窗口限制在 100 万与模型自身上限的较小值，为非 Claude 网关模型按实际容量注入 `CLAUDE_CODE_MAX_CONTEXT_TOKENS`，并在未预先配置时注入 `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=80`。
- Antigravity 使用各模型原生的最大上下文窗口（通过 ACP 用量追踪以 100 万为默认上限），并在未预先设置时注入 `AGY_CLI_AUTO_COMPACT_OVERRIDE=80%`。

## 在运行中调整任务

任务运行期间，随时在 ForeRSI 终端侧栏切换到 Coordinator 窗格并用自然语言发送指令。每次修订通过后都会在会话目录下生成新的 `task_revision_<N>.json`，同时完整保留历史版本。

### 修改任务要求与约束

当优化指标、允许改动的范围或评测口径变化时，直接在对话中告知 Coordinator。需求变更会立即引导（steer）正在执行的成员回合；Experimenter 不会重跑已发出的测试，仅在资源授权或配额上限变动波及当前作业时停止受影响任务并汇报清理状态。

### 调整团队规模、模型配置或 Watchdog 巡查频率

你可以随时让 Coordinator 增减各角色并发数、为不同角色指定模型与推理强度，或启用及调整 Watchdog 巡查周期。例如：

> 将 Explorer 和 Checker 调整为各 4 个，使用 sonnet 模型与 high 推理强度；配置 2 个 Experimenter 共用 4 张 GPU，并让 Watchdog 每 20 分钟巡查一次进展。

当 Experimenter 人数或实验资源池发生变更时，ForeRSI 会先暂停新实验领单，等待正在运行的测试及清理收尾后调整团队规模，由 Experimenter 重新划分资源单元后再恢复派发队列中的实验。

### 暂停启动新实验

如果希望让在途测试自然跑完但暂时不启动新实验，可以告诉 Coordinator：

> 把 Experimenter 配额设为 0，暂停启动新实验。

当前正在执行的实验完成后会正常释放资源，新获批的候选方案将留在队列中等待，直到你将 Experimenter 配额恢复为正整数。

### 指定特定探索方向

探索工作组默认自主选择下一轮方向；如果你想验证某个具体假设，可以直接向 Coordinator 提出：

> 新增一条独立探索分支，测试开启 CUDA Graph 并将 chunked prefill 设为 4096 的效果。

Coordinator 会将该方向加入待探索队列，交给下一组空闲的 Explorer 与 Checker 审核并执行，不会改变既有的团队并发配额。

### 设置或修改时间预算与停止条件

你可以通过总时长、可核验的指标条件或两者组合来控制整个任务的结束时机：

- 时间预算：例如告诉 Coordinator「总时间预算设为 6 小时」。系统从首个任务版本获批起累计活跃运行时间（会话停止离线期间不消耗预算）；运行中或恢复会话时可以随时缩短、延长或取消时限（设为 `null`），已消耗的活跃时长会自动保留。
- 基于证据的停止条件：例如告诉 Coordinator「当某个候选方案在通过 GSM8K 质量检查的前提下，将 C16 输出吞吐相对基线 #0 提升 15% 时结束整个任务」。整项任务的停止条件须由 Checker 核对实测证据确认后，才会停止所有探索分支。

### 暂停、终止与网络及额度异常恢复

运行过程中可随时通过 Coordinator 对话或终端停止会话，系统也会对网络波动与模型额度耗尽做自动保护：

- 通过 Coordinator 暂停或终结任务：在对话中告诉 Coordinator「先暂停工作流」，系统会停下当前执行并完整保留在途探索与断点以便后续恢复；告诉 Coordinator「结束并终止整个任务」，系统会归档未完成分支并生成最终 `report.md`。
- 网络中断与额度耗尽保护：遇到瞬时网络抖动、流连接断开或短时限流（`429`）时，Agent 会自动按指数退避等待并重连原有本地对话，不丢失在途上下文；若触发模型或订阅额度耗尽（`402` / 配额上限 / 登录失效）或长时间断网，系统会立即停止盲目重试、暂停计时、落盘全部在途分支断点，并在 `Work progress` 顶栏与 `report.md` 记录具体原因后平稳进入 `stopped` 状态，待充值、恢复网络或通过 `fore-rsi resume --model <新模型>`（或让 Coordinator 调整角色模型）后即可原地续跑。

### 由外部操作员手动执行实验

如果基准测试需要在外部受控环境中由人工执行，可让 Coordinator 在团队配置中省略 `Experimenter` 角色（若当前已有 Experimenter 正在运行或排队，需先等队内实验收尾后再切换）。

当候选方案通过审核进入 `queued_for_experiment` 状态时，其 `exploration_record.md` 会写明候选工作目录（`Working directory`）、待执行命令以及外部报告文件路径（`<cache-dir>/workflows/<session>/exploration_pool/<id>-<name>/experiment_report.json`）。

1. 按记录中的命令完成评测，停止测试服务并确认硬件资源已释放。
2. 将结果写入指定的 `experiment_report.json`，并将 `resources_released` 设为 `true`：

```json
{
  "exploration_id": "1",
  "report": "已在单张 A100-SXM4-80GB 上完成候选 #1 的 C1 与 C16 测试，服务已正常退出且显存归零。",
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
      "evidence": "results/iter-1/summary.json#output_throughput",
      "parents": [
        {
          "exploration_id": "0",
          "value": 1300.6,
          "evidence": "results/baseline/summary.json#output_throughput"
        }
      ]
    }
  ]
}
```

3. 在对话中通知 Coordinator（例如「探索项 #1 的实验报告已写好，请转交结果」），Coordinator 校验通过后会将报告发回对应的 Explorer 继续分析。无量化指标的定性验证可填 `"measurements": []`，不可直接横向对比的辅助诊断填 `"status": "reference"`，执行失败则填 `"status": "failed"` 且 `"value": null`。

## 查看进展与实验结果

### 浏览终端与工作进展页

在 ForeRSI 侧栏顶部选择 `Work progress`，在 Shell 中执行 `fore-rsi --session NAME` 重新打开已有会话，或执行 `fore-rsi resume --session NAME` 直接从断点恢复运行。ForeRSI 将会话内的所有窗口作为完整整体统一管理：可通过侧栏或原生导航快捷键在进展视图与各成员对话窗格之间切换；按 `Ctrl+B` 松开再按 `q` 可脱离终端保持后台运行，在活跃或待命工作区连按两次 `Ctrl+C`（离线归档视图按一次 `Ctrl+C`）则停止整个会话。通过 `fore-rsi --session NAME` 查看已停止会话时，可在 `Work progress` 顶栏点击 `恢复运行 (R)`（或按 `R`），也可切换到侧栏待命的 Coordinator 发送消息触发全面恢复。

`Work progress` 界面包含以下区域与快捷操作：

- 顶部状态栏：运行时展示活跃探索组数与配额上限（如 `3/4`，配额为 `0` 时显示 `已暂停`）以及实验受阻提示；结束或停止后展示最终状态，将鼠标悬停在任务停止提示上可阅读完整停止原因与核验证据。
- 探索谱系图（左侧）：按代数从左向右展示根基线 `#0` 与后续派生节点，连线表示父子继承关系，正在执行的节点带有动态边框流光与旋转指示。点击节点或使用方向键移动选中项，按 `Enter` 进入下方详情标签页（`概览`、`实验`、`探索记录`）。
- 状态过滤与面板缩放：按 `f` 切换隐藏或显示某类状态（默认过滤 `已归档` 节点），也可直接点击图上方的状态图例切换过滤；按 `d`（或点击分隔栏箭头）收起或展开详情区，拖动水平分隔线可调整上下区域高度比例。
- Watchdog 巡查报告链（右侧）：按发布时间顺序排列历次巡查报告（`#1`、`#2` 等），点选任一条目即可在下方详情区阅读完整 Markdown 报告。
- 界面语言切换：点击右上角的 `中文` 或 `English` 按钮可在中英文之间切换进展页与会话提示语言，偏好设置会自动跨会话保留。

### 处理受阻项与资源清理确认

当节点显示 `Blocked`（`受阻`）标记时，说明存在需要人工核实或 Coordinator 介入处理的阻塞：

- 实验资源清理未确认：若实验因中断等原因未能确认资源释放（`resources_released: false`），ForeRSI 会保留该项占用，防止其他成员误用残留进程或未释放的 GPU 租约。请检查宿主机或集群，确认相关作业已退出、设备已释放；若任务仍在运行，将核实情况告知 Coordinator，由其调用清理确认工具即可放行原有实验报告，无需重跑测试。
- 实验资源分配失败：若排队中的实验因无人认领可用资源而受阻，请释放或调整实验资源配置，然后让 Coordinator 重新提交任务声明以重试资源分配。

### 阅读任务报告与导出数据

内置 `default` 工作流会在 `<cache-dir>/workflows/<session>/report.md` 实时生成汇总报告，并在 `<cache-dir>/workflows/<session>/figures/progress/` 下输出配套图表与 CSV 数据：

- 任务概览与探索清单：汇总任务目标、终止原因（任务停止或完成时）、提前停止分支的原因说明、清理未确认的实验链接，以及 `Explorations` 总表（直接链接到每个节点的 `progress.md` 与 `exploration_record.md`，并列出实验结果摘要、分析结论与采纳工况）。
- 根基线 `#0` 与收益百分比：`Measurements` 表以每个探索节点为一行，将每个评测组 `(condition, metric, unit)` 的实测值与 `Gain vs #0` 相邻排列。收益率仅在相同工况、指标、单位与优化方向下将 `valid` 实测结果与根基线 `#0` 对比；正百分比始终代表指标改善（`↑` 越高越好，`↓` 越低越好），基线缺失或为零时显示 `—`。
- 采纳里程碑图与搜索历史图：每个评测指标小节均内嵌两张 PNG 图表——`Adopted milestones` 展示沿谱系实际采纳的里程碑演进，`Search history` 展示整个会话期间报告的所有尝试点。
- CSV 数据导出：每个评测小节底部均链接到 `figures/progress/` 下对应的 `.csv` 文件，包含探索项编号、原始数值、测量状态（`valid`、`reference`、`failed`）、证据引用路径、采纳标记、JSON 格式的实测父节点对照数据、基线 `#0` 数值及提升百分比，便于后续制表或二次分析。
