<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 用户指南

[English](guide.md) | 简体中文

本指南说明如何在 ForeRSI 的三层工作流之间做选择、编写任务文件、配置后端认证与额度预算、在运行中调控团队，以及查看 `Work progress` 与 `report.md`。

- 初次安装与示例试跑：见[快速开始](../README_zh.md#快速开始)
- 命令语法、参数默认值、退出码与目录结构：见 [CLI 参考](cli_zh.md)
- 内置工作流导航与 Python 工作流编写教程：见[自定义工作流](workflows_zh.md)

## 选择工作流

ForeRSI 将自主改进拆为三个层次，并提供可独立运行或挂载为子工作流的通用 Sidecar。

| 目标 | 内置工作流 | 典型场景 |
| --- | --- | --- |
| 解决具体工程或研究任务 | `task-default`、`task-inference` | 优化代码、算法模型、评测基准或推理吞吐 |
| 改进工作流包自身 | `rsi-default` | 基于真实任务运行记录定位并修改工作流代码与提示词瓶颈 |
| 维护 ForeRSI 本身 | `forersi-maintain` | 改进 ForeRSI 运行时、CLI、TUI、内置终端、工作流或文档 |
| 独立复核、巡检或整理知识 | `sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge` | 检查节点变更、诊断并修复运行中会话或整理知识库 |

大多数代码优化、算法竞赛与评测调优任务优先选用 `task-default`。若目标涉及大模型推理延迟、并发吞吐或显存利用率等需先摸底硬件与服务的场景，选用 `task-inference`。

启动内置推理优化工作流运行任务文件：

```bash
forersi --session vllm-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput_zh.md
```

命令会创建名为 `vllm-opt` 的会话，先摸底环境再开展迭代，产物保存在 `outputs/vllm-opt/`。

使用 `rsi-default` 改进指定工作流包：

```bash
forersi --session refine-task-flow \
  --workflow rsi-default \
  --task tasks/rsi-default/rsi-inference_zh.md
```

ForeRSI 会在真实内层任务试跑中验证改版效果，并将候选工作流目录保存在 `outputs/refine-task-flow/workspaces/`。

## 编写任务说明

省略 `--task` 可直接在 Coordinator 对话框输入需求。对于耗时较长的任务，建议把目标、约束、预算和评测命令写进 Markdown 文件并通过 `--task path/to/task.md` 传入，便于团队持续执行与复盘。

```markdown
# 降低表格数据五折交叉验证 RMSE

## 优化目标
基于 data/train.csv 开展特征工程与梯度提升树调优，降低五折交叉验证 RMSE，不要读取或使用测试集标签。

## 约束与预算
- 仅使用 CPU，最多 8 线程，单次评测耗时控制在 120 秒以内
- 停止条件：保留折交叉验证 RMSE <= 0.115
- 全局预算：活跃运行时长上限 2 小时，总 API 预估花费上限 $30
- 分后端上限：claude 累计费用达到 $15 后自动切向 codex 继续跑

## 团队分工
- Explorer：1 名 claude (claude-opus-4-6, medium)，1 名 codex (gpt-5.3-codex, medium)
- Experimenter：1 名，codex (gpt-5.3-codex, medium)
- Checker：1 名，pi (deepseek-chat, medium)
- Watchdog：1 名，codex (gpt-5.4-mini, low)

## 评测命令
评测结果写入节点对应的 ARTIFACTS_DIR 目录：

python eval.py --output-dir "$ARTIFACTS_DIR"
```

编写任务时注意以下四点，能减少返工与评审阻塞：

- 合理配置团队规模：通常设置 2 到 4 名 Explorer 并行探索不同方向，搭配 1 名 Experimenter 统一调度实验资源和 1 名 Checker 把关即可，过多并发反而增加排队争抢。Coordinator 的后端与模型通过启动命令的 `--harness`、`--model`、`--effort` 指定，`## 团队分工` 用于分配其余执行、实验、审查和巡检角色。
- 跨模型家族核验：让 Checker 使用与 Explorer 不同的模型家族，更容易独立发现代码缺陷与评测偏差。
- 区分停机条件与资源预算：只有代表最终达标的科学指标才写进停止条件；时间、Token 和费用上限写在预算里，后续加预算时无需改动任务目标。
- 隔离评测产物：将预测结果、日志与临时文件统一写到 `$ARTIFACTS_DIR`，不要污染节点源码目录。

运行内置示例任务可直接观察完整协作效果：

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu_zh
```

## 配置 Agent 后端

ForeRSI 原生支持 `pi`、`codex`、`claude` 与 `agy` 四个 CLI 后端。未在任务中按角色单独指定时，所有角色默认使用 `--harness` 指定的后端。

### 首次登录与无头环境凭据

在前景终端启动 `forersi` 时，未登录的后端会引导你登录。在远程服务器或后台 `--detach` 模式运行前，可提前配置环境变量或凭据目录。

| 后端 | 前景交互登录方式 | 无头环境常用凭据变量 | 配置目录覆盖变量 |
| --- | --- | --- | --- |
| `pi` | 内置供应商选择界面 | `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY`、`MOONSHOT_API_KEY`、`GEMINI_API_KEY`、`GOOGLE_API_KEY`、`XAI_API_KEY`、`MISTRAL_API_KEY`、`GROQ_API_KEY` | `PI_CODING_AGENT_DIR` |
| `codex` | 浏览器登录、设备码或 API Key | `OPENAI_API_KEY` 或先执行 `codex login --with-api-key` | `CODEX_HOME` |
| `claude` | Claude 订阅账号或 Console OAuth | `ANTHROPIC_API_KEY` 或 `CLAUDE_CODE_OAUTH_TOKEN` | `CLAUDE_CONFIG_DIR` |
| `agy` | Antigravity 登录或 `GEMINI_API_KEY` | `GEMINI_API_KEY`，或启用 `AGY_ADC_AUTH=true` 使用 `gcloud` ADC | 默认用户配置目录 |

以 `codex` 作为默认后端启动混合团队任务（具体按角色混用 `claude` / `pi` 的分工写在任务文件或首条消息中）：

```bash
forersi --session mixed-team \
  --harness codex \
  --task path/to/task.md
```

若本机 `claude` 命令放在包装脚本或自定义路径里而不在 `PATH` 中，可先指定可执行路径：

```bash
export FORERSI_CLAUDE_EXECUTABLE="$HOME/.local/bin/claude-work"
forersi --session work --harness claude
```

### 上下文窗口与自定义计费单价

团队成员默认上下文窗口为 `500,000` Token，达到 `80%` 时自动压缩早期对话。你可以在任务描述或向 Coordinator 发送指令来修改 `context_window_tokens` 与 `auto_compact_percent`。

若会话使用了自部署模型或内置价目表未收录的模型并设置了费用预算，可在 `~/.config/forersi/pricing.toml` 补充每百万 Token 的美元单价：

```toml
[models."deepseek/deepseek-reasoner"]
input = 0.55
cache_read = 0.07
output = 2.19
```

<details>
<summary>各后端默认接管与上下文窗口细节</summary>

- `codex`：当 `$CODEX_HOME/config.toml` 未设置 `model_context_window` 时，ForeRSI 会按 `model_catalog_json`、标准 OpenAI 供应商的 `$CODEX_HOME/models_cache.json` 或内置容量表限制 `context_window_tokens`，未识别的自定义模型保留 Codex 原生窗口。未设置 `model_auto_compact_token_limit` 与 `model_post_turn_compact_threshold_percent` 时，ForeRSI 会将压缩阈值设为 `auto_compact_percent`。当未显式配置 `web_search` 与 `[features]` 搜索开关（`web_search_cached = true`、`web_search_request = false` 或 `web_search = false`）且管理策略允许 `"live"` 时，ForeRSI 默认启用 `web_search = "live"`；如需在沙箱内直接执行 `git clone` 或 `curl`，可在配置中开启 `sandbox_workspace_write.network_access = true`。
- `claude`：当凭据具备 1M 上下文权限（如 API Key、自定义网关、开启额外用量的订阅或支持 Opus 1M 的订阅组织）且未将 `CLAUDE_CODE_DISABLE_1M_CONTEXT` 设为真值（`1`、`true`、`yes`、`on`）时，ForeRSI 会为 `Opus 4.6`、`Sonnet 4.6`、`Sonnet 4.5` 以及 `opus` / `sonnet` 别名自动开启 `[1m]` 窗口。设置 `CLAUDE_CODE_MAX_CONTEXT_TOKENS` 可保留自定义网关模型上限，设置 `CLAUDE_CODE_AUTO_COMPACT_WINDOW` 或 `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` 可单独调整自动压缩阈值。ForeRSI 会在 `--allowedTools` 中默认传入只读 `WebSearch` 与 `WebFetch`，仍由你本机与企业级的 `permissions.deny` 和 `permissions.ask` 规则最终决定是否放行；Shell 命令仍受原有 `Bash` 权限约束。
- `pi`：内置供应商跟随模型目录上限；如果在 `$PI_CODING_AGENT_DIR/models.json`（默认 `~/.pi/agent/models.json`）里定义了自定义 `models` 或 `modelOverrides.<id>.contextWindow`，`pi` 会保留你设置的值。
- `agy`：ForeRSI 会把成员运行时配置写到 `<session>/runtime/harnesses/agy/`（从 `~/.gemini/antigravity-cli/settings.json` 读取 `statusLine`，并在使用 `GEMINI_API_KEY` 且未开启 `AGY_ADC_AUTH=true` 时写入 `modelProvider="gemini"`），同时按任务窗口与压缩比例自动设置 `AGY_CLI_AUTO_COMPACT_OVERRIDE`；若环境变量已显式设置该变量则保留你的值。

</details>

## 监控额度、暂停恢复与跨机迁移

ForeRSI 把会话消耗统计与账号真实额度分开记录，支持随时暂停、额度用尽后一键恢复、无头后台托管以及带着已有探索成果跨会话或跨机器续跑。

### 多账号管理与查看账号额度

在本地运行中或可恢复的会话里，切到 `Work progress` 按 `b` 或点击左侧栏 `[⚙ 账号与预算]` 按钮管理备选账号并查看实时额度（已结束的本地根会话与 `--ssh` 远程镜像不查本机额度）：

- 目录隔离多账号：在 `codex`（`CODEX_HOME`）、`claude`（`CLAUDE_CONFIG_DIR`）与 `pi`（`PI_CODING_AGENT_DIR`）上点击 `[+ 账号]` 会在独立目录中运行原生 CLI 登录，不会改动宿主机全局 `~/.codex/auth.json`、`~/.claude` 或 `~/.pi/agent/auth.json`。登录成功后才保存并启用新账号，中途按 `Ctrl+C` 取消不会影响当前账号；点击 `[退出]` 仅解除 ForeRSI 绑定而不删除宿主机默认凭据。运行中的成员与空闲的 Coordinator 会在回合边界切换账号并保留原对话记录。
- 单实例 Antigravity（`agy`）：桌面端通过系统钥匙串维护单实例登录，点击 `[换号]` 直接运行 `agy acp --login`。
- 订阅窗口用量：显示 `codex`、`claude` 与 `agy` 的滚动剩余百分比和预计重置时间。
- 按量 API 余额：启用标准配置下的 `DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY` 或 `MOONSHOT_API_KEY` 时，界面同步展示 `pi` 的账号可用余额。
- 查询缓存机制：额度结果在本地缓存 5 分钟，关闭弹窗后不会后台空转查询；需要最新读数时点击弹窗内 `[↻ 刷新状态]` 按钮。

### 暂停、恢复与后台托管

会话运行时，左侧栏底部显示 `当前状态：运行中`、`[|| 暂停]` 与 `[■ 终止]` 按钮，暂停后显示 `[▶ 恢复运行]`。

因超时、预算耗尽、模型限流或掉登录而暂停时，顶部提示栏提供一键恢复动作：

- 上限或登录暂停：点击 `[+2h 并恢复]`、`[+$200 并恢复]`、`[+500M 并恢复]`、`[+$200/+500M 并恢复]` 或 `[去登录 / 换号]` 按钮处理当前暂停并续跑，或按 `b` 修改自定义上限与按后端分项限额。
- 账号轮换与重置续跑：当 `codex`、`claude` 或 `pi` 触发额度上限时，ForeRSI 会记录报错或服务商额度接口返回的确定性重置时间，优先切换到同一后端仍有余量的备选账号，全部备选账号耗尽后再递补同角色后备模型。默认关闭自动续跑；打开顶部提示栏 `[○ 自动续跑]`、`账号与预算` 弹窗里的 `额度重置自动续跑`，或在命令行传 `--auto-resume-on-quota-reset`，可让会话在服务商返回的重置时刻到期后自动切回已恢复账号续跑，未返回重置时刻时不会编造冷却定时器。
- 意外进程中断恢复：开启 `--auto-resume-on-quota-reset` 后，宿主进程遭意外杀死时也会自动拉起，但不会误重启手动 `[|| 暂停]` 或 `forersi stop` 命令停下的会话。

在本机桌面环境从不支持 Kitty 内联 PNG 图形的终端启动交互会话时，如果装有 Ghostty、Kitty 或 WezTerm（Windows 下为 WezTerm），ForeRSI 会自动切到该图形终端以支持流畅鼠标交互与内联图表；需要留在当前终端时设置 `FORERSI_HOST_TERMINAL=current`。

后台启动长任务：

```bash
forersi --session nightly-run --task path/to/task.md --detach
```

后台启动成功后只打印会话名和输出路径，随时可查看状态或重新挂接界面：

```bash
forersi list
forersi --session nightly-run
```

点击左侧栏底部的 `[后台运行]`，或依次按 `Ctrl+B` 再按 `q`，可仅关闭当前终端视图而让后台工作流继续运行。`Ctrl+C` 的响应取决于当前会话状态：团队运行中需连续按两次 `Ctrl+C` 才会安全停止整个会话；处于暂停、待命浏览、已结束或归档视角时按一次即退出。

### 延续历史会话与跨机迁移

支持通过 `--reference` 继承以往运行成果，也支持直接打包搬迁整个会话目录到新机器续跑。

基于既有会话开启新一轮优化：

```bash
forersi --session sglang-round2 \
  --reference sglang-round1 outputs/other-run \
  --task tasks/inference/sglang-throughput_zh.md
```

ForeRSI 会将所有 `--reference` 会话以只读方式挂载给新团队，不会改动原会话（`rsi-default` 与 `sidecar-*` 直接读取这些记录）。在 `task-default` 与 `task-inference` 中，只要约束与评测标准兼容，首名 Explorer 与 Checker 可从其中一个兼容 `--reference` 会话迁入节点池：既可将已验证的 `mature` 或带有效测量结果的 `retired` 节点直接立为新基线 `#0`，也可保留 `#0` 或已验证祖先作为共同起点，按需迁入互补 `mature` 前沿节点、可还原的 `retired` 平台期分支或中断前的半成品快照。非 `mature` 分支一律导入为只读 `retired` 快照，后续改进会在干净子节点上推进；同时原会话 `shared/` 文档保持可读，`knowledge_base/` 经验支持跨多个 `--reference` 会话同时迁入。

需要把算力环境迁移到更大规模的机器时，拷贝整个 `<output-dir>/<session>/` 目录并在新机器执行：

```bash
forersi resume --session /data/runs/sglang-round1
```

如果目录内的运行手册或路径指向旧机器路径，在 Coordinator 对话窗发一句话提示更新即可继续。

## 在运行中调控团队

工作流启动后无需等到整轮跑完，随时在 Coordinator 对话窗用自然语言下达指令即可调整方向或配置。

- 调整探索重点：直接通知 Coordinator 放弃低收益方向、停掉指定分支或开关弹性并发槽位 `elastic_slots`。
- 热更新预算与团队配置：按 `b` 打开 `账号与预算` 弹窗，即可在不中断运行中成员的前提下调整时间、Token 或费用上限、各后端分项上限、角色并发数与模型，以及切换 `额度重置自动续跑`（也可直接在聊天窗通知 Coordinator 修改）。
- 异常触发巡检与独立 Sidecar：内置 Watchdog 在进展顺利时保持零空闲开销休眠，仅在捕获物理进度异常时唤醒，核对原始代码改动与退出码、向健康槽位同步客观事实、打断跑偏回合以干净交接书重开并修正无效测量记录（突破性经验笔记则在节点晋升时由 Checker 一并核验入库）。你也可以随时用 `sidecar-watchdog` 搭配 `--reference <session>` 对外部会话做体检，或单独启动 `sidecar-knowledge` 整理离线知识。

<details>
<summary>手动运行外部实验与解除资源清理受阻状态</summary>

- 外部手动实验：若实验需在外部集群或受控环境中由人工执行，可在当前在跑实验结束后让 Coordinator 去掉 `Experimenter` 角色。候选节点进入 `queued_for_experiment` 后，查看 `<output-dir>/<session>/explorations/<id>-<name>/record.md` 中的工作区路径与评测要求。完成测试并释放硬件后，将实验说明写入同目录 `experiment_report.md`（不超过 `1 MiB`），将结构化结果写入 `experiment_report.json`，再通知 Coordinator 转交结果。与 `#0` 同等工作量且零报错的正式评测填 `"status": "valid"`，局部快筛填 `"reference"`，崩溃或超时截断填 `"failed"` 且 `"value": null`，纯定性检查填 `"measurements": []`。
- 解除受阻（`待确认资源清理`）：若实验中断时上报了 `resources_released: false`，系统会保留资源占用标记并将节点标为 `受阻`（在 `Work progress` 与 `report.md` 显示 `待确认资源清理`），防止后续实验撞上残留进程。登录机器确认相关进程已退出、GPU 与端口已释放后，在聊天窗告知 Coordinator 确认清理即可放行排队实验，原有测量数据无需重跑。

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

连接任意运行中或已保存的会话，可通过交互式 `Work progress` 画面或磁盘上的 Markdown 报告查看完整实验脉络。

### Work progress 界面与快捷键

左侧栏列有所有 Agent 对话窗格、实时状态、`[|| 暂停]` / `[▶ 恢复运行]` / `[■ 终止]` 按钮、`[后台运行]`、`[⚙ 账号与预算]` 入口，以及运行中或已保存的 `子会话` 列表（例如 `sidecar-checker`、`sidecar-watchdog` 或 `rsi-default` 调度的内层任务）。点击任意条目即可切换窗格（选中运行中的子会话或 `--ssh` 远端会话 `Coordinator` 时会按需直连原生交互终端），点击左下角 `EN/中文` 可切换双语界面。

常用快捷键：

- 顶部主视图切换：按 `1` 切到 `探索图`，按 `2` 切到 `团队`；在支持 Kitty 图形协议的终端（Ghostty、Kitty、WezTerm）中，产出指标曲线的工作流自启动起常驻展示 `进展曲线` 标签页（按 `3` 切换）。在 `团队` 视图点击任意成员卡片可直达该成员的对话窗格。
- 图谱缩放与平移：点击上下分区横线上的 `[−]` / `[100%]` / `[+]` 按钮（或按 `-`、`0`、`+`/`=` 键）缩放，按 `h`/`l` 或 `[`/`]`（大写 `H`/`L` 为大步长）左右平移，点击任意探索卡片可查看其节点方案、推进记录与实验数据。
- 下方详情标签页：按 `o` 切到 `概览`，`c` 切到 `成本与用量`，`m` 切到 `消息空间`，`k` 切到 `任务知识库`；选中探索节点时还会显示 `节点方案` 与 `实验数据` 标签页，选中巡检节点时则显示 `巡查报告`。
- 快捷控制键：按 `b` 打开 `账号与预算` 弹窗，按 `r` 恢复已暂停或中断的会话，在子会话内按 `Esc` 或 `Backspace` 返回父会话。

在 `进展曲线` 视图中，可将横轴切换为活跃时间、评测步数、美元成本、调用次数、Token 总量或算力消耗，点击 `[高清图 ↗]` 按钮可用系统图片查看器打开当前图表的静态高清图或动画版 PNG；在不支持 Kitty 内联图形的终端（如 macOS 自带 `Terminal.app` 或 iTerm2）中，点击 `概览` 标签页中 `实验对比` 表格的指标列标题即可直接打开 PNG 图表。

### 实时 report.md 与进展图表

每次有新节点测出有效数据或分支收敛时，ForeRSI 都会自动刷新 `<output-dir>/<session>/report.md` 与 `report_assets/`：

- 任务概览与核心指标进展：呈现当前目标、最新巡查报告链接，以及各工况相对初始基线 `#0` 的最佳成绩。
- 效率与成本：按角色、模型与探索节点汇总活跃运行时长、实验评测耗时（实际耗时与设备单元时长）、跨分支去重后的 Token 消耗、调用次数和预估美元花费。
- 探索进展、任务知识库与实验对比：展示关键节点表格（保留基线、活跃、领先、成熟与最近节点；未精简的全量历史保存在 `explorations/lineage.sqlite3`）、已收录的领域知识与元知识条目、按工况分组的实验对比表，以及提前停止的分支或待确认资源清理提示。
- 里程碑与搜索轨迹图表：以 SVG 和动图 PNG 形式提供每项指标的采纳里程碑与全量搜索曲线，并折叠提供活跃时间与评测步数两套备选横轴视图。
