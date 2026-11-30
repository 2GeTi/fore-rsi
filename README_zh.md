<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fore-rsi-dark.png">
    <img src="docs/assets/fore-rsi-light.png" alt="ForeRSI" width="720">
  </picture>
</h1>

<p align="center">面向 Agent Team 的开源递归自我改进（RSI）框架。</p>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

ForeRSI 将多 Agent 组织成长期自主协作的 Agent Team，通过多层闭环持续推进自我改进。在内层任务循环中，团队面向单次往往持续数小时乃至更久的复杂任务，围绕给定目标并行探索思路、动手实现并用真实实验检验效果，以每一轮的实测反馈驱动下一轮迭代，同时由独立的 Watchdog 全程监督并提醒纠偏。

由于内层单次运行耗时久、实验算力开销大且探索路径存在天然波动，外层循环不会因单次偶然得失而盲目改动流程，而是仅针对跨多次运行反复暴露的共性瓶颈，谨慎演进 Workflow（任务循环与 Watchdog 监督机制）：候选工作流代码须在真实任务上验证确有净收益，再经工程化精简并与人类确认后沉淀到仓库中复用；在底层的框架层，人类与 Agent 还会持续演进 ForeRSI 自身。团队中的各个 Agent 可在 `Pi`、`Codex`、`Claude Code`、`Antigravity` 等不同 harness 与模型上协同运行，投入推理系统优化、软件研发与科学探索等长周期任务。

## 快速开始

### 安装

推荐使用 [uv](https://docs.astral.sh/uv/) 安装，它会自动准备独立的 Python 3.13 环境并将 `fore-rsi` 加入 `PATH`：

```bash
uv tool install --python 3.13 fore-rsi
```

<details>
<summary>使用 pip 安装</summary>

在 Python 3.13 及以上环境中执行：

```bash
pip install fore-rsi
```

</details>

<details>
<summary>从源码可编辑安装</summary>

从源码构建会编译内置的 ForeRSI 终端，需要预先安装 [Rustup](https://rustup.rs/) 以及系统 C/C++ 构建工具。

在 ForeRSI 目录执行以下命令完成可编辑安装：

```bash
uv tool install --python 3.13 -e .
```

安装后修改 `src/` 下的 Python 代码会直接生效，无需手动激活虚拟环境。

若使用 `pip`，请先创建虚拟环境。在 macOS 上，请将虚拟环境建在 `Desktop` 等系统受保护目录之外，以确保后台终端服务正常启动：

```bash
python3.13 -m venv "$HOME/.venvs/fore-rsi"
source "$HOME/.venvs/fore-rsi/bin/activate"
pip install -e .
```

运行 `fore-rsi` 前需先激活该虚拟环境。

</details>

<details>
<summary>更新或卸载</summary>

更新或卸载前请先[停止正在运行的会话](#停止恢复或删除会话)。卸载程序不会删除已保存的会话数据。

通过 uv 安装发布版时：

```bash
# 更新
uv tool upgrade fore-rsi

# 卸载
uv tool uninstall fore-rsi
```

通过 pip 安装发布版时：

```bash
# 更新
pip install --upgrade fore-rsi

# 卸载
pip uninstall fore-rsi
```

源码可编辑安装如果调整了依赖、终端 Rust 代码或构建配置，请在 ForeRSI 根目录重新安装：

```bash
uv tool install --python 3.13 --reinstall -e .
```

使用 `pip` 可编辑安装时，在原虚拟环境中重新执行 `pip install -e .` 即可。

</details>

<details>
<summary>配置 HTTP 代理</summary>

若网络环境需要通过代理下载各 harness CLI 或访问模型服务，请在安装或启动会话前配置环境变量（将 `http://127.0.0.1:7890` 替换为实际代理地址）：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### 启动任务

在交互式终端中进入目标项目目录，指定会话名称并传入 Markdown 任务文件即可启动。例如在 ForeRSI 根目录运行 [SGLang 吞吐优化任务](tasks/inference-optimization/sglang-throughput_zh.md)：

```bash
fore-rsi --session sglang-throughput \
  --task tasks/inference-optimization/sglang-throughput_zh.md
```

创建新会话前，若所选 harness（默认为 `pi`，也可通过 `--harness` 选择 `codex`、`claude` 或 `antigravity`）尚未安装，ForeRSI 会自动调用官方安装器，检查登录与 API 凭据状态，并在终端内引导完成原生登录，随后自动启动 Agent Team。

如果不传 `--task`，可以直接在对话中描述任务：

```bash
fore-rsi --session my-task
```

该命令会新建会话并打开入口对话窗格，你可以在聊天中直接说明目标、约束条件与评测命令。任务模板、多 harness 与模型混搭以及运行期调整方法见[用户指南](docs/guide_zh.md)。

### 脱离终端与查看进展

希望让任务留在后台继续运行并返回当前 Shell 时，先按 `Ctrl+B`，松开后再按 `q`。在运行中的会话内连按两次 `Ctrl+C`（已结束的会话按一次 `Ctrl+C`）会停止整个会话，并保留已记录的数据。

在 Shell 中查看会话状态或重新打开工作区：

```bash
fore-rsi list
fore-rsi --session sglang-throughput
```

当 `sglang-throughput` 已有记录时，`fore-rsi --session sglang-throughput` 会打开终端内的 `Work progress` 页面，同时在 `cache/workflows/sglang-throughput/report.md` 持续更新汇总报告。

### 停止、恢复或删除会话

可以在保留检查点、报告与记录的前提下暂停会话，稍后从断点无缝恢复继续执行，或在不再需要时彻底清理会话：

```bash
# 停止工作流与终端服务，保留检查点与会话数据
fore-rsi stop --session sglang-throughput

# 恢复已停止、异常中断或已结束的会话继续运行
fore-rsi resume --session sglang-throughput

# 停止会话并删除工作流目录及关联的原生 Agent 对话记录
fore-rsi delete --session sglang-throughput
```

## 工作机制

<p align="center">
  <img src="docs/assets/improvement-loop_zh.png" alt="内层任务循环中 Agent Team 并行探索方案、执行工作并运行实验，由 Watchdog 持续监督提醒；外层循环演进 Workflow 并沉淀入库；框架层由人类与 Agent 共同演进 ForeRSI 自身。" width="720">
</p>

ForeRSI 在任务内层、Workflow 外层与框架层持续演进：

### 内层：任务循环与实时监督

针对具体任务目标，Agent Team 围绕以下三步闭环持续迭代：

1. 探索方案：结合问题背景、初始基线与已有实验数据，在约束范围内提出具体的候选方向。
2. 执行工作：在独立的候选工作区中完成代码、配置或方案改动，准备可复现的验证命令。
3. 运行实验：运行经确认的基准测试或评测，核实环境清理，将实测结果与基线及前序版本对比，保留有效改进并驱动下一轮探索。

内置的 `default` 工作流由五类角色分工协作：

| 角色 | 职责 |
| --- | --- |
| Coordinator | 解析任务要求，并在运行中按需更新目标约束、资源预算与团队配置 |
| Explorer | 分析问题与历史证据，提出探索方向并完成具体实现，根据实验数据总结结论 |
| Checker | 依据约束与实测证据，独立检查候选方向、实现改动、实验方案与结束条件 |
| Experimenter | 管理测试资源、执行获批实验并核实环境清理，提交结构化实验结果 |
| Watchdog | 定期监督探索记录与成员对话，识别停滞或重复踩坑，向相关成员发送提醒并输出监督报告 |

### 外层：演进 Workflow

ForeRSI 处理的内层任务通常单次运行时间长、消耗真实集群或硬件算力，可重复运行的样本有限，且单次探索路径本身带有随机波动。如果每跑完一次就随意增补流程或禁令，很容易把偶发巧合固化成死板规则，既拖慢协作效率又束缚模型的自主探索。因此，单次任务中的偶发偏差直接由内层 Checker 与 Watchdog 当场纠偏；外层循环仅在跨多次长周期运行反复出现同一机制瓶颈时才谨慎介入：

1. 靶向迭代与分流：每次只针对一个明确的共性短板做可归因的改动；跨场景通用的改进归入默认工作流，与特定技术栈强绑定的策略则独立为领域专用 Workflow，保持通用流程精简。
2. 同条件真实任务验证：复用既有长周期运行记录作为对照基线，在真实任务与同等约束下检验候选工作流的收敛速度、最终指标与资源开销（若前期已明显退化可及时止损）；未带来明确净收益或徒增复杂度的改动一律回退。
3. 再工程化与入库沉淀：剔除试验阶段的临时补丁，将验证有效的工作流代码重构为简洁可维护的正式实现并同步更新说明，经人类确认后沉淀到仓库中复用。

### 框架层：演进 ForeRSI 自身

当工作流的演进对底层能力提出新需求时，由人类与 Agent 协同改进 ForeRSI 框架本身（如多 Agent 调度底座、各 harness 适配、终端工作区与会话存储），经验证与审阅后更新至仓库主干，持续扩展上层工作流的能力边界。

## 自定义工作流

除了直接使用内置工作流，你也可以用 Python 按自身场景调整或编写工作流，定义角色分工、工具与提示词模板，并通过 `--workflow module:ClassName` 或 Python entry point 运行。详见[自定义工作流](docs/workflows_zh.md)。

## 文档导航

可浏览[文档索引](docs/README_zh.md)或直接查阅对应指南：

| 文档 | 内容说明 |
| --- | --- |
| [用户指南](docs/guide_zh.md) | 任务编写规范、可选 harness（`pi`、`codex`、`claude`、`antigravity`）、运行中调整团队、查看 `Work progress` 与 `report.md` |
| [CLI 参考](docs/cli_zh.md) | 命令语法、`list` 状态说明、启动与日志选项、退出状态码及会话目录结构 |
| [自定义工作流](docs/workflows_zh.md) | 编写与注册自定义 RSI 工作流、角色定义、调度子流程与 MCP 工具 |
| [示例任务](tasks/README_zh.md) | 可直接通过 `--task` 启动的推理优化任务示例 |
| [贡献指南](CONTRIBUTING_zh.md) | 本地源码开发、pre-commit 检查、发行包构建与 Pull Request 规范 |

## 参与贡献

欢迎提交代码、文档与问题反馈。本地构建前置条件、验证方式与提交规范见[贡献指南](CONTRIBUTING_zh.md)，感谢所有[贡献者](https://github.com/shiweijiezero/fore-rsi/graphs/contributors)。

## 许可证

[Apache License 2.0](LICENSE)。
