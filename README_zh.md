<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center">面向 Agent Team 的递归自我改进（RSI）框架</p>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

ForeRSI 将多个 Agent 组织为分工协作的 Agent Team，面向需要多轮探索与实验验证的复杂任务，在三个层次上持续推进改进：

- 任务层：团队按照 Workflow（工作流）协同解决具体问题——并行尝试不同思路、动手实现并运行真实实验，用实测结果决定取舍并推进下一轮迭代；过程中由独立审查角色与 Watchdog 持续把关提醒，人类也可随时介入沟通，逐步积累行之有效的方案与领域经验。
- 工作流层：团队遵循的 Workflow 本身也是可演进的代码与知识。针对多次任务运行中反复出现的共性短板，在工作流层编写候选 Workflow 并在同一任务上实测验证，确认带来更好的效果、更高的效率或更低的成本后沉淀至仓库复用。
- 基础设施层：当工作流中验证有效的通用能力需要下沉，或上层演进对底层提出新要求时，人类与 Agent 在基础设施层扩展底层模块、完成再工程化与人类确认，持续夯实 ForeRSI 底座并支撑更丰富的协作方式。

## 快速开始

### 安装

推荐使用 [uv](https://docs.astral.sh/uv/) 安装，它会自动准备独立的 Python 3.13 环境并将 `forersi`（以及命令别名 `fore-rsi` 与 `frsi`）加入 `PATH`：

```bash
uv tool install --python 3.13 forersi
```

<details>
<summary>使用 pip 安装</summary>

在 Python 3.13 及以上环境中执行：

```bash
pip install forersi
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
python3.13 -m venv "$HOME/.venvs/forersi"
source "$HOME/.venvs/forersi/bin/activate"
pip install -e .
```

运行 `forersi` 前需先激活该虚拟环境。

</details>

<details>
<summary>更新或卸载</summary>

更新或卸载前请先[停止正在运行的会话](#停止恢复或删除会话)。卸载程序不会删除已保存的会话数据。

通过 uv 安装发布版时：

```bash
# 更新
uv tool upgrade forersi

# 卸载
uv tool uninstall forersi
```

通过 pip 安装发布版时：

```bash
# 更新
pip install --upgrade forersi

# 卸载
pip uninstall forersi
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

在交互式终端中进入目标项目目录，指定会话名称并传入工作流、后端、模型与 Markdown 任务文件即可启动。例如在 ForeRSI 根目录使用内置 `inference` 推理工作流运行 [SGLang 吞吐优化任务](tasks/inference-optimization/sglang-throughput_zh.md)：

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput_zh.md
```

常用启动参数均可按需调整或省略以使用默认值：

- `--workflow`：工作流标识，推理优化使用 `inference`，第二层工作流构建、监督与迭代使用 `meta-default`，传入含 `workflow.py` 的工作流目录或 `.py` 文件可运行自定义或演进产出的工作流，通用研发与探索任务省略即使用默认的 `default`。
- `--harness`：原生 Agent CLI 后端，默认为 `pi`，也可选择 `codex`、`claude` 或 `agy`。
- `--model`（及可选 `--effort`）：入口 Coordinator 使用的模型（如 `gpt-5.4`、`claude-opus-4-6`、`gemini-4-neon`；省略时使用所选后端的默认模型）与推理强度（如 `high`）。

创建新会话前，若所选后端尚未安装，ForeRSI 会自动调用官方安装器，检查登录与 API 凭据状态，并在终端内引导完成原生登录，随后自动启动 Agent Team。

如果不传 `--task`，可以直接在对话中描述任务：

```bash
forersi --session my-task
```

该命令会新建会话并打开入口对话窗格，你可以在聊天中直接说明目标、约束条件与评测命令。任务模板、多 harness 与模型混搭以及运行期调整方法见[用户指南](docs/guide_zh.md)。

### 后台运行与查看进展

希望让任务留在后台继续运行并返回当前 Shell 时，可点击侧边栏左下角的 `后台运行`，或先按 `Ctrl+B` 松开后再按 `q`。在运行中的会话内连按两次 `Ctrl+C`（已结束的会话按一次 `Ctrl+C`）会停止整个会话，并保留已记录的数据。

在 Shell 中查看会话状态或重新打开工作区：

```bash
forersi list
forersi --session sglang-throughput
```

当 `sglang-throughput` 已有记录时，`forersi --session sglang-throughput` 会打开终端内的 `Work progress` 页面，同时在 `outputs/sglang-throughput/report.md` 持续更新汇总报告。

### 停止、恢复或删除会话

可以在保留检查点、报告与记录的前提下暂停会话，稍后按检查点恢复继续运行，或在不再需要时彻底清理会话：

```bash
# 停止工作流与终端服务，保留检查点与会话数据
forersi stop --session sglang-throughput

# 恢复已停止、异常中断或已结束的会话继续运行
forersi resume --session sglang-throughput

# 停止会话并删除该会话的产物目录与关联的原生 Agent 对话记录（保留共享复用缓存）
forersi delete --session sglang-throughput
```

## 工作机制

<p align="center">
  <img src="docs/assets/improvement-loop_zh.png" alt="任务层中 Agent Team 按 Workflow 并行探索方案、执行工作并运行实验，由 Watchdog 持续监督提醒；工作流层编写候选 Workflow 并同任务实测验证后沉淀入库；基础设施层由人类与 Agent 扩展底层模块并完成再工程化与人类确认。" width="720">
</p>

无论在任务执行还是工作流迭代中，ForeRSI 都围绕三个实际标准来衡量好坏：

- 效果：切实提升任务精度与目标指标。
- 效率：缩短整体的工作时间，包括探索、验证与合版。
- 成本：控制取得有效进展所花费的模型调用与实验算力。

### 任务层：执行具体任务

围绕给定的任务目标，团队按三步循环推进：

1. 探索方案：结合问题背景、初始基线与已有经验，在任务约束内提出具体可检验的改进思路。
2. 执行工作：在独立工作区中完成方案实现，明确需要验证的指标与条件。
3. 运行实验：执行测试并确认环境恢复干净，将实测数据与基线对比，沉淀有效结论并决定下一轮方向。

内置的通用工作流由五类角色分工配合：

| 角色 | 职责 |
| --- | --- |
| Coordinator | 理解任务目标与约束，在运行中协调资源预算、团队规模并响应用户指令 |
| Explorer | 分析问题与已有证据，提出并实现候选方案，依据实测结果总结分支结论 |
| Checker | 对照任务约束与实测证据，独立审查候选思路、实现改动、测试方案与结束条件 |
| Experimenter | 管理测试资源，运行实验并确认环境清理，提交结构化的实测数据 |
| Watchdog | 以独立旁观者视角审视跨分支隐性回退、探索盲区与流程损耗，按需推送纠偏提醒，并主导整编会话知识库 |

### 工作流迭代层：监督与演进 Workflow

工作流迭代层（`--workflow meta-default`）运行在与第一层任务执行完全相同的运行时存储底座之上，采用专属的高推理强度三角色元工作流体系（`Coordinator`、`Designer`、`Supervisor`，不再设任务层的 `Explorer`、`Experimenter` 与独立 `Checker` 池），同时覆盖尚无初始工作流的从零冷启动构建与已有 `#0` 工作流目录（`workflow.py`、同级 `.py` 模块、`prompts/` 及 `knowledge_base/`）的持续演进：

1. 非阻塞监督审校与工作流设计重构并行：`Designer` 专职在隔离候选目录（`workspaces/<id>-<name>/`）中从零构建首版 `v1`（`#0`）或按单重构上游机制，扫除调用链影响面与全量对称路径，通过 `<5s` 确定性预检与历史反事实回放（`preflight_workflow_directory`），并在每次修改工作流代码时自动归档历史版本快照与补丁（`explorations/<id>-<name>/archive/rev-<k>/` 与 `workspace.patch`）；异构家族优先且不直接改写候选代码的 `Supervisor` 通过 `inspect_session_trajectories` 在首波早期穿透查阅实时轨迹与模块代码，全权负责内层工作流运行管控（`manage_inner_session`：`start`、`steer` 修改配额与推送提醒、`hot_switch`、`resume`、`relaunch_with_reference`、`stop`）、向 `Designer` 异步派发 `DesignOrder`，并兼任切入前代码审校（`review_workflow_candidate`）与实跑后 `mature` 结算验收。
2. 全生命周期切换、历史工作流归档与目录开箱即用：通过审校的候选工作流可按改动深度执行在线 `hot_switch`（自动将内层原先运行的工作流归档至 `runtime/workflow_archive/`，在途分支按启动版本收口，异常毫秒级自动回退）、排空在途实验后 `resume` 重载（`forersi resume --detach --workflow <dir>`）或带历史引用继承重开 `relaunch_with_reference`（`--detach --reference`），并在主路径与对称场景全部验证零复发后晋升为 `mature`——可直接通过 `forersi --workflow <dir>` 独立复用。

### 基础设施层：演进底层基础设施

当工作流演进沉淀出跨工作流通用的机制，或需要底层提供新的能力支撑时，演进进入基础设施层，由人类与 Agent 共同改进 ForeRSI 自身：

1. 扩展底层模块：围绕多 Agent 调度、跨工具协作、工作区管理与知识存储等底层职责补齐通用基础能力，避免在各个工作流里重复造轮子。
2. 再工程化与人类确认：去掉探索试验阶段的临时拼凑代码，将验证有效的机制收敛为清晰好维护的工程实现，经人类确认后合入主干，向上扩展并简化工作流设计。

## 内置与自定义工作流

- `default`（默认通用工作流）：面向通用软件工程、算法研发与科学探索任务的五角色闭环工作流。
- `inference`（定制化推理工作流）：围绕“一个模型 × 一个芯片 × 一个特定集群负载状态，交付一套极致定制化推理代码”的理念构建。通用推理框架为兼容数百种模型、硬件与部署拓扑，在热路径上保留了大量动态分发、兼容分支与保守分块开销；`inference` 在启动阶段锁定目标模型的精确层结构、芯片微架构与实机互连拓扑以及目标并发与请求负载分布，深入算子融合、CUDA Graph、KV/循环状态池、调度与集合通信剥离冗余通用层，并将多路验证有效的分支持续合并收敛为一套完整可交付的定制推理代码与启动配置。
- `meta-default`（默认通用元工作流）：移除任务层 `Explorer`、`Experimenter` 与独立 `Checker` 池，由 `Coordinator`、`Designer`、`Supervisor` 组成的高推理强度三角色元工作流，负责从零设计首版工作流或持续演进已有 `#0` 工作流、对第一层会话执行持续穿透监督与全生命周期管控（`start`、`steer`、`hot_switch`、`resume`、`relaunch_with_reference`、`stop`）、完成 `<5s` 确定性预检与历史回放、自动归档每次修改前后的工作流代码，并验证交付可直接复用的 `mature` 工作流目录（亦可按领域继承派生 `meta-<domain>` 专用元工作流）。
- 自定义与演进工作流目录：向 `--workflow` 直接传入任意包含 `workflow.py`（及可选同级 `.py` 模块、`prompts/`、`knowledge_base/`）的工作流目录、`<file.py>[:ClassName]` 或 `module:ClassName`——包括工作流演进产出的 `mature` 目录（`workspaces/<id>-<name>/`），架构设计与扩展方法见[自定义工作流](docs/workflows_zh.md)。

## 文档导航

可浏览[文档索引](docs/README_zh.md)或直接查阅对应指南：

| 文档 | 内容说明 |
| --- | --- |
| [用户指南](docs/guide_zh.md) | 任务编写规范、可选 harness（`pi`、`codex`、`claude`、`agy`）、运行中调整团队、查看 `Work progress` 与 `report.md` |
| [CLI 参考](docs/cli_zh.md) | 命令语法、`list` 状态说明、启动与日志选项、退出状态码及会话目录结构 |
| [自定义工作流](docs/workflows_zh.md) | 编写与注册自定义 RSI 工作流、角色定义、调度子流程与 MCP 工具 |
| [示例任务](tasks/README_zh.md) | 可直接通过 `--task` 启动的推理优化任务示例 |
| [贡献指南](CONTRIBUTING_zh.md) | 本地源码开发、pre-commit 检查、发行包构建与 Pull Request 规范 |

## 参与贡献

欢迎提交代码、文档与问题反馈。本地构建前置条件、验证方式与提交规范见[贡献指南](CONTRIBUTING_zh.md)，感谢所有[贡献者](https://github.com/shiweijiezero/fore-rsi/graphs/contributors)。

## 许可证

[Apache License 2.0](LICENSE)。
