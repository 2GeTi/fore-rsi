# 工作流架构与自定义扩展

[English](workflows.md) | 简体中文

ForeRSI 将团队编排逻辑与底层原生 Agent CLI、会话存储解耦。工作流负责定义团队角色、工作组协作关系、推进各阶段的 MCP 工具以及结束条件。你可以直接使用内置的 `default` 工作流，也可以通过 `fore_rsi` 公开 SDK 用 Python 编写自定义工作流。

日常任务编写与会话操作请参见[用户指南](guide_zh.md)，命令行参数与会话管理子命令请参见 [CLI 参考](cli_zh.md)。

## 架构概览

每个 ForeRSI 会话由三个相互独立的层次协同驱动，工作流作者只需编写 Python 编排逻辑，无需处理特定 CLI 的进程控制或对话存储细节。

| 层次 | 核心类型与模块 | 职责边界 |
| --- | --- | --- |
| 工作流编排层 | `BaseWorkflow`、`WorkflowRunner`、`Workgroups`、`Workgroup`、`AgentScheduler`、`BaseAgent`、`ForkSnapshot`、`ExpectedToolCalls`、`register_agent_tool` | 管理角色注册、按配额项解耦的后端/模型/推理强度并发上限、工作组生命周期、成员间消息传递、按步骤校验的 MCP 工具提交以及工作流运行状态。 |
| 原生 Agent 运行时 | `AgentRuntime` 各后端实现（`pi`、`codex`、`claude`、`antigravity`）、`ToolMcpHost` | 检查并准备所选 CLI 与登录凭据，在内置终端（`fore-rsi-terminal`）中分配独立窗格，挂载单成员专属的本地回环 MCP 端点，投递排队消息或实时引导消息，检测轮次结束，并执行原生会话分叉（fork）。 |
| 会话存储与视图 | `Task`、`ExplorationPool`、`ExperimentReport`、`WatchdogReports`、`write_task_report`、`Work progress` 终端界面 | 在 `<cache-dir>/workflows/<session>/` 下持久化 `workflow.json`、任务版本历史、SQLite 探索谱系图、单条目 Markdown 记录、实时更新的 `report.md` 汇总表与趋势图，以及交互式进度界面。 |

### 生命周期归属

`WorkflowRunner` 负责管理 `BaseWorkflow` 实例外层的会话生命周期：

1. 校验会话目录（`<cache-dir>/workflows/<session>/`），写入记录主机进程身份与 `WorkflowState.RUNNING` 状态的 `workflow.json`。
2. 启动 `workflow.tool_mcp_host.serve()`，在 `127.0.0.1` 随机端口开启本地 HTTP 路由，为每个活跃 Agent 挂载互不干扰的 MCP 工具端点。
3. 调用 `await workflow.run(workspace_id)`：在 `self.subflow_tasks` 任务组中运行 `run_workflow(workspace_id)`，退出前执行 `close_workflow()`，并在清理阶段统一关闭所有工作组成员。
4. 将最终 `WorkflowState`（`completed`、`stopped` 或 `failed`）写回 `workflow.json`。

在工作流内部，`AgentScheduler` 按角色配额（`AgentAllocation`）准入并发请求，并按序分配成员名称（如 `explorer-1`、`checker-1`）。每个 `BaseAgent` 实例除挂载角色专属工具外，还会自动获得三个团队通信工具：`list_team_members`、`send_team_message` 与 `read_team_messages`。当成员完成共享上下文调研并进入静止状态后，调用 `await agent.snapshot_fork_source()` 可生成不可变的 `ForkSnapshot` 供子工作组分叉复用，同时该成员可在原终端窗格内继续后续工作。

## 内置 Default 工作流

`DefaultWorkflow`（`workflow_name = "default"`）围绕五个角色实现了通用的递归自我改进闭环。

### 角色职责与工作组布局

| 角色 | 工作组归属 | 核心职责 | 角色专属 MCP 工具 |
| --- | --- | --- | --- |
| `Coordinator` | `global` 工作组（入口 Agent，接收 CLI `--model` 与 `--effort` 参数） | 将 `--task` 文件或用户的实时对话解析为结构化 `TaskSubmission` 任务版本，更新角色配额与资源预算，暂停、停止或恢复会话，下发用户追加的探索方向，并转交外部实验报告或资源清理确认。 | `submit_task`、`resume_workflow`、`stop_workflow`、`request_exploration_direction`、`relay_experiment_result`、`confirm_experiment_cleanup` |
| `Explorer` | 在探索工作组中与 `Checker` 一对一配对（`workgroup-1` 先负责基线 `#0`） | `workgroup-1` 研读目标仓库、登记带规范 `target_metrics` 的基线 `#0`、生成 `ForkSnapshot` 供并行工作组立即分叉，并在 `#0` 评测完成后结项（若基线命令有误可原地修正重试）后继续常规探索轮次；所有探索工作组提出方向、在 `code/` 下的隔离工作树中编码实现、按 `micro` -> `probe` -> `full` 分层编排实验并通过 `advance_experiment` 原地升档，最终依据实测证据总结结论。 | `submit_exploration_item`、`report_no_viable_direction`、`submit_exploration_update`、`submit_next_action` |
| `Checker` | 在每个探索工作组中与 `Explorer` 一对一配对 | 审查基线 `#0` 配置、方向提案、代码改动与分层 `experiment_tier` 实验方案、轮次实质进展、分支结束申请，以及是否满足全局 `stop_conditions` 停止条件。 | `submit_direction_check`、`submit_exploration_check`、`submit_progress_check`、`submit_finish_check` |
| `Experimenter` | 每位常驻成员独占一个工作组 | 常驻 `Experimenter` 研读部署与评测链路并按后端生成 `ForkSnapshot` 供队友分叉复用，从共享的 `experiment_resources.units` 资源池按实验动态租用资源单元（结合 `required_units` 防饿死攒卡），按优先级执行获批 `experiment_commands`（基线 `#0` 与中断续跑置顶，其后按带防饥饿上限的 `micro` < `probe` < `full` 快车道调度），支持在无资源冲突时后台并行挂载多项实验并按进程退出或定时提醒巡检状态，确认清理后写入 `experiment_report.json` 并自动归还资源。 | `set_experiment_resources`、`track_experiment`、`list_experiments`、`submit_experiment_report` |
| `Watchdog` | 独立的 `watchdog` 工作组 | 按 `watchdog_interval_seconds` 周期唤醒，审查成员对话记录与 `ExplorationPool` 进展，通过 `send_team_message` 提醒停滞或偏离目标的成员，并发布巡查报告。 | `submit_watchdog_report` |

### 执行流程

```mermaid
flowchart TD
    Start["Coordinator 发布 TaskRevision (submit_task)"] --> Seed["workgroup-1 研读代码库并登记基线 #0"]
    Seed --> BaseCheck{"Checker 静态审查 #0 配置"}
    BaseCheck -->|"退回修改"| Seed
    BaseCheck -->|"通过"| Snap1["生成 ForkSnapshot v1 (并行工作组立即分叉)"]
    Snap1 --> Fork["并行 Explorer + Checker 工作组提出探索方向"]
    Snap1 -->|"含基线实验命令"| BaseExp["基线 #0 置顶加入 Experimenter 队列"]
    BaseExp --> BaseConclude{"workgroup-1 结项基线 #0"}
    BaseConclude -->|"命令报错 (retry_experiment)"| Seed
    BaseConclude -->|"基线定稿"| Snap2["#0 标记 mature，刷新 ForkSnapshot v2，workgroup-1 继续探索"]
    Snap2 --> Propose
    Fork --> Propose["Explorer 提出方向并申领 code/ 下的独立工作树"]
    Propose --> DirCheck{"Checker 审查方向提案"}
    DirCheck -->|"驳回（仍有剩余尝试次数）"| Propose
    DirCheck -->|"通过"| Implement["Explorer 完成实现并提交更新"]
    Implement --> ImplCheck{"Checker 审查代码实现与实验方案"}
    ImplCheck -->|"退回修改"| Implement
    ImplCheck -->|"通过（无需实验命令）"| Conclude["Explorer 分析结果并提交下一步动作"]
    ImplCheck -->|"通过（含实验命令）"| ExpQueue["Experimenter 池动态租用共享资源并执行命令"]
    ExpQueue --> ExpReport["Experimenter 写入 experiment_report.json 并确认清理"]
    ExpReport --> Pool["ExplorationPool 更新 SQLite、progress.md 与 exploration_record.md"]
    Pool --> Report["DefaultWorkflow 刷新 report.md 与趋势图表"]
    Pool --> Conclude
    Conclude --> NextStep{"升档复测、继续深化、新轮次或结束"}
    NextStep -->|"原地升档 (advance_experiment)"| Implement
    NextStep -->|"下一轮探索"| Propose
    NextStep -->|"分支结束"| Done["释放工作组槽位或补充新分支"]
    Start --> Watchdog["Watchdog 定期巡查对话记录与探索池"]
```

内置工作流按四个协同阶段运行：

1. 任务发布与动态修订：`CoordinatorAgent` 在 `global` 工作组启动。一旦 `submit_task` 发布首个 `TaskRevision`（`task_revision_1.json`）并在 `AgentScheduler` 中写入角色配额，工作流立即并发启动探索、实验、Watchdog 巡查与报告生成子流程。后续修订若改动了任务需求或约束，会通过 `mode="steer"` 实时引导正在运行的成员；若仅调整配额、资源池或时间预算，则写入成员收件箱供下一轮读取，避免中断在途实验。
2. 非阻塞基线闭环、弹性递补与并行探索：`ExplorationSubflow` 先启动 `workgroup-1`（`Explorer` + `Checker`）研读代码库，在 `<session>/code/` 下准备未修改的基线工作树，向 `ExplorationPool` 注册包含常规评测 `experiment_commands` 与规范 `target_metrics` 的基线 `#0`，并执行 `Checker` 静态审查。静态审查一通过，`workgroup-1` 立即调用 `snapshot_fork_source()` 生成 `ForkSnapshot` 并将 `#0` 置顶送入 `ExperimentSubflow`，使其余探索工作组无需等待 `#0` 的 GPU 实测即可立即分叉并基于 `#0` 的只读工作树并行推进候选开发。每当探索工作组进入实验等待期且 `ExperimentSubflow` 队列仍有背压余量时，其空闲窗格按需懒休眠释放槽位，由递补工作组补位以保持全部 `Explorer` 配额满载工作；当实验结果返回时，`ExplorationSubflow` 直接沿用既有队列顺序（`exploration_items_ready_for_analysis` 优先于 `resumed_rounds` 与 `directions_to_select`），在 `select_direction` 提案前边界协作式抢占方向选择工作组（优先让等待选向锁或最晚启动的递补组让位），绝不打断在途编码回合。待 `#0` 实验结束后，`workgroup-1` 对 `#0` 结项：若因命令或参数失误报错则通过 `retry_experiment` 原地修正并置顶重测；基线有效或确认属实后将 `#0` 标记为 `mature`，刷新带完整基线数据的 `ForkSnapshot`、通知在途同伴，并在原窗格直接进入后续候选轮次。
3. 分层推进、共享池动态租约与多路并发实验：候选实验按 `micro`（免起完整服务的独立算子或模块正确性与微基准验证）、`probe`（单并发或短时窗服务探路）与 `full`（与 `#0` 同口径的完整端到端验收）三级递进。当 `micro` 或 `probe` 筛查展现出明确正向信号时，`Explorer` 可选择 `advance_experiment` 将当前报告归档为 `experiment_report.stage-<k>-<tier>.json`，并在同一谱系节点原地升档至 `probe` 或 `full`；仅 `full` 评测可记录 `valid` 正式指标并解锁 `publish: true`、`adopted_conditions` 及全任务 `stop_conditions`。`experiment_resources.units` 统一保存在全队共享空闲池中并按单个实验动态租用：调度器结合候选声明的 `required_units` 为多卡作业执行防饿死攒卡，成员可通过 `set_experiment_resources` 直接从空闲池扩缩当前实验租约而无需消息协商，并在 `submit_experiment_report` 确认 `resources_released: true` 后自动归还资源。常驻 `Experimenter` 在置顶执行 `#0` 与中断续跑任务后按带防饥饿上限的快车道优先级（`micro` 优先于 `probe` 优先于 `full`）领单评测；耗时评测可在后台隔离启动后调用 `track_experiment`（`state="running"`）立即结束启动轮次以并行承接后续实验（全队在途实验占满所需容量时则通过 `state="waiting_for_capacity"` 归还预租单元并排队攒卡），工作流会在受跟踪本地进程退出或定时巡检到期时自动唤醒成员检查进展（也可随时调用 `list_experiments` 查询状态）。确认资源释放后，原探索工作组被唤醒继续分析（仅当带有效指标的候选早于 `#0` 跑完时在结项前短暂等待 `#0` 定稿）。
4. 谱系存储、实时报告与巡查监督：`ExplorationPool` 的每次写入都会在同一事务中更新 `exploration_pool/exploration_status.sqlite3` 以及对应条目的 `progress.md` 和 `exploration_record.md`，同时触发 `DefaultWorkflow` 重新渲染 `report.md`、CSV 数据表与 `figures/progress/` 下的进度图表（单次 `micro`/`probe` 的 `reference` 筛查数据保留在节点自身记录中，避免污染全局横向对比表与趋势图）。与此同时，`WatchdogAgent` 定期检查各成员原生对话文件与探索记录，向相关成员发送提醒并在 `watchdog_reports/` 下归档巡查报告。

## 构建自定义工作流

自定义工作流直接复用与 `DefaultWorkflow` 相同的调度器、终端窗格管理与 MCP 工具底座，所需公开类型均可从顶层包 `fore_rsi` 导入。

### 完整示例：迭代式代码审查工作流

在项目目录下新建 `review_workflow.py`。该工作流启动交互式入口角色 `Author` 与审查工作组 `Reviewer`，由 `Reviewer` 检查工作区改动并反馈修改意见，循环迭代直至审查通过或达到 `--max-attempts` 上限。

```python
import asyncio
from pathlib import Path
from typing import Literal
from fore_rsi import (
    AgentConfig, BaseAgent, BaseWorkflow, ExpectedToolCalls,
    Workgroup, WorkflowConfig, WorkflowState, register_agent_tool,
)


async def submit_draft(summary: str, *, author: "AuthorAgent") -> dict[str, object]:
    """Submit a summary of the current workspace changes for review."""
    if author.active_step_calls is not None:
        author.require_tool_submission("submit_draft")
    author.latest_summary = summary
    author.draft_ready.set()
    return {"submitted": True}


async def submit_verdict(approved: bool, summary: str, *, reviewer: "ReviewerAgent") -> dict[str, object]:
    """Record whether the reviewed changes are approved and summarize findings."""
    reviewer.require_tool_submission("submit_verdict")
    reviewer.verdict = (approved, summary)
    return {"approved": approved}


class AuthorAgent(BaseAgent):
    role_name = "Author"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.draft_ready = asyncio.Event()
        self.latest_summary = ""
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_draft, author=self)])
        self.system_prompt = "You are the Author. Implement the request or review feedback, then call submit_draft with a concise summary."

    async def revise(self, prompt: str) -> bool:
        self.draft_ready.clear()
        return await self.request_submission(prompt, ExpectedToolCalls(step="draft", tools=frozenset({"submit_draft"})))


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.verdict: tuple[bool, str] | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_verdict, reviewer=self)])
        self.system_prompt = "You are the Reviewer. Inspect the workspace diff and tests, then call submit_verdict with your decision."

    async def review(self, summary: str) -> tuple[bool, str] | None:
        self.verdict = None
        prompt = f"Review the current workspace changes.\n\nAuthor summary:\n{summary}"
        ok = await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))
        return self.verdict if ok else None


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {AuthorAgent.role_name: AuthorAgent, ReviewerAgent.role_name: ReviewerAgent}

    def __init__(self, config: WorkflowConfig, session_directory: Path) -> None:
        super().__init__(config, session_directory)
        self.review_log = session_directory / "latest_review.md"

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))
        reviewer = review_group.member(ReviewerAgent)
        if self.config.task is not None:
            if not await author.revise(f"Implement the task in {self.config.task} and call submit_draft."):
                return WorkflowState.STOPPED
        else:
            await author.draft_ready.wait()

        for _ in range(self.config.max_attempts):
            verdict = await reviewer.review(author.latest_summary)
            if verdict is None:
                return WorkflowState.STOPPED
            approved, summary = verdict
            self.review_log.write_text(summary + "\n", encoding="utf-8")
            if approved:
                return None
            if not await author.revise(f"Address this review feedback and call submit_draft:\n\n{summary}"):
                return WorkflowState.STOPPED
        return WorkflowState.STOPPED
```

### 分步实现说明

#### 1. 定义异步 MCP 角色工具

角色工具是返回 `dict[str, object]` 的 `async def` 函数，MCP 服务器会根据函数签名与文档字符串自动生成输入 Schema：

- 模型可见参数声明为带类型注解的普通参数（如 `approved: bool`、`summary: str`），工作流内部依赖声明为仅限关键字参数（如 `*, reviewer: "ReviewerAgent"`）。
- 在实例化角色时使用 `register_agent_tool(submit_verdict, reviewer=self)` 绑定内部依赖。该函数会从公开签名中剔除已绑定参数，使模型仅看到业务入参。
- 由工作流步骤驱动的工具应在入口处调用 `agent.require_tool_submission("submit_verdict")`，拒绝非当前步骤的误调或同一轮次内的重复提交。若需返回可由模型当轮修正的业务校验错误，请从 `mcp.server.mcpserver.exceptions` 抛出 `ToolError`。
- 若入口 Agent 的工具既可在人工自由对话轮次中触发，也可在工作流步骤中触发（例如未传 `--task` 时的 `submit_draft`），可先判断 `if author.active_step_calls is not None:` 再执行 `require_tool_submission`。

#### 2. 继承 `BaseAgent` 定义角色

每个角色继承 `BaseAgent` 并声明类属性 `role_name`：

- 保持与调度器一致的构造函数签名：`AgentScheduler.create_agent` 会以 `agent_class(agent_name, workgroup, config, workflow=workflow)` 创建实例，因此子类 `__init__` 必须接收 `(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: MyWorkflow)`，并将绑定后的 `tools` 传给 `super().__init__(...)`。
- 在 `__init__` 内设置 `self.system_prompt`。调度器在构造实例后会立即启动原生终端窗格，并将 `self.system_prompt` 传给 `agent_runtime.start(...)`。
- 使用 `await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))` 发起受控轮次。当多个候选工具任选其一即可完成步骤时，将 `ExpectedToolCalls` 的 `require_all` 设为 `False`；若补交重试不应重复执行耗时副作用，可通过 `retry_prompt` 指定仅提交结果的提示词。

#### 3. 继承 `BaseWorkflow` 编排流程

每个工作流继承 `BaseWorkflow`：

- 定义非空的 `workflow_name`，并在 `agent_roles = {Role.role_name: Role, ...}` 中登记所有角色类。`BaseWorkflow.__init__` 会将 `agent_roles` 交给 `AgentScheduler`，为每个角色初始化 `1` 个默认并发槽位；运行期如需动态调整模型或并发配额，可使用 `async with self.agent_scheduler.role_quota_update(allocations):`。
- 使用 `await self.start_entry_agent(AuthorAgent, workspace_id)` 启动面向用户的主入口 Agent，自动应用 CLI 传入的 `--model` 与 `--effort` 并将焦点切至该窗格。
- 使用 `await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))` 创建其他工作组并启动成员；如需从已调用 `await agent.snapshot_fork_source()` 生成的不可变 `ForkSnapshot` 分叉，传入 `fork_source=snapshot` 即可。
- `run_workflow` 正常完成时返回 `None`（记为 `WorkflowState.COMPLETED`），因停止条件或达到尝试上限提前终止时返回 `WorkflowState.STOPPED`。`BaseWorkflow.run` 会在退出时自动等待 `self.subflow_tasks` 中的后台协程结束并关闭全部工作组。

## 运行与打包自定义工作流

开发调试阶段可直接通过模块路径加载工作流，正式分发时可通过 Python 包入口点注册简短名称。

### 本地模块直接运行

在包含 `review_workflow.py` 的目录（或项目根目录）下，向 `--workflow` 传入 `module:ClassName`：

```bash
fore-rsi --session review-1 --workflow review_workflow:ReviewWorkflow
```

ForeRSI 会将当前工作目录与 Git 仓库根目录加入 `sys.path`，在创建终端或会话目录前校验 `ReviewWorkflow` 是否为带有非空 `workflow_name` 的具体 `BaseWorkflow` 子类，完成 `--harness` 凭据检查后打开终端工作区。若同时传入 `--task task.md`，`AuthorAgent` 会直接读取任务文件开始工作，无需等待手动输入。

### 通过 Python 包插件分发

若要在任意目录按名称调用自定义工作流，可在发布包的 `pyproject.toml` 中注册 `fore_rsi.workflows` 入口点：

```toml
[project.entry-points."fore_rsi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

将该包安装到 `fore-rsi` 所在的运行环境后（例如执行 `uv tool install --python 3.13 --with ./my-package fore-rsi`，或在共用虚拟环境中执行 `pip install -e ./my-package`），即可直接通过注册名称启动：

```bash
fore-rsi --session review-1 --workflow code-review
```

## 复用谱系存储与 DefaultWorkflow

自定义工作流可以按需复用内置的数据存储、报告生成与默认工作流实现：

- 扩展 `DefaultWorkflow`：从 `fore_rsi` 导入并继承 `DefaultWorkflow`，即可保留完整的五角色 RSI 闭环，同时替换 `agent_roles`、定制领域提示词，或重写 `run_workflow` 与 `close_workflow` 钩子。
- 在自定义 `BaseWorkflow` 中接入 `Work progress` 与 `report.md`：可从 `fore_rsi.workflow_runtimes` 导入 `ExplorationPool`、`ExplorationItem`、`Task`、`ExperimentReport` 与 `WatchdogReports`，并从 `fore_rsi.reporting.task_report` 导入 `write_task_report`。由于内置 `Work progress` 界面直接读取 `self.session_directory` 下的 `exploration_pool/exploration_status.sqlite3`、`task_stop.json` 与 `watchdog_reports/published.json`，任何向 `ExplorationPool` 和 `WatchdogReports` 写入记录的自定义工作流，在重新执行 `fore-rsi --session <name>` 时都能直接使用交互式谱系图、指标对比与巡查报告视图。
