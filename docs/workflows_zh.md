<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 自定义工作流

[English](workflows.md) | 简体中文

ForeRSI 的工作流就是普通的 Python 类。你可以直接在命令行运行内置工作流，也可以继承 `BaseWorkflow` 编写自己的多角色协作循环。

日常会话操作见[用户指南](guide_zh.md)与 [CLI 参考](cli_zh.md)。

## 内置工作流导航

命令行省略 `--workflow` 时默认启动 `rsi-default`，自动托管内层任务会话（也可通过 `--attach-inner <会话>` 接管跑到一半的底层任务会话），并在出现共性流程瓶颈时在线演进工作流。需要单层直接运行任务时，传入 `--workflow task-default` 或 `--workflow task-inference`。

每个内置工作流都在 `workflow.py` 同目录下维护一份 `README.md`，说明角色分工、目录约定与扩展点：

| 所属层 | `--workflow` 参数 | 作用 | 说明文档 |
| --- | --- | --- | --- |
| 工作流层 | `rsi-default` | 默认入口工作流，托管并诊断真实任务运行记录，在线演进与热切换工作流 | [rsi/default/README.md](../src/forersi/workflows/rsi/default/README.md) |
| 任务层 | `task-default` | 单层直接运行的多分支探索、实验评测与独立审查晋级 | [task/default/README.md](../src/forersi/workflows/task/default/README.md) |
| 任务层 | `task-inference` | 单层直接运行的显卡瓶颈分析与大模型推理服务优化 | [task/inference/README.md](../src/forersi/workflows/task/inference/README.md) |
| 基础设施层 | `forersi-maintain` | 在独立 Git 工作树中演进 ForeRSI 运行时、终端与文档 | [maintain/default/README.md](../src/forersi/workflows/maintain/default/README.md) |
| 通用子工作流 | `sidecar-checker` | 在全新会话中审查基线、历史导入与候选晋级 | [sidecar/checker/README.md](../src/forersi/workflows/sidecar/checker/README.md) |
| 通用子工作流 | `sidecar-watchdog` | 执行轻量增量熔断巡检与周期战略反思，纠偏或秒级重置偏航槽位 | [sidecar/watchdog/README.md](../src/forersi/workflows/sidecar/watchdog/README.md) |
| 通用子工作流 | `sidecar-knowledge-live` | 在任务运行期间按结算批次整理实证卡片并异步主动拓荒盲区，写入 `<session>/knowledge/` | [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md) |
| 通用子工作流 | `sidecar-knowledge-distill` | 从 `--reference` 历史会话提炼可迁移机制与边界，合入持久知识包 | [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md) |
| 通用子工作流 | `sidecar-knowledge-survey` | 交叉核验外部开源仓库、完整论文与 Issue 历史，构建领域知识包 | [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md) |

## 工作流怎么跑起来

一个工作流通过三个核心部件调度底层的原生 Agent CLI：

```text
BaseWorkflow（异步 Python 主循环）
  |-- agent.ask(prompt, DraftSubmission) --> Workgroup 中的 BaseAgent（自带终端与文件工具）
  |<-- 校验通过的 Pydantic 对象 ------------ 调用 submit_draft MCP 工具结束本轮
```

- `BaseWorkflow`：在异步 Python 中控制全局节奏，决定何时启动角色、下一轮发什么指令、何时结束会话。
- `Workgroup`：把一组角色编入同一工作组，统一管理终端窗格、`runtime/messages/` 消息板与点对点 `scope="member"` 收件箱投递、成员身份持久化以及成组回收。代码隔离则按需交给独立目录或 `ExplorationPool` 检出路径。
- `step_models`：绑定在 `BaseAgent` 上的 Pydantic 数据模型。每轮执行时，ForeRSI 自动把目标模型暴露为本地回环 MCP 工具，校验提交字段并把类型化结果返回给 `await agent.ask(...)`。

## 编写并运行第一个工作流

将下面的代码保存为 `review_workflow.py`。它启动一个 `Author` 负责写代码、一个 `Reviewer` 负责检查改动，循环推进直到审查通过：

```python
from typing import ClassVar, Literal
from pydantic import BaseModel
from forersi import AgentConfig, BaseAgent, BaseWorkflow, Workgroup, WorkflowState


class DraftSubmission(BaseModel):
    tool_name: ClassVar[str] = "submit_draft"
    summary: str


class VerdictDecision(BaseModel):
    tool_name: ClassVar[str] = "submit_verdict"
    approved: bool
    summary: str


class AuthorAgent(BaseAgent):
    role_name = "Author"
    step_models = (DraftSubmission,)

    def __init__(
        self,
        name: str,
        workgroup: Workgroup,
        config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        super().__init__(name, workgroup, config, workflow=workflow)
        self.system_prompt = (
            "Implement the request or review feedback, then call submit_draft."
        )


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"
    activity_kind = "reviewing"
    step_models = (VerdictDecision,)

    def __init__(
        self,
        name: str,
        workgroup: Workgroup,
        config: AgentConfig,
        *,
        workflow: "ReviewWorkflow",
    ) -> None:
        super().__init__(name, workgroup, config, workflow=workflow)
        self.system_prompt = (
            "Inspect the workspace diff and tests, then call submit_verdict."
        )


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {
        AuthorAgent.role_name: AuthorAgent,
        ReviewerAgent.role_name: ReviewerAgent,
    }

    async def run_workflow(
        self, workspace_id: str
    ) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(
            workspace_id=workspace_id, agents=(ReviewerAgent,)
        )
        reviewer = review_group.member(ReviewerAgent)
        task_text = self.config.task or "the user request"
        prompt = f"Implement {task_text} and call submit_draft."
        review_log = self.session_directory / "latest_review.md"

        for _ in range(self.config.max_attempts):
            draft = await author.ask(prompt, DraftSubmission, allow_incomplete=True)
            if draft is None:
                return WorkflowState.STOPPED
            verdict = await reviewer.ask(
                f"Review the workspace changes.\n\nAuthor summary:\n{draft.summary}",
                VerdictDecision,
                allow_incomplete=True,
            )
            if verdict is None:
                return WorkflowState.STOPPED
            review_log.write_text(verdict.summary + "\n", encoding="utf-8")
            if verdict.approved:
                return None
            prompt = (
                "Address this review feedback and call submit_draft:\n\n"
                f"{verdict.summary}"
            )
        return WorkflowState.STOPPED
```

在同目录下把 `模块名:类名`（或文件路径）传给 `--workflow` 即可启动：

```bash
forersi --session review-1 --workflow review_workflow:ReviewWorkflow --task task.md
```

启动后终端会打开工作区并聚焦 Author 窗格；Author 提交初稿后，Reviewer 在后台接手检查。Reviewer 批准后，`run_workflow` 返回 `None`，会话结束并标为已完成。若返回 `WorkflowState.STOPPED`，会话会保存断点，之后可用 `forersi resume` 接着跑。

定义 `BaseAgent` 子类时还可以声明 `activity_kind`（默认为 `"working"`），让进展图表按职责自动排列和着色成员活动泳道，无需硬编码角色名称：

| `activity_kind` | 常见职责 |
| --- | --- |
| `coordinating` | 任务解析、团队编排与收尾汇总 |
| `supervising` | 外层工作流诊断与在线热替换演进 |
| `working` | 编码实现、方案探索与起草（默认） |
| `measuring` | 实验执行与基准评测窗口 |
| `reviewing` | 独立审查与晋升核验 |
| `oversight` | 异常唤醒巡检与熔断纠偏 |

## 添加自定义 MCP 工具

各个角色自带原生的命令行和文件读写工具，改代码、跑测试直接用原生工具即可。只有当角色需要在回合中提交结构化数据或修改工作流状态时，才需要注册 MCP 工具。

`step_models` 适合每轮末尾提交一次的场景；如果希望角色在同一轮里按需多次调用某个工具，用 `register_agent_tool` 绑定异步函数：

```python
from forersi import register_agent_tool
from mcp.server.mcpserver.exceptions import ToolError


async def record_note(note: str, *, author: AuthorAgent) -> dict[str, object]:
    if not note.strip():
        raise ToolError("Provide a non-empty note.")
    author.notes.append(note.strip())
    return {"recorded": True, "count": len(author.notes)}


# 在 AuthorAgent.__init__ 中传入 tools：
self.notes: list[str] = []
super().__init__(
    name,
    workgroup,
    config,
    workflow=workflow,
    tools=[register_agent_tool(record_note, author=self)],
)
```

传入 `register_agent_tool` 的关键字参数（如 `author=self`）留在 Python 进程内，模型看到的工具参数只有 `note: str`。参数不符合要求时抛出 `ToolError`，模型会在同一轮内看到原因并修正重试；处理函数内的常规校验、查找或文件读写异常也会自动保留类型与提示转为工具错误返回。

## 文件写到哪里

`BaseWorkflow` 提供三个清理周期不同的目录：

- `self.session_directory`：面向用户的报告和最终产物，位于 `<output-dir>/<session>/`。
- `self.workflow_runtime_directory`：工作流内部断点文件，位于 `<session>/runtime/workflow/`（同级会话隔离的 `self.research_directory` 位于 `<session>/runtime/research/{literature,repos}`，存放本场下载的外部论文原文与克隆代码仓，随会话删除自动清理）。
- `self.shared_cache`：跨会话复用的重型宿主机基建缓存（`SharedCache.envs_dir` 虚拟环境、模型权重、数据集、`SharedCache.workflow_dir(name)` 编译/JIT 缓存，以及断网模式可选预置目录）。运行 `forersi delete` 只删除会话与隔离工作目录，保留 `self.shared_cache`。

默认情况下，各角色终端在 ForeRSI 状态目录下的独立 `self.agent_working_directory` 启动，避免外层仓库的 `AGENTS.md` 或 `CLAUDE.md` 混入任务上下文，而 `self.working_directory` 保留宿主启动目录。只有工作流本身用于维护启动仓库并继承其规则时（如 `forersi-maintain`），才设置 `binds_launch_repository_cwd = True`。

跨工作组传递长篇评测结果或代码改动时，把内容写进磁盘文件并在下一轮传路径，不要粘贴整段聊天记录。回环 MCP 工具、`delegate_subagent` 与 Pi 原生钩子会自动折叠超过 16 KB 的输出，并将完整原始日志保存到 `<session>/runtime/tool_outputs/`（保留最多 128 个文件或 64 MB）；Codex、Claude Code 与 Antigravity 配合各自原生 CLI 的终端限长。

### 上下文压缩与席位换班

工作单元在干净边界结清时，调用 `await author.rotate_conversation_if_needed()`（池化席位调用 `retire_agent_onto_successor_seat`）。ForeRSI 满 512K Token 自动压缩，在未压缩和第 1 次压缩后保留热对话窗口以命中 KV 缓存，绝不因 TTL 过期中途切窗。

只有满 2 次自动压缩且上下文回涨达到 55% 水位时，席位才会带着无损原始档案切换到 `-2`、`-3` 继任席位。席位换班与候选方案未采纳完全解耦，活跃节点、工作树与在途实验始终绑定逻辑席位名。

首轮、55% 水位换班、跨模型配额切换与任务更新这些锚点回合会投递小于 12 KB 且前缀稳定的单一信息源简报。同模型原地换号与 `preempt_steer` 保持在途会话不重注 `Turn1Briefing`，`Checker` 始终保持零历史白纸，`kick_and_respawn` 隔离偏航推理：

| 切换时机 | `<session>/runtime/` 下的持久化档案 | 自动继承内容 |
| --- | --- | --- |
| 同窗自动压缩（未满 2 次或回涨不足 55%） | `harnesses/` 下本班完整原始记录 + `workflow/heritage/<workgroup>--<seat_base>_index.md` | 不改系统前缀、保留 KV 缓存；下回合队尾自然语言提示其重读本班一手原文、`operator_intent.md` 与当前工作记录 |
| 满 2 次压缩后 55% 水位换班与跨模型配额切换 | `harnesses/` 下最近 3 班原始记录、`workflow/heritage/<workgroup>--<seat_base>_index.md`、`registers/<seat>.md` | 直读最近 3 班完整无损原始对话档案，按目录索引翻阅更早班次，配合完整席位工作记录（含底部受保护持久手记）与小于 12 KB 的现场指针 |

## 基于 `TaskDefaultWorkflow` 定制领域工作流

如果任务符合多路并行探索、实验评测与审查晋级的模式，直接继承 `TaskDefaultWorkflow` 就能复用整套工作池，只需少量代码叠加领域提示词、知识包与提交校验：

- 6 步非线性 `Explorer` 状态图：覆盖 `STUDY`、`REFLECT`、`SELECT_DIRECTION`、`WORK`、`AWAIT_EXPERIMENT` 与 `BLIND_CHECK`，支持从 `STUDY`、`SELECT_DIRECTION` 或 `WORK` 进入 `BLIND_CHECK` 结算。各分支可从任意已结算父节点（`#0`、前沿成熟节点、历史节点、多父合流或空仓起点）准备独立工作区，退役导出 `workspace.patch` 后自动回收大体积目录。
- 双源一手调研与错卡即时修订：结合 `SharedCache` 外部源码论文与已挂载 `knowledge/` 的九小节正文卡片和 `<category>/<slug>/` 探针。全角色将卡片、技能、论文、第三方库与前序结论都视为可证伪假设；一旦结算节点证伪已引用卡片，`sidecar-knowledge-live` 立即异步唤醒原地修订或删除。
- 第一性建模与干净重构并重：平等支持直面问题结构与错例的原创建模、从干净父节点或 `#0` 做大减法重建、跨分支合流互补收益与无锁 `STUDY` 调研。`WORK` 中低成本验证关键假设、通过 `submit_experiment` 提交待测问题、通读原始日志与 `artifacts/`，最终经独立 `Checker` 写下官方结论。
- 单一 SQLite 谱系投影：`ExplorationPool` 基于 `lineage.sqlite3` 生成 8 KB 以内的 `record.md`，并将全树因果总览表投影到 `explorations/exploration_map.md`。

```python
from pathlib import Path
from typing import ClassVar
from forersi import TaskDefaultWorkflow, WorkflowValidationError
from forersi.workflow_runtimes import ExplorationItem

PACKAGE_DIR = Path(__file__).resolve().parent


class KernelTaskWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-kernel"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "prompts",
        *TaskDefaultWorkflow.prompts_dirs,
    )
    knowledge: ClassVar[tuple[str | Path, ...]] = (
        *TaskDefaultWorkflow.knowledge,
    )
    knowledge_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "knowledge",
        *TaskDefaultWorkflow.knowledge_dirs,
    )
    skills: ClassVar[tuple[str | Path, ...]] = ()

    def extra_prompt_context(self) -> dict[str, object]:
        return {
            **super().extra_prompt_context(),
            "kernel_cache_dir": str(self.shared_cache.root),
        }

    def validate_exploration_submission(
        self,
        item: ExplorationItem,
        *,
        record_markdown: str | None = None,
        experiment_spec: str | None,
        evaluation_mode: str | None,
    ) -> None:
        super().validate_exploration_submission(
            item,
            record_markdown=record_markdown,
            experiment_spec=experiment_spec,
            evaluation_mode=evaluation_mode,
        )
        if evaluation_mode == "full" and not (experiment_spec or "").strip():
            raise WorkflowValidationError("请在 `experiment_spec` 中写明具体的算子评测工况。")
```

放在 `PACKAGE_DIR / "prompts"` 下的模板可通过 `{% extends "task-default/explorer/work.j2" %}`（或 `study.j2` / `select_direction.j2`）覆盖指定模板块。

内置首轮简报与热索引汇总前沿节点相对 `#0` 的增删行数、最大修改模块体量、实验周转耗时比与 `TaskConstraints` 合流参数，同时列出在途候选预期净增幅、待合流垫脚石、头号未闭合瓶颈占比及已证伪死路三元组。

### 评测编排与垫脚石晋级

每个有资格启动的 `Explorer` 槽位在周期伊始即自动分配真实 `#N`（`status="selecting"`）与干净的数字目录 `workspaces/<N>/`（兼容既有 `<N>-<slug>/` 工作区）。探索者可直接从 `workspaces/` 下任意已结项父节点拷贝或合并文件，在结项前随时按需调用 `set_parents(parent_exploration_ids=[...])` 更新父节点元数据（仅改元数据、不自动克隆文件），也可在 `SELECT_DIRECTION` 或 `STUDY` 直接调用 `submit_experiment` 跑剖析/边界预实验（完成后回到原步并保持 `selecting`）或通过 `submit_for_check` 交由独立 `Checker` 结算为 `reference` 或 `retire`。

评测编排、并发批跑与后台盯防归口给 `Experimenter`。每个席位在各自的 `runtime/eval/workers/<seat>/` 目录维护脚本与日志（写隔离、同伴可读且可直发消息），通过 `list_experiment_queue()` 查看全队列，按实况单跑、并发批跑或先快筛后全量，长跑期间用 `schedule_checkin` 定时自查，空闲时零 Token 休眠。

每次 `submit_result(...)` 提交不含晋升裁定的 `ExperimentResultRecord` 后立即落库 `lineage.sqlite3` 并唤醒 `Explorer`。需要隐藏留出集的任务将原题、答案与逐题日志物理隔离在 `<output-dir>/.private_eval/<session>/`（`private_eval_dir`，仅 `Experimenter`、`Checker`、`Watchdog` 可见），总分与分项仍对 `Explorer` 公开。

暂停会话（含 `--pause-after-cost`）不中断在跑后台实验与热服务，仅在显式停止或删除会话时执行各席位可选的 `cleanup.sh`。采纳全局 `mature` 工况须具备对齐正式数据并通过跨家族独立审查。

垫脚石成果、已验可复用算子及剖析与诊断工具、旧父节点上的正交子模块突破、正确性或评测保真度修复以及高上限新范式的干净首版地基均以 `reference` 参考节点入树，完整保留工作区与 `git_lineage`（默认不折叠），不覆盖正式 `mature` 前沿节点；不含可复用代码或工具的纯负结果证伪实验直接结算为 `retire`，并在 `reason` 中清晰记录证伪结论。`starting_anchors` 与 `explorations/exploration_map.md` 会单列未合流参考节点与正交成熟分支，直到被新主干吸纳。

基类提交钩子默认核验父节点锚点、硬件释放状态、有效测量对应的非空 `artifacts/` 目录及工作区一致性。子类覆盖时先调 `super()`，对不合规参数抛 `WorkflowValidationError` 即可当轮修正重试；未捕获异常会在 1 ms 内把热切换工作流回滚到上一版快照。

### 绑定技能与知识包

你可以在任意 `BaseWorkflow` 子类声明默认技能与只读知识包，或在命令行传入 `--skill` 与 `--knowledge`。

`knowledge/` 与 `local/knowledge/` 下的知识包由 `index.md` 和九小节文章 `<category>/<slug>.md` 组成。代码坐标（`code_refs.md`）、多文件实现、15 秒探针及本地叠加文件放在同名 `<category>/<slug>/` 目录（见[知识库说明](../knowledge/README_zh.md)）。

在运行期整理、跨场提纯与外部调研模式下，`sidecar-knowledge-*` 默认挂载 `general/research-and-learning` 元知识切片。它在第 5 节记录实验数据出处，同时把主机与规模常数参数化，在第 2 节与第 6 节分层标注跨平台适用边界。

ForeRSI 将已挂载知识包及本地叠加文件快照到 `<session>/runtime/knowledge/`，与运行期由 `sidecar-knowledge-live` 维护的 `<session>/knowledge/` 分开存放：

| 扩展能力 | 类属性或可覆盖钩子 | 运行期行为 |
| --- | --- | --- |
| 领域技能与知识包 | `skills`、`knowledge`、`knowledge_dirs` | 按显式路径、`local/`、项目目录、用户配置与内置包五级顺序解析；Coordinator 可按席位分流切片并跨换班保留，审查 `Checker` 始终不挂载 |
| 伴随边车只读工具 | `extra_role_tools(agent)` | 自动向内嵌挂载的 Watchdog、Checker 与 Knowledge 边车暴露只读检查工具，并与跨子工作流 `send_team_message` 互通 |

完整钩子签名见 `src/forersi/workflows/task/default/workflow.py` 中的 `TaskDefaultWorkflow`。

## 调用子工作流

任何工作流都可以通过 `self.run_subworkflow(...)` 在 `<session>/subworkflows/<name>/` 下调用内置子工作流或其他工作流：

```python
result = await self.run_subworkflow(
    "sidecar-knowledge-distill",
    task="将本场验证通过的算子机制与边界提炼至 local/knowledge/inference。",
    node_id="3",
)
```

子工作流的 Token 用量与费用会自动汇总到父会话，并挂在 `Work progress` 的 `#3` 节点详情下方便查看。

## 预检工作流契约

正式启动长时会话前，可用 `forersi check` 核验工作流包、任务文件与 `--reference` 历史会话。第 1 层在一秒内完成零 Token 静态检查，覆盖 `StateGraph` 可达性与重置锚点活性、`.j2` 模板语法与块覆盖、活体 FastMCP 参数结构，以及包目录卫生（`__all__`、空 `__pycache__` 目录与知识库目录树）。

第 2 层启动零历史只读审查员，以只读权限直接开放磁盘上的工作流 Python 源码、`.j2` 模板、继承父包、伴随边车、`rsi-default` 耦合内层工作流、`--task` 与 `--reference` 目录，不拷贝也不改动任何文件。审查员通读完整源码，排查并发竞态、状态机死锁、回滚与隔离漏洞、提示词与代码矛盾以及原则违背。

需要快速静态检查时加上 `--static-only`，完整走查可通过 `--timeout` 限制秒数、在 `pi` 后端用 `--budget` 限制美元预算，或在确认条件性风险后传 `--allow-risk` 放行：

```bash
forersi check --workflow ./my_workflow --static-only
forersi check --workflow ./my_workflow --task task.md --timeout 600 --budget 0.50
forersi check --workflow ./my_workflow --task task.md --allow-risk
```

第 2 层向标准输出打印三支柱裁决表与 Token、美元估算，并将完整报告保存在 ForeRSI 状态目录下的 `check-reports/` 中：

| 预检裁决结果 | 退出码 | 含义 |
| --- | --- | --- |
| 三项支柱全部 `READY` | `0` | 静态契约与只读源码走查均通过 |
| 含条件性 `RISK`（无 `BLOCKED`） | `3`（传 `--allow-risk` 时为 `0`） | 主链路成立，存在非阻断风险项供启动前确认 |
| 任一支柱 `BLOCKED`、裁决表不完整或触发超时与预算上限 | `1` | 首尾打印 `Workflow check BLOCKED` 并拦截发车 |

## 打包成插件复用

想在多个项目里用简短名字调用自定义工作流，可以在插件包的 `pyproject.toml` 中声明 `forersi.workflows` 入口点：

```toml
[project.entry-points."forersi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

将插件装入 `forersi` 所在环境后即可按短名启动：

```bash
uv tool install --python 3.13 --with ./my-package forersi
forersi --session review-1 --workflow code-review
```
