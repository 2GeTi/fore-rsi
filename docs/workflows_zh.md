<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 自定义工作流

[English](workflows.md) | 简体中文

ForeRSI 的工作流就是普通的 Python 类。你可以直接在命令行运行内置工作流，也可以继承 `BaseWorkflow` 编写自己的多角色协作循环。

日常会话操作见[用户指南](guide_zh.md)与 [CLI 参考](cli_zh.md)。

## 内置工作流导航

命令行省略 `--workflow` 时默认启动 `rsi-default`，自动托管内层任务会话，对照已耗预算跟踪距目标的推进速率，并在推进滞缓或共性流程瓶颈反复出现时在线热演进工作流（内置 1 ms 内自动故障回滚）。需要单层直接运行任务时，显式传入 `--workflow task-default` 或 `--workflow task-inference`。

每个内置工作流都在它自己的 `workflow.py` 同目录下维护一份 `README.md`，说明角色分工、目录约定与扩展点：

| 所属层 | `--workflow` 参数 | 作用 | 说明文档 |
| --- | --- | --- | --- |
| 工作流层 | `rsi-default` | 默认入口工作流，托管并诊断真实任务运行记录，在线演进与热切换工作流 | [rsi/default/README.md](../src/forersi/workflows/rsi/default/README.md) |
| 任务层 | `task-default` | 单层直接运行的多分支探索、实验评测与独立盲审晋级 | [task/default/README.md](../src/forersi/workflows/task/default/README.md) |
| 任务层 | `task-inference` | 单层直接运行的显卡瓶颈分析与大模型推理服务优化 | [task/inference/README.md](../src/forersi/workflows/task/inference/README.md) |
| 基础设施层 | `forersi-maintain` | 在独立 Git 工作树中演进 ForeRSI 运行时、终端与文档 | [maintain/default/README.md](../src/forersi/workflows/maintain/default/README.md) |
| 通用子工作流 | `sidecar-checker` | 在全新会话中盲审基线、历史导入、候选晋级与知识修订差异 | [sidecar/checker/README.md](../src/forersi/workflows/sidecar/checker/README.md) |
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
- `Workgroup`：把一组角色实例编入同一工作组，统一管理终端窗格、`shared/messages/` 消息板记录与点对点 `scope="member"` 收件箱投递、成员身份与收件箱持久化以及成组回收（代码副本隔离则由独立目录或 `ExplorationPool` 检出路径负责）。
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
| `reviewing` | 独立盲审与晋升核验 |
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

传入 `register_agent_tool` 的关键字参数（如 `author=self`）留在 Python 进程内，模型看到的工具参数只有 `note: str`。参数不符合要求时抛出 `ToolError`，模型会在同一轮内看到原因并修正重试；处理函数内抛出的常规参数校验、查找与文件读写异常也会自动保留异常类型和提示文本转为工具错误返回。

## 文件写到哪里

`BaseWorkflow` 提供三个清理周期不同的目录：

- `self.session_directory`：面向用户的报告和最终产物，位于 `<output-dir>/<session>/`。
- `self.workflow_runtime_directory`：工作流内部断点文件，位于 `<session>/runtime/workflow/`。
- `self.shared_cache`：跨会话复用的仓库镜像（`SharedCache.repos_dir`）、论文全文缓存（`SharedCache.literature_dir`）、权重与编译缓存（统计单场会话的一手文献覆盖度时按 `<cache-dir>/{repos,literature}/<session>/` 会话命名空间隔离）。运行 `forersi delete` 只删除会话目录与隔离工作目录，保留 `self.shared_cache`。

默认情况下，各角色终端在 ForeRSI 状态目录下的独立 `self.agent_working_directory` 中启动，避免外层仓库的 `AGENTS.md` 或 `CLAUDE.md` 混入任务上下文；宿主启动目录仍保留在 `self.working_directory` 中用于相对路径解析与代码副本检出。只有当工作流本身就是为了直接维护启动目录所在仓库并继承其规则时（例如 `forersi-maintain`），才在 `BaseWorkflow` 子类上声明 `binds_launch_repository_cwd = True`。为保护四个 CLI 后端的提示词 KV 缓存，已建立的活跃或恢复对话会冻结磁盘上的系统提示词前缀（`agy` 为 `forersi-role.md` 与 `.agents/skills.json`，`codex`、`claude` 与 `pi` 为 `.instructions.md`），并避免因可访问目录变化重启在途对话（其中 `agy` 还会通过 `.add-dirs.json` 跨恢复持久冻结 `--add-dir` 目录列表，而 `pi` 没有 `--add-dir` 参数）。后续引导变更通过排队用户消息一次性送达，并在全新首轮或干净重置前同步最新 `system_prompt`。

跨工作组传递长篇评测结果或代码改动时，把内容写进磁盘文件并在下一轮提示词里传文件路径，不要把整段聊天记录塞进另一个角色的上下文。回环 MCP 工具、`delegate_subagent` 与 Pi 原生工具钩子会自动将超过 16 KB 的超长输出折叠为头部、关键诊断行与尾部摘要，并将完整原始输出写入 `<session>/runtime/tool_outputs/`（自动按 128 个文件或 64 MB 上限滚动回收）；Codex、Claude Code 与 Antigravity 则由回环 MCP 折叠配合各自原生 CLI 的终端输出限长。

当工作单元在小步干净边界结清时，调用 `await author.rotate_conversation_if_needed()`（池化席位调用 `retire_agent_onto_successor_seat`）。ForeRSI 统一满 512K Token 触发自动压缩，在未压缩与第 1 次压缩后保留热对话窗口（第 1 次压缩通过同窗 `_live_heritage.md` 轻量重锚）以维持服务端 KV 缓存命中。满 2 次自动压缩且上下文回涨达到 55% 水位，或已触发 3 次及以上压缩（即便刚压完水位回落至 55% 以下），均在干净边界切换到 `-2`、`-3` 继任席位，同时把席位换班与候选方案未采纳完全解耦。

首轮、满 2 次压缩后 55% 水位或满 3 次及以上压缩换班、跨模型配额切换、同席位压缩与任务更新这些锚点回合会投递小于 12 KB 且前缀稳定的单一信息源简报，配合最新世代倒序置顶的跨棒次目录与完整工作记录（磁盘工作记录会随步骤推进、压缩事件与动态分区变更自动刷新，同时保留底部手记区块）。同模型原地换号与 `preempt_steer` 保持在途会话不重置且不重复注入 `Turn1Briefing`，中途纠偏 `kick_and_respawn` 隔离偏航推理，独立盲审 `Checker` 始终保持零历史白纸状态：

| 切换时机 | `<session>/runtime/` 下的持久化档案 | 自动继承内容 |
| --- | --- | --- |
| 第 1 次同席位自动压缩 | `workflow/heritage/<workgroup>--<seat_base>_live_heritage.md` | 原窗口轻量重锚，附压缩前最后一次定案问答或步骤结论、跨棒次行号跨度、激活态 `shared/operator_intent.md` 与完整工作记录 |
| 满 2 次压缩 55% 水位或满 3 次及以上压缩换班，以及跨模型配额切换 | `workflow/heritage/<workgroup>--<seat_base>/shift_<NN>_<gen>.md`、`workflow/heritage/<workgroup>--<seat_base>_lineage_heritage.md`、`registers/<seat>.md` | 上一棒完整可见问答、最新世代倒序置顶的全棒次（`-k..-1`）目录（上限 8 KB）及决策与已证伪死路、完整席位工作记录（含受保护手记区块）与小于 12 KB 的现场指针 |

## 基于 `TaskDefaultWorkflow` 定制领域工作流

如果任务符合多路并行探索、实验评测与盲审晋级模式，直接继承 `TaskDefaultWorkflow` 就能复用整套工作池。子类默认具备四项核心能力，用少量代码就能叠加领域提示词、知识包与提交校验：

- 双源可证伪调研：结合 `SharedCache` 中的外部源码、全文论文与已挂载 `knowledge/` 九小节正文及配套探针。所有角色先在当前代码上跑 15 秒内本地探针检验前提；一旦新结算节点证伪了已引用的知识卡片，`sidecar-knowledge-live` 会立即异步唤醒原地修订或删除错卡。`<session>/knowledge/` 中已发布的会话卡片会在 `KnowledgeStore` 里覆盖同名 `<category>/<slug>.md` 旧卡，同时从 `<session>/runtime/knowledge/<pkg>/` 物理清理被覆盖副本与配套目录（在 `manifest.json` 的 `shadowed_cards` 中保留记录），并在 `explorations/frontier_brief.md` 标出覆盖标记与可运行的 `verify_probe.py` 入口。
- 探针先行、前沿原子 CAS 与 CoW 隔离工作区：非合流分支在 `SELECT_DIRECTION` 快速核算理论上限并认领预分配的独立 CoW 工作区，进入 `IMPLEMENT_AND_PROBE` 第一步先跑 15 秒内下界探针，节点退役导出 `workspace.patch` 后自动回收大体积目录。`submit_exploration_item` 与跨方向 `submit_exploration_update` 在修改池状态或磁盘前执行按目标作用域收窄的前沿原子 CAS 核对（`scope="global"` 或缺省目标视作全覆盖通配，显式非全局 `scope` 隔离无关子基准，未设 `scope` 时含 `"default"` 在内的 `condition` 保持同基准语义）；目标作用域重叠且规范化后的 `mechanism_family` 相同，或任一方未声明机制族而共享父分支时才干净退回一次重锚，显式不同的机制族与互不相交的子基准不互相撞锁。`external_refs` 在提交校验与全部下游外部依据审计中按规范论文或仓库标识去重，并统一放行在不可变任务修订 `TaskConstraints.readonly_public_refs` 中声明且通过只读与路径边界校验的公开参考路径。当 `reference_landmarks.json` 中的外部地标大幅领先当前主干或下界探针暴露局部上限时，探索席位直接转向替换主导表征或算法家族。
- 结构化记录与本地证伪计账：`ExplorationPool` 根据提交字段直接生成 8 KB 以内的 `record.md`，在头部列出外部引用与关联或被证伪的知识卡片路径，并完整保留 `causal_notes`。`impasse_restudy_streak` 基于硬件评测结算节点计数（排除零硬件本地退役，连续单边自退另由 `measure_self_retire_escalation` 单独升级）；经真实本地探针证伪而免跑共享硬件的退役节点仍正常计入 Watchdog 停滞巡检与 `sidecar-knowledge-live` 批次，仅忽略零探针瞬间取消的空草稿。
- 可选多层评测阶梯与异步共租：自带分作用域 `EvaluationLadder`、同主多单异步共租、秒级 JSON 评测交单与 `shared/` 探针约定。

```python
from pathlib import Path
from typing import ClassVar
from forersi import TaskDefaultWorkflow, WorkflowValidationError
from forersi.workflow_runtimes import ExperimentReport, ExplorationItem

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

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        super().validate_experiment_report(item, report)
        if any(m.status == "valid" for m in report.measurements) and not report.summary:
            raise WorkflowValidationError("请补充简明的实验结果摘要。")
```

放在 `PACKAGE_DIR / "prompts"` 下的模板可通过 `{% extends "task-default/explorer/exploration.j2" %}` 按需覆盖指定模板块。在 `task-default` 与 `forersi-maintain` 候选工作树中，ForeRSI 跨语言扫描 Python、Rust、Go、JVM、C#、Swift、JS/TS、C/C++/CUDA、Zig、Ruby、Lua 与 SQL 源码，自动生成小于 4 KB 的 `shared/codebase_hotspots.md` 符号行号地图供各角色直接跳读。首屏简报与热索引还会汇总前沿相对 `#0` 的净增删行数、最大修改模块体量、实验周转耗时比、`TaskConstraints` 节律参数、相对最强父节点的预期净增幅、待合流成熟分支、头号未闭合瓶颈占比以及已证伪死路三元组。

团队按任务的启动与运行耗时结构配置按需可选的 `EvaluationLadder`（`DeterministicEvalContract.ladder`）。完整评测很快时直接跑单层正式评测，免去 `#0` 重复双跑；完整评测昂贵或可拆分子问题时，可配 15 秒内微基准探针、带适用范围（如 `invsqrt`、`dqi`、`prefill`、`fold-0`）的分方向快筛与顶层正式评测。常规评测命令直通零 Token 的 `DeterministicEvalScheduler`，在注册契约时静态校验 18 项 `FRSI_*` 环境变量（含面向评测与盲审、不对探索者暴露的私有盲测输出目录 `FRSI_PRIVATE_EVAL_DIR`，并在隔离清理环境中无条件导出全部 18 项），以只读权限和 SHA-256 锁定评测脚本与参考或私有留出切分，在租约外 0.1 秒内退回语法或构建坏单，按驻留拓扑亲和度重排共租批次并在 5 秒内结算 `experiment_report.json`（按需记录 `WarmStateHygieneReceipt`）；空闲 `Experimenter` 席位平时保持零空闲 Token 休眠，在跑评测期间可并发开展真机利用率体检、租约外剖析与隔离暂存脚本验证，并在提交瞬间借短写锁经 `shared_file_updates` 原子切流重封，多机集群支持弹性配置多席 `Experimenter` 并行协作。在无独占常驻服务、评测单元空闲且快筛不超过 300 秒的场景下，探索席位可在进程内完成只读快筛，并将未改码优胜方案当轮直通正式评测。

凡守住跨家族盲审的防作弊防泄漏、防过拟合与真实性克制三大硬底线，且经原始实测证实有真实价值的候选节点（包括刷新全局新高、在旧父节点取得正交子模块或分切分提升、验证通过的正确性或评测保真度修复、可复用工具以及高上限新求解范式的干净首版地基），一律统一晋升为 `mature`。完整全切分实测成绩与盲审 `followup_notes` 直接落盘到 `record.md` 与 `explorations/frontier_brief.md` 供后续子节点自行对照判断；全局榜单新高与推进斜率严格读取 `mature` 节点的正式 `status="valid"` 测量数据（仅跑过快筛 `reference` 的节点不会被误计为正式指标新高），`starting_anchors` 会同步展示多样化的成熟锚点、未合流成熟分支及带可复用资产的已结算节点，直到被新晋主干合流吸纳。

基类的提交校验钩子默认核验父节点锚点、硬件资源释放状态以及有效测量对应的非空 `artifacts/` 目录。在 `WorkflowOverlayController` 下，向 `.workflow-switch` 写入候选目录会将其固化为内层独享的不可变快照存入 `<session>/runtime/overlay_versions/`，并把叠加技能与知识隔离在 `.overlay_mounts/`。热切叠加层只在隔离的无状态策略代理（`_overlay_host`）上委托执行 9 个钩子（`compaction_reanchor_paths`、`handoff_sections`、`effective_team_roles`、`extra_role_tools`、`extra_prompt_context` 与四个 `validate_*` 方法）。

覆盖上述任一钩子时都要调用 `super().<hook>(...)`，既在热切换时受宿主防递归保护，也让独立执行 `--workflow <dir>` 启动时完整保留基类 Jinja 上下文变量和物理护栏。钩子内不要修改 `self.*` 或写磁盘状态，遇到不合规参数抛出 `WorkflowValidationError` 即可让智能体在同一轮内修正重试。即使外层工作区随后被改动，未捕获的运行期异常仍会在 1 ms 内把热切叠加层回滚到上一版已验证快照。若修改超出上述委托面（如 `__init__`、`agent_roles`、`extra_subflow_workers`、`run_workflow`、`on_mature_promoted`），需要通过 `forersi stop` 加 `forersi resume --workflow <dir>` 生效。

### 绑定技能、知识包与晋级发布钩子

你可以在任意 `BaseWorkflow` 子类上声明默认技能与只读知识包，或在命令行传入 `--skill` 与 `--knowledge`。位于 `knowledge/` 与 `local/knowledge/` 下的知识包由 `index.md` 与九小节认知文章 `<category>/<slug>.md` 组成，代码坐标（`code_refs.md`）、多文件实现、15 秒探针与本地私有叠加文件均放在同名 `<category>/<slug>/` 目录下（见[知识库说明](../knowledge/README_zh.md)）。在运行期整理、跨场提纯与外部调研三种模式下，`sidecar-knowledge-*` 默认挂载 `general/research-and-learning` 元知识切片，在私有 `staging_knowledge/` 目录连同预注入的任务探针环境完成编写，并在整批或逐卡盲审通过后原子发布（部分批复时自动剥离指向未发布卡片的跨卡链接），避免在跑角色读到未审草稿（机制细节见 [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md)）。ForeRSI 将已挂载知识包连同本地叠加文件快照至 `<session>/runtime/knowledge/`，与运行期 `<session>/knowledge/` 分开存放，并在本场覆盖卡发布时物理清理 `runtime/knowledge/<pkg>/` 中被覆盖的同名旧副本：

| 扩展能力 | 类属性或可覆盖钩子 | 运行期行为 |
| --- | --- | --- |
| 领域技能与知识包 | `skills`、`knowledge`、`knowledge_dirs` | 按显式路径、`local/`、项目目录、用户配置与内置包五级顺序解析；Coordinator 可按席位分流切片并跨换班保留，盲审 `Checker` 始终不挂载 |
| 伴随边车只读工具 | `extra_role_tools(agent)` | 自动向内嵌挂载的 Watchdog、Checker 与 Knowledge 边车暴露只读检查工具，并与跨子工作流 `send_team_message` 互通 |
| 晋级后全局交付脚本 | `shared/on_mature_promoted.py` 或 `on_mature_promoted(item)` | 节点通过盲审晋升为具备正式 `valid` 测量的 `mature` 节点后执行（中途后台串行，最终 `finish` 结项前同步等待，暂停中断后随 `forersi resume` 自动幂等补跑），日志写入 `runtime/hooks/on_mature_promoted-<id>.log` |

执行 `shared/on_mature_promoted.py` 时，ForeRSI 自动解析任务 Python 环境（依次检查脚本 `#!` 解释器、已观测的 `experiment_commands` 或 `DeterministicEvalContract`、`experiment_runbook.md` 或 `<cache_dir>/envs/` 唯一虚拟环境，否则回退 `sys.executable`），并通过命令行参数与环境变量传入晋升节点信息：

```text
命令行参数：--session-dir  --exploration-id  --workspace
环境变量：  FRSI_SESSION_DIR  FRSI_EXPLORATION_ID  FRSI_WORKSPACE
            FRSI_ITEM_DIR     FRSI_ARTIFACTS_DIR   FRSI_PRIVATE_EVAL_DIR
```

探索池已有带正式 `valid` 测量的 `mature` 节点时，纯快筛或无正式测量的 `mature` 节点跳过全局交付导出；脚本非零退出不会回滚 `mature` 记录，而是记录日志并提醒 `Watchdog` 与 `Experimenter`。完整钩子签名见 `src/forersi/workflows/task/default/workflow.py` 中的 `TaskDefaultWorkflow`。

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

正式启动长时会话前，先用 `forersi check` 核验工作流包、任务文件与 `--reference` 历史会话。第 1 层在一秒左右完成零 Token 静态核验，检查包目录与卫生契约、`StateGraph` 可达性与出口工具对齐、伴随边车契约、FastMCP 工具签名、Jinja2 语法与模板继承、展开后的提示词截面以及提示词字节概况（`prompt_growth.md`）；传入 `--reference` 时还会校验 `shared/*.py` 语法，并在临时沙盒副本上只读检查探索数据库，不改动原参考目录的任何字节或时间戳。

第 2 层将工作流 Python 与 Jinja2 源码、继承基类、运行时辅助模块、展开后的提示词截面、`prompt_growth.md` 与 `--reference` 上下文连同 `INDEX.md` 索引挂载进只读沙盒，在校验 `rsi-default` 时自动联动内层任务工作流，由只读审查模型直接按行核对真实实现，排查行为、并发、状态门闩与长程效率缺陷。

在交互终端运行 `forersi check` 会立即打开可视化页面，方便一边翻看状态图、MCP 工具签名、`INDEX.md` 与各阶段展开后的提示词全文，一边等待后台预检出报告：

```bash
forersi check --workflow ./my_workflow --task task.md
```

在 CI 脚本中加上 `--static-only` 可执行零开销静态校验，在自动化流水线中加上 `--detach` 则直接输出带 Token 与美元估算的纯文本报告。需要限制第 2 层开销时，可用 `--timeout` 按秒设置总超时上限，在 `pi` 后端下用 `--budget` 设定美元花费上限，或在确认条件性风险可接受后通过 `--allow-risk` 放行：

```bash
forersi check --workflow ./my_workflow --static-only
forersi check --workflow ./my_workflow --task task.md --detach --timeout 600 --budget 0.50
forersi check --workflow ./my_workflow --task task.md --detach --allow-risk
```

第 2 层报告开头给出三支柱裁决表，自动核对只读沙盒中每一处 `path:line` 源码行号引用，并将完整报告保存在 ForeRSI 状态目录下的 `check-reports/` 中，不改动 `--output-dir` 与 `--reference`：

| 预检裁决结果 | 退出码 | 含义 |
| --- | --- | --- |
| 三项支柱全部 `READY` | `0` | 状态契约、提示词与并发链路均核验就绪 |
| 含条件性 `RISK`（无 `BLOCKED`） | `3`（传 `--allow-risk` 时为 `0`） | 主链路成立，但在多槽、单卡或长历史下存在吞吐气泡或扎堆风险待确认 |
| 任一支柱 `BLOCKED` 或行号失实 | `1` | 首尾打印 `Workflow pre-flight check BLOCKED` 并拦截发车 |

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
