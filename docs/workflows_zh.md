<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 自定义工作流

[English](workflows.md) | 简体中文

ForeRSI 的工作流就是普通的 Python 类。你可以直接在命令行运行内置工作流，也可以继承 `BaseWorkflow` 编写自己的多角色协作循环。

日常会话操作见[用户指南](guide_zh.md)与 [CLI 参考](cli_zh.md)。

## 内置工作流导航

命令行省略 `--workflow` 时默认启动 `rsi-default`，自动托管内层任务会话并在遇到共性流程瓶颈时在线演进工作流。需要单层直接运行任务时，显式传入 `--workflow task-default` 或 `--workflow task-inference`。

每个内置工作流都在它自己的 `workflow.py` 同目录下维护一份 `README.md`，说明角色分工、目录约定与扩展点：

| 所属层 | `--workflow` 参数 | 作用 | 说明文档 |
| --- | --- | --- | --- |
| 工作流层 | `rsi-default` | 默认入口工作流，托管并诊断真实任务运行记录，在线演进与热切换工作流 | [rsi/default/README.md](../src/forersi/workflows/rsi/default/README.md) |
| 任务层 | `task-default` | 单层直接运行的多分支探索、实验评测与独立盲审晋级 | [task/default/README.md](../src/forersi/workflows/task/default/README.md) |
| 任务层 | `task-inference` | 单层直接运行的显卡瓶颈分析与大模型推理服务优化 | [task/inference/README.md](../src/forersi/workflows/task/inference/README.md) |
| 基础设施层 | `forersi-maintain` | 在独立 Git 工作树中演进 ForeRSI 运行时、终端与文档 | [maintain/default/README.md](../src/forersi/workflows/maintain/default/README.md) |
| 通用子工作流 | `sidecar-checker` | 在全新会话中盲审基线、历史导入与候选晋级 | [sidecar/checker/README.md](../src/forersi/workflows/sidecar/checker/README.md) |
| 通用子工作流 | `sidecar-watchdog` | 仅在物理异常脉冲时唤醒，纠偏或秒级重置偏航槽位 | [sidecar/watchdog/README.md](../src/forersi/workflows/sidecar/watchdog/README.md) |
| 通用子工作流 | `sidecar-knowledge` | 将外部论文、源码和历史经验整理进 `knowledge_base/` | [sidecar/knowledge/README.md](../src/forersi/workflows/sidecar/knowledge/README.md) |

## 工作流怎么跑起来

一个工作流通过三个核心部件调度底层的原生 Agent CLI：

```text
BaseWorkflow（异步 Python 主循环）
  |-- agent.ask(prompt, DraftSubmission) --> Workgroup 中的 BaseAgent（自带终端与文件工具）
  |<-- 校验通过的 Pydantic 对象 ------------ 调用 submit_draft MCP 工具结束本轮
```

- `BaseWorkflow`：在异步 Python 中控制全局节奏，决定何时启动角色、下一轮发什么指令、何时结束会话。
- `Workgroup`：把一组角色实例编入同一工作组，统一管理终端窗格、组内消息广播（`scope="workgroup"`）、成员身份与收件箱持久化以及成组回收（代码副本隔离则由独立目录或 `ExplorationPool` 检出路径负责）。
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

传入 `register_agent_tool` 的关键字参数（如 `author=self`）留在 Python 进程内，模型看到的工具参数只有 `note: str`。参数不符合要求时抛出 `ToolError`，模型会在同一轮内看到报错并修正重试。

## 文件写到哪里

`BaseWorkflow` 提供三个清理周期不同的目录：

- `self.session_directory`：面向用户的报告和最终产物，位于 `<output-dir>/<session>/`。
- `self.workflow_runtime_directory`：工作流内部断点文件，位于 `<session>/runtime/workflow/`。
- `self.shared_cache`：跨会话复用的仓库镜像（`SharedCache.repos_dir`）、论文全文缓存（`SharedCache.literature_dir`）、权重与编译缓存。运行 `forersi delete` 只删除会话目录，保留 `self.shared_cache`。

跨工作组传递长篇评测结果或代码改动时，把内容写进磁盘文件并在下一轮提示词里传文件路径，不要把整段聊天记录塞进另一个角色的上下文。支持外部研究的工作流内置零密钥检索与全文拉取工具 `research_search` 与 `research_fetch_fulltext`。调用 `complete_primary_study` 会将多轮调研记入 `shared/research_corpus.md`，同时把外部开源地板与目标锚点校准至 `shared/reference_landmarks.json`。长跑循环中可配合 `shared/` 下的瓶颈能力探针（检验真实收益上限与 `artifacts/` 原始输出行为，区分于基础连通自检）以及选方向与结项拐点的文字反思，并在工作单元结清后调用 `await author.rotate_conversation_if_needed()` 平滑轮换会话。

## 基于 `TaskDefaultWorkflow` 定制领域工作流

如果任务符合“多路并行探索 + 实验评测 + 盲审晋级”的模式，直接继承 `TaskDefaultWorkflow` 就能复用整套工作池，只需几行代码即可叠加领域提示词模板、内置知识库和提交校验：

```python
from pathlib import Path
from typing import ClassVar
from forersi import TaskDefaultWorkflow

PACKAGE_DIR = Path(__file__).resolve().parent


class KernelTaskWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-kernel"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "prompts",
        *TaskDefaultWorkflow.prompts_dirs,
    )
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "knowledge_base",
        *TaskDefaultWorkflow.knowledge_base_dirs,
    )

    def extra_prompt_context(self) -> dict[str, object]:
        return {
            **super().extra_prompt_context(),
            "kernel_cache_dir": str(self.shared_cache.root),
        }
```

放在 `PACKAGE_DIR / "prompts"` 下的模板可以通过 `{% extends "task-default/explorer/exploration.j2" %}` 按需覆盖指定模板块。内置遥测还会汇总主干与 `shared/` 的累积代码体量（`[WORKSPACE CODE FOOTPRINT]`），支持等价减法梳理分支（`adopted_conditions=[]`）抑制多代膨胀。更多可覆盖方法可直接查看 `src/forersi/workflows/task/default/workflow.py` 中的 `TaskDefaultWorkflow` 类定义。

## 调用子工作流

任何工作流都可以通过 `self.run_subworkflow(...)` 在 `<session>/subworkflows/<name>/` 下调用内置子工作流或其他工作流：

```python
result = await self.run_subworkflow(
    "sidecar-knowledge",
    task="将本场验证通过的算子优化经验整理入知识库。",
    node_id="3",
)
```

子工作流的 Token 用量与费用会自动汇总到父会话，并挂在 `Work progress` 的 `#3` 节点详情下方便查看。

## 预检工作流契约

正式启动长时会话前，先用 `forersi check` 核验自定义工作流包与任务配置。第 1 层在半秒内完成零 Token 静态检查，覆盖包结构规范、Jinja2 模板继承与条件分支、`StateGraph` 可达性与活性、配套监督角色（`Checker` 与 `Watchdog`）以及 FastMCP 工具参数一致性。第 2 层在物理只读沙盒中执行单回合认知走查，一次性读取完整未截断的各阶段渲染提示词与 `--reference` 下的 `shared/` 脚本，不会在 `outputs/` 创建会话目录，也不会改动历史会话文件。

在交互终端运行 `forersi check` 会立即打开可视化页面，方便一边翻看状态图、MCP 工具表与各阶段渲染提示词全文，一边等待后台认知走查出报告：

```bash
forersi check --workflow ./my_workflow --task task.md
```

在 CI 脚本中加上 `--static-only` 执行零开销静态校验，或在自动化流水线中加上 `--detach` 输出带 Token 与美元估算的无头纯文本报告：

```bash
forersi check --workflow ./my_workflow --static-only
forersi check --workflow ./my_workflow --task task.md --detach
```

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
