<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI 代码与文档规范

[English](code-style.md) | 简体中文

本文规定 ForeRSI 的模块组织、代码可读性、函数注释、错误处理与文档撰写标准，与介绍本地开发、验证命令及提交流程的[贡献指南](../CONTRIBUTING_zh.md)配套使用。

## 包与模块布局

保持目录结构清晰表达职责边界，让维护者无需逐个打开文件即可定位入口与所属模块：

- 包根仅保留顶层入口：在 `src/forersi/` 根下只放置真正的应用入口、进程级配置与延迟导出的公开 SDK（`main.py`、`__main__.py`、`config.py`、`logging.py`、`__init__.py`），不要把具体子系统的实现文件平铺散落在包根。
- 同领域模块归入子目录：共享同一领域或生命周期的模块统一归拢到职责明确的子包中（`cli/`、`sessions/`、`workflow_runtimes/`、`task_workflows/`、`rsi_workflows/`、`agent_runtimes/`、`reporting/`、`ui/tui/`）。第一层任务工作流（`task_workflows/default/`、`task_workflows/inference/`）与第二层 RSI 工作流（`rsi_workflows/default/`）保持平行对称的命名与结构，多角色工作流包内部统一按 `workflow.py`、`agents/<role>/{agent.py,tools.py}`、`subflows/`、`prompts/` 与 `knowledge_base/` 清晰分层，不把角色与工具文件平铺散落在工作流根目录。
- 严守职责边界与 MCP 工具最简原则：`workflow_runtimes/` 保持与具体业务工作流无关，`agent_runtimes/` 仅做原生 Agent CLI 的薄适配层，`ui/tui/` 视图只读消费会话存储而不修改工作流状态。MCP 工具仅用于必须推进工作流步骤状态、触发跨工作组唤醒或原子写入共享状态库的动作；原生 Agent 已具备完整的 Bash、Python 与文件读写能力，不要把启动子会话、复制编辑目录、写运行时控制文件或跑本地检查封装成多余的 MCP 包装工具。不要在 `terminal/vendor/` 第三方源码树中写入 ForeRSI 业务逻辑。
- 先做过程设计与跨层统一的结构优雅标准：无论维护 ForeRSI 核心底座、在 `rsi_workflows/` 中设计候选工作流，还是在 `task_workflows/` 中修改目标项目代码，动笔前都先理清端到端的执行过程、状态流转、单一归属方与最小接口。同一把锁、子进程、工作组或磁盘产物的创建、状态发布与清理归属同一负责方；迭代时直接将重叠逻辑收敛重构并删除被替代的旧代码、旧字段与旧规则，绝不靠叠开关、套薄包装或追加提示词补丁凑结果。

## 核心逻辑前置

所有模块与类均按「先主干、后细节」自顶向下组织，绝不让底层辅助实现淹没核心业务主线：

1. SPDX 许可证头与简明交代文件职责的模块文档字符串。
2. 模块导入、共享常量与核心领域类型声明。
3. 核心有状态类以及主入口、主编排函数。
4. 阶段辅助函数、SQL 读写与序列化映射、失败回滚细节、坐标布局计算以及辅助 UI 子组件。

类内部的方法顺序同样遵循自顶向下原则：

- 将 `__init__` 与核心公开编排方法（如 `run`、`run_workflow`、`request_submission`、`send_message`、`compose`）放在类的最上方。
- 将阶段辅助方法、事件回调与格式化工具放在核心流程下方；当类跨越多个生命周期阶段时，使用简洁的分节注释归组。
- 函数与方法直接使用清晰的领域动词短语命名，不加前导下划线（例如使用 `rollback_failed_launch` 而非 `_rollback_failed_launch`）。公开与内部 API 边界通过显式 `__all__` 导出、子包划分与自顶向下的排列顺序表达；前导下划线仅用于 Python 特殊方法（如 `__init__`、`__getattr__`）或第三方框架强制要求的钩子名称。
- 提取子函数应对应有意义的独立阶段、状态不变量或可复用计算，不要为了表面缩短行数而把连续主流程拆成层层转发的薄包装函数。
- 对超过 300 有效代码行的一方源码文件及超过 150 有效代码行的函数（不含空行、纯注释与文档字符串）逐个复核职责边界与可读性。

## 函数契约、注释与 ASCII 流程图

代码注释的目标是让人类维护者一遍读懂设计意图与执行流转：既不能在精简代码时把必要注释删成空壳，也不能堆砌空洞套话。

### 函数文档注释

所有公开函数，以及承担独立阶段、跨进程握手、数据库事务或非自明不变量的辅助函数，都必须提供清晰的英文 docstring，交代以下要素：

- 职责目的：该函数完成什么阶段、决策或转换。
- 调用与消费方：由哪条命令、工作流阶段或运行时调用。
- 返回与副作用：返回值含义，以及修改的内存状态或持久化的磁盘记录。
- 生命周期与不变量：锁顺序、配额槽位占用、取消语义，或失败回滚后保持成立的状态。

### 多阶段流程的 ASCII 流程图

工作流主循环、子流程（subflow）、Agent 步骤提交重试循环、跨进程握手以及会话启停/删除生命周期函数，必须在 docstring 中包含简洁的 ASCII 流图（使用 `-->`、`+--`、`+->`），直观呈现阶段顺序、条件分支与异常回滚路径：

```python
async def run_new_workflow(config: Config, terminal: TuiRunner, arguments: Sequence[str]) -> None:
    """Validate a new session, prepare CLI credentials, and start the detached workflow host.

    Called by `forersi.main.main` when launching a brand-new workflow session.

    Startup flow:
        lock session name --> validate workflow & unused session/terminal records
                          --> install & authenticate selected CLI backend on foreground TTY
                          --> start terminal server --> bind storage --> prepare Work progress pane
                          --> spawn detached host --> wait for workflow.json --> release lock
        [any startup error] --> stop newly started terminal & unbind storage (rollback_failed_launch)
    """
```

### 函数内的结构注释

- 在较长函数或多阶段流程的关键阶段切换、锁边界与异常恢复分支前，添加简短的英文 `# Stage:` 或不变量注释，解释语法本身无法表达的执行顺序约束与资源移交关系。
- 不逐行复述显而易见的语法操作，不相对已删除代码做对比说明，也不在代码注释中保留 PR 评审往返或修改历史。

## 错误处理与诊断输出

- 在所属边界一次性校验：命令行参数组合冲突在 `cli/validation.py` 拦截（退出码 `2`），结构化提交由 Pydantic 模型校验，需要 Agent 当轮修正重提的业务错误在 MCP 工具中抛出 `ToolError`。
- 清楚暴露契约破坏：只捕获当前调用方能够处理或需要执行清理回滚的异常，严禁用宽泛异常捕获、空结果或静默默认值掩盖缺失状态与逻辑错误。
- 区分标准输出流：Python 诊断日志统一使用由 `logging.py` 配置的 `from loguru import logger`；正式命令结果（`forersi list`、`--version`、`stopped session ...`）写入 `stdout`，用法错误写入 `stderr`。

## 文档标准

文档面向使用或扩展最终系统的读者撰写，不写成补丁说明或免责条款的累加记录：

- 单一页面职责：
  - `README.md` / `README_zh.md`：项目定位与一条从安装、启动、查看进展到停止清理的默认最短成功路径。
  - `docs/guide.md` / `docs/guide_zh.md`：编写任务、配置各 Agent 后端、运行中调控团队，以及解读 `Work progress` 与 `report.md`。
  - `docs/cli.md` / `docs/cli_zh.md`：命令语法、参数选项、退出码与会话目录结构速查参考。
  - `docs/workflows.md` / `docs/workflows_zh.md`：工作流运行时架构、内置 `DefaultWorkflow` 阶段说明与自定义 Python 工作流 SDK 指南。
  - `tasks/*.md`：仅写任务特有的目标、固定约束、资源与时间预算、团队配额以及启动/评测命令，不重复内置角色提示词已负责的工作流规则。
  - `CONTRIBUTING.md` 与 `docs/code-style.md`（及对应 `_zh.md`）：源码开发流程、验证检查与代码文档标准。
- 直白精简、拒绝生造词与重复堆砌：先给最短可执行路径与明确可观察结果。在文档、提示词、任务文件、代码注释与 PR 描述中严禁生造数字口号、内部简称、比喻黑话或学术包装词（如“三标尺”“三道门”“一手穿透”“同构底座”“反事实回放”），凡是日常直白的话能说清的一律用读者第一眼就能看懂的表达；同一事实或规则只在唯一归属页面写一次（其余位置链接而不复制），修改时先做减法、拆掉多层括号与长从句嵌套而不在旧句里硬塞新条件，并删去防御性免责话术与生硬翻译腔。
- 清晰排版、不使用加粗：使用标题、段落、列表、代码块与表格组织信息，不在 Markdown 正文或列表中使用粗体强调。
- 中英文成对维护：同步更新同目录下的 `*.md` 与 `*_zh.md` 并在顶部保留互链；命令、参数、公开 API 名称与文件路径完全对齐，正文按各自语言的母语技术写作习惯独立成文。
