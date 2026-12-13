<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI 代码与文档规范

[English](code-style.md) | 简体中文

本文说明 ForeRSI 的目录组织、代码可读性、函数注释、错误处理与文档规范，与介绍本地开发、验证命令及提交流程的[贡献指南](../CONTRIBUTING_zh.md)配套使用。

## 包与模块布局

目录结构应直观反映职责边界，让维护者无需逐个翻看文件就能找到入口和所属模块：

- 包根只放顶层入口：`src/forersi/` 根下仅保留应用入口、进程配置和按需导出的公开 SDK（`main.py`、`__main__.py`、`config.py`、`logging.py`、`__init__.py`），不把子系统实现散落在包根。
- 同领域模块归入子包：按领域与生命周期划分子包（`cli/`、`sessions/`、`workflow_runtimes/`、`workflows/`、`agent_runtimes/`、`reporting/`、`ui/tui/`、`utils/`）。内置工作流在 `workflows/{task,rsi,sidecar}/` 下按三类职责划分并自声明 `workflow_name`，各包内部统一按 `workflow.py`、`agents/<role>/{agent.py,tools.py}`、`subflows/`、`prompts/` 与 `knowledge_base/` 分层，不将角色文件平铺在根目录。
- 明确职责边界与最简 MCP 工具：`workflow_runtimes/` 与具体工作流解耦，`agent_runtimes/` 只做原生 CLI 薄适配，`ui/tui/` 只读读取会话存储。MCP 工具仅用于工作流状态推进、跨工作组唤醒与共享存储写入；Agent 自带 Bash、Python 与文件工具即可完成的操作不再额外包装，也不在 `terminal/vendor/` 第三方源码中写入业务逻辑。
- 顺着执行逻辑审视代码价值：有调用和测试不代表代码值得保留。应顺着真实执行路径检查每个模块、钩子与状态字段是否对迭代质量、推进速度或资源开销有通用收益，删除静态预检套组、假状态渲染或重复的生命周期胶水。
- 修改前先核查历史成因：重构或删除既有代码前，先查 `git log`（`-L` / `-S`）与历史 PR，确认当初解决的跨平台、后端差异、额度恢复或存储约束，在更干净的职责边界上保留必要保护。
- 动笔前先理清全流程与冷分支：无论修改核心底座、候选工作流还是任务代码库，先明确状态流转、单一负责方与异常回滚路径；结合全仓调用方检索与静态类型检查（`ty check`）排查冷分支，及时删净被替代的旧逻辑。

## 核心逻辑前置

所有模块和类都按先主干、后细节的顺序自顶向下编排，不让底层辅助代码淹没核心流程：

1. SPDX 许可证头与简明交代文件职责的模块文档字符串。
2. 模块导入、共享常量与领域类型声明。
3. 核心有状态类以及主入口、主编排函数。
4. 阶段辅助函数、SQL 读写与序列化映射、回滚细节、坐标计算与辅助 UI 组件。

类内部同样按自顶向下排列：

- 将 `__init__` 与核心公开方法（如 `run`、`run_workflow`、`request_submission`、`send_message`、`compose`）放在最前面。
- 将阶段辅助方法、事件回调与格式化函数放在主干下方；跨越多个生命周期阶段时，用简洁的分节注释归组。
- 函数与方法直接用清晰的英文动词短语命名，不加前导下划线（例如写 `rollback_failed_launch`，不写 `_rollback_failed_launch`）。公开与内部边界通过 `__all__`、子包划分与排列顺序表达；前导下划线仅用于 Python 特殊方法（`__init__`、`__getattr__`）或第三方框架强制要求的钩子。
- 只有承担独立阶段、状态约束或可复用计算时才提取辅助函数，不要为了表面行数把顺次执行的逻辑拆成层层转发的薄包装。
- 一方源码文件超过 300 有效代码行，或单个函数超过 150 有效代码行（不含空行、纯注释与 docstring）时，应重新审视职责是否单一、结构是否易读。

## 函数契约、注释与 ASCII 流程图

代码和注释应让人一遍读懂意图与流程：既不把关键注释删成空壳，也不写空洞套话。

### 函数文档注释

所有公开函数，以及承担独立阶段、跨进程握手、数据库事务或关键状态约束的辅助函数，都要提供清晰的英文 docstring，说明四件事：

- 目的：完成什么阶段、判断或数据转换。
- 调用方：由哪条命令、工作流阶段或运行时调用。
- 输出与副作用：返回值，以及修改的内存状态或写入的磁盘文件。
- 生命周期约束：加锁顺序、配额占用、取消行为，以及失败回滚后保持成立的状态。

### 多阶段流程的 ASCII 流程图

工作流主循环、子流程、Agent 回合提交循环、跨进程握手以及会话启停和删除函数，应在 docstring 中附上简明的 ASCII 流程图（使用 `-->`、`+--`、`+->`），直观标出阶段顺序、分支条件与回滚路径：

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

- 在关键阶段切换、锁范围变化和异常恢复分支前添加简短的英文 `# Stage:` 或约束注释，说明语法本身看不出的先后顺序与资源移交关系。
- 不逐行复述显而易见的语法，不拿已删除的旧代码做对比，也不在注释里保留 PR 评审过程或对话记录。

## 错误处理与诊断输出

- 在入口边界统一校验：命令行参数冲突在 `cli/validation.py` 拦截（退出码 `2`），结构化输入用 Pydantic 校验，需要 Agent 当轮修正重提的错误在 MCP 工具中抛出 `ToolError`。
- 直接暴露异常状态：只捕获当前调用方能处理或需要回滚清理的异常，不用宽泛捕获、空结果或静默默认值掩盖缺失状态与逻辑错误。
- 区分输出流：Python 诊断日志统一使用经 `logging.py` 配置的 `from loguru import logger`；正式命令输出（`forersi list`、`--version`、`stopped session ...`）写入 `stdout`，参数用法错误写入 `stderr`。

## 文档标准

文档写给使用或扩展最终系统的读者，不是补丁记录或免责声明清单：

- 每篇文档只负责一件事：
  - `README.md` / `README_zh.md`：项目定位，以及从安装、启动、查看进展到停止清理的一条默认最短路径。
  - `docs/guide.md` / `docs/guide_zh.md`：编写任务、配置各 Agent 后端、运行中调控团队，以及查看工作进展页与 `report.md`。
  - `docs/cli.md` / `docs/cli_zh.md`：命令语法、参数、退出码与会话目录速查。
  - `docs/workflows.md` / `docs/workflows_zh.md`：运行时架构、内置工作流机制与自定义 Python 工作流 SDK 指南。
  - `tasks/*.md`：以清爽易读的自然语言写明具体任务的目标、评测标准、资源与时间预算、团队规模及启动评测命令，不复述系统默认值、内部 JSON 字段名、底层 MCP 工具/阶段名、语言样板话或内置提示词已执行的通用规则。
  - `CONTRIBUTING.md` 与 `docs/code-style.md`（及对应 `_zh.md`）：本地开发流程、验证方法与代码文档规范。
- 表达直白精简：先给最短可执行路径和明确结果，不生造数字口号、内部简称或学术包装词。同一事实只在唯一归属页面写一次，其余位置用链接指向；修改旧段落时先做减法，拆掉长从句与多层括号。
- 清晰分离常驻职责与单步指令：角色提示词中，`system.j2` 仅保留常驻职责边界、目录结构与核心状态契约；每轮 `<step>.j2` 只交代当轮现场状态、提交格式与两三句平实的决策原则。通用范式与硬约束边界归 `prompts/`（只划边界与优化动力，不点名具体案例，也不把单个案例换成泛化同义词菜单跨文件复述，写出后放到完全无关的任务领域仍须一字不改自然成立），领域生态导航与配套工具脚本归对应 `knowledge_base/`，确定性契约归工作流 Python 代码。
- 排版清爽，不使用加粗：用标题、短段落、列表、代码块与表格组织层次，不在 Markdown 正文或列表中使用粗体。
- 中英文原生撰写：同步更新 `*.md` 与 `*_zh.md` 并在顶部保留互链，保持命令、参数、公开 API 与路径完全一致，中文直接用简短自然的母语句式表达。
