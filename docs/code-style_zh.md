<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI 代码规范

[English](code-style.md) | 简体中文

本文规定 ForeRSI 的子包边界、模块排布、函数注释、错误处理与 `.j2` 工作流提示词规范。

面向人类读者的文档写作标准见 [docs/doc-style_zh.md](doc-style_zh.md)；本地环境与验证命令见[贡献指南](../CONTRIBUTING_zh.md)。

## 子包职责边界

保持 `src/forersi/` 目录层次清晰，让维护者不用逐个点开文件就能看清某个功能归哪个子包负责：

- `src/forersi/` 根目录只放程序入口、共享配置、日志初始化、按需延迟加载的公开 SDK（`__init__.py`）与 PEP 561 类型声明标记（`py.typed`），具体子系统全部放进各自子包（目录表见[贡献指南](../CONTRIBUTING_zh.md)）。
- `workflow_runtimes/` 保持与具体工作流解耦，`agent_runtimes/` 只做原生 CLI 薄适配，`ui/tui/` 与 `ui/web/` 视图只读读取会话存储；不在 `terminal/vendor/` 上游源码里写 ForeRSI 业务逻辑。
- `src/forersi/workflows/` 下的每个内置工作流包各自声明 `workflow_name`，并在同目录维护 `README.md`、`workflow.py`、声明式状态机与驱动模块、`tools.py`、`prompts/` 与 `knowledge_base/`。
- MCP 工具只用于工作流状态流转、跨工作组唤醒和共享存储写入；角色自带原生工具能完成的命令执行与文件读写不再重复包装。

重构或删除旧代码前，先查 `git log -S/-L`、相关 GitHub Issue / PR 与内置 `knowledge_base/` 记录，确认不会碰坏跨平台、多后端、额度切换或存储兼容边界。衡量一段代码该不该留，看它在真实执行路径上有没有提升结果质量、速度或成本，而不只看“有没有人调、有没有测试”。替换旧实现时，配合全仓搜索和 `ty check` 在同一轮改动中把旧路径删干净。

## 核心逻辑置顶

每个文件都按“先主干、后细节”自顶向下排布，让读者打开第一屏就能看到主流程：

1. SPDX 许可证头与简明交代文件职责的模块 docstring。
2. 模块导入、常量与领域数据类型。
3. 核心有状态类与公开入口函数。
4. 阶段辅助函数、SQL 读写与序列化、回滚清理、布局计算与辅助 UI 组件。

类内部与文件拆分同样遵守同一原则：

- 把 `__init__` 与主公开入口（如 `run`、`run_workflow`）放在最上方，阶段辅助方法、事件回调与格式化函数放在下方。
- 使用完整清晰的英文领域命名，不加前导单下划线，也不用含糊缩写（写 `rollback_failed_launch`，不写 `_rollback_failed_launch`）。公开边界通过 `__all__`、子包结构与自顶向下顺序表达；前导下划线只留给 Python 特殊方法或第三方框架钩子。
- 需要一起读、一起改的逻辑留在同一个单一归属模块里，只把正交职责拆开（例如工作池排班与声明式状态驱动循环分离、SQLite 存储与只读界面分离）。
- 当一方源码文件超过 300 有效代码行，或单个函数超过 150 有效代码行（不含空行、注释与 docstring）时，通读完整文件收拢累积的分支膨胀，不要继续往文件末尾硬接代码。
- 不要按行数把顺次逻辑硬切成单调用方碎文件，不要在宿主类上留单行转发空壳、跨文件传多组平行可变字典、让子模块反向回调宿主，也不要在外部模块直接改写他人负责的持久化文件。

## 函数注释与 ASCII 流程图

### 函数 docstring

所有公开函数，以及负责跨进程握手、数据库事务、锁范围切换或关键状态约束的阶段函数，都用英文 docstring 交代清楚四件事：

- 目的：负责哪个阶段、判断或数据转换。
- 调用方：由哪条命令、工作流阶段或运行时调用。
- 输出与副作用：返回值，以及修改的内存状态或磁盘文件。
- 失败与回滚约束：加锁顺序、槽位占用、取消行为，以及出错回滚后保持干净的状态。

### 多阶段 ASCII 流程图

工作流主循环、状态驱动循环、角色回合提交循环、跨进程握手以及会话启停删除函数，在 docstring 中附上简明 ASCII 流程图（`-->`、`+--`、`+->`），一眼看清阶段顺序与异常回滚分支：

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

### 函数内注释

在关键阶段切换、锁范围变化和异常恢复分支前加简短英文 `# Stage:` 注释，点明单看语法看不出来的先后依赖。不逐行翻译显而易见的语法，不写与已删旧代码的对比，也不在代码里留 PR 评审对话记录。

## 错误处理与输出流

- 在入口边界统一校验：命令行参数冲突统一在 `cli/validation.py` 拦截（退出码 `2`）；结构化输入用 Pydantic 校验；需要角色当轮修正参数重提的错误在 MCP 处理函数中抛出 `ToolError`。
- 异常状态直接暴露：只捕获当前层能处理或需要回滚清理的异常，不用宽泛 `except` 或静默空默认值掩盖缺失状态。
- 区分输出流：Python 诊断日志统一走 `logging.py` 配置的 `from loguru import logger`，正常命令结果写到标准输出，参数用法错误写到标准错误流。

## 工作流 `.j2` 提示词与内置知识库

工作流 `.j2` 模板和随包分发的 `knowledge_base/` 都是可执行的工作流源码：

- `system.j2` 只放长期稳定的角色职责、目录约定与状态契约，方便命中提示词缓存；每轮 `<step>.j2` 只给当轮现场上下文、提交结构与两三句平实的判断原则。
- 通用工作方法只写进 `prompts/` 一处，领域资料和辅助脚本放进 `knowledge_base/`，确定性状态校验写进工作流 Python 代码，不在通用提示词里硬编码单次个案补丁或特定后端文件名。
