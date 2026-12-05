# 为 ForeRSI 做贡献

[English](CONTRIBUTING.md) | 简体中文

欢迎为 ForeRSI 贡献代码、工作流、文档或问题反馈。本指南介绍本地开发环境搭建、模块职责边界、代码检查与验证、发行包构建以及 Pull Request 提交流程。

## 开发环境配置

从源码构建 ForeRSI 时，会一并编译 `terminal/` 下的内置 Rust 终端，并将其作为包数据与 Python 源码一起安装。请先安装 [uv](https://docs.astral.sh/uv/)、[Rustup](https://rustup.rs/) 以及系统 C/C++ 编译工具链，然后在仓库根目录执行可编辑安装：

```bash
uv tool install --python 3.13 -e .
```

安装完成后，修改 `src/fore_rsi/` 下的 Python 代码会直接作用于 `fore-rsi` 命令，无需手动激活虚拟环境。当修改了 `pyproject.toml`、`setup.py` 或 `terminal/` 下的 Rust 源码时，请重新执行 `uv tool install --python 3.13 --reinstall -e .`。使用虚拟环境配合 `pip install -e .` 等其他安装方式参见 [README_zh.md](README_zh.md#安装)。

## 仓库目录与模块职责

| 路径 | 职责说明 |
| --- | --- |
| `src/fore_rsi/__init__.py` | 按需延迟加载的公开 SDK 导出符号（`BaseWorkflow`、`SharedCache`、`BaseAgent`、`DefaultWorkflow`、`InferenceWorkflow`、`KnowledgeBase`、`Workgroup`、`Workgroups`、`AgentScheduler`、`ExpectedToolCalls`、`query_explorations`、`record_knowledge_entry`、`register_agent_tool` 及配置与状态类型）。 |
| `src/fore_rsi/cli/`、`main.py` | 命令行参数解析、组合校验与顶层命令分发。 |
| `src/fore_rsi/sessions/` | 独立工作流宿主进程启动与待命/恢复编排（`host.py`）、会话文件锁，以及基于 SQLite 的会话存储绑定管理（`manager.py`：`list`、`stop`、`delete`）。 |
| `src/fore_rsi/workflow_runtimes/` | 与具体工作流无关的运行时底座：`BaseWorkflow`、`SharedCache`、`WorkflowRunner`、`BaseAgent`、`Workgroups`、`AgentScheduler`、`Task`、`ExplorationPool`、`ExperimentReport`、`WatchdogReports`、`KnowledgeBase`、`MetaWorkflowStore` 与 `trajectory_digest`。 |
| `src/fore_rsi/rsi_workflows/` | 工作流发现与加载（支持 `fore_rsi.workflows` 插件入口点、`<session>/meta_workflow` 产物目录、`<file.py>[:ClassName]` 与 `module:ClassName` 路径）以及内置 `default`（`DefaultWorkflow`）、`inference`（`InferenceWorkflow`）与 `meta`（`MetaDefaultWorkflow`、`MetaInferenceWorkflow`）工作流。架构与扩展接口详见 [docs/workflows_zh.md](docs/workflows_zh.md)。 |
| `src/fore_rsi/agent_runtimes/` | 原生 Agent CLI 适配层（`pi`、`codex`、`claude_code`、`antigravity`）、安装与登录凭据检查、跨后端用量统计与模型定价（`usage.py`、`usage_store.py`、`pricing.py` 及各适配器下的 `<adapter>/usage.py`），以及本地回环 MCP 工具宿主（[tool_mcp.py](src/fore_rsi/agent_runtimes/tool_mcp.py)、`tool_stdio.py`）。 |
| `src/fore_rsi/reporting/` | 实时 `report.md` 与 `explorations/frontier_brief.md` 渲染、基线对比汇总表与 Matplotlib 趋势图生成。 |
| `src/fore_rsi/ui/tui/` | 终端工作区编排以及基于 Textual 的 `Work progress` 进展界面（探索谱系、团队视图、概览、工作流演进、成本、消息空间与知识库标签页）。 |
| `terminal/` | 内置 Rust 终端复用器与工作区服务端（`terminal/vendor/` 存放第三方上游依赖源码与补丁）。 |
| `docs/`、`tasks/` | 用户与开发者文档（`guide`、`cli`、`workflows`、`code-style`、`ci-cd`）及维护的示例任务文件。 |

## 代码与文档规范

完整的模块组织、核心逻辑前置、函数注释、ASCII 流程图与文档规范见 [docs/code-style_zh.md](docs/code-style_zh.md)：

- 结构与注释：`src/fore_rsi/` 根下仅保留顶层入口，子系统模块按领域归入对应子包。每个文件与类内部将核心类、主入口与主编排方法置于最上方，辅助函数与子组件下沉在主干之后；为所有公开函数和阶段级辅助函数编写完整清晰的英文 docstring，并在多阶段工作流、子流程与启停生命周期函数中使用 ASCII 流程图（`-->`、`+--`、`+->`）标明阶段流转与回滚路径。
- 诊断日志与输出流：Python 诊断日志统一使用 `from loguru import logger`。应用入口通过 [src/fore_rsi/logging.py](src/fore_rsi/logging.py) 配置日志输出，同步日志句柄由 Loguru 在进程退出时关闭，独立运行的进程各自使用独立的日志文件。命令正常输出（如 `fore-rsi list` 表格）写入 stdout，命令行用法错误写入 stderr，Agent 对话记录与实验产物保存在各自的会话存储模块中。
- 版本元数据：[pyproject.toml](pyproject.toml) 是包版本号的唯一来源。CLI 通过 `importlib.metadata` 读取已安装版本，[setup.py](setup.py) 在构建时将 `FORE_RSI_VERSION` 注入 Cargo 编译环境。
- 中英文文档同步：涉及用户可见行为、命令行参数、工作流 SDK 或开发流程的变更，需同步更新中英文文档（`README.md` 与 `README_zh.md`、`CONTRIBUTING.md` 与 `CONTRIBUTING_zh.md`、`docs/*.md` 与 `docs/*_zh.md`）。面向终态读者用标题、段落、列表、代码块与表格组织信息，不使用粗体强调标记，不堆砌防御性免责话术。中英文各自按母语技术文档习惯独立撰写，保持命令、参数、公开 API 名称与文件路径完全一致。
- 仓库卫生：切勿提交凭据、API 密钥、私有服务器地址、个人绝对路径或本地运行产物（`outputs/`、`cache/`、`build/`、`dist/`）。

## 代码检查与验证

使用 `uv` 安装 `pre-commit`，启用仓库钩子，并在提交 Pull Request 前对全部受管文件执行完整检查：

```bash
uv tool install pre-commit
pre-commit install
pre-commit run --all-files
```

钩子会依次运行仓库文件规范与结构化格式校验（YAML、JSON、TOML）、私钥与合并冲突检测、GitHub Actions 工作流检查（`actionlint`）、Python 字节码语法与静态检查（`python -I -m compileall -q src scripts terminal/scripts` 与 `ruff check`），以及针对 `terminal/Cargo.toml` 的 `cargo fmt --check` 和严格 `cargo clippy`（`-D warnings`）。

随后验证 CLI 入口，并实际运行受本次改动影响的会话命令或工作流路径：

```bash
fore-rsi --help
fore-rsi --version
python scripts/verify_e2e.py
```

请在 Pull Request 描述中记录实际执行的验证命令与观察到的结果。完整命令行选项说明见 [docs/cli_zh.md](docs/cli_zh.md)，端到端验证、CI 与多平台 CD 架构见 [docs/ci-cd_zh.md](docs/ci-cd_zh.md)。

## 构建发行包

在仓库根目录构建源码归档包（`.tar.gz`）与平台 wheel 包（`.whl`）：

```bash
uv build
```

构建产物输出至 `dist/`。平台 wheel 内置编译完成的 `fore-rsi-terminal` 可执行文件及运行时资源；源码包包含重新完整编译所需的 Python 与 Rust 文件。正式发布前，请在源码目录之外的干净环境中安装生成的 wheel，验证会话启动与退出的完整链路。

## 提交 Pull Request

日常开发基于 `develop` 分支推进。除维护者另有说明的发布分支修复外，请将功能、修复、重构与文档类 Pull Request 的目标分支设为 `develop`。

- 每个 Pull Request 聚焦单一职责。若改动涉及公开 SDK 接口、CLI 参数、会话存储结构或角色生命周期边界，请先提交 Issue 与维护者讨论方案。
- Pull Request 标题使用简短英文，以 `[Feature]`、`[Bugfix]`、`[Refactor]` 或 `[Docs]` 等分类前缀开头；Git 提交信息使用英文撰写。
- 在描述中清晰说明问题背景、改动后的行为以及实际运行的验证命令。

提交至 ForeRSI 的贡献遵循 [Apache License 2.0](LICENSE) 许可证发布。
