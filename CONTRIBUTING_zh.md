# 为 ForeRSI 做贡献

[English](CONTRIBUTING.md) | 简体中文

欢迎为 ForeRSI 贡献代码、工作流、文档或问题反馈。本指南介绍本地开发环境搭建、模块职责边界、代码检查与验证、发行包构建以及 Pull Request 提交流程。

## 开发环境配置

从源码构建 ForeRSI 时，会一并编译 `terminal/` 下的内置 Rust 终端，并将其作为包数据与 Python 源码一起安装。请先安装 [uv](https://docs.astral.sh/uv/)、[Rustup](https://rustup.rs/) 以及系统 C/C++ 编译工具链，然后在仓库根目录执行可编辑安装：

```bash
uv tool install --python 3.13 -e .
```

安装完成后，修改 `src/forersi/` 下的 Python 代码会直接作用于 `forersi` 命令，无需手动激活虚拟环境。当修改了 `pyproject.toml`、`setup.py` 或 `terminal/` 下的 Rust 源码时，请重新执行 `uv tool install --python 3.13 --reinstall -e .`。使用虚拟环境配合 `pip install -e .` 等其他安装方式参见 [README_zh.md](README_zh.md#安装)。

## 仓库目录与模块职责

| 路径 | 职责说明 |
| --- | --- |
| `src/forersi/__init__.py` | 按需延迟加载的公开 SDK 导出符号（`BaseWorkflow`、`SharedCache`、`BaseAgent`、`DefaultWorkflow`、`InferenceWorkflow`、`DefaultRsiWorkflow`、`preflight_workflow_directory`、`KnowledgeBase`、`Workgroup`、`Workgroups`、`AgentScheduler`、`ExpectedToolCalls`、`record_knowledge_entry`、`remove_knowledge_entry`、`register_agent_tool` 及配置与状态类型）。 |
| `src/forersi/cli/`、`main.py` | 命令行参数解析、组合校验与顶层命令分发。 |
| `src/forersi/sessions/` | 独立工作流宿主进程启动与待命/恢复编排（`host.py`）、会话文件锁，以及基于 SQLite 的会话存储绑定管理（`manager.py`：`list`、`stop`、`delete`）。 |
| `src/forersi/workflow_runtimes/` | 与具体工作流无关的运行时底座与工作流发现加载（`loader.py`：支持 `forersi.workflows` 插件入口点、含 `workflow.py` 的工作流目录、`<file.py>[:ClassName]` 与 `module:ClassName` 路径），以及 `BaseWorkflow`、`SharedCache`、`WorkflowRunner`、`BaseAgent`、`Workgroups`、`AgentScheduler`、`Task`、`ExplorationPool`、`ExperimentReport`、`WatchdogReports`、`KnowledgeBase` 与 `trajectory_digest`。 |
| `src/forersi/task_workflows/` | 内置第一层任务工作流：`default/`（`DefaultWorkflow`）与 `inference/`（`InferenceWorkflow`）。 |
| `src/forersi/rsi_workflows/` | 平行组织的内置第二层 RSI 工作流：`default/`（`DefaultRsiWorkflow`，对应 `--workflow rsi-default`），用于监督与改进任务工作流。架构与扩展接口详见 [docs/workflows_zh.md](docs/workflows_zh.md)。 |
| `src/forersi/agent_runtimes/` | 原生 Agent CLI 适配层（`pi`、`codex`、`claude_code`、`antigravity`）、安装与登录凭据检查、跨后端用量统计与模型定价（`usage.py`、`usage_store.py`、`pricing.py` 及各适配器下的 `<adapter>/usage.py`），以及本地回环 MCP 工具宿主（[tool_mcp.py](src/forersi/agent_runtimes/tool_mcp.py)、`tool_stdio.py`）。 |
| `src/forersi/reporting/` | 实时 `report.md` 与 `explorations/frontier_brief.md` 渲染、基线对比汇总表与 Matplotlib 趋势图生成。 |
| `src/forersi/ui/tui/` | 终端工作区编排以及基于 Textual 的 `Work progress` 进展界面（探索图、团队视图、概览、成本、消息空间与知识库标签页）。 |
| `terminal/` | 内置 Rust 终端复用器与工作区服务端（`terminal/vendor/` 存放第三方上游依赖源码与补丁）。 |
| `docs/`、`tasks/` | 用户与开发者文档（`guide`、`cli`、`workflows`、`code-style`、`ci-cd`）及维护的示例任务文件。 |

## 代码与文档规范

完整的模块组织、核心逻辑前置、函数注释、ASCII 流程图与文档规范见 [docs/code-style_zh.md](docs/code-style_zh.md)：

- 结构与注释：`src/forersi/` 根下仅保留顶层入口，子系统模块按领域归入对应子包。每个文件与类内部将核心类、主入口与主编排方法置于最上方，辅助函数与子组件下沉在主干之后；为所有公开函数和阶段级辅助函数编写完整清晰的英文 docstring，并在多阶段工作流、子流程与启停生命周期函数中使用 ASCII 流程图（`-->`、`+--`、`+->`）标明阶段流转与回滚路径。
- 诊断日志与输出流：Python 诊断日志统一使用 `from loguru import logger`。应用入口通过 [src/forersi/logging.py](src/forersi/logging.py) 配置日志输出，同步日志句柄由 Loguru 在进程退出时关闭，独立运行的进程各自使用独立的日志文件。命令正常输出（如 `forersi list` 表格）写入 stdout，命令行用法错误写入 stderr，Agent 对话记录与实验产物保存在各自的会话存储模块中。
- 版本元数据：[pyproject.toml](pyproject.toml) 是包版本号的唯一来源。CLI 通过 `importlib.metadata` 读取已安装版本，[setup.py](setup.py) 在构建时将 `FORERSI_VERSION` 注入 Cargo 编译环境。
- 中英文文档同步：涉及用户可见行为、命令行参数、工作流 SDK 或开发流程的变更，需同步更新中英文文档（`README.md` 与 `README_zh.md`、`CONTRIBUTING.md` 与 `CONTRIBUTING_zh.md`、`docs/*.md` 与 `docs/*_zh.md`）。面向终态读者用标题、段落、列表、代码块与表格组织信息，不使用粗体强调标记，不堆砌防御性免责话术。中英文各自按母语技术文档习惯独立撰写，保持命令、参数、公开 API 名称与文件路径完全一致。
- 仓库卫生：切勿提交凭据、API 密钥、私有服务器地址、个人绝对路径或本地运行产物（`outputs/`、`cache/`、`build/`、`dist/`）。

## 代码检查与验证

使用 `uv` 安装 `pre-commit`，启用仓库钩子，并在提交 Pull Request 前对全部受管文件执行完整检查：

```bash
uv tool install pre-commit
pre-commit install
pre-commit run --all-files
```

钩子会依次运行仓库文件规范与结构化格式校验（YAML、JSON、TOML）、私钥与合并冲突检测、GitHub Actions 工作流检查（`actionlint`）、Python 字节码语法与静态检查（`python -I -m compileall -q src scripts terminal/scripts` 与 `ruff check`），以及针对 `terminal/Cargo.toml` 的 `cargo fmt --check` 和跨平台三端（Linux `x86_64-unknown-linux-gnu`、macOS `aarch64-apple-darwin`、Windows `x86_64-pc-windows-gnu`）严格 `cargo clippy --tests`（`-D warnings`），在任意单一开发机上直接拦住非本机条件编译分支问题。

随后构建 wheel 并在与 CI 一致的仓库外净室隔离环境中执行端到端校验，同时实际运行受本次改动影响的会话命令或工作流路径：

```bash
forersi --help
forersi --version
uv build --wheel --out-dir dist
uvx twine check --strict dist/*.whl
(cd /tmp && uv run --isolated --no-project --python 3.13 --with "$OLDPWD"/dist/*.whl python -P "$OLDPWD/scripts/verify_e2e.py")
```

请在 Pull Request 描述中记录实际执行的验证命令与观察到的结果。完整命令行选项说明见 [docs/cli_zh.md](docs/cli_zh.md)，端到端验证、CI 与多平台 CD 架构见 [docs/ci-cd_zh.md](docs/ci-cd_zh.md)。

## 构建发行包

在仓库根目录构建源码归档包（`.tar.gz`）与平台 wheel 包（`.whl`）：

```bash
uv build
```

构建产物输出至 `dist/`。平台 wheel 内置编译完成的 `forersi-terminal` 可执行文件及运行时资源；源码包包含重新完整编译所需的 Python 与 Rust 文件。正式发布前，请在源码目录之外的干净环境中安装生成的 wheel，验证会话启动与退出的完整链路。

## 提交 Pull Request

日常开发直接面向 `main` 分支推进。除维护者另有说明的发布分支修复外，请将功能、修复、重构与文档类 Pull Request 的目标分支设为 `main`。

外部贡献者应从派生仓库（fork）提交 Pull Request。有主仓库写权限的维护者可以为每个 Pull Request 在主仓库创建一个短期分支。不要额外创建用于 CI 中转或刷新检查的分支；Pull Request 合并或关闭后应立即删除源分支。主仓库中的其他分支仅用于承载明确的长期开发任务及其多个关联 Pull Request。

使用 [PR 模板](.github/PULL_REQUEST_TEMPLATE_zh.md)（或[英文模板](.github/PULL_REQUEST_TEMPLATE.md)），保留 `TLDR`、`目的`（`Purpose`）和 `验证`（`Validation`），并删除不适用的章节。每个 Pull Request 聚焦单一职责，将改动动机与具体实现概要分开书写。若改动涉及公开 SDK 接口、CLI 参数、会话存储结构、角色生命周期边界或常驻 CI 任务，请先创建 Issue 或标题为 `[Proposal] RFC: <简短标题>` 的设计提案与维护者对齐方向。

面向用户的行为、命令、配置或状态输出发生变化时，应同步更新相关的中英文文档与示例。Pull Request 尚未准备好接受完整评审前，请保持草稿（Draft）状态。

提交者对所提交的全部代码负责（包括 AI 辅助生成的改动）。请逐行核查修改内容、确认来源与许可证合规，并在验证章节中仅记录实际执行过的命令、环境与结果，不复制冗长的原始执行日志。切勿提交密钥、模型凭据、私有服务器地址、个人绝对路径或本地运行产物。

## 分支与提交信息

分支名称应简短说明目的，例如：

```text
feat/standby-native-cli-wakeups
fix/scheduler-inbox-failover
docs/contributing-guide
refactor/workflow-tool-bindings
```

Pull Request 标题与 Git 提交信息统一使用英文并遵循 Conventional Commits 规范：

```text
feat(default-workflow): preserve metric-leading frontier checkouts
fix(terminal): enable scrollback and scrollbar drag on dormant panes
refactor(tui): align horizontal scrollbar hit boxes in Work progress
docs: add pull request templates and contributor guidelines
```

常用前缀包括 `feat`、`fix`、`docs`、`refactor`、`perf`、`ci` 和 `chore`。提交信息应准确描述实际变化，避免使用 `update` 或 `fix issues` 等笼统表述。

## 许可证

提交至 ForeRSI 的贡献将按照仓库的 [Apache License 2.0](LICENSE) 许可证发布。请确保你有权提交所包含的全部代码、文档与测试材料。
