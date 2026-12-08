<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 测试、CI 与 CD

[English](ci-cd.md) | 简体中文

ForeRSI 的自动化测试、持续集成（CI）与持续交付（CD）坚持大块、必要、简洁：构建真实发行包，在零 Mock、零付费大模型调用的前提下跑通一条完整的会话端到端链路，并自动发布经过净室验证的多平台产物。

## 核心原则

- 只做端到端与关键跨进程边界：将发行包安装、`forersi-terminal` 工作区启停、本地回环 MCP（`ToolMcpHost` + `tool_stdio.py`）、`ExplorationPool` SQLite/Markdown 持久化、`report.md` 报告生成与 `Work progress` 界面渲染收敛为一条完整闭环；不编写针对属性读取、字段透传、命令行参数映射或内部辅助函数的细碎小单测。
- 真实本地进程、零 Mock、零模型开销：基于真实 SQLite 文件、真实本地套接字、真实终端会话与真实构建产物执行验证，不使用 Mock 对象或 `monkeypatch` 替身，也不在自动化测试与 CI 中调用付费大模型 API。
- 直接验证打包产物：可编辑安装（`-e .`）直接读取源码树，容易掩盖 `package-data` 或 `MANIFEST.in` 漏配。CI 与 CD 统一先构建 `.whl`（及 `.tar.gz`），再在仓库外的独立隔离环境中安装并验证。

## 端到端验证入口

全仓自动化验证收敛在单一脚本 [scripts/verify_e2e.py](../scripts/verify_e2e.py)：

```bash
uv run --no-sync python scripts/verify_e2e.py
```

脚本在导入 `forersi` 前自动重入短路径临时沙盒（隔离 `HOME`、`XDG_*`、`APPDATA`、`LOCALAPPDATA`，并将 `PATH` 收紧至当前被测 Python 环境、`git` 与操作系统基础目录，屏蔽宿主机全局开发工具干扰），不触碰宿主机已有会话与索引，随后一次跑完四步完整闭环：

1. CLI 与包元数据校验：核对 `forersi --version`（含 `fore-rsi` 与 `frsi` 命令别名）、管道重定向下的 `--help` UTF-8 输出、冲突参数退出状态码（`2`）、`DefaultWorkflow` 加载，以及全部 `AGENT_ENTRY_POINTS` 运行时适配类导入。
2. 终端工作区启动：通过 `TuiRunner` 拉起后台 `forersi-terminal` 服务，写入 `sessions.sqlite3` 绑定并挂载 `Work progress` 窗格。
3. 工作流引擎、MCP 桥接、存储回滚与报告渲染：通过 `WorkflowRunner` 运行确定性的 `BaseWorkflow`，在 `ToolMcpHost` 发布 `@register_agent_tool` 工具并经随包分发的 `libexec/forersi/tool_stdio.py` 子进程发起真实 MCP 调用——验证缺失证据文件返回错误且不污染 `ExplorationPool`，随后提交有效 `ExperimentReport` 指标与 `WatchdogReports` 报告，调用 `write_task_report` 生成 `report.md` 与 PNG 趋势图，并以无头模式挂载 `WorkProgressApp` 校验探索图渲染。
4. 会话停止与清理：依次执行 `forersi list`、`forersi stop` 与 `forersi delete`，确认后台终端进程、会话产物目录、共享缓存仓库中的失效 git worktree 登记以及 `sessions.sqlite3` 记录全部清理干净，同时保留 `--cache-dir` 中的可复用缓存。

## 持续集成（`ci.yaml`）

[.github/workflows/ci.yaml](../.github/workflows/ci.yaml) 仅包含一个运行在 `ubuntu-latest` 上的 `verify` 任务，只读权限（`contents: read`）、零外部密钥：

```text
pull_request / push (main)
  |
  --> pre-commit（YAML/JSON/TOML、actionlint、Python 语法、ruff；涉及 terminal/ 或 docs/assets/ 时含 Linux、macOS 与 Windows 三端目标 rustfmt/clippy）
  --> [仅修改 Markdown 文档或 tasks/*.md 时自动跳过]
        uv build --wheel --> twine check --strict
          --> 仓库外净室执行 `uv run --isolated --no-project --with dist/*.whl python -P scripts/verify_e2e.py`
```

同一 PR 或同一分支上的旧流水线在新提交到达时自动取消（`cancel-in-progress: true`）；Zig 工具链与 Cargo 编译产物跨次缓存并在单台 Linux 执行机内直接复用于打包步骤，避免拆碎为多个重复拉取环境的子任务。

## 持续交付（`release.yaml`）

[setup.py](../setup.py) 通过 `Binding.Exec` 将 `forersi-terminal` 编译为独立可执行文件，输出与 Python 小版本 ABI 解耦的平台包（`py3-none-<platform>`）。因此 CD 只需构建 5 个原生平台 wheel 与 1 个源码包（`sdist`），无需按 Python 版本做笛卡尔积编译。

[.github/workflows/release.yaml](../.github/workflows/release.yaml) 同时支持 `workflow_dispatch` 多平台发布前演练与 `v*` 标签正式发布：

```text
在 `main` 上推送 `vX.Y.Z` 标签（或手动触发 `workflow_dispatch` 演练）
  |
  +-- sdist          --> 校验 `vX.Y.Z` == `pyproject.toml` 且提交已合入 `main` --> `uv build --sdist` --> 净室源码编译并运行 `verify_e2e.py`
  +-- linux-wheels   --> `manylinux_2_28`（`x86_64`、`aarch64`）+ `auditwheel repair` --> 净室运行 `verify_e2e.py`
  +-- native-wheels  --> `macos-15` (arm64)、`macos-15-intel` (x86_64)、`windows-latest` (x86_64) --> 净室运行 `verify_e2e.py`
  |
  --> publish（仅限推送 `refs/tags/v*` 触发，`cancel-in-progress: false`，环境 `pypi`）
        核验全部 5 个平台 wheel + 1 个 sdist --> 生成 `SHA256SUMS` --> PyPI OIDC 免密钥可信发布 + GitHub Release 挂载
```

| 目标平台 | 构建产物 | 适用环境 |
| --- | --- | --- |
| Linux x86_64 | `py3-none-manylinux_2_28_x86_64.whl` | x86_64 Linux 工作站与主流 GPU 节点（`glibc >= 2.28`） |
| Linux ARM64 | `py3-none-manylinux_2_28_aarch64.whl` | ARM64 Linux 服务器及 GH200 / Grace Hopper 节点 |
| macOS Apple Silicon | `py3-none-macosx_11_0_arm64.whl` | Apple Silicon macOS 工作站 |
| macOS Intel | `py3-none-macosx_10_15_x86_64.whl` | Intel macOS 工作站 |
| Windows x86_64 | `py3-none-win_amd64.whl` | Windows 10/11 x64 工作站（静态链接 CRT 的 `forersi-terminal.exe`） |
| 源码归档包 | `forersi-<version>.tar.gz` | 配合 `uv` / `pip` 与 Rustup 的源码回退构建 |

## 版本发布流程

1. 在面向 `main` 的 Pull Request 中更新 `pyproject.toml` 中的 `version`（及对应的 `uv.lock`），可按需通过 `workflow_dispatch` 触发 `Release` 演练全部 6 个目标产物的构建与净室验证，通过后合入 `main`。
2. 基于已合入 `main` 的提交打标并推送：

```bash
git fetch origin main
git tag -a vX.Y.Z origin/main -m "Release forersi vX.Y.Z"
git push origin vX.Y.Z
```

`release.yaml` 会自动核验标签与 `pyproject.toml` 版本一致且指向 `main` 分支历史中的提交，完成全平台净室构建与端到端验证后，通过 OIDC 可信发布自动推送至 PyPI 并创建 GitHub Release。
