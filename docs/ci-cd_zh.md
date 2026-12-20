<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 测试、CI 与 CD

[English](ci-cd.md) | 简体中文

ForeRSI 直接针对用户实际安装的发行包做自动化测试：每次 CI 与发版都会先构建出真实的 wheel 或源码包，在不写 Mock、不调用付费大模型接口的前提下跑通完整会话生命周期，全部通过隔离环境验收后再发布。

## 测试原则

- 只测完整链路与核心边界：在一条连贯流程里一次验通安装包导入、`forersi-terminal` 工作区启停、本地回环 MCP 工具调用、SQLite 谱系存储、实时 `report.md` 与 PNG 图表生成以及 `Work progress` 界面渲染，不为属性读取或简单转发函数堆砌细碎单测。
- 真实进程，零 Mock，零接口费用：测试直接跑在真实的 SQLite 数据库、本地套接字与终端服务进程上，不打假桩，也不在测试或 CI 中请求外部付费大模型接口。
- 在仓库外验证构建产物：可编辑安装（`-e .`）直接读取源码目录，容易漏掉未写进 `package-data` 的资源文件；CI 统一先构建 `.whl`，再装进仓库外独立目录运行测试。

## 端到端验证（`verify_e2e.py`）

在本地运行端到端验证脚本：

```bash
uv run --no-sync python scripts/verify_e2e.py
```

脚本启动后先切入短路径临时沙盒，隔离用户主目录与 `PATH`，避免碰乱本机在跑会话或受全局环境变量影响，随后按顺序检查四个阶段：

1. CLI 与组件发现：核对 `forersi --version` 与命令别名、管道模式 UTF-8 帮助输出及非法参数退出码 `2`。同时检查 `src/forersi/workflows/` 下全部内置工作流的自动发现与所有 Agent 后端适配器。
2. 终端工作区启动：启动后台 `forersi-terminal` 服务，写入 `sessions.sqlite3` 并挂载 Work progress 窗格。
3. 工作流运行时、MCP 与报告：运行确定性 `BaseWorkflow`，经 `tool_stdio.py` 发起真实本地 MCP 调用，并检查非法提交时的事务回退。随后写入指标与巡检记录，生成 `report.md` 与 PNG 趋势图，离屏渲染 `WorkProgressApp`。
4. 停止清理与缓存保留：查询会话列表后依次执行 `forersi stop` 与 `forersi delete`，确认终端服务进程、会话目录、失效 Git 工作树及 SQLite 绑定均已清理，同时完整保留 `--cache-dir` 下的共享缓存。

## 持续集成（`ci.yaml`）

[.github/workflows/ci.yaml](../.github/workflows/ci.yaml) 在 `ubuntu-latest` 上运行单个 `verify` 任务，只申请只读权限（`contents: read`），不挂载外部密钥：

```text
pull_request / push (main)
  |
  --> pre-commit（YAML/JSON/TOML、actionlint、ruff、三平台 ty 检查、仓库卫生检查；
                  改动涉及 terminal/ 或 docs/assets/ 时加跑三平台 rustfmt 与 clippy）
  --> [仅修改 Markdown 文档、非随包 tasks/*.md 或 site/ 时自动跳过构建]
        uv build --wheel --> twine check --strict
          --> 隔离环境 `uv run --isolated --no-project --with dist/*.whl`
              运行 `python -P scripts/verify_e2e.py`
```

同一分支推入新提交时会自动取消旧运行（`cancel-in-progress: true`），Zig 与 Cargo 编译缓存在同一台 Linux 执行机上跨轮复用。

## 持续交付（`release.yaml`）

[setup.py](../setup.py) 将 `forersi-terminal` 编译为独立可执行文件，输出不绑定特定 Python 小版本 ABI 的平台包（`py3-none-<platform>`）。每次发版只需构建 5 个原生平台 wheel 和 1 个源码包（`sdist`）。

[.github/workflows/release.yaml](../.github/workflows/release.yaml) 支持手动触发 `workflow_dispatch` 演练与推送 `v*` 标签正式发版：

```text
在 `main` 上推送 `vX.Y.Z` 标签（或手动运行 `workflow_dispatch` 演练）
  |
  +-- sdist          --> 核对标签与 `pyproject.toml` 一致 --> `uv build --sdist`
                         --> 隔离环境源码编译并运行 `verify_e2e.py`
  +-- linux-wheels   --> 构建 `manylinux_2_28`（`x86_64`、`aarch64`）与 `auditwheel`
                         --> 隔离环境运行 `verify_e2e.py`
  +-- native-wheels  --> 构建 `macos-15`（arm64/x86_64）、`windows-latest`（x86_64）
                         --> 隔离环境运行 `verify_e2e.py`
  |
  --> publish（仅推送 `refs/tags/v*` 时执行，`cancel-in-progress: false`）
        核对 5 个 wheel 与 1 个 sdist --> `SHA256SUMS` --> PyPI OIDC + GitHub Release
```

| 目标平台 | 构建产物 | 适用环境 |
| --- | --- | --- |
| Linux x86_64 | `py3-none-manylinux_2_28_x86_64.whl` | x86_64 Linux 工作站与 GPU 服务器（`glibc >= 2.28`） |
| Linux ARM64 | `py3-none-manylinux_2_28_aarch64.whl` | ARM64 Linux 主机及 GH200 / Grace Hopper 节点 |
| macOS Apple Silicon | `py3-none-macosx_11_0_arm64.whl` | Apple Silicon Mac |
| macOS Intel | `py3-none-macosx_10_15_x86_64.whl` | Intel Mac |
| Windows x86_64 | `py3-none-win_amd64.whl` | Windows 10/11 x64（静态链接 CRT 的 `forersi-terminal.exe`） |
| 源码归档包 | `forersi-<version>.tar.gz` | 配合 `uv` 或 `pip` 与 Rustup 从源码编译 |

## 发布新版本

1. 向 `main` 提交 Pull Request 更新 `pyproject.toml` 中的版本号（依赖变动时同步更新 `uv.lock`）。合入前可按需手动触发发版流程演练全部 6 个平台产物。
2. 基于已合入 `main` 的提交打标签并推送（将 `vX.Y.Z` 替换为实际版本号）：

```text
git fetch origin main
git tag -a vX.Y.Z origin/main -m "Release forersi vX.Y.Z"
git push origin vX.Y.Z
```

`release.yaml` 会校验标签号与 `pyproject.toml` 一致且属于 `main` 历史，在隔离沙盒验通全部 6 份构建产物后，通过 OIDC 免密钥发布到 PyPI 并同步创建 GitHub Release。

## 官网与文档站（`pages.yaml`）

[.github/workflows/pages.yaml](../.github/workflows/pages.yaml) 运行 [scripts/build_site.py](../scripts/build_site.py)，将静态主页 [site/](../site/) 与配对的中英文 Markdown 文档和示例任务渲染到 `_site/docs/`，在 `main` 推入相关更新或手动触发构建时自动部署到 GitHub Pages。
