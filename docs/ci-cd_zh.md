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

## Pytest 测试套件与风洞模拟（`tests/`）

在本地运行完整测试套件：

```bash
uv run pytest tests/
```

每项测试都在短路径临时系统沙盒（`tests/conftest.py`）中执行，独立隔离用户主目录与 XDG 状态目录，不会影响本机在跑会话或个人配置。套件先跑内存级契约测试，再通过最外层本地 CLI 可执行程序（`pi` 与 `claude`）驱动未经修改的内置生产工作流完成 `@pytest.mark.e2e` 端到端风洞模拟：

1. CLI、存储与运行时契约：检查 `forersi --version` 与命令别名、非法参数退出码 `2`、内置工作流发现、本地回环 MCP 调用、`ExplorationPool` SQLite 与 Git 快照谱系、目录迁移自动重定位、`--ssh` 增量同步，以及 `WorkProgressApp` 离屏渲染。
2. `task-default` 多角色并发风洞流程：启动后台 `forersi-terminal` 服务并运行完整 `TaskDefaultWorkflow`、`SidecarCheckerWorkflow` 与 `SidecarWatchdogWorkflow`，覆盖多路 `Explorer` 与 `Experimenter` 并发、硬件单元租约、目录隔离多账号额度耗尽自动切换、回合边界干净上下文轮换、跨家族 `Checker` 盲审退回与晋升、`Watchdog` 更新 `knowledge_base/`，以及 `report.md` 与进展图表生成。
3. 暂停恢复、`--reference` 继承与 `rsi-default` 在线切流：验证 `forersi stop`、`forersi resume`、`--reference` 前沿节点继承、`RsiDefaultWorkflow` 实时 `.workflow-switch` 演进、亚毫秒级故障自动回滚与 `forersi delete` 会话清理。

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
              运行 `pytest tests/`
```

同一分支推入新提交时会自动取消旧运行（`cancel-in-progress: true`），Zig 与 Cargo 编译缓存在同一台 Linux 执行机上跨轮复用。

## 持续交付（`release.yaml`）

[setup.py](../setup.py) 将 `forersi-terminal` 编译为独立可执行文件，输出不绑定特定 Python 小版本 ABI 的平台包（`py3-none-<platform>`）。每次发版只需构建 5 个原生平台 wheel 和 1 个源码包（`sdist`）。

[.github/workflows/release.yaml](../.github/workflows/release.yaml) 支持手动触发 `workflow_dispatch` 演练与推送 `v*` 标签正式发版：

```text
在 `main` 上推送 `vX.Y.Z` 标签（或手动运行 `workflow_dispatch` 演练）
  |
  +-- sdist          --> 核对标签与 `pyproject.toml` 一致 --> `uv build --sdist`
                         --> 隔离环境源码编译并运行 `pytest tests/`
  +-- linux-wheels   --> 构建 `manylinux_2_28`（`x86_64`、`aarch64`）与 `auditwheel`
                         --> 隔离环境运行 `pytest tests/`
  +-- native-wheels  --> 构建 `macos-15`（arm64/x86_64）、`windows-latest`（x86_64）
                         --> 隔离环境运行 `pytest tests/`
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
