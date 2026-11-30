<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fore-rsi-dark.png">
    <img src="docs/assets/fore-rsi-light.png" alt="ForeRSI" width="720">
  </picture>
</h1>

<p align="center">面向 Agent 团队的开源递归自我改进（RSI）框架，支持并行探索方案、协同实现改动并依托实验反馈持续迭代。</p>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

ForeRSI 将多个编码 Agent 组织成由实验反馈驱动的持续改进闭环。给定目标、资源预算与评测方式后，团队会并行提出候选方向、在独立工作区完成修改、执行基准测试或验证，并根据实测结果推进下一轮探索。

团队成员在 ForeRSI 终端内的原生 CLI 会话中运行，可直接协作与交接，避免单点转发瓶颈。运行期间，你可以随时查看探索谱系图、阅读成员对话，或通过 Coordinator（协调者）补充要求、调整团队并发配额。

## 快速开始

### 安装

推荐使用 [uv](https://docs.astral.sh/uv/) 安装，它会自动准备独立的 Python 3.13 环境并将 `fore-rsi` 加入 `PATH`：

```bash
uv tool install --python 3.13 fore-rsi
```

<details>
<summary>使用 pip 安装</summary>

在 Python 3.13 及以上环境中执行：

```bash
pip install fore-rsi
```

</details>

<details>
<summary>从源码可编辑安装</summary>

从源码构建会编译内置的 ForeRSI 终端，需要预先安装 [Rustup](https://rustup.rs/) 以及系统 C/C++ 构建工具。

在 ForeRSI 目录执行以下命令完成可编辑安装：

```bash
uv tool install --python 3.13 -e .
```

安装后修改 `src/` 下的 Python 代码会直接生效，无需手动激活虚拟环境。

若使用 `pip`，请先创建虚拟环境。在 macOS 上，请将虚拟环境建在 `Desktop` 等系统受保护目录之外，以确保后台终端服务正常启动：

```bash
python3.13 -m venv "$HOME/.venvs/fore-rsi"
source "$HOME/.venvs/fore-rsi/bin/activate"
pip install -e .
```

运行 `fore-rsi` 前需先激活该虚拟环境。

</details>

<details>
<summary>更新或卸载</summary>

更新或卸载前请先[停止正在运行的会话](#停止恢复或删除会话)。卸载程序不会删除已保存的会话数据。

通过 uv 安装发布版时：

```bash
# 更新
uv tool upgrade fore-rsi

# 卸载
uv tool uninstall fore-rsi
```

通过 pip 安装发布版时：

```bash
# 更新
pip install --upgrade fore-rsi

# 卸载
pip uninstall fore-rsi
```

源码可编辑安装如果调整了依赖、终端 Rust 代码或构建配置，请在 ForeRSI 根目录重新安装：

```bash
uv tool install --python 3.13 --reinstall -e .
```

使用 `pip` 可编辑安装时，在原虚拟环境中重新执行 `pip install -e .` 即可。

</details>

<details>
<summary>配置 HTTP 代理</summary>

若网络环境需要通过代理下载各后端 CLI 或访问模型服务，请在安装或启动会话前配置环境变量（将 `http://127.0.0.1:7890` 替换为实际代理地址）：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### 启动任务

在交互式终端中进入目标项目目录，指定会话名称并传入 Markdown 任务文件即可启动。例如，在 ForeRSI 根目录运行 [SGLang 吞吐优化任务](tasks/inference-optimization/sglang-throughput_zh.md)：

```bash
fore-rsi --session sglang-throughput \
  --task tasks/inference-optimization/sglang-throughput_zh.md
```

创建新会话前，若所选后端 CLI（默认为 `pi`，也可通过 `--harness` 选择 `codex`、`claude` 或 `antigravity`）尚未安装，ForeRSI 会自动调用官方安装器，检查登录与 API 凭据状态，并在终端内引导完成原生登录。进入工作区后，ForeRSI 会自动把任务文件发送给 Coordinator 并立即启动团队。

如果不传 `--task`，可以直接在对话中向 Coordinator 描述任务：

```bash
fore-rsi --session my-task
```

该命令会新建会话并聚焦到 Coordinator 对话窗格，你可以在聊天中说明目标、约束条件、评测命令与团队规模。任务模板、后端配置与运行中调控方法见[用户指南](docs/guide_zh.md)。

### 脱离终端与查看进展

希望让工作流在后台继续运行并返回当前 Shell 时，先按 `Ctrl+B`，松开后再按 `q`。在运行中的 ForeRSI 终端内连按两次 `Ctrl+C`（已结束的会话按一次 `Ctrl+C`）会停止整个会话，并保留已记录的数据。

在 Shell 中查看会话状态或重新打开工作区：

```bash
fore-rsi list
fore-rsi --session sglang-throughput
```

当 `sglang-throughput` 已有工作流记录时，`fore-rsi --session sglang-throughput` 会打开 ForeRSI 终端中的 `Work progress` 页面（已登录后端时会在侧栏同步挂载待命的 Coordinator，供你浏览探索谱系图、相对基线 `#0` 的指标收益与 Watchdog 巡查报告，并可随时按 `R` 或给 Coordinator 发消息触发全面恢复运行）。默认工作流还会在 `cache/workflows/sglang-throughput/report.md` 持续生成汇总报告。

### 停止、恢复或删除会话

可以在保留检查点、报告与记录的前提下暂停会话，稍后从断点无缝恢复继续执行，或在不再需要时彻底清理会话：

```bash
# 停止工作流与终端服务，保留检查点与会话数据
fore-rsi stop --session sglang-throughput

# 恢复已停止、异常中断或已结束的会话继续运行
fore-rsi resume --session sglang-throughput

# 停止会话并删除工作流目录及关联的原生 Agent 对话记录
fore-rsi delete --session sglang-throughput
```

## 工作机制

<p align="center">
  <img src="docs/assets/improvement-loop_zh.png" alt="Agent 团队并行探索方案、执行工作并开展实验，以反馈驱动下一轮改进；Watchdog 巡查全流程并提醒成员；人类与 Agent 持续改进任务工作流与 Watchdog。" width="720">
</p>

每项任务围绕以下反馈闭环推进迭代：

1. 探索方案：结合代码库、初始基线与既有实验数据，在约束范围内提出具体的候选优化或实现方向。
2. 执行实现：在独立的候选工作区中完成代码、配置或分析改动，准备可复现的验证命令。
3. 实验评估：运行经审核通过的基准测试、评测或检验，确认资源释放，并将实测指标与根基线 `#0` 及祖先父节点对比，决定采纳哪些改动并指导后续分支。

内置的 `default` 工作流通过五类角色协同运转：

| 角色 | 职责 |
| --- | --- |
| Coordinator | 将用户对话或 `--task` 文件解析为带版本号的任务声明，在运行中更新配额与约束，并转交外部操作员提供的实验结果 |
| Explorer | 研读代码与历史证据，提出探索方向，实现候选方案，并根据实验数据总结结论与采纳工况 |
| Checker | 依据实测与代码证据，审核候选方向、实现改动、实验命令、阶段进展以及全任务结束条件 |
| Experimenter | 认领授权范围内的实验资源，执行获批的实验命令，核实环境清理，并提交结构化指标报告 |
| Watchdog | 定期巡查探索记录与成员对话，识别停滞、重复踩坑或交接遗漏，向相关成员发送提醒并发布巡查报告 |

人类与 Agent 还可以基于历史任务的实验报告与 Watchdog 总结，进一步改进工作流设计与巡查规则，反哺后续任务。

## 自定义工作流

ForeRSI 工作流通过 Python 类定义团队角色、MCP 工具、提示词模板与调度子流程，可适配软件研发、推理系统优化、科学研究等不同场景。既可以通过 `--workflow module:ClassName` 直接运行本地工作流类，也可以通过 Python entry point 注册复用。设计与开发方式见[自定义工作流](docs/workflows_zh.md)。

## 文档导航

可浏览[文档索引](docs/README_zh.md)或直接查阅对应指南：

| 文档 | 内容说明 |
| --- | --- |
| [用户指南](docs/guide_zh.md) | 任务编写规范、Agent 后端（`pi`、`codex`、`claude`、`antigravity`）、运行中调控团队、查看 `Work progress` 与 `report.md` |
| [CLI 参考](docs/cli_zh.md) | 命令语法、`list` 状态说明、启动与日志选项、退出状态码及会话目录结构 |
| [自定义工作流](docs/workflows_zh.md) | 编写与注册自定义 RSI 工作流、角色定义、调度子流程与 MCP 工具 |
| [示例任务](tasks/README_zh.md) | 可直接通过 `--task` 启动的推理优化任务示例 |
| [贡献指南](CONTRIBUTING_zh.md) | 本地源码开发、pre-commit 检查、发行包构建与 Pull Request 规范 |

## 参与贡献

欢迎提交代码、文档与问题反馈。本地构建前置条件、验证方式与提交规范见[贡献指南](CONTRIBUTING_zh.md)，感谢所有[贡献者](https://github.com/shiweijiezero/fore-rsi/graphs/contributors)。

## 许可证

[Apache License 2.0](LICENSE)。
