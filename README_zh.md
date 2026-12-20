<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center"><strong>最好的 AI 使用者，是 AI 自己。</strong><br>面向 Agent 团队的递归自我改进（RSI）框架</p>

<p align="center"><a href="README.md">English</a> | 简体中文 | <a href="https://shiweijiezero.github.io/fore-rsi/">项目主页</a> | <a href="https://shiweijiezero.github.io/fore-rsi/docs/zh/">在线文档</a> | <a href="https://discord.gg/kqXHuqgfhU">Discord</a> | <a href="https://github.com/shiweijiezero/fore-rsi/discussions">社区讨论</a> | <a href="#社区与参与贡献">微信交流群</a></p>

ForeRSI 将多个编程 Agent 组成职责明确的协作团队，在独立工作区并行探索思路、运行真实实验验证效果，并在三个层次上持续演化：

- 任务层：团队围绕具体代码库或研究课题并行尝试不同方案，依据真实评测数据决定保留哪些改动。
- 工作流层：监督团队复盘真实任务的原始轨迹，直接改写工作流代码与提示词以消除重复出现的流程瓶颈。
- 基础设施层：开发者与 Agent 将经过验证的工作流能力整理回 ForeRSI 的核心运行时、终端和内置工作流。

<p align="center">
  <img src="docs/assets/forersi-demo_zh.svg" alt="ForeRSI 终端工作区演示：任务启动、探索图、Agent 团队协作与知识库积累" width="840">
</p>

## 快速开始

按下面三步安装 ForeRSI、启动首个任务，并在运行过程中查看进展或启停会话。

### 安装

推荐使用 [uv](https://docs.astral.sh/uv/) 安装 ForeRSI。它会自动配置独立的 Python 3.13 环境，并注册 `forersi` 以及命令行别名 `fore-rsi` 和 `frsi`：

```bash
uv tool install --python 3.13 forersi
```

<details>
<summary>使用 pip 安装</summary>

在 Python 3.13 及以上环境中从 PyPI 安装：

```bash
pip install forersi
```

</details>

<details>
<summary>从源码可编辑安装</summary>

从源码构建会一并编译内置的 Rust 终端，需预先安装 [Rustup](https://rustup.rs/) 与系统 C/C++ 编译工具。在 ForeRSI 仓库根目录执行：

```bash
uv tool install --python 3.13 -e .
```

安装完成后，修改 `src/forersi/` 下的 Python 代码会直接生效。如果改用 `pip`，把虚拟环境建在 `Desktop` 等受 macOS 系统保护的目录之外，以免后台终端服务无法启动：

```bash
python3.13 -m venv "$HOME/.venvs/forersi"
source "$HOME/.venvs/forersi/bin/activate"
pip install -e .
```

运行 `forersi` 时保持该虚拟环境处于激活状态。

</details>

<details>
<summary>更新或卸载</summary>

更新或卸载前，先[停止正在运行的会话](#查看进展与控制会话)。卸载程序会保留已保存的会话产物目录。

使用 `uv` 或 `pip` 更新发布版：

```bash
uv tool upgrade forersi
```

```bash
pip install --upgrade forersi
```

卸载已安装的 ForeRSI：

```bash
uv tool uninstall forersi
```

```bash
pip uninstall forersi
```

在可编辑源码目录中修改了依赖、`setup.py` 或 `terminal/` 下的 Rust 源码后，回到仓库根目录重新安装：

```bash
uv tool install --python 3.13 --reinstall -e .
```

</details>

<details>
<summary>配置 HTTP 代理</summary>

如果网络环境需要通过代理下载 Agent CLI 或访问模型接口，可在安装或启动会话前导出环境变量，并将 `http://127.0.0.1:7890` 替换为实际代理地址：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### 启动首个任务

安装后可直接在普通笔记本 CPU 上运行内置的[房价回归预测（本地 CPU）](tasks/kaggle/house-prices-cpu_zh.md)示例任务，无需 GPU、无需克隆仓库，也无需手动下载数据：

```bash
forersi --session house-prices --task house-prices-cpu_zh
```

ForeRSI 默认选用 `--workflow task-default` 与 `--harness pi`。启动新会话前，若本机尚未安装对应后端 CLI，程序会自动安装并在终端内引导登录，随后打开各成员窗格与 `Work progress` 进展界面。界面首次启动默认为英文，点击左下角 `EN/中文` 即可切换为中文。

需要使用 `codex`、`claude` 或 `agy` 等后端时，可附加 `--harness` 与 `--model`。要在自己的项目目录里直接对话布置任务，进入项目目录后省略 `--task` 即可：

```bash
forersi --session my-task --harness claude
```

这会直接打开入口 Coordinator 对话窗格，由你输入优化目标、约束条件与评测命令。若有 GPU 环境，可继续尝试 [SGLang 吞吐优化任务](tasks/inference/sglang-throughput_zh.md)或查看[示例任务](tasks/README_zh.md)。编写任务模板、按角色混搭模型以及运行中调控团队的方法见[用户指南](docs/guide_zh.md)。

### 查看进展与控制会话

在运行中的 ForeRSI 终端工作区内，点击左下角底栏的 `detach`（切换中文后显示为 `后台运行`）或先按 `Ctrl+B` 松开再按 `q`，可让团队留在后台继续执行并退回当前 Shell。在运行中的会话里连按两次 `Ctrl+C` 会停止全部成员并保存断点与日志；在已暂停或已结束的会话界面按一次 `Ctrl+C` 即可退出。

在 Shell 中查看当前所有会话与状态：

```bash
forersi list
```

终端会输出四列状态表：

```text
SESSION       WORKFLOW      WORKFLOW_STATE  TERMINAL_SERVER
house-prices  task-default  running         running
```

随时重新打开运行中或已暂停的会话界面：

```bash
forersi --session house-prices
```

当 `house-prices` 已有记录时，该命令会打开 `Work progress` 进展页面，同时在 `outputs/house-prices/report.md` 持续更新汇总报告。

在 Shell 中停止正在运行的会话并保留断点与日志：

```bash
forersi stop --session house-prices
```

从保存的断点恢复继续运行：

```bash
forersi resume --session house-prices
```

删除会话记录与日志，同时保留跨会话共享缓存：

```bash
forersi delete --session house-prices
```

## 工作原理

<p align="center">
  <img src="docs/assets/improvement-loop_zh.png" alt="任务层中团队按工作流并行探索、实现改动并运行实验，由 Watchdog 持续巡检纠偏；工作流层设计候选工作流并在真实任务上验证后保存复用；基础设施层由开发者与 Agent 扩展核心模块并经人工确认合入。" width="720">
</p>

无论是解决具体业务课题还是演进工作流本身，ForeRSI 都从三个维度衡量每次推进：

- 效果：目标精度或吞吐延迟指标获得经过核验的实际提升。
- 效率：缩短从提出方案、改代码、跑实验到合流主干的端到端周期。
- 成本：让模型调用花费与实验硬件算力与真实收益相匹配。

### 任务循环与团队角色

围绕给定目标，任务层团队按三步循环迭代：

1. 探索方案：对照问题背景与已有实验数据，在约束范围内提出可检验的改进思路。
2. 实现改动：在独立工作区修改代码，明确需要测试的工况与验收项。
3. 实验验证：运行真实评测并确认环境清理干净，对比 `#0` 基线决定保留还是放弃分支。

内置通用任务工作流由五类角色分工协同：

| 角色 | 所属范围 | 核心职责 |
| --- | --- | --- |
| Coordinator | 会话入口 | 解析任务目标与约束，运行中调整团队规模与预算，响应用户指令 |
| Explorer | 探索池 | 研究问题与历史证据，在独立工作区实现单一核心思路，依据测量结果总结分支 |
| Checker | 独立盲审 | 在全新上下文中独立核对基线、代码改动、评测一致性与任务结束条件 |
| Experimenter | 实验池 | 调度共享硬件槽位，预筛排队分支，执行评测并确认资源释放 |
| Watchdog | 全程巡检 | 在物理进度异常时唤醒，核对原始代码改动与退出码，向方向健康的槽位同步客观事实，秒级打断跑偏回合以干净交接书重开，并修正无效测量记录 |

### 内置工作流与通用子工作流

所有内置工作流共用同一套调度、窗格管理与探索图存储。工作流层的 `rsi-default` 针对内层任务会话设计并热切换候选工作流；基础设施层的 `forersi-maintain` 在隔离 Git worktree 中将通用能力整理回 ForeRSI 主仓：

| `--workflow` | 所属层次 | 适用场景 |
| --- | --- | --- |
| `task-default` | 任务层 | 通用任务默认工作流，适合软件工程、表格建模与开放式研究课题 |
| `task-inference` | 任务层 | 面向 LLM 推理优化的领域工作流，涵盖算子、调度、KV 缓存、量化权重与多卡并发 |
| `rsi-default` | 工作流层 | 由 `Coordinator`、`Supervisor` 与 `Checker` 复盘任务运行记录并持续改进工作流目录 |
| `forersi-maintain` | 基础设施层 | 仓库维护工作流，配套 `.agents/skills/forersi-maintain/SKILL.md` 与 `scripts/verify_local.py` |
| `sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge` | 通用子工作流 | 独立盲审、单场会话巡检纠偏与知识编纂子工作流，可内嵌挂载或单独启动；其中 `sidecar-checker` 与 `sidecar-watchdog` 搭配 `--reference`，`sidecar-knowledge` 可独立运行 |
| `<dir>` 或 `<file.py>` | 自定义工作流 | 基于顶层 `forersi` SDK 编写的本地工作流目录、Python 脚本或 `module:ClassName` 目标 |

内置工作流包导航与编写自定义工作流的完整教程见[自定义工作流](docs/workflows_zh.md)。

## 文档导航

浏览[文档索引](docs/README_zh.md)或直接阅读对应章节：

| 文档 | 内容说明 |
| --- | --- |
| [用户指南](docs/guide_zh.md) | 编写任务文件、配置 `pi` / `codex` / `claude` / `agy` 后端、运行中调控团队及查看报告 |
| [CLI 参考](docs/cli_zh.md) | 命令语法、`list` 状态表、启动与日志参数、退出码与目录结构 |
| [自定义工作流](docs/workflows_zh.md) | 内置工作流包导航，以及使用 Python 编写、运行与打包自定义工作流的完整教程 |
| [示例任务](tasks/README_zh.md) | 可直接通过 `--task` 运行的 CPU 房价预测、SGLang 推理优化与工作流演进示例 |
| [贡献指南](CONTRIBUTING_zh.md) | 源码编译环境、本地检查脚本、发行包构建与 Pull Request 流程 |

## 社区与参与贡献

- Discord：加入 [ForeRSI Discord](https://discord.gg/kqXHuqgfhU) 与维护者和其他开发者实时交流。
- 社区讨论：使用答疑、工作流思路交流与成果分享欢迎前往 [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions)。
- 微信交流群：扫描下方二维码加入 ForeRSI 社区交流群。
- 问题反馈与案例提交：通过 [GitHub Issues 模板](https://github.com/shiweijiezero/fore-rsi/issues/new/choose)提交 Bug、新功能提案或可复现实验案例。
- 更新记录：各版本变更见 [CHANGELOG.md](CHANGELOG.md)。
- 参与贡献与规范：开发前置与提交流程见 [CONTRIBUTING_zh.md](CONTRIBUTING_zh.md)，同时遵守[行为准则](CODE_OF_CONDUCT.md)与[安全策略](SECURITY.md)。感谢所有[贡献者](https://github.com/shiweijiezero/fore-rsi/graphs/contributors)。

<p align="center">
  <img src="docs/assets/wechat-group.png" alt="ForeRSI 开源社区微信交流群二维码" width="220">
</p>

## 学术引用

```bibtex
@software{forersi2026,
  title   = {ForeRSI: Recursive Self-Improvement for Agent Teams},
  author  = {Weijie Shi and Yehong Xu and Xiaochuan Tian and Qiang Xu and
             Haolun Ma and Jiarun Liu and Jiayao Gong and Ting Zhu and
             Senyu Yang and Xinlei Pu and Kehao Miao and Junle Chen and
             Jounghoon Kim and Jia Zhu and Jiajie Xu and Yaguang Wu and
             Xiaofang Zhou},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/shiweijiezero/fore-rsi}
}
```

## 许可证

[Apache License 2.0](LICENSE)。
