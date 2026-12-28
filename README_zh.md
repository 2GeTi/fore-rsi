<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center">最好的 AI 使用者，是 AI 自己。<br>面向 Agent 团队的递归自我改进（RSI）框架</p>

<p align="center"><a href="README.md">English</a> | 简体中文 | <a href="https://shiweijiezero.github.io/fore-rsi/">项目主页</a> | <a href="https://shiweijiezero.github.io/fore-rsi/docs/zh/">在线文档</a> | <a href="https://discord.gg/kqXHuqgfhU">Discord</a> | <a href="https://github.com/shiweijiezero/fore-rsi/discussions">社区讨论</a> | <a href="#社区与参与贡献">微信交流群</a></p>

ForeRSI 是一个开源命令行工具与内置终端工作区，把本机已安装的 Claude Code、Codex、Antigravity 与 Pi 组织成协作工程团队。模型权重保持固定不变，系统在隔离的 Git 工作树里递归演进三层真实源码：目标任务代码、调度团队的 Python 工作流与校验钩子，以及 ForeRSI 自身的基础设施源码。成员分头深读一手源码与文献、编写探针并运行真实基准评测，只有通过跨模型家族零上下文盲审的改动才会晋升合流，适合无人值守运行数小时到数天的推理优化、算法竞赛与工程重构。

<p align="center">
  <img src="docs/assets/forersi-demo_zh.svg" alt="ForeRSI 终端工作区演示：任务启动、探索图、Agent 团队协作与知识积累" width="840">
</p>

## 快速开始

按下面四步安装 ForeRSI、试跑内置示例、运行自有任务与技能，并在运行过程中查看进展或启停会话。

### 安装

推荐使用 [uv](https://docs.astral.sh/uv/) 安装 ForeRSI。它会自动配置独立的 Python 3.13 环境，并注册 `forersi` 命令（同时提供别名 fore-rsi 和 frsi）：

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

安装完成后，修改 `src/forersi/` 下的 Python 代码会直接生效。如果改用 `pip`，把虚拟环境建在 macOS 系统受保护目录（如 Desktop）之外，以免后台终端服务无法启动：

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

在可编辑源码目录中修改了依赖、`setup.py` 或 Rust 终端源码后，回到仓库根目录重新安装：

```bash
uv tool install --python 3.13 --reinstall -e .
```

</details>

<details>
<summary>配置 HTTP 代理</summary>

如果网络环境需要通过代理下载 Agent CLI 或访问模型接口，可在安装或启动会话前导出环境变量，并将示例地址替换为实际代理端口：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

### 启动首个任务

安装后可在任意目录直接运行内置的[房价回归预测（本地 CPU）](tasks/kaggle/house-prices-cpu_zh.md)示例任务，无需 GPU、无需克隆仓库，也无需手动下载数据：

```bash
forersi --session house-prices --task house-prices-cpu_zh
```

若本机尚未安装对应 CLI，启动时会自动下载并在终端内引导登录，随后打开各成员窗格与 `Work progress` 进展界面（点击左下角语言按钮可切换中英文）。传入 `--harness` 与 `--model` 可改用 Claude Code、Codex 或 Antigravity（`agy` 默认 `gemini-4-neon` 与 `high` 推理强度，其余后端默认 `medium`）替代默认的 `pi` 后端：

```bash
forersi --session house-prices --task house-prices-cpu_zh --harness codex --model gpt-5.4
```

要在自己的仓库里先通过对话布置任务，进入项目目录后省略 `--task`，直接在 Coordinator 窗格输入优化目标与评测命令：

```bash
forersi --session my-task --harness claude
```

### 运行自己的任务与私有技能

拿着自有评测脚本、集群和私有诊断 Skill 跑无人值守任务时，可直接按下面的命令后台启动：

```bash
forersi --session my-serving \
  --workflow task-inference \
  --task my-task.md \
  --skill ./my-skills \
  --harness codex \
  --elastic-slots \
  --detach
```

启动自有任务时重点确认以下四项：

- 选对 `--workflow`：省略 `--workflow` 默认运行双层 `rsi-default`，无需额外的外层冷启动推理开销即可直接拉起内层任务会话，内层健康推进期外层保持 0 Token 休眠，仅在浮现流程瓶颈或整波结算时唤醒改进工作流。需要纯单层直跑时，代码工程、算法竞赛与表格建模传 `--workflow task-default`，大模型推理优化传 `--workflow task-inference` 并自动挂载内置五项推理加速技能。
- 写好 `my-task.md`：写清目标指标与不可退让的公平边界、结果写入 `$ARTIFACTS_DIR` 的评测命令、本地显卡配额或通过免密 `ssh` 与 `rsync` 驱动远端常驻容器的方式，以及角色并发和时长或费用预算（见[编写任务说明](docs/guide_zh.md#编写任务说明)与[示例任务](tasks/README_zh.md)）。
- 挂载技能与知识包：只在 `my-task.md` 正文里提名字不会加载外部路径。在命令行传入 `--skill` 或 `--knowledge` 指定目录路径，或指定放在 Git 忽略目录 `local/skills/`、`local/knowledge/` 及用户配置目录里的名称，ForeRSI 会将它们快照进会话 `runtime/skills/` 与 `runtime/knowledge/`。挂载后即可在任务书中按角色或 `Explorer` 分组分配专属子集（见[挂载自定义与私有技能](docs/guide_zh.md#挂载自定义与私有技能)与[挂载自定义与私有知识包](docs/guide_zh.md#挂载自定义与私有知识包)）。
- 单队列多方向开 `--elastic-slots`：多条 `Explorer` 探索分支共用单台实验机或单个远端容器排队评测时，加上 `--elastic-slots` 允许角色在前序分支等待评测期间扩展至最高 2 倍槽位继续写新方案，防止实验排队堵住探索。

### 查看进展与控制会话

在运行中的工作区内，点击左下角后台运行按钮，或先按 `Ctrl+B` 松开再按 `q`，即可退回当前 Shell 并保持团队在后台继续运行。停止运行中的会话并保存断点需连按两次 `Ctrl+C`；浏览已暂停或已结束的会话时，按一次 `Ctrl+C` 即可退出。

在 Shell 中查看本地所有会话与状态：

```bash
forersi list
```

终端会输出四列状态表：

```text
SESSION       WORKFLOW     WORKFLOW_STATE  TERMINAL_SERVER
house-prices  rsi-default  running         running
```

随时重新连回后台运行中或已保存的会话面板（注意没有 `forersi attach` 子命令；`forersi --session` 在会话运行中时直接接入实时 TUI，已暂停或结束时打开 `Work progress` 视图）：

```bash
forersi --session house-prices
```

已有记录的会话会直接聚焦 `Work progress` 进展页，同时在 `outputs/house-prices/report.md` 持续更新汇总报告。

在 Shell 中停止运行中的会话并保留断点与日志：

```bash
forersi stop --session house-prices
```

从保存的断点恢复继续运行（加上 `--detach` 可直接在后台续跑）：

```bash
forersi resume --session house-prices
```

当会话因触达时长、美元（默认 `$80`）或 Token 预算上限暂停时，执行 `forersi --session house-prices` 打开面板点击顶部提示栏的 `[+2h 并恢复]` 或 `[+$80 并恢复]`（或按 `b` 修改预算上限），也可以先 `forersi resume` 再在聊天窗通知 Coordinator 上调预算。想开启新一轮会话并只读继承上一轮已验证的前沿节点时，传入 `--reference house-prices`。

删除会话目录与对话日志，同时保留跨会话共享缓存：

```bash
forersi delete --session house-prices
```

正式启动长任务前，可用 `forersi check` 做半秒级零 Token 静态校验或打开交互式只读走查，核对工作流状态图、工具签名与完整渲染提示词（无头 `--timeout` 与 `--budget` 参数见 [CLI 参考](docs/cli_zh.md)）：

```bash
forersi check --task house-prices-cpu_zh --static-only
forersi check --workflow task-default --task house-prices-cpu_zh
```

## 真实硬件与算法实证

下方所有公开成绩均来自隔离 Git 工作树、只读评测脚本与跨模型家族零上下文盲审核验。

| 实证案例 | 硬件与强基线起点 | 经核验结果 | 防评测作弊护栏 |
| --- | --- | --- | --- |
| 24 卡大模型推理 | 沐曦 24 卡 C500X `1P2D`（SGLang 运行 `GLM-5.3-Flash-W8A8` + NextN）；`#0` 已开启 W8A8、CP8、DeepEP 低延迟、解码计算图与 NextN 五步投机（接受长度 `4.78`） | `c=32`：`1818.70` 升至 `3052.80 tok/s`（`+67.85%`，TPOT `8.96 ms`，节点 `#69`）；`c=128`：`3633.46` 升至 `6446.34 tok/s`（`+77.42%`，TTFT `4905.90 ms`，节点 `#73`） | 无热钩子冷启动 `--hot-hook 0` 满跑 1,792 条 ShareGPT（`#cached-token=0`）、双态 KL 与 GSM8K 100%、只读评测锁、零上下文累积 diff 盲审 |
| 容错量子编译 | Kaggle Google Quantum AI 官方参考电路，要求严格代数精确等价与加盐留出集零误差验证 | 50 余分支将官方综合得分从 `1.00x` 推至 `33.58x`（同构塔域算术、窗口贝祖解码与 C99 符号值编号及 IR 门对消） | `Checker` 在加盐留出集拦截破坏精确等价的小角度删门提交（`#14`） |
| 本地 CPU 示例 | 本机 4 线程 CPU，内置 MIT 许可 Ames 房价数据集（`--task house-prices-cpu_zh`） | 10 分钟内将冻结留出集 log-RMSE 降低 21.9%（`0.1462` 降至 `0.1142`） | `Checker` 在合流前拦截切分前全局目标编码的数据泄漏（`#2`） |

### 沐曦 24 卡 1P2D 分离式推理归因与透明边界

从全副武装的原版生产强基线 `#0`（1,792 条完整 ShareGPT `3072` 输入 / `1024` 输出零截断压测下，`c=32` `1818.70 tok/s`、`c=64` `2978.59 tok/s`、`c=128` `3633.46 tok/s`）出发，ForeRSI 经三阶段演进打通了算子、静态图、通信与调度全栈瓶颈。

核心增益来自七项经核验的子机制：适配 `64-lane` 波前几何的 `WY6` 六阶并行 KDA 线性注意力验证核、全 45 层 FFN 前置 INT8 量化汇聚通信、双 PCIe 根复合体亲和的四张 `200 Gb/s` RoCEv2 网卡 Mooncake 连续页条带化、四卡 `MX1` 头岛分片配保序 64 位整数精确 `argmax`、NextN 写 KV 后 `6x` 到 `1x` 激活早裁剪、无损专家双流即时门铃与原地清零分发计数（`#69`，与 `#43` 逐位一致 `k3_kl_max = 3.350301` 零漂移），以及预填重放槽位对齐与 `POST_REPLAY` 双缓冲去同步（`#73`）。

每一项晋升成绩都受四重防评测作弊物理护栏约束。正式计分轮一律在无热钩子、关闭性能分析器、双端开启 `--disable-radix-cache` 并于各阶段前后显式执行 `/flush_cache` 的全新干净容器进程下满跑 1,792 条请求（`--hot-hook 0`，`1792 / 1792` 零报错且 `#cached-token = 0`）。输出校验覆盖无缓存与前缀缓存双态 teacher-forced KL 散度、GSM8K 100% 准确率以及客户端重分词误差控制在 `0.034%` 以内。评测脚本加操作系统只读权限与 SHA-256 校验锁，跨模型家族 `Checker` 在零历史上下文中通读相对 `#0` 的累积代码差异，作弊作废节点为 `0` 个。

两项透明边界同样前置披露。`bfloat16` KDA 循环状态池相对 `#0` 的 `float32` 回退减半了显存与跨机状态带宽，属于有损精度折中，32K 至 64K 超长上下文递推漂移仍需单独补测覆盖。网卡拓扑方面，`#0` 采用单网卡默认参数 `mlx5_2`，调优阶段启用四张 PCIe 亲和网卡，同代码单网卡对照实验（`#184`）证实四网卡在 `c=128` 净贡献 `+279.81 tok/s`（`+5.10%`），其余端到端增益均来自算子、静态图与调度架构优化。

### 随包公开领域知识包与可执行验证探针

ForeRSI 在 `knowledge/{general,inference,quantum,workflows}` 下随包提供 53 篇九小节纯 Markdown 领域知识文章（`general` 18 篇、`inference` 19 篇、`quantum` 14 篇、`workflows` 2 篇），每篇均附带独立 `verify_probe.py` 验证脚本并在入库预检时以 15 秒时限实际运行通过（多数探针在 1 秒内跑完）。每张卡片将第 5 节的受限实验出处与第 2、6 节的三层跨平台适用边界分开，确保智能体在当前硬件上先跑探针验真再借鉴（详见[知识包目录](knowledge/README_zh.md)）。

## 工作原理

<p align="center">
  <img src="docs/assets/improvement-loop_zh.png" alt="任务层中团队按工作流并行探索、实现改动并运行实验，由 Watchdog 持续巡检纠偏；工作流层设计候选工作流并在真实任务上验证后保存复用；基础设施层由开发者与 Agent 扩展核心模块并经人工确认合入。" width="720">
</p>

ForeRSI 把自主改进拆成三个衔接的层次，并从效果（目标指标经核验的真实提升）、效率（从提出想法到验证合流的端到端速度）与成本（Token 与硬件算力投入同收益相匹配）三个角度衡量每次推进：

- 任务层：团队围绕具体代码库或研究课题并行尝试不同方案，依据真实评测数据与盲审结论保留有效改动。
- 工作流层：监督团队复盘真实任务的原始轨迹，当流程规则本身反复拖慢探索时，直接修改工作流代码与提示词并在内层会话上验证。
- 基础设施层：开发者与维护工作流在独立 Git 工作树中把通用能力整理回 ForeRSI 的核心运行时、内置终端与文档。

### 任务循环与团队角色

在每个任务会话内部，团队按三步循环推进：

1. 探索方案：并排对照 `#0` 基线、已有的合规开源实现与目标上限，通读外部完整源码与文献，优先复现或吸收更强的开源方案，再围绕主瓶颈提出单一核心改动。
2. 实现改动：在独立工作区完成编码，用轻量能力探针检验真实改进上限与关键中间结果（不只做不报错的连通自检），并明确正式评测工况。
3. 实验验证：在共享硬件槽位充分训练至预期目标水位并运行完整评测，拆解原始输出产物的行为分布与失分构成，经独立盲审核实后决定晋级或淘汰。

内置通用任务工作流由六类角色协同完成：

| 角色 | 所属范围 | 核心职责 |
| --- | --- | --- |
| Coordinator | 会话入口 | 解析任务目标与约束，运行中调整团队规模与预算，转达用户指令 |
| Explorer | 探索池 | 调研外部一手源码与已挂载知识，在独立工作区用探针核验假设，对照测量数据结项 |
| Checker | 独立盲审 | 在全新上下文中独立核对基线、代码改动、评测一致性、知识修订与任务结束条件 |
| Experimenter | 实验池 | 管理共享硬件槽位，执行评测并核实进程与设备清理干净 |
| Watchdog | 全程巡检 | 在物理进度异常时唤醒，核对代码改动与退出码，向健康槽位同步客观事实，打断跑偏回合以干净交接书重开，并修正无效测量记录 |
| Knowledge | 知识池 | 基于一手源码与实验轨迹提炼经核验的九小节知识文章，写时原地修订或删除已被推翻的旧结论，并异步主动拓荒未覆盖主瓶颈 |

### 内置工作流与通用子工作流

所有内置工作流共用同一套调度器、窗格管理与探索图存储：

| `--workflow` | 所属层次 | 适用场景 |
| --- | --- | --- |
| `rsi-default` | 工作流层 | 默认入口工作流，启动并监督内层任务会话，在流程规则成为瓶颈时在线演进工作流目录 |
| `task-default` | 任务层 | 单层直接运行的通用任务工作流，适合软件工程、算法竞赛、表格建模与开放研究课题 |
| `task-inference` | 任务层 | 单层直接运行的大模型推理优化工作流，覆盖算子、调度、KV 缓存与多卡并发 |
| `forersi-maintain` | 基础设施层 | 在隔离 Git 工作树中演进 ForeRSI 核心运行时、终端、内置工作流与文档 |
| `sidecar-checker` | 通用子工作流 | 在全新上下文中执行跨模型家族独立盲审（搭配 `--reference` 单独运行或自动内嵌挂载） |
| `sidecar-watchdog` | 通用子工作流 | 对运行中或已保存会话执行异常触发巡检与状态修复（搭配 `--reference` 或内嵌挂载） |
| `sidecar-knowledge-live` | 通用子工作流 | 在任务运行期间按结算批次整理实证卡片并异步主动拓荒盲区，写入 `<session>/knowledge/` |
| `sidecar-knowledge-distill` | 通用子工作流 | 从 `--reference` 历史会话提炼可迁移的通用机制与边界，合入目标持久知识包 |
| `sidecar-knowledge-survey` | 通用子工作流 | 交叉调研外部开源源码、完整论文与 Issue 历史，经本地探针验真后构建领域知识包 |
| 本地目录或 Python 目标 | 自定义工作流 | 基于顶层 `forersi` SDK 编写的工作流目录、脚本路径或模块类路径 |

内置工作流目录结构与编写自定义工作流的完整教程见[自定义工作流](docs/workflows_zh.md)。

## 文档导航

浏览[文档索引](docs/README_zh.md)或直接阅读对应章节：

| 文档 | 内容说明 |
| --- | --- |
| [用户指南](docs/guide_zh.md) | 选型工作流、编写任务书、挂载私有技能与知识包、配置四大后端凭据、管理后台与弹性并发会话及阅读报告 |
| [CLI 参考](docs/cli_zh.md) | 命令语法、`list` 状态表、启动与日志参数、退出码与目录结构 |
| [自定义工作流](docs/workflows_zh.md) | 内置工作流包导航，以及使用 Python 编写、预检、运行与打包自定义工作流的完整教程 |
| [示例任务](tasks/README_zh.md) | 可直接通过 `--task` 运行的 CPU 房价预测、SGLang 推理优化与工作流演进示例 |
| [可选技能目录](skills/README_zh.md) | 公共 `skills/` 与私有 `local/skills/` 目录结构及 `--skill` 按需挂载说明 |
| [知识包目录](knowledge/README_zh.md) | 公共 `knowledge/` 与私有 `local/knowledge/` 目录结构及 `--knowledge` 分席位挂载说明 |
| [贡献指南](CONTRIBUTING_zh.md) | 源码编译环境、本地检查脚本、发行包构建与 Pull Request 流程 |

## 社区与参与贡献

- Discord：加入 [ForeRSI Discord](https://discord.gg/kqXHuqgfhU) 与维护者和其他开发者实时交流。
- 社区讨论：使用答疑、工作流思路交流与成果分享欢迎前往 [GitHub Discussions](https://github.com/shiweijiezero/fore-rsi/discussions)。
- 微信交流群：扫描下方二维码加入 ForeRSI 社区交流群。
- 问题反馈与案例提交：通过 [GitHub Issues 模板](https://github.com/shiweijiezero/fore-rsi/issues/new/choose)提交 Bug、新功能提案或可复现实验案例。
- 更新记录：各版本变更见 [CHANGELOG.md](CHANGELOG.md)。
- 参与贡献与规范：开发前置与提交流程见 [CONTRIBUTING_zh.md](CONTRIBUTING_zh.md)，同时遵守[行为准则](CODE_OF_CONDUCT.md)与[安全策略](SECURITY.md)。

<p align="center">
  <img src="docs/assets/wechat-group.png" alt="ForeRSI 开源社区微信交流群二维码" width="220">
</p>

### 社区贡献者

感谢每一位提交代码、工作流、问题反馈、评测案例与文档改进的社区伙伴，每一次参与都在让开源 Agent 团队变得更扎实好用。

<p>
  <a href="https://github.com/shiweijiezero/fore-rsi/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=shiweijiezero/fore-rsi&columns=16" height="44" alt="ForeRSI 社区贡献者">
  </a>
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
