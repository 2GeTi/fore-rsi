<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/forersi-dark.png">
    <img src="docs/assets/forersi-light.png" alt="ForeRSI" width="420">
  </picture>
</h1>

<p align="center">最好的 AI 使用者，是 AI 自己。<br>面向 Agent 团队的递归自我改进（RSI）框架</p>

<p align="center"><a href="README.md">English</a> | 简体中文 | <a href="https://shiweijiezero.github.io/fore-rsi/">项目主页</a> | <a href="https://shiweijiezero.github.io/fore-rsi/docs/zh/">在线文档</a> | <a href="https://discord.gg/kqXHuqgfhU">Discord</a> | <a href="https://github.com/shiweijiezero/fore-rsi/discussions">社区讨论</a> | <a href="#社区与参与贡献">微信交流群</a></p>

ForeRSI 是一个开源命令行工具与内置终端工作区，把本机已安装的 Claude Code、Codex、Antigravity 与 Pi 组织成协作工程团队。模型权重保持固定不变，系统在隔离的 Git 工作树里递归演进三层真实源码：目标任务代码、调度团队的 Python 工作流与校验钩子，以及 ForeRSI 自身的基础设施源码。成员分头深读一手源码与文献、编写探针并运行真实基准评测，只有通过零上下文全新会话盲审（有可用的异构模型家族时优先选用）的改动才会晋升合流。

<p align="center">
  <img src="docs/assets/forersi-demo_zh.svg" alt="ForeRSI 终端工作区演示：24 卡 MetaX C500X 1P2D SGLang 演进、探索图、Agent 团队协作与知识积累" width="840">
</p>

## 快速开始

使用 [uv](https://docs.astral.sh/uv/) 一行安装 ForeRSI（自动配置独立 Python 3.13 环境并注册 `forersi`、`fore-rsi` 与 `frsi`）：

```bash
uv tool install --python 3.13 forersi
```

安装后可在任意目录直接运行内置 CPU [房价回归预测](tasks/kaggle/house-prices-cpu_zh.md)示例（免 GPU、免克隆、免手动下载；省略 `--workflow` 默认走双层 `rsi-default`，加 `--workflow task-default` 可跑 10 分钟单层直跑模式），或进入你的任意 Git 仓库省略 `--task` 直接对话启动：

```bash
forersi --session house-prices --task house-prices-cpu_zh
forersi --session my-task --harness claude
```

若本机尚未安装对应 Agent CLI，启动时会自动下载并引导终端登录，随后打开成员窗格与 `Work progress` 界面。默认后端为 `pi`，通过 `--harness` 与 `--model` 可切换为 `claude`、`codex` 或 `agy`（`agy` 默认 `gemini-4-neon` 与 `high` 推理强度，其余后端默认 `medium`）。

会话默认设置 `$80` 美元预算上限（双层 `rsi-default` 下合并覆盖内外层开销）。如果想先低成本试跑（例如限制 `$5` 或 10 分钟），可在任务文件或 Coordinator 对话里直接说明预算，或在会话打开后按 `b` 实时调低（命令行 `--budget` 参数仅适用于 `forersi check`）。

<details>
<summary>更多安装方式（pip、源码可编辑安装、更新卸载与 HTTP 代理）</summary>

在 Python 3.13 及以上环境中通过 PyPI 安装：

```bash
pip install forersi
```

从源码可编辑安装（会一并编译内置 Rust 终端，需预先安装 [Rustup](https://rustup.rs/) 与系统 C/C++ 编译工具）：

```bash
uv tool install --python 3.13 -e .
```

如改用 `pip` 从源码安装，把虚拟环境建在 macOS 系统受保护目录（如 Desktop）之外，以免后台终端服务无法启动：

```bash
python3.13 -m venv "$HOME/.venvs/forersi"
source "$HOME/.venvs/forersi/bin/activate"
pip install -e .
```

更新或卸载（操作前先[停止正在运行的会话](#查看进展与控制会话)；卸载会保留已保存的会话目录）。若使用 `pip` 安装，改用后两行：

```bash
uv tool upgrade forersi
uv tool uninstall forersi
pip install --upgrade forersi
pip uninstall forersi
```

在源码目录修改了依赖、`setup.py` 或 `terminal/` 后，回到仓库根目录重新安装：

```bash
uv tool install --python 3.13 --reinstall -e .
```

网络环境需要代理下载 Agent CLI 或访问模型接口时，启动前先导出环境变量：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1,::1
```

</details>

## 真实硬件与算法实证

下方所有公开成绩均来自独立硬件基准实验、隔离 Git 工作树、只读评测锁与零上下文全新会话盲审（独立无历史 `Checker`）核验。

| 实证案例 | 硬件与强基线起点 | 经核验结果 | 防评测作弊护栏 |
| --- | --- | --- | --- |
| 24 卡大模型推理 | 沐曦 24 卡 C500X `1P2D`（SGLang 运行 `GLM-5.3-Flash-W8A8` + NextN）；`#0` 已开启 W8A8、CP8、DeepEP 低延迟、解码计算图与 NextN 五步投机（接受长度 `4.78`） | `c=128`：`3633.46` 升至 `6465.21 tok/s`（`+77.94%`，节点 `#81`）；`c=64`：`2978.59` 升至 `4779.39 tok/s`（`+60.46%`，节点 `#43`）；`c=32`：`1818.70` 升至 `3052.80 tok/s`（`+67.86%`，TPOT `8.96 ms`，节点 `#69`） | 1,792 条完整 ShareGPT（`#cached-token=0`）、`#69/#73` 无热钩子冷启动 `--hot-hook 0` 与 `#81` 洁净 `#69` 容器验证、双态 KL 与 GSM8K 29/30 持平（`96.67%`）、只读评测锁、零上下文累积 diff 盲审 |
| 容错量子编译 | Kaggle Google Quantum AI 官方参考电路，要求严格代数精确等价与加盐留出集零误差验证 | 50 余分支将官方综合得分从 `1.00x` 推至 `33.58x`（同构塔域算术、窗口贝祖解码与 C99 符号值编号及 IR 门对消） | `Checker` 在加盐留出集拦截破坏精确等价的小角度删门提交（`#14`） |
| 本地 CPU 示例 | 本机 4 线程 CPU，内置 MIT 许可 Ames 房价数据集（`--task house-prices-cpu_zh`） | 10 分钟内将冻结留出集 log-RMSE 降低 21.9%（`0.1462` 降至 `0.1142`） | `Checker` 在合流前拦截切分前全局目标编码的数据泄漏（`#2`） |

<p align="center">
  <img src="docs/assets/sglang-1p2d-3stage-evolution_zh.png" alt="24x MetaX C500X 1P2D SGLang 三阶段 61.9 小时端到端吞吐演进曲线与五角色并发活动时间轴" width="840">
</p>

<details>
<summary>沐曦 24 卡 1P2D 七项子机制归因、四重防作弊护栏与透明边界</summary>

从已开启全套生产配置的基线 `#0`（1,792 条完整 ShareGPT `3072` 输入 / `1024` 输出零截断压测下，`c=32` `1818.70 tok/s`、`c=64` `2978.59 tok/s`、`c=128` `3633.46 tok/s`，`GSM8K 29/30 = 96.67%`）出发，ForeRSI 经三阶段累计 `61.9 小时`活跃运行时长的演进，在算子、静态图、通信与调度上取得净增益。

核心吞吐提升来自七项经核验的机制，最终合流至统一主干 `#81`（`c=128` `6465.21 tok/s`、`c=64` `4768.76 tok/s`、`c=32` `3046.75 tok/s`，TPOT `8.95 ms`）：

- 线性注意力验证核：编写适配 `64-lane` 波前几何的 `WY6` 六阶并行 KDA 核函数。
- FFN 前置量化通信：在全 45 层 FFN 集合通信之前完成 INT8 量化，压缩跨卡流量。
- 多网卡 KV 传输：按双 PCIe 根亲和将 Mooncake 连续页条带化到四张 `200 Gb/s` RoCEv2 网卡。
- 头岛分片与精确采样：四卡 `MX1` 头岛分片配合保序 64 位整数 `argmax`，消除汇总热点。
- 投机草稿早裁剪：在 NextN 写入 KV 后将激活从 `6x` 提前裁剪为 `1x`。
- 双流专家分发：采用无损专家双流即时门铃与原地清零计数（`#69`，`c=32` 峰值 `3052.80 tok/s`，TPOT `8.96 ms`，与 `#43` 逐位一致 `k3_kl_max = 3.350301` 零漂移）。
- 预填重放与满桶合流：对齐预填重放槽位并解除 `POST_REPLAY` 双缓冲同步等待（`#73`，`6446.34 tok/s`），通过满桶门控预填栅栏将 `#69` 与 `#73` 合流进 `#81`。

每一项晋升成绩都受四重防评测作弊物理护栏约束。正式压测双端关闭前缀缓存（`--disable-radix-cache` 并在各阶段前后显式执行 `/flush_cache`，核验 `1792 / 1792` 零报错且 `#cached-token = 0`），其中 `#69` 与 `#73` 运行无热钩子冷启动 `--hot-hook 0`，合流主干 `#81` 在洁净 `#69` 常驻容器上通过 `hot_reload` 满量验证。输出校验覆盖无缓存与前缀缓存双态 teacher-forced KL 散度、GSM8K 零精度回退（`#0` 与 Stage 3 晋升主干均为 `29/30 = 96.67%` 严格持平）以及客户端重分词误差控制在 `0.034%` 以内。评测脚本加操作系统只读权限与 SHA-256 校验锁，全新零历史会话中的 `Checker` 通读相对 `#0` 的累积代码差异，作弊作废节点为 `0` 个（本场作者与 `Checker` 同为 `gemini-4-carbon`，框架支持另行配置异构模型家族）。

两项透明边界同样前置披露。`bfloat16` KDA 循环状态池相对 `#0` 的 `float32` 回退减半了显存与跨机状态带宽，属于有损精度折中，32K 至 64K 超长上下文递推漂移仍需单独补测覆盖。网卡拓扑方面，`#0` 采用单网卡默认参数 `mlx5_2`，调优阶段启用四张 PCIe 亲和网卡，同代码单网卡对照实验（`#184`，`5490.49` 对比 `5770.30 tok/s`）证实四网卡在 `c=128` 净贡献 `+279.81 tok/s`（`+5.10%`），其余端到端增益均来自算子、静态图与调度架构优化。

</details>

ForeRSI 同时在 `knowledge/{general,inference,quantum,workflows}` 下随包提供 57 篇九小节纯 Markdown 领域知识文章（`general` 18 篇、`inference` 19 篇、`quantum` 14 篇、`workflows` 6 篇），每篇均附带独立 `verify_probe.py` 验证脚本并在 15 秒时限内验证通过（详见[知识包目录](knowledge/README_zh.md)）。

## 运行自有任务与控制会话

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
- 挂载技能与知识包：在命令行传入 `--skill` 或 `--knowledge` 指定目录路径，或指定放在 Git 忽略目录 `local/skills/`、`local/knowledge/` 及用户配置目录里的名称，ForeRSI 会将它们快照进会话 `runtime/skills/` 与 `runtime/knowledge/`（见[挂载自定义与私有技能](docs/guide_zh.md#挂载自定义与私有技能)与[挂载自定义与私有知识包](docs/guide_zh.md#挂载自定义与私有知识包)）。
- 单队列多方向开 `--elastic-slots`：多条 `Explorer` 探索分支共用单台实验机或单个远端容器排队评测时，加上 `--elastic-slots` 允许角色在前序分支等待评测期间扩展至最高 2 倍槽位继续写新方案，防止实验排队堵住探索。

### 调大并发、多账号池与集群规模

从本地低预算试跑升级到多分支持续攻坚时，可按需从三个维度直接放大规模，无需重写工作流：

- 启用多账号并发池：在会话内按 `b` 打开账号与预算面板，为同一后端添加并勾选多个已登录账号即可自动分流席位与接力滚动限额；也可在启动或恢复时用 `--account-profile` 指定账号子集或固定席位（见[多订阅账号按席位并发分流](docs/guide_zh.md#多订阅账号按席位并发分流)）。
- 提高团队并发度：在 `my-task.md` 中或按 `b` 实时调高 `Explorer` 与 `Experimenter` 并发槽位数，多路分支共用单条实验队列时一并开启 `--elastic-slots`。
- 接入远端多卡集群：在任务书里配置免密 `ssh` 与 `rsync` 驱动远端容器，或用 `forersi --ssh <host>` 直接在远端主机启动并实时查看面板（见[编写任务说明](docs/guide_zh.md#编写任务说明)与[示例任务](tasks/README_zh.md)）。

### 查看进展与控制会话

在运行中的工作区内，点击左下角后台运行按钮，或先按 `Ctrl+B` 松开再按 `q`，即可退回当前 Shell 并保持团队在后台继续运行。停止运行中的会话并保存断点需连按两次 `Ctrl+C`；浏览已暂停或已结束的会话时，按一次 `Ctrl+C` 即可退出。

在 Shell 中查看、重连、停止、恢复或删除本地会话（没有 `forersi attach` 子命令；`forersi --session` 在运行中时直接接入实时 TUI，已暂停或结束时打开 `Work progress` 视图）：

```bash
forersi list
forersi --session house-prices
forersi stop --session house-prices
forersi resume --session house-prices
forersi delete --session house-prices
```

`forersi list` 输出四列状态表：

```text
SESSION       WORKFLOW     WORKFLOW_STATE  TERMINAL_SERVER
house-prices  rsi-default  running         running
```

当会话因触达时长、美元（默认 `$80`）或 Token 预算上限暂停时，执行 `forersi --session house-prices` 打开面板点击顶部提示栏的 `[+2h 并恢复]` 或 `[+$80 并恢复]`（或按 `b` 修改预算上限）。想开启新一轮会话并只读继承上一轮已验证的前沿节点时，传入 `--reference house-prices`。

正式启动长任务前，可用 `forersi check` 做半秒级零 Token 静态校验或打开交互式只读走查，核对工作流状态图、工具签名与完整渲染提示词（无头 `--timeout` 与 `--budget` 参数见 [CLI 参考](docs/cli_zh.md)）：

```bash
forersi check --task house-prices-cpu_zh --static-only
forersi check --workflow task-default --task house-prices-cpu_zh
```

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
| `sidecar-checker` | 通用子工作流 | 在全新上下文中执行独立盲审，有可用的异构模型家族时优先选用（搭配 `--reference` 单独运行或自动内嵌挂载） |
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
