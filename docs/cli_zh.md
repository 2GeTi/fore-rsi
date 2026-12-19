<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI CLI 参考

[English](cli.md) | 简体中文

本文列出 `forersi` 的命令语法、参数说明、退出码与存储目录结构。任务编写、各后端登录配置、运行中调控团队及 `Work progress` 使用说明见[用户指南](guide_zh.md)。

## 命令语法

```text
forersi [SESSION_OPTIONS] [--ssh HOST] [LOGGING_OPTIONS]
forersi [SESSION_OPTIONS] [--detach] [WORKFLOW_OPTIONS] [LOGGING_OPTIONS] [run]
forersi [SESSION_OPTIONS] [--ssh HOST] [--detach] [--workflow SPEC] [--cache-dir PATH] [--model STR] [--effort LEVEL] [--max-attempts INT] [--[no-]elastic-slots] [--[no-]auto-resume-on-quota-reset] [LOGGING_OPTIONS] resume
forersi [LOGGING_OPTIONS] [--ssh HOST] [--output-dir PATH] list
forersi [LOGGING_OPTIONS] [--ssh HOST] [--output-dir PATH] stop --session NAME | DIR
forersi [LOGGING_OPTIONS] [--output-dir PATH] delete --session NAME | DIR
forersi -h | --help
forersi --version
```

参数名中的连字符与下划线等价（如 `--max-attempts` 与 `--max_attempts`），传值支持 `--option VALUE` 和 `--option=VALUE` 两种写法。所有命令也可用别名 `fore-rsi` 或 `frsi` 调用。

## 子命令

### 默认动作与 `run`

新建工作流会话，或打开已有会话的 `Work progress` 界面：

```bash
# 新建会话；若 sglang-throughput 已有记录，则直接打开 Work progress
forersi --session sglang-throughput

# 显式指定工作流、后端、模型与任务文件新建会话（要求同名会话尚不存在）
forersi run --session sglang-throughput \
  --workflow task-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput_zh.md

# 新开一轮会话，并将一个或多个历史会话作为只读参考挂载给团队
forersi --session sglang-round2 \
  --workflow task-inference \
  --reference sglang-throughput sglang-baseline-exp \
  --task tasks/inference/sglang-throughput_zh.md
```

- 默认需在交互式终端（TTY）中运行；加 `--detach` 时会在后台启动终端服务和工作流宿主（要求后端已完成非交互式认证），向 `stdout` 打印确认信息后立即返回，便于脚本或外层 `rsi-default` 工作流直接管理内层任务会话。
- 省略 `run` 子命令时：若目标会话（默认名为 `default`）尚无 `runtime/workflow.json`，则新建并启动工作流；若已有记录且未传入冲突的 `--workflow`、`--task`、`--harness` 或 `--reference`，则直接打开该会话。打开已停止的会话时，Coordinator 与历史成员窗格保持零子进程待命（点击查看窗格时才按需唤醒 CLI），可随时点击左侧栏底部的 `▶ 恢复运行` 或给 Coordinator 发消息恢复执行。
- 显式写 `run`（或对已有会话传入不同的 `--workflow`、`--task`、`--harness`、`--reference`）且同名会话已有工作流记录时，以退出码 `2` 报错退出（仅存在同名终端快照时退出码为 `1`）。
- 新建会话前，若所选后端 CLI 未安装，ForeRSI 会自动安装并检查登录凭据，按需在终端内引导登录或目录信任确认。
- 在 ForeRSI 终端内点击左下角 `后台运行`（或按 `Ctrl+B` 松开再按 `q`），可退回 Shell 并让运行中的会话继续留在后台；若只是查看已停止的会话而未恢复运行，退出时会自动关闭待命服务。在运行中的会话里连按两次 `Ctrl+C` 会停止工作流与终端服务并保留断点与记录文件；在待命或离线归档视图中按一次 `Ctrl+C` 即可退出。

### `resume`

从已保存的任务版本、累计活跃计时、共享文档和检查点恢复已有会话：

```bash
# 恢复指定会话
forersi resume --session sglang-throughput

# 恢复时按需更换工作流、入口模型/推理强度或重试上限
forersi resume --session sglang-throughput --model gpt-5.4 --effort high
forersi resume --session sglang-throughput --workflow outputs/rsi-inference/workspaces/1-streamlined-inference
```

- 默认需在交互式终端执行（加 `--detach` 可在后台无头恢复），且目标会话必须已存在；会话不存在或传入了 `--task`、`--harness`、`--reference` 时以退出码 `2` 退出。
- 会话已在 `running` 状态时直接重连；处于 `stopped`、`interrupted`、`failed` 或 `completed` 状态时，先检查后端凭据再恢复运行。
- 未触发全任务停止锁时，会自动接续在途探索分支、候选工作区以及排队或中断的实验（由 Experimenter 先自检清理上次残留的测试进程）；若上次因预算到点、满足 `stop_conditions`、用户主动终止或正常完成后停机，则打开 Coordinator 窗格等待用户补充指令再继续。

### `list`

列出已绑定存储路径的工作流会话、`--output-dir` 下未绑定的会话记录以及本机终端会话：

```bash
forersi list
```

支持交互式与非交互式 Shell，向 `stdout` 输出 `SESSION`、`WORKFLOW`、`WORKFLOW_STATE`、`TERMINAL_SERVER` 四列表格，不接受 `--session` 或工作流参数，不修改任何磁盘记录。

`WORKFLOW_STATE` 取值说明：

| 状态值 | 含义 |
| --- | --- |
| `running` | 记录为 `running`，且本机存在 PID 与启动时间均匹配的存活宿主进程 |
| `completed` | 工作流已正常跑完全部任务 |
| `stopped` | 通过 `forersi stop`、`Ctrl+C`、Coordinator 指令、预算到点、满足停止条件或因额度/断网保护平稳停机 |
| `failed` | 工作流宿主因未捕获异常退出 |
| `interrupted` | 记录仍为 `running`，但宿主进程已不在（或 PID 已被其他进程复用） |
| `incompatible` | 旧版或损坏的会话格式，可用 `forersi delete --session NAME` 清理 |
| `unknown` | 缺少进程标识信息，或操作系统拒绝查询该进程 |
| `—` | 尚无 `runtime/workflow.json` 记录 |

`TERMINAL_SERVER` 取值说明：

| 状态值 | 含义 |
| --- | --- |
| `running` | 该会话的终端服务正在运行 |
| `stopped` | 存在终端会话快照，且终端服务已停止 |
| `unavailable` | 终端会话存在，但连接终端服务时出错 |
| `—` | 尚无本地终端会话记录 |

### `stop`

停止指定会话的工作流宿主与终端服务，保留全部会话数据和路径绑定：

```bash
forersi stop --session sglang-throughput
```

- 支持交互式与非交互式 Shell，必须传入 `--session NAME | DIR`（默认会话传 `--session default`，配合 `--ssh` 时传远程单层会话名称）。
- 按绑定的产物目录定位工作流，等工作流清理完毕后再停终端服务，并向 `stdout` 输出 `stopped session NAME`。
- 对已停止的会话重复执行返回退出码 `0`；会话不存在时返回退出码 `1`。

### `delete`

停止指定会话，并彻底删除其产物目录、关联的原生 Agent 对话记录、终端快照及路径绑定：

```bash
forersi delete --session sglang-throughput
```

- 支持交互式与非交互式 Shell，必须传入 `--session NAME | DIR`（默认会话传 `--session default`）。
- 依次停止工作流、删除终端会话、清理该会话创建的 Agent 对话文件、删除 `<output-dir>/<session>/`、移除 `sessions.sqlite3` 绑定记录，并清理 `<cache-dir>/repos/` 中指向该会话的失效 `git worktree` 登记，最后向 `stdout` 输出 `deleted session NAME`。
- 只有工作流记录或只有终端记录的半残留会话也能正常清理；若工作流停止失败，命令会报错并保留目录。
- 不会删除 `--cache-dir` 中的跨会话共享缓存，也不会影响你在 ForeRSI 之外使用的个人 CLI 配置与历史聊天记录。

### 跨机器会话迁移与继续运行

每个 `<output-dir>/<session>/` 会话目录在运行中与暂停后始终保持完整自包含。把会话文件夹直接复制到另一台电脑（通过 `scp -r`、`rsync`、`cp -r` 或文件管理器），再把文件夹名或文件夹路径直接传给 `--session` 或 `--reference` 即可打开或继续运行，无需额外的 `export` 或 `import` 命令：

```bash
# 直接传入复制过来的会话目录路径打开或继续运行
forersi --session ~/Downloads/sglang-throughput
forersi resume --session ~/Downloads/sglang-throughput

# 或把文件夹放到 ./outputs/（或当前工作目录）下，直接传文件夹名
forersi resume --session sglang-throughput
```

- 会话在运行过程中会自动将外部任务 Markdown、外部目录型工作流定义、外部 `#0` 基线工作区（`workspaces/0-portable`）与外部原生 CLI 对话记录增量保存在 `<output-dir>/<session>/` 内部，即使运行中途或意外中断后直接拷走文件夹也不会丢失上下文。
- 向 `forersi --session ...`、`forersi resume --session ...` 或 `--reference ...` 传入迁移后的文件夹名或文件夹路径时，会自动清理源机器残留的锁文件与临时启停控制标记，将任务、工作流、缓存、子工作流、SQLite 工作区路径与 Git worktree 元数据重定位到当前机器，并将源机器独有的原生 CLI 会话句柄归入 `.history-ids`（完整保留对话记录与 Token 账本）。通过 `--session` 打开的主会话会注册到 `sessions.sqlite3`，而 `--reference` 仅以只读方式挂载历史会话目录而不修改 `sessions.sqlite3`（`forersi list` 保持纯只读扫描，不改写磁盘文件）。

### 使用 `--ssh` 本地渲染查看远程服务器会话

工作流在远程服务器上运行时，可在本机通过 `--ssh` 只同步结构化增量数据并在本机原生终端渲染 `Work progress` 界面：

```bash
# 列出远程服务器上的全部会话
forersi list --ssh user@gpu-server

# 通过 SSH 增量同步远程会话数据并在本机渲染完整界面
forersi --ssh user@gpu-server --session sglang-throughput

# 从本机恢复或停止远程会话
forersi resume --ssh user@gpu-server --detach --session sglang-throughput
forersi stop --ssh user@gpu-server --session sglang-throughput
```

- 仅复用单条持久化 `ssh` 标准输入输出通道（无需在服务器开放额外端口或配置后台服务），按需增量同步压缩后的状态记录、`explorations/lineage.sqlite3` 原子在线快照及尾部截断的成员对话记录至本机 `<user-state-dir>/remote_sessions/`。
- `Work progress` 二维图谱、高清 Matplotlib 图表及历史对话窗格均在本机原生终端本地渲染，同时将本机侧栏触发的 `暂停`、`终止`、`恢复运行`、预算修订与额度重置自动恢复偏好反向同步回远程服务器；关闭本机查看窗口不会中断远程服务器上正在执行的工作流。

## 参数说明

### 通用与会话参数

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `-h`, `--help` | — | 打印帮助信息并以退出码 `0` 退出 |
| `--version` | — | 向 `stdout` 输出 `forersi <version>` 并以退出码 `0` 退出 |
| `--session NAME \| DIR` | `default`（`stop` 与 `delete` 必填，`list` 禁用） | 会话名称或本地会话目录路径（自动重定位路径并就地注册；配合 `--ssh` 时为远程单层会话名称） |
| `--ssh HOST` | — | 远程 SSH 主机（`[user@]host` 或 SSH 配置别名），增量同步远程会话数据并在本机渲染界面（支持默认查看、`list`、`resume` 与 `stop`） |
| `--output-dir PATH` | `./outputs` | 会话产物根目录（`<output-dir>/<session>/`）及 `list` 的默认扫描目录。相对路径优先按当前 Git 仓库根目录解析（非 Git 目录按当前工作目录）。会话创建后，该名称在当前用户下固定绑定首次解析出的产物路径 |
| `--cache-dir PATH` | `./cache` | 跨分支、跨会话复用的共享缓存根目录（`repos/`、`build/`、`envs/`、`workflows/<workflow>/`）；支持新建会话与 `resume`，删除单个会话时保留 |
| `--detach` | `false` | 后台启动或恢复终端服务与工作流宿主，不进入前台界面（仅用于新建会话、`run` 和 `resume`；与 `list`、`stop`、`delete` 同传时报错；后台恢复已有会话请用 `forersi resume --detach --session NAME`） |

### 工作流参数

`--task`、`--harness`、`--reference` 仅用于新建会话；`--workflow`、`--model`、`--effort`、`--max-attempts`、`--elastic-slots`、`--auto-resume-on-quota-reset` 与 `--cache-dir` 也支持在 `resume` 时传入以覆盖原值。工作流参数与 `list`、`stop`、`delete` 同传时以退出码 `2` 报错。

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--workflow NAME \| DIR \| FILE.py[:CLASS] \| MODULE:CLASS` | `task-default` | 自声明内置工作流名（`task-default`、`task-inference`、`rsi-default`、`forersi-maintain`、`sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge`）、`forersi.workflows` 插件名、含 `workflow.py` 的工作流目录、`<file.py>[:ClassName]` 文件路径或 `module:ClassName` 类路径 |
| `--task PATH \| NAME` | 无 | Markdown 任务文件路径（按当前工作目录解析）或内置示例任务名（`house-prices-cpu`、`house-prices-cpu_zh`），启动后交由入口 Agent 读取执行 |
| `--reference SESSION [SESSION ...]` | 无 | 以只读方式挂载一个或多个历史会话名称或历史会话目录路径的 `report.md`、`explorations/`、`workspaces/`、`knowledge_base/` 与 `shared/`。约束兼容时可直接把前序最强节点立为 `mature` `#0`（目录已回收时从 `workspace.patch` 或 Git 快照自动还原，免重测 `#0`），并按需迁入互补 `mature` 前沿节点、可还原 `retired` 平台期或踏脚石分支、只读待测/半成品快照与知识条目。支持 `--reference s1 s2` 或重复传参 |
| `--harness {pi,codex,claude,agy}` | `pi` | 入口 Agent 及未单独指定后端的角色默认使用的 CLI 后端（兼容 `antigravity` 别名） |
| `--model STR` | 后端默认 | 入口 Agent（如 Coordinator）使用的模型名称 |
| `--effort {off,minimal,low,medium,high,xhigh,max}` | 后端默认 | 入口 Agent 的推理强度档位 |
| `--max-attempts INT` | `3` | 单步工具提交、方向提议、实现审查与工作组结项审查的最大尝试次数（最小 `1`） |
| `--elastic-slots` | `false` | 允许成员在被动等待下游执行时将角色槽位弹性扩展至 `2 * quota`（也可在任务声明中按团队设置 `agent_team.elastic_slots` 或按单角色设置 `AgentAllocation.elastic_slots`） |
| `--auto-resume-on-quota-reset` | `false` | 模型达到额度上限暂停后，按服务商实际重置窗口（跨小时、跨多天或月度账期重置）在到期时自动从断点恢复运行，并在启用期间对宿主机意外进程强杀（`SIGKILL` / OOM）执行带防死循环保护的自动拉起恢复（默认关闭，`--no-auto-resume-on-quota-reset` 可显式保持关闭以避免后台自动消耗新重置额度；也可在 `账号与预算` 弹窗或 `constraints.auto_resume_on_quota_reset` 中随时开关） |

### 日志参数

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--log-level {TRACE,DEBUG,INFO,SUCCESS,WARNING,ERROR,CRITICAL}` | `INFO` | Python 诊断日志最低级别 |
| `--log-file PATH` | 工作流宿主默认写 `<output-dir>/<session>/runtime/workflow.log`；前台 CLI 默认不写文件 | 以 UTF-8 追加写入诊断日志的文件路径，按 `64 MB` 自动轮转并保留最近 `5` 份，自动创建父目录 |
| `--log-format {text,json}` | `text` | `stderr` 与 `--log-file` 的日志格式；正式命令输出始终写 `stdout` |

## 退出码

| 状态码 | 触发条件 |
| --- | --- |
| `0` | 命令正常完成，或 `--help` / `--version` 输出完毕 |
| `1` | 运行或停机错误、取消登录或目录信任、同名会话锁冲突、`stop`/`delete` 目标不存在，或多个子进程同时失败 |
| `2` | 参数或校验错误：未知参数、子命令与参数冲突、`stop`/`delete` 缺少 `--session`、`--task` 文件不存在、`--workflow` 或 `--harness` 无效、非交互终端未加 `--detach` 打开会话，或对已有会话执行 `run` |
| `130` / `128 + N` | 收到 `Ctrl+C`（`SIGINT`，返回 `130`）或系统终止信号 `N` |
| 子进程退出码 | 单个原生子进程失败时原样返回其退出码 |

## 存储目录结构

ForeRSI 将单次会话产物（`--output-dir`）、跨会话共享缓存（`--cache-dir`）与用户级配置状态分开存放。

### 会话目录（`<output-dir>/<session>/`）

面向用户的报告、探索记录和候选代码直接放在会话根目录；宿主运行状态、检查点与各 CLI 适配文件统一放在 `runtime/`：

```text
<output-dir>/<session>/
├── report.md
├── report_assets/
├── explorations/
│   ├── frontier_brief.md
│   ├── lineage.sqlite3
│   └── <id>-<name>/
│       ├── progress.md
│       ├── record.md
│       ├── experiment_report.md
│       ├── experiment_report.json
│       ├── workspace.patch
│       └── artifacts/
├── shared/
│   ├── target_profile.md
│   └── experiment_runbook.md
├── workspaces/
│   └── <id>-<name>/
├── subworkflows/
│   ├── sidecar-checker/
│   └── sidecar-watchdog/
├── watchdog/
│   ├── published.json
│   └── <watchdog>-review-<n>.md
├── knowledge_base/
│   ├── knowledge/
│   │   ├── index.md
│   │   └── <category>/<slug>.md
│   └── meta-knowledge/
│       ├── index.md
│       └── <category>/<slug>.md
└── runtime/
    ├── workflow.json
    ├── workflow.log
    ├── usage.json
    ├── task/
    │   ├── revision_1.json
    │   ├── elapsed.json
    │   └── stop.json
    ├── workflow/
    │   ├── checkpoint.json
    │   └── drafts/
    ├── ephemeral_subagents/
    └── harnesses/
        └── <harness>/
```

| 路径 | 内容说明 |
| --- | --- |
| `report.md` | 实时更新的任务汇总报告，包含核心指标进展、实验对比表、探索总表与趋势图 |
| `report_assets/` | 自动生成的采纳里程碑图与搜索历史图（PNG） |
| `explorations/lineage.sqlite3` | 探索图节点、测量指标与调度状态 SQLite 数据库；同目录 `frontier_brief.md` 汇总前沿节点、在途分支与合并参考 |
| `explorations/<id>-<name>/` | 单节点记录目录，含 `progress.md`、`record.md`、`experiment_report.md`、`experiment_report.json`、`artifacts/`，以及回收退役目录时保存的 `workspace.patch` |
| `shared/` | 跨工作组共享目录，存放 `target_profile.md`、`experiment_runbook.md`、性能剖析 `profiles/` 与微基准 `benchmarks/` |
| `workspaces/<id>-<name>/` | 与节点编号一一对应的候选代码工作区或候选工作流目录 |
| `subworkflows/` | 会话内挂载的通用子工作流（`sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge`）与子任务工作流会话目录 |
| `watchdog/` | `published.json` 顺序索引与历次巡查报告 `<watchdog>-review-<n>.md` |
| `knowledge_base/` | 会话内整理的领域知识 `knowledge/` 与方法经验 `meta-knowledge/` |
| `runtime/workflow.json` | 会话元数据、工作流路径、后端、参考会话列表、运行状态及宿主 PID |
| `runtime/workflow.log` | 后台工作流宿主的 Python 诊断日志 |
| `runtime/usage.json` | 去重 Token 用量、按成员/角色/模型拆分的估算美元成本、活跃时长与实验算力汇总 |
| `runtime/task/` | 任务修订历史 `revision_<N>.json`、累计活跃计时 `elapsed.json` 与停止记录 `stop.json` |
| `runtime/workflow/` | 工作流内部断点 `checkpoint.json` 与步骤临时草稿 `drafts/` |
| `runtime/ephemeral_subagents/` | `delegate_subagent` 每次无头子代理调用的记录文件 |
| `runtime/harnesses/<harness>/` | 各成员的原生 CLI 会话绑定、本地通信端点与提示词文件 |

### 跨会话共享缓存（`<cache-dir>/`）

位于 `--cache-dir`（默认 `./cache`），删除单个会话时保留：

| 路径 | 内容说明 |
| --- | --- |
| `<cache-dir>/repos/` | 供多分支与多会话通过 `git worktree` 共享底层对象的 Git 仓库镜像 |
| `<cache-dir>/build/` | 跨预检与正式评测复用的编译器、算子与 JIT 缓存 |
| `<cache-dir>/envs/` | 共享虚拟环境与本地评测工具链 |
| `<cache-dir>/workflows/<workflow>/` | 各工作流按名称隔离的跨会话缓存目录 |

### 用户级配置与运行状态

用户配置存放在 `~/.config/forersi/`（设置了 `$XDG_CONFIG_HOME` 时为 `$XDG_CONFIG_HOME/forersi`，Windows 为 `%APPDATA%\forersi`），包含终端配置 `config.toml`、自定义单价 `pricing.toml` 与界面语言 `ui-language`。会话索引与进程运行状态（`sessions.sqlite3`、`session-locks/` 及终端套接字与快照 `sessions/<session>/`）存放在 `~/.local/state/forersi/`（`$XDG_STATE_HOME/forersi` 或 Windows `%LOCALAPPDATA%\forersi`）。

在本机桌面环境从不支持 Kitty 内嵌图形协议的终端打开交互会话时，ForeRSI 会自动切换到已安装的图形终端（macOS 依次选用封装 `Ghostty.app` 的 `ForeRSI.app`、`kitty.app`、`WezTerm.app`；Linux 桌面依次选用 `ghostty`、`kitty`、`wezterm`；Windows 选用 `wezterm-gui.exe`）。可通过环境变量 `FORERSI_HOST_TERMINAL` 指定 `ghostty`、`kitty`、`wezterm`、macOS 下的 `iterm`，或设为 `current` 留在当前终端（默认 `auto`）。
