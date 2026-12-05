# ForeRSI CLI 参考

[English](cli.md) | 简体中文

本文档列出 `forersi` 的命令语法、参数选项、退出状态码与会话目录结构。关于任务编写、各后端认证细节、运行中调控团队及 `Work progress` 操作说明，请参阅[用户指南](guide_zh.md)。

## 语法概览

```text
forersi [SESSION_OPTIONS] [WORKFLOW_OPTIONS] [LOGGING_OPTIONS] [run]
forersi [SESSION_OPTIONS] [--workflow SPEC] [--cache-dir PATH] [--model STR] [--effort LEVEL] [--max-attempts INT] [--max-rounds-without-progress N] [LOGGING_OPTIONS] resume
forersi [LOGGING_OPTIONS] [--output-dir PATH] list
forersi [LOGGING_OPTIONS] [--output-dir PATH] stop --session NAME
forersi [LOGGING_OPTIONS] [--output-dir PATH] delete --session NAME
forersi -h | --help
forersi --version
```

选项名称中的连字符与下划线等价（如 `--max-attempts` 与 `--max_attempts`），参数值支持 `--option VALUE` 或 `--option=VALUE` 两种写法。所有 `forersi` 命令也可通过别名 `fore-rsi` 或 `frsi` 调用。

## 子命令

### 默认动作与 `run`

创建新的工作流会话，或重新打开已有会话的 `Work progress` 视图：

```bash
# 新建会话；若 sglang-throughput 已存在工作流记录，则直接打开 Work progress
forersi --session sglang-throughput

# 显式指定推理工作流、后端、模型与任务文件创建新会话（要求会话名称尚未被占用）
forersi run --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput_zh.md

# 新建一组独立会话，同时将一个或多个历史会话作为只读参考暴露给团队
forersi --session sglang-round2 \
  --workflow inference \
  --reference sglang-throughput sglang-baseline-exp \
  --task tasks/inference-optimization/sglang-throughput_zh.md
```

- 要求在交互式终端中运行（`stdin` 与 `stdout` 均连接到 TTY）。
- 省略位置子命令时：若目标会话（省略 `--session` 时为 `default`）尚无 `runtime/workflow.json` 记录，则创建并启动新工作流；若已有 `runtime/workflow.json` 且未传入与原会话冲突的 `--workflow`、`--task`、`--harness` 或 `--reference`，则直接打开该会话。对于已停止的会话，在后端凭据就绪时会同步挂载待命的 Coordinator，可在浏览进展时随时点击左侧栏底部的 `▶ 恢复运行` 或向 Coordinator 发消息触发全面恢复运行。
- 显式传入 `run`（或对已有会话传入不同的 `--workflow`、`--task`、`--harness`、`--reference`）在同名会话已存在工作流记录时会以退出码 `2` 报错退出（若仅存在同名终端快照则以退出码 `1` 退出）。
- 启动新会话前，若所选后端 CLI 尚未安装，ForeRSI 会自动安装并执行凭据检查（`ensure_authenticated`），按需在当前终端引导完成原生登录或工作区信任确认。
- 在已连接的 ForeRSI 终端内，所有窗口作为统一整体管理：点击侧边栏左下角的 `后台运行`（或按 `Ctrl+B` 松开再按 `q`）可退回终端并保持会话在后台运行；在活跃或待命工作区连按两次 `Ctrl+C`（离线归档视图按一次 `Ctrl+C`）则快速停止工作流宿主与终端服务，并保留检查点与会话文件。

### `resume`

基于已保存的任务版本、累计活跃计时、共享文档与工作组检查点恢复已有会话：

```bash
# 恢复默认会话或指定命名会话
forersi resume --session sglang-throughput

# 恢复时可选覆盖工作流、入口模型/推理强度或重试预算
forersi resume --session sglang-throughput --model gpt-5.4 --effort high
forersi resume --session sglang-throughput --workflow outputs/sglang-throughput/meta_workflow
```

- 要求在交互式终端中执行且目标会话已存在（省略 `--session` 时为 `default`）；会话不存在或传入 `--task`、`--harness`、`--reference` 时以退出码 `2` 退出。
- 若会话已在 `running` 状态则直接重连；若处于 `stopped`、`interrupted`、`failed` 或 `completed` 状态，则先校验后端 CLI 登录凭据再恢复运行。
- 未触发全任务停止锁时会自动续跑在途探索工作组、候选代码目录及排队/中断的实验（重启后由 Experimenter 自检并清理上次中断残留的测试进程）；若上次因 `time_budget`、`token_budget`、`cost_budget` 达到上限、满足 `stop_conditions`、用户通过 `stop_workflow` 结束任务（`operator`）或已 `completed` 结束，则进入 Coordinator 交互态等待用户补充指令后继续执行。

### `list`

汇总已绑定存储位置的工作流会话、`--output-dir` 下未绑定的工作流记录以及本机终端会话：

```bash
forersi list
```

`list` 同时支持交互式与非交互式 Shell，向 `stdout` 输出四列表格（`SESSION`、`WORKFLOW`、`WORKFLOW_STATE`、`TERMINAL_SERVER`），不接受 `--session` 或工作流选项，也不会改写任何已保存的记录文件。

`WORKFLOW_STATE` 状态说明：

| 状态值 | 含义 |
| --- | --- |
| `running` | 记录状态为 `running`，且本机存在与记录的 PID 及进程创建时间一致的存活宿主进程 |
| `completed` | 工作流已正常完成全部计划工作 |
| `stopped` | 工作流已通过 `forersi stop`、`Ctrl+C`、Coordinator 暂停/停止指令、时间/Token/金额预算耗尽、经确认的停止条件，或因模型额度/网络中断触发安全断点挂起而正常停止 |
| `failed` | 工作流宿主进程因未处理异常退出 |
| `interrupted` | 记录状态为 `running`，但宿主进程已退出或 PID 已被其他进程复用，未能写入结束状态 |
| `incompatible` | 会话记录或状态库使用了已变更或损坏的旧版结构，可通过 `forersi delete --session NAME` 清理 |
| `unknown` | 记录缺少宿主进程身份信息，或操作系统拒绝查询该进程状态 |
| `—` | 该名称尚无 `runtime/workflow.json` 工作流记录或状态字段 |

`TERMINAL_SERVER` 状态说明：

| 状态值 | 含义 |
| --- | --- |
| `running` | 会话对应的终端服务正在运行 |
| `stopped` | 磁盘上存在终端会话快照，且终端服务已停止 |
| `unavailable` | 终端会话存在，但连接其终端服务时返回错误 |
| `—` | 该名称尚无本地终端会话记录 |

### `stop`

停止指定命名会话的工作流宿主与终端服务，保留全部会话数据和存储位置绑定：

```bash
forersi stop --session sglang-throughput
```

- 支持在交互式与非交互式 Shell 中执行。
- 必须传入 `--session NAME`（停止默认会话可传 `--session default`）。
- 自动按会话已绑定的产物目录定位工作流，等待工作流完成清理后再停止终端服务，并向 `stdout` 输出 `stopped session NAME`。
- 对已停止的会话重复执行会正常返回退出码 `0`；会话名称不存在时以退出码 `1` 报错。

### `delete`

停止指定命名会话，并彻底删除其会话产物目录、关联的原生 Agent 对话记录、终端会话及存储绑定：

```bash
forersi delete --session sglang-throughput
```

- 支持在交互式与非交互式 Shell 中执行。
- 必须传入 `--session NAME`（删除默认会话可传 `--session default`）。
- 先停止工作流并等待清理完成，再停止并删除终端会话，随后清理该工作流名下的原生 Agent 对话文件、删除 `<output-dir>/<session>/` 目录并移除 `sessions.sqlite3` 中的存储绑定，同时清理 `<cache-dir>/repos/` 中指向该会话的失效 Git worktree 登记，最后向 `stdout` 输出 `deleted session NAME`。
- 仅存在工作流侧记录或仅存在终端侧记录的会话同样可被清理；若工作流停止失败，命令会报告错误并保留会话目录与绑定记录。
- 保留 `--cache-dir` 中的跨会话可复用资产以及 `<output-dir>/<session>/` 之外的项目文件，也不会影响原生 Agent CLI 在 ForeRSI 之外保存的个人配置与历史会话。

## 命令行选项

### 通用与会话选项

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `-h`, `--help` | — | 打印帮助信息并以退出码 `0` 退出 |
| `--version` | — | 向 `stdout` 输出 `forersi <version>` 并以退出码 `0` 退出 |
| `--session STR` | `default`（`stop` 与 `delete` 必填，`list` 禁用） | 工作流与 ForeRSI 终端工作区共用的会话名称，必须为单层目录名 |
| `--output-dir PATH` | `./outputs` | 单次会话产物与运行时状态的根目录（`<output-dir>/<session>/`）以及 `list` 扫描未绑定记录的目录。相对路径优先以当前 Git 仓库根目录为基准（非 Git 目录以当前工作目录为基准）。会话一旦创建，当前用户下该名称会持久绑定首次确定的产物目录 |
| `--cache-dir PATH` | `./cache` | 跨分支、跨会话共享的可复用缓存根目录（`repos/`、`build/`、`envs/`、`workflows/<workflow>/`）。支持在新建会话与 `resume` 时传入；删除单个会话时予以保留 |

### 工作流选项

`--task`、`--harness` 与 `--reference` 仅在新建会话（`run` 或默认新建）时有效；`--workflow`、`--model`、`--effort`、`--max-attempts`、`--max-rounds-without-progress` 与 `--cache-dir` 也可搭配 `resume` 覆盖原保存值。将工作流选项或 `--cache-dir` 与 `list`、`stop`、`delete` 同时传入会以退出码 `2` 退出。

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--workflow NAME \| DIR \| FILE.py[:CLASS] \| MODULE:CLASS` | `default` | 内置工作流名称（`default`、`inference`、`meta_default` 或 `meta_inference`，兼容 `meta-default` 与 `meta-inference` 别名）、通过 `forersi.workflows` entry point 安装的插件名（含 `meta_<plugin>`）、会话产物 `<output-dir>/<session>/meta_workflow` 目录（或传入 `meta:<目录>` / `meta:<module:ClassName>` 在已有演进包或自定义工作流基础上继续二层演进）、`<path/to/file.py>[:ClassName]` 文件路径，或 Python `module:ClassName` 类路径 |
| `--task PATH` | 无 | 按当前工作目录解析的 Markdown 任务文件路径，启动后自动交由入口 Agent 读取并启动团队 |
| `--reference SESSION [SESSION ...]` | 无 | 指定一个或多个已有历史会话名，以只读方式暴露其 `report.md`、`explorations/`、`workspaces/`、`knowledge_base/` 与 `shared/` 目录，让新团队按任务兼容性自主迁入已验证的 `#0` 基线、`mature` 前沿节点与 `knowledge_base/` 条目作为起点，或只读查阅代码与评测方案，不修改原会话。支持空格分隔多个名称（`--reference s1 s2`）或重复传参 |
| `--harness {pi,codex,claude,agy}` | `pi` | 入口 Agent 及未单独指定 `harness` 的角色默认使用的原生 CLI 后端（兼容 `antigravity` 别名） |
| `--model STR` | 后端默认 | 指定入口 Agent（如 `default` 工作流中的 Coordinator）使用的模型名称 |
| `--effort {off,minimal,low,medium,high,xhigh,max}` | 后端默认 | 指定入口 Agent 的推理强度档位 |
| `--max-attempts INT` | `3` | 每次必需工具提交、每轮方向提议、每个探索项实现审核以及每个工作组累计结束审核的最大尝试次数（最小为 `1`，含首次尝试） |
| `--max-rounds-without-progress N` | `3` | 正整数，设置 `default` 工作流中探索分支连续多少轮未取得经 Checker 确认的进展后自动停止 |

### 日志选项

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--log-level {TRACE,DEBUG,INFO,SUCCESS,WARNING,ERROR,CRITICAL}` | `INFO` | Python 诊断日志最低输出级别 |
| `--log-file PATH` | 工作流宿主默认为 `<output-dir>/<session>/runtime/workflow.log`；前台 CLI 命令默认不写文件 | 以 UTF-8 追加写入诊断日志的文件路径，缺失父目录会自动创建（`--help` 与 `--version` 不会创建日志文件） |
| `--log-format {text,json}` | `text` | 同时作用于 `stderr` 与 `--log-file` 的诊断日志格式；正式命令结果始终输出到 `stdout` |

## 退出状态码

| 状态码 | 触发条件 |
| --- | --- |
| `0` | 命令执行成功，或 `--help` / `--version` 正常输出完毕 |
| `1` | 运行时或停机错误、取消登录或未批准工作区信任、同名会话并发锁冲突、`stop`/`delete` 指定的会话不存在，或多个原生子进程同时失败 |
| `2` | 命令行参数或校验错误：未知选项、子命令与选项组合冲突、`--task` 文件不存在、无效的 `--workflow` 或未知 `--harness`、在非交互终端启动或打开会话，或在同名工作流已存在时执行 `run` |
| `130` / `128 + N` | 被 `Ctrl+C`（`SIGINT`，返回 `130`）或系统终止信号 `N`（`SIGTERM`、`SIGHUP`、`SIGBREAK`）中断 |
| 子进程退出码 | 单个原生子进程执行失败时原样透传其退出状态码 |

## 存储目录结构

ForeRSI 将单次会话产物（`--output-dir`）、跨会话复用缓存（`--cache-dir`）以及用户级配置与进程状态分层存放。

### 会话产物目录（`<output-dir>/<session>/`）

面向用户的汇总报告、探索记录与候选代码工作区直接位于会话根目录；框架宿主记录、断点检查点与各 CLI 适配层文件统一归入 `runtime/`：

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
├── meta_workflow/
│   ├── manifest.json
│   ├── changelog.md
│   ├── revisions/
│   │   └── v1..v3/
│   ├── <workflow_slug>/
│   │   ├── workflow.py
│   │   ├── prompts/
│   │   └── knowledge_base/
│   └── base_patches/
│       ├── index.md
│       └── <slug>.{patch,md}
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
| `report.md` | `default` 工作流实时更新的任务汇总报告，包含探索总表、基线 `#0` 对比与趋势图嵌入 |
| `report_assets/` | `default` 工作流自动生成的采纳里程碑图与搜索历史图（PNG） |
| `explorations/lineage.sqlite3` | `default` 工作流存储探索谱系图、指标测量记录与实时团队调度状态的 SQLite 数据库（同目录配套 `explorations/frontier_brief.md`，汇总多跳谱系拓扑图、全量 `mature` 节点的多指标 Pareto 摘要、在途与近期分支及合流参考） |
| `explorations/<id>-<name>/` | 单个探索节点的目录，包含 `progress.md`、`record.md`、`experiment_report.md`、`experiment_report.json`、评测产物目录 `artifacts/` 及回收退役工作区时归档的 `workspace.patch` |
| `shared/` | 跨工作组共享消息空间，沉淀可复用的 `target_profile.md`、`experiment_runbook.md`、稳态剖析 `profiles/` 及共享微基准脚本 `benchmarks/` |
| `workspaces/<id>-<name>/` | `default` 工作流中与探索节点编号一一对应的候选代码目录与 Git worktree |
| `watchdog/` | `published.json` 报告顺序索引及历次 Watchdog 巡查生成的 `<watchdog>-review-<n>.md` 报告文件 |
| `knowledge_base/` | 会话内提炼沉淀的 `knowledge/`（已实证的领域机理与证伪结论）与 `meta-knowledge/`（Watchdog 及团队提炼的研究与协作元知识），与工作流内置基线保持同构的五段式 Markdown 结构 |
| `meta_workflow/` | `meta_*` 工作流生成的会话级工作流演进产物，包含 `manifest.json`、`changelog.md`、`revisions/v1..v3/` 版本快照、可直接通过 `--workflow <session>/meta_workflow` 复用的 `<workflow_slug>/` 工作流包，以及针对 ForeRSI `base` 的 `base_patches/` 补丁提案 |
| `runtime/workflow.json` | 会话名称、工作流标识、所选后端、绑定的 `cache_dir`、记录状态，以及宿主进程的 PID 与创建时间戳 |
| `runtime/workflow.log` | 后台工作流宿主进程的默认 Python 诊断日志文件 |
| `runtime/usage.json` | 去重后的模型 Token 用量、按成员/角色/模型拆分的估算美元成本（含原生子代理与 `delegate_subagent` 调用）、活跃运行时长与实验算力汇总 |
| `runtime/task/` | 按版本顺序发布的只读任务声明 `revision_<N>.json`、累计活跃计时 `elapsed.json` 与停止锁 `stop.json` |
| `runtime/workflow/` | 工作流内部断点文件 `checkpoint.json` 及步骤级 `.md` 临时草稿目录 `drafts/` |
| `runtime/ephemeral_subagents/` | 无头临时子代理（`delegate_subagent`）每次调用的 Markdown 审计记录 |
| `runtime/harnesses/<harness>/` | 各成员原生 CLI 会话绑定标识、本地 IPC 地址、角色提示词文件及学习标记 |

### 共享可复用缓存（`<cache-dir>/`）

跨分支、跨会话复用的资产位于 `--cache-dir`（默认 `./cache`），删除单个会话时不会清理：

| 路径 | 内容说明 |
| --- | --- |
| `<cache-dir>/repos/` | 供各探索分支与后续会话通过 `git worktree` 共享对象库的 Git 仓库缓存 |
| `<cache-dir>/build/` | 跨本地预检与评测持久复用的编译器、算子内核与 JIT 缓存 |
| `<cache-dir>/envs/` | 共享虚拟环境与本地评测工具链 |
| `<cache-dir>/workflows/<workflow>/` | 自定义工作流按名称隔离的跨会话专用缓存目录 |

### 用户级配置与运行状态

静态用户配置位于 `~/.config/forersi/`（设置了 `$XDG_CONFIG_HOME` 时位于 `$XDG_CONFIG_HOME/forersi`，Windows 下位于 `%APPDATA%\forersi`），包含 `config.toml`（终端配置）、`pricing.toml`（可选模型单价覆盖）与 `ui-language`。Python 与 `forersi-terminal` 的用户级运行状态（`sessions.sqlite3`、`session-locks/` 以及终端套接字、会话快照与日志 `sessions/<session>/`）统一存放在 `~/.local/state/forersi/`（设置了 `$XDG_STATE_HOME` 时位于 `$XDG_STATE_HOME/forersi`，Windows 下位于 `%LOCALAPPDATA%\forersi`）。
