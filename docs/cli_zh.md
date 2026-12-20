<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# CLI 参考

[English](cli.md) | 简体中文

本文列出 `forersi`（别名 `fore-rsi`、`frsi`）的命令语法、参数、环境变量、退出码与磁盘目录结构。

- 任务编写、后端登录、额度恢复与 `Work progress` 用法：见[用户指南](guide_zh.md)
- 自定义工作流与三层体系规范：见[工作流手册](workflows_zh.md)

## 命令语法

```text
forersi [OPTIONS] [{run,resume,list,stop,delete}]
forersi --version
forersi --help
```

省略子命令时，若 `--session` 尚不存在则创建并启动新会话；若会话正在运行则直接进入交互窗口；若兼容的已保存会话当前未运行（`stopped` 暂停/停止、`interrupted`、`failed` 或 `completed`），则以待命浏览模式打开 `Work progress`。需要跳过待命画面立即从断点继续已保存的会话时，使用 `resume`。

## 会话子命令

| 子命令 | 行为 |
| --- | --- |
| 无子命令 | 目标不存在时创建并启动；运行中时直接进入会话；已保存但未运行时以待命浏览模式打开 |
| `run` | 要求目标为新会话或空目录并立即开始运行 |
| `resume` | 从最新断点继续已保存的会话（`stopped`、`interrupted`、`failed` 或 `completed`），若已在 `running` 则直接进入会话（支持 `--detach` 与 `--ssh`） |
| `list` | 列出本地或 `--ssh` 远端会话及状态（不接受 `--session`） |
| `stop` | 安全停止本地或 `--ssh` 远端运行中的工作流宿主进程（需指定 `--session`） |
| `delete` | 停止相关进程并删除会话目录与工作流关联的后端记录，保留 `--cache-dir`（需指定 `--session`） |

后台启动新会话：

```bash
forersi run --session sglang-opt --task tasks/inference/sglang-throughput_zh.md --detach
```

输出示例：

```text
Started detached session 'sglang-opt' (/path/to/outputs/sglang-opt).
```

列出本地会话：

```bash
forersi list
```

输出字段：

```text
SESSION       WORKFLOW       WORKFLOW_STATE  TERMINAL_SERVER
sglang-opt    task-default   running         running
```

`forersi list` 与 `forersi list --ssh` 状态列取值：

| 列名 | 取值与含义 |
| --- | --- |
| `WORKFLOW_STATE` | `running`、`completed`、`stopped`、`failed`、`interrupted`（记录仍为运行中但宿主进程已退出）、`incompatible`（已损坏或不兼容的旧存档格式）、`unknown`、`—` |
| `TERMINAL_SERVER` | `running`、`stopped`、`unavailable`（本地终端服务不可达）、`—` |
| `REMOTE_STATUS`（`--ssh`） | `running`、`standby`（远端仅开着待命查看界面）、`stopped`、`—` |

通过 `--ssh` 远程查看、恢复或停止会话（前景附着采用按需增量同步，不在启动时拉取整套远端工作区）：

```bash
forersi list --ssh gpu-box
forersi resume --ssh gpu-box --session sglang-opt --detach
forersi --ssh gpu-box --session sglang-opt
forersi stop --ssh gpu-box --session sglang-opt
```

`--ssh` 仅支持 `list`、`resume`、`stop` 与无子命令附着（其中 `--detach` 只能搭配 `resume`），拒绝 `run`、`delete` 以及 `--task`、`--harness`、`--model` 等创建和覆盖参数。前景 `--ssh` 会将增量同步写入 `<user_state_dir>/remote_sessions/`，`forersi list --ssh` 第四列显示为 `REMOTE_STATUS`。

点击左侧栏底部的 `[后台运行]` 或按 `Ctrl+B` 再按 `q`，可脱离终端界面并让会话在后台继续运行。在附着连接中的运行会话里连续快速按两次 `Ctrl+C` 可安全停止工作流；处于暂停、待命、已结束或归档视角时按一次 `Ctrl+C` 即退出界面。

## 通用与会话参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-h`、`--help` | — | 打印帮助信息并以退出码 `0` 结束 |
| `--version` | — | 打印已安装的 `forersi` 版本号并以退出码 `0` 结束 |
| `--session NAME` / `DIR` | `default` | 会话名称（1 到 64 个 `[A-Za-z0-9._-]` 字符，不可为 `help`）或本地会话目录路径 |
| `--ssh HOST` | 无 | 远程 SSH 目标（`[user@]host` 或 SSH 配置别名），通过增量同步在本地渲染界面 |
| `--output-dir PATH` | `./outputs` | 存放各会话目录 `<output-dir>/<session>/` 的父目录（相对路径按所在 Git 仓库根目录解析，非 Git 目录按当前工作目录解析） |
| `--cache-dir PATH` | `./cache` | 启动或恢复本地会话时，供跨分支与跨会话复用的代码库、环境与构建缓存目录（相对路径解析规则同 `--output-dir`） |
| `--detach` | `False` | 新建会话（`run` 或无子命令）或 `resume` 已有会话时仅在后台运行，不挂接交互界面 |

## 工作流与 Agent 参数

只在创建新会话时生效的选项为 `--task`、`--harness`、`--reference`；适用时机标为 `启动 / 恢复` 的参数可在 `resume` 时覆盖原设置。`--elastic-slots` 与 `--auto-resume-on-quota-reset` 在命令行上均为单向开启开关：需要关闭自动续跑时在 `Work progress` 的 `账号与预算` 弹窗里切换，需要修改弹性并发槽位 `elastic_slots` 时在聊天窗通知 Coordinator。

| 参数 | 默认值 | 生效时机 | 说明 |
| --- | --- | --- | --- |
| `--workflow TARGET` | `task-default` | 启动 / 恢复 | 内置工作流名（`task-default`、`task-inference`、`rsi-default`、`forersi-maintain`、`sidecar-checker`、`sidecar-watchdog`、`sidecar-knowledge`）、插件名、目录、`<file.py>[:Class]` 或 `module:Class` |
| `--task PATH` / `NAME` | 无 | 仅启动 | Markdown 任务文件路径或内置示例任务名（`house-prices-cpu`、`house-prices-cpu_zh`） |
| `--reference SESSION [...]` | 无 | 仅启动 | 以只读方式挂载一个或多个历史会话名或目录，支持空格、逗号或重复传参（用法见[用户指南](guide_zh.md#延续历史会话与跨机迁移)） |
| `--harness {pi,codex,claude,agy}` | `pi` | 仅启动 | 未按角色单独分配后端时使用的默认 CLI 后端（兼容 `antigravity` 别名） |
| `--model STR` | 后端默认 | 启动 / 恢复 | 入口 Agent（如 Coordinator）使用的模型名 |
| `--effort {off,minimal,low,medium,high,xhigh,max}` | 后端默认 | 启动 / 恢复 | 入口 Agent 的推理强度档位 |
| `--max-attempts INT` | `3` | 启动 / 恢复 | 必选工具调用、方向提案、代码审查或结束核验的最大尝试次数 |
| `--elastic-slots` | `False` | 启动 / 恢复 | 允许成员在等待下游排队或实验时弹性开启最高 `2` 倍并发槽位 |
| `--auto-resume-on-quota-reset` | `False` | 启动 / 恢复 | 滚动额度重置到期后自动从断点续跑，并在宿主意外终止时自动拉起 |

## 日志参数

管理类子命令将日志输出到 `stderr`（传入 `--log-file` 时同步写入文件）；工作流宿主进程（包括交互附着与 `--detach` 后台模式）默认写入 `<session>/runtime/workflow.log` 滚动日志（单文件 `64 MB`，最多保留 `5` 份 UTF-8 日志），传 `--log-file` 时改为写入指定路径。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--log-level {TRACE,DEBUG,INFO,SUCCESS,WARNING,ERROR,CRITICAL}` | `INFO` | Python 诊断日志最低输出级别 |
| `--log-file PATH` | 无 | 覆盖工作流宿主默认日志路径（`<session>/runtime/workflow.log`），或为管理子命令额外写入日志文件 |
| `--log-format {text,json}` | `text` | 所有启用日志输出端（`stderr`、`workflow.log` 与 `--log-file`）的日志格式 |

## 环境变量

| 变量名 | 作用 |
| --- | --- |
| `FORERSI_HOST_TERMINAL` | 本地桌面图形终端切换策略：`auto`（默认，当前终端不支持 Kitty 图形协议时在 macOS / Linux 依次切换 Ghostty、Kitty、WezTerm，Windows 切换 WezTerm）、`ghostty`、`kitty`、`wezterm`、`iterm`（仅 macOS）或 `current`（留在当前终端） |
| `FORERSI_CLAUDE_EXECUTABLE` | `claude` 不在 `PATH` 或使用包装脚本时显式指定可执行路径 |
| `PI_CODING_AGENT_DIR` | 覆盖 Pi 配置目录（默认 `~/.pi/agent`） |
| `CODEX_HOME` | 覆盖 Codex 配置目录 |
| `CLAUDE_CONFIG_DIR` | 覆盖 Claude Code 配置目录 |
| `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`CLAUDE_CODE_OAUTH_TOKEN`、`GEMINI_API_KEY`、`GOOGLE_API_KEY` | 无头环境下启动时自动读取的后端凭据 |
| `DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY`、`MOONSHOT_API_KEY` | 供 Pi 运行模型及在 `账号与预算` 中查询余额的密钥 |
| `AGY_ADC_AUTH` | 设为 `true` 时使用 Google Cloud ADC（`gcloud auth application-default login`）登录 Antigravity |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS`、`CLAUDE_CODE_DISABLE_1M_CONTEXT`、`CLAUDE_CODE_AUTO_COMPACT_WINDOW`、`CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | 控制 Claude Code `[1m]` 长上下文开关、自定义网关模型上限或自动压缩阈值 |
| `AGY_CLI_AUTO_COMPACT_OVERRIDE` | 显式覆盖 Antigravity 自动压缩上限 |
| `XDG_CONFIG_HOME`、`XDG_STATE_HOME` | POSIX 系统用户配置与状态根目录（默认 `~/.config` 与 `~/.local/state`） |

## 退出码

| 退出码 | 含义 |
| --- | --- |
| `0` | 正常退出、`--help` 或 `--version` |
| `1` | 登录取消、启动中断或运行时异常 |
| `2` | 命令语法错误、参数组合校验失败或非法会话标识 |
| `128 + signal` | 收到终止信号退出：`129`（`SIGHUP`）、`130`（`SIGINT` / `Ctrl+C`）或 `143`（`SIGTERM`） |

## 文件与目录结构

每个本地会话保存在 `<output-dir>/<session>/` 下：

```text
<output-dir>/<session>/
├── report.md                 # 实时更新的任务进展、成本与节点汇总报告
├── report_assets/            # 自动生成的 SVG 与动图 PNG 进展图表
├── explorations/             # 探索节点记录、frontier_brief.md 摘要与 lineage.sqlite3 图谱库
├── workspaces/               # 按候选节点隔离的独立 Git 工作目录
├── knowledge_base/           # 跨节点与跨轮次复用的任务和元知识条目
├── shared/                   # 实验手册、环境画像与团队消息空间
├── watchdog/                 # 已发布的巡查报告与 published.json 索引
├── subworkflows/             # 挂载的 Sidecar 与 run_subworkflow 子流程（rsi-default 内层任务位于同级 <output-dir>/<inner-session>/）
└── runtime/                  # 会话状态、task/revision_*.json 任务修订记录、对话日志与归档文件
```

跨会话共享的用户配置与状态文件位于操作系统标准目录（Linux / macOS 为 `~/.config/forersi/` 与 `~/.local/state/forersi/`；Windows 为 `%APPDATA%\forersi` 与 `%LOCALAPPDATA%\forersi`）：

| 路径 | 用途 |
| --- | --- |
| `<user_config_dir>/ui-language` | 记录 `Work progress` 界面语言偏好（`en` 或 `zh`） |
| `<user_config_dir>/pricing.toml` | 自定义模型每百万 Token 美元计费覆盖配置 |
| `<user_state_dir>/sessions.sqlite3` | 保存 `--session` 名称与本地目录的映射索引 |
| `<user_state_dir>/account_profiles/` | 目录隔离多账号配置（`codex`、`claude`、`pi`）、`active.json` 标记与 `quota_state.json` 记录 |
| `<user_state_dir>/subscription_quota/` | 5 分钟本地缓存的各后端额度快照（`<harness>.json` 与 `<harness>--<profile_id>.json`） |
| `<user_state_dir>/remote_sessions/` | `--ssh` 前景连接同步的增量本地镜像 |
