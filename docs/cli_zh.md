<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# CLI 参考

[English](cli.md) | 简体中文

本文列出 `forersi`（命令行别名 `fore-rsi`、`frsi`）的命令语法、子命令、参数默认值、环境变量、退出码与磁盘目录结构。

- 任务编写、后端登录、额度管理与 `Work progress` 操作：见[用户指南](guide_zh.md)
- 内置工作流导航与 Python 工作流扩展接口：见[自定义工作流](workflows_zh.md)

## 命令语法

```text
forersi [OPTIONS] [{run,resume,check,list,stop,delete}]
forersi --version
forersi --help
```

省略子命令时，`forersi` 会根据目标会话状态自动分流：会话尚不存在时直接创建并启动；会话正在运行时重新接入实时 TUI 面板（没有 `forersi attach` 子命令）；会话已保存在磁盘但当前未运行时，以只读待命视角打开 `Work progress`。如果想跳过待命画面立即从断点接着跑，显式使用 `resume` 子命令。

## 会话子命令

| 子命令 | 支持 `--ssh` | 行为 |
| --- | --- | --- |
| 无子命令 | 是 | 目标不存在时新建并启动（仅限本地）；运行中时直接接入；已保存但未运行时打开待命浏览视图 |
| `run` | 否 | 要求目标为新会话名或空目录并立即启动运行 |
| `resume` | 是 | 从最新断点继续已保存的会话，若已在运行则直接接入界面；支持搭配 `--detach` 后台恢复 |
| `check` | 否 | 不创建会话目录，核验工作流包结构、状态图、MCP 工具签名与完整渲染提示词（校验 `rsi-default` 时自动联动底层任务工作流） |
| `list` | 是 | 列出本地或远端已知会话及运行状态（不接受 `--session`） |
| `stop` | 是 | 安全停止工作流宿主进程，清理在跑后台实验进程并保存断点（需指定 `--session`） |
| `delete` | 否 | 停止相关宿主与实验进程，删除会话目录与关联对话日志，保留 `--cache-dir` 共享缓存（需指定 `--session`） |

在后台新建并启动会话：

```bash
forersi run --session sglang-opt --task tasks/inference/sglang-throughput_zh.md --detach
```

终端输出：

```text
Started detached session 'sglang-opt' (/path/to/outputs/sglang-opt).
```

列出本地会话：

```bash
forersi list
```

输出四列状态表：

```text
SESSION       WORKFLOW       WORKFLOW_STATE  TERMINAL_SERVER
sglang-opt    rsi-default    running         running
```

`forersi list` 与 `forersi list --ssh` 各状态列取值说明：

| 列名 | 取值与含义 |
| --- | --- |
| `WORKFLOW_STATE` | `running`、`completed`、`stopped`、`failed`、`interrupted`（记录为运行中但宿主进程已退出）、`incompatible`（存档损坏或格式不兼容）、`unknown`，未记录时显示占位短横线 |
| `TERMINAL_SERVER` | `running`、`stopped`、`unavailable`（本地终端服务不可达），未记录时显示占位短横线 |
| `REMOTE_STATUS`（仅 `--ssh`） | `running`、`standby`（远端仅开启待命查看视图）、`stopped`，未记录时显示占位短横线 |

通过 `--ssh` 远程查看、后台恢复、前景接入或停止远端会话：

```bash
forersi list --ssh gpu-box
forersi resume --ssh gpu-box --session sglang-opt --detach
forersi --ssh gpu-box --session sglang-opt
forersi stop --ssh gpu-box --session sglang-opt
```

`--ssh` 面向已存在的远端会话工作，要求 `--session` 为单个合法会话名，不接受新建会话参数或模型覆盖参数。搭配 `--detach` 时仅限 `resume` 子命令。前景接入远端会话时不会全量拉取远端代码工作树，只按需将增量状态同步到本地 `<user_state_dir>/remote_sessions/` 渲染界面。

在交互工作区内点击左下角后台运行按钮，或先按 `Ctrl+B` 松开再按 `q`，可关闭当前终端视图并保持后台会话继续运行。运行中的会话需连按两次 `Ctrl+C` 才会安全停止；浏览已暂停、待命或已结束的会话时按一次 `Ctrl+C` 即可退出。

## 通用与会话参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-h`、`--help` | 无 | 打印帮助说明并以退出码 `0` 结束 |
| `--version` | 无 | 打印当前安装的 `forersi` 版本号并以退出码 `0` 结束 |
| `--session NAME` / `DIR` | `default` | 会话名称（1 到 64 个 ASCII 字母、数字、`.`、`_` 或 `-`，不可为 `help`）或本地会话目录路径 |
| `--ssh HOST` | 无 | 远程 SSH 主机（`[user@]host` 或 SSH 配置别名），通过增量同步在本地终端渲染界面 |
| `--output-dir PATH` | `./outputs` | 存放 `<output-dir>/<session>/` 的父目录；相对路径按所在 Git 仓库根目录解析，非 Git 目录按当前目录解析 |
| `--cache-dir PATH` | `./cache` | 本地启动或恢复时跨分支、跨会话复用的仓库、虚拟环境与编译缓存目录（相对路径解析规则同上） |
| `--detach` | `False` | 新建会话或 `resume` 已有会话时转入后台运行；在 `forersi check` 中跳过交互界面直接向标准输出打印报告 |
| `--static-only` | `False` | 仅在 `forersi check` 中有效：执行零 Token 跨语言静态契约核验后立即退出 |
| `--allow-risk` | `False` | 仅在 `forersi check` 中有效：当第 2 层无 `BLOCKED` 阻断但存在 `RISK` 条件性风险时，按退出码 `0` 放行而非默认退出码 `3` |
| `--timeout SECONDS` | 无（`check` 默认 `900`） | 挂钟时长上限（秒）：在 `forersi run` 上强制生效为会话 `time_budget`，在 `forersi check` 上限制第 2 层只读源码走查超时 |
| `--budget USD` | 无 | 最大预估模型花费（美元）：在 `forersi run` 上强制生效为会话 `cost_budget`，在 `forersi check` 搭配 `pi` 时超限即停止（`resume` 续跑请改用 `--pause-after-cost` 或在面板按 `b` 调整） |

## 工作流与 Agent 参数

下表中的生效时机列标明了每个参数可用于新建启动、`resume` 恢复覆盖还是 `check` 预检。命令行的布尔开关用于当次开启对应功能；会话运行起来后，可在 `Work progress` 的账号与预算面板开关自动续跑，或在聊天窗通知 Coordinator 开关弹性并发槽位。

| 参数 | 默认值 | 生效时机 | 说明 |
| --- | --- | --- | --- |
| `--workflow TARGET` | `rsi-default` | 启动 / 恢复 / 预检 | 内置工作流名、已安装插件名、本地目录、Python 脚本路径或 `module:ClassName` |
| `--task PATH` / `NAME` | 无 | 启动 / 预检 | Markdown 任务文件路径或内置示例任务名（`house-prices-cpu`、`house-prices-cpu_zh`） |
| `--reference SESSION [...]` | 无 | 启动 / 预检 | 以只读方式挂载一个或多个历史会话名或目录，支持空格、逗号或重复传参（详见[用户指南](guide_zh.md#延续历史会话与跨机迁移)） |
| `--skill TARGET [...]` | 无 | 启动 / 恢复 / 预检 | 按显式路径、短名或分类相对路径挂载可选 Agent Skill，按优先级依次检索显式路径、`local/skills/`、项目 `skills/`、`<user_config_dir>/skills/` 与随包内置 `skills/`。支持展开父级目录、快照至 `<session>/runtime/skills/`（`resume` 时增量追加），在四后端隔离宿主机无关个人技能，且跳过盲审 `Checker` 与 `check` 走查（仅在 `--task` 提名字不会加载） |
| `--knowledge TARGET [...]` | 无 | 启动 / 恢复 / 预检 | 按显式路径、包名或 `<pkg>/<category>` 切片挂载只读知识包，按优先级依次检索显式路径、`local/knowledge/`、项目 `knowledge/`、`<user_config_dir>/knowledge/` 与随包内置 `knowledge/`。校验九小节 `index.md` 目录树，合并 `local/knowledge/` 配套叠加文件至 `<session>/runtime/knowledge/`（`resume` 时增量追加），且跳过盲审 `Checker` 与 `check` 走查（见[知识库说明](../knowledge/README_zh.md)） |
| `--account-profile SPEC [...]` | 全部已保存账号 | 启动 / 恢复 | 按邮箱标签或目录 ID（`default`、`acct-*`）限定当前会话启用的 OAuth 账号子集、绑定 `<seat>=<profile>`（`<seat>=all` 解除单席位绑定），或通过 `<profile>@expires=<YYYY-MM-DD\|ISO\|none>` 声明/清除账号会员永久到期日，支持 `agy:`、`codex:`、`claude:`、`pi:` 前缀 |
| `--harness {pi,codex,claude,agy}` | `pi` | 启动 / 预检 | 未按角色单独指定后端时的默认 CLI 后端（同时兼容 `antigravity` 全称） |
| `--model STR` | 后端默认 | 启动 / 恢复 / 预检 | 入口角色（或 `check` 只读认知走查）使用的模型标识（省略时沿用各 CLI 账号原生默认模型） |
| `--effort LEVEL` | 后端默认 | 启动 / 恢复 / 预检 | 入口角色或 `check` 只读走查的推理强度：`agy` 支持 `low` 至 `xhigh`（支持推理强度的工作模型默认 `high`，standalone 模型省略），`claude` 支持 `low` 至 `max`（默认 `medium`），`codex` 支持 `minimal` 至 `xhigh`（默认 `medium`），`pi` 支持 `off` 至 `max`（默认 `medium`）；未传时入口 `Coordinator` 在模型支持的前提下默认用 `low` 档加速冷启动；不支持的组合以退出码 `2` 拦截 |
| `--max-attempts INT` | `3` | 启动 / 恢复 | 必选工具调用、方向提案、代码审查或结束核验的最大重试次数（至少为 `1`） |
| `--elastic-slots` | `False` | 启动 / 恢复 | 允许角色在前序成员等待下游实验或审查时，按需弹性扩展至最高 2 倍并发槽位 |
| `--auto-resume-on-quota-reset` | `False` | 启动 / 恢复 | 在服务商滚动额度重置到期后自动从断点续跑，并在宿主进程意外终止时自动拉起 |
| `--pause-after-cost USD` | 无 | 启动 / 恢复 | 从本次启动或恢复起再累计花满 `USD` 美元后自动无损暂停复盘。在 `rsi-default` 上按内外层合并花费判定，对所有智能体不可见且不改总预算，配额自动续跑沿用原水位，触发或普通 `forersi resume` 后清零 |

每条 `--account-profile` 参数以 `0600` 权限写入 `<session>/runtime/harnesses/<harness>/oauth_profiles.json`，不改写宿主机全局 `active.json`。你可以传入启用账号列表（如 `codex:default,acct-99a1b2c3`），或单传 `<seat>=<profile>` 固定指定席位及其 `-2`、`-3` 换班后代，让其余席位继续共享其他已保存账号。传入 `<profile>@expires=<YYYY-MM-DD|ISO|none>` 可在账号持久化元数据中写入或清除会员永久断续日，调度器按真实物理截止 `min(周刷时间, 会员到期日)` 与余量排序，永久断续在同一紧迫小时内决胜。在 `resume` 时传 `<seat>=all` 可解除单席位固定，传 `agy:all` 则重新启用全部已保存账号并清空旧绑定：

```bash
forersi --session multi-acct --harness agy \
  --account-profile agy:explorers/explorer-1=alice@example.com \
  --account-profile agy:bob@example.com@expires=2026-12-31 \
  --account-profile codex:default,acct-99a1b2c3
```

## 日志参数

非会话运行的管理子命令将诊断日志写到标准错误流。工作流宿主进程（无论前景还是后台模式）默认写入 `<session>/runtime/workflow.log` 滚动日志，单文件上限 64 MB 并保留最近 5 份 UTF-8 文件；传入 `--log-file` 时改为写入指定路径。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--log-level LEVEL` | `INFO` | Python 诊断日志最低输出级别（`TRACE`、`DEBUG`、`INFO`、`SUCCESS`、`WARNING`、`ERROR`、`CRITICAL`） |
| `--log-file PATH` | 无 | 覆盖工作流宿主默认日志路径，或为管理类子命令额外指定日志文件 |
| `--log-format {text,json}` | `text` | 所有已启用日志输出端的记录格式 |

## 环境变量

| 变量名 | 作用 |
| --- | --- |
| `FORERSI_HOST_TERMINAL` | 本地桌面终端切换策略：`auto`（默认，当前终端不支持 Kitty 图形时自动切换 Ghostty、Kitty 或 WezTerm）、`ghostty`、`kitty`、`wezterm`、`iterm`（仅 macOS）或 `current`（留在当前终端） |
| `FORERSI_CLAUDE_EXECUTABLE` | 当 `claude` 使用包装脚本或不在系统 PATH 中时，显式指定可执行文件路径 |
| `PI_CODING_AGENT_DIR` | 覆盖 Pi 配置目录（默认 `~/.pi/agent`） |
| `CODEX_HOME` | 覆盖 Codex 配置目录 |
| `CLAUDE_CONFIG_DIR` | 覆盖 Claude Code 配置目录 |
| `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`CLAUDE_CODE_OAUTH_TOKEN`、`GEMINI_API_KEY`、`GOOGLE_API_KEY` | 在显式 API 密钥模式或未登录 OAuth 账号时读取的无头后端认证密钥。默认 OAuth 模式下，四个后端会剥离各自对应的环境 API 密钥（`codex` 为 `OPENAI_API_KEY`、`claude` 为 `ANTHROPIC_API_KEY`、`agy` 为 `GEMINI_API_KEY` 与 `GOOGLE_API_KEY`、`pi` 为各供应商密钥）及自定义 `*_BASE_URL` 网关变量（`OPENAI_BASE_URL`、`ANTHROPIC_BASE_URL`、`GOOGLE_GEMINI_BASE_URL`、`GEMINI_API_BASE_URL`），防止订阅会话静默落入按量计费或误连外部网关；显式 API 密钥模式保留自定义网关。在账号与预算面板切换凭据模式、写入 `<session>/runtime/harnesses/<harness>/api_key`（`0600`）或携带新密钥执行 `forersi resume` 均可原地热更新，无需重启 `forersi-terminal` |
| `GEMINI_API_KEYS`、`OPENAI_API_KEYS`、`ANTHROPIC_API_KEYS`、`PI_API_KEYS` | 以逗号或空白分隔的显式 API 密钥池，在 `agy`、`codex`、`claude` 与 `pi` 上按成员槽位确定性分流绑定（`PI_API_KEYS` 支持 `deepseek:sk-...` 这类 `provider:key` 前缀）；经 1 个 Token 最小生成请求验活，支持在账号与预算面板或 `<session>/runtime/harnesses/<harness>/api_keys.json`（`0600`）按会话在线切换并在回合边界热生效 |
| `DEEPSEEK_API_KEY`、`OPENROUTER_API_KEY`、`MOONSHOT_API_KEY` | 供 Pi 调用模型及在账号与预算面板中查询可用余额的密钥 |
| `AGY_ADC_AUTH` | 设为 `true` 时使用 Google Cloud ADC（`gcloud auth application-default login`）认证 Antigravity |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS`、`CLAUDE_CODE_DISABLE_1M_CONTEXT`、`CLAUDE_CODE_AUTO_COMPACT_WINDOW`、`CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | 控制 Claude Code 1M 长上下文开关、自定义网关容量上限或自动压缩阈值 |
| `ANTHROPIC_CACHE_TTL`、`CLAUDE_CODE_CACHE_TTL` | 启用 Anthropic 1 小时扩展提示词缓存档位时设为 `1h`（或 `extended`，同时兼容 Claude Code `settings.json` 的 `env` 字段），使窗口保留决策对齐扩展缓存寿命 |
| `OPENAI_PROMPT_CACHE_RETENTION`、`CODEX_PROMPT_CACHE_RETENTION` | 启用 OpenAI 24 小时前缀缓存保留策略时设为 `24h`（或 `extended`，同时兼容 Codex `config.toml` 的 `prompt_cache_retention` 字段） |
| `AGY_CLI_AUTO_COMPACT_OVERRIDE` | 显式覆盖 Antigravity 自动压缩 Token 阈值 |
| `XDG_CONFIG_HOME`、`XDG_STATE_HOME` | Linux 与 macOS 用户配置和状态根目录（默认 `~/.config` 与 `~/.local/state`） |

## 退出码

| 退出码 | 含义 |
| --- | --- |
| `0` | 命令正常完成、`--help`、`--version`，或 `forersi check` 第 1 层零违规且第 2 层三项支柱全部为 `READY`（或带 `--allow-risk` 确认放行 `RISK`） |
| `1` | 登录取消、`forersi check` 未通过（第 1 层契约或 `shared/*.py` 语法违规、第 2 层任一支柱为 `BLOCKED`、源码行号引用校验失败、三支柱裁决表不完整、预检超时、触达 `--budget` 预算上限，或当前后端与模型不支持 `--budget`），或工作流运行时异常 |
| `2` | 命令语法错误、参数组合冲突，`--skill`、`--knowledge` 或 `--account-profile` 未找到、结构不合法或存在歧义，或会话目标不合法 |
| `3` | `forersi check` 未传入 `--allow-risk` 时，第 2 层无 `BLOCKED` 阻断但至少一项支柱报告了 `RISK` 条件性风险 |
| `128 + signal` | 进程收到系统信号终止：`129`（`SIGHUP`）、`130`（`SIGINT` / `Ctrl+C`）或 `143`（`SIGTERM`） |

## 会话目录结构

每个本地会话的数据与产物保存在 `<output-dir>/<session>/` 下：

```text
<output-dir>/<session>/
├── report.md        # 实时更新的任务进展、成本与节点汇总报告
├── report_assets/   # 自动生成的 SVG 与 PNG 进展图表
├── explorations/    # 节点记录、frontier_brief.md 与 lineage.sqlite3 图谱库
├── workspaces/      # 按候选节点隔离的独立 Git 工作目录
├── knowledge/       # 本场会话经核验产出的九小节领域与机制知识条目
├── shared/          # 任务意图、codebase_hotspots.md、目标画像、手册与消息
├── watchdog/        # 已发布的巡查报告与 published.json 索引
├── subworkflows/    # 内嵌 Sidecar 与子工作流（rsi-default 内层在同级目录）
└── runtime/         # 会话状态、交接档案、工作记录、tool_outputs 与断点日志
```

跨会话共享的用户级配置与状态保存在系统标准路径下。Linux 与 macOS 默认位于 `~/.config/forersi/` 和 `~/.local/state/forersi/`，Windows 默认位于 `%APPDATA%\forersi` 和 `%LOCALAPPDATA%\forersi`：

| 路径 | 用途 |
| --- | --- |
| `<user_config_dir>/ui-language` | 保存 `Work progress` 界面语言偏好（`en` 或 `zh`） |
| `<user_config_dir>/pricing.toml` | 自定义模型每百万 Token 美元单价覆盖表 |
| `<user_config_dir>/skills/` | 供 `--skill` 检索的用户级私有 Agent Skill 目录 |
| `<user_config_dir>/knowledge/` | 供 `--knowledge` 检索的用户级私有知识包目录 |
| `<user_state_dir>/sessions.sqlite3` | 记录 `--session` 短名称与本地会话目录的绑定索引 |
| `<user_state_dir>/account_profiles/` | 目录隔离多账号配置、当前激活标记、额度状态记录、同宿主机跨会话共享的 `active_occupancy.json` 并发占用记录与仅存摘要哈希的 1-Token 密钥验活缓存 |
| `<user_state_dir>/subscription_quota/` | 本地缓存 5 分钟的各后端额度查询快照 |
| `<user_state_dir>/remote_sessions/` | `--ssh` 前景连接同步到本地的增量会话镜像 |
