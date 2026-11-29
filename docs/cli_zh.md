# 命令行参考

[English](cli.md) | 简体中文

## 启动会话

在项目目录运行 `fore-rsi` 或 `fore-rsi run`，进入终端界面后直接描述任务。两种写法接受相同的参数，可以选择工作流、指定 Agent 后端、命名会话，并提供任务文件：

```bash
fore-rsi --session sglang-throughput \
  --task tasks/inference-optimization/sglang-throughput.md
```

在 ForeRSI 仓库根目录运行这个示例。在交互终端中，`--task` 会先打开 Coordinator（协调者）。需要时先登录或选择模型，再发送「开始」或 `continue`。协调者会读取任务文件，结合你在消息里补充的要求启动团队。

在没有交互终端的脚本中，`--task FILE` 会自动启动，命令在工作流结束后返回结果。运行脚本前，先准备好所需的凭据、工作区信任和权限。

启动参数：

- `--workflow NAME` 按名称选择已注册的工作流，省略时使用内置的 `default`。
- `--harness NAME` 选择运行 Agent 的原生 CLI：`pi`、`codex`、`claude`（Claude Code）或 `antigravity`（Google Antigravity CLI）。默认使用 Pi。
- `--model MODEL` 只指定入口 Agent（默认工作流的 Coordinator）使用的模型。名称沿用所选后端的写法；省略时由后端选择。
- `--effort LEVEL` 设置该 Agent 的推理强度，可以单独使用，也可以搭配模型，例如 `fore-rsi --harness claude --model sonnet --effort high`。可用档位取决于后端和模型，省略时沿用原生设置。
- `--max-attempts N` 限制每次必需工具提交的尝试次数，默认 3。默认工作流也用它限制每轮提出方向的次数、每个探索项提交实现审核的次数，以及每个工作组跨轮累计的结束审核次数。各项上限均包含首次尝试。
- `--max-rounds-without-progress N` 控制默认工作流中的探索分支连续多少轮没有进展后停止。取正整数，默认 3，独立于 `--max-attempts`。
- `--session NAME` 为新工作流命名。请选择尚未保存过工作流的名称。
- `--task FILE` 提供 Markdown 任务文件。省略时，在对话中直接描述任务。
- `--cache-dir PATH` 指定新会话的工作流存储目录，默认 `./cache`。相对路径以当前项目的 Git 仓库根目录为基准；不在 Git 仓库中时使用启动目录，绝对路径直接使用。工作流数据保存在其中的 `workflows/` 子目录。当前用户的每个会话名称绑定首次确定的存储位置，之后即使换目录启动，也沿用原位置。

模型支持时，Agent 对话默认以 100 万 token 为上下文窗口目标。用到可用窗口的约 80% 时，后端准备将较早的消息压缩成摘要。Pi 和 Codex 在回合边界检查，原生容量限制也可能让压缩提前发生。如果所用的 Claude Code 模型需要单独选择 `[1m]` 版本，请选用该版本。自定义端点按后端模型配置中声明的容量运行。

值中有空格时加引号。任务文件的相对路径以工作目录为基准。要调整要求，直接在原对话中告诉协调者即可。团队按最新版本工作，之前的任务版本仍保存在会话目录中。

例如，可以告诉协调者：「三名实验者共用八张 GPU，每 20 分钟巡查一次进展。」调整人数后，新实验会等当前实验结束、团队重新分好资源再开始。将实验者配额调为零可以暂停接单。

要限制整个任务，可以告诉协调者「总时间预算为 30 分钟」，也可以给出可核验的结束条件，例如「某个候选方案比基线快 10%，且通过质量检查时就结束」。时间从首次接受任务时开始计算，等待和暂停期间也计时。任务运行期间可以缩短、延长或取消时限；修订不会重新计时。未设预算时没有截止时间。整项任务的结束条件须由检查者根据证据确认；一个分支结束不会停止其他分支。

使用 Antigravity 时，在已设置 `GEMINI_API_KEY` 的终端执行 `fore-rsi --harness antigravity --task task.md`。也可以使用 [Google Cloud 应用默认凭据](https://antigravity.google/docs/install/#application-default-credentials-adc)，并设置 `AGY_ADC_AUTH=true`。此后端使用上述凭据，不使用个人 Antigravity 订阅。在交互终端中，直接在协调者的原生对话里发送开始指令。其他成员各有独立窗格：Enter 发送，Shift+Enter 换行，Ctrl+C 中断当前回合并保留未发送的草稿。上下文容量和压缩时机沿用 Antigravity 的原生策略。

使用 `--harness claude` 时，工作流消息直接进入成员当前的 Claude Code 对话，不占用你正在编辑的输入框。如果用 `Esc` 手动中断回合，Claude Code 会暂停接受插件派工；在该终端发一条消息后，即可再次派工。

`fore-rsi --help` 显示可用参数，`fore-rsi --version` 显示安装版本，输出后退出。

## 列出会话

按保存的存储位置汇总已登记的工作流，以及本地终端会话：

```bash
fore-rsi list
```

`WORKFLOW` 显示登记的工作流名称。`WORKFLOW_STATE` 保留已记录的 `completed`、`stopped` 和 `failed` 结果；对于 `running` 记录，会核对本机宿主进程的 PID 和创建时间。同一进程仍存活时显示 `running`，宿主已退出或 PID 已被复用时显示 `interrupted`，缺少身份信息或无法查询进程信息时显示 `unknown`。查询结果不会回写记录文件。

`TERMINAL_SERVER` 独立显示终端服务器的 `running`、`stopped` 或 `unavailable` 状态。缺少某一侧记录，或工作流记录尚未保存状态时，显示 `—`。

查询、停止和删除已有会话无需再提供 `--cache-dir`。尚未绑定存储位置的工作流记录，仍从当前项目的默认缓存或 `--cache-dir` 指定的目录查找。

要查看已保存的工作流，使用列表中的名称运行 `fore-rsi workprogress --session NAME`。

## 查看工作进展

点击侧栏顶部的 `Work progress`（工作进展）可切回进展页。工作区下先列 `global` 组，组内第一项是当前工作流的入口 Agent，显示该 Agent 自己的名字。也可以在另一个终端单独打开进展页：

```bash
fore-rsi workprogress --session sglang-throughput
```

首次打开时，侧栏和进展页默认使用英文。点击进展页右上角的 `中文` 或 `English` 可切换两处界面。ForeRSI 会记住你的选择，在其他会话和单独打开的进展页中沿用。

单独打开的进展页可按 `q` 或 `Esc` 退出，不影响工作流。在桌面终端展开的侧栏里，点 `+ 终端` 可新建终端，点名称可切换回来。可以关闭自己创建的窗格；工作进展和 Agent 窗格会保留。该命令使用会话保存的位置，不接受 `--cache-dir`。

工作流运行时，进展页显示活跃探索组数和配额，例如 `3/4`。每批空位依次补组。替补组找不到可行方向，或退出时没有经审核确认的新进展，就留下空位，不再触发下一批。工作流结束后，图上方改为显示结果。整个任务停止时，将鼠标悬停在提示上可查看完整原因。

点选探索节点可查看实验结果和详细记录。「受阻」表示当前无法推进，不是正常排队。如果实验资源尚未确认清理，请核实作业是否结束、资源是否释放；任务仍在运行时，再通知协调者。如果实验团队未能分配资源，可请协调者重新提交任务以重试。提前结束的分支显示「已停止」，原因见「概览」。点选旁边报告链中的节点可阅读对应的巡查报告。

要看整个任务的进展，打开默认工作流会话目录（`<cache-dir>/workflows/<session>/`）下的 `report.md`。测量表中每行是一个探索项。每个数据集或负载条件下的每项指标占相邻两列：实测值、相对基线的提升率。基线行只列实测值，提升率为正表示变好。对每组比较，搜索图展示各次尝试，里程碑图展示实际采用的配置。任务停止时，报告会说明原因，并链接到尚未确认清理的实验记录。时间用完不代表目标已经达成。

## 停止会话

停止会话并保留数据：

```bash
fore-rsi stop --session sglang-throughput
```

`stop` 必须提供 `--session NAME`，并自动使用保存的存储位置。命令会等待工作流收尾，再停止终端服务器，保留会话数据与存储绑定。重复停止已停止的会话会成功返回；名称不存在时会报错。默认会话也可以通过 `--session default` 停止。Windows 上需先退出运行中的工作流。

## 删除会话

停止并删除命名会话：

```bash
fore-rsi delete --session sglang-throughput
```

`delete` 必须提供 `--session NAME`。命令按会话绑定的存储位置找到工作流，先停止并等待清理完成，再停止并删除终端会话，最后删除工作流目录及其存储绑定。只有工作流或只有终端记录的会话也可以删除。停止失败时，命令会报告错误并保留工作流缓存与绑定。

删除会话会一并删除其中各 Agent 的原生对话记录。默认会话 `default`、会话目录之外的项目文件，以及原生 CLI 在 ForeRSI 之外保存的个人配置和历史记录都会保留。Windows 上需先退出运行中的工作流，再删除会话。

`--workflow`、`--harness`、`--model`、`--effort`、`--max-attempts`、`--max-rounds-without-progress` 和 `--task` 仅用于 `run`。`--cache-dir` 用于 `run`、`list`、`stop` 和 `delete`。

## 诊断日志

Python 诊断日志默认使用 `INFO` 级别。交互终端打开期间，工作流日志写入 `<cache-dir>/workflows/<session>/workflow.log`，也可用 `--log-file` 指定位置。其他命令和已重定向的 stderr 保持原有输出。需要更详细的日志或 JSON 格式时：

```bash
fore-rsi --log-level DEBUG
fore-rsi --log-format json --log-file logs/fore-rsi.jsonl
```

`--log-format` 同时作用于 stderr 和指定文件。文件以 UTF-8 追加写入，缺少的父目录会自动创建；独立运行的进程应使用不同文件。帮助和版本命令不会创建日志文件，正式命令结果仍输出到 stdout。

Agent 对话和原生终端日志沿用各自的记录路径。
