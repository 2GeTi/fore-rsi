# 工作流架构与自定义扩展

[English](workflows.md) | 简体中文

ForeRSI 将团队编排逻辑与底层原生 Agent CLI、会话存储解耦。工作流负责定义团队角色、工作组协作关系、推进各阶段的 MCP 工具以及结束条件。你可以直接使用内置的 `default`、`inference` 或 `meta-default` 工作流，通过 `--workflow <dir>` 直接加载任意自定义或演进产出的工作流目录，或使用 `forersi` 公开 SDK 用 Python 编写新工作流。

日常任务编写与会话操作请参见[用户指南](guide_zh.md)，命令行参数与会话管理子命令请参见 [CLI 参考](cli_zh.md)。

## 架构概览

每个 ForeRSI 会话由三个相互独立的层次协同驱动，工作流作者只需编写 Python 编排逻辑，无需处理特定 CLI 的进程控制或对话存储细节。

| 层次 | 核心类型与模块 | 职责边界 |
| --- | --- | --- |
| 工作流编排层 | `BaseWorkflow`、`SharedCache`、`WorkflowRunner`、`Workgroups`、`Workgroup`、`AgentScheduler`、`BaseAgent`、`ExpectedToolCalls`、`register_agent_tool` | 管理角色注册、按配额项解耦的后端/模型/推理强度并发上限、工作组生命周期、成员间消息传递、按步骤校验的 MCP 工具提交、跨会话复用缓存以及工作流运行状态。 |
| 原生 Agent 运行时 | `AgentRuntime` 各后端实现（`pi`、`codex`、`claude`、`agy`）、`ToolMcpHost`、`collect_session_usage`、`TokenUsage`、`ModelPricing` | 检查并准备所选 CLI 与登录凭据，在内置终端（`forersi-terminal`）中分配独立窗格，挂载单成员专属的本地回环 MCP 端点，投递排队消息或实时引导消息，检测轮次结束，在轮次边界干净轮转膨胀对话，并跨后端去重统计 Token 用量与估算美元成本。 |
| 会话存储与视图 | `Task`、`ExplorationPool`、`ExperimentReport`、`WatchdogReports`、`KnowledgeBase`、`SharedDocs`、`write_task_report`、`Work progress` 终端界面 | 在 `<output-dir>/<session>/` 下持久化 `runtime/workflow.json`、`runtime/usage.json`、任务版本历史、SQLite 探索图存储、单条目 Markdown 记录、跨节点共享架构与剖析目录 `shared/`、结构化会话 `knowledge_base/`（`knowledge/` 与 `meta-knowledge/`）、实时更新的 `report.md` 汇总表与趋势图以及交互式进度界面，并在 `<cache-dir>/` 下共享可复用的仓库、编译缓存与环境。 |

### 生命周期归属

`WorkflowRunner` 负责管理 `BaseWorkflow` 实例外层的会话生命周期：

1. 校验会话产物目录（`<output-dir>/<session>/`）并绑定共享复用缓存（`--cache-dir`），写入记录宿主进程身份与 `WorkflowState.RUNNING` 状态的 `runtime/workflow.json`。
2. 启动 `workflow.tool_mcp_host.serve()`，在 `127.0.0.1` 随机端口开启本地 HTTP 路由，为每个活跃 Agent 挂载互不干扰的 MCP 工具端点。
3. 调用 `await workflow.run(workspace_id)`：在 `self.subflow_tasks` 任务组中运行 `run_workflow(workspace_id)`，退出前执行 `close_workflow()`，并在清理阶段统一关闭所有工作组成员。
4. 将最终 `WorkflowState`（`completed`、`stopped` 或 `failed`）写回 `runtime/workflow.json`。

在工作流内部，`AgentScheduler` 按角色配额（`AgentAllocation`，含默认值为 `5` 的单成员并发子代理上限 `max_subagents`）准入并发请求、在多模型配额槽位间按占用比例均衡派发、按序分配成员名称（如 `explorer-1`、`checker-1`），并在某一 `(harness, model)` 额度耗尽时自动将其配额递补至同角色其余可用槽位（含声明为 `quota: 0` 的后备递补模型）以维持工作 Agent 数量稳定。每个 `BaseAgent` 实例除角色专属工具外统一挂载 `list_team_members` 与临时子代理工具 `delegate_subagent`，通过对应的原生 CLI 适配器（`AgentRuntime`，在 `pi`、`codex`、`claude`、`agy` 上默认以无头模式执行未聚焦后台回合）驱动对话回合，并由 `collect_session_usage` 将主对话、原生子代理与无头 `delegate_subagent`（`agy`、`codex`、`claude`、`pi`）的 Token 用量与美元成本统一归集到所属成员、角色与探索节点。

## 内置 Default 工作流

`DefaultWorkflow`（`workflow_name = "default"`）围绕五个角色实现了通用的递归自我改进闭环。

### 角色职责与池化布局

| 角色 | 角色池归属 | 核心职责 | 角色专属 MCP 工具 |
| --- | --- | --- | --- |
| `Coordinator` | `global` 工作组（入口 Agent，接收 CLI `--model` 与 `--effort` 参数） | 将 `--task` 文件或用户的实时对话解析为结构化 `TaskSubmission` 任务版本，更新角色配额与资源预算，暂停、停止或恢复会话，下发用户追加的探索方向，并转交外部实验报告或资源清理确认。 | `submit_task`、`resume_workflow`、`stop_workflow`、`request_exploration_direction`、`relay_experiment_result`、`confirm_experiment_cleanup` |
| `Explorer` | 共享 `explorers` 探索池（`explorer-1..K`；首名 `Explorer` 先负责基线 `#0`） | 按兼容性从 `--reference` 会话直接迁入 `#0`、`mature` 前沿节点及 `shared/` 共享画像与手册，或在冷启动时提炼写入 `shared/target_profile.md` 并登记基线 `#0`；按新节点开启干净对话，同时在异步提交 `experimenters`、实测前快退回弹、实验结项及多阶段节点内深挖之间按 `node-<id>` 暂存并恢复原热编码会话，按需查阅 `explorations/frontier_brief.md`、`shared/` 与 `knowledge_base/`，坚持单节点单核心机制分层递进，自主闭环筛查与无价值分支退役（`publish=false`），并将实证胜出方案提交发布为 `mature`。 | `submit_exploration_item`、`submit_reference_adoption`（启用 `--reference` 时）、`report_no_viable_direction`、`submit_exploration_update`、`submit_next_action`、`record_knowledge_entry` |
| `Checker` | 共享弹性 `checkers` 审查池 | 在 `Checker` 配额上限内按需惰性创建（配置异构模型时优先分配跨模型家族审查员），仅在 `--reference` 迁入、候选申请晋升 `mature`（`publish=true`，含 `#0` 与指标持平的结构化底座）以及申请分支/全任务结束时低频唤醒，将并发就绪候选聚合成最多 4 项的并排审查批次共享一份 `target_profile.md`、`experiment_runbook.md` 与 `frontier_brief.md` 上下文，穿透核验实际执行的 `experiment_commands`、评测包装脚本与原始逐样本 `artifacts/`（拦截失真的 `#0` 评测标尺与未真实加载的候选代码），并在每批审查结束后立即重置会话。 | `submit_publication_check`、`submit_reference_check`（启用 `--reference` 时） |
| `Experimenter` | 共享 `experimenters` 实验池 | 当磁盘尚无 `shared/experiment_runbook.md` 时一次性准备宿主机共享环境与持久化缓存并编写手册；每当空闲成员开启无在途后台作业的新一波实验时自动重置会话以防历史日志堆积，结合全量待测候选选单、核心指标进展（初始基线 `#0`、当前最强节点与预期目标）及温热资源状态，通过 `claim_experiment` 自主选单认领高价值实验（或利用空闲卡并行展开多工况/工作点微消融），通过 `return_queued_experiment` 退役重复/已证伪方案或在编译/导入/启动预检失败未产出指标前以 `retire=false` 零仪式感直退原作者热编码会话，动态租用 `experiment_resources.units` 资源，预估耗时（`estimated_seconds`），核验候选工作树真实加载并将预热编译隔离在正式计时窗口之外，监控前段轨迹提前止损，确认清理后输出 `experiment_report.md` 与 `experiment_report.json`。 | `claim_experiment`、`return_queued_experiment`、`set_experiment_resources`、`set_experiment_capacity`、`track_experiment`、`list_experiments`、`confirm_experiment_cleanup`、`submit_experiment_report`、`record_knowledge_entry` |
| `Watchdog` | 共享 `watchdogs` 巡检池（`1..W` 名巡检员） | 仅在探索池产生实质增量、里程碑积累、连续停滞或有效周期到达时以全新对话唤醒（无新进展时跳过空转定时巡检），大规模会话可按配额在 `1..3` 个并行巡检分片间分工协作；直接执行本机与集群诊断命令及外部论文/开源检索核实真实状态（不修改在途候选工作树），向在岗队友投递紧急纠偏（`nudges`），通过 `cancel_queued_experiments` 淘汰尚未启动的重复或已证伪排队实验，通过 `requested_directions` 排入高价值合流或探索方向，通过 `role_quotas` 与 `experiment_resource_units` 在线调配角色并发与资源槽位，发布巡检报告，并通过 `record_knowledge_entry` 与 `remove_knowledge_entry` 精简维护 `<session>/knowledge_base/`。 | `submit_watchdog_report`、`record_knowledge_entry`、`remove_knowledge_entry`、`inspect_session_trajectories` |

### 执行流程

```mermaid
flowchart TD
    Start["Coordinator 发布 TaskRevision (submit_task)"] --> Seed["首名 Explorer 迁入 --reference 前沿或提炼 target_profile.md 并登记基线 #0"]
    Seed -->|"无需上机实测"| BasePub{"Checker 终审 #0 发布"}
    Seed -->|"含基线实验需求"| BaseExp["基线 #0 置顶加入 experimenters 实验池"]
    BaseExp --> BaseConclude["Explorer 分析 #0 实测数据"]
    BaseConclude -->|"节点内修正配置 (retry / advance)"| Seed
    BaseConclude --> BasePub
    BasePub -->|"退回修改"| Seed
    BasePub -->|"通过"| OpenPool["并行开启 explorers 探索池 (explorer-1..K)"]
    OpenPool --> NextTask{"待结项队列是否有已完成实验？"}
    NextTask -->|"有（#0 置顶，其余 FIFO）"| Conclude["原作者 Explorer 恢复节点热会话分析结果"]
    NextTask -->|"无"| Propose["全新会话 Explorer 读取 frontier_brief.md 并注册候选节点 (#ID)"]
    Propose --> Implement["按节点绑定会话：编码实现、快筛预检并写入 record/spec .md"]
    Implement -->|"暂存节点会话并异步送测"| ExpQueue["Explorer 立即释放；Experimenter 租卡执行评测"]
    ExpQueue -->|"实测前预检异常快退 (retire=false)"| Implement
    ExpQueue --> ExpReport["Experimenter 写入 experiment_report.md + .json 并释放资源"]
    ExpReport --> ReadyQueue["推入 ready_to_conclude 并刷新 report.md 与 frontier_brief.md"]
    ReadyQueue --> NextTask
    Implement -->|"无实测底座里程碑"| Conclude
    Conclude -->|"节点内继续迭代 (retry / advance_experiment)"| Implement
    Conclude -->|"自主核验退役 (publish=false)"| NextTask
    Conclude -->|"publish=true 或申请 finish"| PubCheck{"Checker 池批量终审发布与结项"}
    PubCheck -->|"退回补证"| Conclude
    PubCheck -->|"通过"| Publish["晋升保留完整 mature 工作树，或归档补丁回收退役目录"]
    Publish --> NextTask
    Start --> Watchdog["watchdogs 巡检池按增量唤醒：推进合流、排查失真并精简知识库"]
```

内置工作流按四个协同阶段运行：

1. 任务发布与动态修订：`CoordinatorAgent` 在 `global` 工作组启动。一旦 `submit_task` 发布首个 `TaskRevision`（`runtime/task/revision_1.json`）并在 `AgentScheduler` 中写入角色配额，工作流立即并发启动探索、实验、Watchdog 巡检与报告生成子流程。后续修订若改动了任务需求或约束，会通过 `mode="steer"` 实时引导正在运行的成员；若仅调整配额、资源池或时间预算，则写入成员收件箱供下一轮读取，避免中断在途实验。
2. 共享画像、冷启动渐进扩并发与按节点暂存续接的异步探索：`ExplorationSubflow` 按 `Coordinator` 为 `Explorer` 配置的优先级槽位在 `explorers` 探索池内启动首名 `Explorer`，同时由 `CheckerPool` 管理 `checkers` 审查池。当挂载了兼容的 `--reference` 会话时，首名 `Explorer` 与 `Checker` 直接迁入 `#0` 及精选 `mature` 前沿节点并同步拷贝 `shared/` 下的 `target_profile.md`、`experiment_runbook.md`、`profiles/` 与 `benchmarks/`，免去重复冷调研；冷启动时则由首名 `Explorer` 一次性提炼写入 `shared/target_profile.md` 并注册基线 `#0`（`#0` 基线在途测量期间至多开启 2 名探路 `Explorer` 先行搭建诊断剖析或微测脚手架，待 `#0` 及其评测脚本与原始逐样本 `artifacts/` 经 `submit_publication_check` 核验无标尺失真后再按完整 `Explorer` 各模型配额并行扩容）。每名 `Explorer` 开启新节点时均从干净会话出发，按需读取 `explorations/frontier_brief.md`（集中展示剩余时间/Token/成本预算、各指标的初始基线 `#0` / 当前最强节点 / 预期目标对照、全量 `mature` 节点相对 `#0` 与最强节点的涨跌及改动摘要、准确的 `record.md` 与 `workspaces/` 路径、在途分支、尚未合流的成熟叶节点，以及常驻可见的会话与内置知识库摘要索引）、`shared/`、`knowledge_base/*/index.md` 并主动开展外部论文与上游开源实现检索，系统通读归属模块完整源码与上下游调用链，在同一连贯会话内聚焦单一正交机制完成方案设计、整洁模块化编码与可组合预检。候选代码工作树按主父节点自动供给至 `<session>/workspaces/<id>-<name>`（支持基于当前单项最强纪录节点以及已完成快测筛查的多层在途前瞻子树继续向下开第 2、第 3 层纵深子分支而无需干等完整评测排完队，并在剩余时间预算不足以支撑新冷分支完成编码与正式评测时自动收敛终局门禁以集中推进在途合流）。提交 `experiment_spec` 时自动按 `node-<id>` 暂存原编码会话（`stash_conversation("node-<id>")`），将实验移交异步队列并立即释放当前 `Explorer` 去优先处理结项队列、实测前快退修复或新节点；实验完成后优先唤醒并派回原作者槽位，自动激活原节点热会话（`activate_conversation("node-<id>")`，完整保留编码心智模型与 KV 缓存并免去重复灌入既有 `record.md` 与变更文件清单；若由其他空闲槽位接手则干净重置并内联 `record.md`、相对主父节点的工作树变更文件清单与 `experiment_report.md`），无缝推进 `retry_experiment` / `advance_experiment` 节点内深挖或有效子机制剥离落袋。常规快筛与未达标分支退役（`publish=false`，按探索图真实父子血缘而非无状态工人槽位统计连续未晋升代数、释放节点暂存会话、归档 `workspace.patch`，并回收未被引用的 `retired`/`rejected` 工作树，同时对仍持有任意指标 `best_source` 最强纪录或基线同键未超越 `best_reference_source` 快筛领先纪录的结项节点保留可运行工作树并在 `frontier_brief.md` 置顶显式展示）由 `Explorer` 自检闭环；申请晋升 `mature`（`publish=true`，仅提供相对主父节点的变更文件清单而不内联截断的 `git diff` 片段，促使 `Checker` 系统打开完整改动文件、未触碰的上下游调用方、底层执行命令溯源与对称路径覆盖进行深度审查，并完整保留可运行工作树）及任务结束（`finish` / `stop_conditions`）则进入 `CheckerPool` 批量并排终审（`submit_publication_check`）。
3. 按实验波次隔离上下文、实测前零仪式感快退与前段轨迹止损：`Explorer` 只声明实验需求（`experiment_spec`、`required_units`、带可选实验前预期值 `expected_value` 的 `target_metrics` 以及可选 `evaluation_mode: "screen" | "full"`），由 `experimenters` 池中的 `Experimenter` 负责实验选单决策、预估耗时（`estimated_seconds`）、构造具体 `experiment_commands`、核验候选工作树真实加载、将编译/JIT 预热隔离在正式计时窗之外并隔离端口与卡号。每当空闲 `Experimenter` 在无在途后台作业时开启新一波实验，都会先重置会话避免上一轮基准日志残留，同时在磁盘保留 `shared/experiment_runbook.md` 并在 `unit_warm_states` 中持续保留主机、卡号与热端口信息。除基线 `#0` 与中断续跑作业置顶直派外，其余排队候选（`#1..#N`）均交由空闲 `Experimenter` 对照全量候选选单、核心指标进展、共享温热实例与在途跑点自主选单：对重复孪生项或已证伪方案调用 `return_queued_experiment(..., retire=true)` 直接退役；对上机前检查或实测前编译/导入/启动预检失败（尚未产出基准指标）的候选，清理进程与锁后调用 `return_queued_experiment(..., retire=false, resources_released=true)` 跳过报告与结项直接弹回原作者热编码会话修复；并通过 `claim_experiment` 从 `experiment_resources.units` 原子认领高价值实验或在多卡空闲时并行展开独立工况/工作点微消融（多卡任务可通过 `track_experiment(..., state="waiting_for_capacity", required_units=...)` 预留凑卡防饿死）。后台作业通过 `track_experiment`（`state="running"`）脱离回合，由本地 `pid` 退出、`stalled_process_tree` 与 `overran_estimate` 唤醒跟进；`Experimenter` 对长耗时评测主动对照当前最强节点检查前段日志与早期指标，一旦确认崩溃或显著落后即提前终止并反馈具体根因。
4. 基于规则化路径的探索共享、实时报告与异常驱动穿透式巡检：`ExplorationPool`、`KnowledgeBase` 与 `WatchdogReports` 的每次更新都会同步刷新 `<session>/report.md`、`explorations/frontier_brief.md` 与 `report_assets/` 图表，人类与各角色直接按固定目录规则读取 `<session>/explorations/<id>-<name>/`（`record.md`、`experiment_report.md`、`experiment_report.json`、`artifacts/`）与 `<session>/workspaces/<id>-<name>/` 下的 `mature` 代码树，无需额外中转查询工具。`WatchdogSubflow` 在基线 `#0` 与首批 2 个候选节点结项后触发开局现场核验，并在运行期由确定性异常检测（跨节点可疑指标碰撞、同工况指标反向背离、连续实测前快退/秒崩、单节点多轮无有效数空转以及合并统计已结项与在途租约的多卡时间加权利用率低于 `40%`）或 `Watchdog` 自主设定的 `next_review_after_seconds` / `wake_after_settled_nodes` 唤醒，在较大规模会话中按 `1..3` 个并行分片直接通读完整改动模块、未触碰的上下游调用链、实际执行的 `experiment_commands`、评测包装脚本与成员对话轨迹，运行集群诊断命令与外部检索，督促 `Experimenter` 当场修复非任务固有的评测包装缺陷并督促 `Explorer` 对高潜力半成品分支原地深挖或剥离有效子机制落袋（避免盲目推入未验证大杂烩合流），通过 `cancel_queued_experiments` 清理重复或父链已证伪的排队项，下发高价值探索与合流方向（`requested_directions`），依据实测各模型产出率（`explorer_model_yield` 与 `usage_summary.by_model`）通过 `role_quotas`、精确到每项模型的 `role_allocations` 与 `experiment_resource_units` 在线调配角色与多模型并发配额及物理资源槽位，并保持 `<session>/knowledge_base/` 精炼高信噪比。

## 内置 Inference 推理工作流

`InferenceWorkflow`（`workflow_name = "inference"`，通过 `--workflow inference` 启动）继承自 `DefaultWorkflow`，围绕“一个模型 × 一个芯片 × 一个特定集群负载状态，交付一套极致定制化推理代码”的核心理念构建：不再停留在黑盒服务参数扫描，而是锁定目标模型的精确张量形状、实机芯片与互连拓扑以及具体集群并发负载状态，剥离通用推理框架热路径上的动态分发、兼容分支与冗余拷贝开销，将算子融合、图捕获、KV/循环状态池、调度与集合通信持续合并收敛为一套完整可交付的定制推理代码与启动配置。

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput_zh.md
```

`InferenceWorkflow` 完整复用 `DefaultWorkflow` 的五角色调度、动态 GPU 租约、`ExplorationPool` 探索池与 `Work progress` 报告能力，并在此之上叠加推理专用提示词、会话级画像文件与按需检索的推理知识库：

- 三维目标锁定（模型 × 芯片 × 集群与负载状态）与消息空间：当尚未从兼容的 `--reference` 会话直接复用时，`explorers` 池的首名 `Explorer` 解析模型 `config.json` 与引擎热路径写入 `shared/target_profile.md`（各层精确张量形状、显存占用、硬件规格、通用框架开销、物理算力与带宽上限及待剖析的稳态阶段占比问题），`experimenters` 池的首名 `Experimenter` 采集实机芯片型号、`nvidia-smi topo -m` NVLink/PCIe 互连拓扑、NUMA 亲和性及热权重/热服务耗时基准写入 `shared/experiment_runbook.md`；单节点全新启动的 `Explorer`、批量审查的 `Checker`、`Experimenter` 与 `Watchdog` 按需查阅上述共享文档，并可在消息空间沉淀稳态性能拆解（`shared/profiles/`）或可复用微基准脚本（`shared/benchmarks/`），全部可在 `Work progress` 的「消息空间」标签页直接展开查阅。
- 内置推理知识库（`forersi/rsi_workflows/inference/knowledge_base/`）：`InferenceWorkflow` 在 `KnowledgeBase` 中将涵盖 18 个技术门类的推理 `knowledge/`（注意力与循环状态、MoE 执行、投机解码、量化、多模态生成、多模型与 LoRA、算子设计与融合、编译与图运行时、并行与集合通信、异构硬件、引擎调度、KV 缓存、路由与准入、分离式推理、弹性扩缩容与放置、模型加载与存储、宿主机流式输出、测量剖析与仿真）以及推理专用 `meta-knowledge/`（三维协同定制、跨层架构所有权、推理生态与剖析器检索地图、稳态归因/热服务复用/防作弊规范）叠加在 `default/knowledge_base/` 之上，支持成员按需通过 `index.md` 检索并在运行期通过 `record_knowledge_entry` 持续向 `<session>/knowledge_base/` 沉淀新发现。
- 热态快速评测与防作弊核验：`Experimenter` 在 `<cache-dir>/workflows/inference/`（或远端 GPU 宿主机共享目录）持久化复用 `HF_HOME`、`TRITON_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR` 与 `FLASHINFER_WORKSPACE_BASE`，对算子与数值改动先用 5–20 秒单卡独立脚本验证加速比与精度一致性（记为 `status: "reference"`）再拉起完整模型服务，跨并发等级复用同一热服务并通过 `/flush_cache` 重置缓存，严格核对零错误请求、输出 Token 长度一致性与任务精度，并持续将正交 `mature` 分支合并收敛为一套统一的定制化推理代码库。

## 内置 `meta-default` 工作流（工作流迭代层）与目录加载

`DefaultMetaWorkflow`（`workflow_name = "meta-default"`，通过 `--workflow meta-default` 启动，亦可按领域继承扩展为 `meta-<domain>` 专用元工作流）在同一套 `BaseWorkflow`、`ExplorationPool`、`WatchdogReports`、`SharedDocs` 与 `KnowledgeBase` 运行时底座上实现了 ForeRSI 第二层（工作流迭代层）通用元工作流。不同于第一层依靠 `Explorer`、`Experimenter` 与独立 `Checker` 池做业务探索，`meta-default` 采用专属的高推理强度三角色元工作流体系（`Coordinator`、`Designer`、`Supervisor`），将单张订单干净会话的工作流构建重构（`Designer`）与不间断的实时穿透监督、内层全生命周期管控及独立审校（`Supervisor`）解耦并行：

```bash
# 监督在跑或新建的第一层任务会话并持续演进 inference 工作流
forersi --session evolve-inference \
  --workflow meta-default \
  --reference sglang-round1 \
  --task tasks/workflow-evolution/evolve-inference_zh.md

# 将演进产出的任意 mature 候选工作流目录直接用于新任务
forersi --session sglang-next \
  --workflow outputs/evolve-inference/workspaces/3-streamlined-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput_zh.md
```

- 从零冷启动与已有工作流监督、内层全生命周期管控与异步派单（`Supervisor`、`InnerSessionMonitor`、`inspect_session_trajectories`、`manage_inner_session` 与 `dispatch_design_order`）：首轮启动时，若起始工作流已存在（`'inference'`、`'default'`、`'meta-default'` 或现有目录路径），`Supervisor` 通过 `register_baseline_workflow` 将其快照登记为基线 `#0` 并在 `shared/workflow_profile.md` 写入精炼的高层架构索引（模块与角色职责边界、各角色的理想人类专家工作标准以及 `#0` / 最强节点 / 预期上限三重标尺）；若尚无起始工作流（冷启动），`Supervisor` 直接向 `Designer` 派发初始设计单 `D1`（`parent_exploration_ids=[]`），由 `Designer` 从零构建首版 `v1`（`#0`）与 `shared/workflow_profile.md` 并先行开展短窗内层试跑建立基线。轮次间隔内，`InnerSessionMonitor` 在本地零模型开销监听受管内层会话目录，一旦出现 `#0` 结算、首波实时对话轨迹、节点结算、内层巡检发布、热切换回退、内层退出或 `Designer` 提交新候选即刻唤醒 `Supervisor`，使实时盯守永不被 `Designer` 的工作流编码轮次阻塞；`inspect_session_trajectories` 直接暴露无硬编码阈值的三重标尺进展、分模型产出率（`explorer_model_yield`）、退役分支中的子指标局部优胜（`retired_submetric_wins`）、标尺与崩溃率取证（`ruler_and_protocol_forensics`）、按工作流版本分组的前后队列归因（`workflow_cohorts`）、高消耗或多次重试节点（`high_cost_or_retry_items`）、多设备时间加权利用率（`time_weighted_unit_utilization`）以及支持从首轮起点（`offset_chars=0`）或末尾（`tail_chars`）切片读取的实时/归档对话轨迹，配合 `manage_inner_session` 由 `Supervisor` 统一执掌内层工作流全套动作（`status`、无头 `start`、`steer` 在线修改配额/资源/排队项与投递提醒、`hot_switch`、普通续跑或排空在途实验重载 `resume`、带历史引用继承重开 `relaunch_with_reference` 以及 `stop`）。
- 按单工作流构建重构、修改自动归档、`<5s` 确定性预检、历史反事实回放与 `Supervisor` 独立审校（`Designer`、`archive_workflow_revision`、`preflight_workflow_directory` 与 `review_workflow_candidate`）：`Designer` 为每张 `DesignOrder`（`D1..Dn`）开启专属干净对话（在 `Supervisor` 切入前审校打回重修时保留温热上下文直接闭环），核阅一手内层产物，排查上下游调用影响面与全量对称路径，在隔离候选目录（`workspaces/<id>-<name>/`）中完成构建或上游机制重构。每次提交或退役均自动执行 `archive_workflow_revision`，将完整历史工作流代码归档至 `explorations/<id>-<name>/archive/rev-<k>/`，并同步生成相对父工作流（`workspace.patch`、`rev-<k>.patch`）及上一修订版（`rev-<k>.from-rev-<k-1>.patch`）的统一补丁。`preflight_workflow_directory` 在零 LLM 调用下复用 `ruff`（`E9,F821,F822,F823` 及 `ast.parse` 兜底）拦截未定义符号与语法错误，完成 `knowledge_base/` 校验、Jinja2 `{% extends %}` 子块合法性检查与 `StrictUndefined` 全常驻/步骤模板渲染、相对 `#0` 的分角色提示词客观字数对比（`per_role_prompt_deltas`）、`WorkflowOverlay` 热挂载冒烟，以及基于真实历史会话节点的反事实回放（`replay_session_path`，客观输出 `team_and_resource_replay` 与 `validation_hook_replay`）。异构家族优先且不直接改写候选代码的 `Supervisor` 一方面通过 `review_workflow_candidate` 执行切入前审校（打回时由同一 `Designer` 对话就地重修，通过时可在同轮立即调用 `manage_inner_session` 切入部署），另一方面在实跑后依据 `workflow_cohorts` 表现、对称路径零复发与全工况不回退证据完成 `mature` 结算（`submit_supervision_turn(action='settle_candidate')`）。
- 内层切换历史工作流归档与目录开箱复用（`control_inner_session`、`archive_prior_inner_workflow`、`load_workflow_class_from_directory` 与 `DefaultWorkflow.activate_workflow_directory`）：每当 `Supervisor` 将内层会话切换或重载至新版工作流目录前，`archive_prior_inner_workflow` 都会先把内层原先激活的本地工作流目录自动归档至 `<inner>/runtime/workflow_archive/<seq>-<slug>/`（记录 `history.jsonl`），随后按改动深度执行 `hot_switch`（写入 `runtime/.workflow-switch` 在线挂载 `WorkflowOverlay`，为每个节点持久化标记 `ExplorationItem.workflow_source`，跨 `run` 与 `resume` 保持在途节点绑定快照收口，异常毫秒级回退）、`resume`（默认等待在途实验租约安全排空后执行 `forersi stop` 与 `forersi resume --detach --workflow <dir>`，完整保留谱系与温热缓存重载工作流类）或 `relaunch_with_reference`（自动停止旧内层会话防硬件冲突，挂载 `--reference`、继承提纯后的 `shared/` 与 `knowledge_base/` 资产，并支持通过 `seed_from_exploration_id` 直接以历史最强节点作为新会话起点）。任意 `mature` 候选目录均可通过 `forersi --workflow <dir>` 直接独立运行。

## 构建自定义工作流

自定义工作流直接复用与 `DefaultWorkflow` 相同的调度器、终端窗格管理与 MCP 工具底座，所需公开类型均可从顶层包 `forersi` 导入。

### 完整示例：迭代式代码审查工作流

在项目目录下新建 `review_workflow.py`。该工作流启动交互式入口角色 `Author` 与审查工作组 `Reviewer`，由 `Reviewer` 检查工作区改动并反馈修改意见，循环迭代直至审查通过或达到 `--max-attempts` 上限。

```python
import asyncio
from pathlib import Path
from typing import Literal
from forersi import (
    AgentConfig, BaseAgent, BaseWorkflow, ExpectedToolCalls,
    Workgroup, WorkflowConfig, WorkflowState, register_agent_tool,
)


async def submit_draft(summary: str, *, author: "AuthorAgent") -> dict[str, object]:
    """Submit a summary of the current workspace changes for review."""
    if author.active_step_calls is not None:
        author.require_tool_submission("submit_draft")
    author.latest_summary = summary
    author.draft_ready.set()
    return {"submitted": True}


async def submit_verdict(approved: bool, summary: str, *, reviewer: "ReviewerAgent") -> dict[str, object]:
    """Record whether the reviewed changes are approved and summarize findings."""
    reviewer.require_tool_submission("submit_verdict")
    reviewer.verdict = (approved, summary)
    return {"approved": approved}


class AuthorAgent(BaseAgent):
    role_name = "Author"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.draft_ready = asyncio.Event()
        self.latest_summary = ""
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_draft, author=self)])
        self.system_prompt = "You are the Author. Implement the request or review feedback, then call submit_draft with a concise summary."

    async def revise(self, prompt: str) -> bool:
        self.draft_ready.clear()
        return await self.request_submission(prompt, ExpectedToolCalls(step="draft", tools=frozenset({"submit_draft"})))


class ReviewerAgent(BaseAgent):
    role_name = "Reviewer"

    def __init__(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: "ReviewWorkflow") -> None:
        self.verdict: tuple[bool, str] | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=[register_agent_tool(submit_verdict, reviewer=self)])
        self.system_prompt = "You are the Reviewer. Inspect the workspace diff and tests, then call submit_verdict with your decision."

    async def review(self, summary: str) -> tuple[bool, str] | None:
        self.verdict = None
        prompt = f"Review the current workspace changes.\n\nAuthor summary:\n{summary}"
        ok = await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))
        return self.verdict if ok else None


class ReviewWorkflow(BaseWorkflow):
    workflow_name = "code-review"
    agent_roles = {AuthorAgent.role_name: AuthorAgent, ReviewerAgent.role_name: ReviewerAgent}

    def __init__(self, config: WorkflowConfig, session_directory: Path, *, cache_directory: Path | None = None) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.review_log = session_directory / "latest_review.md"
        self.checkpoint_file = self.workflow_runtime_directory / "checkpoint.json"

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        author = await self.start_entry_agent(AuthorAgent, workspace_id)
        review_group = await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))
        reviewer = review_group.member(ReviewerAgent)
        if self.config.task is not None:
            if not await author.revise(f"Implement the task in {self.config.task} and call submit_draft."):
                return WorkflowState.STOPPED
        else:
            await author.draft_ready.wait()

        for _ in range(self.config.max_attempts):
            verdict = await reviewer.review(author.latest_summary)
            if verdict is None:
                return WorkflowState.STOPPED
            approved, summary = verdict
            self.review_log.write_text(summary + "\n", encoding="utf-8")
            if approved:
                return None
            if not await author.revise(f"Address this review feedback and call submit_draft:\n\n{summary}"):
                return WorkflowState.STOPPED
        return WorkflowState.STOPPED
```

### 分步实现说明

#### 1. 定义异步 MCP 角色工具

角色工具是返回 `dict[str, object]` 的 `async def` 函数，MCP 服务器会根据函数签名与文档字符串自动生成输入 Schema：

- 模型可见参数声明为带类型注解的普通参数（如 `approved: bool`、`summary: str`），工作流内部依赖声明为仅限关键字参数（如 `*, reviewer: "ReviewerAgent"`）。
- 在实例化角色时使用 `register_agent_tool(submit_verdict, reviewer=self)` 绑定内部依赖。该函数会从公开签名中剔除已绑定参数，使模型仅看到业务入参。
- 由工作流步骤驱动的工具应在入口处调用 `agent.require_tool_submission("submit_verdict")`，拒绝非当前步骤的误调或同一轮次内的重复提交。若需返回可由模型当轮修正的业务校验错误，请从 `mcp.server.mcpserver.exceptions` 抛出 `ToolError`。
- 若入口 Agent 的工具既可在人工自由对话轮次中触发，也可在工作流步骤中触发（例如未传 `--task` 时的 `submit_draft`），可先判断 `if author.active_step_calls is not None:` 再执行 `require_tool_submission`。

#### 2. 继承 `BaseAgent` 定义角色

每个角色继承 `BaseAgent` 并声明类属性 `role_name`：

- 保持与调度器一致的构造函数签名：`AgentScheduler.create_agent` 会以 `agent_class(agent_name, workgroup, config, workflow=workflow)` 创建实例，因此子类 `__init__` 必须接收 `(self, agent_name: str, workgroup: Workgroup, agent_config: AgentConfig, *, workflow: MyWorkflow)`，并将绑定后的 `tools` 传给 `super().__init__(...)`（`BaseAgent` 会默认挂载只读的 `list_team_members` 工具，便于成员查询在岗队友、当前步骤、关联节点及供原生 CLI 通信使用的 `native_session_id`）。
- 在 `__init__` 内设置 `self.system_prompt`。调度器在构造实例后会立即启动原生终端窗格，并将 `self.system_prompt` 传给 `agent_runtime.start(...)`。
- 使用 `await self.request_submission(prompt, ExpectedToolCalls(step="review", tools=frozenset({"submit_verdict"})))` 发起受控轮次。当多个候选工具任选其一即可完成步骤时，将 `ExpectedToolCalls` 的 `require_all` 设为 `False`；若补交重试不应重复执行耗时副作用，可通过 `retry_prompt` 指定仅提交结果的提示词。

#### 3. 继承 `BaseWorkflow` 编排流程

每个工作流继承 `BaseWorkflow`：

- 定义非空的 `workflow_name`，并在 `agent_roles = {Role.role_name: Role, ...}` 中登记所有角色类。`BaseWorkflow.__init__` 会将 `agent_roles` 交给 `AgentScheduler`，为每个角色初始化 `1` 个默认并发槽位；运行期如需动态调整模型或并发配额，可使用 `async with self.agent_scheduler.role_quota_update(allocations):`。
- 按 `BaseWorkflow` 提供的目录属性分层存放产物、内部断点与跨会话缓存（子类构造函数签名为 `__init__(self, config: WorkflowConfig, session_directory: Path, *, cache_directory: Path | None = None)`）：面向用户的报告与交付物写在 `self.session_directory`（`<output-dir>/<session>/`），工作流私有断点与临时提交草稿写在 `self.workflow_runtime_directory`（`<session>/runtime/workflow/`），跨会话复用的代码仓库、编译缓存、环境或工作流专用缓存放在 `self.shared_cache`（`repos_dir`、`build_dir`、`envs_dir` 及 `workflow_dir(self.workflow_name)`）。执行 `forersi delete --session <name>` 时仅删除 `self.session_directory`，保留 `self.shared_cache`。
- 在运行中随时调用 `self.collect_usage()` 查询去重后的实时 Token 用量与美元成本，或调用 `self.flush_usage()` 落盘 `<session>/runtime/usage.json`（`WorkflowRunner` 在会话退出时也会自动落盘），便于自定义工作流设置成本预算或围绕效果、效率与成本横向评估不同工作流方案。
- 使用 `await self.start_entry_agent(AuthorAgent, workspace_id)` 启动面向用户的主入口 Agent，自动应用 CLI 传入的 `--model` 与 `--effort` 并将焦点切至该窗格。
- 使用 `await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))` 创建其他工作组并启动成员，将跨工作组共享信息沉淀到 `self.session_directory` 或 `self.shared_cache` 下的文件中，使异构模型后端与轮转重置后的零上下文对话都能按需读取共享状态，而无需跨工作组复制庞大的聊天记录。
- `run_workflow` 正常完成时返回 `None`（记为 `WorkflowState.COMPLETED`），因停止条件或达到尝试上限提前终止时返回 `WorkflowState.STOPPED`。`BaseWorkflow.run` 会在退出时自动等待 `self.subflow_tasks` 中的后台协程结束并关闭全部工作组。

## 运行与打包自定义工作流

开发调试阶段可直接通过模块路径加载工作流，正式分发时可通过 Python 包入口点注册简短名称。

### 本地模块直接运行

在包含 `review_workflow.py` 的目录（或项目根目录）下，向 `--workflow` 传入 `module:ClassName` 或 `<path/to/file.py>:ClassName`：

```bash
forersi --session review-1 --workflow review_workflow:ReviewWorkflow
```

ForeRSI 会将当前工作目录与 Git 仓库根目录加入 `sys.path`，在创建终端或会话目录前校验 `ReviewWorkflow` 是否为带有非空 `workflow_name` 的具体 `BaseWorkflow` 子类，完成 `--harness` 凭据检查后打开终端工作区。若同时传入 `--task task.md`，`AuthorAgent` 会直接读取任务文件开始工作，无需等待手动输入。

### 通过 Python 包插件分发

若要在任意目录按名称调用自定义工作流，可在发布包的 `pyproject.toml` 中注册 `forersi.workflows` 入口点：

```toml
[project.entry-points."forersi.workflows"]
code-review = "my_package.review_workflow:ReviewWorkflow"
```

将该包安装到 `forersi` 所在的运行环境后（例如执行 `uv tool install --python 3.13 --with ./my-package forersi`，或在共用虚拟环境中执行 `pip install -e ./my-package`），即可直接通过注册名称启动：

```bash
forersi --session review-1 --workflow code-review
```

## 复用会话存储与 DefaultWorkflow

自定义工作流可以按需复用内置的数据存储、报告生成与默认工作流实现：

- 扩展 `DefaultWorkflow`：从 `forersi` 导入并继承 `DefaultWorkflow`，即可保留完整的五角色 RSI 闭环，同时替换 `agent_roles`、重写 `effective_team_roles`、`extra_role_tools`、`role_conversation_reset_tokens`、`effective_watchdog_interval_seconds`、通过 `prompts_dirs`（支持 `{% extends "default/<role>/<step>.j2" %}` 仅重写领域差异 `{% block %}`）、`knowledge_base_dirs`、`extra_prompt_context()` 叠加领域提示词与内置知识基线（如 `InferenceWorkflow`）、重写确定性准入策略钩子（`validate_direction_submission`、`validate_exploration_submission`、`validate_experiment_report`、`validate_conclusion_submission`），或重写 `run_workflow` 与 `close_workflow` 钩子。
- 在自定义 `BaseWorkflow` 中接入 `Work progress` 与 `report.md`：可从 `forersi.workflow_runtimes` 导入 `ExplorationPool`、`ExplorationItem`、`Task`、`ExperimentReport`、`WatchdogReports`、`KnowledgeBase`、`record_knowledge_entry` 与 `remove_knowledge_entry`，并从 `forersi.reporting.task_report` 导入 `write_task_report`。由于内置 `Work progress` 界面直接读取 `self.session_directory` 下的 `explorations/lineage.sqlite3`、`runtime/agent_states.json`、`runtime/task/stop.json`、`watchdog/published.json` 与 `knowledge_base/`，并按实际工作组与可选的 `BaseWorkflow.team_graph_metadata()`（`pool_queues`、`active_links` 与 `control_pools`）动态编排 `Agent 团队` 多列拓扑，任何自定义工作流或元工作流无需改动 UI 代码即可获得交互式谱系图、多列团队协作图、指标对比、巡查报告与内联知识库浏览视图。
