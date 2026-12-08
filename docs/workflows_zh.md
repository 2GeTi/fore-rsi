# 工作流架构与自定义扩展

[English](workflows.md) | 简体中文

ForeRSI 将团队编排逻辑与底层原生 Agent CLI、会话存储解耦。工作流负责定义团队角色、工作组协作关系、推进各阶段的 MCP 工具以及结束条件。你可以直接使用内置的 `default` 或 `inference` 任务工作流（`forersi/task_workflows/`），使用平行的内置 `rsi-default` 工作流（`forersi/rsi_workflows/default/`）监督与改进任务工作流，通过 `--workflow <dir>` 直接加载任意自定义或迭代产出的工作流目录，或使用 `forersi` 公开 SDK 用 Python 编写新工作流。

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
| `Checker` | 共享弹性 `checkers` 审查池 | 在 `Checker` 配额上限内按需创建（配置多款模型时优先分配不同厂商的审查模型），仅在 `--reference` 迁入、候选申请晋级 `mature`（`publish=true`，含 `#0` 与指标暂持平的结构重构节点）及申请任务收尾时唤醒，将并发就绪候选聚合成最多 4 项一组共享项目背景上下文，直接核查完整改动源码、实际执行的 `experiment_commands`、评测脚本与逐样本原始 `artifacts/`（拦截评测口径失真与未真实生效的代码），每批审完立即重置对话。 | `submit_publication_check`、`submit_reference_check`（启用 `--reference` 时） |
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
2. 共享画像、渐进扩并发与异步探索：`ExplorationSubflow` 在 `explorers` 探索池启动首名 `Explorer`，由 `CheckerPool` 管理 `checkers` 审查池。挂载兼容 `--reference` 会话时直接迁入 `#0`、精选 `mature` 节点与 `shared/` 文档（`target_profile.md`、`experiment_runbook.md`、`profiles/`、`benchmarks/`）；冷启动时由首名 `Explorer` 写入 `shared/target_profile.md` 并建立 `#0`（测量与 `submit_publication_check` 核验 `#0` 期间至多开 2 名探路 `Explorer`），待 `#0` 确立后放开完整并发配额。每名 `Explorer` 开启新节点时均启用干净对话，按需读取 `explorations/frontier_brief.md`（预算、相对 `#0` / 当前最好结果 / 预期目标的进展、已有 `mature` 节点摘要与路径、在途分支及知识库摘要索引）、`shared/` 与 `knowledge_base/*/index.md`，从主父节点派生 `<session>/workspaces/<id>-<name>`（支持顺着单项最强节点及快筛胜出的在途分支继续往下深挖，临近预算耗尽时自动停开新冷分支以集中合版）。提交 `experiment_spec` 后按 `node-<id>` 暂存当前对话（`stash_conversation("node-<id>")`），立即释放 `Explorer` 去处理其他节点；实验跑完后优先唤醒原作者恢复原对话（`activate_conversation("node-<id>")`）继续结项或深挖。日常未达标分支（`publish=false`）由 `Explorer` 自检收尾、归档 `workspace.patch` 并回收未引用目录（仍持有任一分项 `best_source` 或未超越 `best_reference_source` 最高纪录的节点自动保留完整代码目录）；申请晋级 `mature`（`publish=true`，由 `Checker` 直接通读完整改动源码与上下游调用方）及任务收尾则由 `CheckerPool` 成批终审。
3. 实验池自主选单、实测前快退与早期止损：`Explorer` 只提交实验需求（`experiment_spec`、`required_units`、`target_metrics` 与可选 `evaluation_mode: "screen" | "full"`），由 `Experimenter` 负责选单、预估耗时、拼装 `experiment_commands`、复用热环境以及隔离卡号与端口。空闲 `Experimenter` 开启新一波实验前先重置对话清理旧日志，仅在磁盘与 `unit_warm_states` 保留 `experiment_runbook.md` 与热实例信息。除 `#0` 与中断续跑任务优先执行外，其余待测单由 `Experimenter` 对照完整队列、指标进展与热环境自主挑选：重复或父节点已证伪的直接调用 `return_queued_experiment(..., retire=true)` 退场；尚未跑出指标就编译或启动失败的调用 `return_queued_experiment(..., retire=false, resources_released=true)` 直接弹回原作者热对话修复；高价值或能复用热环境的通过 `claim_experiment` 认领（多卡任务可用 `track_experiment(..., state="waiting_for_capacity")` 预留凑卡）。后台实验在进程退出、卡死或超时时自动唤醒 `Experimenter`，运行前段若已崩溃或明显落后于当前最好结果则提前终止并反馈原因。
4. 固定目录共享、实时报告与按异常唤醒的全局巡检：`ExplorationPool`、`KnowledgeBase` 与 `WatchdogReports` 更新时自动刷新 `<session>/report.md`、`explorations/frontier_brief.md` 与 `report_assets/` 图表，各角色按固定路径直接读取 `<session>/explorations/<id>-<name>/` 与 `<session>/workspaces/<id>-<name>/`。`WatchdogSubflow` 在 `#0` 与头两个节点结项后做首次现场核查，随后按测量异常（跨节点同分碰撞、分项指标背离、连续启动秒崩、单节点多轮空转或多卡时间加权利用率低于 `40%`）及 `Watchdog` 自定的 `next_review_after_seconds` / `wake_after_settled_nodes` 唤醒，按规模由 `1..3` 个分片直接阅读完整改动模块、上下游代码、实际执行命令与对话记录，运行机器检查命令与外部检索，提醒 `Experimenter` 与 `Explorer`（包括提取淘汰分支里已见效的部分改进），通过 `cancel_queued_experiments` 清理无效待测单、下发 `requested_directions`、按 `explorer_model_yield` 与 `usage_summary.by_model` 在线调整 `role_quotas` / `role_allocations` / `experiment_resource_units`，并整理精简 `<session>/knowledge_base/`。

## 内置 Inference 推理工作流

`InferenceWorkflow`（`workflow_name = "inference"`，通过 `--workflow inference` 启动）继承自 `DefaultWorkflow`，围绕“一个模型 × 一个芯片 × 一个特定集群负载状态，交付一套极致定制化推理代码”的核心理念构建：不再停留在黑盒服务参数扫描，而是锁定目标模型的精确张量形状、实机芯片与互连拓扑以及具体集群并发负载状态，剥离通用推理框架热路径上的动态分发、兼容分支与冗余拷贝开销，将算子融合、图捕获、KV/循环状态池、调度与集合通信持续合并收敛为一套完整可交付的定制推理代码与启动配置。

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/task-workflows/inference-optimization/sglang-throughput_zh.md
```

`InferenceWorkflow` 完整复用 `DefaultWorkflow` 的五角色调度、动态 GPU 租约、`ExplorationPool` 探索池与 `Work progress` 报告能力，并在此之上叠加推理专用提示词、会话级画像文件与按需检索的推理知识库：

- 三维目标锁定（模型 × 芯片 × 集群与负载状态）与消息空间：当尚未从兼容的 `--reference` 会话直接复用时，`explorers` 池的首名 `Explorer` 解析模型 `config.json` 与引擎热路径写入 `shared/target_profile.md`（各层精确张量形状、显存占用、硬件规格、通用框架开销、物理算力与带宽上限及待剖析的稳态阶段占比问题），`experimenters` 池的首名 `Experimenter` 采集实机芯片型号、`nvidia-smi topo -m` NVLink/PCIe 互连拓扑、NUMA 亲和性及热权重/热服务耗时基准写入 `shared/experiment_runbook.md`；单节点全新启动的 `Explorer`、批量审查的 `Checker`、`Experimenter` 与 `Watchdog` 按需查阅上述共享文档，并可在消息空间沉淀稳态性能拆解（`shared/profiles/`）或可复用微基准脚本（`shared/benchmarks/`），全部可在 `Work progress` 的「消息空间」标签页直接展开查阅。
- 内置推理知识库（`forersi/task_workflows/inference/knowledge_base/`）：`InferenceWorkflow` 在 `KnowledgeBase` 中将涵盖 18 个技术门类的推理 `knowledge/`（注意力与循环状态、MoE 执行、投机解码、量化、多模态生成、多模型与 LoRA、算子设计与融合、编译与图运行时、并行与集合通信、异构硬件、引擎调度、KV 缓存、路由与准入、分离式推理、弹性扩缩容与放置、模型加载与存储、宿主机流式输出、测量剖析与仿真）以及推理专用 `meta-knowledge/`（三维协同定制、跨层架构所有权、推理生态与剖析器检索地图、稳态归因/热服务复用/防作弊规范）叠加在 `default/knowledge_base/` 之上，支持成员按需通过 `index.md` 检索并在运行期通过 `record_knowledge_entry` 持续向 `<session>/knowledge_base/` 沉淀新发现。
- 热态快速评测与防作弊核验：`Experimenter` 在 `<cache-dir>/workflows/inference/`（或远端 GPU 宿主机共享目录）持久化复用 `HF_HOME`、`TRITON_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR` 与 `FLASHINFER_WORKSPACE_BASE`，对算子与数值改动先用 5–20 秒单卡独立脚本验证加速比与精度一致性（记为 `status: "reference"`）再拉起完整模型服务，跨并发等级复用同一热服务并通过 `/flush_cache` 重置缓存，严格核对零错误请求、输出 Token 长度一致性与任务精度，并持续将正交 `mature` 分支合并收敛为一套统一的定制化推理代码库。

## 内置 `rsi-default` 工作流（RSI 工作流层）与目录加载

`DefaultRsiWorkflow`（`workflow_name = "rsi-default"`，源码组织在 `forersi/rsi_workflows/default/`，通过 `--workflow rsi-default` 启动，亦可按领域继承扩展为 `rsi-<domain>` 专用工作流）在同一套 `BaseWorkflow`、`ExplorationPool`、`WatchdogReports`、`SharedDocs` 与 `KnowledgeBase` 运行时底座上实现了 ForeRSI 第二层（RSI 工作流层）的工作流新建、监督与持续改进闭环。不同于第一层依靠 `Explorer`、`Experimenter` 与独立 `Checker` 池做业务探索，`rsi-default` 按 `agents/{coordinator,designer,supervisor}/` 与 `subflows/` 采用模块化三角色分工，把每张设计单开启干净对话的工作流过程设计与重构（`Designer`）与不间断的内层现场监督、原生 Bash 会话操作及独立代码审查（`Supervisor`）分开并行：

```bash
# 监督在跑或新建的第一层任务会话并持续改进 inference 工作流
forersi --session rsi-inference \
  --workflow rsi-default \
  --reference sglang-round1 \
  --task tasks/rsi-workflows/rsi-inference_zh.md

# 将产出的任意 mature 候选工作流目录直接用于新任务
forersi --session sglang-next \
  --workflow outputs/rsi-inference/workspaces/3-streamlined-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/task-workflows/inference-optimization/sglang-throughput_zh.md
```

- 冷启动或已有工作流立项与零空闲 Token 监督（`Supervisor`、`InnerSessionMonitor`、`register_baseline_workflow`、`dispatch_design_order`）：首轮启动时，已有起始工作流则由 `Supervisor` 通过 `register_baseline_workflow` 快照登记为 `#0` 并写入 `shared/workflow_profile.md`；尚无起始工作流则派发 `D1`（`parent_exploration_ids=[]`）交由 `Designer` 从零搭建首版 `v1`（`#0`）并先跑 1～2 节点小试跑再放开并发。轮次间隔内，`InnerSessionMonitor` 在本地零 Token 监听内层落盘事件并按需唤醒 `Supervisor`，自动注入精简诊断摘要（相对 `#0` / 当前最好结果 / 预期上限的指标进展、各模型产出、淘汰分支中的分项胜出结果、评测命令与崩溃统计、按工作流版本分组的前后表现、高消耗重试项与设备利用率），`Supervisor` 直接通过原生文件与命令行工具查阅原始对话与完整源码。
- 先做过程设计与模块化编写、自动备份旧代码、`<5s` 上线前检查与独立审查（`Designer`、`archive_workflow_revision`、`preflight_workflow_directory`、`submit_workflow_candidate`、`review_workflow_candidate`）：`Designer` 为每张 `DesignOrder`（`D1..Dn`）开启独立干净对话（上线前审查打回时保留该对话直接改完），先理顺角色协作过程与分层目录结构（`workflow.py`、`agents/`、`subflows/`、`prompts/`、`knowledge_base/`），在 `workspaces/<id>-<name>/` 中完成重构，直接用 Python 运行 `forersi.preflight_workflow_directory`（检查 `ruff` / `symtable` 未定义变量与语法、`knowledge_base/`、Jinja2 `{% extends %}` 子块名与 `StrictUndefined` 渲染、相对 `#0` 的提示词字数变化、`WorkflowOverlay` 热挂载，并拿历史节点回放 `validate_*` 钩子），最后通过单工具 `submit_workflow_candidate` 提交（自动备份 `explorations/<id>-<name>/archive/rev-<k>/` 并生成 `workspace.patch`）。尽量选用不同厂商模型且不直接改候选代码的 `Supervisor` 先通过 `review_workflow_candidate` 对过程设计合理性与代码简洁优雅度把关，实跑确认 `workflow_cohorts` 不回退且对称路径零复发后再通过 `submit_supervision_turn(action='settle_candidate')` 晋级 `mature`。
- 原生 Bash 操作内层会话与旧工作流自动备份：`Supervisor` 直接通过 `forersi run --detach` 启动后台内层会话，向 `<inner>/runtime/.supervisor-steer` 追加 JSON 在线调控配额与提醒，通过 `printf '%s\n' "<dir>" > <inner>/runtime/.workflow-switch` 在线热切已批准工作流（底座自动将内层原先的工作流备份到 `<inner>/runtime/workflow_archive/<seq>-<slug>/`，在途节点按旧快照收尾，异常 `<1ms` 自动回退），等在跑实验结束后通过 `forersi stop` + `forersi resume --detach --workflow <dir>` 重载完整工作流类，或直接基于前序 `--reference` 最强节点重开新会话。任意 `mature` 目录均可直接传给 `forersi --workflow <dir>` 独立运行。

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

- 仅将推进工作流步骤状态、跨工作组唤醒与写入共享状态库的动作注册为 MCP 工具；命令行启动、目录复制、文件查阅与本地校验脚本直接交给 Agent 的原生 Bash、Python 与文件工具完成。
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
- 使用 `await self.workgroups.create(workspace_id=workspace_id, agents=(ReviewerAgent,))` 创建其他工作组并启动成员，将跨工作组共享信息沉淀到 `self.session_directory` 或 `self.shared_cache` 下的文件中，使不同模型后端与轮转重置后的新对话都能按需读取共享状态，而无需跨工作组复制庞大的聊天记录。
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
