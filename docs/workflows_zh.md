# 工作流架构与自定义扩展

[English](workflows.md) | 简体中文

ForeRSI 将团队编排逻辑与底层原生 Agent CLI、会话存储解耦。工作流负责定义团队角色、工作组协作关系、推进各阶段的 MCP 工具以及结束条件。你可以直接使用内置的 `default`、`inference`、`meta_default` 或 `meta_inference` 工作流，也可以通过 `forersi` 公开 SDK 用 Python 编写自定义工作流。

日常任务编写与会话操作请参见[用户指南](guide_zh.md)，命令行参数与会话管理子命令请参见 [CLI 参考](cli_zh.md)。

## 架构概览

每个 ForeRSI 会话由三个相互独立的层次协同驱动，工作流作者只需编写 Python 编排逻辑，无需处理特定 CLI 的进程控制或对话存储细节。

| 层次 | 核心类型与模块 | 职责边界 |
| --- | --- | --- |
| 工作流编排层 | `BaseWorkflow`、`SharedCache`、`WorkflowRunner`、`Workgroups`、`Workgroup`、`AgentScheduler`、`BaseAgent`、`ExpectedToolCalls`、`register_agent_tool` | 管理角色注册、按配额项解耦的后端/模型/推理强度并发上限、工作组生命周期、成员间消息传递、按步骤校验的 MCP 工具提交、跨会话复用缓存以及工作流运行状态。 |
| 原生 Agent 运行时 | `AgentRuntime` 各后端实现（`pi`、`codex`、`claude`、`agy`）、`ToolMcpHost`、`collect_session_usage`、`TokenUsage`、`ModelPricing` | 检查并准备所选 CLI 与登录凭据，在内置终端（`forersi-terminal`）中分配独立窗格，挂载单成员专属的本地回环 MCP 端点，投递排队消息或实时引导消息，检测轮次结束，在轮次边界干净轮转膨胀对话，并跨后端去重统计 Token 用量与估算美元成本。 |
| 会话存储与视图 | `Task`、`ExplorationPool`、`ExperimentReport`、`WatchdogReports`、`KnowledgeBase`、`SharedDocs`、`MetaWorkflowStore`、`write_task_report`、`Work progress` 终端界面 | 在 `<output-dir>/<session>/` 下持久化 `runtime/workflow.json`、`runtime/usage.json`、任务版本历史、SQLite 探索谱系图、单条目 Markdown 记录、跨节点共享架构与剖析目录 `shared/`、结构化会话 `knowledge_base/`（`knowledge/` 与 `meta-knowledge/`）、会话级演进工作流产物 `meta_workflow/`、实时更新的 `report.md` 汇总表与趋势图以及交互式进度界面，并在 `<cache-dir>/` 下共享可复用的仓库、编译缓存与环境。 |

### 生命周期归属

`WorkflowRunner` 负责管理 `BaseWorkflow` 实例外层的会话生命周期：

1. 校验会话产物目录（`<output-dir>/<session>/`）并绑定共享复用缓存（`--cache-dir`），写入记录宿主进程身份与 `WorkflowState.RUNNING` 状态的 `runtime/workflow.json`。
2. 启动 `workflow.tool_mcp_host.serve()`，在 `127.0.0.1` 随机端口开启本地 HTTP 路由，为每个活跃 Agent 挂载互不干扰的 MCP 工具端点。
3. 调用 `await workflow.run(workspace_id)`：在 `self.subflow_tasks` 任务组中运行 `run_workflow(workspace_id)`，退出前执行 `close_workflow()`，并在清理阶段统一关闭所有工作组成员。
4. 将最终 `WorkflowState`（`completed`、`stopped` 或 `failed`）写回 `runtime/workflow.json`。

在工作流内部，`AgentScheduler` 按角色配额（`AgentAllocation`，含默认值为 `5` 的单成员并发子代理上限 `max_subagents`）准入并发请求、在多模型配额槽位间按占用比例均衡派发、按序分配成员名称（如 `explorer-1`、`checker-1`），并在某一 `(harness, model)` 额度耗尽时自动将其配额递补至同角色其余可用槽位（含声明为 `quota: 0` 的后备递补模型）以维持工作 Agent 数量稳定。每个 `BaseAgent` 实例除角色专属工具外统一挂载 `list_team_members` 与临时子代理工具 `delegate_subagent`，通过对应的原生 CLI 适配器（`AgentRuntime`，在 `pi`、`codex`、`claude`、`agy` 上默认以无头模式执行未聚焦后台回合）驱动对话回合，并由 `collect_session_usage` 将主对话、原生子代理与无头 `delegate_subagent`（`agy`、`codex`、`claude`、`pi`）的 Token 用量与美元成本统一归集到所属成员、角色与探索节点。

## 内置 Default 工作流

`DefaultWorkflow`（`workflow_name = "default"`）围绕五个角色实现了通用的递归自我改进闭环。

### 角色职责与工作组布局

| 角色 | 工作组归属 | 核心职责 | 角色专属 MCP 工具 |
| --- | --- | --- | --- |
| `Coordinator` | `global` 工作组（入口 Agent，接收 CLI `--model` 与 `--effort` 参数） | 将 `--task` 文件或用户的实时对话解析为结构化 `TaskSubmission` 任务版本，更新角色配额与资源预算，暂停、停止或恢复会话，下发用户追加的探索方向，并转交外部实验报告或资源清理确认。 | `submit_task`、`resume_workflow`、`stop_workflow`、`request_exploration_direction`、`relay_experiment_result`、`confirm_experiment_cleanup`、`query_explorations` |
| `Explorer` | 常驻探索工作组 `workgroup-1..K`（`workgroup-1` 先负责基线 `#0`） | `workgroup-1` 按兼容性从 `--reference` 会话直接迁入 `#0`、`mature` 前沿节点及 `shared/` 共享画像与手册，或在首次冷启动时提炼写入 `shared/target_profile.md` 并登记基线 `#0`，结项 `#0` 后继续常规轮次；所有零上下文探索工作组按需查阅 `explorations/frontier_brief.md`、`query_explorations`、`shared/` 与 `knowledge_base/`，将长篇 Markdown（`record`、`experiment_spec`）直接写入 `.md` 草稿文件并通过 MCP 参数提交轻量结构化元数据，支持通过 `advance_experiment` 在同一节点内跨无实测架构里程碑与多阶段实验持续递进，依据实测证据得出结论，并可按需将独立发现写入 `<session>/knowledge_base/knowledge/`。 | `submit_exploration_item`、`submit_reference_adoption`（启用 `--reference` 时）、`report_no_viable_direction`、`submit_exploration_update`、`submit_next_action`、`query_explorations`、`record_knowledge_entry` |
| `Checker` | 跨工作组按需租借的共享弹性 `checkers` 审核池 | 在 `Checker` 配额上限内按需惰性创建（配置异构模型时优先分配跨模型家族审核员，并在每次评审后重置为干净零上下文对话），将并发到达的方向提案动态聚合成有界批次并排审阅且不拖慢单工作组提案，按需查阅 `explorations/frontier_brief.md`、`query_explorations`、`shared/target_profile.md`、`shared/experiment_runbook.md`、`knowledge_base/` 索引、源码改动与评测脚本；负责审查 `--reference` 节点迁入或基线 `#0` 配置、方向提案与前沿父节点选择、调研或代码提交、本地预检与评测范围合理性、轮次实质进展、分支结束申请，以及是否满足全局 `stop_conditions` 停止条件。 | `submit_direction_check`、`submit_exploration_check`、`submit_progress_check`、`submit_finish_check`、`submit_reference_check`（启用 `--reference` 时）、`query_explorations` |
| `Experimenter` | 共享 `experiments` 常驻实验池 | 当磁盘尚无 `shared/experiment_runbook.md` 时由首个常驻 `Experimenter` 一次性准备好宿主机共享原生环境与编译/数据缓存并编写 `experiment_runbook.md`（已有时直接复用）；常驻 `Experimenter` 从零上下文对话启动并按需查阅手册，从共享 `experiment_resources.units` 池按实验动态租用资源，开跑前预估耗时（`estimated_seconds`），在租用设备上将 `experiment_spec` 转化为具体 `experiment_commands` 并复用热服务与缓存，通过 `set_experiment_capacity` 主动申报并发余量，通过 `confirm_experiment_cleanup` 核验释放宿主机 `cleanup-pending` 锁卡，确认清理后输出 `experiment_report.md` 与 `experiment_report.json`，并可按需将测量发现写入 `<session>/knowledge_base/`。 | `set_experiment_resources`、`set_experiment_capacity`、`track_experiment`、`list_experiments`、`confirm_experiment_cleanup`、`submit_experiment_report`、`query_explorations`、`record_knowledge_entry` |
| `Watchdog` | 独立的 `watchdog` 工作组 | 从零上下文对话按 `watchdog_interval_seconds` 周期（配置有界 `time_budget` 时自动收敛至不超过预算三等分周期以覆盖早期预检审计与收官合流窗口，并在连续实验失败或冷轮转异常时提前）唤醒，作为客观的跨分支独立评审者排查隐藏退化、方向扎堆与流程损耗，通过原生通道向在岗内部队友投递紧急纠偏（`nudges`）或通过 `requested_directions` 直接向探索池排入遗漏的高价值方向与终版合流任务，发布巡查报告，并担任 `<session>/knowledge_base/`（领域 `knowledge/` 与团队 `meta-knowledge/`）的主力沉淀与整编者。 | `submit_watchdog_report`、`query_explorations`、`record_knowledge_entry` |

### 执行流程

```mermaid
flowchart TD
    Start["Coordinator 发布 TaskRevision (submit_task)"] --> Seed["workgroup-1 迁入 --reference 前沿或提炼 target_profile.md 并登记基线 #0"]
    Seed --> BaseCheck{"Checker 静态审查 #0 配置"}
    BaseCheck -->|"退回修改"| Seed
    BaseCheck -->|"通过"| OpenPool["并行开启零上下文 workgroup-2..K"]
    OpenPool --> Propose["Explorer 写入 record .md 草稿并提出探索方向"]
    OpenPool -->|"含基线实验需求"| BaseExp["基线 #0 置顶加入 Experimenter 队列"]
    BaseExp --> BaseConclude{"workgroup-1 与 Checker 结项基线 #0"}
    BaseConclude -->|"节点内修正运行配置 (retry / advance)"| Seed
    BaseConclude -->|"基线定稿"| Settle["#0 标记 mature、通知同伴，workgroup-1 继续探索"]
    Settle --> Propose
    Propose --> DirCheck{"Checker 审查方向提案"}
    DirCheck -->|"驳回（仍有剩余尝试次数）"| Propose
    DirCheck -->|"通过"| Implement["Explorer 完成实现并写入 record/spec .md 草稿"]
    Implement --> ImplCheck{"Checker 审查实现与防死循环收敛"}
    ImplCheck -->|"退回修改"| Implement
    ImplCheck -->|"通过（无需实验）或终止循环 (conclude_item)"| Conclude["Explorer 分析结果并提交下一步动作"]
    ImplCheck -->|"通过（含 experiment_spec）"| ExpQueue["Experimenter 预估耗时、构造命令并执行"]
    ExpQueue --> ExpReport["Experimenter 写入 experiment_report.md + experiment_report.json 并确认清理"]
    ExpReport --> Pool["ExplorationPool 更新 SQLite、progress.md 与 record.md"]
    Pool --> Report["DefaultWorkflow 刷新 report.md 与 report_assets/"]
    Pool --> Conclude
    Conclude --> NextStep{"Explorer 分析并自检"}
    NextStep -->|"节点内继续循环 (retry / advance_experiment)"| Implement
    NextStep -->|"Checker 驳回过早结项"| Conclude
    NextStep -->|"自检后退役诊断节点"| Propose
    NextStep -->|"准予结项，进入下一节点"| Propose
    NextStep -->|"分支结束"| Done["释放工作组槽位或补充新分支"]
    Start --> Watchdog["Watchdog 定期按需查阅对话记录、共享文档与探索池"]
```

Explorer 使用后端中适用的技能自检方向提案、实现和结论。位于独立候选工作树内且通过宿主预检的单父节点、单资源单元短时快筛探针（`evaluation_mode="screen"`）可直接派发至 `ExperimentSubflow`；如果诊断节点没有实质性新发现，也没有需要继续修复的问题，Explorer 可以显式申请常规退役。工作组开启新一轮且节点符合条件时，工作流会在 `record.md` 记录 Explorer 自检，将节点标为退役，并计为一轮无新增进展。基线与参考节点迁入、方向提案、多单元或完整评测、前序审查退回后的重做、正式实测、成果发布、多父节点合并、分支结束和全任务停止决策仍由 Checker 独立复核。可能因连续无进展而触发换方向的结项也需要独立复核。

内置工作流按四个协同阶段运行：

1. 任务发布与动态修订：`CoordinatorAgent` 在 `global` 工作组启动。一旦 `submit_task` 发布首个 `TaskRevision`（`runtime/task/revision_1.json`）并在 `AgentScheduler` 中写入角色配额，工作流立即并发启动探索、实验、Watchdog 巡查与报告生成子流程。后续修订若改动了任务需求或约束，会通过 `mode="steer"` 实时引导正在运行的成员；若仅调整配额、资源池或时间预算，则写入成员收件箱供下一轮读取，避免中断在途实验。
2. 共享调研沉淀、零上下文启动与解耦并行探索：`ExplorationSubflow` 先启动 `workgroup-1`（`Explorer-1`），同时由共享 `CheckerPool` 在 `checkers` 工作组内按需创建 `Checker` 审核员。当挂载了兼容的 `--reference` 会话时，`workgroup-1` 直接迁入 `#0` 与精选 `mature` 前沿节点并同步拷贝可复用的 `shared/` 文档（`target_profile.md`、`experiment_runbook.md`、`profiles/`、`benchmarks/`），免去重复冷调研；冷启动时则由 `Explorer-1` 一次性提炼写入 `shared/target_profile.md`，在 `<session>/workspaces/` 下准备未修改的基线工作树（新拉取仓库时优先缓存至 `<cache-dir>/repos/` 并创建 `git worktree`），并注册基线 `#0` 交由 `Checker` 静态审查。静态审查一通过（或 `--reference` 迁入完成），`ExplorationSubflow` 立即将 `#0` 置顶送入 `ExperimentSubflow`（需实测时），并以干净的零上下文对话按 `Explorer` 配额开启并行工作组 `workgroup-2..K`，让所有 `Explorer` 与池化 `Checker` 按需查阅 `explorations/frontier_brief.md`（含多跳谱系拓扑图、全量成熟节点 Pareto 索引，以及仅作信息参考而不强制合并的「合流参考」段落，列出尚未合流的 `mature` 叶节点与已有合流尝试结论）、`query_explorations`、`shared/target_profile.md`、`shared/experiment_runbook.md`、`report.md` 与 `knowledge_base/*/index.md`，不再跨轮次拖带庞大的分叉历史前缀。多个探索工作组并发提交方向提案时，`CheckerPool` 会将其动态聚合成有界批次并排批阅（单工作组独立提交时零等待直发），由同一名 `Checker` 一次性加载共享上下文、横向校准方案上限并在重复机制中择优放行。`Explorer` 将长篇 Markdown（`record`、`experiment_spec` 及结项诊断）直接写入 `.md` 草稿文件，仅通过 MCP 参数传递简短元数据，彻底消除 JSON 字符串转义返工与多余输出 Token。候选提案将 `code_workspace_path` 设为 `null` 时会自动分配与 `<session>/explorations/<id>-<name>` 同名的 `<session>/workspaces/<id>-<name>`，并在方向获批进入实现前由宿主按主父节点自动供给隔离工作树（Git 仓库采用带共享仓库锁的分离式 `git worktree` 加未提交文件覆盖层，普通目录采用 Copy-on-Write 克隆）。每当探索工作组进入实验等待期时，其窗格进入 `SLEEPING` 而不占用任何 `Checker` 槽位；实验完成后由原 `Explorer` 承接 `conclude_item` 分析，仅在需要独立复核时按需租借 `Checker`。待 `#0` 实验结束后，`workgroup-1` 结项 `#0`（实验需求遗漏可通过 `retry_experiment` 原地重测；定稿后标记 `mature`、通知在途同伴并转入后续探索轮次）。
3. 需求与执行解耦、灵活耗时预估与多槽位协同实验：`Explorer` 只提交实验需求与评测范围（`experiment_spec`、`required_units` 与可选 `evaluation_mode: "screen" | "full"`），由真正持有设备租约的 `Experimenter` 在开跑前预估耗时（`estimated_seconds`）、全权构造具体执行命令 `experiment_commands`、优先采用宿主机原生虚拟环境与持久化缓存并复用已加载服务进程。当磁盘尚无 `shared/experiment_runbook.md` 时，首个常驻 `Experimenter` 一次性审计环境并写入手册；全体常驻 `Experimenter` 均从零上下文对话启动并按需查阅该手册。遇到耗时较长的评测请求时，`Experimenter` 自主判断最优执行方式：先消除非计时冷开销，对尚未验证的大改动可先快速跑小切片排雷（记为 `status: "reference"`），对确实需要完整对比的评测（如基线 `#0`、阶段晋升或多分支合并）则直接后台执行并记录 `status: "valid"`，不设刚性秒数上限拦截。实验完成后，长篇分析直接写入 `experiment_report.md`，结构化指标写入 `experiment_report.json`。单个探索节点既可通过 `advance_experiment` 跨无实测架构重构里程碑与多轮探索性实验（`reference`，归档为 `experiment_report.stage-<k>-<seconds>s.{md,json}`）原地持续演进直至完整评测，也可将验证完备的工作树（含快速筛查胜出方案或指标持平但架构干净的底座重构）发布为 `mature`（`publish: true`、`adopted_conditions: []`）供后续分支承接或多路合并，而 `adopted_conditions` 与全任务 `stop_conditions` 始终以 `valid` 实测结果为准。`<session>/workspaces/` 下不再被引用的 `retired` 工作树会自动在探索条目目录归档 `workspace.patch`、清理 Git worktree 登记并回收磁盘空间。`experiment_resources.units` 保存在全队共享空闲池中并按实验动态租用：当空闲资源单元多于空闲 `Experimenter` 时支持单轮批量派发多个独立实验以打满资源池，结合 `required_units` 与队友实时占位视图（`peer_active_runs`）完成多卡（如 2、3、4 卡）任务的防饿死聚拢与物理同机协同，支持 `set_experiment_resources` 直接扩缩租约，并在 `submit_experiment_report` 确认 `resources_released: true` 后自动归还。常驻 `Experimenter` 在置顶执行 `#0` 与中断续跑后，按防饿死上限（`MAX_FAST_LANE_BYPASSES`）、物理设备级瞬态温热谱系亲和度（`unit_warm_states`，趁空闲物理单元上的热服务或缓存尚未被覆盖时优先就地复用）、排队提示（`priority` 与 `evaluation_mode: "screen" | "full"`）以及结构杠杆（多父节点合并、节点内阶段晋升与聚拢中的多单元任务）确定性排序并亲和派发；后台运行任务通过 `track_experiment`（`state="running"`，记录 `experiment_commands`、`estimated_seconds` 与本地包装进程 `pid`）立即脱离回合，由运行时在本地 `pid` 退出后 2 秒内精准唤醒，同时基于整棵子进程树 CPU 与 `artifacts/` 活跃度采样及预估耗时上界提供 `stalled_process_tree`（带指数退避）和 `overran_estimate` 提前唤醒排查（配合四后端原地回合收尾以及排空波次 `90k` / `pid` 托管流水线 `180k` 双边界上下文轮转），既避免挂死进程长期空占设备，又使精简的常驻 `Experimenter` 池一旦看到共享池仍有独立空闲单元即可立即承接下一项排队实验；已租占的单元默认绝不被动塞单，仅在调用 `set_experiment_capacity(accept_additional=True, ...)` 时才在已租单元上复用并发，而宿主机内存或 CPU 饱和时则通过显式 `pause_member=True` 暂缓派单。各角色回合接收事实性的 O(1) 会话资源与单节点消耗遥测（`pace_telemetry` 与 `node_spend`）以消除流程浪费而不引入诱导停工的倒计时信号，由 `Watchdog` 独立结合 `budget_status` 监督预算节奏与多路收敛时机。
4. 谱系存储、跨节点证据复用、知识沉淀、实时报告与巡查监督：`ExplorationPool`、`KnowledgeBase` 与 `WatchdogReports` 的每次更新都会刷新 `<session>/report.md` 与 `report_assets/` 下的进度图表（并在成员回合启动前自动确保总览已同步，使人类与各角色 Agent 共享同一份包含全部节点、父节点谱系、状态、实验结论、最新巡查报告链接与多工况横向对比的总览文件，按需直接点进 `<session>/explorations/<id>-<name>/` 复用已有的 `record.md`、`experiment_report.md`、`experiment_report.json` 与 `artifacts/` 产物而无需重复上机测量）。`KnowledgeBase` 将工作流内置只读基线（`forersi/rsi_workflows/default/knowledge_base/`）与同构的会话可写目录 `<session>/knowledge_base/` 配对，分为 `knowledge/`（已实证的领域机理、定量规律与查明根因的证伪结论）和 `meta-knowledge/`（跨分支研究、评测保真与协作经验）——两类条目均由客观旁观全局的 `WatchdogAgent` 担任主力整编者，同时允许 `Explorer` 与 `Experimenter` 按需补充独立条目。任意已索引的 `<kind>/<category>/<slug>.md` 条目均可附带同名 `<kind>/<category>/<slug>/` 配套目录，存放不限语言和后缀的可复用脚本、算子源码、微基准、补丁或多文件工具，在 `--reference` 知识迁入时自动同步拷贝，并支持在 `Work progress` 的「任务知识库」标签页内直接展开浏览。两类条目统一遵循独立打包的五段式自然语言 Markdown 模板（位于 `forersi/workflow_runtimes/templates/knowledge_base/`，通过 `knowledge_template_path` 暴露路径并由 `validate_knowledge_tree` 做整树校验；`knowledge`：`动机` -> `原理与分析` -> `方法` -> `效果与边界` -> `参考`；`meta-knowledge`：`动机` -> `原理与判断` -> `具体做法` -> `边界与例外` -> `实例与参考`），既让同一会话内的并行工作组实时共享已验证结论与配套代码，也方便人类审阅者或外循环 RSI 将高质量会话条目直接晋升入内置基线层。

## 内置 Inference 推理工作流

`InferenceWorkflow`（`workflow_name = "inference"`，通过 `--workflow inference` 启动）继承自 `DefaultWorkflow`，围绕“一个模型 × 一个芯片 × 一个特定集群负载状态，交付一套极致定制化推理代码”的核心理念构建：不再停留在黑盒服务参数扫描，而是锁定目标模型的精确张量形状、实机芯片与互连拓扑以及具体集群并发负载状态，剥离通用推理框架热路径上的动态分发、兼容分支与冗余拷贝开销，将算子融合、图捕获、KV/循环状态池、调度与集合通信持续合并收敛为一套完整可交付的定制推理代码与启动配置。

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput_zh.md
```

`InferenceWorkflow` 完整复用 `DefaultWorkflow` 的五角色调度、动态 GPU 租约、`ExplorationPool` 谱系与 `Work progress` 报告能力，并在此之上叠加推理专用提示词、会话级画像文件与按需检索的推理知识库：

- 三维目标锁定（模型 × 芯片 × 集群与负载状态）与消息空间：当尚未从兼容的 `--reference` 会话直接复用时，`workgroup-1` 的 `Explorer` 解析模型 `config.json` 与引擎热路径写入 `shared/target_profile.md`（各层精确张量形状、显存占用、硬件规格、通用框架开销、物理算力与带宽上限及待剖析的稳态阶段占比问题），首个常驻 `Experimenter` 采集实机芯片型号、`nvidia-smi topo -m` NVLink/PCIe 互连拓扑、NUMA 亲和性及热权重/热服务耗时基准写入 `shared/experiment_runbook.md`；零上下文启动的 `Explorer`、`Checker`、`Experimenter` 与 `Watchdog` 按需查阅上述共享文档，并可在消息空间沉淀稳态性能拆解（`shared/profiles/`）或可复用微基准脚本（`shared/benchmarks/`），全部可在 `Work progress` 的「消息空间」标签页直接展开查阅。
- 内置推理知识库（`forersi/rsi_workflows/inference/knowledge_base/`）：`InferenceWorkflow` 在 `KnowledgeBase` 中将涵盖 18 个技术门类的推理 `knowledge/`（注意力与循环状态、MoE 执行、投机解码、量化、多模态生成、多模型与 LoRA、算子设计与融合、编译与图运行时、并行与集合通信、异构硬件、引擎调度、KV 缓存、路由与准入、分离式推理、弹性扩缩容与放置、模型加载与存储、宿主机流式输出、测量剖析与仿真）以及推理专用 `meta-knowledge/`（三维协同定制、跨层架构所有权、推理生态与剖析器检索地图、稳态归因/热服务复用/防作弊规范）叠加在 `default/knowledge_base/` 之上，支持成员按需通过 `index.md` 检索并在运行期通过 `record_knowledge_entry` 持续向 `<session>/knowledge_base/` 沉淀新发现。
- 热态快速评测与防作弊核验：`Experimenter` 在 `<cache-dir>/workflows/inference/`（或远端 GPU 宿主机共享目录）持久化复用 `HF_HOME`、`TRITON_CACHE_DIR`、`TORCHINDUCTOR_CACHE_DIR` 与 `FLASHINFER_WORKSPACE_BASE`，对算子与数值改动先用 5–20 秒单卡独立脚本验证加速比与精度一致性（记为 `status: "reference"`）再拉起完整模型服务，跨并发等级复用同一热服务并通过 `/flush_cache` 重置缓存，严格核对零错误请求、输出 Token 长度一致性与任务精度，并持续将正交 `mature` 分支合并收敛为一套统一的定制化推理代码库。

## 内置 Meta 工作流（二层工作流演进）

`MetaDefaultWorkflow`（`workflow_name = "meta_default"`）与 `MetaInferenceWorkflow`（`workflow_name = "meta_inference"`，以及通过 `build_meta_workflow_class` 动态包装的 `meta_<plugin>` 与 `meta:<target>`）在 `DefaultWorkflow` 与 `InferenceWorkflow` 之上实现了二层在线工作流共演化：

```bash
forersi --session sglang-meta \
  --workflow meta_inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference-optimization/sglang-throughput_zh.md
```

- 正交职责边界与高样本效率共演化（`MetaEvolutionSubflow`）：内层 `Watchdog` 负责监督当前工作流契约下的运行质量（向队友投递纠偏提醒、排入探索方向与沉淀会话经验库），而外层 `meta` 工作组内的 `MetaArchitect` 与 `MetaChecker` 将内层工作流自身作为优化对象，将工作流改版严格控制在最多 3 次信息驱动演进以内（未继承历史演进包的 `meta_default` 或仅挂载一层 `--reference` 的会话并发生成初始版 `v1`——若参考会话已含结项轨迹则直接进入全并发观察阶段——而自带领域基线的 `meta_inference` 及已继承历史 `meta_workflow` 的会话跳过零证据冷启动改版，待新轨迹沉淀后完成探测跃迁与后续 `co_evolve` 精调或提前判定 `converged=True`），实时持久化 `active_stage` 并在轮次间隙将 `meta` 工作组静默挂起。
- 结构化轨迹取证（`build_trajectory_digest` 与 `inspect_session_trajectories`）：`MetaArchitect` 与 `MetaChecker` 先读取精简头条指标与 `<session>/meta_workflow/latest_digest.json`——角色/成员 Token 与美元开销、剩余预算状态、`compute_occupancy_ratio` 算力占用比、`multi_stage_screened_items` 快筛比例、高消耗或高频重试节点（`high_cost_or_retry_items`）、Checker 驳回原因、退役/失败节点、`runtime/workflow.log` 工具拒单、步骤重试与演进钩子异常，以及 `--reference` 历史轨迹摘要——再按需通过 `mode="transcript"` 检索特定成员或子代理对话片段。
- 工作架构、机制、Harness 热挂载与跨会话谱系继承（`MetaWorkflowStore`）：演进生成的 `workflow.py`（及同目录辅助 `.py` 模块）、`prompts/` 覆盖模板与 `knowledge_base/` 条目（含配套脚本目录）须经 `MetaChecker` 显式审批并通过签名、后端凭据/计价与模板路径校验，从只读快照 `revisions/v0..v3/` 实时热挂载至运行中的内层团队并具备故障隔离回退机制，覆盖三大维度：
  - 工作架构：`effective_team_roles`（跨 `Explorer`、`Checker`、`Experimenter`、`Watchdog` 动态调整角色配额、异构评审/派发组合与 `quota=0` 递补槽位，在轮次边界平滑轮转而不中断在跑实验）与 `explorer_quota_cap`。
  - 工作机制：覆盖全阶段并支持 `super()` 继承的确定性准入策略钩子（`validate_direction_submission`、`validate_exploration_submission`、`validate_experiment_report`、`validate_conclusion_submission`、`can_fast_track_screen`）、自定义工作流级角色 MCP 工具（`extra_role_tools`）、Watchdog 巡查周期（`effective_watchdog_interval_seconds`）、`evolved_prompt_context` / `extra_prompt_context`、`.j2` 模板覆盖层与 `knowledge_base/`。
  - Harness 与轮次控制：按角色槽位配置原生 CLI 后端（`pi`、`codex`、`claude`、`agy`）、`model`、`effort`、`max_subagents` 子代理并发上限，以及轮次边界上下文轮转阈值（`role_conversation_reset_tokens`）。
  演进后的工作流包既可通过 `--workflow <session>/meta_workflow` 作为标准一层工作流独立运行，也可通过 `--workflow meta:<session>/meta_workflow`（自包含拷贝至新会话 `revisions/v0/`）在新任务上继续二层演进，并在 `meta_*` 会话传入 `--reference <历史meta会话>` 时于启动瞬间自动继承挂载；已安装的 ForeRSI `base` 源码全程只读不改，针对底座运行时的改进建议通过 `propose_base_patch` 写入 `<session>/meta_workflow/base_patches/` 供人类审阅。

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

## 复用谱系存储与 DefaultWorkflow

自定义工作流可以按需复用内置的数据存储、报告生成与默认工作流实现：

- 扩展 `DefaultWorkflow`：从 `forersi` 导入并继承 `DefaultWorkflow`，即可保留完整的五角色 RSI 闭环，同时替换 `agent_roles`、重写 `effective_team_roles`、`extra_role_tools`、`role_conversation_reset_tokens`、`effective_watchdog_interval_seconds`、通过 `prompts_dirs`（支持 `{% extends "default/<role>/<step>.j2" %}` 仅重写领域差异 `{% block %}`）、`knowledge_base_dirs`、`extra_prompt_context()` 叠加领域提示词与内置知识基线（如 `InferenceWorkflow`）、重写确定性准入与快筛策略钩子（`validate_direction_submission`、`validate_exploration_submission`、`validate_experiment_report`、`validate_conclusion_submission`、`can_fast_track_screen`），或重写 `run_workflow` 与 `close_workflow` 钩子。
- 在自定义 `BaseWorkflow` 中接入 `Work progress` 与 `report.md`：可从 `forersi.workflow_runtimes` 导入 `ExplorationPool`、`ExplorationItem`、`Task`、`ExperimentReport`、`WatchdogReports`、`KnowledgeBase`、`query_explorations` 与 `record_knowledge_entry`，并从 `forersi.reporting.task_report` 导入 `write_task_report`。由于内置 `Work progress` 界面直接读取 `self.session_directory` 下的 `explorations/lineage.sqlite3`、`runtime/task/stop.json`、`watchdog/published.json` 与 `knowledge_base/`，任何向 `ExplorationPool`、`WatchdogReports` 或 `KnowledgeBase` 写入记录的自定义工作流，在重新执行 `forersi --session <name>` 时都能直接使用交互式谱系图、指标对比、巡查报告与内联知识库浏览视图。
