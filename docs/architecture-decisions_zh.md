<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 架构决策与历史修改原因

[English](architecture-decisions.md) | 简体中文

本文件记录 ForeRSI 各项关键设计为什么这样定型，以及它们分别解决过什么真实故障。修改或删除已有机制前，请结合 `git log -S/-L` 阅读对应条目，避免重复踩进已经解决过的旧坑。

## 任务层：任务执行与调度

- 实验前排序权归 `Experimenter`，不归 `Explorer`（`#160`）：早期 Explorer 经常夸大自身预期涨幅来插队。队列排序必须以 `Experimenter` 独立给出的 `assessed_gain_pct` 与误差校准记录为准，绝不能让作者自报数字主导调度或锚定评估。
- 兼顾第一波启动速度与防硬件踩踏（`#169`）：早期让 `explorer-2..N` 干等 30 分钟的 `#0` 全量跑完导致开局极慢；但如果不等 `shared/experiment_runbook.md` 与主机资源锁验证就放行全员，又会引发抢 GPU 和 NFS 卡死。因此第一波只等 `target_profile.md` 和 `experiment_runbook.md`（几分钟，不等 `#0` 全量跑完）。
- 不限流 Explorer 队列，且耗额度开关默认关闭（`#174`、`#178`、`#181`）：硬限流 Explorer 会让长任务构思断档，而默认自动扩槽或自动续跑会悄悄消耗用户额度。保持 Explorer 不限流，并保持 `--elastic-slots` 与 `--auto-resume-on-quota-reset` 默认为 `False`。
- 交付工作区指纹一致与多父血统核验（`#184`、`#188`）：历史上出现过测完再改代码或漏报合流父节点的问题。`Checker` 与 `ExplorationPool` 强制校验测量树与交付工作区指纹一致，并同时记录 `provisioned_from_parent_id` 与声明父节点。
- 终局盲审彻底去小抄，附着式 sidecar 暂停不写终态（`#198` 后续）：把作者结论或上游夸奖摘要塞给盲审 `Checker` 会让通过率膨胀成走过场；把暂停的附着式 sidecar 记为 `COMPLETED` 会导致 `forersi resume` 反复分裂出 `sidecar-checker-2/-3`。终局盲审必须剥离作者说服文案，暂停时记为 `STOPPED` 保证原地复用。
- 压缩单节点串联轮次且不降盲审门槛（`#202` 后续）：真实运行日志显示单个晋级节点常耗 6 到 7 个串行模型回合：`select_direction` 登记后未立即可写工作区被迫额外准备、快实验（约 2 到 3 分钟内）仍默认后台启动再等二次唤醒写报告、`#0` 已有测量数据却在过盲审前一直卡住 `#1` 结项，且冷启动隔离 `Verifier` 与冷启动独审 `Checker` 在同一配额池上重复重读全部代码和日志两遍。现改为 `submit_exploration_item` 立即克隆就绪工作区让紧随其后的 `exploration` 回合直接开写、短实验不阻塞空闲设备时当轮前台跑完直交 `submit_experiment_report`、`#0` 出数后立即放行 `#1` 并行结项（仅在 `#1+` 晋级 `mature` 前等待 `#0` 过审，若 `#0` 重测则自动退回重核），并将隔离工作区直接交给单步跨模型家族盲审 `Checker`。
- `--reference` 平台期与半成品只读快照导入、主父节点松绑及登记与实现拆回合：此前将 `--reference` 导入与主父节点（`parent_exploration_ids[0]`）硬限制在 `mature` 或指标领先节点上，导致有可还原代码/补丁的平台期与踏脚石 `retired` 分支、无标量榜单任务以及前序中断的待测/半成品代码无法跨会话接力。后续双路径 `select_direction` 允许登记后直接结束或同轮提交 `submit_exploration_update`，由于 `is_step_complete` 仍要求 `turn_submitted_update_id` 已提交，压住了 `notify_step_completed()`（`base_agent.py:1775`）提前收尾，而 `tool_submission_status` 又按 `calls.has_expected_tool_calls() or ...`（`base_agent.py:1727-1730`）放行结束；叠加提示词与工具描述的双路径引导，诱发 Explorer 在 `select_direction` 内跑出超过 70 分钟的无存档长回合。现改为允许将有代码目录、Git 快照或 `workspace.patch` 的非 `mature` 平台期、踏脚石与中断待测/半成品分支作为不可原地修改的 `status="retired"` 只读快照迁入，放开任意可还原代码的 `retired` 节点作为主父节点或次父节点（同时保留在途前瞻子树对 `settled_trunk_ids` 的校验），将 `select_direction` 收口为纯登记回合（调用 `submit_exploration_item` 立即建好工作区并结束该回合，或调用 `report_no_viable_direction`），切换主父节点、实现与 `continue_exploring=true` 分段存档统一在干净的 `exploration` 回合执行，外层 `rsi-default` 透出 `settled_on_active_workflow` 并在中间事件提前唤醒或内层评测正常在途时不误计停滞观察。

## 监督机制、会话可迁移性与公共运行时

- 持续自包含的防崩会话目录，拒绝 `export`/`import` 额外命令（`#198`）：额外归档子命令增加上手负担并导致状态漂移。会话目录在磁盘上天然自包含、可任意搬移，借助 `.host-location.json` 兼容 `--ssh` 与搬移后路径恢复，并保留 Windows 盘符语义。
- 面向多天无人值守，禁止拍脑袋上限（`#198`）：固定轮数、重试上限或日历天数截断（如 `8 天`）会误杀正常的深度推导。只能由显式预算、停止条件、人工操作或一手物理反证来终止。
- Watchdog 隔离暂存提交与 Watchdog / 工作流层清晰分工：早期直接改写运行中目标目录再做事后回滚，引发了数千行归因与锁文件复杂度，且在队友并发写入时频繁出错。现在通用子工作流 Watchdog（既可内嵌挂载也可通过 `--reference` 独立运行）仅在 `<sidecar>/runtime/workflow/staging/review-<N>/{shared,knowledge_base}/` 隔离暂存区编辑，经盲审 `Checker` 确认后带 SHA-256 并发冲突检测原子提交；一旦驳回或中断，现场目录分毫未动。Watchdog 专注单场会话内的队友提醒、当场 `shared/` 与探索池状态纠偏以及唯一写入 `<session>/knowledge_base/`（不改工作流源码），工作流层 `rsi-default` 独占可跨任务复用的工作流代码与 `.workflow-switch`，两者互补共存且无锁冲突，`SessionMonitor` 仅在 Watchdog 产生已验收干预（`interventions.json`）时唤醒工作流层 `Supervisor` 而不被常规 `observe` 打扰。
- 单步 Watchdog、两步 RSI 监督与仅存增量 `.j2` 字节预算及 `premise_or_bloat` 清盘重置：多步监督表单与预设五维分栏增加了串行回合与重复填表而未能加深一手证据排查，未加过滤的工作流候选目录也容易复制基类文件并撑大 `.j2` 提示词。现将 `sidecar-watchdog` 收口为基于角色轮次、结项与仓库遥测及节点/消耗游标的单步 `submit_watchdog_audit`，将 `rsi-default` 收口为两步监督周期（`submit_evidence_and_dynamics_review` -> 按需写前反问 -> `submit_supervision_turn`）并在热切换前校验 `settled_on_active_workflow >= 1` 样本成熟度、仅存增量文件与锚定 `#0` 的 `.j2` 等字节压缩预算，同时在二、三层盲审 `Checker` 首行注入纯函数客观变更账本并支持不缩减工作组槽位的 `premise_or_bloat` 清盘重置。
- 跨后端按需容灾与三系统兼容（`#169`、`#187`、`#189`）：未显式开启绝不私自探测其他后端；全链路保持 UTF-8、无引号钩子、`CREATE_NO_WINDOW`、Job Objects 以及 Windows `WinError 5/32` 原子替换重试。
- 自然边界确定性新对话交接防上下文退化：多天长跑中单个会话经历多次有损自动压缩后，早期原则权重会被稀释；但在途重置或抢在首次原生自动压缩前重置又会打断跨节点工作记忆并清空提示缓存。`BaseAgent.rotate_conversation_if_needed()` 保留首次原生自动压缩，仅在已结清的工作单元边界满足物理退化条件（`compaction_events >= 2`、`compaction_events >= 1` 叠加回升至 `>= 0.90 * compact_budget`，或自动压缩关闭下未压缩达到 `>= 1.15 * compact_budget`）时切换新对话。轮换时仅写入 `<stem>.pending.json` 待发标记，待新对话首轮真正发送时再按最新落盘状态组装 `<= 3.5 KB` 交接卡，并在首轮正常结算后清理标记，同时计入 `planned_context_rotations`，使 `stateful_role_resets` 仅对异常裸重置报警。
- 进程级目录隔离多账号与一手确定性重置时间（`#226`）：原地覆写全局 `~/.codex/auth.json` 或 `~/.pi/agent/auth.json` 会被并行会话及在途 `codex app-server` 的令牌刷新反向覆盖，复制 Claude 的单次旋转 `.credentials.json` 会导致双端刷新互踢，而拍脑袋的 30 分钟默认冷却常数会让撞上 7 天周限额或余额耗尽的账号每隔半小时反复重连失败。现改为按 `CODEX_HOME`、`CLAUDE_CONFIG_DIR`、`PI_CODING_AGENT_DIR` 维护进程级隔离目录，隔离 `0o600` 凭据并共享非鉴权配置与会话链接，在固定解析路径目录内验证原生登录成功后才写入元数据并切换 `active.json`，同时保持 Antigravity 原生 `agy acp --login` 单实例契约。`AgentScheduler` 与 `quota_recovery` 在四个后端统一只采信报错文本或切换前 `quota_monitor` 查出的一手确定性 `resets_at`，未返回时保持 `None` 而不编造兜底定时器。

## 基础设施层：工程规范与审查

- 首轮规则体量控制与专题文件拆分（`#185`、`#193`）：臃肿的 `AGENTS.md` 会在工具首轮注入时被静默截断尾部规范。保持 `AGENTS.md` 精简（`<= 12,000` 字节，硬上限 `23,500` 字节），详细标准拆到独立专题文件（`docs/code-style.md`、`docs/doc-style.md`、`docs/code-review.md`、`src/forersi/workflows/principles/`），并坚持 Pass 0 第一性原理先行、零污染盲审与默认禁止远端推送 PR（`allow_remote_pr_actions=False`）。
- 长周期 `O(1)` 提示词扩展、工作流层热切换隔离与通用子工作流清洁约束（`#202` 后续）：跨天上百节点的运行暴露了多项隐患，包括 `target_context | tojson` 全量注入导致提示词随节点数线性膨胀、节点未结项时 Watchdog 漏看静默轮次与费用消耗、上下文压缩丢失跨周期未决问题、动态加载模块与归档目录持续累积、子工作流模板报错未触发外层热切换回滚、热切换未拦截结构级类覆盖，以及 `sidecar-knowledge` 盲审仍带入作者摘要。现改为完整上下文落盘到 `runtime/target_context_snapshot.json` 且 Watchdog、RSI Supervisor 与 RSI Checker 提示词仅带 `<= 3 KB` 的 `O(1)` 摘要，`ResumableCycleSession` 在 `cycle_state_card.md`（`<= 2.5 KB`）中保留跨周期 `## Carryover Open Items`，Watchdog 持久化节点与消耗覆盖游标并在静默高消耗时自动唤醒且在结项时与实时父级消耗同步，不持有探索池的子工作流不再生成空 `lineage.sqlite3`，热切换在激活前预编译全部 `.j2` 模板（兼容 `ignore missing`）、拦截结构级类覆盖（`__init__`、`agent_roles`、`extra_subflow_workers`）并在子工作流 `TemplateError` 时自动回滚，`loader.py` 自动回收无引用的动态模块（含使用 `super()` 的子类）并将归档限制为 `#0` 加最近 5 份且序号单调递增，`sidecar-knowledge` 彻底剥离作者说服文案并拦截粗体强调，`scripts/verify_local.py` 在新 worktree 缺少 `.venv` 时自动完成依赖初始化并检查 `terminal/src/app/workflow_panes.rs` 的 SPDX 头。
- 全层级原生交互式 `Coordinator` 终端附着与跨平台图形终端自动切换：此前下辖子会话与 `--ssh` 远端镜像使用 Textual 包装页 `InnerCoordinatorConsole` 与 `.coordinator-prompts.jsonl` 文件队列模拟对话（丢失原生 CLI 斜杠命令、权限确认与实时流式交互），`BaseWorkflow.run_subworkflow` 一律强制 `workspace_id=""` 无头运行，且 `maybe_handoff_to_gpu_terminal` 仅在 macOS `Apple_Terminal` 下触发，`进展曲线` 标签页也会在首个数值指标写入前隐藏导致顶栏跳动。现为 `forersi-terminal` 补齐跨平台直接终端附着（含 Windows 结构化 VT 输入转发与内嵌窗格 `--no-detach-prefix`），由 `ui/tui/coordinator_attach.py` 在外层侧栏聚焦时通过零元字符 Base64 SSH 引导直连子会话或 `--ssh` 远端会话的真实原生 `Coordinator` PTY，失焦时回退为零 PTY 只读记录视图（彻底删除 `InnerCoordinatorConsole` 与 `.coordinator-prompts.jsonl`），一级进程内子工作流共享父级终端工作区的 `forersi.inner.<name>.*` 命名空间（断点恢复时保持交互式 `Coordinator` 窗格，预发布 `TaskSubmission` 时继续跳过空闲 `Coordinator` 进程），`ui/tui/host_terminal.py` 在 macOS（`Ghostty` / `Kitty` / `WezTerm`）、Linux 桌面（`ghostty` / `kitty` / `wezterm`）与 Windows（`wezterm-gui.exe`，兼容未设置 `TERM` 的 Windows 终端）下自动切换到已安装的图形终端，并在 Kitty 图形终端中依据工作流中立的 `supports_progress_charts` 能力元数据让 `进展曲线` 标签页自会话启动起常驻展示。
