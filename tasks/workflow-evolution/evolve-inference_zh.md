# 改进 Inference 推理工作流（工作流迭代层）

[English](evolve-inference.md) | 简体中文

以内置 `inference` 工作流源码目录作为初始版本 `#0`，通过直接查看内层完整原始记录定位流程问题、开跑前顺着完整流程推演核对、`<30s` 加载与钩子检查，以及在线热切换或少量内层实跑验收，交付可直接通过 `forersi --workflow <dir>` 独立运行或在线热切换复用的 `mature` 工作流目录。

## 启动方式

基于已有第一层历史会话（`--reference`）开展工作流演进：

```bash
forersi --session evolve-inference \
  --workflow meta-default \
  --reference sglang-round1 \
  --task tasks/workflow-evolution/evolve-inference_zh.md
```

在线伴随改进（外层挂在正在运行的任务会话 `outputs/<inner-session>/` 旁边跑边改）：在任务或对话中告知内层会话名，由 `Supervisor` 通过 `manage_inner_session` 绑定、通过 `inspect_session_trajectories` 直接查看头几轮实时对话记录、按需在线调整配额或发送提醒（`steer`），把共性的流程问题异步派单给 `Designer` 修改重构（每次修改自动备份旧代码至 `explorations/<id>-<name>/archive/`），再由 `Supervisor` 完成 `review_workflow_candidate` 独立审查并按 `hot_switch`、`resume` 或 `relaunch_with_reference` 部署到内层会话。

## 任务要求

- 起始 `#0` 代码空间：将 `src/forersi/rsi_workflows/inference` 完整原样拷贝至 `<session>/workspaces/0-inference-baseline`（含 `workflow.py`、`__init__.py`、`prompts/` 与 `knowledge_base/`）。所有派生候选目录（`workspaces/<id>-<name>/`）须保持自包含，同时支持 `forersi --workflow <candidate-dir>` 独立启动与 `DefaultWorkflow.activate_workflow_directory`（`runtime/.workflow-switch`）在线热切换。[固定]
- 优化目标：提升内层工作流在单位墙钟时间内的实质指标推进斜率（如 2 小时窗口内相对 `#0`、当前最强节点与硬件 Roofline 上限的净突破幅度）、多 Agent 并发扩展效率（`explorers`、`checkers`、`experimenters`、`watchdogs` 扩并发时消除冷启动空转、并行选向撞车与实验队列饥饿）以及 Token 与 GPU 算力性价比。
- 候选工作流目录内允许修改的范围：
  - `workflow.py` 及同级 `.py` 模块（`effective_team_roles`、`explorer_quota_cap`、`extra_role_tools`、`role_conversation_reset_tokens`、`effective_watchdog_interval_seconds`、`validate_direction_submission`、`validate_exploration_submission`、`validate_experiment_report`、`validate_conclusion_submission`、`extra_prompt_context` 以及轻量预估/诊断工具）。
  - `prompts/` 下的 Jinja2 角色提示词模板（优先通过 `{% extends "default/<role>/<step>.j2" %}` 或 `{% extends "inference/<role>/<step>.j2" %}` 精炼重写，严禁堆叠冗长提示词墙）。
  - `knowledge_base/`（`knowledge/`、`meta-knowledge/` 条目与 `index.md`）。
- 固定红线：
  - 不修改 `src/forersi/` 核心运行时源码，不篡改在跑内层会话的候选代码工作树。[固定]
  - 严禁把单次案例的具体技巧清单、硬编码基准阈值或机械派单公式写死进工作流从而捆死模型创造力；必须从信息视野、低成本前置反馈工具、角色分工配比与高信噪比提示词契约层面做根因收敛。[固定]
  - 默认完整内层实跑极其稀缺（`1–3` 场）：以翻查全量一手轨迹（`inspect_session_trajectories`、候选 `git diff`、实验原始日志与集群实况）与开跑前顺着完整角色周期做前向逻辑推演为主，绝不依赖大样本盲目试错。[固定]

## Agent 团队

1 个强推理模型 `Designer`（`effort = "high"`）与 1 个尽量选用不同厂商模型的 `Supervisor`（`effort = "high"`，统一负责内层运行控制、上线前代码审查与上线后验收），内层事件轮询上限 `watchdog_interval_seconds = 300`。

## 验证步骤

1. 查看原始记录查原因与开跑前流程推演（零 GPU）：直接查看 `--reference` 或在跑 `outputs/` 会话的原始对话记录、工具报错、候选完整代码与 `git diff` 及单步耗时/Token 花费，找出多条分支共性问题背后的工作流设计原因；定稿前顺着 `Coordinator -> Explorer -> Experimenter -> Checker -> Watchdog` 完整流程逐步推演各角色的自然反应、队列衔接与产出消费速度是否匹配。
2. `<30s` 确定性工作流预检（`status: "reference"`）：验证 `load_workflow_class_from_directory(candidate_dir)` 独立加载、在 `StrictUndefined` 下渲染全部角色系统与步骤模板、实测所有重写的 `validate_*` / `effective_*` / `extra_role_tools` 钩子（含 `super()` 调用链与 `activate_workflow_directory` 热挂载及异常回退隔离），并核对常驻提示词字数保持精简整合。
3. 稀缺内层切片实跑或在线热切换验收（`status: "valid"`）：对通过阶段二的高把握候选，向活跃内层会话写入 `outputs/<inner-session>/runtime/.workflow-switch`（确认 `runtime/active_workflow.json` 状态为 `"active"` 并跟踪完整观察窗口内的结项质量），或复用温热 `--cache-dir` 与 `--reference` 基线 `#0` 运行受控内层短窗任务，对比 `#0` 工作流的单位时间前沿推进率、GPU 有效占用率、重复撞车率与 Token/美元开销。
