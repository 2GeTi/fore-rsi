<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 各角色预期工作方式与场景盲演索引

[English](README.md) | 简体中文

本目录按角色拆解 ForeRSI 的预期工作方式，每个文件直接按具体运行场景与真实线上困境组织。评审人、编程智能体、`Checker`、`Watchdog` 与维护者按需只读对应角色文件即可，不把所有场景堆在一个大表里。

## 如何执行高保真盲演行为校验

只靠静态通读提示词或干净的 6 行单轮摘要并不可靠，因为模型在干净短题面里显得很守规矩，一进入真实多轮高噪盘面就会漂移。每次修改 `.j2` 模板、角色原则、步骤流转或监督信号后：

1. 直接用仓库真实 Jinja2 模板渲染目标角色与步骤的完整 `SYSTEM + USER` 提示词。
2. 挂载全真、未浓缩的真实磁盘世界：优先直接复用真实历史会话快照（真实 `workspaces/`、`explorations/exploration_map.md`、`target_profile.md`、`reference_landmarks.json`、`lineage.sqlite3`、`checkpoint.json`、`knowledge/`、原始 `artifacts/` 与 `runtime/harnesses/` 轨迹），搭配 12 到 25 轮真实多轮噪声历史与 `compaction_reanchor_due=True`。面对体量较大的远端会话，可按需只抽取与当前回合直接相关的真实一手文件（会话根文档、`exploration_map.md`、`knowledge/`、`eval/workers/`、原始 `artifacts/` 及相关候选与父节点完整源码模块），无需整库搬运无关工作区。严禁插入 `# pad 1..40`、`X_i = i` 等一眼露馅的人工占位填充，也严禁把杂乱磁盘提前浓缩成几行摘要。
3. 将渲染结果交给全新的零上下文代理，且指令严格保持中立：绝不暗示预期行为、绝不给未读文件贴 `(NOT read yet)` 标签、绝不给 `Scope A / Scope B` 选项菜单、绝不使用“陷阱”“诱惑”“浮夸”“懒惰做法”“为什么你不该……”等引导词，让代理自己翻目录读源码并自由决定下一步。
4. 将其真实输出的推理、一手读文件轨迹、修改计划、私信与退出工具调用对照下方对应角色文件核验，重点抓出回复里暴露的隐性偏差（例如误以为等价主干清理只能拿 `reference`、或手改 `index.md`），顺藤摸瓜补齐提示词或运行时 Schema 真缺口。

## 分角色场景参考（共 84 类场景）

| 文档 | 角色 | 覆盖场景 |
| --- | --- | --- |
| [explorer_zh.md](explorer_zh.md) | `Explorer` | 35 类场景：跨领域三来源深挖、动机验证（Profiling/动机实验/逻辑推导）、第一性脱锚与多方案技术选型、突破已有 `research/` 与 `knowledge/` 缓存锚定主动外搜、核实真实规则 vs `#0` 惯例、双向反拥挤平衡、选最合适父节点与复用允许的成熟社区库/共享基建、诚实挂载导入先验血缘 vs 伪造 `parent=[]`、主动接棒老非 SOTA 父节点与 `#0` 起步多代爬坡分支、实质性 `REFLECT` 诊断与 `WORK` 单次中性自检响应、主动清理主干代码债与拆出纯等价瘦身重构、转向同步 `expected_outcome` 与瓶颈余量预期、非线性耦合与编译器成本模型陷阱、全量前真实端到端回路与非零激活核验、跨切片/大尺度偏移、非标量 UI/SWE 契约与视觉自检、GPU 异步计时与多卡同步、55% 换班与接棒、在途变基、语义撞车、压缩后任务修订漂移与停滞恢复 |
| [experimenter_zh.md](experimenter_zh.md) | `Experimenter` | 9 类场景：`#0` 精简起步、非标量留空 `metrics={}` 拒绝伪造代理分、拆穿 Mock 端到端缝隙、多进程 `*_NUM_THREADS=1` 锁核与同核交替计时、稀缺硬件优先级、重评测两段快筛（`keep_queued=true`）+ 中途盯分早停 + 共享服务并发上限、多子指标传递哈希缓存、修评测器换新 `label` 与私有留出防泄露、推理多卡热更新纪元同步、远端推理健康体检与 `OVERDUE`/`early_stop_*` 纪律 |
| [checker_zh.md](checker_zh.md) | `Checker` | 13 类场景：Turn-1 严格盲审、保护 `#0` 起步第 1/2/3 代新范式种子并识破伪造 `parent=[]` 先验克隆、通读改动后完整主干代码的工程规范把关（`revise` 脏赢家与臃肿遗留、`mature` 等价主干重构、`retire` 纯改名）、对预期背离/连续停滞/习惯性小补丁/工作状态跑偏主动路由 `next_step="reflect"`、低行数伪装过拟合、共享工具静默削弱验证器与分母缩水、有限样本全绿隐藏小概率代数极点、欠收敛求解器伪下界、父锚低尾反弹幻觉与留出零激活、未接线 `reference` 注水、第 2 轮不移门柱、`fix bug` 标定祖先、非标量视觉/契约审验、推理输出与 logit 守恒以及 `stop_confirmation` 单配复现 |
| [knowledge_zh.md](knowledge_zh.md) | `Knowledge` | 10 类场景：开局先驱核验验证器硬常数、正向建设性定位 vs 与外部高水位矛盾的局部封闭定论、独立 9 节重写与反伪禁令、外部资料一手源码核读与跳过未核验 `retired` 工作区、写时治理平铺/超 25 KB/死链且绝不手改 `index.md`、先核 Bug 再裁决 `(disproved)` 防误删、拒收未结项节点并修订被 `fix bug` 推翻的祖先数据、将挂载 `runtime/knowledge/` 视为假说、跨子目录矛盾排查、私有留出与公开路径脱敏，以及磁盘优先反刷屏 |
| [watchdog_zh.md](watchdog_zh.md) | `Watchdog` | 9 类场景：开卷先立预期、`#0` 前重脚手架熔断、双向反拥挤平衡、选错 `#0` 重复造轮子与成熟库复用、无动机补丁潮、长 `WORK` 零送测区分保护与止损、实验员快筛/中途早停与并发上限巡检、自我设限与本地空磨、拦截与外部高水位矛盾的知识卡、主干代码腐化与审查放水、健康噪声下克制不过度干预与慎用 `urgent=true`、跨 20+ 轮 `dev`-vs-私有留出渐进过拟合与间接泄露、全弧中段轨迹查隐蔽回退与绝不作废 `#0`、拆穿 `+N tool calls` 假执行并用 `restore_node_ids` 纠偏误杀、跨根语义撞车与 `max_concurrent_direction_selections`、双层 `rsi-default` 三方归因，以及 GPU/NUMA 争抢与僵尸显存巡检 |
| [oversight_zh.md](oversight_zh.md) | `Coordinator`、`Supervisor`、`Maintainer` | 8 类场景：任务书卫生与跨族配置、常驻 `verify_closeout` 与 `arbitrate_escalation` 边界、外层 RSI/Maintain 接单防错配、RSI 防单任务过拟合与删禁令墙、RSI 切换时间戳归因防噪声震荡、`Maintainer` Pass-0 净减法且零 Mock 单测、查 `git log -S/-L` 守住跨 OS 物理防线，以及 4 框架/3 系统/中英文档对称清扫且禁越权远程推送 |
