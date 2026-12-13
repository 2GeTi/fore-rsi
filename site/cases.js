/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
 *
 * Bilingual copy, live multi-agent workbench trajectories, branching DAG layouts,
 * and mechanism schematic definitions for ForeRSI.
 */

window.FORERSI_DATA = {
  install: {
    uv: "uv tool install --python 3.13 forersi",
    pip: "pip install forersi",
    src: "git clone https://github.com/shiweijiezero/fore-rsi.git && cd fore-rsi && uv tool install --python 3.13 -e ."
  },

  quickstart: {
    cpu: {
      en: {
        summary: "No GPU required: run a full 5-role exploration, blind Checker leakage audit, and out-of-fold blending loop in ~10 minutes on a laptop CPU.",
        code: `# 1. Install ForeRSI (bundles the native Rust workspace terminal)
uv tool install --python 3.13 forersi

# 2. Launch the 10-minute laptop CPU quickstart
forersi --session house-prices-cpu \\
  --workflow default \\
  --task tasks/kaggle/house-prices-cpu.md`
      },
      zh: {
        summary: "无需 GPU：在本机 CPU 上用约 10 分钟跑完多分支并行探索、Checker 防泄漏盲审与折外模型融合闭环。",
        code: `# 1. 安装 ForeRSI（内置原生多角色终端工作区）
uv tool install --python 3.13 forersi

# 2. 启动本机 CPU 10 分钟房价预测任务
forersi --session house-prices-cpu \\
  --workflow default \\
  --task tasks/kaggle/house-prices-cpu_zh.md`
      }
    },
    inference: {
      en: {
        summary: "Optimize SGLang / vLLM GPU serving latency and throughput under warm server reuse and strict accuracy parity gates.",
        code: `# Optimize Qwen3.5-35B-A3B TP2 streaming speed & throughput
forersi --session sglang-qwen35-tp2 \\
  --workflow inference \\
  --task tasks/inference/sglang-throughput.md \\
  --agent explorer:claude:claude-opus-4-6:3 \\
  --agent experimenter:codex:gpt-5.4:2`
      },
      zh: {
        summary: "在常驻热服务复用与精度一致性门禁下，持续压榨 SGLang / vLLM 多并发流式交互速度与吞吐。",
        code: `# 优化 Qwen3.5-35B-A3B 双卡 TP2 流式交互速度与吞吐
forersi --session sglang-qwen35-tp2 \\
  --workflow inference \\
  --task tasks/inference/sglang-throughput_zh.md \\
  --agent explorer:claude:claude-opus-4-6:3 \\
  --agent experimenter:codex:gpt-5.4:2`
      }
    },
    rsi: {
      en: {
        summary: "Treat a task workflow directory itself as baseline #0, audit raw inner trajectories, and deliver an upgraded reusable workflow package.",
        code: `# Evolve the built-in inference workflow on real runs
forersi --session evolve-inference \\
  --workflow rsi-default \\
  --task tasks/rsi-default/rsi-inference.md

# Load the verified mature workflow directory directly
forersi --workflow outputs/evolve-inference/workspaces/2-FastProbeContract \\
  --task tasks/inference/sglang-single-a100.md`
      },
      zh: {
        summary: "将任务工作流目录本身作为 #0 代码库，复盘内层真实运行轨迹并产出可直接复用的升级版工作流目录。",
        code: `# 在真实任务上诊断并演进 inference 工作流
forersi --session evolve-inference \\
  --workflow rsi-default \\
  --task tasks/rsi-default/rsi-inference_zh.md

# 直接加载通过盲审的成熟工作流目录
forersi --workflow outputs/evolve-inference/workspaces/2-FastProbeContract \\
  --task tasks/inference/sglang-single-a100_zh.md`
      }
    },
    mix: {
      en: {
        summary: "Assign different local coding agent CLIs (claude, codex, pi, agy) and frontier models per role, and detach or resume sessions anytime.",
        code: `# Mix Claude Code, Codex, and Antigravity across roles
forersi --session custom-team \\
  --workflow default \\
  --agent coordinator:claude:claude-opus-4-6:1 \\
  --agent explorer:agy:gemini-2.5-pro:3 \\
  --agent checker:codex:gpt-5.4:2 \\
  --task my_task.md

# Inspect, detach, or resume background sessions
forersi list
forersi resume --session custom-team`
      },
      zh: {
        summary: "按角色混搭本机不同 Agent CLI（claude、codex、pi、agy）与前沿模型，随时挂起后台运行或无缝恢复现场。",
        code: `# 按角色分配 Claude Code、Codex 与 Antigravity
forersi --session custom-team \\
  --workflow default \\
  --agent coordinator:claude:claude-opus-4-6:1 \\
  --agent explorer:agy:gemini-2.5-pro:3 \\
  --agent checker:codex:gpt-5.4:2 \\
  --task my_task.md

# 查看后台会话列表或恢复工作区
forersi list
forersi resume --session custom-team`
      }
    }
  },

  i18n: {
    en: {
      navWorkbench: "Workbench",
      navEvidence: "Empirical Results",
      navArch: "3-Layer RSI",
      navWorkflows: "Workflows & Roles",
      navQuick: "Quickstart",
      navDocs: "Docs",
      langBtn: "简体中文",
      copy: "Copy",
      copied: "Copied",
      imSource: "source",

      heroKicker: "PARALLEL EXPLORATION · WARM BENCHMARKS · WORKFLOW EVOLUTION",
      heroTitle: "Recursive self-improvement for coding agent teams.",
      heroSubtitle: "Coordinate role-specialized agents across isolated Git worktrees: explore orthogonal hypotheses in parallel, measure real gains on warm environments under blind Checker audits, synthesize complementary breakthroughs, and evolve the workflow itself.",
      btnQuickstart: "10-Min CPU Quickstart",
      btnDocs: "Read Documentation",
      hm1: "Task · Workflow RSI · Core",
      hm2: "Isolated exploration & blind audit",
      hm3: "Claude · Codex · Pi · Antigravity",

      wbPause: "Pause",
      wbPlay: "Play",
      wbReplay: "Replay",
      tuiWp: "Work progress",
      tuiEntry: "Coordinator CLI",
      tabDag: "Exploration DAG",
      tabTeam: "Team Topology",
      wbClickHint: "Click any node to inspect",
      lgFrontier: "frontier",
      lgSynth: "merged",
      lgGated: "gated",
      tabOverview: "All Nodes Ledger",
      tabKnowledge: "Distilled Knowledge",
      tabCost: "Cost & Compute",

      evTitle: "Why parallel teams outperform single-agent loops",
      evDesc: "A single long conversation tests one guess at a time, forgets falsified paths after context compaction, and mixes code edits with self-grading. ForeRSI separates hypothesis generation, warm benchmarking, and blind auditing across dedicated roles.",
      cbSingleTag: "SINGLE-AGENT LOOP",
      cbSingleTitle: "Serial trial-and-error & silent ruler drift",
      cbBad1: "One hypothesis blocks the entire loop; context compaction erases prior negative results.",
      cbBad2: "Self-authored test wrappers risk truncated samples, fold leakage, or relaxed timeouts.",
      cbBad3: "Hard-won domain insights vanish when the chat ends instead of compounding across runs.",
      cbTeamTag: "FORERSI MULTI-ROLE TEAM",
      cbTeamTitle: "Isolated worktrees, blind gates & trunk synthesis",
      cbGood1: "Multiple Explorers test orthogonal hypotheses concurrently in isolated Git worktrees.",
      cbGood2: "Warm Experimenters enforce baseline #0 parity while fresh blind Checkers block leaky candidates.",
      cbGood3: "Complementary mature leaves merge into one trunk and persist into structured knowledge_base/.",

      archTitle: "Three layers of recursive self-improvement",
      archDesc: "In ForeRSI, a workflow is not a rigid hardcoded prompt chain: it is an ordinary Python package with validation hooks, role prompts, and a knowledge base that the runtime itself evolves and hot-switches.",
      l1Title: "Task Layer: solve & synthesize",
      l1Body: "Parallel Explorers implement cohesive hypotheses in isolated worktrees while Experimenters benchmark on warm hardware and Checkers enforce strict sample parity.",
      l2Title: "Workflow Layer: evolve the team",
      l2Body: "Treats a task workflow directory as codebase #0. Supervisor and Checker trace raw inner transcripts, upgrade Python hooks and quotas, and verify faster convergence on real runs.",
      l3Title: "Core Layer: harden primitives",
      l3Body: "Cross-domain mechanisms proven in Layer 2 graduate into ForeRSI's deterministic scheduling, workspace isolation, cross-CLI usage accounting, and built-in Rust terminal.",

      invHeading: "VERIFICATION INVARIANTS ENFORCED BEFORE EVERY MATURE PROMOTION",
      invAxes: "JOINT AXES: EFFECTIVENESS · WALL-CLOCK VELOCITY · TOKEN & COMPUTE COST",
      inv1T: "Strict sample & token parity vs #0",
      inv1D: "Truncated runs with survivorship bias are invalidated rather than polluting best scores.",
      inv2T: "Fresh Checker context per review",
      inv2D: "Checker resets conversation state every batch and inspects full modified files and raw artifacts.",
      inv3T: "Atomic Git worktree per thesis",
      inv3D: "Single-mechanism breakthroughs bank into mature first, then merge cleanly via multi-parent synthesis.",
      inv4T: "Layered probes before full runs",
      inv4D: "Warm services and second-level boundary probes filter broken ideas before heavy hardware benchmarks.",
      inv5T: "Continuous warm role memory",
      inv5D: "Explorer, Experimenter, Watchdog, and Supervisor keep one auto-compacted session to compound context.",
      inv6T: "Sub-millisecond overlay rollback",
      inv6D: "In-flight nodes stay pinned to their starting workflow snapshot; faulty candidate hooks roll back in <1 ms.",

      wfTitle: "Task workflows vs. RSI workflows on one engine",
      wfDesc: "Switch targets with a single --workflow flag, and mix local agent CLIs and frontier models per role within the same session.",
      thFlag: "CLI Entry",
      thKind: "Class",
      thTarget: "Baseline #0 Target",
      thRoles: "Coordinated Roles",
      thDeliverable: "Verified Deliverable",
      tagTask: "Task Workflow",
      tagKnow: "Knowledge",
      tagRsi: "RSI Workflow",
      tagCustom: "Custom / Evolved",
      wDefTarget: "General repository, algorithm, or modeling problem",
      wDefOut: "Synthesized mature code, report.md & knowledge_base/",
      wInfTarget: "LLM/multimodal serving stack, kernels & GPU topology",
      wInfOut: "Warm-verified latency/throughput frontier & kernel assets",
      wKnTarget: "Upstream codebases, papers, Roofline bounds & --reference runs",
      wKnOut: "Deduplicated formal knowledge_base/ & theoretical headroom",
      wRsiTarget: "A task workflow directory (workflow.py, prompts/, knowledge_base/)",
      wRsiOut: "Upgraded workflow package loadable via --workflow <dir>",
      wDirTarget: "Any custom Python BaseWorkflow or mature RSI output directory",
      wDirRoles: "Registered in BaseWorkflow.agent_roles",
      wDirOut: "Standalone CLI execution or live session hot-switch",

      mEntry: "foreground entry CLI",
      mWarm: "continuous warm session",
      mBlind: "fresh blind session / batch",
      mRsi: "rsi-default · continuous",
      rCoord: "Clarifies task objectives, invariants, and budgets; publishes typed task revisions and handles live operator steering.",
      rExp: "Profiles primary bottlenecks, implements one cohesive hypothesis per isolated Git worktree, and merges complementary wins.",
      rExr: "Verifies host locks and warm reuse upfront, claims high-value queued runs, aborts early regressions, and logs structured metrics.",
      rChk: "Audits full modified files, evaluation scripts, sample parity, and raw artifacts in a clean context before promotion or finish.",
      rWd: "Runs live diagnostics, invalidates truncated measurements, cancels duplicate queue items, rebalances quotas, and curates knowledge_base/.",
      rSup: "Audits complete raw inner transcripts and spend ledgers, refactors workflow Python hooks and prompts, and validates overlays live.",
      harTitle: "Mix local coding agent CLIs across roles",
      harSub: "Automatic startup auth checks, zero-PTY background turns, and unified token/USD attribution:",

      qsTitle: "Run your first multi-agent loop in 10 minutes",
      qsDesc: "Start on a laptop CPU with zero GPU setup, point ForeRSI at an LLM serving cluster, or evolve a custom workflow package.",
      qCpu: "10-Min CPU",
      qInf: "GPU Serving",
      qRsi: "Workflow RSI",
      qMix: "Multi-CLI Team",
      dCpuT: "10-Minute Laptop CPU Guide",
      dCpuD: "Frozen holdout split, parallel feature & GBDT branches, and Checker leakage interception.",
      d1Title: "User Guide",
      d1Desc: "Writing task specs, per-role model allocation, live steering, and session reports.",
      d2Title: "Workflows & Python SDK",
      d2Desc: "Task vs. RSI workflows, custom roles, Pydantic step schemas, and live hot-switching.",
      d3Title: "CLI Reference",
      d3Desc: "Command flags, background detach/resume lifecycle, and session storage layout.",
      bibTitle: "CITATION · BIBTEX",

      mmUseful: "verified execution",
      mmOverhead: "stall / redundant overhead",
      mmGated: "gated / leaked path",
      mmBefore: "BASELINE BOTTLENECK",
      mmAfter: "VERIFIED MECHANISM",
      mmReplay: "Replay timeline",
      mmOpenTask: "Open runnable task template →",
      inspectMech: "Mechanism →",

      footTagline: "Open-source recursive self-improvement framework for role-specialized coding agent teams across tasks, workflows, and core infrastructure.",
      footColArch: "Architecture",
      footColDocs: "Documentation",
      footColProj: "Project",
      footTasks: "Example Tasks",
      footContrib: "Contributing"
    },

    zh: {
      navWorkbench: "实时工作台",
      navEvidence: "实测结果",
      navArch: "三层 RSI",
      navWorkflows: "工作流与角色",
      navQuick: "快速开始",
      navDocs: "文档",
      langBtn: "English",
      copy: "复制",
      copied: "已复制",
      imSource: "源码安装",

      heroKicker: "多分支并行探索 · 热环境标准实测 · 工作流自我演进",
      heroTitle: "面向多角色 Agent 团队的\n递归自我改进框架",
      heroSubtitle: "组织职责分明的 Coding Agent 团队在隔离 Git 分支中并行探索正交假设、复用热环境运行标准评测、由独立 Checker 盲审把关样本对齐与泛化质量，将互补突破合流进主干，并在同一运行时上持续演进工作流本身。",
      btnQuickstart: "10 分钟本机 CPU 上手",
      btnDocs: "阅读在线文档",
      hm1: "任务层 · 工作流演进 · 核心底座",
      hm2: "隔离分支探索与独立重置盲审",
      hm3: "Claude · Codex · Pi · Antigravity",

      wbPause: "暂停",
      wbPlay: "播放",
      wbReplay: "重播",
      tuiWp: "工作进展",
      tuiEntry: "Coordinator 终端",
      tabDag: "分支探索图 (DAG)",
      tabTeam: "角色协作拓扑",
      wbClickHint: "点击任意节点查看盲审与实测记录",
      lgFrontier: "前沿演进",
      lgSynth: "主干合流",
      lgGated: "盲审拦截",
      tabOverview: "全量节点账本",
      tabKnowledge: "沉淀知识库",
      tabCost: "Token 与算力账单",

      evTitle: "为什么多角色并行团队显著优于单线对话试错",
      evDesc: "单条长对话一次只能串行试一个方向，上下文压缩后容易重踩死胡同，且改代码与自测混在一起极易放宽评测口径。ForeRSI 将假设实现、热环境评测与独立盲审彻底解耦。",
      cbSingleTag: "单 AGENT 线性循环",
      cbSingleTitle: "单分支串行试错与评测口径漂移",
      cbBad1: "每次只能阻塞式尝试单一思路，长会话压缩后反复重跑已证伪的废案。",
      cbBad2: "自写测试脚本容易发生请求截断、跨折目标泄漏或超时放宽。",
      cbBad3: "踩坑教训随会话结束即流失，下一次同类任务仍从零冷启动。",
      cbTeamTag: "FORERSI 多角色协作团队",
      cbTeamTitle: "隔离 Git 分支、独立盲审门禁与主干合流",
      cbGood1: "多名 Explorer 在独立 Git worktree 中并发验证正交假设，互不污染。",
      cbGood2: "专职 Experimenter 锁定基线 #0 标尺，独立 Checker 每批重置会话盲审拦截泄漏。",
      cbGood3: "验证成立的互补分支及时合流进统一主干，并自动沉淀为结构化 knowledge_base/。",

      archTitle: "三个层次的递归自我改进闭环",
      archDesc: "在 ForeRSI 中，工作流不是写死的提示词模板，而是包含 Python 校验钩子、角色提示词与领域知识库的标准代码包，可由同一引擎诊断、重构并在线热切换。",
      l1Title: "任务层：并行攻关与主干合流",
      l1Body: "Explorer 在隔离分支中实现内聚方案，Experimenter 在热环境中高效复测，独立 Checker 严守样本对齐度与真实收益。",
      l2Title: "工作流层：演进团队自身工作流",
      l2Body: "以任务工作流目录为 #0 代码库，Supervisor 与 Checker 直查内层完整原始轨迹，升级校验钩子与配额策略并实跑验证。",
      l3Title: "核心层：通用机制下沉底座",
      l3Body: "经过工作流演进反复验证的跨领域机制，由开发者与 Agent 重构沉淀进调度器、工作区隔离、用量核算与内置 Rust 终端。",

      invHeading: "每次晋级 MATURE 必须通过的 6 项确定性保障契约",
      invAxes: "联合衡量维度：实质指标增益 · 端到端周转速度 · TOKEN 与算力开销",
      inv1T: "与基线 #0 严格的样本及 Token 对齐",
      inv1D: "中途截断导致幸存者偏差的运行一律作废，绝不污染最优纪录。",
      inv2T: "每批审查重置全新 Checker 盲审上下文",
      inv2D: "Checker 不携带历史协商偏见，直接核对完整修改源码、评测脚本与原始产物。",
      inv3T: "单一核心假设独占隔离 Git worktree",
      inv3D: "单机制突破先独立晋级 mature，再执行多父节点合流，归因清晰可复现。",
      inv4T: "常驻热环境复用与分层秒级快筛",
      inv4D: "进入高成本全量基准前，先用热服务与秒级边界探针快速筛除崩溃与退化。",
      inv5T: "有状态工作角色全程保持连续热记忆",
      inv5D: "Explorer、Experimenter、Watchdog 与 Supervisor 保持连续单会话自动压缩，复利积累认知。",
      inv6T: "亚毫秒级工作流热切换原子回滚",
      inv6D: "在途节点锁定起始工作流快照；候选工作流钩子一旦异常，1 ms 内无损回滚。",

      wfTitle: "同一引擎上的任务工作流与 RSI 工作流",
      wfDesc: "通过 --workflow 一键切换任务求解或工作流自演进，并支持在同一会话内按角色混搭本机 CLI 与模型。",
      thFlag: "命令行入口",
      thKind: "类别",
      thTarget: "起始基线 #0 对象",
      thRoles: "协同角色配置",
      thDeliverable: "验收交付物",
      tagTask: "任务工作流",
      tagKnow: "知识工作流",
      tagRsi: "RSI 工作流",
      tagCustom: "自定义 / 演进包",
      wDefTarget: "通用代码库、算法优化或数据建模任务",
      wDefOut: "合流后的 mature 代码、report.md 与领域 knowledge_base/",
      wInfTarget: "大模型/多模态推理引擎、算子与多卡拓扑",
      wInfOut: "热环境实测验证的延迟/吞吐前沿与定制算子方案",
      wKnTarget: "上游开源库、前沿论文、Roofline 下界与历史 --reference 会话",
      wKnOut: "去重提纯的正式 knowledge_base/ 与理论极限空间分析",
      wRsiTarget: "目标任务工作流目录（workflow.py、prompts/、knowledge_base/）",
      wRsiOut: "可直接用 --workflow <dir> 独立加载的升级版工作流目录",
      wDirTarget: "任意自定义 Python BaseWorkflow 或 RSI 产出的成熟工作流包",
      wDirRoles: "由 BaseWorkflow.agent_roles 注册",
      wDirOut: "独立命令行启动或活跃会话在线热切换",

      mEntry: "前台交互入口",
      mWarm: "连续热会话记忆",
      mBlind: "每批独立重置盲审",
      mRsi: "rsi-default · 连续会话",
      rCoord: "澄清任务目标、不变量与算力预算，发布结构化任务修订并响应运行中的人工引导。",
      rExp: "剖析核心瓶颈，在独立 Git worktree 中实现内聚假设，基于实测反馈迭代或合流主干。",
      rExr: "开局调通锁与热复用链路，自主认领高价值待测队列，提前止损退化并记录结构化指标。",
      rChk: "在干净会话中盲审完整修改文件、评测命令、样本对齐度与原始产物，把关晋级与收官。",
      rWd: "执行实时诊断，作废截断失真数据，清理重复排队实验，动态调配配额并维护知识库。",
      rSup: "直查内层完整原始对话轨迹与账单，重构工作流 Python 钩子与提示词并在线实测验证。",
      harTitle: "按角色混搭本机 Coding Agent CLI",
      harSub: "启动时自动核验账号登录态、后台角色零 PTY 轻量运行，并统一归因 Token 与美元成本：",

      qsTitle: "10 分钟跑通你的首个多角色自演进闭环",
      qsDesc: "无需 GPU 即可在笔记本 CPU 上完整体验多分支探索与防泄漏盲审，也可直接指向推理集群或自定义工作流。",
      qCpu: "10 分钟 CPU 入门",
      qInf: "GPU 推理服务",
      qRsi: "工作流 RSI 演进",
      qMix: "多 CLI 混搭团队",
      dCpuT: "本机 CPU 10 分钟入门指南",
      dCpuD: "冻结留出集切分、多分支特征与树模型探索及 Checker 数据泄漏拦截实操。",
      d1Title: "用户指南",
      d1Desc: "任务文件编写规范、按角色分配模型、运行中实时引导与报告解读。",
      d2Title: "工作流与 Python SDK",
      d2Desc: "任务工作流与 RSI 工作流原理、自定义角色工具与在线热切换扩展契约。",
      d3Title: "CLI 命令参考",
      d3Desc: "完整命令行标志、后台挂起与恢复生命周期及会话存储目录说明。",
      bibTitle: "学术引用 · BIBTEX",

      mmUseful: "有效计算与真实收益",
      mmOverhead: "主机空泡 / 冗余等待",
      mmGated: "失真截断 / 数据泄漏路径",
      mmBefore: "优化前瓶颈",
      mmAfter: "验证生效机制",
      mmReplay: "重播时间线",
      mmOpenTask: "打开可运行任务模板 →",
      inspectMech: "机制图解 →",

      footTagline: "面向多角色 Coding Agent 团队的开源递归自我改进（RSI）框架，统一驱动任务求解、工作流演进与底层基础设施升级。",
      footColArch: "系统架构",
      footColDocs: "开发文档",
      footColProj: "开源项目",
      footTasks: "示例任务模板",
      footContrib: "参与贡献"
    }
  },

  trajectories: [
    {
      id: "sglang",
      tabLabel: { en: "SGLang TP2 (+98.9%)", zh: "SGLang 推理 (+98.9%)" },
      slug: "sglang-qwen35-tp2",
      workflowName: "InferenceWorkflow",
      cmd: "forersi --workflow inference --task tasks/inference/sglang-throughput.md",
      unit: { en: "c16 P95 streaming speed", zh: "并发 16 P95 流式输出速度" },
      badgeClass: "cobalt",
      badge: { en: "GPU SERVING · 2× H100 TP2", zh: "GPU 推理服务 · 2× H100 TP2" },
      cardTitle: {
        en: "Qwen3.5-35B-A3B c16 P95 streaming interactivity",
        zh: "Qwen3.5-35B-A3B 并发 16 P95 流式交互速度"
      },
      headlineDelta: "+98.9%",
      headlineSub: "67.7 → 134.7 tok/s",
      docSlug: "tasks/sglang-throughput/",
      footNote: { en: "Throughput +9.6% · GSM8K parity PASS", zh: "总吞吐 +9.6% · GSM8K 精度无损通过" },
      footLink: { en: "Task template →", zh: "查看推理模板 →" },
      durationLabel: "03:05",
      yMin: 60,
      yMax: 142,
      baselineVal: 67.7,
      higherBetter: true,
      formatCurrentDelta: function (v) {
        var pct = (((v - 67.7) / 67.7) * 100).toFixed(1);
        return (pct >= 0 ? "+" : "") + pct + "%";
      },
      formatCurrentSub: function (v) {
        return "67.7 → " + v.toFixed(1) + " tok/s";
      },
      bars: [
        { cls: "base", pct: 50.3, en: "#0 TP2 BF16 baseline", zh: "#0 TP2 BF16 起始基线", val: "67.7 tok/s" },
        { cls: "step", pct: 83.7, en: "#1 Two-tier adaptive MTP", zh: "#1 两档自适应投机步长", val: "112.8 (+66.6%)" },
        { cls: "rej", pct: 100, en: "#2 Truncated c16 drain script", zh: "#2 尾部请求截断失真", val: "Checker ✕ parity" },
        { cls: "step", pct: 87.9, en: "#4 Ragged CUDA super-graph", zh: "#4 变宽验证 CUDA 超级图", val: "118.4 (+74.9%)" },
        { cls: "win", pct: 100, en: "#5 Synthesized trunk (#1 + #4)", zh: "#5 主干合流 (#1 + #4)", val: "134.7 (+98.9%)" }
      ],
      points: [
        { t: 0.05, val: 67.7, kind: "base", nodeId: "0", label: "#0 67.7" },
        { t: 0.31, val: 112.8, kind: "mature", nodeId: "1", label: "#1 112.8" },
        { t: 0.47, val: 67.7, kind: "gated", nodeId: "2", label: "#2 ✕" },
        { t: 0.71, val: 118.4, kind: "mature", nodeId: "4", label: "#4 118.4" },
        { t: 0.88, val: 134.7, kind: "synth", nodeId: "5", label: "#5 134.7 ★" }
      ],
      lanes: [
        { role: "explorer-1", color: "#1668DC", segs: [[0.02, 0.25], [0.35, 0.56], [0.76, 0.85]] },
        { role: "explorer-2", color: "#3B82F6", segs: [[0.10, 0.40], [0.49, 0.65], [0.77, 0.86]] },
        { role: "experimenter", color: "#C97A10", segs: [[0.03, 0.07], [0.25, 0.31], [0.41, 0.46], [0.65, 0.71], [0.85, 0.91]] },
        { role: "checker", color: "#D9383A", segs: [[0.07, 0.09], [0.31, 0.34], [0.46, 0.49], [0.71, 0.74], [0.91, 0.96]] },
        { role: "watchdog", color: "#0D9468", segs: [[0.34, 0.37], [0.74, 0.78], [0.96, 0.99]] }
      ],
      mech: {
        kicker: { en: "DECODE CYCLE SYNTHESIS · #1 + #4 → #5", zh: "投机解码整周期合流 · #1 + #4 → #5" },
        title: { en: "Adaptive 2/4-step MTP + ragged verify CUDA super-graph", zh: "两档自适应投机步长 + 变宽验证 CUDA 超级图" },
        before: {
          en: "Fixed 4-token drafting launches 19 separate host kernels per verify cycle and pays full padding compute even when batch acceptance drops at c=16.",
          zh: "固定 4 步草稿在并发 16 下频繁回退，每轮验证由 CPU 串行发射 19 个算子并支付满额填充算力。"
        },
        after: {
          en: "Rolling acceptance switches cleanly between 2 and 4 draft steps while one captured ragged CUDA super-graph fuses draft + target verify with zero host stall.",
          zh: "按滑动接受率在 2/4 步间切换，并将草稿与变宽验证融合进单张持久化 CUDA 超级图，消除主机发射空泡。"
        },
        barsBefore: [
          { label: "draft", x: 0, w: 70, kind: "useful" },
          { label: "host gap", x: 72, w: 56, kind: "overhead" },
          { label: "padded verify", x: 130, w: 108, kind: "overhead" }
        ],
        barsAfter: [
          { label: "fused graph", x: 0, w: 84, kind: "useful" },
          { label: "ragged verify", x: 86, w: 46, kind: "useful" }
        ]
      },
      workspace: {
        counts: { en: "5 nodes · <b>4 mature</b> · 1 gated", zh: "共 5 节点 · <b>成熟 4</b> · 盲审拦截 1" },
        selected: "5",
        sidebar: [
          { group: "global", members: [{ name: "coordinator", st: "idle", tag: "opus-4-6" }] },
          { group: "explorers", members: [{ name: "explorer-1", st: "idle", tag: "#1" }, { name: "explorer-2", st: "run", tag: "#5" }] },
          { group: "experimenters", members: [{ name: "experimenter-1", st: "run", tag: "2×H100" }] },
          { group: "checkers", members: [{ name: "checker-1", st: "idle", tag: "blind" }] },
          { group: "watchdogs", members: [{ name: "watchdog-1", st: "idle", tag: "3 rev" }] }
        ],
        nodes: [
          { id: "0", t: 0.05, name: "TP2 BF16 Baseline", parents: [], status: "base", metric: "67.7 tok/s", delta: "B₀", x: 74, y: 125, model: "claude-opus-4-6", cost: "$1.10", summaryEn: "Calibrated warm 2×H100 TP2 SGLang server with locked 256-prompt streaming ruler and GSM8K parity gate.", summaryZh: "校准双卡 H100 TP2 热服务基线，锁定 256 请求流式评测标尺与 GSM8K 精度门禁。" },
          { id: "1", t: 0.31, name: "Two-Tier Adaptive MTP", parents: ["0"], status: "mature", metric: "112.8 tok/s", delta: "+66.6%", x: 266, y: 48, model: "claude-opus-4-6", cost: "$3.80", summaryEn: "Switched speculative verify depth dynamically between 2 and 4 tokens from rolling c16 acceptance rate.", summaryZh: "按并发 16 实时接受率在 2 步与 4 步投机深度间动态切换，大幅削减无效草稿验证开销。" },
          { id: "2", t: 0.47, name: "Truncated Drain Wrapper", parents: ["0"], status: "rej", metric: "invalid", delta: "Checker ✕", x: 266, y: 125, model: "gemini-2.5-pro", cost: "$1.95", summaryEn: "Blocked by blind Checker: benchmark wrapper exited before 14 long-tail streaming requests drained.", summaryZh: "被独立 Checker 盲审驳回：评测脚本提前退出漏跑 14 条长尾流式请求，防止幸存者偏差污染主干。" },
          { id: "4", t: 0.71, name: "Ragged CUDA Super-Graph", parents: ["0"], status: "mature", metric: "118.4 tok/s", delta: "+74.9%", x: 266, y: 202, model: "gpt-5.4", cost: "$4.20", summaryEn: "Captured variable-width ragged verification attention inside one persistent multi-step CUDA graph.", summaryZh: "在单张持久化多步 CUDA 图中捕获变宽验证注意力算子，彻底消除 Python 循环发射空泡。" },
          { id: "5", t: 0.91, name: "Synthesized Trunk (#1+#4)", parents: ["1", "4"], status: "mature", metric: "134.7 tok/s", delta: "+98.9% ★", x: 458, y: 125, model: "claude-opus-4-6", cost: "$3.15", summaryEn: "Synthesized #1 adaptive MTP schedule with #4 ragged CUDA super-graph buckets; GSM8K 94.3% parity verified.", summaryZh: "将 #1 自适应投机步长与 #4 变宽 CUDA 超级图分桶合流进统一主干，GSM8K 准确率 94.3% 无损通过。" }
        ],
        knowledge: [
          { kind: "knowledge", path: "speculative/two-tier-graph-buckets.md", en: "Align persistent CUDA graph bucket widths to {2, 4}-token MTP regimes to avoid re-capture thrashing.", zh: "将持久化 CUDA 图分桶宽度与 {2, 4} 两档投机步长对齐，避免运行期重捕获抖动。" },
          { kind: "meta-knowledge", path: "evaluation/full-request-drain-parity.md", en: "Require exact completed-request and output-token parity vs #0 before accepting P95 gains.", zh: "验收 P95 尾延迟收益前，必须核验完成请求数与输出 Token 总量与 #0 完全一致。" }
        ],
        cost: { totalUsd: "$14.20", wallTime: "3h 05m", compute: "6.1 H100-h", tokens: "4.8M tok" }
      }
    },

    {
      id: "kaggle",
      tabLabel: { en: "10m CPU Kaggle (-21.9%)", zh: "10 分钟 CPU 建模 (-21.9%)" },
      slug: "house-prices-cpu",
      workflowName: "DefaultWorkflow",
      cmd: "forersi --workflow default --task tasks/kaggle/house-prices-cpu.md",
      unit: { en: "holdout log-RMSE", zh: "独立留出集 log-RMSE" },
      badgeClass: "emerald",
      badge: { en: "10-MIN LAPTOP CPU · TABULAR ML", zh: "10 分钟本机 CPU · 表格建模" },
      cardTitle: {
        en: "Kaggle House Prices locked holdout log-RMSE",
        zh: "Kaggle 房价预测独立留出集误差（越低越好）"
      },
      headlineDelta: "-21.9%",
      headlineSub: "0.1462 → 0.1142",
      docSlug: "tasks/kaggle-house-prices/",
      footNote: { en: "9m 42s on 4-thread CPU · $3.40 total spend", zh: "4 线程 CPU 耗时 9 分 42 秒 · 总费用 $3.40" },
      footLink: { en: "Run in 10 min →", zh: "10 分钟亲自体验 →" },
      durationLabel: "09:42",
      yMin: 0.108,
      yMax: 0.152,
      baselineVal: 0.1462,
      higherBetter: false,
      formatCurrentDelta: function (v) {
        var pct = (((v - 0.1462) / 0.1462) * 100).toFixed(1);
        return pct + "%";
      },
      formatCurrentSub: function (v) {
        return "0.1462 → " + v.toFixed(4);
      },
      bars: [
        { cls: "base", pct: 95, en: "#0 Frozen split & Ridge baseline", zh: "#0 冻结切分与 Ridge 基线", val: "0.1462" },
        { cls: "step", pct: 82, en: "#1 Domain area & age ratios", zh: "#1 面积与房龄交互特征", val: "0.1264 (-13.5%)" },
        { cls: "rej", pct: 100, en: "#2 Pre-split target encoding", zh: "#2 切分前全局目标均值编码", val: "Checker ✕ leakage" },
        { cls: "step", pct: 77, en: "#3 Fold-local GBDT ensemble", zh: "#3 折内无泄漏梯度提升树", val: "0.1186 (-18.9%)" },
        { cls: "win", pct: 73, en: "#4 Out-of-fold linear + GBDT blend", zh: "#4 折外正则线性 + 树模型融合", val: "0.1142 (-21.9%)" }
      ],
      points: [
        { t: 0.06, val: 0.1462, kind: "base", nodeId: "0", label: "#0 0.1462" },
        { t: 0.29, val: 0.1264, kind: "mature", nodeId: "1", label: "#1 0.1264" },
        { t: 0.46, val: 0.1462, kind: "gated", nodeId: "2", label: "#2 ✕ leak" },
        { t: 0.69, val: 0.1186, kind: "mature", nodeId: "3", label: "#3 0.1186" },
        { t: 0.90, val: 0.1142, kind: "synth", nodeId: "4", label: "#4 0.1142 ★" }
      ],
      lanes: [
        { role: "explorer-1", color: "#1668DC", segs: [[0.03, 0.23], [0.49, 0.63]] },
        { role: "explorer-2", color: "#3B82F6", segs: [[0.11, 0.39], [0.73, 0.84]] },
        { role: "experimenter", color: "#C97A10", segs: [[0.04, 0.08], [0.23, 0.29], [0.39, 0.44], [0.63, 0.69], [0.84, 0.90]] },
        { role: "checker", color: "#D9383A", segs: [[0.29, 0.32], [0.44, 0.48], [0.69, 0.72], [0.90, 0.95]] },
        { role: "watchdog", color: "#0D9468", segs: [[0.48, 0.52], [0.95, 0.98]] }
      ],
      mech: {
        kicker: { en: "BLIND CHECKER GATE · #2 ✕ → #4", zh: "独立盲审防泄漏门禁 · #2 ✕ → #4" },
        title: { en: "Catching pre-split target leakage before trunk corruption", zh: "在污染主干前拦截跨折目标均值数据泄漏" },
        before: {
          en: "Fitting Neighborhood target means on full train.csv before KFold splitting produces an illusory 0.098 CV score that fails on unseen holdout rows.",
          zh: "在 KFold 切分前对全量训练集计算街区房价均值，制造出 0.098 的虚假交叉验证分数，在独立留出集上严重失真。"
        },
        after: {
          en: "Fresh blind Checker audits feature_pipeline.py line-by-line, rejects #2, and enforces fold-local out-of-fold encoders that generalize cleanly at 0.1142.",
          zh: "独立 Checker 在全新会话中审查特征管道源码，当场驳回 #2，确保所有编码器严格在折内拟合并在独立留出集达到 0.1142。"
        },
        barsBefore: [
          { label: "full-data fit", x: 0, w: 96, kind: "gated" },
          { label: "leaked CV", x: 98, w: 120, kind: "gated" }
        ],
        barsAfter: [
          { label: "fold split", x: 0, w: 54, kind: "useful" },
          { label: "OOF fit + Checker ✓", x: 56, w: 112, kind: "useful" }
        ]
      },
      workspace: {
        counts: { en: "5 nodes · <b>4 mature</b> · 1 gated", zh: "共 5 节点 · <b>成熟 4</b> · 盲审拦截 1" },
        selected: "4",
        sidebar: [
          { group: "global", members: [{ name: "coordinator", st: "idle", tag: "gpt-5.4" }] },
          { group: "explorers", members: [{ name: "explorer-1", st: "idle", tag: "#3" }, { name: "explorer-2", st: "idle", tag: "#4" }] },
          { group: "experimenters", members: [{ name: "experimenter-1", st: "idle", tag: "4-CPU" }] },
          { group: "checkers", members: [{ name: "checker-1", st: "idle", tag: "blind" }] },
          { group: "watchdogs", members: [{ name: "watchdog-1", st: "idle", tag: "1 rev" }] }
        ],
        nodes: [
          { id: "0", t: 0.06, name: "Frozen Split & Ridge", parents: [], status: "base", metric: "0.1462", delta: "B₀", x: 68, y: 125, model: "gpt-5.4", cost: "$0.45", summaryEn: "Locked stratified 5-fold CV + untouched 20% holdout ruler and log-target Ridge baseline.", summaryZh: "冻结分层 5 折交叉验证与 20% 独立留出集标尺，建立对数目标 Ridge 线性基线。" },
          { id: "1", t: 0.29, name: "Area & Age Interactions", parents: ["0"], status: "mature", metric: "0.1264", delta: "-13.5%", x: 204, y: 60, model: "claude-sonnet-4-6", cost: "$0.75", summaryEn: "Engineered total living area, remodel age, and skew-corrected log transforms.", summaryZh: "构建总居住面积、翻新房龄与高偏态连续特征对数变换，留出集误差下降 13.5%。" },
          { id: "2", t: 0.46, name: "Global Target Encoding", parents: ["0"], status: "rej", metric: "rejected", delta: "Checker ✕", x: 204, y: 192, model: "gpt-5.4", cost: "$0.60", summaryEn: "Blocked by blind Checker: Neighborhood target mean computed before fold partitioning.", summaryZh: "被 Checker 盲审拦截：切分前在全量数据上拟合街区均值，阻止数据泄漏进入主干。" },
          { id: "3", t: 0.69, name: "Fold-Local GBDT", parents: ["1"], status: "mature", metric: "0.1186", delta: "-18.9%", x: 340, y: 60, model: "claude-sonnet-4-6", cost: "$0.85", summaryEn: "Trained HistGradientBoosting + LightGBM strictly inside each CV fold on #1 features.", summaryZh: "基于 #1 特征在各折内部独立训练梯度提升树模型，留出集误差降至 0.1186。" },
          { id: "4", t: 0.90, name: "OOF Linear + Tree Blend", parents: ["1", "3"], status: "mature", metric: "0.1142", delta: "-21.9% ★", x: 470, y: 136, model: "gpt-5.4", cost: "$0.75", summaryEn: "Blended out-of-fold regularized linear predictions (#1) with non-linear GBDT (#3) and verified submission.csv.", summaryZh: "融合折外正则线性模型与折内树模型预测，产出无缺失有效 submission.csv。" }
        ],
        knowledge: [
          { kind: "meta-knowledge", path: "validation/fold-local-encoders.md", en: "Fit all target encoders, imputers, and scalers strictly inside per-fold Pipelines.", zh: "所有目标编码、缺失值填充与缩放器必须严格封装在折内 Pipeline 中拟合。" },
          { kind: "knowledge", path: "tabular/linear-gbdt-blend.md", en: "Regularized log-linear models complement GBDT extrapolation on upper-tail house prices.", zh: "对数正则线性模型可有效弥补树模型在高价长尾区间的外推短板。" }
        ],
        cost: { totalUsd: "$3.40", wallTime: "9m 42s", compute: "4-thread CPU", tokens: "1.1M tok" }
      }
    },

    {
      id: "rsi",
      tabLabel: { en: "Workflow RSI (0% fault)", zh: "工作流演进 (0% 崩溃)" },
      slug: "evolve-inference-wf",
      workflowName: "RsiDefaultWorkflow",
      cmd: "forersi --workflow rsi-default --task tasks/rsi-default/rsi-inference.md",
      unit: { en: "Wave-1 crash rate", zh: "首波实验崩溃率" },
      badgeClass: "indigo",
      badge: { en: "LAYER-2 WORKFLOW RSI · RSI-DEFAULT", zh: "第二层工作流自演进 · RSI-DEFAULT" },
      cardTitle: {
        en: "Evolving InferenceWorkflow probe & hot-switch funnel",
        zh: "演进推理工作流：消除首波冷启动漏检崩溃"
      },
      headlineDelta: "60% → 0%",
      headlineSub: "2.4× faster first breakthrough",
      docSlug: "tasks/rsi-inference/",
      footNote: { en: "Delivers --workflow <dir> · <1ms fault rollback", zh: "产出独立 --workflow <dir> · <1ms 故障回滚" },
      footLink: { en: "Workflow RSI template →", zh: "查看工作流演进模板 →" },
      durationLabel: "01:18",
      yMin: 0,
      yMax: 68,
      baselineVal: 60.0,
      higherBetter: false,
      formatCurrentDelta: function (v) {
        return v.toFixed(0) + "% fault";
      },
      formatCurrentSub: function (v) {
        return v < 10 ? "2.4× faster first win" : "60.0% Wave-1 crash baseline";
      },
      bars: [
        { cls: "base", pct: 92, en: "#0 Stock InferenceWorkflow", zh: "#0 初始 InferenceWorkflow", val: "60.0% crash" },
        { cls: "rej", pct: 100, en: "#1 Brittle regex file linter", zh: "#1 耦合文件名的静态正则预检", val: "Checker ✕ coupled" },
        { cls: "win", pct: 6, en: "#2 Live minute-0 warm-probe hook", zh: "#2 开局真机热探针与提交校验钩子", val: "0.0% crash (2.4×)" }
      ],
      points: [
        { t: 0.08, val: 60.0, kind: "base", nodeId: "0", label: "#0 60%" },
        { t: 0.45, val: 60.0, kind: "gated", nodeId: "1", label: "#1 ✕ brittle" },
        { t: 0.88, val: 0.0, kind: "synth", nodeId: "2", label: "#2 0% ★" }
      ],
      lanes: [
        { role: "coordinator", color: "#1668DC", segs: [[0.02, 0.10]] },
        { role: "supervisor", color: "#4F46E5", segs: [[0.10, 0.37], [0.49, 0.80]] },
        { role: "inner-run", color: "#C97A10", segs: [[0.35, 0.43], [0.76, 0.88]] },
        { role: "checker", color: "#D9383A", segs: [[0.43, 0.49], [0.88, 0.96]] }
      ],
      mech: {
        kicker: { en: "WORKFLOW SELF-EVOLUTION · --workflow rsi-default", zh: "工作流代码包自演进 · --workflow rsi-default" },
        title: { en: "Upgrading Python submission hooks & live overlay hot-switch", zh: "重构提交校验钩子与活跃会话无中断热切换" },
        before: {
          en: "Unprobed kernel edits queue directly into 18-minute full cold-boot benchmarks, wasting 60% of Wave-1 GPU slots on c=16 shape crashes.",
          zh: "未经快筛的算子分支直接排入 18 分钟冷启动全量评测，60% 首波 GPU 槽位浪费在并发 16 的张量形状崩溃上。"
        },
        after: {
          en: "Supervisor upgrades validate_exploration_submission + minute-0 warm probes in workspaces/2-FastProbeContract, driving Wave-1 faults to 0%.",
          zh: "Supervisor 在候选工作流中升级提交钩子与开局秒级热探针，在线热切换验证后将首波崩溃率压至 0%。"
        },
        barsBefore: [
          { label: "18m cold boot", x: 0, w: 128, kind: "overhead" },
          { label: "c16 crash", x: 130, w: 86, kind: "gated" }
        ],
        barsAfter: [
          { label: "3s warm probe", x: 0, w: 38, kind: "useful" },
          { label: "warm valid ✓", x: 40, w: 84, kind: "useful" }
        ]
      },
      workspace: {
        counts: { en: "3 workflow nodes · <b>2 mature</b> · 1 gated", zh: "共 3 个工作流节点 · <b>成熟 2</b> · 盲审拦截 1" },
        selected: "2",
        sidebar: [
          { group: "global", members: [{ name: "coordinator", st: "idle", tag: "opus-4-6" }] },
          { group: "supervisors", members: [{ name: "supervisor", st: "idle", tag: "#2" }] },
          { group: "checkers", members: [{ name: "checker-1", st: "idle", tag: "blind" }] }
        ],
        nodes: [
          { id: "0", t: 0.08, name: "InferenceBase (#0)", parents: [], status: "base", metric: "60.0% crash", delta: "B₀", x: 96, y: 125, model: "claude-opus-4-6", cost: "$0.90", summaryEn: "Read-only baseline snapshot of workflows/inference/ (workflow.py, prompts/, knowledge_base/).", summaryZh: "只读快照 workflows/inference/（含 workflow.py、prompts/ 与 knowledge_base/）作为演进基线 #0。" },
          { id: "1", t: 0.45, name: "StaticRegexPreflight", parents: ["0"], status: "rej", metric: "rejected", delta: "Checker ✕", x: 318, y: 66, model: "claude-opus-4-6", cost: "$2.10", summaryEn: "Blocked by Checker: static AST/regex scanner coupled to one model's internal filenames.", summaryZh: "被 Checker 盲审驳回：静态正则检查耦合单一引擎文件名，不具备跨任务通用性。" },
          { id: "2", t: 0.88, name: "FastProbeContract", parents: ["0"], status: "mature", metric: "0.0% crash", delta: "2.4× faster ★", x: 428, y: 184, model: "claude-opus-4-6", cost: "$3.60", summaryEn: "Upgraded validate_exploration_submission hook and minute-0 Experimenter warm probe; runnable via --workflow <dir>.", summaryZh: "升级提交校验钩子与开局热探针契约并经真机实跑验证，产出可直接用 --workflow <dir> 复用的工作流目录。" }
        ],
        knowledge: [
          { kind: "knowledge", path: "sdk/overlay-hot-switch-contract.md", en: "Every mature RSI workflow directory runs identically standalone and via live hot-switch.", zh: "所有晋级 mature 的工作流目录在独立 --workflow <dir> 启动与在线热切换下行为完全一致。" },
          { kind: "meta-knowledge", path: "diagnosis/deterministic-hooks-over-slogans.md", en: "Enforce deterministic submission checks in workflow.py rather than piling up prompt bans.", zh: "确定性流程门禁直接在 workflow.py 钩子中实现，绝不堆砌提示词禁令。" }
        ],
        cost: { totalUsd: "$6.60", wallTime: "1h 18m", compute: "1.3 A100-h", tokens: "2.2M tok" }
      }
    }
  ]
};
