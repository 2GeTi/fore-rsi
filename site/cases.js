/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
 *
 * Bilingual copy, native vector walkthrough timeline data, and interactive workspace scenarios.
 */

window.FORERSI_SITE_COPY = {
  en: {
    pageTitle: "ForeRSI | Recursive Self-Improvement for Agent Teams",
    navWhy: "Results",
    navQuickstart: "Quickstart",
    navDocs: "Documentation",
    navDocsShort: "Docs",
    heroEyebrow: "The best user of AI is AI itself",
    heroTitleHtml: 'Recursive self-improvement<br class="desk-br" /> for agent teams',
    heroDesc:
      "Model weights stay frozen while ForeRSI coordinates your local Claude Code, Codex, Antigravity, and Pi in isolated Git worktrees. Agents research primary sources, run real benchmarks, pass blind review, and evolve task code, Python workflows, and infrastructure overnight.",
    copy: "Copy",
    copied: "Copied",
    btnStart: "Get started",
    btnGuide: "User Guide",
    liveOn: "Live",
    livePaused: "Paused",
    liveResume: "Resume live",
    wtProgressLabel: "Live walkthrough playback progress",
    closeLabel: "Close",
    a11yInstallMethods: "Install method",
    a11yScenarioTabs: "Example sessions",
    a11yWtViews: "Walkthrough views",
    a11yWpViews: "Workspace views",
    a11yDetailViews: "Session details",
    a11yQsTabs: "Quickstart commands",
    a11yPrimaryNav: "Primary",
    a11yWorkspaceView: "Workspace view",
    a11yWtSvg: "ForeRSI live vector walkthrough",
    a11yTuiSvg: "ForeRSI Work progress graph",
    a11yWxThumb: "Open WeChat group QR code",
    wxQrAlt: "ForeRSI WeChat community group QR code",
    vCh1: "1. Launch",
    vCh2: "2. Parallel branches",
    vCh3: "3. Trunk merge",
    vCh4: "4. Team & knowledge",
    tuiWp: "Work progress",
    tuiTerm: "Terminal",
    sbWorkspace: "WORKSPACE",
    wtSbMeta: "Distributed SGLang, isolated branches",
    sbMeta: "isolated branches",
    tabDag: "Exploration graph",
    tabCurve: "Progress curve",
    tabTeam: "Agent team",
    tabOverview: "Overview",
    tabKnowledge: "Knowledge",
    tabCost: "Cost & usage",
    wd1: "◈ Watchdog #1 / Progress review",
    wd2: "◈ Watchdog #2 / Trunk merge note",
    whyTitle: "Verified gains across real tasks",
    whyDesc:
      "Isolated Git worktrees, read-only evaluator locks, and fresh zero-context blind reviews keep every promoted result honest under full-length benchmarks.",
    tr1Tag: "SGLang / GLM-5.3-Flash (Disaggregated)",
    tr1Title: "SGLang throughput",
    tr1Delta: "1.78×",
    tr1Sub: "+77.9% vs #0 baseline",
    tr1B0: "#0 W8A8 + CP8 + NextN",
    tr1B1: "#87 WY6 + 45-FFN + 4-NIC",
    tr1B2: "#122 Island head + int64",
    tr1B3: "#231 Merged trunk (c=128)",
    tr1Note: "c=32 #217: 1.68× (+67.9%, TPOT -40.1%) | GSM8K 29/30",
    tr1Link: "Attribution & guards",
    trqTag: "Kaggle / Google Quantum AI",
    trqTitle: "Quantum compilation",
    trqDelta: "33.6×",
    trqSub: "1.0 to 33.6× score",
    trqB0: "#0 Official baseline",
    trqB1: "#18 Tower-field & QROM",
    trqB2: "#29 3-circuit source merge",
    trqB3: "#38 Unified IR optimization",
    trInspect: "Inspect graph",
    trCurve: "Progress curve",
    tr2Tag: "Kaggle / House Prices (CPU)",
    tr2Title: "Holdout error log\u2011RMSE",
    tr2Delta: "-21.9%",
    tr2Sub: "0.1462 to 0.1142",
    tr2B0: "#0 Ridge baseline",
    tr2B1: "#2 Pre-split encoding",
    tr2B1Val: "Leakage blocked ✕",
    tr2B2: "#3 Ratios & fold GBDT",
    tr2B3: "#4 Out-of-fold blend",
    tr2Link: "Task template",
    bibLabel: "BibTeX Citation",
    beTitle: "Supported agent CLIs",
    qsTitle: "Start your first run",
    qsDesc:
      "Try the built-in CPU House Prices task from any directory, or point ForeRSI at your own repository; detach anytime.",
    d1Title: "User Guide",
    d1Desc: "Workflow choice, task specs, live steering & reports.",
    d2Title: "Workflows & SDK",
    d2Desc: "Custom Python workflows, roles & reusable subflows.",
    d3Title: "CLI Reference",
    d3Desc: "Commands, startup flags, exit codes & session layout.",
    d4Title: "Example Tasks",
    d4Desc: "CPU tabular ML, SGLang inference & workflow RSI.",
    d5Title: "Knowledge Packages",
    d5Desc: "57 nine-section cards & runnable probes across 4 domains.",
    qCpu: "House Prices (CPU)",
    qRepo: "Own Repo",
    qInf: "SGLang",
    qRsi: "Workflow RSI",
    qSess: "SSH & Resume",
    footTagline:
      "Recursive self-improvement framework for agent teams.",
    footColArch: "Overview",
    footColDocs: "Documentation",
    footDocsOverview: "Overview",
    footColProj: "Project",
    footTasks: "Example Tasks",
    footContrib: "Contributing",
    footDiscussions: "Discussions",
    footWechat: "WeChat Group",
    footIssues: "Issues",
    footChangelog: "Changelog",
    navWechat: "WeChat",
    wxKicker: "Community",
    wxCardTitle: "Discord & WeChat",
    wxCardNote: "Chat with maintainers on Discord and GitHub Discussions, or scan the QR code in WeChat.",
    wxJoinDiscord: "Join Discord",
    wxTitle: "ForeRSI WeChat Group",
    wxNote: "Scan in WeChat to join the community group.",
    wxDiscussions: "GitHub Discussions",
    urls: {
      docsIndex: "./docs/",
      guide: "./docs/guide/",
      cli: "./docs/cli/",
      wf: "./docs/workflows/",
      kb: "./docs/knowledge/",
      tasks: "./docs/tasks/",
      cpuTask: "./docs/tasks/kaggle-house-prices/",
      infTask: "./docs/quickstart/#verified-case-studies",
      contrib: "./docs/contributing/",
    },
    snippets: {
      cpu: {
        summary: "Run the bundled CPU starter from any directory with default rsi-default (add --workflow task-default for 10-minute single-layer mode):",
        code:
`# Built-in CPU dataset (no GPU or signup; default rsi-default)
forersi --session house-prices --task house-prices-cpu

# Or pass --workflow task-default for a 10-minute single-layer run
forersi --session house-prices \\
  --workflow task-default \\
  --task house-prices-cpu`,
      },
      repo: {
        summary: "Launch directly inside your own Git repo with interactive planning and parallel branches (omit --task; switch --harness to codex, pi, or agy):",
        code:
`# Run inside any Git repository without writing a task file first
forersi --session my-task --harness claude

# Or switch backend: --harness codex | pi | agy`,
      },
      inference: {
        summary: "Launch an SGLang output throughput and TPOT optimization session on GPU:",
        code:
`# Co-optimize BF16 output throughput and mean TPOT across c1 and c16
forersi --session sglang-throughput \\
  --workflow task-inference \\
  --model gpt-5.4 \\
  --task tasks/inference/sglang-throughput.md`,
      },
      rsi: {
        summary: "Evolve an existing task workflow into a faster reusable workflow directory:",
        code:
`# Inspect prior session trajectories & validate an upgraded workflow
forersi --session rsi-inference \\
  --workflow rsi-default \\
  --reference sglang-throughput \\
  --task tasks/rsi-default/rsi-inference.md`,
      },
      session: {
        summary: "Watch remote GPU sessions locally via --ssh, or copy any session folder to another machine and resume directly:",
        code:
`# Stream remote GPU session deltas and render TUI locally
forersi --ssh gpu-box --session sglang-throughput

# Copy outputs/<session>/ to another machine and resume by path
forersi resume --session /path/to/copied-session

# Check active sessions or stop cleanly while keeping checkpoints
forersi list
forersi stop --session sglang-throughput`,
      },
    },
  },

  zh: {
    pageTitle: "ForeRSI | 面向 Agent 团队的递归自我改进框架",
    navWhy: "实验结果",
    navQuickstart: "快速开始",
    navDocs: "文档",
    navDocsShort: "文档",
    heroEyebrow: "最好的 AI 使用者，是 AI 自己",
    heroTitleHtml: '面向 Agent 团队的<br class="desk-br" />递归自我改进框架',
    heroDesc:
      "模型权重保持固定不变，ForeRSI 在隔离的 Git 工作树里协同本机 Claude Code、Codex、Antigravity 与 Pi 组成研发团队。成员自动深读一手源码、跑真机基准、过零上下文审查，并持续演进任务代码、Python 工作流与基础设施。",
    copy: "复制",
    copied: "已复制",
    btnStart: "快速开始",
    btnGuide: "用户指南",
    liveOn: "实时演示",
    livePaused: "已暂停",
    liveResume: "继续演示",
    wtProgressLabel: "实时演示播放进度",
    closeLabel: "关闭",
    a11yInstallMethods: "安装方式",
    a11yScenarioTabs: "示例会话",
    a11yWtViews: "演示视图",
    a11yWpViews: "工作区视图",
    a11yDetailViews: "会话详情",
    a11yQsTabs: "快速开始命令",
    a11yPrimaryNav: "主导航",
    a11yWorkspaceView: "工作区切换",
    a11yWtSvg: "ForeRSI 实时矢量演示",
    a11yTuiSvg: "ForeRSI 工作进展图",
    a11yWxThumb: "放大查看微信交流群二维码",
    wxQrAlt: "ForeRSI 微信交流群二维码",
    vCh1: "1. 启动会话",
    vCh2: "2. 并行探索",
    vCh3: "3. 主干合流",
    vCh4: "4. 团队与知识",
    tuiWp: "工作进展",
    tuiTerm: "终端",
    sbWorkspace: "工作区",
    wtSbMeta: "分布式 SGLang，隔离分支",
    sbMeta: "隔离工作区",
    tabDag: "探索图",
    tabCurve: "进展曲线",
    tabTeam: "Agent 团队",
    tabOverview: "概览",
    tabKnowledge: "知识",
    tabCost: "成本与用量",
    wd1: "◈ 巡查报告 #1 / 阶段进展审视",
    wd2: "◈ 巡查报告 #2 / 主干合流建议",
    whyTitle: "经真机与审查核验的硬核实证",
    whyDesc:
      "隔离 Git 工作树、只读评测锁与零上下文全新会话审查，确保每一项晋升收益都在满量压测与独立复核下成立。",
    tr1Tag: "SGLang / GLM-5.3-Flash（分离式推理）",
    tr1Title: "SGLang 推理吞吐",
    tr1Delta: "1.78×",
    tr1Sub: "较 #0 基线 +77.9%",
    tr1B0: "#0 W8A8 + CP8 + NextN 强基线",
    tr1B1: "#87 WY6 + 全 FFN + 四网卡",
    tr1B2: "#122 头岛分片 + int64",
    tr1B3: "#231 统一合流主干 (c=128)",
    tr1Note: "c=32 #217：1.68×（+67.9%，TPOT -40.1%），GSM8K 29/30 持平",
    tr1Link: "归因与防作弊护栏",
    trqTag: "Kaggle / Google Quantum AI",
    trqTitle: "容错量子电路编译",
    trqDelta: "33.6×",
    trqSub: "1.0 至 33.6× 综合得分",
    trqB0: "#0 官方起始基线",
    trqB1: "#18 塔域算术与查表编译",
    trqB2: "#29 三电路纯源码合并",
    trqB3: "#38 中间表示统一优化",
    trInspect: "查看探索图",
    trCurve: "查看曲线",
    tr2Tag: "Kaggle / 房价预测 (CPU)",
    tr2Title: "留出集 log\u2011RMSE",
    tr2Delta: "-21.9%",
    tr2Sub: "0.1462 至 0.1142",
    tr2B0: "#0 Ridge 起始基线",
    tr2B1: "#2 切分前目标编码",
    tr2B1Val: "数据泄漏已拦截 ✕",
    tr2B2: "#3 交互特征与 GBDT",
    tr2B3: "#4 折外模型融合",
    tr2Link: "任务模板",
    bibLabel: "BibTeX 引用",
    beTitle: "支持的 Agent CLI",
    qsTitle: "几分钟跑通第一次演进",
    qsDesc:
      "在任意目录直接运行内置本地 CPU 房价预测示例，或指向你自己的代码库启动，随时可退至后台。",
    d1Title: "用户指南",
    d1Desc: "工作流选型、任务编写、运行调控与报告解读。",
    d2Title: "工作流与 Python SDK",
    d2Desc: "自定义 Python 工作流、角色分工与可复用子流程。",
    d3Title: "CLI 参考",
    d3Desc: "命令语法、启动参数、退出码与会话目录结构。",
    d4Title: "示例任务模板",
    d4Desc: "本地 CPU 建模、SGLang 推理优化与工作流演进。",
    d5Title: "知识包目录",
    d5Desc: "四大领域 57 篇九小节知识卡与可运行验证探针。",
    qCpu: "CPU 房价预测",
    qRepo: "自有仓库直跑",
    qInf: "SGLang 推理",
    qRsi: "工作流演进",
    qSess: "SSH 与续跑",
    footTagline:
      "面向 Agent 团队的递归自我改进框架。",
    footColArch: "页面概览",
    footColDocs: "开发文档",
    footDocsOverview: "文档概览",
    footColProj: "项目",
    footTasks: "示例任务",
    footContrib: "参与贡献",
    footDiscussions: "社区讨论",
    footWechat: "微信交流群",
    footIssues: "问题反馈",
    footChangelog: "更新日志",
    navWechat: "微信群",
    wxKicker: "社区交流",
    wxCardTitle: "Discord 与微信群",
    wxCardNote: "在 Discord 与 GitHub Discussions 交流工作流与实验问题，或微信扫码入群。",
    wxJoinDiscord: "加入 Discord",
    wxTitle: "ForeRSI 微信交流群",
    wxNote: "微信扫码加入社区交流群。",
    wxDiscussions: "GitHub Discussions",
    urls: {
      docsIndex: "./docs/zh/",
      guide: "./docs/zh/guide/",
      cli: "./docs/zh/cli/",
      wf: "./docs/zh/workflows/",
      kb: "./docs/zh/knowledge/",
      tasks: "./docs/zh/tasks/",
      cpuTask: "./docs/zh/tasks/kaggle-house-prices/",
      infTask: "./docs/zh/quickstart/#真实硬件与算法实证",
      contrib: "./docs/zh/contributing/",
    },
    snippets: {
      cpu: {
        summary: "在任意目录直接启动内置 CPU 房价示例，默认走双层 rsi-default（加 --workflow task-default 可跑 10 分钟单层直跑模式）：",
        code:
`# 内置 CPU 数据集，免 GPU 与注册（默认 rsi-default）
forersi --session house-prices --task house-prices-cpu_zh

# 或加 --workflow task-default 跑 10 分钟单层直跑模式
forersi --session house-prices \\
  --workflow task-default \\
  --task house-prices-cpu_zh`,
      },
      repo: {
        summary: "在任意自有 Git 仓库省略 --task 直接对话规划并并行演进（可切换 --harness 为 codex / pi / agy）：",
        code:
`# 进入你的项目目录后直接启动，无需先写任务文件
forersi --session my-task --harness claude

# 可按需切换后端：--harness codex | pi | agy`,
      },
      inference: {
        summary: "在 GPU 环境启动 SGLang 输出吞吐与每词元延迟（TPOT）优化工作流：",
        code:
`# 协同优化并发 1 与并发 16 下的 BF16 输出吞吐与平均 TPOT
forersi --session sglang-throughput \\
  --workflow task-inference \\
  --model gpt-5.4 \\
  --task tasks/inference/sglang-throughput_zh.md`,
      },
      rsi: {
        summary: "启动 RSI 工作流，复盘前序运行记录并演进出收敛更快的可复用工作流目录：",
        code:
`# 复盘前序会话轨迹并在真实任务上验证升级后的工作流目录
forersi --session rsi-inference \\
  --workflow rsi-default \\
  --reference sglang-throughput \\
  --task tasks/rsi-default/rsi-inference_zh.md`,
      },
      session: {
        summary: "本地通过 --ssh 实时查看远端 GPU 会话，或直接复制会话目录到另一台机器续跑：",
        code:
`# 流式同步远端 GPU 会话增量并在本地渲染界面
forersi --ssh gpu-box --session sglang-throughput

# 直接复制 outputs/<session>/ 到新机器按路径续跑
forersi resume --session /path/to/copied-session

# 查看全部会话或保留检查点暂停运行
forersi list
forersi stop --session sglang-throughput`,
      },
    },
  },
};

/* Native Vector 28-Second Walkthrough Timeline Data (100% vector crisp on all Retina/4K displays) */
window.FORERSI_WALKTHROUGH = {
  en: {
    wp: "Work progress",
    term: "Terminal",
    run1: "● Starting 00:00:04",
    run2: "● Running SGLang",
    run3: "● Verified 64 mature",
    cmd: "forersi --session sglang-serving \\\n  --workflow task-inference \\\n  --knowledge general --knowledge inference \\\n  --task tasks/inference/sglang-throughput.md",
    logs: [
      "✓ Mounted knowledge/{general,inference} (37 cards + probes) & read-only eval locks",
      "✓ Cold-start baseline #0: c=32 / c=64 / c=128 normalized to 1.00× (W8A8 + CP8 + NextN)",
      "✓ Full 1,792-request sweeps ready (#cached-token=0), opening Work progress…",
    ],
    tabExp: "Exploration graph",
    tabCurve: "Progress curve",
    tabTeam: "Agent team",
    dTabs: ["Overview", "Node #231", "Knowledge (3)", "Cost & usage"],
    mhA: ["✓ 1 Mature", "● 3 Experimenting", "○ 0 Not adopted", "Distributed SGLang / 61.9h / 1792 reqs"],
    mhB: ["✓ 47 Mature", "● 1 Experimenting", "○ 90 Retired", "Distributed SGLang / GSM8K 29/30 / KL PASS"],
    mhC: ["✓ 64 Mature", "◈ 0 Cheated", "○ 147 Retired", "Distributed SGLang / #0–#235 / 61.9h"],
    wd1: "◈ Watchdog #1 / Roofline & NIC check",
    wd2: "◈ Watchdog #2 / Parity & diff review",
    nodes: [
      ["#0 SGLang baseline", "W8A8 + CP8 + NextN", "✓ c128 1.00× base"],
      ["#1 Striped RDMA", "explorer-1 / DP16", "✓ c128 1.19× (+19%)"],
      ["#2 Naive CP8 chunk", "explorer-2 / align", "○ Not adopted"],
      ["#4 DeepEP overlap", "explorer-3 / low-lat", "✓ Orthogonal win"],
      ["#13 CP8 graph merge", "explorer-1 / 4-parent", "✓ c128 1.34× (+34%)"],
      ["#87 WY6+FFN+4-NIC", "explorer-2 / trunk", "✓ c128 1.59× (+59%)"],
      ["#81 L2 atomics", "explorer-3 / L2 wall", "○ 4.97× slower"],
      ["#217 Dual doorbell", "explorer-2 / zero KL", "✓ c32 1.68× (+68%)"],
      ["#222 Replay buffer", "explorer-3 / overlap", "✓ c128 1.77× (+77%)"],
      ["#231 Merged trunk", "explorer-4 / gate", "✓ c128 1.78× (+78%)"],
      ["#235 1-kernel WY6", "explorer-1 / spill", "○ 1.76× (regressed)"],
    ],
    goal: "Goal: Optimize distributed disaggregated SGLang serving (GLM-5.3-Flash-W8A8 + NextN) across 1,792 ShareGPT requests (#cached-token=0), dual-state KL, and GSM8K 29/30 parity.",
    cols: ["Node", "Status", "c=128 Ratio ↑", "c=32 Ratio ↑", "c=32 TPOT ↓", "GSM8K"],
    rows: [
      ["#0 SGLang baseline", "Mature", "1.00× (base)", "1.00× (base)", "1.00× (base)", "29/30", 5.6],
      ["#13 CP8 graph merge", "Mature", "1.34× (+33.9%)", "1.09× (+9.2%)", "0.93× (-7.2%)", "29/30", 9.6],
      ["#87 WY6+FFN+4-NIC", "Mature", "1.59× (+58.8%)", "1.25× (+25.3%)", "0.81× (-18.9%)", "29/30", 11.4],
      ["#217 Dual doorbell", "Mature", "1.77× (+76.6%)", "1.68× (+67.9%)", "0.60× (-40.1%)", "29/30", 13.0],
      ["#231 Merged trunk", "Mature", "1.78× (+77.9%)", "1.68× (+67.5%)", "0.60× (-40.1%)", "29/30", 15.8],
    ],
    tCols: ["Control & oversight", "Explorers", "Experimenters"],
    team: [
      ["✓ coordinator", "gemini-4-carbon", "Coordinating SGLang stages & constraints", "#cbd5e1"],
      ["● watchdog-1", "gemini-4-carbon", "Auditing Roofline bounds & queue health", "#a78bfa"],
      ["✓ checker-1", "gemini-4-carbon", "Zero-context cumulative diff blind review", "#52b788"],
      ["✓ knowledge-1", "gemini-4-carbon", "Curated 19 inference cards & verify probes", "#52b788"],
      ["✓ explorer-1", "gemini-4-carbon", "64-lane WY6 & 4-GPU island shard (#122)", "#52b788"],
      ["✓ explorer-2", "gemini-4-carbon", "Dual-stream doorbell (#217, c32 1.68×)", "#52b788"],
      ["✓ explorer-4", "gemini-4-carbon", "Merged #217+#222 trunk (#231, 1.78×)", "#52b788"],
      ["● experimenter-1", "Cluster", "Full 1,792 ShareGPT (#cached-token=0)", "#60a5fa"],
      ["✓ experimenter-2", "1-GPU probe", "Dual-state KL & GSM8K 29/30 parity", "#52b788"],
    ],
    kb: [
      ["inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md", "64-lane WY6 parallel KDA verify with zero register spill and explicit BF16 state-pool boundary notes."],
      ["inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md", "PCIe-root-aligned 4-NIC Mooncake striping adds +5.10% at c=128 (1.51× to 1.59×) in matched-code ablation."],
      ["inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md", "Disabled prefix cache (#cached-token=0), dual-state KL, GSM8K 29/30 parity, and retokenized checks block reward hacking."],
    ],
  },
  zh: {
    wp: "工作进展",
    term: "终端",
    run1: "● 正在启动 00:00:04",
    run2: "● 运行中 SGLang",
    run3: "● 已核验 64 成熟节点",
    cmd: "forersi --session sglang-serving \\\n  --workflow task-inference \\\n  --knowledge general --knowledge inference \\\n  --task tasks/inference/sglang-throughput_zh.md",
    logs: [
      "✓ 已挂载 knowledge/{general,inference}（37 篇知识卡与探针）及只读评测锁",
      "✓ 强基线 #0：c=32 / c=64 / c=128 归一化为 1.00×（GSM8K 29/30 = 96.67%）",
      "✓ 1,792 条 ShareGPT 满量压测就绪（#cached-token=0），打开工作进展…",
    ],
    tabExp: "探索图",
    tabCurve: "进展曲线",
    tabTeam: "Agent 团队",
    dTabs: ["概览", "节点 #231", "知识 (3)", "成本与用量"],
    mhA: ["✓ 1 已成熟", "● 3 实验中", "○ 0 未采纳", "分布式 SGLang / 61.9h / 1792 请求"],
    mhB: ["✓ 47 已成熟", "● 1 实验中", "○ 90 未采纳", "分布式 SGLang / GSM8K 29/30 / KL 通过"],
    mhC: ["✓ 64 已成熟", "◈ 0 作弊节点", "○ 147 未采纳", "分布式 SGLang / #0–#235 / 61.9h"],
    wd1: "◈ 巡查报告 #1 / Roofline 与网卡对账",
    wd2: "◈ 巡查报告 #2 / 精度持平与差异复核",
    nodes: [
      ["#0 生产强基线", "W8A8 + CP8 + NextN", "✓ c128 1.00× 基线"],
      ["#1 条带 RDMA 流水", "explorer-1 / DP16", "✓ c128 1.19× (+19%)"],
      ["#2 CP8 朴素分块", "explorer-2 / 未对齐", "○ 未采纳 (已淘汰)"],
      ["#4 DeepEP 低延迟", "explorer-3 / 通信重叠", "✓ 正交垫脚石"],
      ["#13 CP8 图融合合流", "explorer-1 / 四父合并", "✓ c128 1.34× (+34%)"],
      ["#87 WY6+FFN+四网卡", "explorer-2 / 全栈主干", "✓ c128 1.59× (+59%)"],
      ["#81 跨专家原子加", "explorer-3 / L2 冲突墙", "○ 反慢 4.97× (证伪)"],
      ["#217 无损双流门铃", "explorer-2 / KL 零漂移", "✓ c32 1.68× (+68%)"],
      ["#222 重放双缓冲", "explorer-3 / 预填重叠", "✓ c128 1.77× (+77%)"],
      ["#231 统一合流主干", "explorer-4 / 满桶栅栏", "✓ c128 1.78× (+78%)"],
      ["#235 单核 WY6 融合", "explorer-1 / 溢出回退", "○ c128 1.76× (回退)"],
    ],
    goal: "优化目标：分布式 SGLang（分离式推理）运行 GLM-5.3-Flash-W8A8 + NextN，在 1,792 条满请求（#cached-token=0）、双态 KL 与 GSM8K 29/30 持平下提升相对吞吐。",
    cols: ["节点", "状态", "c=128 相对吞吐 ↑", "c=32 相对吞吐 ↑", "c=32 TPOT 相对 ↓", "GSM8K"],
    rows: [
      ["#0 生产强基线", "已成熟", "1.00× (基线)", "1.00× (基线)", "1.00× (基线)", "29/30", 5.6],
      ["#13 CP8 图融合合流", "已成熟", "1.34× (+33.9%)", "1.09× (+9.2%)", "0.93× (-7.2%)", "29/30", 9.6],
      ["#87 WY6+FFN+四网卡", "已成熟", "1.59× (+58.8%)", "1.25× (+25.3%)", "0.81× (-18.9%)", "29/30", 11.4],
      ["#217 无损双流门铃", "已成熟", "1.77× (+76.6%)", "1.68× (+67.9%)", "0.60× (-40.1%)", "29/30", 13.0],
      ["#231 统一合流主干", "已成熟", "1.78× (+77.9%)", "1.68× (+67.5%)", "0.60× (-40.1%)", "29/30", 15.8],
    ],
    tCols: ["全局与巡检", "探索池", "实验池"],
    team: [
      ["✓ coordinator", "gemini-4-carbon", "统筹分布式 SGLang 三阶段约束与合流", "#cbd5e1"],
      ["● watchdog-1", "gemini-4-carbon", "核查 Roofline 边界与评测队列负载", "#a78bfa"],
      ["✓ checker-1", "gemini-4-carbon", "零上下文通读相对 #0 累积差异审查", "#52b788"],
      ["✓ knowledge-1", "gemini-4-carbon", "提炼 19 篇推理知识卡与可运行探针", "#52b788"],
      ["✓ explorer-1", "gemini-4-carbon", "64 通道 WY6 与四卡头岛分片（#122）", "#52b788"],
      ["✓ explorer-2", "gemini-4-carbon", "无损双流门铃（#217，c32 1.68×）", "#52b788"],
      ["✓ explorer-4", "gemini-4-carbon", "合流 #217+#222 主干（#231，1.78×）", "#52b788"],
      ["● experimenter-1", "分布式集群", "1,792 条完整 ShareGPT（#cached-token=0）", "#60a5fa"],
      ["✓ experimenter-2", "单卡探针", "双态 KL 散度与 GSM8K 29/30 持平复核", "#52b788"],
    ],
    kb: [
      ["inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md", "适配 64 通道波前与零寄存器溢出的 WY6 并行 KDA 验证核，并明示 BF16 循环状态池精度边界。"],
      ["inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md", "双 PCIe 根亲和四网卡 Mooncake 条带化，同代码单网卡对照证实 c=128 净增 +5.10%（1.51× 升至 1.59×）。"],
      ["inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md", "关闭前缀缓存（#cached-token=0）、双态 KL、GSM8K 29/30 持平与重分词校验防止刷分。"],
    ],
  },
};

/* Four representative ForeRSI interactive workspace sessions */
window.FORERSI_SCENARIOS = [
  /* Scenario 1: Task Workflow - Distributed Disaggregated SGLang Serving */
  {
    id: "sglang",
    viewBoxW: 1180,
    viewBoxH: 340,
    tab: { en: "SGLang serving", zh: "SGLang 推理吞吐" },
    session: "sglang-serving",
    state: { en: "● Completed, 64 mature nodes", zh: "● 已完成，64 个唯一成熟节点" },
    counts: {
      en: ["✓ 64 Mature", "○ 147 Retired", "◈ 0 Cheated"],
      zh: ["✓ 64 已成熟", "○ 147 未采纳", "◈ 0 作弊节点"],
    },
    summary: {
      en: "workflow: task-inference / Distributed SGLang / #cached-token=0 full sweeps",
      zh: "工作流: task-inference / 分布式 SGLang / #cached-token=0 满量压测",
    },
    terminal: {
      en: {
        cmd: "forersi --session sglang-serving \\\n  --workflow task-inference \\\n  --knowledge general --knowledge inference \\\n  --task tasks/inference/sglang-throughput.md",
        logs: [
          "✓ Cold-start #0 baseline: c=32 / c=64 / c=128 normalized to 1.00×, GSM8K 29/30 = 96.67%",
          "✓ Node #217 (dual-stream doorbell, k3_kl_max=3.350301 zero drift): c=32 1.68× (+67.86%), TPOT -40.1%",
          "✓ Node #231 (merged #217+#222 trunk): c=128 1.78× (+77.94%), 1792/1792 #cached-token=0, GSM8K 29/30 parity",
        ],
      },
      zh: {
        cmd: "forersi --session sglang-serving \\\n  --workflow task-inference \\\n  --knowledge general --knowledge inference \\\n  --task tasks/inference/sglang-throughput_zh.md",
        logs: [
          "✓ 强基线 #0：c=32 / c=64 / c=128 归一化为 1.00×，GSM8K 29/30 = 96.67%",
          "✓ 节点 #217（无损双流即时门铃，k3_kl_max=3.350301 零漂移）：c=32 达 1.68×（+67.86%），TPOT -40.1%",
          "✓ 节点 #231（合流 #217+#222 主干）：c=128 达 1.78×（+77.94%），1792/1792 #cached-token=0，GSM8K 29/30 持平",
        ],
      },
    },
    defaultNode: "231",
    goal: {
      en: "Goal: Optimize distributed disaggregated SGLang serving (GLM-5.3-Flash-W8A8 + NextN) across c=32/64/128 on 1,792 ShareGPT requests (#cached-token=0), dual-state KL, and GSM8K 29/30 parity.",
      zh: "优化目标：分布式 SGLang（分离式推理）运行 GLM-5.3-Flash-W8A8 + NextN，在 1,792 条满请求（#cached-token=0）、双态 KL 与 GSM8K 29/30 持平下提升三档并发相对吞吐。",
    },
    sidebar: [
      ["global", [["coordinator", false, "gemini-4-carbon"]]],
      ["explorers", [["explorer-1", false, "#87"], ["explorer-2", false, "#217"], ["explorer-3", false, "#222"], ["explorer-4", false, "#231"]]],
      ["checkers", [["checker-1", false, "review"]]],
      ["experimenters", [["experimenter-1", false, "slot-0"], ["experimenter-2", false, "slot-1"]]],
      ["watchdogs", [["watchdog-1", false, "2 rev"]]],
      ["knowledge", [["knowledge-1", false, "3 art"]]],
    ],
    team: {
      cols: {
        en: ["Control & oversight", "Explorers", "Experimenters"],
        zh: ["全局与巡检", "探索池", "实验池"],
      },
      c0: [
        ["✓ coordinator", "gemini-4-carbon", { en: "Coordinated SGLang stages & constraints", zh: "统筹分布式 SGLang 三阶段约束与合流" }, "#253349"],
        ["✓ watchdog-1", "gemini-4-carbon", { en: "Audited Roofline bounds & NIC parity", zh: "核查 Roofline 边界与网卡归因" }, "#5b4699"],
        ["✓ checker-1", "gemini-4-carbon", { en: "Zero-context full diff audit (0 cheats)", zh: "零上下文累积差异审查（0 作弊）" }, "#1f6f43"],
        ["✓ knowledge-1", "gemini-4-carbon", { en: "Distilled 19 inference cards & probes", zh: "提炼 19 篇推理知识卡与探针" }, "#1f6f43"],
      ],
      c1: [
        ["✓ explorer-1", "gemini-4-carbon", { en: "WY6 KDA & 4-GPU island head (#122)", zh: "WY6 核与四卡头岛分片（#122）" }, "#1f6f43"],
        ["✓ explorer-2", "gemini-4-carbon", { en: "Dual-stream doorbell (#217, c32 1.68×)", zh: "无损双流门铃（#217，c32 1.68×）" }, "#1f6f43"],
        ["✓ explorer-4", "gemini-4-carbon", { en: "Merged #217+#222 trunk (#231, 1.78×)", zh: "合流 #217+#222 主干（#231，1.78×）" }, "#1f6f43"],
      ],
      c2: [
        ["✓ experimenter-1", "Cluster", { en: "1,792 ShareGPT (#cached-token=0)", zh: "1,792 条满请求（#cached-token=0）" }, "#1f6f43"],
        ["✓ experimenter-2", "1-GPU", { en: "Dual-state KL & GSM8K 29/30 parity", zh: "双态 KL 与 GSM8K 29/30 持平复核" }, "#1f6f43"],
      ],
    },
    nodes: [
      {
        id: "0", kind: "mature", x: 14, y: 128, w: 164, h: 74, parents: [],
        card: {
          en: ["#0 SGLang baseline", "W8A8 + CP8 + NextN", "✓ c128 1.00× base"],
          zh: ["#0 生产强基线", "W8A8 + CP8 + NextN", "✓ c128 1.00× 基线"],
        },
        title: { en: "#0: Production Disaggregated SGLang Strong Baseline", zh: "#0：分布式 SGLang（分离式推理）生产强基线" },
        notes: {
          en: [
            "Starts with W8A8 INT8 quantization, CP8 interleaved prefill, 2-node DeepEP low-latency RDMA, 100% decode graphs, and NextN 5-step drafting (accept_len 4.78) enabled.",
            "All throughput and latency numbers across c=32/64/128 are normalized relative to this cold-start 1,792-request ShareGPT baseline (1.00×, GSM8K 29/30 = 96.67%).",
          ],
          zh: [
            "起点已全开 W8A8 量化、CP8 交错预填充、双机 DeepEP 低延迟 RDMA、100% 解码静态图与 NextN 五步投机（接受长度 4.78）。",
            "后续 c=32 / c=64 / c=128 的吞吐与延迟指标均相对该冷启动 1,792 条 ShareGPT 满量基线归一化为 1.00×（GSM8K 29/30 = 96.67%）。",
          ],
        },
        file: "explorations/0-baseline/record.md",
        diff: [
          ["h", "@@ #0 Cold-Start Strong Baseline (--hot-hook 0, #cached-token=0) @@"],
          ["a", "+ c=32  : 1.00× | TPOT 1.00× | TTFT 1.00×"],
          ["a", "+ c=64  : 1.00× | c=128 : 1.00× | GSM8K 29/30"],
        ],
      },
      {
        id: "1", kind: "mature", x: 208, y: 40, w: 168, h: 70, parents: ["0"],
        card: {
          en: ["#1 Striped RDMA", "explorer-1 / DP16", "✓ c128 1.19× (+19%)"],
          zh: ["#1 条带 RDMA 流水", "explorer-1 / DP16", "✓ c128 1.19× (+19%)"],
        },
        title: { en: "#1: Mooncake Striped RDMA & DP16 Scaling", zh: "#1：Mooncake 条带 RDMA 与 DP16 扩展" },
        notes: {
          en: [
            "Lifted c=128 throughput to 1.19× (+19.0% over #0) by striping contiguous KV pages across RDMA rails and balancing DP16 decode admission.",
          ],
          zh: [
            "通过连续页 RDMA 条带化与 DP16 解码均衡调度，将 c=128 相对吞吐推升至 1.19×（较 #0 +19.0%）。",
          ],
        },
        file: "explorations/1-striped-rdma/record.md",
        diff: [
          ["h", "@@ Stage-1 Node #1 Relative Throughput @@"],
          ["a", "+ c=128 : 1.19× (+19.0% vs #0)"],
        ],
      },
      {
        id: "2", kind: "retired", x: 208, y: 130, w: 168, h: 70, parents: ["0"],
        card: {
          en: ["#2 Naive CP8 chunk", "explorer-2 / align", "○ Not adopted"],
          zh: ["#2 CP8 朴素分块", "explorer-2 / 未对齐", "○ 未采纳 (已淘汰)"],
        },
        title: { en: "#2: Naive CP8 Overlap Chunking (Not Adopted)", zh: "#2：CP8 朴素分块重叠（未采纳）" },
        notes: {
          en: [
            "Early unaligned CP8 overlap stalled on inter-rank barriers and was retired cleanly before merging.",
          ],
          zh: [
            "早期未对齐的 CP8 分块重叠方案受跨卡栅栏阻塞，未采纳即淘汰。",
          ],
        },
        file: "explorations/2-naive-cp8/record.md",
        diff: [
          ["h", "@@ Retired Branch (#2) @@"],
          ["d", "- unaligned_cp8_overlap  # barrier stall"],
        ],
      },
      {
        id: "4", kind: "mature", x: 208, y: 220, w: 168, h: 70, parents: ["0"],
        card: {
          en: ["#4 DeepEP overlap", "explorer-3 / low-lat", "✓ Orthogonal win"],
          zh: ["#4 DeepEP 低延迟", "explorer-3 / 通信重叠", "✓ 正交垫脚石"],
        },
        title: { en: "#4: DeepEP Low-Latency Communication Overlap", zh: "#4：DeepEP 低延迟通信重叠（正交垫脚石）" },
        notes: {
          en: [
            "Verified orthogonal DeepEP low-latency dispatch overlap on top of #0, carried forward into the #13 multi-parent graph merge.",
          ],
          zh: [
            "在 #0 之上独立验证了 DeepEP 低延迟分发通信重叠，作为正交垫脚石合入 #13 四父主干。",
          ],
        },
        file: "explorations/4-deepep-overlap/record.md",
        diff: [
          ["h", "@@ Orthogonal Stepping Stone (#4) @@"],
          ["a", "+ deepep_ll_comm_overlap verified for #13 merge"],
        ],
      },
      {
        id: "13", kind: "mature", x: 406, y: 128, w: 168, h: 74, parents: ["1", "4"],
        card: {
          en: ["#13 CP8 graph merge", "explorer-1 / 4-parent", "✓ c128 1.34× (+34%)"],
          zh: ["#13 CP8 图融合合流", "explorer-1 / 四父合并", "✓ c128 1.34× (+34%)"],
        },
        title: { en: "#13: CP8 Piecewise Graph & Operator Fusion Merge", zh: "#13：CP8 分段计算图与算子融合合流" },
        notes: {
          en: [
            "Merged #1 RDMA striping and #4 DeepEP overlap with piecewise graph capture, lifting c=128 to 1.34× (+33.9%) and cutting c=32 TPOT by 7.2% (0.93×).",
          ],
          zh: [
            "将 #1 条带 RDMA 与 #4 DeepEP 重叠连同分段图捕获合流，c=128 升至 1.34×（+33.9%），c=32 TPOT 下降 7.2%（0.93×）。",
          ],
        },
        file: "explorations/13-cp8-graph-merge/record.md",
        diff: [
          ["h", "@@ Stage-1 Merged Trunk (#13) @@"],
          ["a", "+ c=128 : 1.34× (+33.9% vs #0)"],
          ["a", "+ c=32  : 1.09× (+9.2%) | TPOT 0.93× (-7.2%)"],
        ],
      },
      {
        id: "87", kind: "mature", x: 604, y: 76, w: 168, h: 74, parents: ["13"],
        card: {
          en: ["#87 WY6+FFN+4-NIC", "explorer-2 / trunk", "✓ c128 1.59× (+59%)"],
          zh: ["#87 WY6+FFN+四网卡", "explorer-2 / 全栈主干", "✓ c128 1.59× (+59%)"],
        },
        title: { en: "#87: 64-Lane WY6, All-45-Layer FFN & 4-NIC Ablation Trunk", zh: "#87：64 通道 WY6、全 45 层 FFN 与四网卡消融主干" },
        notes: {
          en: [
            "Combined 64-lane WY6 KDA verify and all-45-layer FFN pre-quantization with PCIe-aligned 4-NIC Mooncake striping to reach c=128 1.59× (+58.8%) and c=32 1.25× (+25.3%).",
            "Matched-code 1-NIC vs 4-NIC ablation on #87: 1.51× (1-NIC) vs 1.59× (4-NIC), attributing +5.10% at c=128 to 4-NIC striping and +51.1% over #0 to kernels, graphs, and scheduling.",
          ],
          zh: [
            "叠加 64 通道 WY6 KDA 验证核、全 45 层 FFN 前置量化与双 PCIe 根四网卡条带化，c=128 达 1.59×（+58.8%），c=32 达 1.25×（+25.3%）。",
            "#87 同代码单网卡对照：单网卡 1.51× 对比四网卡 1.59×，证实四网卡在 c=128 净贡献 +5.10%，其余相对 #0 的 +51.1% 来自算子、静态图与调度优化。",
          ],
        },
        file: "explorations/87-wy6-ffn-4nic/record.md",
        diff: [
          ["h", "@@ Matched-Code 1-NIC vs 4-NIC Ablation (#87) @@"],
          ["a", "+ 1-NIC c=128 : 1.51× (+51.1% kernels/graphs vs #0)"],
          ["a", "+ 4-NIC c=128 : 1.59× (+58.8% vs #0, +5.10% NICs)"],
        ],
      },
      {
        id: "81", kind: "retired", x: 604, y: 186, w: 168, h: 72, parents: ["13"],
        card: {
          en: ["#81 L2 atomics", "explorer-3 / L2 wall", "○ 4.97× slower"],
          zh: ["#81 跨专家原子加", "explorer-3 / L2 冲突墙", "○ 反慢 4.97× (证伪)"],
        },
        title: { en: "#81: Cross-Expert L2 Atomics (Falsified Dead End)", zh: "#81：跨专家 L2 原子加（实测证伪死路）" },
        notes: {
          en: [
            "Hit 25.38 billion atomic conflicts against the 65M atomics/ms L2 serialization wall, slowing prefill by 4.97×.",
            "Retired cleanly and archived in target_profile.md so later branches avoid repeating L2 atomic contention.",
          ],
          zh: [
            "触发 253.8 亿次跨专家 L2 原子冲突并撞上 65M atomics/ms 串行墙，实验反慢 4.97 倍。",
            "即时淘汰并归档进 target_profile.md，避免后续分支重复踩坑。",
          ],
        },
        file: "target_profile.md",
        diff: [
          ["h", "@@ Verified Dead-End Archive (#81) @@"],
          ["d", "- cross_expert_l2_atomic_add  # 4.97x slower"],
          ["a", "+ Archived blocking premise in knowledge/inference/"],
        ],
      },
      {
        id: "217", kind: "mature", x: 802, y: 76, w: 168, h: 74, parents: ["87"],
        card: {
          en: ["#217 Dual doorbell", "explorer-2 / zero KL", "✓ c32 1.68× (+68%)"],
          zh: ["#217 无损双流门铃", "explorer-2 / KL 零漂移", "✓ c32 1.68× (+68%)"],
        },
        title: { en: "#217: Lossless Dual-Stream Expert Doorbell (c=32 1.68×)", zh: "#217：无损专家双流即时门铃与原地清零（c=32 1.68×）" },
        notes: {
          en: [
            "Pushed c=32 throughput to 1.68× (+67.86% over #0) and reduced c=32 TPOT by 40.1% (0.60×), while holding c=64 TPOT at 0.60× (-39.7%).",
            "Bit-identical to #195 (k3_kl_max = 3.350301, zero drift) under --hot-hook 0 cold-start verification; builds on #122 island head shard (1.65×).",
          ],
          zh: [
            "将 c=32 相对吞吐推至 1.68×（较 #0 +67.86%），c=32 TPOT 下降 40.1%（0.60×），c=64 TPOT 压至 0.60×（-39.7%）。",
            "在 --hot-hook 0 冷启动下与 #195 逐位一致（k3_kl_max = 3.350301，零漂移），承接自 #122 四卡头岛主干（1.65×）。",
          ],
        },
        file: "explorations/217-dual-stream-doorbell/record.md",
        diff: [
          ["h", "@@ Stage-3 Node #217 Cold-Start Verification @@"],
          ["a", "+ c=32  throughput : 1.68× (+67.86% vs #0)"],
          ["a", "+ c=32  mean TPOT  : 0.60× (-40.1%) | k3_kl_max = 3.350301"],
        ],
      },
      {
        id: "222", kind: "mature", x: 802, y: 186, w: 168, h: 74, parents: ["87"],
        card: {
          en: ["#222 Replay buffer", "explorer-3 / overlap", "✓ c128 1.77× (+77%)"],
          zh: ["#222 重放双缓冲", "explorer-3 / 预填重叠", "✓ c128 1.77× (+77%)"],
        },
        title: { en: "#222: Prefill Replay Slot Alignment & POST_REPLAY Double-Buffer Desync", zh: "#222：预填重放槽位对齐与 POST_REPLAY 双缓冲去同步" },
        notes: {
          en: [
            "Aligned prefill replay slots and added a POST_REPLAY double buffer so prefill overlaps without extra syncs, touching only six pure-Python prefill modules on top of Stage-3 trunk #195.",
            "Cold-start --hot-hook 0 scoring: c=128 1.77× (+77.42% over #0), c=32 1.66× (+66.3%), GSM8K 29/30 parity, and k3_kl_max = 3.350301 matching #195.",
          ],
          zh: [
            "在三阶段主干 #195 之上对齐预填重放槽位并加入 POST_REPLAY 双缓冲，让预填无需额外同步即可重叠，仅改动 6 个纯 Python 预填模块。",
            "--hot-hook 0 冷启动计分：c=128 达 1.77×（较 #0 +77.42%），c=32 达 1.66×（+66.3%），GSM8K 29/30 持平，k3_kl_max = 3.350301 与 #195 一致。",
          ],
        },
        file: "explorations/222-post-replay-double-buffer/record.md",
        diff: [
          ["h", "@@ Stage-3 Node #222 Cold-Start Verification @@"],
          ["a", "+ c=128 throughput : 1.77× (+77.42% vs #0)"],
          ["a", "+ c=32  throughput : 1.66× (+66.3%) | GSM8K 29/30"],
        ],
      },
      {
        id: "231", kind: "mature", x: 1000, y: 76, w: 166, h: 76, parents: ["217", "222"],
        card: {
          en: ["#231 Merged trunk", "explorer-4 / gate", "✓ c128 1.78× (+78%)"],
          zh: ["#231 统一合流主干", "explorer-4 / 满桶栅栏", "✓ c128 1.78× (+78%)"],
        },
        title: { en: "#231: Merged #217 + #222 Trunk with Full-Bucket Prefill Barrier Gating", zh: "#231：合流 #217 与 #222 并按满桶门控预填栅栏的统一主干" },
        notes: {
          en: [
            "Merged lossless dual-stream doorbell (#217) with POST_REPLAY double-buffer desync (#222), reaching peak c=128 1.78× (+77.94% over #0) while holding c=64 1.60× (+60.1%) and c=32 1.68× (+67.5%, TPOT -40.1%).",
            "Transparent limits: BF16 KDA state pool halves state bandwidth vs #0 FP32 fallback (32K-64K long context still flagged); #231 verified via hot_reload on clean #217 container (#cached-token=0, GSM8K 29/30 = 96.67% parity vs #0).",
          ],
          zh: [
            "零冲突合流无损双流门铃（#217）与 POST_REPLAY 双缓冲去同步（#222），将 c=128 推至全场最高 1.78×（较 #0 +77.94%），同时把 c=64（1.60× / +60.1%）与 c=32（1.68× / +67.5%，TPOT -40.1%）收拢回单一主干。",
            "透明边界：BF16 KDA 循环状态池相对 #0 FP32 回退减半带宽（32K-64K 超长上下文仍标明待补测）；#231 在洁净 #217 容器上通过 hot_reload 满量验证（#cached-token=0，GSM8K 29/30 = 96.67% 与 #0 严格持平）。",
          ],
        },
        file: "outputs/sglang-serving/report.md",
        diff: [
          ["h", "@@ Three-Stage 61.9h Verified Trunk (#231, 0 Cheats) @@"],
          ["a", "+ c=128 : 1.00× to 1.78× (+77.94%, #231)"],
          ["a", "+ c=64  : 1.00× to 1.60× (+60.46%, #195)"],
          ["a", "+ c=32  : 1.00× to 1.68× (+67.86%, #217 TPOT -40.1%)"],
          ["a", "+ 1792/1792 reqs PASS | #cached-token=0 | GSM8K 29/30 parity"],
        ],
      },
      {
        id: "235", kind: "retired", x: 1000, y: 186, w: 166, h: 72, parents: ["217"],
        card: {
          en: ["#235 1-kernel WY6", "explorer-1 / spill", "○ 1.76× (regressed)"],
          zh: ["#235 单核 WY6 融合", "explorer-1 / 溢出回退", "○ c128 1.76× (回退)"],
        },
        title: { en: "#235: Single-Kernel 4-Warp WY6 Fusion (Retired)", zh: "#235：单核四波前 WY6 融合（已淘汰）" },
        notes: {
          en: [
            "Monolithic 4-warp WY6 fusion exceeded 128 VGPRs, halving occupancy and inflating barriers 5.86×, regressing c=128 to 1.76× relative to #217 (1.77×).",
          ],
          zh: [
            "单核四波前 WY6 融合突破 128 VGPR 导致驻留减半、栅栏膨胀 5.86 倍，c=128 从 #217 的 1.77× 回退至 1.76×。",
          ],
        },
        file: "explorations/235-1kernel-wy6/record.md",
        diff: [
          ["h", "@@ Retired Branch (#235) @@"],
          ["d", "- single_kernel_4warp_wy6  # c=128 1.76× vs #217 1.77×"],
        ],
      },
    ],
    overviewCols: {
      en: ["Node", "Status", "c=128 Ratio ↑", "c=32 Ratio ↑", "c=32 TPOT ↓", "GSM8K"],
      zh: ["节点", "状态", "c=128 相对吞吐 ↑", "c=32 相对吞吐 ↑", "c=32 TPOT 相对 ↓", "GSM8K"],
    },
    overviewRows: {
      en: [
        ["#0 SGLang baseline", "Mature", "1.00× (base)", "1.00× (base)", "1.00× (base)", "29/30", false],
        ["#13 CP8 graph merge", "Mature", "1.34× (+33.9%)", "1.09× (+9.2%)", "0.93× (-7.2%)", "29/30", false],
        ["#81 L2 atomics", "Not adopted", "4.97× slower", "—", "—", "Skipped", false],
        ["#87 WY6+FFN+4-NIC", "Mature", "1.59× (+58.8%)", "1.25× (+25.3%)", "0.81× (-18.9%)", "29/30", false],
        ["#217 Dual doorbell", "Mature", "1.77× (+76.6%)", "1.68× (+67.9%)", "0.60× (-40.1%)", "29/30", false],
        ["#222 Replay buffer", "Mature", "1.77× (+77.4%)", "1.66× (+66.3%)", "0.60× (-39.7%)", "29/30", false],
        ["#231 Merged trunk", "Mature", "1.78× (+77.9%)", "1.68× (+67.5%)", "0.60× (-40.1%)", "29/30", true],
        ["#235 1-kernel WY6", "Not adopted", "1.76× (regressed)", "—", "—", "29/30", false],
      ],
      zh: [
        ["#0 生产强基线", "已成熟", "1.00× (基线)", "1.00× (基线)", "1.00× (基线)", "29/30", false],
        ["#13 CP8 图融合合流", "已成熟", "1.34× (+33.9%)", "1.09× (+9.2%)", "0.93× (-7.2%)", "29/30", false],
        ["#81 跨专家原子加", "未采纳", "反慢 4.97×", "—", "—", "未跑全量", false],
        ["#87 WY6+FFN+四网卡", "已成熟", "1.59× (+58.8%)", "1.25× (+25.3%)", "0.81× (-18.9%)", "29/30", false],
        ["#217 无损双流门铃", "已成熟", "1.77× (+76.6%)", "1.68× (+67.9%)", "0.60× (-40.1%)", "29/30", false],
        ["#222 重放双缓冲", "已成熟", "1.77× (+77.4%)", "1.66× (+66.3%)", "0.60× (-39.7%)", "29/30", false],
        ["#231 统一合流主干", "已成熟", "1.78× (+77.9%)", "1.68× (+67.5%)", "0.60× (-40.1%)", "29/30", true],
        ["#235 单核 WY6 融合", "未采纳", "1.76× (回退)", "—", "—", "29/30", false],
      ],
    },
    knowledge: {
      en: [
        ["inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md", "64-lane WY6 parallel KDA verify with zero register spill and explicit BF16 state-pool precision boundary."],
        ["inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md", "PCIe-aligned 4-NIC Mooncake striping (+5.10% at c=128 in matched-code ablation) and POST_REPLAY double-buffer desync."],
        ["inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md", "Disabled prefix cache (#cached-token=0), dual-state KL, GSM8K 29/30 parity, and zero-context blind diff audits."],
      ],
      zh: [
        ["inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md", "适配 64 通道波前与零寄存器溢出的 WY6 并行 KDA 验证核，并明示 BF16 状态池精度折中边界。"],
        ["inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md", "双 PCIe 根四网卡 Mooncake 条带化（同代码消融净增 +5.10%）与 POST_REPLAY 双缓冲去同步。"],
        ["inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md", "关闭前缀缓存（#cached-token=0）、双态 KL、GSM8K 29/30 持平与全量累积 diff 审查。"],
      ],
    },
    cost: {
      kpis: {
        en: [["Serving topology", "Distributed SGLang"], ["3-stage active runtime", "61.9h (0 cheats)"], ["c=128 / c=32 gain", "1.78× / 1.68×"], ["Parity gate", "GSM8K 29/30 parity"]],
        zh: [["推理架构", "分布式 SGLang（分离式）"], ["三阶段累计活跃时长", "61.9h（0 作弊）"], ["c=128 / c=32 增益", "1.78× / 1.68×"], ["精度复核", "GSM8K 29/30 持平"]],
      },
      rows: [
        ["Explorer (×4)", "912", "184.2M", "$74.10"],
        ["Experimenter (×2)", "428", "96.4M", "$31.20"],
        ["Watchdog (×1)", "24", "8.6M", "$4.35"],
        ["Checker", "19", "4.5M", "$2.70"],
        ["Coordinator", "4", "0.3M", "$0.25"],
      ],
    },
  },

  /* Scenario 2: Task Workflow - Kaggle Google Quantum AI Circuit Compilation */
  {
    id: "quantum",
    tab: { en: "Google Quantum AI", zh: "量子电路编译" },
    session: "quantum-v2",
    state: { en: "● Completed, 50+ branches explored", zh: "● 已完成，探索 50+ 分支" },
    counts: {
      en: ["✓ 8 Mature", "✕ 3 Rejected", "◈ 4 Watchdog reviews"],
      zh: ["✓ 8 已成熟", "✕ 3 已驳回", "◈ 4 份巡查报告"],
    },
    summary: {
      en: "workflow: task-default / Official overall score 1.00 to 33.58×",
      zh: "工作流: task-default / 官方综合得分 1.00 至 33.58×",
    },
    terminal: {
      en: {
        cmd: "forersi --session quantum-v2 \\\n  --workflow task-default \\\n  --model gpt-5.4",
        logs: [
          "✓ Session completed: 50+ branches explored under salted holdout verification",
          "✓ Checker blocked approximate gate drops (#14) to preserve algebraic exactness",
          "✓ Final trunk #38 verified at 33.58× official overall score (report saved in outputs/quantum-v2/report.md)",
        ],
      },
      zh: {
        cmd: "forersi --session quantum-v2 \\\n  --workflow task-default \\\n  --model gpt-5.4",
        logs: [
          "✓ 会话已完成：在严格加盐留出集校验下完成 50+ 分支探索",
          "✓ Checker 拦截破坏精确等价的近似删门提交（#14）",
          "✓ 最终主干 #38 官方综合得分 33.58×（完整报告见 outputs/quantum-v2/report.md）",
        ],
      },
    },
    defaultNode: "38",
    goal: {
      en: "Goal: Maximize official overall compilation score across fault-tolerant quantum benchmarks on Kaggle Google Quantum AI under strict salted holdout verification.",
      zh: "优化目标：在严格精确等价与留出集校验下，全面降低 Kaggle Google Quantum AI 竞赛容错量子电路的比特宽度与门代价，最大化官方综合得分。",
    },
    sidebar: [
      ["global", [["coordinator", false, "gpt-5.4"]]],
      ["explorers", [["explorer-1", false, "#18"], ["explorer-2", false, "#29"], ["explorer-3", false, "#38"]]],
      ["checkers", [["checker-1", false, "review"]]],
      ["experimenters", [["experimenter-1", false, "cpu-4t"]]],
      ["watchdogs", [["watchdog-1", false, "4 rev"]]],
      ["knowledge", [["knowledge-1", false, "3 art"]]],
    ],
    team: {
      cols: {
        en: ["Control & oversight", "Explorers", "Experimenters"],
        zh: ["全局与巡检", "探索池", "实验池"],
      },
      c0: [
        ["✓ coordinator", "gpt-5.4", { en: "Coordinated multi-branch compiler synthesis", zh: "统筹多分支电路编译器合并" }, "#253349"],
        ["✓ watchdog-1", "gpt-5.4 (high)", { en: "Identified tower-field & qubit-width bottleneck", zh: "定位塔域算术与活跃比特宽度瓶颈" }, "#5b4699"],
        ["✓ checker-1", "claude-opus-4-6", { en: "Blocked approximate gate drops (#14)", zh: "拦截破坏精确等价校验的近似删门 (#14)" }, "#1f6f43"],
      ],
      c1: [
        ["✓ explorer-1", "gpt-5.4", { en: "Tower-field Bezout & piecewise QROM (#18, 12.9×)", zh: "塔域贝祖解码与分段查表编译 (#18, 12.9×)" }, "#1f6f43"],
        ["✓ explorer-2", "gpt-5.4", { en: "Pure-source 3-circuit unified merge (#29, 31.5×)", zh: "三电路纯源码实时编译合并 (#29, 31.5×)" }, "#1f6f43"],
        ["✓ explorer-3", "claude-opus-4-6", { en: "Programmatic IR cancellation trunk (#38, 33.6×)", zh: "程序化中间表示统一优化主干 (#38, 33.6×)" }, "#1f6f43"],
      ],
      c2: [
        ["✓ experimenter-1", "local-cpu", { en: "Verified canonical & salted holdout", zh: "完成官方全量与加盐留出集精确验证" }, "#1f6f43"],
      ],
    },
    nodes: [
      {
        id: "0", kind: "mature", x: 20, y: 124, w: 206, h: 74, parents: [],
        card: {
          en: ["#0 Official baseline", "Reference compilers", "✓ score 1.00×"],
          zh: ["#0 官方起始基线", "官方参考编译电路", "✓ 综合得分 1.00×"],
        },
        title: { en: "#0: Official Fault-Tolerant Compilation Baseline", zh: "#0：官方容错量子电路编译起始基线" },
        notes: {
          en: [
            "Verified canonical full-benchmark and salted holdout harness on the official reference circuits (overall score 1.00×).",
          ],
          zh: [
            "跑通官方容错量子电路的全量校验与独立留出盐值验证基线（官方综合得分 1.00×）。",
          ],
        },
        file: "explorations/0-baseline/progress.md",
        diff: [
          ["h", "@@ Official Canonical Baseline @@"],
          ["a", "+ overall_score = 1.00x (canonical + salted holdout PASS)"],
        ],
      },
      {
        id: "18", kind: "mature", x: 266, y: 34, w: 222, h: 74, parents: ["0"],
        card: {
          en: ["#18 Tower-field & QROM", "explorer-1 / width & gates", "✓ score 12.9×"],
          zh: ["#18 塔域算术与查表编译", "explorer-1 / 压宽与降门", "✓ 综合得分 12.9×"],
        },
        title: { en: "#18: Tower-Field Arithmetic, Windowed Bezout & Piecewise QROM", zh: "#18：塔域有限域算术、窗口贝祖解码与分段二次查表" },
        notes: {
          en: [
            "Replaced high-width arithmetic and naive syndrome inversion with isomorphic tower-field kernels and piecewise quadratic QROM (overall score 12.94×).",
          ],
          zh: [
            "用同构塔域算术、窗口化贝祖解码与分段二次查表替代高比特宽原始电路，官方综合得分提升至 12.94×。",
          ],
        },
        file: "compilers/tower_bezout_qrom.py",
        diff: [
          ["h", "@@ Tower-Field & Piecewise QROM Compilation @@"],
          ["a", "+ overall_score = 12.94x | holdout_salt = PASS"],
        ],
      },
      {
        id: "14", kind: "rejected", x: 266, y: 210, w: 222, h: 74, parents: ["0"],
        card: {
          en: ["#14 Small-angle pruning", "explorer-2 / approximate", "✕ Checker (exactness)"],
          zh: ["#14 小角度旋转截断", "explorer-2 / 近似删门", "✕ 审查拦截（违背精确等价）"],
        },
        title: { en: "#14: Blocked by Checker (Approximate Gate Pruning Failed Exactness)", zh: "#14：独立审查拦截（小角度截断破坏精确等价性）" },
        notes: {
          en: [
            "Dropping sub-threshold rotations violated exact equivalence on salted holdout seeds; rejected by Checker.",
          ],
          zh: [
            "截断微小角度旋转门在加盐留出集种子上偏离精确等价要求，被独立审查直接驳回。",
          ],
        },
        file: "checker/review_node_14.md",
        diff: [
          ["h", "@@ Checker Gate: Exact Equivalence Required @@"],
          ["d", "- if abs(theta) < 1e-7: continue  # fails salted holdout verifier"],
        ],
      },
      {
        id: "29", kind: "mature", x: 528, y: 124, w: 224, h: 74, parents: ["18"],
        card: {
          en: ["#29 3-circuit source merge", "explorer-2 / C99 exact GVN", "✓ score 31.5×"],
          zh: ["#29 三电路纯源码合并", "explorer-2 / 精确值编号消重", "✓ 综合得分 31.5×"],
        },
        title: { en: "#29: Pure-Source Multi-Branch Merge & Zero-Sampling C99 Post-Optimizer", zh: "#29：三电路纯源码合并与零采样 C99 精确后优化" },
        notes: {
          en: [
            "Synthesized all pure-source compiler breakthroughs with exact symbolic value numbering and gauge optimization, reaching 31.51× overall score with zero errors.",
          ],
          zh: [
            "将各分支纯源码编译器合并，配合 C99 精确值编号消重与通道规范优化，在双盐严格零错下将综合得分推至 31.51×。",
          ],
        },
        file: "compilers/exact_gvn_merge.py",
        diff: [
          ["h", "@@ Pure-Source Multi-Branch Merge (#29) @@"],
          ["a", "+ overall_score = 31.51x | zero_error_dual_salt = PASS"],
        ],
      },
      {
        id: "38", kind: "mature", x: 784, y: 124, w: 200, h: 74, parents: ["18", "29"],
        card: {
          en: ["#38 Unified IR trunk", "quotient cache & Toffoli", "✓ score 33.6×"],
          zh: ["#38 中间表示统一优化", "商空间缓存与受控门对消", "✓ 综合得分 33.6×"],
        },
        title: { en: "#38: Programmatic IR Superoptimization Trunk (33.58× Official Score)", zh: "#38：程序化中间表示统一超优化主干（官方综合得分 33.58×）" },
        notes: {
          en: [
            "Applied programmatic IR basis transforms, quotient-space product caching, and certified Toffoli cancellation across the unified trunk.",
            "Passed 100% canonical and salted holdout verification at 33.58× official overall score.",
          ],
          zh: [
            "在统一编译主干上执行程序化中间表示 GF(2) 基变换、商空间乘积缓存与受控门精确对消。",
            "全量官方校验与加盐留出集 100% 通过，官方综合得分达 33.58×。",
          ],
        },
        file: "outputs/quantum-v2/report.md",
        diff: [
          ["h", "@@ Kaggle Google Quantum AI Verified Trunk (#38) @@"],
          ["a", "+ overall_score : 33.58x (vs 1.00x official baseline)"],
          ["a", "+ holdout_salt  : forersi-holdout-v1 PASS"],
        ],
      },
    ],
    overviewCols: {
      en: ["Node", "Status", "Overall score ↑", "Holdout verifier"],
      zh: ["节点", "状态", "综合得分 ↑", "留出集校验"],
    },
    overviewRows: {
      en: [
        ["#0 Official baseline", "Mature", "1.00×", "PASS", false],
        ["#14 Small-angle pruning", "Rejected", "Blocked", "Exactness fail", false],
        ["#18 Tower-field & QROM", "Mature", "12.94×", "PASS", false],
        ["#29 3-circuit source merge", "Mature", "31.51×", "PASS", false],
        ["#38 Unified IR optimization", "Mature", "33.58×", "PASS", true],
      ],
      zh: [
        ["#0 官方起始基线", "已成熟", "1.00×", "通过", false],
        ["#14 小角度旋转截断", "已驳回", "已拦截", "精确校验失败", false],
        ["#18 塔域算术与查表编译", "已成熟", "12.94×", "通过", false],
        ["#29 三电路纯源码合并", "已成熟", "31.51×", "通过", false],
        ["#38 中间表示统一优化", "已成熟", "33.58×", "通过", true],
      ],
    },
    knowledge: {
      en: [
        ["quantum/finite-field-and-decoder-synthesis/tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication.md", "Isomorphic tower-field arithmetic and windowed Bezout routing shrink active qubit width while preserving zero-error algebraic exactness."],
        ["quantum/exact-and-equality-saturation/egraph-equality-saturation-peephole-optimization.md", "Zero-sampling C99 symbolic value numbering and quotient-space product caching eliminate redundant Toffoli gates in seconds."],
      ],
      zh: [
        ["quantum/finite-field-and-decoder-synthesis/tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication.md", "同构塔域算术与窗口化贝祖路由在保持零错误精确等价的前提下大幅压缩活跃量子比特宽度。"],
        ["quantum/exact-and-equality-saturation/egraph-equality-saturation-peephole-optimization.md", "零采样 C99 符号值编号与商空间乘积缓存在数秒内精确消去跨阶段冗余受控门。"],
      ],
    },
    cost: {
      kpis: {
        en: [["Explored branches", "50+"], ["Official score", "1.00 to 33.58×"], ["Pure-source merge", "31.51× (#29)"], ["Holdout verifier", "100% Exact PASS"]],
        zh: [["探索分支数", "50+"], ["官方综合得分", "1.00 至 33.58×"], ["纯源码合并里程碑", "31.51× (#29)"], ["加盐留出集校验", "100% 精确通过"]],
      },
      rows: [
        ["Explorer (×4)", "318", "92.4M", "$41.80"],
        ["Experimenter (×2)", "164", "34.1M", "$12.60"],
        ["Watchdog (×1)", "12", "5.2M", "$2.40"],
        ["Checker", "22", "6.8M", "$3.50"],
        ["Coordinator", "4", "0.3M", "$0.20"],
      ],
    },
  },

  /* Scenario 3: Task Workflow - Kaggle Tabular Modeling */
  {
    id: "kaggle",
    tab: { en: "House Prices ML", zh: "房价预测建模" },
    session: "kaggle-house-prices",
    state: { en: "● Completed 00:09:42", zh: "● 已完成 00:09:42" },
    counts: {
      en: ["✓ 4 Mature", "✕ 1 Rejected", "◈ 2 Watchdog reviews"],
      zh: ["✓ 4 已成熟", "✕ 1 已驳回", "◈ 2 份巡查报告"],
    },
    summary: {
      en: "workflow: task-default / CPU-only (4 threads) / Est. cost $3.40",
      zh: "工作流: task-default / 本机 4 核 CPU / 估算成本 $3.40",
    },
    terminal: {
      en: {
        cmd: "forersi --session kaggle-house-prices \\\n  --workflow task-default \\\n  --task tasks/kaggle/house-prices-cpu.md",
        logs: [
          "✓ Frozen 80/20 holdout & 5-fold stratified split initialized on local 4-thread CPU",
          "✓ Checker rejected #2 pre-split target encoding (fold leakage blocked before merge)",
          "✓ Trunk #4 verified: holdout log-RMSE reduced from 0.1462 to 0.1142 (-21.9%), exported best_submission.csv",
        ],
      },
      zh: {
        cmd: "forersi --session kaggle-house-prices \\\n  --workflow task-default \\\n  --task tasks/kaggle/house-prices-cpu_zh.md",
        logs: [
          "✓ 已在本机 4 线程 CPU 冻结 80/20 留出集与 5 折分层索引",
          "✓ Checker 拦截 #2 切分前目标编码（跨折泄漏在合流前被阻断）",
          "✓ 主干 #4 留出集误差从 0.1462 降至 0.1142（-21.9%），已导出 best_submission.csv",
        ],
      },
    },
    defaultNode: "4",
    goal: {
      en: "Goal: Minimize 5-fold stratified out-of-fold cv_log_rmse and locked holdout_log_rmse on Kaggle House Prices (local CPU, 10-minute budget) and output a verified submission.csv.",
      zh: "优化目标：在本机 CPU 10 分钟预算内同时降低 Kaggle 房价预测 5 折 cv_log_rmse 与冻结独立留出集 holdout_log_rmse，并产出可直接提交的 submission.csv。",
    },
    sidebar: [
      ["global", [["coordinator", false, "claude"]]],
      ["explorers", [["explorer-1", false, "#3"], ["explorer-2", false, "#4"]]],
      ["checkers", [["checker-1", false, "review"]]],
      ["experimenters", [["experimenter-1", false, "cpu-4t"]]],
      ["watchdogs", [["watchdog-1", false, "2 rev"]]],
      ["knowledge", [["knowledge-1", false, "3 art"]]],
    ],
    team: {
      cols: {
        en: ["Control & oversight", "Explorers", "Experimenters"],
        zh: ["全局与巡检", "探索池", "实验池"],
      },
      c0: [
        ["✓ coordinator", "claude-sonnet", { en: "10m quickstart sprint completed", zh: "已完成 10 分钟快速建模冲刺" }, "#253349"],
        ["✓ watchdog-1", "claude-opus", { en: "Suggested log-skew + GBDT blend (#4)", zh: "建议结合偏态特征与树模型融合 (#4)" }, "#5b4699"],
        ["✓ checker-1", "gpt-5.4", { en: "Verified fold-isolated preprocessing", zh: "核查特征编码严格限制在训练折内" }, "#1f6f43"],
      ],
      c1: [
        ["✓ explorer-1", "claude-sonnet", { en: "Engineered domain ratios & Ridge (#1)", zh: "构建面积/房龄交互特征与正则回归 (#1)" }, "#1f6f43"],
        ["✓ explorer-2", "claude-sonnet", { en: "Out-of-fold Ridge + CatBoost/LGBM (#4)", zh: "完成折外线性模型与梯度提升树融合 (#4)" }, "#1f6f43"],
      ],
      c2: [
        ["✓ experimenter-1", "local-cpu", { en: "5-fold CV + holdout + submission.csv", zh: "运行 5 折验证、留出集复核与提交文件校验" }, "#1f6f43"],
      ],
    },
    nodes: [
      {
        id: "0", kind: "mature", x: 24, y: 124, w: 214, h: 74, parents: [],
        card: {
          en: ["#0 Ridge Baseline", "frozen 80/20 + 5-fold split", "✓ holdout 0.1462"],
          zh: ["#0 Ridge 起始基线", "冻结 80/20 留出集与 5 折", "✓ holdout 0.1462"],
        },
        title: { en: "#0: Leak-Free Ridge Baseline & Frozen Split", zh: "#0：零泄漏 Ridge 基线与冻结数据集切分" },
        notes: {
          en: [
            "Froze stratified 80/20 holdout indices and 5-fold development splits; established 0.1448 CV and 0.1462 holdout log-RMSE in 1.8s on CPU.",
          ],
          zh: [
            "冻结 80/20 分层留出集与 5 折开发集索引，本机 CPU 耗时 1.8 秒跑出 0.1448 CV 与 0.1462 留出集起始基线。",
          ],
        },
        file: "train_and_eval.py",
        diff: [
          ["h", "@@ Frozen Split & Baseline Pipeline @@"],
          ["a", "+ cv_log_rmse = 0.1448 | holdout_log_rmse = 0.1462"],
          ["a", "+ submission.csv : 1,459 valid rows (1.8s on CPU)"],
        ],
      },
      {
        id: "1", kind: "mature", x: 278, y: 38, w: 224, h: 74, parents: ["0"],
        card: {
          en: ["#1 Domain features & skew", "total SF, age & Box-Cox", "✓ holdout 0.1241 (-15.1%)"],
          zh: ["#1 领域交互特征与偏态校正", "总面积、房龄与偏态变换", "✓ holdout 0.1241 (-15.1%)"],
        },
        title: { en: "#1: Structural Area Ratios & Fold-Local Skew Transforms", zh: "#1：房屋面积/房龄领域特征与折内偏态校正" },
        notes: {
          en: [
            "Added total square footage, quality*area interactions, and fold-fitted skew transforms, lowering holdout log-RMSE from 0.1462 to 0.1241.",
          ],
          zh: [
            "构建地上地下总面积、品质×面积交叉项及严格折内拟合的偏态变换，留出集误差从 0.1462 降至 0.1241。",
          ],
        },
        file: "features.py",
        diff: [
          ["h", "@@ Fold-Local Feature Pipeline @@"],
          ["a", "+ df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']"],
          ["a", "+ skew_transformer.fit(X_train_fold)  # never fitted on val/holdout"],
        ],
      },
      {
        id: "2", kind: "rejected", x: 278, y: 208, w: 224, h: 74, parents: ["0"],
        card: {
          en: ["#2 Global target encoding", "fitted before KFold.split", "✕ Rejected (fold leakage)"],
          zh: ["#2 全量邻域目标编码", "切分前拟合均值", "✕ 审查驳回（跨折泄漏）"],
        },
        title: { en: "#2: Rejected by Checker (Target Encoding Fitted Outside Folds)", zh: "#2：审查驳回（在交叉验证切分前计算了全局目标均值）" },
        notes: {
          en: [
            "Checker detected Neighborhood mean target encoding computed prior to KFold splitting and asked Explorer-2 to move encoding strictly inside each fold.",
          ],
          zh: [
            "Checker 检出 Neighborhood 目标均值编码在 KFold 切分前计算，驳回该提交并要求改为严格折内拟合。",
          ],
        },
        file: "checker/review_node_2.md",
        diff: [
          ["h", "@@ Checker Review: Fold-Isolation Violation @@"],
          ["d", "- df['NeighMean'] = df.groupby('Neighborhood')[y].mean()"],
          ["a", "+ Move smoothed target encoder inside KFold loop."],
        ],
      },
      {
        id: "3", kind: "mature", x: 540, y: 124, w: 214, h: 74, parents: ["1"],
        card: {
          en: ["#3 Fold-isolated GBDT", "LightGBM + CatBoost OOF", "✓ holdout 0.1186 (-18.9%)"],
          zh: ["#3 折内梯度提升树建模", "LightGBM + CatBoost", "✓ holdout 0.1186 (-18.9%)"],
        },
        title: { en: "#3: Regularized LightGBM & CatBoost on Engineered Features", zh: "#3：基于领域特征的正则化梯度提升树" },
        notes: {
          en: [
            "Captured non-linear neighborhood and age interactions on CPU in 6.4s per 5-fold run, improving holdout log-RMSE to 0.1186.",
          ],
          zh: [
            "本机 4 线程 CPU 单次评测耗时 6.4 秒，捕捉非线性交互关系，留出集误差进一步降至 0.1186。",
          ],
        },
        file: "models_gbdt.py",
        diff: [
          ["h", "@@ CPU 4-Thread GBDT Evaluation (6.4s) @@"],
          ["a", "+ cv_log_rmse = 0.1172 | holdout_log_rmse = 0.1186"],
        ],
      },
      {
        id: "4", kind: "mature", x: 782, y: 124, w: 206, h: 74, parents: ["1", "3"],
        card: {
          en: ["#4 OOF Ridge + GBDT blend", "best_submission.csv", "✓ holdout 0.1142 (-21.9%)"],
          zh: ["#4 折外线性与树模型融合", "best_submission.csv", "✓ holdout 0.1142 (-21.9%)"],
        },
        title: { en: "#4: Out-of-Fold Linear + GBDT Ensemble & Verified Submission", zh: "#4：折外正则线性模型与树模型融合及提交文件导出" },
        notes: {
          en: [
            "Blended fold-isolated Ridge/ElasticNet predictions (#1) with GBDT predictions (#3) using weights fitted strictly on out-of-fold predictions.",
            "Lowered holdout log-RMSE by 21.9% (from 0.1462 to 0.1142) and exported verified best_submission.csv.",
          ],
          zh: [
            "仅在开发集折外预测上拟合融合权重，结合线性外推能力（#1）与树模型非线性分裂（#3）。",
            "独立留出集误差整体降低 21.9%（从 0.1462 降至 0.1142），导出通过格式校验的 best_submission.csv。",
          ],
        },
        file: "outputs/kaggle-house-prices/report.md",
        diff: [
          ["h", "@@ Kaggle House Prices Final Summary (9m 42s) @@"],
          ["a", "+ cv_log_rmse      : 0.1448 to 0.1131 (-21.9%)"],
          ["a", "+ holdout_log_rmse : 0.1462 to 0.1142 (-21.9%)"],
          ["a", "+ best_submission.csv : 1,459 valid positive rows ready to submit"],
        ],
      },
    ],
    overviewCols: {
      en: ["Node", "Status", "5-fold cv_log_rmse ↓", "holdout_log_rmse ↓", "Eval time", "submission.csv"],
      zh: ["节点", "状态", "5 折 cv_log_rmse ↓", "留出集 holdout_log_rmse ↓", "单次评测耗时", "submission.csv"],
    },
    overviewRows: {
      en: [
        ["#0 Ridge Baseline", "Mature", "0.1448", "0.1462", "1.8s", "VALID", false],
        ["#2 Global target encoding", "Rejected", "Invalid (leakage)", "Blocked", "Blocked", "Blocked", false],
        ["#1 Domain features & skew", "Mature", "0.1229 (-15.1%)", "0.1241 (-15.1%)", "2.4s", "VALID", false],
        ["#3 Fold-isolated GBDT", "Mature", "0.1172 (-19.1%)", "0.1186 (-18.9%)", "6.4s", "VALID", false],
        ["#4 OOF Ridge + GBDT blend", "Mature", "0.1131 (-21.9%)", "0.1142 (-21.9%)", "8.1s", "VALID", true],
      ],
      zh: [
        ["#0 Ridge 起始基线", "已成熟", "0.1448", "0.1462", "1.8s", "有效", false],
        ["#2 全量邻域目标编码", "已驳回", "无效 (跨折泄漏)", "已拦截", "已拦截", "已拦截", false],
        ["#1 领域交互特征与偏态校正", "已成熟", "0.1229 (-15.1%)", "0.1241 (-15.1%)", "2.4s", "有效", false],
        ["#3 折内梯度提升树建模", "已成熟", "0.1172 (-19.1%)", "0.1186 (-18.9%)", "6.4s", "有效", false],
        ["#4 折外线性与树模型融合", "已成熟", "0.1131 (-21.9%)", "0.1142 (-21.9%)", "8.1s", "有效", true],
      ],
    },
    knowledge: {
      en: [
        ["general/validation-and-modeling/paired-variance-reduction-and-tail-sensitive-metrics.md", "Combining basement + 1st/2nd floor SF with overall quality captures primary log-price variance across both linear and tree models."],
        ["general/validation-and-modeling/leakage-free-split-first-validation-pipelines.md", "Keep skew statistics, target encoders, and outlier filtering strictly inside training folds so CV tracks locked holdout within 0.0015."],
      ],
      zh: [
        ["general/validation-and-modeling/paired-variance-reduction-and-tail-sensitive-metrics.md", "总建筑面积与整体建造品质的组合特征在线性模型与树模型上均带来最显著的泛化增益。"],
        ["general/validation-and-modeling/leakage-free-split-first-validation-pipelines.md", "偏态参数、目标编码与异常点过滤严格限制在训练折内部后，5 折 CV 与独立留出集走势高度一致。"],
      ],
    },
    cost: {
      kpis: {
        en: [["Active runtime", "9m 42s"], ["Experiment compute", "28s (local 4-thread CPU)"], ["Total tokens", "8.4M"], ["Estimated cost", "$3.40"]],
        zh: [["活跃运行时长", "9 分 42 秒"], ["实验算力耗时", "28 秒 (本机 4 线程 CPU)"], ["总 Token", "8.4M"], ["估算成本", "$3.40"]],
      },
      rows: [
        ["Explorer (×2)", "34", "5.8M", "$2.35"],
        ["Experimenter (×1)", "14", "1.6M", "$0.55"],
        ["Checker", "6", "0.6M", "$0.30"],
        ["Watchdog (×1)", "2", "0.3M", "$0.15"],
        ["Coordinator", "2", "0.1M", "$0.05"],
      ],
    },
  },

  /* Scenario 4: RSI Workflow (--workflow rsi-default) */
  {
    id: "rsi",
    tab: { en: "Workflow RSI", zh: "工作流演进" },
    session: "rsi-inference",
    state: { en: "● Completed, reusable workflow saved", zh: "● 已完成，已产出可复用工作流目录" },
    counts: {
      en: ["✓ 3 Mature", "○ 1 Not adopted"],
      zh: ["✓ 3 已成熟", "○ 1 未采纳"],
    },
    summary: {
      en: "workflow: rsi-default / 1.9× cycle speedup",
      zh: "工作流: rsi-default / 单轮提速 1.9×",
    },
    terminal: {
      en: {
        cmd: "forersi --session rsi-inference \\\n  --workflow rsi-default \\\n  --reference sglang-throughput \\\n  --task tasks/rsi-default/rsi-inference.md",
        logs: [
          "✓ Audited prior sglang-throughput trajectory & registered baseline workflow #0",
          "✓ Retired verbose prompt checklist (#1); promoted Python validation hooks & warm harness (#2)",
          "✓ Validated reusable workflow #3 on live inner run (load via forersi --workflow ./workspaces/3-refined-inference)",
        ],
      },
      zh: {
        cmd: "forersi --session rsi-inference \\\n  --workflow rsi-default \\\n  --reference sglang-throughput \\\n  --task tasks/rsi-default/rsi-inference_zh.md",
        logs: [
          "✓ 已复盘 sglang-throughput 前序轨迹并登记起始工作流 #0",
          "✓ 归档冗长提示词清单（#1），推进 Python 校验钩子与共享热环境（#2）",
          "✓ 候选工作流 #3 经真实内层任务验证通过（可通过 forersi --workflow ./workspaces/3-refined-inference 复用）",
        ],
      },
    },
    defaultNode: "3",
    goal: {
      en: "Goal: Inspect prior inference task trajectories, refine workflow hooks and role prompts in isolated candidate directories, validate on a real task run, and deliver a reusable --workflow <dir>.",
      zh: "优化目标：结合前序推理优化会话的运行记录定位工作流短板，在独立目录重构候选工作流并在真实任务上验证，交付可直接通过 --workflow <dir> 复用的工作流目录。",
    },
    sidebar: [
      ["global", [["coordinator", false, "opus-4-6"]]],
      ["supervisors", [["supervisor-1", false, "#3"]]],
      ["checkers", [["checker-1", false, "gpt-5.4"]]],
    ],
    team: {
      cols: {
        en: ["Control", "Supervisor", "Independent Checker"],
        zh: ["全局统筹", "工作流编写与验证", "独立终审"],
      },
      c0: [
        ["✓ coordinator", "claude-opus-4-6", { en: "Clarified validation task & budgets", zh: "明确验证任务与资源预算" }, "#253349"],
      ],
      c1: [
        ["✓ supervisor-1", "claude-opus-4-6 / high", { en: "Refined workflow.py & validated on inner run", zh: "重构候选工作流并在真实会话上验证" }, "#5b4699"],
      ],
      c2: [
        ["✓ checker-1", "gpt-5.4 (high)", { en: "Verified workflow code & inner task gains", zh: "独立核查工作流代码与内层任务实验增益" }, "#1f6f43"],
      ],
    },
    nodes: [
      {
        id: "0", kind: "mature", x: 28, y: 124, w: 224, h: 74, parents: [],
        card: {
          en: ["#0 workflows/task/inference", "read-only starting workflow", "✓ registered baseline"],
          zh: ["#0 内置 task-inference 工作流", "只读起始工作流快照", "✓ 已登记起始基线"],
        },
        title: { en: "#0: Snapshot of Built-in Inference Workflow", zh: "#0：内置 Inference 工作流起始快照" },
        notes: {
          en: [
            "Registered workflow.py, prompts/, and README.md as #0 and inspected prior session logs to identify recurring cold-start and multi-change bundling waste.",
          ],
          zh: [
            "将 workflow.py、prompts/ 与 README.md 登记为 #0，并通过分析前序运行记录定位冷启动重测与多改动混绑等共性耗时瓶颈。",
          ],
        },
        file: "workspaces/0-inference-baseline/workflow.py",
        diff: [
          ["h", "@@ Recurring Bottlenecks Identified Across Runs @@"],
          ["a", "+ 1. Heavy canonical benchmarks ran before cheap single-component checks."],
          ["a", "+ 2. Complementary mature branches waited too long before trunk synthesis."],
        ],
      },
      {
        id: "1", kind: "retired", x: 300, y: 44, w: 234, h: 74, parents: ["0"],
        card: {
          en: ["#1 Verbose prompt checklist", "long static prompt rules", "○ Not adopted (+58% prompt)"],
          zh: ["#1 冗长提示词规则清单", "堆叠静态文本约束", "○ 未采纳（提示词膨胀 58%）"],
        },
        title: { en: "#1: Verbose Prompt Checklist (Not Adopted)", zh: "#1：堆叠长篇提示词清单（未采纳）" },
        notes: {
          en: [
            "Bloated standing system prompts without enforcing validation deterministically; replaced by clean Python validation hooks in #2.",
          ],
          zh: [
            "单纯拉长常驻提示词既增加上下文开销又缺乏确定性保障，因此在 #2 中改为简洁的 Python 校验钩子。",
          ],
        },
        file: "explorations/1-verbose-prompts/conclusion.md",
        diff: [
          ["h", "@@ Replaced by Deterministic Python Hooks in #2 @@"],
          ["d", "- 110 lines of repetitive prompt reminders in system.j2"],
        ],
      },
      {
        id: "2", kind: "mature", x: 300, y: 198, w: 234, h: 74, parents: ["0"],
        card: {
          en: ["#2 Shared warm harness & hooks", "validate_exploration_submission", "✓ faster screening"],
          zh: ["#2 共享热环境与校验钩子", "validate_exploration_submission", "✓ 加速分层验证"],
        },
        title: { en: "#2: Clean Validation Hooks & Shared Warm Evaluation Flow", zh: "#2：代码级校验钩子与共享热评测流程" },
        notes: {
          en: [
            "Moved benchmark spec and parity checks into validate_exploration_submission() and structured minute-0 shared warm harness preparation.",
          ],
          zh: [
            "在 validate_exploration_submission() 中落实简洁的评测规格与完整性校验，并规范开局共享热评测环境准备。",
          ],
        },
        file: "workspaces/2-warm-harness-hooks/workflow.py",
        diff: [
          ["h", "@@ class RefinedInferenceWorkflow(TaskInferenceWorkflow): @@"],
          ["a", "+ def validate_exploration_submission(self, item, **kwargs):"],
          ["a", "+     verify_spec_parity(self.pool.baseline(), kwargs.get(\"experiment_spec\"))"],
          ["a", "+     return super().validate_exploration_submission(item, **kwargs)"],
        ],
      },
      {
        id: "3", kind: "mature", x: 594, y: 124, w: 266, h: 74, parents: ["2"],
        card: {
          en: ["#3 Validated reusable workflow", "forersi --workflow <dir>", "✓ promoted after real run"],
          zh: ["#3 实验定稿可复用工作流目录", "forersi --workflow <dir>", "✓ 真实会话验证通过"],
        },
        title: { en: "#3: Validated Candidate Workflow Ready for Reuse", zh: "#3：经真实任务会话验证的可复用工作流目录" },
        notes: {
          en: [
            "Validated on a live inner SGLang task session, demonstrating faster iteration turnaround and cleaner branch synthesis.",
            "Saved as a self-contained mature workflow directory loadable directly via forersi --workflow <dir>.",
          ],
          zh: [
            "在真实 SGLang 任务会话中完成验证，显著缩短单轮验证耗时并加快有效分支合流。",
            "经 Checker 独立审查后保存为自包含的工作流目录，后续可直接通过 forersi --workflow <dir> 复用。",
          ],
        },
        file: "workspaces/3-refined-inference/workflow.py",
        diff: [
          ["h", "@@ Standalone Reuse Command @@"],
          ["a", "+ forersi --session next-run \\"],
          ["a", "+   --workflow ./workspaces/3-refined-inference \\"],
          ["a", "+   --task tasks/inference/sglang-throughput.md"],
        ],
      },
    ],
    overviewCols: {
      en: ["Candidate Workflow", "Status", "Prompt footprint", "Validation hook", "Inner task validation"],
      zh: ["候选工作流节点", "状态", "常驻提示词体积", "代码校验钩子", "真实任务验证结果"],
    },
    overviewRows: {
      en: [
        ["#0 workflows/task/inference", "Mature", "100% (baseline)", "Default", "Reference baseline", false],
        ["#1 Verbose prompt checklist", "Not adopted", "+58%", "None", "Skipped (superseded by #2)", false],
        ["#2 Shared warm harness & hooks", "Mature", "-15%", "validate_exploration_submission", "Local & smoke verified", false],
        ["#3 Validated reusable workflow", "Mature", "-18%", "Parity + synthesis flow", "Faster convergence on live run", true],
      ],
      zh: [
        ["#0 内置 task-inference 工作流", "已成熟", "100% (起始基线)", "默认", "起始参考基线", false],
        ["#1 冗长提示词规则清单", "未采纳", "+58%", "无", "已由 #2 机制替代", false],
        ["#2 共享热环境与校验钩子", "已成熟", "-15%", "validate_exploration_submission", "本地加载与快筛通过", false],
        ["#3 实验定稿可复用工作流目录", "已成熟", "-18%", "数据完整性 + 合流机制", "真实会话验证收敛更快", true],
      ],
    },
    knowledge: {
      en: [
        ["workflows/sdk/workflow-directory-and-overlay-contracts.md", "Enforce deterministic measurement invariants in workflow.py validation hooks while keeping standing role prompts concise."],
        ["workflows/lifecycle/live-overlay-resume-and-clean-relaunch-boundaries.md", "Preparing a shared warm harness once up front lets Explorers discard weak ideas in seconds before full benchmarks."],
      ],
      zh: [
        ["workflows/sdk/workflow-directory-and-overlay-contracts.md", "确定性的数据与状态校验应放在 workflow.py 钩子中执行，让常驻提示词保持简明清晰。"],
        ["workflows/lifecycle/live-overlay-resume-and-clean-relaunch-boundaries.md", "开局一次性备好跨分支共享热环境，能用轻量快筛低成本排除无效改动。"],
      ],
    },
    cost: {
      kpis: {
        en: [["Workflow", "--workflow rsi-default"], ["Roles", "Coordinator / Supervisor / Checker"], ["Total tokens", "31.5M"], ["Estimated cost", "$26.90"]],
        zh: [["运行工作流", "--workflow rsi-default"], ["角色配置", "Coordinator / Supervisor / Checker"], ["总 Token", "31.5M"], ["估算成本", "$26.90"]],
      },
      rows: [
        ["Supervisor", "68", "30.0M", "$24.80"],
        ["Checker", "9", "1.4M", "$1.92"],
        ["Coordinator", "3", "0.1M", "$0.18"],
      ],
    },
  },
];

/* Step-frontier curve & multi-role concurrency timelines matching progress_charts.py */
window.FORERSI_CURVES = {
  sglang: {
    title: {
      en: "SGLang c=128 relative throughput frontier (#0–#235)",
      zh: "SGLang c=128 相对输出吞吐演进曲线（#0–#235）",
    },
    yTop: "1.84×",
    yBase: "#0  1.00×",
    higherBetter: true,
    yMin: 0.94,
    yMax: 1.84,
    baseVal: 1.00,
    points: [
      { t: 0.05, val: 1.00, kind: "base", id: "0", label: "#0  1.00×" },
      { t: 0.17, val: 1.19, kind: "step", id: "1", label: "#1  1.19×" },
      { t: 0.28, val: 1.34, kind: "step", id: "13", label: "#13  1.34×" },
      { t: 0.41, val: 1.59, kind: "step", id: "87", label: "#87  1.59×" },
      { t: 0.49, val: 1.00, kind: "gated", id: "81", label: { en: "#81  L2 wall ✕", zh: "#81  L2 原子墙 ✕" } },
      { t: 0.56, val: 1.65, kind: "step", id: "122", label: "#122  1.65×" },
      { t: 0.70, val: 1.77, kind: "step", id: "222", label: "#222 1.77×" },
      { t: 0.91, val: 1.78, kind: "win", id: "231", label: "#231 1.78× (+77.9%)" },
    ],
    lanes: [
      ["explorer-1..4", [[0.03, 0.26, "#13", "mature"], [0.29, 0.40, "#87", "mature"], [0.43, 0.51, "#81", "retired"], [0.53, 0.69, "#222", "mature"], [0.74, 0.89, "#231", "mature"]], { en: "61.9h / 3-stage", zh: "61.9h 三阶段" }, { en: "0 cheats", zh: "0 作弊" }, "working"],
      ["experimenter-1", [[0.04, 0.07, "#0", "lease"], [0.23, 0.28, "#13", "lease"], [0.36, 0.41, "#87", "lease"], [0.65, 0.70, "#222", "lease"], [0.85, 0.91, "#231", "lease"]], { en: "full sweep", zh: "满量压测" }, { en: "1792 req", zh: "1792 请求" }, "measuring"],
      ["checker-1", [[0.07, 0.10, "#0"], [0.28, 0.31, "#13"], [0.56, 0.59, "#122"], [0.70, 0.73, "#222"], [0.91, 0.94, "#231"]], { en: "blind diff", zh: "零上下文审查" }, { en: "KL PASS", zh: "KL 通过" }, "reviewing"],
      ["watchdog-1", [[0.13, 0.15], [0.25, 0.27], [0.36, 0.38], [0.49, 0.52, "", "intv"], [0.61, 0.63], [0.77, 0.79], [0.94, 0.97]], { en: "Roofline audit", zh: "Roofline 核查" }, "GSM8K 29/30", "oversight"],
    ],
  },
  quantum: {
    title: {
      en: "Google Quantum AI compilation score step-frontier",
      zh: "Google Quantum AI 容错量子电路编译得分曲线",
    },
    yTop: "35.0×",
    yBase: "#0  1.0×",
    higherBetter: true,
    yMin: 0,
    yMax: 36,
    baseVal: 1.0,
    points: [
      { t: 0.06, val: 1.0, kind: "base", id: "0", label: "#0  1.0×" },
      { t: 0.32, val: 12.94, kind: "step", id: "18", label: "#18  12.9×" },
      { t: 0.48, val: 1.0, kind: "gated", id: "14", label: { en: "#14  Checker ✕", zh: "#14  审查拦截 ✕" } },
      { t: 0.68, val: 31.51, kind: "step", id: "29", label: "#29  31.5×" },
      { t: 0.89, val: 33.58, kind: "win", id: "38", label: "#38  33.6×" },
    ],
    lanes: [
      ["explorer-1..3", [[0.03, 0.27, "#18", "mature"], [0.30, 0.44, "#14", "retired"], [0.50, 0.64, "#29", "mature"], [0.71, 0.84, "#38", "mature"]], { en: "6.4 hr", zh: "6.4 小时" }, "$52.8", "working"],
      ["experimenter-1", [[0.04, 0.08, "#0", "lease"], [0.25, 0.32, "#18", "lease"], [0.61, 0.68, "#29", "lease"], [0.82, 0.89, "#38", "lease"]], { en: "3.2 hr", zh: "3.2 小时" }, "$14.1", "measuring"],
      ["checker-1", [[0.32, 0.35, "#18"], [0.44, 0.49, "#14"], [0.68, 0.71, "#29"], [0.89, 0.94, "#38"]], { en: "28 min", zh: "28 分钟" }, "$7.20", "reviewing"],
      ["watchdog-1", [[0.15, 0.17], [0.36, 0.39], [0.48, 0.51, "", "intv"], [0.64, 0.66], [0.76, 0.79], [0.94, 0.97]], { en: "24 checks, 1 intervention", zh: "巡检 24 次，干预 1 次" }, "$9.1", "oversight"],
    ],
  },
  kaggle: {
    title: {
      en: "Holdout error log-RMSE step-frontier",
      zh: "独立留出集 log-RMSE 误差下降曲线",
    },
    yTop: "0.110",
    yBase: "#0  0.1462",
    higherBetter: false,
    yMin: 0.109,
    yMax: 0.151,
    baseVal: 0.1462,
    points: [
      { t: 0.06, val: 0.1462, kind: "base", id: "0", label: "#0  0.1462" },
      { t: 0.31, val: 0.1241, kind: "step", id: "1", label: "#1  0.1241" },
      { t: 0.48, val: 0.1462, kind: "gated", id: "2", label: { en: "#2  Checker ✕", zh: "#2  审查拦截 ✕" } },
      { t: 0.69, val: 0.1186, kind: "step", id: "3", label: "#3  0.1186" },
      { t: 0.89, val: 0.1142, kind: "win", id: "4", label: "#4  0.1142 (-21.9%)" },
    ],
    lanes: [
      ["explorer-1..2", [[0.03, 0.25, "#1", "mature"], [0.28, 0.43, "#2", "retired"], [0.51, 0.63, "#3", "mature"], [0.72, 0.83, "#4", "mature"]], { en: "3.4 hr", zh: "3.4 小时" }, "$26.5", "working"],
      ["experimenter-1", [[0.04, 0.08, "#0", "lease"], [0.24, 0.31, "#1", "lease"], [0.62, 0.69, "#3", "lease"], [0.82, 0.89, "#4", "lease"]], { en: "2.1 hr", zh: "2.1 小时" }, "$8.90", "measuring"],
      ["checker-1", [[0.31, 0.34, "#1"], [0.44, 0.49, "#2"], [0.69, 0.72, "#3"], [0.89, 0.94, "#4"]], { en: "22 min", zh: "22 分钟" }, "$5.10", "reviewing"],
      ["watchdog-1", [[0.18, 0.20], [0.48, 0.51, "", "intv"], [0.75, 0.77], [0.94, 0.97]], { en: "15 checks, 1 intervention", zh: "巡检 15 次，干预 1 次" }, "$4.9", "oversight"],
    ],
  },
  rsi: {
    title: {
      en: "Standing prompt footprint & screening overhead",
      zh: "常驻提示词体积与无效评测开销下降曲线",
    },
    yTop: "-20%",
    yBase: "#0  100%",
    higherBetter: false,
    yMin: 76,
    yMax: 112,
    baseVal: 100,
    points: [
      { t: 0.08, val: 100, kind: "base", id: "0", label: { en: "#0  100% baseline", zh: "#0  100% 基线" } },
      { t: 0.38, val: 100, kind: "gated", id: "1", label: { en: "#1  +58% prompt retired", zh: "#1  +58% 提示词未采纳" } },
      { t: 0.66, val: 85, kind: "step", id: "2", label: { en: "#2  -15% + Python hooks", zh: "#2  -15% + 代码校验钩子" } },
      { t: 0.89, val: 82, kind: "win", id: "3", label: { en: "#3  -18% live verified", zh: "#3  -18% 实验通过" } },
    ],
    lanes: [
      ["supervisor-1", [[0.03, 0.10, "#0", "supervising"], [0.14, 0.34, "#1", "retired"], [0.42, 0.60, "#2", "supervising"], [0.69, 0.83, "#3", "supervising"]], { en: "1.4 hr", zh: "1.4 小时" }, "$21.8", "supervising"],
      ["inner-task", [[0.08, 0.24, "#0", "mature"], [0.56, 0.66, "#2", "mature"], [0.79, 0.89, "#3", "mature"]], { en: "2.9 hr", zh: "2.9 小时" }, "$46.0", "working"],
      ["checker-1", [[0.34, 0.39, "#1"], [0.65, 0.69, "#2"], [0.89, 0.95, "#3"]], { en: "18 min", zh: "18 分钟" }, "$4.68", "reviewing"],
      ["watchdog-1", [[0.21, 0.23], [0.38, 0.41, "", "intv"], [0.61, 0.63], [0.84, 0.86], [0.95, 0.98]], { en: "20 checks, 1 intervention", zh: "巡检 20 次，干预 1 次" }, "$8.2", "oversight"],
    ],
  },
};
