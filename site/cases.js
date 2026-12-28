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
    wtSbMeta: "24×C500X 1P2D, isolated branches",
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
      "Isolated Git worktrees, read-only evaluator harnesses, and cross-family blind reviews ensure every promoted speedup holds on cold starts.",
    tr1Tag: "SGLang / GLM-5.3-Flash (24×C500X 1P2D)",
    tr1Title: "1P2D serving",
    tr1Delta: "+77.4%",
    tr1Sub: "3633.5 to 6446.3 tok/s",
    tr1B0: "#0 W8A8 + CP8 + NextN",
    tr1B1: "#184 WY6 + 45-FFN + 4-NIC",
    tr1B2: "#209 MX1 island + int64",
    tr1B3: "#73 POST_REPLAY (c=128)",
    tr1Note: "c=32 #69: 3052.8 tok/s (+67.9%, TPOT 8.96ms)",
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
    d5Desc: "53 nine-section cards & runnable probes across 4 domains.",
    qCpu: "House Prices (CPU)",
    qInf: "SGLang Inference",
    qRsi: "Workflow RSI",
    qSess: "SSH & Migration",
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
        summary: "Run the bundled CPU dataset directly with task-default (omit --workflow for default rsi-default supervision):",
        code:
`# Built-in CPU dataset (no GPU/signup)
forersi --session house-prices \\
  --workflow task-default \\
  --task house-prices-cpu`,
      },
      inference: {
        summary: "Launch an SGLang throughput & P95 interactivity optimization session on GPU:",
        code:
`# Co-optimize BF16 throughput & P95 interactivity across c1 and c16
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
      "模型权重保持固定不变，ForeRSI 在隔离的 Git 工作树里协同本机 Claude Code、Codex、Antigravity 与 Pi 组成研发团队。成员自动深读一手源码、跑真机基准、过跨家族盲审，并持续演进任务代码、Python 工作流与基础设施。",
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
    wtSbMeta: "24×C500X 1P2D，隔离分支",
    sbMeta: "隔离工作区",
    tabDag: "探索图",
    tabCurve: "进展曲线",
    tabTeam: "Agent 团队",
    tabOverview: "概览",
    tabKnowledge: "知识",
    tabCost: "成本与用量",
    wd1: "◈ 巡查报告 #1 / 阶段进展审视",
    wd2: "◈ 巡查报告 #2 / 主干合流建议",
    whyTitle: "经真机与盲审核验的硬核实证",
    whyDesc:
      "隔离 Git 工作树、只读评测锁与跨模型家族零上下文盲审，确保每一项晋升收益都在冷启动满量压测下成立。",
    tr1Tag: "SGLang / GLM-5.3-Flash (沐曦 24×C500X 1P2D)",
    tr1Title: "1P2D 推理吞吐",
    tr1Delta: "+77.4%",
    tr1Sub: "3633.5 至 6446.3 tok/s",
    tr1B0: "#0 W8A8 + CP8 + NextN 强基线",
    tr1B1: "#184 WY6 + 全 FFN + 四网卡",
    tr1B2: "#209 MX1 头岛 + int64",
    tr1B3: "#73 POST_REPLAY (c=128)",
    tr1Note: "c=32 #69：3052.8 tok/s（+67.9%，TPOT 8.96ms）",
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
    d5Desc: "四大领域 53 篇九小节知识卡与可运行验证探针。",
    qCpu: "本地 CPU 房价预测",
    qInf: "SGLang 推理优化",
    qRsi: "工作流演进",
    qSess: "SSH 与跨机迁移",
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
        summary: "用 task-default 单层直跑内置 Ames 数据集（省略 --workflow 则启用默认 rsi-default 外层监督）：",
        code:
`# 内置 CPU 数据集，免 GPU 与注册
forersi --session house-prices \\
  --workflow task-default \\
  --task house-prices-cpu_zh`,
      },
      inference: {
        summary: "在 GPU 环境启动 SGLang 推理吞吐与流式尾延迟优化工作流：",
        code:
`# 协同优化并发 1 与并发 16 下的 BF16 吞吐量与 P95 交互速度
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
    run2: "● Running 24×C500X",
    run3: "● Verified 24 mature",
    cmd: "forersi --session muxi-1p2d-glm53 \\\n  --workflow task-inference \\\n  --knowledge general --knowledge inference \\\n  --task tasks/inference/sglang-throughput.md",
    logs: [
      "✓ Mounted knowledge/{general,inference} (37 cards + probes) & read-only eval locks",
      "✓ Cold-start baseline #0: c=32 1818.7 / c=64 2978.6 / c=128 3633.5 tok/s (W8A8 + CP8 + NextN)",
      "✓ Cold-start --hot-hook 0 sweeps ready (1792 reqs, #cached-token=0), opening Work progress…",
    ],
    tabExp: "Exploration graph",
    tabCurve: "Progress curve",
    tabTeam: "Agent team",
    dTabs: ["Overview", "Node #73", "Knowledge (3)", "Cost & usage"],
    mhA: ["✓ 1 Mature", "● 3 Experimenting", "○ 0 Not adopted", "24×C500X 1P2D / --hot-hook 0 / 1792 reqs"],
    mhB: ["✓ 18 Mature", "● 1 Experimenting", "○ 1 Retired", "24×C500X 1P2D / GSM8K 100% / KL PASS"],
    mhC: ["✓ 24 Mature", "● 1 Experimenting", "○ 1 Retired", "24×C500X 1P2D / 0 cheated nodes"],
    wd1: "◈ Watchdog #1 / Roofline & NIC check",
    wd2: "◈ Watchdog #2 / Cold-start parity audit",
    nodes: [
      ["#0 Production baseline", "W8A8 + CP8 + NextN 4.78", "✓ c128 3633.5 tok/s"],
      ["#184 WY6 + 45-FFN + 4-NIC", "explorer-1 / full-stack", "✓ c128 5770.3 (+58.8%)"],
      ["#181 Cross-expert atomics", "explorer-3 / L2 contention", "○ 4.97× slower (retired)"],
      ["#69 Dual-stream doorbell", "explorer-2 / zero KL drift", "✓ c32 3052.8 (+67.9%)"],
      ["#209 MX1 island + int64", "explorer-1 / 4-GPU head", "✓ c128 6006.1 (+65.3%)"],
      ["#73 POST_REPLAY trunk", "explorer-4 / double-buf", "✓ c128 6446.3 (+77.4%)"],
    ],
    goal: "Goal: Optimize GLM-5.3-Flash-W8A8 + NextN on 24x MetaX C500X (1P2D SGLang) under clean --hot-hook 0 cold starts, 1792 full ShareGPT requests (#cached-token=0), dual-state KL, and GSM8K 100%.",
    cols: ["Node", "Status", "c=128 tok/s ↑", "c=32 tok/s ↑", "Key latency", "Parity"],
    rows: [
      ["#0 Production baseline", "Mature", "3633.5", "1818.7", "TPOT 14.95 ms", "PASS", 5.6],
      ["#184 WY6 + 45-FFN + 4-NIC", "Mature", "5770.3 (+58.8%)", "—", "—", "PASS", 8.2],
      ["#209 MX1 island + int64", "Mature", "6006.1 (+65.3%)", "2556.0 (+40.5%)", "—", "PASS", 11.6],
      ["#69 Dual-stream doorbell", "Mature", "—", "3052.8 (+67.9%)", "TPOT 8.96 ms", "PASS", 12.6],
      ["#73 POST_REPLAY trunk", "Mature", "6446.3 (+77.4%)", "—", "TTFT 4905.9 ms", "PASS", 15.8],
    ],
    tCols: ["Control & oversight", "Explorers", "Experimenters"],
    team: [
      ["✓ coordinator", "gpt-5.4", "Coordinating 1P2D stages & constraints", "#cbd5e1"],
      ["● watchdog-1", "gpt-5.4 (high)", "Auditing Roofline bounds & queue health", "#a78bfa"],
      ["✓ checker-1", "gemini-4-neon (high)", "Zero-context cumulative diff blind review", "#52b788"],
      ["✓ knowledge-1", "gpt-5.4", "Curated 19 inference cards & verify probes", "#52b788"],
      ["✓ explorer-1", "gpt-5.4", "64-lane WY6 & 4-GPU MX1 island shard", "#52b788"],
      ["✓ explorer-2", "gpt-5.4", "Dual-stream doorbell (#69, TPOT 8.96 ms)", "#52b788"],
      ["✓ explorer-4", "gemini-4-neon (high)", "POST_REPLAY double-buffer trunk (#73)", "#52b788"],
      ["● experimenter-1", "24×C500X 1P2D", "Cold-start --hot-hook 0 (1792 reqs)", "#60a5fa"],
      ["✓ experimenter-2", "1-GPU probe", "Dual-state KL & GSM8K 100% parity", "#52b788"],
    ],
    kb: [
      ["inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md", "64-lane WY6 parallel KDA verify with zero register spill and explicit BF16 state-pool boundary notes."],
      ["inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md", "PCIe-root-aligned 4-NIC Mooncake striping adds +279.8 tok/s (+5.10%) in matched-code 1-NIC vs 4-NIC ablation."],
      ["inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md", "Cold-start --hot-hook 0, --disable-radix-cache (#cached-token=0), KL, GSM8K 100%, and retokenized parity block reward hacking."],
    ],
  },
  zh: {
    wp: "工作进展",
    term: "终端",
    run1: "● 正在启动 00:00:04",
    run2: "● 运行中 24×C500X",
    run3: "● 已核验 24 成熟节点",
    cmd: "forersi --session muxi-1p2d-glm53 \\\n  --workflow task-inference \\\n  --knowledge general --knowledge inference \\\n  --task tasks/inference/sglang-throughput_zh.md",
    logs: [
      "✓ 已挂载 knowledge/{general,inference}（37 篇知识卡与探针）及只读评测锁",
      "✓ 冷启动强基线 #0：c=32 1818.7 / c=64 2978.6 / c=128 3633.5 tok/s（W8A8 + CP8 + NextN）",
      "✓ --hot-hook 0 满量冷启动压测就绪（1792 请求，#cached-token=0），打开工作进展…",
    ],
    tabExp: "探索图",
    tabCurve: "进展曲线",
    tabTeam: "Agent 团队",
    dTabs: ["概览", "节点 #73", "知识 (3)", "成本与用量"],
    mhA: ["✓ 1 已成熟", "● 3 实验中", "○ 0 未采纳", "24×C500X 1P2D / --hot-hook 0 / 1792 请求"],
    mhB: ["✓ 18 已成熟", "● 1 实验中", "○ 1 已证伪", "24×C500X 1P2D / GSM8K 100% / KL 通过"],
    mhC: ["✓ 24 已成熟", "● 1 实验中", "○ 1 已证伪", "24×C500X 1P2D / 作弊节点 0 个"],
    wd1: "◈ 巡查报告 #1 / Roofline 与网卡对账",
    wd2: "◈ 巡查报告 #2 / 冷启动一致性复核",
    nodes: [
      ["#0 原版生产强基线", "W8A8 + CP8 + NextN 4.78", "✓ c128 3633.5 tok/s"],
      ["#184 WY6 + 全 FFN + 四网卡", "explorer-1 / 全栈合流", "✓ c128 5770.3 (+58.8%)"],
      ["#181 跨专家 L2 原子加", "explorer-3 / 原子冲突墙", "○ 反慢 4.97×（已证伪）"],
      ["#69 无损双流即时门铃", "explorer-2 / KL 零漂移", "✓ c32 3052.8 (+67.9%)"],
      ["#209 MX1 岛分片 + int64", "explorer-1 / 四卡词头", "✓ c128 6006.1 (+65.3%)"],
      ["#73 POST_REPLAY 双缓冲", "explorer-4 / 去同步主干", "✓ c128 6446.3 (+77.4%)"],
    ],
    goal: "优化目标：在沐曦 24×C500X 1P2D（SGLang）上提升 GLM-5.3-Flash-W8A8 + NextN 端到端吞吐，严守 --hot-hook 0 冷启动、1792 条满请求（#cached-token=0）、双态 KL 与 GSM8K 100%。",
    cols: ["节点", "状态", "c=128 吞吐 ↑", "c=32 吞吐 ↑", "关键延迟", "一致性"],
    rows: [
      ["#0 原版生产强基线", "已成熟", "3633.5", "1818.7", "TPOT 14.95 ms", "通过", 5.6],
      ["#184 WY6 + 全 FFN + 四网卡", "已成熟", "5770.3 (+58.8%)", "—", "—", "通过", 8.2],
      ["#209 MX1 岛分片 + int64", "已成熟", "6006.1 (+65.3%)", "2556.0 (+40.5%)", "—", "通过", 11.6],
      ["#69 无损双流即时门铃", "已成熟", "—", "3052.8 (+67.9%)", "TPOT 8.96 ms", "通过", 12.6],
      ["#73 POST_REPLAY 双缓冲", "已成熟", "6446.3 (+77.4%)", "—", "TTFT 4905.9 ms", "通过", 15.8],
    ],
    tCols: ["全局与巡检", "探索池", "实验池"],
    team: [
      ["✓ coordinator", "gpt-5.4", "统筹 1P2D 三阶段约束与合流节律", "#cbd5e1"],
      ["● watchdog-1", "gpt-5.4 (high)", "核查 Roofline 边界与评测队列负载", "#a78bfa"],
      ["✓ checker-1", "gemini-4-neon (high)", "零上下文通读相对 #0 累积差异盲审", "#52b788"],
      ["✓ knowledge-1", "gpt-5.4", "提炼 19 篇推理知识卡与可运行探针", "#52b788"],
      ["✓ explorer-1", "gpt-5.4", "64 通道 WY6 与四卡 MX1 头岛分片", "#52b788"],
      ["✓ explorer-2", "gpt-5.4", "无损双流即时门铃（#69，TPOT 8.96 ms）", "#52b788"],
      ["✓ explorer-4", "gemini-4-neon (high)", "POST_REPLAY 双缓冲去同步主干（#73）", "#52b788"],
      ["● experimenter-1", "24×C500X 1P2D", "无热钩子 --hot-hook 0 满量压测", "#60a5fa"],
      ["✓ experimenter-2", "单卡探针", "双态 KL 散度与 GSM8K 100% 校验", "#52b788"],
    ],
    kb: [
      ["inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md", "适配 64 通道波前与零寄存器溢出的 WY6 并行 KDA 验证核，并明示 BF16 循环状态池精度边界。"],
      ["inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md", "双 PCIe 根亲和四网卡 Mooncake 条带化，同代码单网卡对照证实 c=128 净增 +279.8 tok/s（+5.10%）。"],
      ["inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md", "冷启动 --hot-hook 0、关闭前缀缓存（#cached-token=0）、双态 KL、GSM8K 100% 与重分词校验封死作弊。"],
    ],
  },
};

/* Four representative ForeRSI interactive workspace sessions */
window.FORERSI_SCENARIOS = [
  /* Scenario 1: Task Workflow - 24x MetaX C500X 1P2D Disaggregated LLM Serving */
  {
    id: "sglang",
    tab: { en: "24×C500X 1P2D", zh: "沐曦 24 卡 1P2D" },
    session: "muxi-1p2d-glm53",
    state: { en: "● Completed, 24 mature nodes", zh: "● 已完成，24 个成熟节点" },
    counts: {
      en: ["✓ 24 Mature", "○ 1 Retired", "◈ 0 Cheated"],
      zh: ["✓ 24 已成熟", "○ 1 已证伪", "◈ 0 作弊节点"],
    },
    summary: {
      en: "workflow: task-inference / 24×C500X 1P2D / --hot-hook 0 cold-start",
      zh: "工作流: task-inference / 24×C500X 1P2D / --hot-hook 0 冷启动",
    },
    terminal: {
      en: {
        cmd: "forersi --session muxi-1p2d-glm53 \\\n  --workflow task-inference \\\n  --knowledge general --knowledge inference \\\n  --task tasks/inference/sglang-throughput.md",
        logs: [
          "✓ Cold-start #0 strong baseline: c=32 1818.70 / c=64 2978.59 / c=128 3633.46 tok/s (W8A8 + CP8 + NextN)",
          "✓ Node #69 (dual-stream doorbell, k3_kl_max=3.350301 zero drift): c=32 3052.80 tok/s (+67.85%), TPOT 8.96 ms",
          "✓ Node #73 (POST_REPLAY double-buffer): c=128 6446.34 tok/s (+77.42%), 1792/1792 #cached-token=0, GSM8K 100%",
        ],
      },
      zh: {
        cmd: "forersi --session muxi-1p2d-glm53 \\\n  --workflow task-inference \\\n  --knowledge general --knowledge inference \\\n  --task tasks/inference/sglang-throughput_zh.md",
        logs: [
          "✓ 冷启动强基线 #0：c=32 1818.70 / c=64 2978.59 / c=128 3633.46 tok/s（W8A8 + CP8 + NextN）",
          "✓ 节点 #69（无损双流即时门铃，k3_kl_max=3.350301 零漂移）：c=32 3052.80 tok/s（+67.85%），TPOT 8.96 ms",
          "✓ 节点 #73（POST_REPLAY 双缓冲去同步）：c=128 6446.34 tok/s（+77.42%），1792/1792 #cached-token=0，GSM8K 100%",
        ],
      },
    },
    defaultNode: "73",
    goal: {
      en: "Goal: Optimize GLM-5.3-Flash-W8A8 + NextN (1P2D SGLang on 24x MetaX C500X) across c=32/64/128 under cold-start --hot-hook 0, 1792 ShareGPT requests (#cached-token=0), dual-state KL, and GSM8K 100%.",
      zh: "优化目标：在沐曦 24×C500X（1P2D SGLang）上提升 GLM-5.3-Flash-W8A8 + NextN 三档并发吞吐，严守无热钩子冷启动、1792 条满请求（#cached-token=0）、双态 KL 与 GSM8K 100%。",
    },
    sidebar: [
      ["global", [["coordinator", false, "gpt-5.4"]]],
      ["explorers", [["explorer-1", false, "#209"], ["explorer-2", false, "#69"], ["explorer-3", false, "#181"], ["explorer-4", false, "#73"]]],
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
        ["✓ coordinator", "gpt-5.4", { en: "Coordinated 1P2D stages & constraints", zh: "统筹 1P2D 三阶段约束与合流" }, "#253349"],
        ["✓ watchdog-1", "gpt-5.4 (high)", { en: "Audited Roofline bounds & NIC parity", zh: "核查 Roofline 边界与网卡归因" }, "#5b4699"],
        ["✓ checker-1", "gemini-4-neon (high)", { en: "Zero-context full diff audit (0 cheats)", zh: "零上下文累积差异盲审（0 作弊）" }, "#1f6f43"],
        ["✓ knowledge-1", "gpt-5.4", { en: "Distilled 19 inference cards & probes", zh: "提炼 19 篇推理知识卡与探针" }, "#1f6f43"],
      ],
      c1: [
        ["✓ explorer-1", "gpt-5.4", { en: "WY6 KDA & 4-GPU MX1 island (#209)", zh: "WY6 核与四卡 MX1 头岛 (#209)" }, "#1f6f43"],
        ["✓ explorer-2", "gpt-5.4", { en: "Dual-stream doorbell (#69, c32 +67.9%)", zh: "无损双流门铃 (#69, c32 +67.9%)" }, "#1f6f43"],
        ["✓ explorer-4", "gemini-4-neon (high)", { en: "POST_REPLAY trunk (#73, c128 +77.4%)", zh: "POST_REPLAY 主干 (#73, c128 +77.4%)" }, "#1f6f43"],
      ],
      c2: [
        ["✓ experimenter-1", "24×C500X", { en: "Cold-start --hot-hook 0 (1792 reqs)", zh: "冷启动 --hot-hook 0（1792 请求）" }, "#1f6f43"],
        ["✓ experimenter-2", "1-GPU", { en: "Dual-state KL & GSM8K 100% gate", zh: "双态 KL 与 GSM8K 100% 校验" }, "#1f6f43"],
      ],
    },
    nodes: [
      {
        id: "0", kind: "mature", x: 18, y: 124, w: 214, h: 74, parents: [],
        card: {
          en: ["#0 Production baseline", "W8A8 + CP8 + NextN 4.78", "✓ c128 3633.5 tok/s"],
          zh: ["#0 原版生产强基线", "W8A8 + CP8 + NextN 4.78", "✓ c128 3633.5 tok/s"],
        },
        title: { en: "#0: Production MACA SGLang 1P2D Strong Baseline", zh: "#0：原版 MACA SGLang 1P2D 生产强基线" },
        notes: {
          en: [
            "Starts with W8A8 INT8 quantization, CP8 interleaved prefill, 2-node DeepEP low-latency RDMA, 100% decode graphs, and NextN 5-step drafting (accept_len 4.78) enabled.",
            "Cold-start 1792-request ShareGPT baseline: c=32 1818.70 tok/s (TPOT 14.95 ms), c=64 2978.59 tok/s, c=128 3633.46 tok/s.",
          ],
          zh: [
            "起点已全开 W8A8 量化、CP8 交错预填充、双机 DeepEP 低延迟 RDMA、100% 解码静态图与 NextN 五步投机（接受长度 4.78）。",
            "冷启动 1792 条 ShareGPT 满量基线：c=32 1818.70 tok/s（TPOT 14.95 ms）、c=64 2978.59 tok/s、c=128 3633.46 tok/s。",
          ],
        },
        file: "explorations/0-baseline/record.md",
        diff: [
          ["h", "@@ #0 Cold-Start Strong Baseline (--hot-hook 0, #cached-token=0) @@"],
          ["a", "+ c=32  : 1818.70 tok/s | TPOT 14.95 ms | TTFT 1555.91 ms"],
          ["a", "+ c=64  : 2978.59 tok/s | c=128 : 3633.46 tok/s"],
        ],
      },
      {
        id: "184", kind: "mature", x: 266, y: 34, w: 222, h: 74, parents: ["0"],
        card: {
          en: ["#184 WY6 + 45-FFN + 4-NIC", "explorer-1 / full-stack", "✓ c128 5770.3 (+58.8%)"],
          zh: ["#184 WY6 + 全 FFN + 四网卡", "explorer-1 / 全栈合流", "✓ c128 5770.3 (+58.8%)"],
        },
        title: { en: "#184: 64-Lane WY6, All-45 FFN Pre-Quant & 4-NIC Ablation", zh: "#184：64 通道 WY6、全 45 层 FFN 前置量化与四网卡消融" },
        notes: {
          en: [
            "Combined 64-lane WY6 KDA verification, unified all-45-layer FFN pre-quantized collectives, and PCIe-aligned 4-NIC Mooncake striping.",
            "Matched-code 1-NIC (mlx5_2) vs 4-NIC ablation proved 4-NIC striping contributes +279.81 tok/s (+5.10%) at c=128, with the rest from kernel and graph work.",
          ],
          zh: [
            "整合 64 通道 WY6 KDA 验证核、全 45 层 FFN 单集合前置 INT8 量化汇聚与双 PCIe 根四网卡 Mooncake 条带化。",
            "同代码单网卡（mlx5_2）对照证实四网卡在 c=128 净贡献 +279.81 tok/s（+5.10%），其余均来自算子与静态图收益。",
          ],
        },
        file: "artifacts/mlx5_2_ablation/summary.json",
        diff: [
          ["h", "@@ Matched-Code 1-NIC vs 4-NIC Ablation (#184) @@"],
          ["a", "+ 1-NIC (mlx5_2) c=128 : 5490.49 tok/s (GSM8K 30/30)"],
          ["a", "+ 4-NIC (PCIe)   c=128 : 5770.30 tok/s (+279.81 / +5.10%)"],
        ],
      },
      {
        id: "181", kind: "retired", x: 266, y: 124, w: 222, h: 74, parents: ["0"],
        card: {
          en: ["#181 Cross-expert atomics", "explorer-3 / L2 wall", "○ 4.97× slower (retired)"],
          zh: ["#181 跨专家 L2 原子加", "explorer-3 / 原子冲突墙", "○ 反慢 4.97×（已证伪）"],
        },
        title: { en: "#181: Cross-Expert L2 Atomics (Falsified Dead End)", zh: "#181：跨专家 L2 原子加（硅片证伪死路）" },
        notes: {
          en: [
            "Hit 25.38 billion atomic conflicts against the 65M atomics/ms L2 serialization wall, slowing prefill by 4.97x.",
            "Retired cleanly and archived in target_profile.md so later branches avoid repeating L2 atomic contention.",
          ],
          zh: [
            "触发 253.8 亿次跨专家 L2 原子冲突并撞上 65M atomics/ms 串行墙，实验反慢 4.97 倍。",
            "即时淘汰并归档进 target_profile.md，避免后续分支重复踩坑。",
          ],
        },
        file: "shared/target_profile.md",
        diff: [
          ["h", "@@ Silicon Dead-End Archive (#181) @@"],
          ["d", "- cross_expert_l2_atomic_add  # 4.97x regression on C500X"],
          ["a", "+ Archived blocking premise in knowledge/inference/"],
        ],
      },
      {
        id: "209", kind: "mature", x: 522, y: 34, w: 222, h: 74, parents: ["184"],
        card: {
          en: ["#209 MX1 island + int64", "explorer-1 / 4-GPU head", "✓ c128 6006.1 (+65.3%)"],
          zh: ["#209 MX1 岛分片 + int64", "explorer-1 / 四卡词头", "✓ c128 6006.1 (+65.3%)"],
        },
        title: { en: "#209: 4-GPU MX1 Island & Bit-Exact Int64 Argmax Trunk", zh: "#209：四卡 MX1 头岛分片与保序 64 位精确 Argmax 主干" },
        notes: {
          en: [
            "Crossed 6,000 tok/s at c=128 (6006.12 tok/s, +65.3%) using bit-exact signed int64 vocab-shard argmax with full-rank non-greedy fallback voting and NextN 6x to 1x activation pruning.",
          ],
          zh: [
            "结合四卡词表分片保序 64 位整数精确 argmax（含全秩非贪心采样同步回退投票）与 NextN 6x 到 1x 激活早裁剪，c=128 首次突破 6000 tok/s（6006.12，+65.3%）。",
          ],
        },
        file: "python/sglang/kernels/ops/speculative/topk1.py",
        diff: [
          ["h", "@@ Bit-Exact Vocab-Shard Argmax + Safe Fallback Vote @@"],
          ["a", "+ c=128 throughput : 6006.12 tok/s (+65.3% vs #0)"],
          ["a", "+ c=32  throughput : 2555.97 tok/s (+40.5% vs #0)"],
        ],
      },
      {
        id: "69", kind: "mature", x: 522, y: 214, w: 222, h: 74, parents: ["184"],
        card: {
          en: ["#69 Dual-stream doorbell", "explorer-2 / zero KL drift", "✓ c32 3052.8 (+67.9%)"],
          zh: ["#69 无损双流即时门铃", "explorer-2 / KL 零漂移", "✓ c32 3052.8 (+67.9%)"],
        },
        title: { en: "#69: Lossless Dual-Stream Expert Doorbell (c=32 +67.85%)", zh: "#69：无损专家双流即时门铃与原地清零（c=32 +67.85%）" },
        notes: {
          en: [
            "Pushed c=32 throughput from 1818.70 to 3052.80 tok/s (+67.85%) and cut c=32 TPOT to 8.9589 ms (first sub-9ms result), with c=64 TPOT/P99 at 11.14 / 19.30 ms.",
            "Bit-identical to #43 (k3_kl_max = 3.350301, zero drift) under --hot-hook 0 cold-start verification.",
          ],
          zh: [
            "将 c=32 吞吐从 1818.70 推至 3052.80 tok/s（+67.85%），c=32 TPOT 首次跌破 9 ms（8.9589 ms），c=64 TPOT / P99 压至 11.14 / 19.30 ms。",
            "在 --hot-hook 0 冷启动下与 #43 逐位一致（k3_kl_max = 3.350301，零漂移）。",
          ],
        },
        file: "explorations/69-dual-stream-doorbell/record.md",
        diff: [
          ["h", "@@ Stage-3 Node #69 Cold-Start Verification @@"],
          ["a", "+ c=32  throughput : 3052.80 tok/s (+67.85% vs #0)"],
          ["a", "+ c=32  mean TPOT  : 8.9589 ms | k3_kl_max = 3.350301"],
        ],
      },
      {
        id: "73", kind: "mature", x: 774, y: 124, w: 208, h: 74, parents: ["209", "69"],
        card: {
          en: ["#73 POST_REPLAY trunk", "explorer-4 / double-buf", "✓ c128 6446.3 (+77.4%)"],
          zh: ["#73 POST_REPLAY 双缓冲", "explorer-4 / 去同步主干", "✓ c128 6446.3 (+77.4%)"],
        },
        title: { en: "#73: Prefill Replay Alignment & POST_REPLAY Double-Buffer Desync", zh: "#73：预填重放槽位对齐与 POST_REPLAY 双缓冲去同步主干" },
        notes: {
          en: [
            "Reached 6446.34 tok/s (+77.42% over #0) at c=128 while lowering mean TTFT back below #0 (4905.90 ms) and cutting c=32/64 P99 TTFT to 4724.85 / 9007.57 ms.",
            "Transparent limits: BF16 KDA state pool halves state bandwidth vs #0 FP32 fallback (32K-64K long context still flagged); 4-NIC ablation explicitly separated.",
          ],
          zh: [
            "在 c=128 创下 6446.34 tok/s（较 #0 提升 +77.42%），将平均 TTFT 压回 #0 以下（4905.90 ms），并刷新 c=32/64 P99 TTFT 至 4724.85 / 9007.57 ms。",
            "透明边界：BF16 KDA 循环状态池相对 #0 FP32 回退减半带宽（32K-64K 超长上下文仍标明待补测），并单列单网卡与四网卡消融拆解。",
          ],
        },
        file: "outputs/sglang-muxi-glm53-stage3/report.md",
        diff: [
          ["h", "@@ Four Physical Anti-Reward-Hacking Guards (0 Cheats) @@"],
          ["a", "+ c=128 : 3633.46 to 6446.34 tok/s (+77.42%, --hot-hook 0)"],
          ["a", "+ c=32  : 1818.70 to 3052.80 tok/s (+67.85%, #69 TPOT 8.96ms)"],
          ["a", "+ 1792/1792 reqs PASS | #cached-token=0 | GSM8K 100% | KL PASS"],
        ],
      },
    ],
    overviewCols: {
      en: ["Node", "Status", "c=128 tok/s ↑", "c=32 tok/s ↑", "Key latency", "Audit"],
      zh: ["节点", "状态", "c=128 吞吐 ↑", "c=32 吞吐 ↑", "关键延迟", "盲审校验"],
    },
    overviewRows: {
      en: [
        ["#0 Production baseline", "Mature", "3633.5", "1818.7", "TPOT 14.95 ms", "PASS", false],
        ["#181 Cross-expert atomics", "Not adopted", "4.97× slower", "—", "—", "Skipped", false],
        ["#184 WY6 + 45-FFN + 4-NIC", "Mature", "5770.3 (+58.8%)", "—", "—", "PASS", false],
        ["#209 MX1 island + int64", "Mature", "6006.1 (+65.3%)", "2556.0 (+40.5%)", "—", "PASS", false],
        ["#69 Dual-stream doorbell", "Mature", "—", "3052.8 (+67.9%)", "TPOT 8.96 ms", "PASS", false],
        ["#73 POST_REPLAY trunk", "Mature", "6446.3 (+77.4%)", "—", "TTFT 4905.9 ms", "PASS", true],
      ],
      zh: [
        ["#0 原版生产强基线", "已成熟", "3633.5", "1818.7", "TPOT 14.95 ms", "通过", false],
        ["#181 跨专家 L2 原子加", "未采纳", "反慢 4.97×", "—", "—", "未跑全量", false],
        ["#184 WY6 + 全 FFN + 四网卡", "已成熟", "5770.3 (+58.8%)", "—", "—", "通过", false],
        ["#209 MX1 岛分片 + int64", "已成熟", "6006.1 (+65.3%)", "2556.0 (+40.5%)", "—", "通过", false],
        ["#69 无损双流即时门铃", "已成熟", "—", "3052.8 (+67.9%)", "TPOT 8.96 ms", "通过", false],
        ["#73 POST_REPLAY 双缓冲", "已成熟", "6446.3 (+77.4%)", "—", "TTFT 4905.9 ms", "通过", true],
      ],
    },
    knowledge: {
      en: [
        ["inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md", "64-lane WY6 parallel KDA verify with zero register spill and explicit BF16 state-pool precision boundary."],
        ["inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md", "PCIe-aligned 4-NIC Mooncake striping (+279.8 tok/s in matched-code ablation) and POST_REPLAY double-buffer desync."],
        ["inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md", "Cold-start --hot-hook 0, --disable-radix-cache (#cached-token=0), dual-state KL, GSM8K 100%, and blind diff audits."],
      ],
      zh: [
        ["inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md", "适配 64 通道波前与零寄存器溢出的 WY6 并行 KDA 验证核，并明示 BF16 状态池精度折中边界。"],
        ["inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md", "双 PCIe 根四网卡 Mooncake 条带化（同代码消融净增 +279.8 tok/s）与 POST_REPLAY 双缓冲去同步。"],
        ["inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md", "无热钩子冷启动、关闭前缀缓存（#cached-token=0）、双态 KL、GSM8K 100% 与全量累积 diff 盲审。"],
      ],
    },
    cost: {
      kpis: {
        en: [["Cluster topology", "24×C500X (1P2D)"], ["Promoted mature", "24 nodes (0 cheats)"], ["c=128 / c=32 gain", "+77.42% / +67.85%"], ["Parity gate", "1792/1792 PASS"]],
        zh: [["集群拓扑", "24×C500X (1P2D)"], ["成熟晋升节点", "24 个（0 作弊）"], ["c=128 / c=32 增益", "+77.42% / +67.85%"], ["校验关口", "1792/1792 全通过"]],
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
          en: ["#2 Shared warm harness & hooks", "validate_experiment_report", "✓ faster screening"],
          zh: ["#2 共享热环境与校验钩子", "validate_experiment_report", "✓ 加速分层验证"],
        },
        title: { en: "#2: Clean Validation Hooks & Shared Warm Evaluation Flow", zh: "#2：代码级校验钩子与共享热评测流程" },
        notes: {
          en: [
            "Moved measurement parity checks into validate_experiment_report() and structured minute-0 shared warm harness preparation.",
          ],
          zh: [
            "在 validate_experiment_report() 中落实简洁的数据完整性校验，并规范开局共享热评测环境准备。",
          ],
        },
        file: "workspaces/2-warm-harness-hooks/workflow.py",
        diff: [
          ["h", "@@ class RefinedInferenceWorkflow(TaskInferenceWorkflow): @@"],
          ["a", "+ def validate_experiment_report(self, item, report):"],
          ["a", "+     verify_sample_parity(self.pool.baseline(), report)"],
          ["a", "+     return super().validate_experiment_report(item, report)"],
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
        ["#2 Shared warm harness & hooks", "Mature", "-15%", "validate_experiment_report", "Local & smoke verified", false],
        ["#3 Validated reusable workflow", "Mature", "-18%", "Parity + synthesis flow", "Faster convergence on live run", true],
      ],
      zh: [
        ["#0 内置 task-inference 工作流", "已成熟", "100% (起始基线)", "默认", "起始参考基线", false],
        ["#1 冗长提示词规则清单", "未采纳", "+58%", "无", "已由 #2 机制替代", false],
        ["#2 共享热环境与校验钩子", "已成熟", "-15%", "validate_experiment_report", "本地加载与快筛通过", false],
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
      en: "24×C500X 1P2D c=128 throughput step-frontier",
      zh: "沐曦 24×C500X 1P2D c=128 输出吞吐演进曲线",
    },
    yTop: "6600 tok/s",
    yBase: "#0  3633.5",
    higherBetter: true,
    yMin: 3400,
    yMax: 6700,
    baseVal: 3633.5,
    points: [
      { t: 0.06, val: 3633.5, kind: "base", id: "0", label: "#0  3633.5" },
      { t: 0.30, val: 5770.3, kind: "step", id: "184", label: "#184  5770.3" },
      { t: 0.46, val: 3633.5, kind: "gated", id: "181", label: { en: "#181  L2 wall ✕", zh: "#181  L2 原子墙 ✕" } },
      { t: 0.66, val: 6006.1, kind: "step", id: "209", label: "#209  6006.1" },
      { t: 0.88, val: 6446.3, kind: "win", id: "73", label: "#73  6446.3 (+77.4%)" },
    ],
    lanes: [
      ["explorer-1..4", [[0.03, 0.25, "#184", "mature"], [0.27, 0.42, "#181", "retired"], [0.45, 0.61, "#209", "mature"], [0.69, 0.84, "#73", "mature"]], { en: "24 mature", zh: "24 成熟节点" }, { en: "0 cheats", zh: "0 作弊" }, "working"],
      ["experimenter-1", [[0.04, 0.08, "#0", "lease"], [0.23, 0.30, "#184", "lease"], [0.40, 0.46, "#181", "lease"], [0.59, 0.66, "#209", "lease"], [0.80, 0.88, "#73", "lease"]], { en: "cold-start", zh: "冷启动满测" }, { en: "1792 req", zh: "1792 请求" }, "measuring"],
      ["checker-1", [[0.08, 0.11, "#0"], [0.30, 0.33, "#184"], [0.66, 0.69, "#209"], [0.88, 0.93, "#73"]], { en: "blind diff", zh: "零上下文盲审" }, { en: "KL PASS", zh: "KL 通过" }, "reviewing"],
      ["watchdog-1", [[0.14, 0.16], [0.26, 0.28], [0.38, 0.41], [0.46, 0.49, "", "intv"], [0.61, 0.63], [0.74, 0.77], [0.93, 0.96]], { en: "Roofline audit", zh: "Roofline 核查" }, "GSM8K 100%", "oversight"],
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
      { t: 0.48, val: 0.1462, kind: "gated", id: "2", label: { en: "#2  Checker ✕", zh: "#2  盲审拦截 ✕" } },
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
