/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
 *
 * Bilingual copy, native vector walkthrough timeline data, and interactive workspace scenarios.
 */

window.FORERSI_SITE_COPY = {
  en: {
    navWhy: "Results",
    navHow: "How it works",
    navRoles: "Workflows & roles",
    navQuickstart: "Quickstart",
    navDocs: "Documentation",
    heroEyebrow: "Open-source on PyPI & GitHub · 3-Layer RSI",
    heroTitleHtml: 'Recursive self-improvement<br class="desk-br" /> for coding agent teams',
    heroDesc:
      "Organize coding agents into a coordinated team: try multiple approaches in parallel, run real tests to see what works, merge proven improvements, and refine the workflow.",
    imSource: "source",
    copy: "Copy",
    copied: "Copied",
    btnStart: "Get started",
    btnGuide: "User Guide",
    vidTab: "▶ Demo",
    vidHint: "Click any scenario tab to inspect interactively",
    wbHint: "Click any node or tab for details",
    vCh1: "1. Launch",
    vCh2: "2. Parallel tries",
    vCh3: "3. Merge wins",
    vCh4: "4. Team & notes",
    vPause: "Pause",
    vPlay: "Play",
    tuiWp: "Work progress",
    tuiTerm: "Terminal",
    tuiPause: "⏸ Pause",
    tuiStop: "■ Terminate",
    tabDag: "Exploration graph",
    tabCurve: "Progress curve",
    tabTeam: "Agent team",
    tabOverview: "Overview",
    tabKnowledge: "Task knowledge",
    tabCost: "Cost & usage",
    wd1: "◈ Watchdog #1 · Progress review",
    wd2: "◈ Watchdog #2 · Merge suggestion",
    f1Val: "Parallel role teamwork",
    f1Desc: "Dedicated roles explore, test, and review multiple ideas at the same time",
    f2Val: "Measured on real runs",
    f2Desc: "Every idea runs real benchmarks so only genuine improvements are kept",
    f3Val: "Workflows improve too",
    f3Desc: "Beyond solving tasks, review past runs to refine the team's own workflow",
    f4Val: "Clear visual workspace",
    f4Desc: "See every branch, benchmark score, saved lesson, and token cost in one place",
    whyTitle: "From single-agent guessing to compounding team progress",
    whyDesc:
      "Hard optimization tasks rarely yield to one long chat. ForeRSI splits idea generation, real benchmarking, independent review, and merging across a coordinated team.",
    cmpBadTag: "Single coding agent",
    cmpBadTitle: "One idea at a time, easy to stall",
    cmpBad1: "Tries approaches one by one and repeats old dead ends as the chat grows long.",
    cmpBad2: "Writes code and grades its own work, risking skipped or weakened tests.",
    cmpBad3: "Lessons disappear when the chat ends; the next similar task starts from zero.",
    csBad1: "try #1",
    csBad2: "context compact",
    csBad3: "weakened self-test",
    csBad4: "repeat dead end",
    csGoodMerge: "#5 Merged (#1+#4) +98.9%",
    cmpGoodTag: "ForeRSI Agent Team",
    cmpGoodTitle: "Parallel exploration & verified improvements",
    cmpGood1: "Multiple Explorers try different ideas in separate directories and combine what works.",
    cmpGood2: "Experimenters run standard benchmarks while Checkers verify code and results independently.",
    cmpGood3: "Saves useful lessons to a knowledge base and refines the workflow for future runs.",
    tr1Tag: "LLM Inference · SGLang Qwen3.5-35B-A3B",
    tr1Title: "Concurrency-16 P95 streaming speed (higher is better)",
    tr1Delta: "+98.9%",
    tr1Sub: "67.7 → 134.7 tok/s",
    tr1B0: "#0 Unmodified baseline",
    tr1B1: "#1 Two-tier adaptive speculative step",
    tr1B2: "#4 Variable-width CUDA supergraph",
    tr1B3: "#5 Combined both wins (#1 + #4)",
    tr1Foot: "Concurrency-16 throughput +9.6% (242.8 tok/s) · GSM8K accuracy preserved",
    tr1Link: "View inference task →",
    tr2Tag: "10-Min Laptop CPU · Kaggle House Prices",
    tr2Title: "Holdout test error log-RMSE (lower is better)",
    tr2Delta: "-21.9%",
    tr2Sub: "0.1462 → 0.1142",
    tr2B0: "#0 Data split & linear baseline",
    tr2B1: "#2 Target encoding before split",
    tr2B1Val: "Blocked by Checker (data leakage)",
    tr2B2: "#1 + #3 Area features & tree models",
    tr2B3: "#4 Linear + tree model ensemble",
    tr2Foot: "9m 42s on 4-thread laptop CPU · valid submission.csv ($3.40)",
    tr2Link: "Try 10-min CPU task →",
    mech1Btn: "Adaptive 2/4-step MTP + fused CUDA supergraph",
    mech2Btn: "Blind Checker catches pre-split target leakage",
    mechInspect: "Mechanism diagram →",
    mpbBefore: "before",
    mpbAfter: "after",
    rscTitle: "Layer-2 Workflow Evolution: 18% leaner prompts + deterministic warm-probe hooks",
    rscDesc: "Audits raw inner run logs, replaces repetitive prompt walls with Python validation hooks and minute-0 shared warm screening, and saves a standalone --workflow <dir>.",
    rscMechBtn: "Mechanism diagram",
    rscJumpBtn: "Inspect in workspace ↑",
    ctaBadge: "Ready on Linux · macOS · Windows",
    bibLabel: "Citation · BibTeX",
    mmUseful: "verified useful execution",
    mmOverhead: "host stall / cold-boot waste",
    mmGated: "blocked / leaked path",
    mmBeforeTag: "BEFORE · BOTTLENECK",
    mmAfterTag: "AFTER · VERIFIED MECHANISM",
    mmReplay: "Replay animation",
    mmOpenDoc: "Open runnable template →",
    ctaTitle: "Try your first multi-agent loop in 10 minutes",
    ctaDesc:
      "No GPU needed to experience parallel exploration, independent checking, and merging on your laptop, or point ForeRSI straight at your own repository.",
    ctaBtn1: "10-Min CPU Quickstart →",
    ctaBtn2: "Read Documentation",
    ctaBtn3: "Star on GitHub ★",
    howTitle: "Continuous improvement across three layers",
    howDesc:
      "ForeRSI improves concrete task solutions, the team's workflow, and core framework capabilities, judged by real results, speed, and cost.",
    dL1Head: "Layer 1 · Solve concrete tasks",
    dL1Tag: "default / inference / <dir>",
    dStep1: "Try ideas in parallel",
    dStep2: "Edit in isolated directory",
    dStep3: "Run real benchmark",
    dLoopNote: "Test results guide the next round and branch merges",
    dWdRole: "Watchdog",
    dWdDesc: "Checks progress, nudges teammates & saves lessons",
    dArrow1Down: "Spot recurring slowdowns across runs",
    dArrow1Up: "Save improved workflow for reuse",
    dL2Head: "Layer 2 · Improve workflows",
    dL2Tag: "--workflow rsi-default",
    dL2Step1: "Review run logs & refine workflow",
    dL2Step2: "Verify on a real task run",
    dArrow2Down: "General patterns move into core",
    dArrow2Up: "Strengthen core capabilities",
    dL3Head: "Layer 3 · Core framework",
    dL3Tag: "Human + Agent",
    dL3Step1: "Extend scheduling & workspace core",
    dL3Step2: "Human review & merge",
    l1Badge: "Layer 1 · Tasks",
    l1Title: "Task layer: solve concrete problems",
    l1Body:
      "Agents work in parallel across isolated directories and measure every idea with real tests. Independent review and progress checks keep results honest while combining effective changes and saving domain know-how.",
    l2Badge: "Layer 2 · Workflows",
    l2Title: "Workflow layer: make the team work smarter",
    l2Body:
      "A workflow is just Python code and prompts. When runs hit repeated bottlenecks, --workflow rsi-default reviews past logs, refines the workflow, tests it on a real task, and saves it as a reusable folder.",
    l3Badge: "Layer 3 · Core",
    l3Title: "Infrastructure layer: strengthen the foundation",
    l3Body:
      "When techniques proven during workflow iteration turn out to help across many domains, developers and agents fold them into ForeRSI's core scheduling, workspace, and terminal modules.",
    std1Title: "Results",
    std1Body: "Achieve real, reproducible metric gains under consistent test conditions.",
    std2Title: "Speed",
    std2Body: "Test ideas faster, drop dead ends early, and shorten time to a strong solution.",
    std3Title: "Cost",
    std3Body: "Keep model token usage and test hardware time proportional to actual gains.",
    wfTitle: "Two types of workflows: solve tasks, or improve workflows",
    wfSub:
      "Use task workflows to tackle your project goals, and use RSI workflows to refine a workflow itself so future tasks converge faster.",
    catTaskBadge: "Type 1 · Task Workflows",
    catTaskTitle: "Solve concrete engineering & research tasks",
    catTaskDesc:
      "Point the team at your codebase or problem. Five roles divide exploration, testing, verification, and oversight to deliver a verified solution.",
    wTagBuiltIn: "Built-in",
    wTagMeta: "Workflow RSI",
    wTagExt: "Reusable",
    wDefault: "General 5-role workflow for software optimization, algorithms, and modeling tasks.",
    wInf: "Tailored for LLM inference: optimizes throughput and latency for your model, GPU, and load.",
    wCustom: "Run custom or RSI-evolved Python workflow folders, or distill domain references via --workflow knowledge.",
    catRsiBadge: "Type 2 · RSI Workflows",
    catRsiTitle: "Diagnose and improve task workflows",
    catRsiDesc:
      "When you run tasks repeatedly in a domain, three roles review past run records, fix workflow bottlenecks, and validate a faster workflow.",
    wRsiCmd1: "--workflow rsi-default",
    wRsiDesc1: "Inspects transcripts and test logs from prior runs to spot wasted steps and rewrite the workflow.",
    wRsiCmd2: "Verify on real tasks",
    wRsiDesc2: "Tests the updated workflow on a real task session and switches smoothly with automatic fallback.",
    wRsiCmd3: "Save & reuse anywhere",
    wRsiDesc3: "Once verified by Checker, saves a standalone folder you can run anytime via \u2011\u2011workflow\u00a0<dir>.",
    rolesTitle: "Six roles with clear responsibilities",
    rolesSub:
      "Task workflows use Coordinator, Explorer, Checker, Experimenter, and Watchdog. RSI workflows use Coordinator, Supervisor, and Checker.",
    scopeBoth: "Task & RSI",
    scopeTask: "Task workflow",
    scopeRsi: "RSI workflow",
    rCoord: "Takes your goals and live instructions, and manages budgets and role concurrency.",
    rExp: "Analyzes bottlenecks, writes code changes in isolated directories, and iterates based on test data.",
    rChk: "Independently reviews code and test results to catch bugs, skipped checks, or data leakage.",
    rExr: "Manages test environments and hardware, runs standard benchmarks, and reports clean metrics.",
    rWd: "Monitors overall progress, flags stalls or merge opportunities, and organizes the knowledge base.",
    rSup: "Used in rsi-default to review past task runs, edit workflow code and prompts, and verify improvements.",
    beTitle: "Works with your local coding agent CLIs (--harness)",
    beSub: "Mix different local CLIs and models across roles in one session; ForeRSI checks sign-in automatically before starting.",
    bePi: "Default multi-provider coding CLI",
    beCodex: "OpenAI local coding agent CLI",
    beClaude: "Anthropic local coding agent CLI",
    beAgy: "Google Antigravity agent CLI",
    qsTitle: "Start your first session in minutes",
    qsDesc:
      "Describe your goal directly in the chat pane or pass a Markdown task file with --task. Detach anytime and let the team keep working in the background.",
    d1Title: "User Guide",
    d1Desc: "Choosing workflows, writing task files, steering a live team, and reading reports.",
    d2Title: "Workflows & RSI",
    d2Desc: "How task workflows and RSI workflows work, plus the custom Python SDK.",
    d3Title: "CLI Reference",
    d3Desc: "Commands, per-role model settings, status tables, and session folder layout.",
    d4Title: "Example Tasks",
    d4Desc: "10-minute laptop CPU quickstart, SGLang GPU inference, and workflow tuning templates.",
    qCpu: "CPU quickstart",
    qInf: "SGLang inference",
    qRsi: "Improve workflow",
    qSess: "Manage sessions",
    footTagline:
      "Open-source recursive self-improvement framework for coding agent teams: solve complex tasks through real experiments and evolve better workflows.",
    footLicense: "Released under the Apache-2.0 License.",
    footColArch: "Overview",
    footColDocs: "Documentation",
    footColProj: "Project",
    footTasks: "Example Tasks",
    footContrib: "Contributing",
    footIssues: "Issues & Discussions",
    urls: {
      docsIndex: "./docs/",
      guide: "./docs/guide/",
      cli: "./docs/cli/",
      wf: "./docs/workflows/",
      tasks: "./docs/tasks/",
      cpuTask: "./docs/tasks/kaggle-house-prices/",
      infTask: "./docs/tasks/sglang-throughput/",
      contrib: "./docs/contributing/",
    },
    snippets: {
      cpu: {
        summary: "Run a complete 10-minute multi-agent loop on a laptop CPU without GPUs:",
        code:
`# Download dataset & launch 10-minute CPU exploration loop
mkdir -p data/house-prices
kaggle competitions download \\
  -c house-prices-advanced-regression-techniques \\
  -p data/house-prices
unzip -o data/house-prices/*.zip -d data/house-prices

forersi --session kaggle-house-prices \\
  --workflow default \\
  --task tasks/kaggle/house-prices-cpu.md`,
      },
      inference: {
        summary: "Launch an SGLang throughput & P95 interactivity task workflow on GPU:",
        code:
`# Optimize BF16 throughput & P95 interactivity across c1 and c16
forersi --session sglang-throughput \\
  --workflow inference \\
  --model gpt-5.4 \\
  --task tasks/inference/sglang-throughput.md`,
      },
      rsi: {
        summary: "Evolve an existing task workflow into a faster reusable directory:",
        code:
`# Diagnose prior session trajectories & validate an upgraded workflow
forersi --session rsi-inference \\
  --workflow rsi-default \\
  --reference sglang-throughput \\
  --task tasks/rsi-default/rsi-inference.md`,
      },
      session: {
        summary: "Inspect active sessions, re-open Work progress, or pause and resume later:",
        code:
`# List sessions or re-open the terminal workspace
forersi list
forersi --session sglang-throughput

# Pause while keeping checkpoints, or resume later
forersi stop --session sglang-throughput
forersi resume --session sglang-throughput`,
      },
    },
  },

  zh: {
    navWhy: "实测效果",
    navHow: "工作原理",
    navRoles: "工作流与角色",
    navQuickstart: "快速开始",
    navDocs: "文档",
    heroEyebrow: "PyPI 与 GitHub 开源发布 · 三层递归自我改进",
    heroTitleHtml: '面向多 Agent 团队的<br class="desk-br" />递归自我改进框架',
    heroDesc:
      "让多个 Coding Agent 分工协作：同时尝试不同方案、运行真实实验看效果、把有效的改动合并起来；不仅能攻克复杂任务，还能在运行中持续改进团队自己的工作流。",
    imSource: "源码安装",
    copy: "复制",
    copied: "已复制",
    btnStart: "快速开始",
    btnGuide: "用户指南",
    vidTab: "▶ 演示",
    vidHint: "点击右侧不同场景可自由交互查看",
    wbHint: "点击任意节点或标签页查看详情",
    vCh1: "1. 启动任务",
    vCh2: "2. 并行探索",
    vCh3: "3. 合并有效方案",
    vCh4: "4. 团队与经验库",
    vPause: "暂停",
    vPlay: "播放",
    tuiWp: "工作进展",
    tuiTerm: "终端",
    tuiPause: "⏸ 暂停",
    tuiStop: "■ 终止",
    tabDag: "探索图",
    tabCurve: "进展曲线",
    tabTeam: "Agent 团队",
    tabOverview: "概览",
    tabKnowledge: "任务知识库",
    tabCost: "成本与用量",
    wd1: "◈ 巡查报告 #1 · 阶段进展审视",
    wd2: "◈ 巡查报告 #2 · 方案合并建议",
    f1Val: "多角色分工并行",
    f1Desc: "探索、测试、审查各司其职，同时尝试多种解决思路",
    f2Val: "真实实验说话",
    f2Desc: "每个方案都在真实环境中跑测试，凭实测数据决定取舍",
    f3Val: "工作流也能自我改进",
    f3Desc: "不仅能解具体任务，还能复盘运行过程、持续优化工作流",
    f4Val: "进展与花费一目了然",
    f4Desc: "在一个界面看清每次尝试的效果、积累的经验与 Token 开销",
    whyTitle: "从单线试错，到团队持续积累突破",
    whyDesc:
      "复杂优化很难靠一次长对话碰对答案。ForeRSI 把发散尝试、运行实验、独立核查和合并有效改动拆给不同角色协同完成。",
    cmpBadTag: "单个 Agent 连续对话",
    cmpBadTitle: "单线串行试错，容易卡住",
    cmpBad1: "一次只能试一个方向，对话变长后容易反复掉进试过的坑。",
    cmpBad2: "既写代码又自己验收，遇到瓶颈时容易放宽测试条件。",
    cmpBad3: "聊天结束经验就散了，下次遇到同类问题又要从零摸索。",
    csBad1: "串行改代码",
    csBad2: "长上下文压缩",
    csBad3: "自测条件放宽",
    csBad4: "重复掉坑",
    csGoodMerge: "#5 合并突破 (#1+#4) +98.9%",
    cmpGoodTag: "ForeRSI 多角色团队",
    cmpGoodTitle: "并行尝试，用实测结果持续迭代",
    cmpGood1: "多个 Explorer 在各自独立目录同时尝试不同思路，把实测有效的改动合并起来。",
    cmpGood2: "专职 Experimenter 统一跑标准测试，独立 Checker 核对代码与数据，避免虚假提升。",
    cmpGood3: "自动把踩坑与有效经验存入知识库，还能进一步改进工作流本身。",
    tr1Tag: "大模型推理优化 · SGLang Qwen3.5-35B-A3B",
    tr1Title: "并发 16 P95 流式输出速度（越高越好）",
    tr1Delta: "+98.9%",
    tr1Sub: "67.7 → 134.7 tok/s",
    tr1B0: "#0 未修改初始基线",
    tr1B1: "#1 两档自适应投机步长",
    tr1B2: "#4 变宽验证 CUDA Graph",
    tr1B3: "#5 合并两项有效改动 (#1 + #4)",
    tr1Foot: "并发 16 输出吞吐 +9.6% (242.8 tok/s) · GSM8K 准确度保持不变",
    tr1Link: "查看推理任务模板 →",
    tr2Tag: "本机 CPU 10 分钟体验 · Kaggle 房价预测",
    tr2Title: "独立测试集误差 log-RMSE（越低越好）",
    tr2Delta: "-21.9%",
    tr2Sub: "0.1462 → 0.1142",
    tr2B0: "#0 数据切分与线性回归基线",
    tr2B1: "#2 切分前计算全局目标均值",
    tr2B1Val: "Checker 拦截（存在数据泄漏）",
    tr2B2: "#1 + #3 面积房龄特征与树模型",
    tr2B3: "#4 线性模型 + 树模型融合",
    tr2Foot: "本机 4 线程 CPU 耗时 9 分 42 秒 · 产出有效 submission.csv ($3.40)",
    tr2Link: "10 分钟亲自体验 →",
    mech1Btn: "两档自适应投机步长 + 变宽验证 CUDA Graph",
    mech2Btn: "独立 Checker 在切分前拦截跨折目标泄漏",
    mechInspect: "查看机制图解 →",
    mpbBefore: "优化前",
    mpbAfter: "优化后",
    rscTitle: "第二层工作流自我改进：常驻提示词精简 18%，用代码钩子与共享热底座加速验证",
    rscDesc: "复盘前序会话的真实记录，把冗长规则改为 workflow.py 校验钩子与开局热环境快筛，保存为可直接用 --workflow <dir> 调用的独立目录。",
    rscMechBtn: "查看机制图解",
    rscJumpBtn: "在上方工作台查看 ↑",
    ctaBadge: "支持 Linux · macOS · Windows",
    bibLabel: "学术引用 · BibTeX",
    mmUseful: "有效计算与真实收益",
    mmOverhead: "主机同步空泡 / 冷启动等待",
    mmGated: "被拦截的失真 / 泄漏路径",
    mmBeforeTag: "优化前 · 耗时与风险瓶颈",
    mmAfterTag: "优化后 · 实测验证机制",
    mmReplay: "重播动画",
    mmOpenDoc: "打开可运行任务模板 →",
    ctaTitle: "花 10 分钟试跑你的第一个多 Agent 闭环",
    ctaDesc:
      "不需要 GPU，用笔记本电脑就能跑通一次完整的多分支探索、独立复核与方案合并；也可以直接指向你自己的项目开始优化。",
    ctaBtn1: "10 分钟 CPU 快速上手 →",
    ctaBtn2: "浏览在线文档",
    ctaBtn3: "在 GitHub 点亮 Star ★",
    howTitle: "在三个层次上持续改进",
    howDesc:
      "不仅迭代具体任务的解法，还能改进团队协作的工作流，并把成熟能力沉淀到底层框架中，统一从效果、速度和成本衡量进展。",
    dL1Head: "第一层 · 解决具体任务",
    dL1Tag: "default / inference / <dir>",
    dStep1: "并行尝试方案",
    dStep2: "独立目录改代码",
    dStep3: "跑真实测试",
    dLoopNote: "根据实测结果继续深挖或合并方案",
    dWdRole: "Watchdog",
    dWdDesc: "巡查进度、提醒方向、整理经验",
    dArrow1Down: "多次运行发现共性卡点",
    dArrow1Up: "保存改进后的新工作流复用",
    dL2Head: "第二层 · 改进工作流",
    dL2Tag: "--workflow rsi-default",
    dL2Step1: "复盘运行记录并修改工作流",
    dL2Step2: "在真实任务上验证效果",
    dArrow2Down: "通用经验沉淀到底层",
    dArrow2Up: "增强框架基础能力",
    dL3Head: "第三层 · 完善框架底座",
    dL3Tag: "人类 + Agent",
    dL3Step1: "扩展调度、隔离与终端模块",
    dL3Step2: "人工审查合入框架",
    l1Badge: "第一层 · 解任务",
    l1Title: "任务层：把具体问题做好",
    l1Body:
      "围绕明确目标并行尝试多种方案，在独立工作目录修改代码并运行真实测试。独立审查与巡查角色负责核对结果真实性，逐步合并有效方案并积累领域经验。",
    l2Badge: "第二层 · 改工作流",
    l2Title: "工作流层：让团队配合更高效",
    l2Body:
      "工作流本身就是 Python 代码与提示词。如果多次运行都在相似环节浪费时间，可以用 --workflow rsi-default 复盘历史记录、优化工作流并在真实任务上验证，保存为可直接复用的目录。",
    l3Badge: "第三层 · 强底座",
    l3Title: "底座层：沉淀通用基础能力",
    l3Body:
      "当工作流改进中摸索出的机制对不同领域都普遍有用时，由开发者与 Agent 一起将其整理并合入 ForeRSI 的调度、工作区隔离与终端核心模块。",
    std1Title: "效果",
    std1Body: "在统一的测试条件下，拿到真实、可复现的指标提升。",
    std2Title: "速度",
    std2Body: "更快验证新想法、尽早停掉无效方向，缩短拿到好结果的耗时。",
    std3Title: "成本",
    std3Body: "控制好模型 Token 与测试硬件开销，不靠盲目堆资源撞运气。",
    wfTitle: "两类工作流：既能解具体任务，也能改进工作流",
    wfSub:
      "任务工作流用来攻克你的具体项目问题；RSI 工作流则把工作流本身当作优化对象，让后续同类任务跑得更快更好。",
    catTaskBadge: "第一类 · 任务工作流",
    catTaskTitle: "用来解决你的具体项目与研究任务",
    catTaskDesc:
      "指向你的代码库或课题，由五个角色分工完成方案探索、测试执行、结果核对与进度巡查，交付实测最优的代码方案。",
    wTagBuiltIn: "内置",
    wTagMeta: "改进工作流",
    wTagExt: "直接复用",
    wDefault: "通用五角色工作流，适合日常软件性能优化、算法改进与数据建模任务。",
    wInf: "专为大模型推理优化定制，结合模型结构、显卡硬件与并发场景深挖吞吐和延迟。",
    wCustom: "加载自定义或 RSI 优化保存的 Python 工作流目录，或通过 --workflow knowledge 提炼领域知识库。",
    catRsiBadge: "第二类 · RSI 工作流",
    catRsiTitle: "用来诊断和改进任务工作流本身",
    catRsiDesc:
      "当你在某个领域需要反复跑任务时，由三个角色复盘此前的运行过程、找出拖慢进度的环节，改写出更顺手的新版工作流。",
    wRsiCmd1: "--workflow rsi-default",
    wRsiDesc1: "查阅之前任务的对话和测试记录，找出重复踩坑或流程低效的原因并修改工作流代码。",
    wRsiCmd2: "真实任务验证与平滑切换",
    wRsiDesc2: "把改好的候选工作流放到真实任务中试跑验证，支持运行中直接切换，出问题自动回退。",
    wRsiCmd3: "保存为独立目录随时复用",
    wRsiDesc3: "经过独立审查确认有效后，保存为完整的工作流目录，后续用 --workflow <dir> 即可直接调用。",
    rolesTitle: "六类角色各司其职",
    rolesSub:
      "任务工作流由 Coordinator、Explorer、Checker、Experimenter、Watchdog 五个角色配合完成；RSI 工作流由 Coordinator、Supervisor、Checker 三个角色配合完成。",
    scopeBoth: "两类工作流通用",
    scopeTask: "任务工作流",
    scopeRsi: "RSI 工作流",
    rCoord: "对接你的任务目标与调整指令，安排时间预算和各角色并发人数。",
    rExp: "分析瓶颈并提出改进思路，在独立工作目录写代码，根据测试数据决定继续深挖还是淘汰。",
    rChk: "独立检查代码改动和测试过程是否合规，防止漏测、改错测试条件或数据泄漏。",
    rExr: "管好测试环境和硬件设备，按统一标准运行评测并提交真实数据。",
    rWd: "定期检查整体进展，发现跑偏、数据异常或可以合并的方案时及时提醒团队，并整理经验库。",
    rSup: "在改进工作流（rsi-default）时负责复盘任务运行记录、修改工作流代码并在真实任务上验证。",
    beTitle: "兼容本机常用的 Coding Agent CLI（--harness）",
    beSub: "同一会话里不同角色可以混搭不同本地 CLI 与模型，启动前自动检查安装状态与登录状态。",
    bePi: "默认多提供商本地 Coding CLI",
    beCodex: "OpenAI 官方本地 Coding CLI",
    beClaude: "Anthropic 官方本地 Coding CLI",
    beAgy: "Google Antigravity 本地 CLI",
    qsTitle: "几分钟内启动你的第一个会话",
    qsDesc:
      "既可以在入口窗格通过对话交代任务，也可以通过 --task 传入 Markdown 任务文件。运行期间随时可退回后台，让团队继续推进。",
    d1Title: "用户指南",
    d1Desc: "选择工作流、编写任务文件、运行中调整团队及查看汇总报告。",
    d2Title: "工作流与自定义扩展",
    d2Desc: "任务工作流与 RSI 工作流详解、执行流程与 Python SDK。",
    d3Title: "CLI 参考",
    d3Desc: "命令行参数、按角色指定模型、状态表与会话目录结构。",
    d4Title: "示例任务模板",
    d4Desc: "本机 CPU 10 分钟入门、SGLang 推理优化与工作流改进模板。",
    qCpu: "本机 CPU 入门",
    qInf: "SGLang 推理优化",
    qRsi: "改进工作流",
    qSess: "会话管理",
    footTagline:
      "面向多角色 Coding Agent 团队的开源递归自我改进框架：通过真实实验解决复杂任务，并持续优化工作流本身。",
    footLicense: "基于 Apache-2.0 开源协议发布。",
    footColArch: "概览",
    footColDocs: "开发文档",
    footColProj: "开源项目",
    footTasks: "示例任务",
    footContrib: "参与贡献",
    footIssues: "问题反馈与讨论",
    urls: {
      docsIndex: "./docs/zh/",
      guide: "./docs/zh/guide/",
      cli: "./docs/zh/cli/",
      wf: "./docs/zh/workflows/",
      tasks: "./docs/zh/tasks/",
      cpuTask: "./docs/zh/tasks/kaggle-house-prices/",
      infTask: "./docs/zh/tasks/sglang-throughput/",
      contrib: "./docs/zh/contributing/",
    },
    snippets: {
      cpu: {
        summary: "无需 GPU，在笔记本 CPU 上用 10 分钟跑通多分支探索、盲审与融合闭环：",
        code:
`# 下载数据并启动本机 CPU 10 分钟任务工作流
mkdir -p data/house-prices
kaggle competitions download \\
  -c house-prices-advanced-regression-techniques \\
  -p data/house-prices
unzip -o data/house-prices/*.zip -d data/house-prices

forersi --session kaggle-house-prices \\
  --workflow default \\
  --task tasks/kaggle/house-prices-cpu_zh.md`,
      },
      inference: {
        summary: "在 GPU 环境启动 SGLang 推理吞吐与流式延迟定制工作流：",
        code:
`# 协同优化并发 1 与并发 16 下的 BF16 吞吐量与 P95 交互速度
forersi --session sglang-throughput \\
  --workflow inference \\
  --model gpt-5.4 \\
  --task tasks/inference/sglang-throughput_zh.md`,
      },
      rsi: {
        summary: "启动 RSI 工作流，将已有任务工作流演进为收敛更快的可复用目录：",
        code:
`# 复盘前序会话轨迹并在真实任务上验证升级后的工作流目录
forersi --session rsi-inference \\
  --workflow rsi-default \\
  --reference sglang-throughput \\
  --task tasks/rsi-default/rsi-inference_zh.md`,
      },
      session: {
        summary: "查看会话列表、重新打开工作进展视图，或随时暂停并在稍后恢复：",
        code:
`# 查看所有会话，或重新挂接进入终端工作区
forersi list
forersi --session sglang-throughput

# 保留进度暂停运行，或稍后断点恢复
forersi stop --session sglang-throughput
forersi resume --session sglang-throughput`,
      },
    },
  },
};

/* Native Vector 28-Second Walkthrough Timeline Data (100% vector crisp on all Retina/4K displays) */
window.FORERSI_WALKTHROUGH = {
  en: {
    wp: "Work progress",
    term: "Terminal",
    run1: "● Starting · 00:00:04",
    run2: "● Running · 02:18:10",
    run3: "● Running · 03:05:12",
    cmd: "forersi --session sglang-throughput \\\n  --workflow inference \\\n  --model gpt-5.4 \\\n  --task tasks/inference/sglang-throughput.md",
    logs: [
      "✓ Verified local agent credentials & workspace isolation",
      "✓ Spawned team: 1 Coordinator · 4 Explorers · Checker · 2 Experimenters · 1 Watchdog",
      "✓ Shared weights & warm benchmark harness ready, opening Work progress…",
    ],
    tabExp: "Exploration graph",
    tabCurve: "Progress curve",
    tabTeam: "Agent team",
    dTabs: ["Overview", "Node #5 details", "Task knowledge (3)", "Cost & usage"],
    mhA: ["✓ 1 Mature", "● 3 Experimenting", "○ 0 Not adopted", "workflow: inference · Est. cost $38.40 · 96.2M tok"],
    mhB: ["✓ 3 Mature", "● 1 Experimenting", "○ 1 Not adopted", "workflow: inference · Est. cost $86.10 · 221.5M tok"],
    mhC: ["✓ 4 Mature", "● 1 Experimenting", "○ 1 Not adopted", "workflow: inference · Est. cost $112.60 · 294.0M tok"],
    wd1: "◈ Watchdog #1 · Progress review",
    wd2: "◈ Watchdog #2 · Trunk synthesis note",
    nodes: [
      ["#0 Baseline (TP2 BF16)", "Qwen3.5-35B-A3B · c1 & c16", "✓ c16  221.6 tok/s"],
      ["#1 Two-tier adaptive MTP", "explorer-1 · speculative step", "✓ c16  234.1 tok/s (+5.6%)"],
      ["#2 Static 2K chunked prefill", "explorer-3 · fixed slice", "○ c16  218.9 tok/s (-1.2%)"],
      ["#3 Prefill MoE reduction", "explorer-2 · fused all-reduce", "● evaluating StudyChat c16…"],
      ["#4 Variable-width supergraph", "explorer-1 · CUDA graph", "✓ c16  242.8 tok/s (+9.6%)"],
      ["#5 Unified trunk (#1 + #4)", "explorer-4 · synthesis", "✓ p95  134.7 tok/s (+98.9%)"],
    ],
    goal: "Goal: Improve Qwen/Qwen3.5-35B-A3B BF16 output throughput (tok/s) and P95 streaming interactivity across concurrency 1 and 16 on SGLang while preserving GSM8K accuracy.",
    cols: ["Node", "Status", "c16 throughput ↑", "c16 P95 interactivity ↑", "c1 throughput ↑", "GSM8K"],
    rows: [
      ["#0 Baseline (TP2 BF16)", "Mature", "221.6 tok/s", "67.7 tok/s", "155.0 tok/s", "PASS", 6.2],
      ["#1 Two-tier adaptive MTP", "Mature", "234.1 tok/s (+5.6%)", "112.8 tok/s (+66.6%)", "161.4 tok/s (+4.1%)", "PASS", 9.4],
      ["#4 Variable-width supergraph", "Mature", "242.8 tok/s (+9.6%)", "118.4 tok/s (+74.9%)", "166.8 tok/s (+7.6%)", "PASS", 13.0],
      ["#5 Unified trunk (#1 + #4)", "Mature", "242.8 tok/s (+9.6%)", "134.7 tok/s (+98.9%)", "170.4 tok/s (+9.9%)", "PASS", 16.8],
    ],
    tCols: ["Control & oversight", "Explorers", "Experimenters"],
    team: [
      ["✓ coordinator", "gpt-5.4", "Coordinating budgets & branch merge", "#cbd5e1"],
      ["● watchdog-1", "gpt-5.4 · high", "Curating session knowledge base (2 reviews)", "#a78bfa"],
      ["✓ checker-1", "claude-opus-4-6", "Checking proposals, full files & parity", "#52b788"],
      ["✓ explorer-1", "gpt-5.4", "Concluded #4 variable-width supergraph", "#52b788"],
      ["● explorer-2", "gpt-5.4", "Testing #3 prefill MoE reduction", "#60a5fa"],
      ["✓ explorer-4", "claude-opus-4-6", "Merged #1 + #4 into unified trunk #5", "#52b788"],
      ["● experimenter-1", "gpu-slot-0", "Running StudyChat c16 & c1 on #3", "#60a5fa"],
      ["✓ experimenter-2", "gpu-slot-1", "Verified GSM8K & cleanup on #5", "#52b788"],
    ],
    kbHead: "Accumulated domain & workflow knowledge (knowledge_base/)",
    kb: [
      ["speculative/variable-width-supergraph.md", "Capturing verify, accept, and draft launch in one multi-bucket CUDA graph removes host sync gaps (+9.6% c16 throughput)."],
      ["scheduler/decode-headroom-kv-pacing.md", "Reserving decode page headroom during long-context prefill chunks prevents P95 inter-token latency spikes."],
      ["prefill/static-2k-chunk-regression.md", "Fixed 2K prefill chunks under-fill MoE grouped GEMMs on BF16 A100 (#2 retired; avoid repeating in later branches)."],
    ],
  },
  zh: {
    wp: "工作进展",
    term: "终端",
    run1: "● 正在启动 · 00:00:04",
    run2: "● 运行中 · 02:18:10",
    run3: "● 运行中 · 03:05:12",
    cmd: "forersi --session sglang-throughput \\\n  --workflow inference \\\n  --model gpt-5.4 \\\n  --task tasks/inference/sglang-throughput_zh.md",
    logs: [
      "✓ 已校验本地 Agent 凭据与隔离工作区环境",
      "✓ 多角色团队已就绪：1 Coordinator · 4 Explorer · Checker · 2 Experimenter · 1 Watchdog",
      "✓ 共享权重与热评测环境准备完毕，正在打开工作进展视图…",
    ],
    tabExp: "探索图",
    tabCurve: "进展曲线",
    tabTeam: "Agent 团队",
    dTabs: ["概览", "节点 #5 详情", "任务知识库 (3)", "成本与用量"],
    mhA: ["✓ 1 已成熟", "● 3 实验中", "○ 0 未采纳", "workflow: inference · 估算成本 $38.40 · 96.2M tok"],
    mhB: ["✓ 3 已成熟", "● 1 实验中", "○ 1 未采纳", "workflow: inference · 估算成本 $86.10 · 221.5M tok"],
    mhC: ["✓ 4 已成熟", "● 1 实验中", "○ 1 未采纳", "workflow: inference · 估算成本 $112.60 · 294.0M tok"],
    wd1: "◈ 巡查报告 #1 · 阶段进展审视",
    wd2: "◈ 巡查报告 #2 · 分支合流建议",
    nodes: [
      ["#0 初始基线 (TP2 BF16)", "Qwen3.5-35B-A3B · 并发 1/16", "✓ c16  221.6 tok/s"],
      ["#1 两档自适应投机步长", "explorer-1 · 消除规划同步", "✓ c16  234.1 tok/s (+5.6%)"],
      ["#2 固定 2K 预填充分块", "explorer-3 · 静态切片对照", "○ c16  218.9 tok/s (-1.2%)"],
      ["#3 预填充 MoE 归约融合", "explorer-2 · 通信算子融合", "● 正在评测 StudyChat c16…"],
      ["#4 异构变宽块验超级图", "explorer-1 · 全周期 CUDA 图", "✓ c16  242.8 tok/s (+9.6%)"],
      ["#5 统一主干合流 (#1 + #4)", "explorer-4 · 互补方案整合", "✓ p95  134.7 tok/s (+98.9%)"],
    ],
    goal: "优化目标：在保持 GSM8K 准确度不变的前提下，提升 SGLang 上 BF16 Qwen/Qwen3.5-35B-A3B 在并发 1 与 16 下的输出吞吐量（tok/s）与 P95 流式交互速度。",
    cols: ["节点", "状态", "c16 输出吞吐 ↑", "c16 P95 交互速度 ↑", "c1 输出吞吐 ↑", "GSM8K"],
    rows: [
      ["#0 初始基线 (TP2 BF16)", "已成熟", "221.6 tok/s", "67.7 tok/s", "155.0 tok/s", "通过", 6.2],
      ["#1 两档自适应投机步长", "已成熟", "234.1 tok/s (+5.6%)", "112.8 tok/s (+66.6%)", "161.4 tok/s (+4.1%)", "通过", 9.4],
      ["#4 异构变宽块验超级图", "已成熟", "242.8 tok/s (+9.6%)", "118.4 tok/s (+74.9%)", "166.8 tok/s (+7.6%)", "通过", 13.0],
      ["#5 统一主干合流 (#1 + #4)", "已成熟", "242.8 tok/s (+9.6%)", "134.7 tok/s (+98.9%)", "170.4 tok/s (+9.9%)", "通过", 16.8],
    ],
    tCols: ["全局与巡检", "探索池 (Explorers)", "实验池 (Experimenters)"],
    team: [
      ["✓ coordinator", "gpt-5.4", "统筹资源预算与分支合流进度", "#cbd5e1"],
      ["● watchdog-1", "gpt-5.4 · high", "跨分支巡检并整理会话知识库（2 份报告）", "#a78bfa"],
      ["✓ checker-1", "claude-opus-4-6", "独立盲审候选方案、改动文件与评测口径", "#52b788"],
      ["✓ explorer-1", "gpt-5.4", "已完成 #4 异构变宽块验超级图结项", "#52b788"],
      ["● explorer-2", "gpt-5.4", "正在跟进 #3 预填充 MoE 归约实验", "#60a5fa"],
      ["✓ explorer-4", "claude-opus-4-6", "将 #1 与 #4 合流为主干 #5", "#52b788"],
      ["● experimenter-1", "gpu-slot-0", "运行 #3 StudyChat 并发 16 与并发 1 评测", "#60a5fa"],
      ["✓ experimenter-2", "gpu-slot-1", "完成 #5 GSM8K 生成质量核验并确认清理", "#52b788"],
    ],
    kbHead: "会话持续沉淀的领域经验（knowledge_base/）",
    kb: [
      ["speculative/variable-width-supergraph.md", "将目标验证、接受与草稿前向纳入同一多桶 CUDA Graph，消除主机同步间隙（并发 16 吞吐 +9.6%）。"],
      ["scheduler/decode-headroom-kv-pacing.md", "长上下文预填充分块期间预留解码页余量，显著降低并发 16 下的 P95 尾延迟。"],
      ["prefill/static-2k-chunk-regression.md", "固定 2K 窄切片导致 A100 BF16 上 MoE 分组矩阵乘利用率不足（#2 已归档，避免后续重复尝试）。"],
    ],
  },
};

/* Three representative ForeRSI interactive workspace sessions */
window.FORERSI_SCENARIOS = [
  /* Scenario 1: Task Workflow - SGLang Inference Optimization */
  {
    id: "sglang",
    tab: { en: "Inference (SGLang)", zh: "推理优化（SGLang）" },
    session: "sglang-throughput",
    state: { en: "● Running · 03:05:12", zh: "● 运行中 · 03:05:12" },
    counts: {
      en: ["✓ 4 Mature", "● 1 Experimenting", "○ 1 Not adopted"],
      zh: ["✓ 4 已成熟", "● 1 实验中", "○ 1 未采纳"],
    },
    summary: "workflow: inference · Est. cost $112.60 · 294.0M tok",
    defaultNode: "5",
    goal: {
      en: "Goal: Improve Qwen/Qwen3.5-35B-A3B BF16 output throughput (tok/s) and P95 streaming interactivity across concurrency 1 and 16 on SGLang while preserving GSM8K accuracy.",
      zh: "优化目标：在保持 GSM8K 准确度不变的前提下，提升 SGLang 上 BF16 Qwen/Qwen3.5-35B-A3B 在并发 1 与 16 下的输出吞吐量（tok/s）与 P95 流式交互速度。",
    },
    sidebar: [
      ["global", [["coordinator", true, "gpt-5.4"]]],
      ["explorers", [["explorer-1", true, "#4"], ["explorer-2", true, "#3"], ["explorer-3", false, "#2"], ["explorer-4", true, "#5"]]],
      ["checkers", [["checker-1", true, "review"]]],
      ["experimenters", [["experimenter-1", true, "slot-0"], ["experimenter-2", true, "slot-1"]]],
      ["watchdogs", [["watchdog-1", true, "2 rev"]]],
    ],
    team: {
      cols: {
        en: ["Control & oversight", "Explorers", "Experimenters"],
        zh: ["全局与巡检", "探索池 (Explorers)", "实验池 (Experimenters)"],
      },
      c0: [
        ["✓ coordinator", "gpt-5.4", { en: "Coordinating budgets & branch merge", zh: "统筹资源预算与分支合流" }, "#253349"],
        ["● watchdog-1", "gpt-5.4 · high", { en: "Curating knowledge base (2 reviews)", zh: "跨分支巡检与知识整理 (2 份报告)" }, "#5b4699"],
        ["✓ checker-1", "claude-opus-4-6", { en: "Checking proposals & test parity", zh: "独立核查候选方案与评测口径" }, "#1f6f43"],
      ],
      c1: [
        ["✓ explorer-1", "gpt-5.4", { en: "Concluded #4 CUDA supergraph", zh: "完成 #4 变宽块验超级图结项" }, "#1f6f43"],
        ["● explorer-2", "gpt-5.4", { en: "Testing #3 prefill MoE reduction", zh: "跟进 #3 预填充 MoE 归约实验" }, "#1d5fa3"],
        ["✓ explorer-4", "claude-opus-4-6", { en: "Merged #1 + #4 into trunk #5", zh: "将 #1 与 #4 合流为主干 #5" }, "#1f6f43"],
      ],
      c2: [
        ["● experimenter-1", "gpu-slot-0", { en: "Running StudyChat c16 on #3", zh: "运行 #3 StudyChat 并发 16 评测" }, "#1d5fa3"],
        ["✓ experimenter-2", "gpu-slot-1", { en: "Verified GSM8K & cleanup on #5", zh: "完成 #5 GSM8K 核验与环境清理" }, "#1f6f43"],
      ],
    },
    nodes: [
      {
        id: "0", kind: "mature", x: 18, y: 124, w: 214, h: 74, parents: [],
        card: {
          en: ["#0 Baseline (TP2 BF16)", "Qwen3.5-35B-A3B · c1 & c16", "✓ c16 221.6 tok/s"],
          zh: ["#0 初始基线 (TP2 BF16)", "Qwen3.5-35B-A3B · 并发 1/16", "✓ c16 221.6 tok/s"],
        },
        title: { en: "#0: Reference SGLang Baseline", zh: "#0：SGLang 起始评测基线" },
        notes: {
          en: [
            "Established clean reference measurements across concurrency 1 (155.0 tok/s) and concurrency 16 (221.6 tok/s, P95 interactivity 67.7 tok/s).",
            "Prepared shared read-only model weights and repeatable benchmark harness for downstream branches.",
          ],
          zh: [
            "建立并发 1（155.0 tok/s）与并发 16（221.6 tok/s，P95 交互速度 67.7 tok/s）的基准数据。",
            "打通跨分支复用的权重环境与标准化评测脚本。",
          ],
        },
        file: "explorations/0-baseline/progress.md",
        diff: [
          ["h", "@@ Baseline #0 Measurements (StudyChat) @@"],
          ["a", "+ c16 throughput: 221.6 tok/s | p95: 67.7 tok/s"],
          ["a", "+ c1  throughput: 155.0 tok/s | p95: 89.9 tok/s"],
        ],
      },
      {
        id: "1", kind: "mature", x: 266, y: 34, w: 222, h: 74, parents: ["0"],
        card: {
          en: ["#1 Two-tier adaptive MTP", "explorer-1 · speculative step", "✓ c16 234.1 tok/s (+5.6%)"],
          zh: ["#1 两档自适应投机步长", "explorer-1 · 消除规划同步", "✓ c16 234.1 tok/s (+5.6%)"],
        },
        title: { en: "#1: Two-Tier Adaptive Speculative Step Dispatch", zh: "#1：两档自适应投机步长调度" },
        notes: {
          en: [
            "Removed host-side speculative draft planning sync and selected draft depth directly from active batch concurrency.",
            "Improved concurrency-16 throughput by +5.6% and reduced mean inter-token latency by 28.9%.",
          ],
          zh: [
            "移除主机侧草稿规划同步开销，按实时批大小自适应切换两档投机步长。",
            "并发 16 输出吞吐提升 5.6%，平均 token 间延迟下降 28.9%。",
          ],
        },
        file: "python/sglang/srt/speculative/eagle_worker.py",
        diff: [
          ["h", "@@ -218,6 +218,7 @@ def select_spec_steps(batch_size):"],
          ["d", "-   plan = build_host_draft_schedule(batch_size)"],
          ["a", "+   return STEPS_LOW if batch_size <= 2 else STEPS_HIGH"],
        ],
      },
      {
        id: "2", kind: "retired", x: 266, y: 124, w: 222, h: 74, parents: ["0"],
        card: {
          en: ["#2 Static 2K chunked prefill", "explorer-3 · fixed slice", "○ c16 218.9 tok/s (-1.2%)"],
          zh: ["#2 固定 2K 预填充分块", "explorer-3 · 静态切片对照", "○ c16 218.9 tok/s (-1.2%)"],
        },
        title: { en: "#2: Static 2K Prefill Slice (Not Adopted)", zh: "#2：固定 2K 预填充分块（未采纳）" },
        notes: {
          en: [
            "Measured a 1.2% throughput regression at concurrency 16 due to lower MoE grouped-GEMM occupancy on small slices.",
            "Retired cleanly and recorded in Task knowledge so later branches favor decode-aware dynamic pacing.",
          ],
          zh: [
            "实测并发 16 吞吐回退 1.2%，原因是固定窄分块降低了 MoE 分组矩阵乘的算力利用率。",
            "按实测结论归档为未采纳，并将原因记入知识库供后续分支参考。",
          ],
        },
        file: "explorations/2-static-2k-chunk/conclusion.md",
        diff: [
          ["h", "@@ Branch Conclusion: Not Adopted @@"],
          ["d", "- chunk_prefill_size = 2048  # c16: 218.9 tok/s (-1.2%)"],
          ["a", "+ Recorded MoE occupancy floor in knowledge_base/"],
        ],
      },
      {
        id: "3", kind: "active", x: 266, y: 214, w: 222, h: 74, parents: ["0"],
        card: {
          en: ["#3 Prefill MoE reduction", "explorer-2 · fused all-reduce", "● evaluating StudyChat…"],
          zh: ["#3 预填充 MoE 归约融合", "explorer-2 · 通信算子融合", "● 正在评测 StudyChat…"],
        },
        title: { en: "#3: Fused Prefill MoE Reduction (In Evaluation)", zh: "#3：预填充 MoE 归约融合（实验中）" },
        notes: {
          en: [
            "Passed standalone single-layer kernel accuracy check; currently running canonical StudyChat evaluation on gpu-slot-0.",
          ],
          zh: [
            "单算子数值一致性校验已通过，当前正在 gpu-slot-0 上运行 StudyChat 正式评测。",
          ],
        },
        file: "python/sglang/srt/layers/moe/ep_moe.py",
        diff: [
          ["h", "@@ -142,5 +142,6 @@ def forward_prefill_moe(hidden_states):"],
          ["a", "+   return fused_moe_allreduce_epilogue(routed_out, residual)"],
        ],
      },
      {
        id: "4", kind: "mature", x: 522, y: 34, w: 222, h: 74, parents: ["1"],
        card: {
          en: ["#4 Variable-width supergraph", "explorer-1 · CUDA graph", "✓ c16 242.8 tok/s (+9.6%)"],
          zh: ["#4 异构变宽块验超级图", "explorer-1 · 全周期 CUDA 图", "✓ c16 242.8 tok/s (+9.6%)"],
        },
        title: { en: "#4: Variable-Width Verification CUDA Supergraph", zh: "#4：异构变宽块验 CUDA 超级图" },
        notes: {
          en: [
            "Captured target model verification, token acceptance, and next-step draft launch inside one multi-bucket CUDA graph.",
            "Lifted concurrency-16 throughput to 242.8 tok/s (+9.6%) and concurrency-1 P95 interactivity by +39.4%.",
          ],
          zh: [
            "将目标验证、采样接受与下一步草稿前向完整捕获进同一张多桶 CUDA Graph。",
            "并发 16 输出吞吐提升至 242.8 tok/s（+9.6%），单并发 P95 交互速度提升 39.4%。",
          ],
        },
        file: "python/sglang/srt/model_executor/cuda_graph_runner.py",
        diff: [
          ["h", "@@ -302,6 +302,7 @@ class VerifySuperGraphRunner:"],
          ["d", "-   launch_verify(); launch_accept(); launch_draft()"],
          ["a", "+   self.captured_supergraphs[bucket_key].replay()"],
        ],
      },
      {
        id: "5", kind: "mature", x: 774, y: 124, w: 208, h: 74, parents: ["1", "4"],
        card: {
          en: ["#5 Unified trunk (#1 + #4)", "explorer-4 · synthesis", "✓ p95 134.7 tok/s (+98.9%)"],
          zh: ["#5 统一主干合流 (#1 + #4)", "explorer-4 · 方案整合", "✓ p95 134.7 tok/s (+98.9%)"],
        },
        title: { en: "#5: Synthesized Trunk Combining Adaptive MTP, Supergraph & KV Pacing", zh: "#5：整合自适应投机、超级图与 KV 准入的统一主干" },
        notes: {
          en: [
            "Integrated verified speculative supergraph (#4) with decode-aware prefill KV pacing into one clean codebase.",
            "Verified across StudyChat c1, c16 (P95 interactivity 67.7 → 134.7 tok/s) and GSM8K accuracy check.",
          ],
          zh: [
            "将已验证的变宽超级图（#4）与解码优先的 KV 预填充步进策略整合为单一整洁代码库。",
            "双并发档位与 GSM8K 生成质量全部复核通过，并发 16 P95 交互速度从 67.7 提升至 134.7 tok/s。",
          ],
        },
        file: "outputs/sglang-throughput/report.md",
        diff: [
          ["h", "@@ Verified Trunk Comparison vs #0 @@"],
          ["a", "+ c16 output_throughput : 221.6 -> 242.8 tok/s (+9.6%)"],
          ["a", "+ c16 p95_interactivity :  67.7 -> 134.7 tok/s (+98.9%)"],
          ["a", "+ c1  output_throughput : 155.0 -> 170.4 tok/s (+9.9%)"],
          ["a", "+ gsm8k_accuracy        : PASS"],
        ],
      },
    ],
    overviewCols: {
      en: ["Node", "Status", "c16 throughput ↑", "c16 P95 interactivity ↑", "c1 throughput ↑", "GSM8K"],
      zh: ["节点", "状态", "c16 输出吞吐 ↑", "c16 P95 交互速度 ↑", "c1 输出吞吐 ↑", "GSM8K"],
    },
    overviewRows: {
      en: [
        ["#0 Baseline (TP2 BF16)", "Mature", "221.6 tok/s", "67.7 tok/s", "155.0 tok/s", "PASS", false],
        ["#2 Static 2K chunked prefill", "Not adopted", "218.9 tok/s (-1.2%)", "65.4 tok/s", "154.2 tok/s", "Skipped", false],
        ["#1 Two-tier adaptive MTP", "Mature", "234.1 tok/s (+5.6%)", "112.8 tok/s (+66.6%)", "161.4 tok/s (+4.1%)", "PASS", false],
        ["#4 Variable-width supergraph", "Mature", "242.8 tok/s (+9.6%)", "118.4 tok/s (+74.9%)", "166.8 tok/s (+7.6%)", "PASS", false],
        ["#5 Unified trunk (#1 + #4)", "Mature", "242.8 tok/s (+9.6%)", "134.7 tok/s (+98.9%)", "170.4 tok/s (+9.9%)", "PASS", true],
      ],
      zh: [
        ["#0 初始基线 (TP2 BF16)", "已成熟", "221.6 tok/s", "67.7 tok/s", "155.0 tok/s", "通过", false],
        ["#2 固定 2K 预填充分块", "未采纳", "218.9 tok/s (-1.2%)", "65.4 tok/s", "154.2 tok/s", "未跑全量", false],
        ["#1 两档自适应投机步长", "已成熟", "234.1 tok/s (+5.6%)", "112.8 tok/s (+66.6%)", "161.4 tok/s (+4.1%)", "通过", false],
        ["#4 异构变宽块验超级图", "已成熟", "242.8 tok/s (+9.6%)", "118.4 tok/s (+74.9%)", "166.8 tok/s (+7.6%)", "通过", false],
        ["#5 统一主干合流 (#1 + #4)", "已成熟", "242.8 tok/s (+9.6%)", "134.7 tok/s (+98.9%)", "170.4 tok/s (+9.9%)", "通过", true],
      ],
    },
    knowledge: {
      en: [
        ["speculative/variable-width-supergraph.md", "Capturing verify, accept, and draft steps in one bucketed CUDA graph removes host-device launch gaps (+9.6% c16 throughput)."],
        ["scheduler/decode-headroom-kv-pacing.md", "Reserving decode page headroom during long-context prefill slices prevents P95 inter-token latency spikes."],
        ["prefill/static-2k-chunk-regression.md", "Fixed 2K prefill chunks under-fill MoE grouped GEMMs on BF16 A100 (#2 retired)."],
      ],
      zh: [
        ["speculative/variable-width-supergraph.md", "将目标验证、接受与草稿前向纳入同一多桶 CUDA Graph，消除小核启动同步间隙（c16 吞吐 +9.6%）。"],
        ["scheduler/decode-headroom-kv-pacing.md", "长上下文预填充分块期间预留解码页余量，避免并发 16 下的尾延迟毛刺。"],
        ["prefill/static-2k-chunk-regression.md", "固定 2K 窄切片导致 A100 BF16 上 MoE 分组矩阵乘利用率不足（#2 已归档，避免后续重复尝试）。"],
      ],
    },
    cost: {
      kpis: {
        en: [["Active runtime", "3h 05m"], ["Experiment compute", "4h 18m (2 GPU slots)"], ["Total tokens", "294.0M (95% cached)"], ["Estimated cost", "$112.60"]],
        zh: [["活跃运行时长", "3 小时 05 分"], ["实验算力耗时", "4 小时 18 分 (双卡并行)"], ["总 Token", "294.0M (缓存率 95%)"], ["估算成本", "$112.60"]],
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

  /* Scenario 2: Task Workflow - 10-Min CPU Quickstart */
  {
    id: "kaggle",
    tab: { en: "Kaggle & ML (CPU)", zh: "算法与建模（CPU）" },
    session: "kaggle-house-prices",
    state: { en: "● Completed · 00:09:42", zh: "● 已完成 · 00:09:42" },
    counts: {
      en: ["✓ 4 Mature", "✕ 1 Rejected", "◈ 2 Watchdog reviews"],
      zh: ["✓ 4 已成熟", "✕ 1 已驳回", "◈ 2 份巡查报告"],
    },
    summary: "workflow: default · CPU-only (4 threads) · Est. cost $3.40",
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
    ],
    team: {
      cols: {
        en: ["Control & oversight", "Explorers", "Experimenters"],
        zh: ["全局与巡检", "探索池 (Explorers)", "实验池 (Experimenters)"],
      },
      c0: [
        ["✓ coordinator", "claude-sonnet", { en: "10m quickstart sprint completed", zh: "已完成 10 分钟快速迭代闭环" }, "#253349"],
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
        id: "4", kind: "mature", x: 786, y: 124, w: 196, h: 74, parents: ["1", "3"],
        card: {
          en: ["#4 OOF Ridge + GBDT blend", "best_submission.csv", "✓ holdout 0.1142 (-21.9%)"],
          zh: ["#4 折外线性与树模型融合", "best_submission.csv", "✓ holdout 0.1142 (-21.9%)"],
        },
        title: { en: "#4: Out-of-Fold Linear + GBDT Ensemble & Verified Submission", zh: "#4：折外正则线性模型与树模型融合及提交文件导出" },
        notes: {
          en: [
            "Blended fold-isolated Ridge/ElasticNet predictions (#1) with GBDT predictions (#3) using weights fitted strictly on out-of-fold predictions.",
            "Lowered holdout log-RMSE by 21.9% (0.1462 → 0.1142) and exported verified best_submission.csv.",
          ],
          zh: [
            "仅在开发集折外预测上拟合融合权重，结合线性外推能力（#1）与树模型非线性分裂（#3）。",
            "独立留出集误差整体降低 21.9%（0.1462 → 0.1142），导出通过格式校验的 best_submission.csv。",
          ],
        },
        file: "outputs/kaggle-house-prices/report.md",
        diff: [
          ["h", "@@ Final CPU Quickstart Summary (9m 42s) @@"],
          ["a", "+ cv_log_rmse      : 0.1448 -> 0.1131 (-21.9%)"],
          ["a", "+ holdout_log_rmse : 0.1462 -> 0.1142 (-21.9%)"],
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
        ["features/structural-area-interactions.md", "Combining basement + 1st/2nd floor SF with overall quality captures primary log-price variance across both linear and tree models."],
        ["validation/fold-local-transforms.md", "Keep skew statistics, target encoders, and outlier filtering strictly inside training folds so CV tracks locked holdout within 0.0015."],
      ],
      zh: [
        ["features/structural-area-interactions.md", "总建筑面积与整体建造品质的组合特征在线性模型与树模型上均带来最显著的泛化增益。"],
        ["validation/fold-local-transforms.md", "偏态参数、目标编码与异常点过滤严格限制在训练折内部后，5 折 CV 与独立留出集走势高度一致。"],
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

  /* Scenario 3: RSI Workflow (--workflow rsi-default) */
  {
    id: "rsi",
    tab: { en: "Improve workflow", zh: "改进工作流（rsi-default）" },
    session: "rsi-inference",
    state: { en: "● Completed · reusable workflow saved", zh: "● 已完成 · 已产出可复用工作流目录" },
    counts: {
      en: ["✓ 3 Mature", "○ 1 Not adopted"],
      zh: ["✓ 3 已成熟", "○ 1 未采纳"],
    },
    summary: "workflow: rsi-default · 1 Coordinator · 1 Supervisor · 1 Checker",
    defaultNode: "3",
    goal: {
      en: "Goal: Audit prior inference task trajectories, refine workflow hooks and role prompts in isolated candidate directories, validate on a real task run, and deliver a reusable --workflow <dir>.",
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
        zh: ["全局统筹", "Supervisor（编写与验证工作流）", "Checker（独立终审）"],
      },
      c0: [
        ["✓ coordinator", "claude-opus-4-6", { en: "Clarified validation task & budgets", zh: "明确验证任务与资源预算" }, "#253349"],
      ],
      c1: [
        ["✓ supervisor-1", "claude-opus-4-6 · high", { en: "Refined workflow.py & validated on inner run", zh: "重构候选工作流并在真实会话上验证" }, "#5b4699"],
      ],
      c2: [
        ["✓ checker-1", "gpt-5.4 · high", { en: "Verified workflow code & inner task gains", zh: "独立核查工作流代码与内层任务实测增益" }, "#1f6f43"],
      ],
    },
    nodes: [
      {
        id: "0", kind: "mature", x: 28, y: 124, w: 224, h: 74, parents: [],
        card: {
          en: ["#0 workflows/inference", "read-only starting workflow", "✓ registered baseline"],
          zh: ["#0 内置 inference 工作流", "只读起始工作流快照", "✓ 已登记起始基线"],
        },
        title: { en: "#0: Snapshot of Built-in Inference Workflow", zh: "#0：内置 Inference 工作流起始快照" },
        notes: {
          en: [
            "Registered workflow.py, prompts/, and knowledge_base/ as #0 and audited prior session logs to identify recurring cold-start and multi-change bundling waste.",
          ],
          zh: [
            "将 workflow.py、prompts/ 与 knowledge_base/ 登记为 #0，并通过分析前序运行记录定位冷启动重测与多改动混绑等共性耗时瓶颈。",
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
          zh: ["#2 共享热底座与校验钩子", "validate_experiment_report", "✓ 加速分层验证"],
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
          ["h", "@@ class RefinedInferenceWorkflow(InferenceWorkflow): @@"],
          ["a", "+ def validate_experiment_report(self, item, report):"],
          ["a", "+     verify_sample_parity(self.pool.baseline(), report)"],
          ["a", "+     return super().validate_experiment_report(item, report)"],
        ],
      },
      {
        id: "3", kind: "mature", x: 594, y: 124, w: 266, h: 74, parents: ["2"],
        card: {
          en: ["#3 Validated reusable workflow", "forersi --workflow <dir>", "✓ promoted after real run"],
          zh: ["#3 实测定稿可复用工作流目录", "forersi --workflow <dir>", "✓ 真实会话验证通过"],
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
        ["#0 workflows/inference", "Mature", "100% (baseline)", "Default", "Reference baseline", false],
        ["#1 Verbose prompt checklist", "Not adopted", "+58%", "None", "Skipped (superseded by #2)", false],
        ["#2 Shared warm harness & hooks", "Mature", "-15%", "validate_experiment_report", "Local & smoke verified", false],
        ["#3 Validated reusable workflow", "Mature", "-18%", "Parity + synthesis flow", "Faster convergence on live run", true],
      ],
      zh: [
        ["#0 内置 inference 工作流", "已成熟", "100% (起始基线)", "默认", "起始参考基线", false],
        ["#1 冗长提示词规则清单", "未采纳", "+58%", "无", "已由 #2 机制替代", false],
        ["#2 共享热底座与校验钩子", "已成熟", "-15%", "validate_experiment_report", "本地加载与快筛通过", false],
        ["#3 实测定稿可复用工作流目录", "已成熟", "-18%", "数据完整性 + 合流机制", "真实会话验证收敛更快", true],
      ],
    },
    knowledge: {
      en: [
        ["meta-knowledge/hooks-over-prompt-walls.md", "Enforce deterministic measurement invariants in workflow.py validation hooks while keeping standing role prompts concise."],
        ["meta-knowledge/warm-screening-funnel.md", "Preparing a shared warm harness once up front lets Explorers discard weak ideas in seconds before full benchmarks."],
      ],
      zh: [
        ["meta-knowledge/hooks-over-prompt-walls.md", "确定性的数据与状态校验应放在 workflow.py 钩子中执行，让常驻提示词保持简明清晰。"],
        ["meta-knowledge/warm-screening-funnel.md", "开局一次性备好跨分支共享热环境，能用轻量快筛低成本排除无效改动。"],
      ],
    },
    cost: {
      kpis: {
        en: [["Workflow", "--workflow rsi-default"], ["Roles", "Coordinator · Supervisor · Checker"], ["Total tokens", "31.5M"], ["Estimated cost", "$26.90"]],
        zh: [["运行工作流", "--workflow rsi-default"], ["角色配置", "Coordinator · Supervisor · Checker"], ["总 Token", "31.5M"], ["估算成本", "$26.90"]],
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
      en: "c16 P95 streaming interactivity step-frontier (higher is better)",
      zh: "并发 16 P95 流式交互速度阶梯演进曲线（越高越好）",
    },
    yTop: "140 tok/s",
    yBase: "#0  67.7",
    higherBetter: true,
    yMin: 58,
    yMax: 142,
    baseVal: 67.7,
    points: [
      { t: 0.06, val: 67.7, kind: "base", id: "0", label: "#0  67.7" },
      { t: 0.30, val: 112.8, kind: "step", id: "1", label: "#1  112.8 (+66.6%)" },
      { t: 0.46, val: 65.4, kind: "gated", id: "2", label: "#2  65.4 (retired)" },
      { t: 0.66, val: 118.4, kind: "step", id: "4", label: "#4  118.4 (+74.9%)" },
      { t: 0.88, val: 134.7, kind: "win", id: "5", label: "#5  134.7 (+98.9%) ★" },
    ],
    lanes: [
      ["explorer-1..4", "#2563eb", [[0.03, 0.25], [0.28, 0.42], [0.47, 0.61], [0.73, 0.84]]],
      ["experimenter", "#d97706", [[0.04, 0.08], [0.24, 0.30], [0.41, 0.46], [0.60, 0.66], [0.82, 0.88]]],
      ["checker", "#059669", [[0.08, 0.11], [0.30, 0.33], [0.66, 0.69], [0.88, 0.93]]],
      ["watchdog", "#7c3aed", [[0.34, 0.38], [0.70, 0.74], [0.93, 0.97]]],
    ],
  },
  kaggle: {
    title: {
      en: "Locked holdout log-RMSE step-frontier (lower is better)",
      zh: "冻结独立留出集 log-RMSE 误差下降曲线（越低越好）",
    },
    yTop: "0.110",
    yBase: "#0  0.1462",
    higherBetter: false,
    yMin: 0.109,
    yMax: 0.151,
    baseVal: 0.1462,
    points: [
      { t: 0.06, val: 0.1462, kind: "base", id: "0", label: "#0  0.1462" },
      { t: 0.31, val: 0.1241, kind: "step", id: "1", label: "#1  0.1241 (-15.1%)" },
      { t: 0.48, val: 0.1462, kind: "gated", id: "2", label: "#2  Checker ✕ leakage" },
      { t: 0.69, val: 0.1186, kind: "step", id: "3", label: "#3  0.1186 (-18.9%)" },
      { t: 0.89, val: 0.1142, kind: "win", id: "4", label: "#4  0.1142 (-21.9%) ★" },
    ],
    lanes: [
      ["explorer-1..2", "#2563eb", [[0.03, 0.25], [0.28, 0.43], [0.51, 0.63], [0.73, 0.83]]],
      ["experimenter", "#d97706", [[0.04, 0.08], [0.25, 0.31], [0.63, 0.69], [0.83, 0.89]]],
      ["checker", "#dc2626", [[0.31, 0.34], [0.44, 0.49], [0.69, 0.72], [0.89, 0.94]]],
      ["watchdog", "#7c3aed", [[0.49, 0.53], [0.94, 0.98]]],
    ],
  },
  rsi: {
    title: {
      en: "Standing prompt footprint & inner screening overhead (lower is better)",
      zh: "常驻提示词体积与首波无效评测开销下降曲线（越低越好）",
    },
    yTop: "-20%",
    yBase: "#0  100%",
    higherBetter: false,
    yMin: 76,
    yMax: 112,
    baseVal: 100,
    points: [
      { t: 0.08, val: 100, kind: "base", id: "0", label: "#0  100% baseline" },
      { t: 0.38, val: 100, kind: "gated", id: "1", label: "#1  +58% prompt retired" },
      { t: 0.66, val: 85, kind: "step", id: "2", label: "#2  -15% + Python hooks" },
      { t: 0.89, val: 82, kind: "win", id: "3", label: "#3  -18% live verified ★" },
    ],
    lanes: [
      ["coordinator", "#2563eb", [[0.02, 0.10]]],
      ["supervisor", "#7c3aed", [[0.10, 0.35], [0.40, 0.62], [0.68, 0.85]]],
      ["inner-task", "#d97706", [[0.60, 0.67], [0.82, 0.90]]],
      ["checker", "#059669", [[0.35, 0.40], [0.66, 0.69], [0.90, 0.96]]],
    ],
  },
};

/* Animated Before/After Engineering Mechanism Breakdowns */
window.FORERSI_MECHANISMS = [
  {
    kicker: { en: "DECODE CYCLE SYNTHESIS · #1 + #4 → #5", zh: "投机解码整周期合流 · #1 + #4 → #5" },
    title: {
      en: "Two-tier adaptive MTP + variable-width CUDA supergraph",
      zh: "两档自适应投机步长 + 变宽验证 CUDA Graph",
    },
    docKey: "infTask",
    before: {
      en: "Fixed 4-step drafting synchronizes with the host planner every cycle, launching separate verify/accept/draft kernels and paying full padding overhead at c=16.",
      zh: "固定 4 步草稿每轮都要经过主机侧同步规划，串行发射验证、接受与草稿算子，并在并发 16 下承担额外填充算力开销。",
    },
    after: {
      en: "Selects 2 or 4 speculative steps from live batch concurrency while capturing verify, accept, and next draft inside one multi-bucket CUDA supergraph (+98.9% c16 P95).",
      zh: "按实时并发直接切换两档投机步长，并将验证、采样接受与下一步草稿捕获进同一张多桶 CUDA 超级图，消除主机同步空泡（P95 +98.9%）。",
    },
    barsBefore: [
      { label: "draft", x: 0, w: 72, kind: "useful" },
      { label: "host sync gap", x: 75, w: 68, kind: "overhead" },
      { label: "padded verify", x: 146, w: 102, kind: "overhead" },
    ],
    barsAfter: [
      { label: "fused CUDA supergraph", x: 0, w: 94, kind: "useful" },
      { label: "ragged verify", x: 97, w: 54, kind: "useful" },
    ],
    afterTag: "2.0× faster (134.7 tok/s)",
  },
  {
    kicker: { en: "BLIND CHECKER GATE · #2 ✕ → #4", zh: "独立审查防泄漏拦截 · #2 ✕ → #4" },
    title: {
      en: "Catching pre-split target leakage before it enters the trunk",
      zh: "在污染主干前拦截跨折目标均值数据泄漏",
    },
    docKey: "cpuTask",
    before: {
      en: "Computing Neighborhood mean house prices on full train.csv prior to KFold.split leaks validation targets into training features, inflating CV while degrading generalization.",
      zh: "在交叉验证切分前对全量数据计算街区目标均值，会把验证折答案泄漏进训练特征，产生看似很高但无法泛化的虚假分数。",
    },
    after: {
      en: "Independent Checker inspects features.py, blocks #2, and verifies that all target encoders, skew transforms, and OOF blend weights fit strictly inside training folds (-21.9% holdout error).",
      zh: "独立 Checker 审查特征代码并驳回 #2，确保所有目标编码、偏态变换与折外融合权重严格在训练折内拟合（独立测试集误差降低 21.9%）。",
    },
    barsBefore: [
      { label: "pre-split full mean", x: 0, w: 112, kind: "gated" },
      { label: "leaked CV score", x: 115, w: 124, kind: "gated" },
    ],
    barsAfter: [
      { label: "KFold split", x: 0, w: 62, kind: "useful" },
      { label: "fold-local OOF + Checker ✓", x: 65, w: 120, kind: "useful" },
    ],
    afterTag: "-21.9% holdout error",
  },
  {
    kicker: { en: "WORKFLOW RSI · --workflow rsi-default", zh: "工作流自我演进 · --workflow rsi-default" },
    title: {
      en: "Deterministic Python validation hooks & minute-0 shared warm harness",
      zh: "代码级提交校验钩子与开局共享热评测底座",
    },
    docKey: "wf",
    before: {
      en: "Stacking 110 lines of static prompt reminders bloats context (+58%) while still letting unscreened branches enter slow cold-boot full benchmarks.",
      zh: "在常驻提示词里堆叠上百行文字提醒不仅让上下文膨胀 58%，仍无法阻止未经快筛的改动直接进入漫长的冷启动全量测试。",
    },
    after: {
      en: "Supervisor moves parity checks into validate_experiment_report() and prepares a shared warm harness once up front, saving a fast --workflow <dir> package.",
      zh: "Supervisor 将数据完整性校验移入 workflow.py 钩子并规范开局共享热环境快筛，经真实任务验证后保存为可直接复用的工作流目录。",
    },
    barsBefore: [
      { label: "bloated prompt + cold boot", x: 0, w: 142, kind: "overhead" },
      { label: "late parity fail", x: 145, w: 94, kind: "gated" },
    ],
    barsAfter: [
      { label: "warm probe + hook", x: 0, w: 84, kind: "useful" },
      { label: "verified full run ✓", x: 87, w: 86, kind: "useful" },
    ],
    afterTag: "-18% overhead",
  },
];
