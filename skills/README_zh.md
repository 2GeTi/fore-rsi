<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# 可选技能目录

[English](README.md) | 简体中文

ForeRSI 支持按需向工作角色挂载外部 Agent Skill，同时完整保留本机各 CLI 默认的全局技能。任何包含 `SKILL.md` 的文件夹都会识别为一个叶子技能，可以按任意深度的多级分类子目录组织。

## 公共与私有技能目录

解析 `--skill` 或 `BaseWorkflow.skills` 时，ForeRSI 按以下优先级依次查找：

1. 显式传入的本地目录或 `SKILL.md` 文件路径（例如 `./my-skill` 或 `/abs/path/to/my-skill`）
2. 项目或仓库下的私有目录 `local/skills/`（已由 Git 忽略，同名优先覆盖公共技能）
3. 项目或仓库下的公共目录 `skills/`
4. 用户全局私有目录 `~/.config/forersi/skills/`（Windows 为 `%APPDATA%\forersi\skills`）
5. ForeRSI 随包发行的公共目录 `skills/`（打包安装至 `share/forersi/skills/`）

## 技能目录结构

在每个叶子技能根目录下放置带 `name` 与 `description` 头部元信息的 `SKILL.md`，并按需附带脚本或参考说明：

```text
local/skills/
└── inference/
    └── profiling/
        └── torch-profiler/
            ├── SKILL.md
            └── scripts/
                └── trace_summary.py
```

`SKILL.md` 最小示例：

```markdown
---
name: torch-profiler
description: 采集同负载下的 PyTorch 执行轨迹，核对 GPU 算子耗时与主机侧同步空泡。
---

# PyTorch 性能剖析说明

在预热后的稳态窗口运行 `scripts/trace_summary.py`，在相同并发负载下对比改动前后的算子耗时分布。
```

## 从命令行或 Python SDK 挂载

在命令行传入 `--skill`（或在 Python 工作流中声明 `BaseWorkflow.skills`），可按叶子技能短名、带分类的相对路径、本地目录路径或父级分类文件夹挂载。你也可以在任务书的角色分配中点名填写 `local/skills/` 或 `skills/` 下的可发现技能，由 Coordinator 在启动时自动快照：

```bash
forersi --session sglang-opt --task tasks/inference/sglang-throughput_zh.md --skill torch-profiler
forersi --session sglang-opt --task tasks/inference/sglang-throughput_zh.md --skill inference/profiling
forersi resume --session sglang-opt --skill ./custom-kernel-skill
```

会话启动或恢复时会把挂载的技能完整快照到 `<session>/runtime/skills/`，并在 `--reference` 接力会话与托管内层会话中自动继承前序快照，使后台运行、断点恢复和跨机拷贝目录都能脱离原始路径独立使用。在 `--task` 任务书中，未限定技能范围的角色或 `Explorer` 分组默认挂载全部会话技能；点名列出技能短名的分组或 `Experimenter` 则只挂载对应子集（见[按角色与 Explorer 分组差异化挂载技能](../docs/guide_zh.md#按角色与-explorer-分组差异化挂载技能)）。独立盲审 `Checker` 与 `forersi check` 只读走查不会挂载任务技能。

## 随包内置推理实验加速技能

ForeRSI 在 `skills/inference/` 下内置了五个零第三方依赖的跨平台推理实验加速技能，运行 `--workflow task-inference` 时自动挂载（其他工作流也可通过 `--skill inference` 或单个技能短名按需选挂）：

| 技能路径 | 用途与随附脚本/参考表 |
| --- | --- |
| `inference/cache-compile-and-warm-load` | 挂载宿主机持久编译与 JIT 缓存、校验 `safetensors` 分片完整性、预热主机内存 PageCache 并管理 GPU IPC 权重守护进程（`scripts/warm_weights.py`）。 |
| `inference/profile-stage-bottlenecks` | 跨 CUDA、ROCm、沐曦 MACA 与昇腾 NPU 采集并解析 Prefill/Decode 分阶段轨迹，对照上游融合与重叠目录输出三表分诊，扫描真实源码环境变量门控并计算 GEMM Roofline 可省微秒上限（`scripts/stage_trace_inventory.py`、`scripts/analyze_llm_torch_profile.py`、`scripts/diff_inventory.py`、`scripts/scan_env_gates.py`、`references/`）。 |
| `inference/replay-layer-in-seconds` | 非侵入抓取 Rank 0 主模型与投机草稿层输入张量、物理非连续 stride 及稀疏路由分布，遵循通用核正确性准则，在单张空闲加速卡上 5 秒内回放校验候选算子（`scripts/layer_capture_replay.py`）。 |
| `inference/hot-reload-live-server` | 在常驻多卡 SGLang（含外部插件与预热期预捕获投机多图）及 vLLM/vLLM-Ascend 服务上 2 到 8 秒原地热替换 Python、Triton、TileLang 与预编译 C++ 算子，带 `ProcessStateGuard` 状态守卫与原子回滚（`scripts/sglang_hot_hook.py`、`scripts/vllm_hot_extension.py`、`scripts/ast_hot_rebind.py`）。 |
| `inference/fast-screen-and-kl-verify` | 2 秒内完成无缓存与前缀缓存命中双态下的贪心、teacher-forced 概率及 `k3` KL 校验，基于随时有效置信序列提前淘汰劣化方案，并通过独立 `tmux` 或 `setsid` 远端守护会话实现与本地轮询解耦的抗 SSH 闪断评测（`scripts/fast_eval_gates.py`）。 |
