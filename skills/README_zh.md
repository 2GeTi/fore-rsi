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

可以传入叶子技能短名、带分类的相对路径或本地目录路径，也可以直接传入父级分类文件夹以一次性挂载其下全部叶子技能：

```bash
forersi --session sglang-opt --task tasks/inference/sglang-throughput_zh.md --skill torch-profiler
forersi --session sglang-opt --task tasks/inference/sglang-throughput_zh.md --skill inference/profiling
forersi resume --session sglang-opt --skill ./custom-kernel-skill
```

会话启动或恢复时会把挂载的技能完整快照到 `<session>/runtime/skills/`，确保后台运行、断点恢复、跨机拷贝目录以及 `rsi-default` 托管内层会话都能脱离原始路径独立使用。独立盲审 `Checker` 与 `forersi check` 只读走查不会挂载任务技能。
