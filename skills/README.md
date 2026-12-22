<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Optional Skills

English | [简体中文](README_zh.md)

ForeRSI mounts optional Agent Skills into working roles on demand while keeping your own CLI default skills untouched. Any folder containing a `SKILL.md` file counts as a leaf skill, and you can organize skills under nested category directories of any depth.

## Public and private skill directories

ForeRSI searches five locations in priority order when resolving `--skill` or `BaseWorkflow.skills`:

1. Explicit local directory or `SKILL.md` file path (`./my-skill` or `/abs/path/to/my-skill`)
2. Workspace or repository private skills under `local/skills/` (ignored by Git)
3. Workspace or repository public skills under `skills/`
4. User-level private skills under `~/.config/forersi/skills/` (or `%APPDATA%\forersi\skills` on Windows)
5. Public packaged skills bundled with ForeRSI under `skills/` (installed into `share/forersi/skills/`)

## Skill layout

Place `SKILL.md` with YAML frontmatter (`name` and `description`) at the root of each leaf skill directory alongside any helper scripts or reference notes:

```text
local/skills/
└── inference/
    └── profiling/
        └── torch-profiler/
            ├── SKILL.md
            └── scripts/
                └── trace_summary.py
```

Minimal `SKILL.md` example:

```markdown
---
name: torch-profiler
description: Capture matched-load PyTorch execution traces and reconcile GPU kernel time against host launch stalls.
---

# PyTorch profiler guide

Run `scripts/trace_summary.py` against a warmed steady-state window and compare before and after traces under identical concurrency.
```

## Mount skills from the CLI or Python SDK

Mount a single leaf skill by bare name, relative category path, or filesystem path, or pass a parent category folder to mount every leaf skill inside it:

```bash
forersi --session sglang-opt --task tasks/inference/sglang-throughput.md --skill torch-profiler
forersi --session sglang-opt --task tasks/inference/sglang-throughput.md --skill inference/profiling
forersi resume --session sglang-opt --skill ./custom-kernel-skill
```

Each session snapshots mounted skills into `<session>/runtime/skills/` so detached runs, `forersi resume`, relocated session folders, and managed `rsi-default` inner runs stay self-contained. Blind `Checker` reviews and read-only `forersi check` walkthroughs never mount optional task skills.
