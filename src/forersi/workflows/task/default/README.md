<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-default`

`TaskDefaultWorkflow` (`--workflow task-default`) is ForeRSI's general-purpose Task-layer workflow for software engineering, tabular modeling, algorithm competitions, and open-ended research, running either as a direct single-layer session or as the inner task workflow evolved by the default two-layer `rsi-default` loop. An `Explorer` pool studies primary sources, implements one testable hypothesis per isolated Git worktree, and co-submits verified breakthrough notes, while an `Experimenter` pool leases shared hardware slots to run benchmarks. Attached `Checker` and `Watchdog` sidecars verify promotions and knowledge notes blindly in fresh contexts and break drifted turns early without ghostwriting session files.

## Run it

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

## Package layout

| Path | Responsibility |
| --- | --- |
| `workflow.py` | Public `TaskDefaultWorkflow` class, custom workflow SDK hooks, TUI topology metadata, and Watchdog/overlay coordination |
| `overlay.py` | Dynamic workflow directory overlay compiler, Jinja2 inheritance link validator, and `<1ms` switch state writer |
| `state_machine.py` | Declarative small-step state graphs for `Explorer` and `Experimenter`, per-slot state containers, and dynamic active-slot scaling |
| `explorer_driver.py` | Per-slot `Explorer` loop driving primary research, baseline bring-up, local probe checks, branch conclusions, and dead-end autopsies |
| `experimenter_driver.py` | Hardware unit lease table and `Experimenter` execution loop for foreground and detached background benchmarks |
| `tools.py` | `Coordinator`, `Explorer`, and `Experimenter` agent classes plus step-gated MCP submission and open-web research tools |
| `reference_adoption.py` | Read-only `--reference` frontier inspection, workspace snapshot reconstruction, and cross-session knowledge import |
| `checkpoint.py` | Durable JSON checkpoint schema and atomic save/restore helpers |
| `prompts/` | Role Jinja2 templates with named blocks for subclass overrides |
| `knowledge_base/` | Built-in task and workflow knowledge articles |
