<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `rsi-default`

`RsiDefaultWorkflow` (`--workflow rsi-default`, ForeRSI's default CLI entry workflow when `--workflow` is omitted) runs a two-layer RSI loop that treats a task workflow package as live code to diagnose and evolve against real inner task sessions (`task-default`, `task-inference`, or a custom workflow directory). `Supervisor` sleeps at zero idle tokens while the inner session progresses normally, wakes on milestone or anomaly pulses to inspect raw SQLite records and transcripts, authors delta-only candidate workflow directories, and hot-switches them onto the inner run with falsifiable first-lap hypotheses. Every promoted workflow candidate passes a two-pass fresh cross-family blind `Checker` review and produces a standalone workflow directory alongside `shared/upstream_graduation.md`.

## Run it

```bash
forersi --session rsi-inference \
  --reference sglang-throughput \
  --task tasks/rsi-default/rsi-inference.md
```

## Package layout

| Path | Responsibility |
| --- | --- |
| `workflow.py` | `RsiDefaultWorkflow` host managing inner-session bindings, optional outer `sidecar-watchdog` attachment (`Watchdog` quota), combined outer and inner budget accounting, and graduation handoff notes |
| `supervision_loop.py` | Declarative supervision state graph, zero-prose physical telemetry headers, reactive inner-session wakeups, and two-pass blind `Checker` verification |
| `tools.py` | `Coordinator`, `Supervisor`, and `Checker` roles, mutual self/inner anti-corruption audits, delta-only candidate scaffolding, live `.workflow-switch` staging, and causal inner Watchdog resets |
| `checkpoint.py` | Durable checkpoint model tracking managed inner sessions, active first-lap hypotheses, and review schedules |
| `prompts/` | Jinja2 templates for inner-run diagnosis, workflow overlay authoring, and two-pass blind verification |
| `knowledge_base/` | Built-in Workflow-layer SDK and process-design knowledge articles |
