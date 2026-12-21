<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-checker`

`SidecarCheckerWorkflow` (`--workflow sidecar-checker`) runs fresh-context cross-family blind verification over baseline setups, `--reference` node imports, candidate branch promotions, co-submitted breakthrough knowledge notes, and whole-task stop conditions. Each review starts in a clean conversation anchored by a zero-prose physical telemetry header and an isolated checkout snapshot so the reviewer checks raw diffs, evaluation parity, and claims without author persuasion. It mounts automatically inside task workflows and also runs standalone against any saved session via `--reference`.

## Run it

```bash
forersi --session verify-round1 \
  --workflow sidecar-checker \
  --reference sglang-round1
```

## Package layout

| Path | Responsibility |
| --- | --- |
| `workflow.py` | `SidecarCheckerWorkflow` entry point supporting both resident attached parent reviews and standalone `--reference` verification |
| `attach.py` | Concurrent cross-family `Checker` pool adapter, isolated verification workspace snapshots, and rubber-stamp drift detection for parent workflows |
| `checker.py` | `Checker` and `Coordinator` roles, zero-prose telemetry prompt assembly, knowledge-note co-verification, and typed verdict schemas |
| `checkpoint.py` | Durable checkpoint schema tracking target session bindings and verification sequence counters |
| `prompts/` | Overridable Jinja2 templates for blind baseline, candidate, import, and completion reviews |
