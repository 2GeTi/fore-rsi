<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `forersi-maintain`

`ForersiMaintainWorkflow` (`--workflow forersi-maintain`) evolves ForeRSI's own runtimes, CLI, TUI, Rust terminal, built-in workflows, and documentation inside isolated Git worktrees. `Maintainer` scopes causal root causes and primary references into frozen implementation slices, validates each slice with fast targeted probes while the host automatically rotates to a fresh session with a clean handoff briefing at slice boundaries when context usage grows, and runs `scripts/verify_local.py` once before settlement. Promoted changes pass a two-pass fresh blind `Checker` review, with remote pushes and pull requests disabled unless explicitly authorized; interactive repository agents share the same standards through `.agents/skills/forersi-maintain/SKILL.md`.

## Run it

```bash
forersi --session consolidate-runtime \
  --workflow forersi-maintain \
  --reference rsi-inference
```

## Package layout

| Path | Responsibility |
| --- | --- |
| `workflow.py` | `ForersiMaintainWorkflow` lifecycle, isolated Git worktree provisioning, optional `Watchdog` attachment for large refactors, and checkpoint wiring |
| `state_machine.py` | Declarative maintenance state graph, blind telemetry and slice-reconciliation headers, orphan new-file detection, and clean slice-boundary handoff briefings |
| `maintenance_loop.py` | Step driver executing scope planning, per-slice implementation and automatic boundary rotation, settlement, and two-pass blind `Checker` review |
| `tools.py` | `Coordinator`, `Maintainer`, and `Checker` roles plus typed MCP tools and stage validators for slice plans, execution summaries, and verification verdicts |
| `worktree.py` | Isolated Git worktree provisioning, base-revision and diff-ledger queries, and worktree cleanliness checks |
| `checkpoint.py` | Durable checkpoint schema tracking frozen slices, completed slice IDs, worktree paths, and external primary references |
| `prompts/` | Jinja2 templates for scope analysis, slice execution, and blind code-and-evidence review |
| `knowledge_base/` | Infrastructure-layer architecture and verification reference notes |
