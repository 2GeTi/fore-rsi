<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Self-Contained Workflow Directory and Live Overlay Contracts

Every candidate workflow produced under `<session>/workspaces/<id>-<name>/` is a standard self-contained ForeRSI workflow directory runnable directly via `forersi --workflow <dir>` and loadable in an isolated synthetic Python package namespace via `load_workflow_class_from_directory`. Understanding its exact extension hooks, template inheritance rules, and live overlay invariants allows clean domain specialization without duplicating `DefaultWorkflow` internals.

## Motivation

When authoring or evolving a domain workflow directory, ad-hoc overrides of internal `DefaultWorkflow` subflow methods or malformed Jinja2 `{% extends %}` / `knowledge_base/` layouts break standalone `--workflow <dir>` loading, disable zero-downtime `.workflow-switch` live overlays, or trigger runtime `StrictUndefined` template errors mid-session. Grounding workflow edits in the documented `BaseWorkflow` and `DefaultWorkflow` extension surface ensures every candidate passes `<5s` deterministic preflight and switches cleanly onto live sessions.

## Principles and Analysis

`load_workflow_class_from_directory(<dir>)` imports `<dir>/workflow.py` inside a synthetic package `forersi_workflow_pkg_<slug>_<seq>` (loading `<dir>/__init__.py` first if present so relative imports like `from .helpers import ...` work cleanly) and automatically prepends `<dir>/prompts` to `prompts_dirs` and `<dir>/knowledge_base` to `knowledge_base_dirs`.

Prompts render with Jinja2 `StrictUndefined` and a `PrefixLoader` exposing built-in prefixes `default/...`, `inference/...`, and `meta-default/...` (or `meta_default/...`). Overriding a single block in `<dir>/prompts/explorer/system.j2` via `{% extends "default/explorer/system.j2" %}` specializes domain focus without copying base prompt text that could drift or bloat resident tokens.

For zero-downtime `hot_switch` (`.workflow-switch` -> `DefaultWorkflow.mount_workflow_overlay`), the candidate class must subclass `DefaultWorkflow` (or `InferenceWorkflow`), keep `agent_roles` unchanged, and restrict class overrides to `OVERLAY_DELEGATED_ATTRS`:
- `workflow_name`, `prompts_dirs`, `knowledge_base_dirs`, `explorer_quota_cap`, `extra_prompt_context`
- `effective_team_roles(roles)`, `effective_watchdog_interval_seconds(configured_seconds)`
- `role_conversation_reset_tokens(role_name, *, continuous=False)`, `extra_role_tools(agent)`
- `validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission`

## Method

1. Keep `<dir>/workflow.py` concise: subclass `DefaultWorkflow` (or `InferenceWorkflow` / `BaseWorkflow`), set a clear `workflow_name`, and place reusable validation or domain helpers in sibling `.py` modules imported via relative imports.
2. Override only the needed Jinja2 blocks under `<dir>/prompts/<role>/<step>.j2` using `{% extends "default/<role>/<step>.j2" %}` or `{% extends "inference/<role>/<step>.j2" %}`.
3. Organize durable domain facts and process lessons under `<dir>/knowledge_base/knowledge/` and `<dir>/knowledge_base/meta-knowledge/` with valid `index.md` bullets and the five canonical `##` sections per entry.
4. Always run `preflight_workflow_directory(<dir>)` after editing to verify module import, `knowledge_base/` schema, `StrictUndefined` template compilation and resident prompt token deltas, hook execution, and `compatible_switch_tiers` (`hot_switch`, `resume_reload`, `new_session`).

## Results and Boundaries

Candidates adhering to `OVERLAY_DELEGATED_ATTRS` achieve `overlay_hot_switch_ready: true` in `preflight_workflow_directory`, enabling live activation on running Layer-1 sessions while preserving in-flight nodes on their starting snapshot and rolling back in under `1ms` on any unhandled hook fault. Candidates that introduce custom `agent_roles` or custom `BaseWorkflow.run_workflow` orchestration remain fully valid standalone workflows and report `compatible_switch_tiers: ["new_session"]` (or `["resume_reload", "new_session"]` for non-overlay `DefaultWorkflow` subclasses).

## References

- `forersi.rsi_workflows.load_workflow_class_from_directory` (`src/forersi/rsi_workflows/__init__.py`)
- `forersi.rsi_workflows.default.workflow.DefaultWorkflow` (`src/forersi/rsi_workflows/default/workflow.py`)
- `forersi.rsi_workflows.meta_default.preflight.preflight_workflow_directory` (`src/forersi/rsi_workflows/meta_default/preflight.py`)
