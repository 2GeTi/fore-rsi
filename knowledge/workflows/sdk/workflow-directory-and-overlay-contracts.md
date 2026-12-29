<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Package Candidate Workflows for Both Standalone Launch and Sub-Millisecond Live Overlays

Structuring every candidate workflow directory as a self-contained Python package with block-inherited Jinja2 templates and `TaskDefaultWorkflow` hook overrides guarantees identical behavior across standalone CLI launches and live `WorkflowOverlay` hot-switches. Separating `WorkflowValidationError` submission rejections from unhandled runtime defects preserves sub-millisecond automatic rollback without interrupting active inner experiments.

## Motivation

At the Workflow layer (`--workflow rsi-default`), an outer optimization loop evolves a candidate workflow directory under an isolated workspace while an inner Task-layer session runs multi-minute experiments. Two packaging mistakes routinely break outer-loop evolution.

First, authors copy entire base prompt files into the candidate folder or import helper scripts from outside the candidate directory. When the runtime updates non-overridden prompt context fields, copied templates fail mid-session under Jinja2 `StrictUndefined`, and standalone launches via `forersi --workflow <dir>` fail on hosts lacking those external paths.

Second, authors override `run_workflow` or edit static role tables inside a candidate deployed through `runtime/.workflow-switch`. Because a live inner host process keeps its active state graph and OS workgroups running, it delegates only policy, prompt, skill, knowledge, tool, and validation hooks through `WorkflowOverlay`. Structural overrides outside that surface trigger rejection or sit uncalled if deployed without resuming.

## Applicability

Follow this packaging contract whenever creating or evolving a custom workflow directory (`--workflow <dir>`) or a Workflow-layer candidate subclassing `TaskDefaultWorkflow`.

Deploy via live `runtime/.workflow-switch` overlays when every modification stays inside delegated policy hooks, skills, knowledge packages, block-inherited prompt templates, and extra role tools. Escalate to stopping and resuming the host process whenever a candidate overrides structural constructor, role-table, subflow-worker, or top-level workflow-loop methods, as detailed in [live-overlay-resume-and-clean-relaunch-boundaries](../lifecycle/live-overlay-resume-and-clean-relaunch-boundaries.md).

## Principles and Analysis

ForeRSI's workflow loader and overlay compiler isolate candidate code across three boundaries:

```text
<candidate-dir>/workflow.py --> synthetic namespace import + hot-switch override check
                            --> PrefixLoader Jinja2 smoke render & transitive template compile
                            --> WorkflowOverlay hook call --> WorkflowValidationError (agent retry)
                                                          +-> unhandled Exception (<1 ms rollback)
```

### Synthetic Namespace Isolation and Prefix Template Resolution

Calling `load_workflow_class_from_directory` [1] imports the candidate workflow module inside a fresh synthetic package namespace. It executes the package initializer first so intra-package relative imports resolve cleanly without colliding in `sys.modules` across candidate generations. Let $P_{\text{cand}}$ denote the candidate's `prompts` folder and $P_{\text{base}}$ denote the parent workflow's `prompts_dirs` tuple. Template lookup for role $r$ and step $s$ resolves left-to-right across $(P_{\text{cand}}, *P_{\text{base}})$, while Jinja2's `PrefixLoader` [3] exposes explicit built-in workflow prefixes for non-recursive block inheritance:

```jinja2
{% extends "task-default/explorer/select_direction.j2" %}
{% block direction_extra_guidance %}
State expected net gain over the active parent and measured bottleneck share upfront.
{% endblock %}
```

Under `StrictUndefined` [3], any unprovided template variable raises an undefined-variable error during `compile_workflow_overlay` smoke rendering [2] before the overlay ever mounts onto the live session.

### Overlay Delegation Surface, `super()` Compositionality, and Exception Partitioning

Let $\mathcal{B}_{\text{incompat}} = \{\text{\_\_init\_\_}, \text{agent\_roles}, \text{extra\_subflow\_workers}\}$ plus any non-delegated `TaskDefaultWorkflow` or `BaseWorkflow` method override (such as `run_workflow` or `on_mature_promoted`) denote overrides rejected during live hot-switching by `find_hot_switch_incompatible_overrides` [2]. Given host workflow class $W_{\text{host}}$ and candidate subclass $W_1$, live hot-switching preserves full standalone behavioral parity whenever $W_1$ subclasses `TaskDefaultWorkflow`, restricts overrides to the 6 delegated class attributes and 9 delegated hooks (plus new helper methods), and calls `super().<hook>(...)` inside every overridden hook [2, 4].

`compile_workflow_overlay` instantiates an isolated stateless policy delegate (`delegate.__dict__ = {"_overlay_host": host_workflow, "_overlay_binding": overlay}`) rather than aliasing `host_workflow.__dict__` [2]. Read-only host attributes flow through `TaskDefaultWorkflow.__getattr__`, while any accidental `self.*` attribute assignment stays quarantined inside `delegate.__dict__` and vanishes on rollback or eviction. Inside overridden hooks, calling `super().<hook>(...)` is safe under live `.workflow-switch` because `WorkflowOverlayController.dispatch` and `BASE_VALIDATED_HOOK` prevent recursion and duplicate base validation, whereas standalone `forersi --workflow <dir>` launches and multi-generation overlay chains execute `super()` directly to preserve base Jinja context variables and physical submission safeguards. `forersi check --static-only` and `switch_inner_workflow` enforce this `super()` contract statically before mounting.

When an active overlay executes a delegated validation hook, the host partitions raised exceptions by type [2]. Raising `WorkflowValidationError` signals an intentional domain contract rejection: the overlay remains active and returns the message to the submitting agent for same-turn correction. Raising any runtime error listed in `OVERLAY_HOOK_RUNTIME_ERRORS` (such as a missing dictionary key, attribute typo, or bare value error) signals an overlay code defect. The host immediately restores the previous healthy overlay pointer in $T_{\text{rollback}} < 1\text{ ms}$ and records the rolled-back status in `runtime/active_workflow.json` [2].

## Method and Implementation

### Canonical Package Layout and Hook Boundary

Keep every candidate workflow directory self-contained so moving it to another host requires zero external files:

```text
<candidate-workflow-dir>/
├── __init__.py
├── workflow.py
├── helpers.py
├── README.md
├── knowledge/
│   ├── index.md
│   └── <category>/<slug>.md
└── prompts/
    └── explorer/select_direction.j2
```

Check every overridden attribute on the candidate `TaskDefaultWorkflow` subclass against the production overlay delegation contract [2, 4]:

| Hook Group | Supported Symbols on `TaskDefaultWorkflow` | Live `.workflow-switch` Action |
| --- | --- | --- |
| Identity and Assets | `workflow_name`, `prompts_dirs`, `skills`, `knowledge`, `knowledge_dirs` | Merged ahead of built-in roots; extra knowledge and skills resolved live |
| Team and Tools | `effective_team_roles`, `explorer_quota_cap`, `extra_role_tools` | Quotas rebalanced live; MCP tools refreshed via `reconnect()` |
| Context and Handoffs | `extra_prompt_context`, `compaction_reanchor_paths`, `handoff_sections` | Applied on the next prompt render or seat handoff |
| Submission Validators | `validate_direction_submission`, `validate_exploration_submission`, `validate_experiment_report`, `validate_conclusion_submission` | Active immediately; raise `WorkflowValidationError` to guide retries |
| Structural Blockers | `__init__`, `agent_roles`, `extra_subflow_workers`, and any non-delegated base method such as `run_workflow` or `on_mature_promoted` | Rejected on `.workflow-switch`; deploy via `stop` plus `resume --workflow` |

### Reference Overlay Auditor and Companion Probe

The companion directory packages the AST portability checker and rollback simulator in [overlay_auditor.py](./workflow-directory-and-overlay-contracts/overlay_auditor.py) alongside its three-scenario falsification probe in [verify_probe.py](./workflow-directory-and-overlay-contracts/verify_probe.py). The core exception-partitioning contract keeps intentional `WorkflowValidationError` rejections active while reverting unexpected code defects in under 1 millisecond:

```python
from __future__ import annotations

from collections.abc import Callable, Mapping

HOT_SWITCH_INCOMPATIBLE_OVERRIDES: frozenset[str] = frozenset(
    {"__init__", "agent_roles", "extra_subflow_workers"}
)


class WorkflowValidationError(ValueError):
    """Intentional submission rejection returned to the agent without rolling back the overlay."""


class OverlayHostSimulator:
    """Simulates `TaskDefaultWorkflow` exception routing and sub-millisecond pointer rollback."""

    __slots__ = ("_active_hook", "_baseline_hook", "status")

    def __init__(self, baseline_hook: Callable[[Mapping[str, float]], None]) -> None:
        self._baseline_hook = baseline_hook
        self._active_hook = baseline_hook
        self.status = "baseline"

    def mount_overlay(self, candidate_hook: Callable[[Mapping[str, float]], None]) -> None:
        """Activate `candidate_hook` on the simulated host."""
        self._active_hook = candidate_hook
        self.status = "active"

    def validate_turn(self, submission: Mapping[str, float]) -> tuple[str, str]:
        """Keep `WorkflowValidationError` active; roll back any unexpected runtime defect."""
        try:
            self._active_hook(submission)
            return ("accepted", self.status)
        except WorkflowValidationError as exc:
            return (f"rejected:{exc}", self.status)
        except Exception as exc:
            self._active_hook = self._baseline_hook
            self.status = f"rolled_back:{type(exc).__name__}"
            self._active_hook(submission)
            return ("accepted_after_rollback", self.status)
```

Run the standalone probe to verify clean relative-import candidates, structural override and bare-import rejection, and sub-millisecond `KeyError` rollback:

```bash
python3 knowledge/workflows/sdk/workflow-directory-and-overlay-contracts/verify_probe.py
```

## Experimental Setup

This contract reflects the production loader and overlay compiler in ForeRSI [1, 2, 3] verified across Python 3.13 clean-room wheel builds on macOS, Linux, and Windows.

### Baseline Credibility and Conditional Premises

Sub-millisecond fault rollback relies on delegated hooks behaving as pure validators over submission payloads and read-only session state. Swapping the active overlay reference back to the prior snapshot reverts Python hooks and template directories instantaneously, yet it cannot undo external filesystem mutations if a custom validator wrote directly into the inner `shared/` directory or mutated `lineage.sqlite3` before raising an exception. Keep validation hooks side-effect-free on disk.

## Results and Boundaries

Candidate packages restricted to delegated hooks activate on live inner sessions on the next scheduler tick without terminating in-flight external evaluation processes. Conversation-preserving MCP `reconnect()` exposes newly added `extra_role_tools` to active seats without resetting chat context. Inheriting built-in templates via `{% extends "task-default/..." %}` and overriding only leaf blocks keeps system prompt prefixes stable, preserving over 85% provider prompt-cache hit rates across outer-loop iterations.

Relative imports (`from .helpers import ...`) inside the candidate package bind cleanly to each newly generated synthetic module namespace [1]; bare top-level imports (`import helpers`) resolve against stale entries cached in `sys.modules` from earlier generations.

## Pitfalls and Troubleshooting

### Raising Bare `ValueError` Inside Validation Hooks

Because accidental value exceptions from standard-library unpacking or numeric parsing bugs indicate defective candidate code, `OVERLAY_HOOK_RUNTIME_ERRORS` includes `ValueError` and immediately rolls back the entire overlay [2]. Always raise `WorkflowValidationError` for intentional submission guidance.

### Unprefixed Jinja2 `extends` Loops

Writing `{% extends "explorer/select_direction.j2" %}` inside a candidate prompt directory matches the candidate's own template first and triggers recursion during `compile_workflow_overlay` [2, 3]. Always include the built-in workflow prefix such as `task-default/` or `task-inference/`.

### Ghost-Editing Inner Session Files Outside the Candidate Package

Manually patching inner `shared/` scripts from an outer optimization seat makes a candidate appear effective during one run while failing to reproduce when launched standalone via `forersi --workflow <dir>` [4]. Package every reusable workflow change inside the candidate directory itself.

## Related Work

Microkernel plugin architectures in live GPU serving systems, such as RSInfer's stateless logic reloaders [5], enforce the same boundary between hot-swappable policy delegates and persistent stateful worker processes.

Within the workflows knowledge package, pair this packaging contract with [live-overlay-resume-and-clean-relaunch-boundaries](../lifecycle/live-overlay-resume-and-clean-relaunch-boundaries.md) to choose among live overlay switching, structural stop-and-resume reloads, and clean reference relaunches.

## References

- [1] ForeRSI Synthetic Package Workflow Loader (`load_workflow_class_from_directory`). [shiweijiezero/fore-rsi (loader.py)](https://github.com/shiweijiezero/fore-rsi/blob/main/src/forersi/workflow_runtimes/runtime/loader.py)
- [2] ForeRSI Live Workflow Overlay Compiler and Rollback Guard (`WorkflowOverlay` and `compile_workflow_overlay`). [shiweijiezero/fore-rsi (overlay.py)](https://github.com/shiweijiezero/fore-rsi/blob/main/src/forersi/workflows/task/default/overlay.py)
- [3] ForeRSI Prefix-Isolated Jinja2 Template Renderer (`PrefixLoader` and `StrictUndefined`) and Official Jinja2 Template Inheritance Specification. [shiweijiezero/fore-rsi (prompt_renderer.py)](https://github.com/shiweijiezero/fore-rsi/blob/main/src/forersi/utils/prompt_renderer.py); [Jinja2 Template Designer Documentation](https://jinja.palletsprojects.com/en/stable/templates/#template-inheritance)
- [4] ForeRSI Custom Workflow Authoring and SDK Reference. [shiweijiezero/fore-rsi (docs/workflows.md)](https://github.com/shiweijiezero/fore-rsi/blob/main/docs/workflows.md)
- [5] RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (2026), Section 4 stateless hot-swappable policy boundaries. [arXiv:2612.05815](https://arxiv.org/abs/2612.05815)
