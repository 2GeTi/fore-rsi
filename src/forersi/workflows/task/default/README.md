<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-default`

`TaskDefaultWorkflow` (`--workflow task-default`) solves engineering, algorithm, and research tasks by separating idea exploration from evaluation and verification.

Parallel Explorer agents develop candidate branches in isolated checkouts, Experimenter agents own execution-host environments and shared evaluation harnesses, and a fresh Checker session verifies every winning branch blindly before promotion.

## Run it

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

## Roles

| Role | Where it runs | What it owns |
| --- | --- | --- |
| `Coordinator` | Entry pane (`global`) | Reads `--task` and live user chat, adjusts budgets and quotas, and pauses or stops the run. |
| `Explorer` | `explorers` pool | Builds baseline `#0` (or imports `--reference` branches), develops candidate ideas in isolated checkouts, and concludes measured runs. |
| `Experimenter` | `experimenters` pool | Sets up host dependencies and `shared/` evaluation harnesses, builds fast screens, runs queued benchmarks, and handles teammate host requests. |
| `Checker` | `subworkflows/sidecar-checker/` | Reviews baselines, imports, and `mature` promotions in a fresh cross-family session with an isolated checkout. |
| `Watchdog` | `subworkflows/sidecar-watchdog/` | Sends teammate nudges when work drifts and stages repairs to `shared/`, pool state, or `<session>/knowledge_base/`. |

## How a session runs

```text
Wave 0 (#0 baseline + host/runbook setup)
  --> Explorer registers direction & edits checkout --> queues benchmark
  --> Experimenter screens & measures on locked hardware --> writes ExperimentReport
  --> Frontier winner? --yes--> fresh Checker blind review --> mature parent (or rework)
```

1. Startup (Wave 0): On a cold start, the first Explorer prepares baseline `#0` while teammates profile the target codebase (`shared/target_profile.md`). Experimenter verifies host dependencies, device locks, and benchmark commands (`shared/experiment_runbook.md`). With `--reference`, reusable branches from the prior session are imported as read-only parents instead of starting from zero.
2. Register, then implement: An Explorer registers each new direction first so its checkout appears immediately on the exploration graph. Multi-stage edits checkpoint across turns with `continue_exploring=true`. When a branch needs a new host package or shared dataset, Explorer messages `workgroup:experimenters` to wake an idle Experimenter for setup.
3. Screen and measure: By default (`--elastic-slots=False`), each Explorer waits for its queued run before starting a new branch. Experimenter skips duplicate queue entries, returns startup crashes straight to the author, cuts clear regressions early, and runs full parity checks on promising candidates.
4. Blind promotion: Candidates that improve on the frontier run through `sidecar-checker` in a clean checkout without author persuasion notes. Approved nodes become `mature` parents for later combinations.

## Subclass for a specific domain

Domain workflows such as `task-inference` subclass `TaskDefaultWorkflow` to layer domain Jinja2 prompt blocks, built-in knowledge articles, and report checks without rewriting the worker pools:

```python
from pathlib import Path
from typing import ClassVar
from forersi import TaskDefaultWorkflow

PACKAGE_DIR = Path(__file__).resolve().parent


class CustomDomainWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-custom"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "prompts",
        *TaskDefaultWorkflow.prompts_dirs,
    )
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (
        PACKAGE_DIR / "knowledge_base",
        *TaskDefaultWorkflow.knowledge_base_dirs,
    )

    def extra_prompt_context(self) -> dict[str, object]:
        return {
            **super().extra_prompt_context(),
            "domain_cache_dir": str(self.shared_cache.root),
        }
```

See `TaskDefaultWorkflow` in `workflow.py` for all optional validation and prompt-context methods.
