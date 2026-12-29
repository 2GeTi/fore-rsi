# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `task-inference` workflow delivering bespoke inference code for a fixed target tuple.

`TaskInferenceWorkflow` specializes `TaskDefaultWorkflow` around one core thesis:
given one model architecture, one accelerator chip, and one specific cluster and workload state,
strip away general-purpose engine overhead and synthesize one cohesive, verified, customized
inference implementation.
"""

from pathlib import Path
from typing import ClassVar

from forersi.workflows.task.default import (
    KNOWLEDGE_DIR as DEFAULT_KNOWLEDGE_DIR,
)
from forersi.workflows.task.default import (
    PROMPTS_DIR as DEFAULT_PROMPTS_DIR,
)
from forersi.workflows.task.default.workflow import TaskDefaultWorkflow

from . import KNOWLEDGE_DIR, PROMPTS_DIR

__all__ = ["TaskInferenceWorkflow"]


class TaskInferenceWorkflow(TaskDefaultWorkflow):
    """Specialize the task execution loop for bespoke `(model x chip x cluster state)` inference code.

    Specialization architecture:
        Coordinator            --> lock fixed model/dtype, chip & deployment budget, and live cluster/workload
                                   targets into versioned `TaskSubmission`s and `shared/operator_intent.md`
        Explorers              --> run single-writer `STUDY_PRIMARY` + `#0` baseline setup (or adopt clean
                                   `--reference` nodes) before dynamic `1 -> K -> 1` slot scaling across
                                   orthogonal kernel/runtime tracks
        Experimenter           --> inspect live chip SKU, interconnect (`topo`), NUMA, & caches in parallel
                                   --> `experiment_runbook.md`
        Workgroups             --> maintain continuous warm conversations, consult `knowledge/` +
                                   `target_profile.md` + `experiment_runbook.md` as falsifiable priors
                                   --> screen kernels/slices fast (`reference`) --> verify warm-server parity (`valid`)
                                   --> synthesize orthogonal `mature` wins into one customized inference codebase
        sidecar-checker        --> 1-step isolated cross-family blind `Checker` verification
        sidecar-watchdog       --> zero-idle-token Priority-0 `Watchdog` pulse circuit-breaker (`kick_and_respawn`, `preempt_and_steer`)
        sidecar-knowledge-live --> zero-idle-token empirical `Knowledge` curation into `<session>/knowledge/`
    """

    workflow_name = "task-inference"
    default_requires_warm_state_hygiene: ClassVar[bool] = True
    skills: ClassVar[tuple[str | Path, ...]] = ("inference",)
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, DEFAULT_PROMPTS_DIR)
    knowledge: ClassVar[tuple[str | Path, ...]] = ("general", "inference")
    knowledge_dirs: ClassVar[tuple[Path, ...]] = (
        DEFAULT_KNOWLEDGE_DIR,
        KNOWLEDGE_DIR,
    )

    @property
    def inference_cache_directory(self) -> Path:
        """Return the persistent per-workflow inference compiler cache directory."""
        return self.shared_cache.workflow_dir(self.workflow_name).resolve()

    def extra_prompt_context(self) -> dict[str, object]:
        """Expose session `target_profile.md` and persistent inference compiler cache paths."""
        snap_inf = next(
            (
                kb.directory
                for kb in self.session_knowledge
                if kb.slug == "inference" or kb.name == "inference"
            ),
            KNOWLEDGE_DIR.resolve(),
        )
        return {
            **super().extra_prompt_context(),
            "inference_cache_dir": self.inference_cache_directory,
            "inference_kb_dir": snap_inf,
        }
