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
    KNOWLEDGE_BASE_DIR as DEFAULT_KNOWLEDGE_BASE_DIR,
)
from forersi.workflows.task.default import (
    PROMPTS_DIR as DEFAULT_PROMPTS_DIR,
)
from forersi.workflows.task.default.workflow import TaskDefaultWorkflow

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR

__all__ = ["TaskInferenceWorkflow"]


class TaskInferenceWorkflow(TaskDefaultWorkflow):
    """Specialize the task execution loop for bespoke `(model x chip x cluster state)` inference code.

    Specialization architecture:
        Coordinator      --> lock fixed model/dtype, chip & deployment budget, and live cluster/workload
                             targets into versioned `TaskSubmission`s and `shared/operator_intent.md`
        Explorers        --> reuse `shared/target_profile.md` from `--reference` when compatible, or
                             run single-writer `STUDY_PRIMARY` + `#0` baseline setup before dynamic `1 -> K -> 1`
                             slot scaling across orthogonal kernel/runtime tracks
        Experimenter     --> reuse `shared/experiment_runbook.md` when compatible, or inspect live chip
                             SKU, interconnect (`topo`), NUMA, & caches in parallel --> `experiment_runbook.md`
        Workgroups       --> maintain continuous warm conversations, consult `knowledge_base` +
                             `target_profile.md` + `experiment_runbook.md` on demand
                             --> screen kernels/slices fast (`reference`) --> verify warm-server parity (`valid`)
                             --> synthesize orthogonal `mature` wins into one customized inference codebase
        sidecar-checker  --> 1-step isolated cross-family blind `Checker` verification & co-checked `KnowledgeNote`s
        sidecar-watchdog --> zero-idle-token Priority-0 `Watchdog` pulse circuit-breaker (`kick_and_respawn`, `preempt_and_steer`)
    """

    workflow_name = "task-inference"
    skills: ClassVar[tuple[str | Path, ...]] = ("inference",)
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, DEFAULT_PROMPTS_DIR)
    knowledge_bases: ClassVar[tuple[str | Path, ...]] = ("task-inference", "task-default")
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (
        KNOWLEDGE_BASE_DIR,
        DEFAULT_KNOWLEDGE_BASE_DIR,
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
                for kb in self.session_knowledge_bases
                if kb.slug == "task-inference" or kb.name == "task-inference"
            ),
            KNOWLEDGE_BASE_DIR.resolve(),
        )
        return {
            **super().extra_prompt_context(),
            "inference_cache_dir": self.inference_cache_directory,
            "inference_kb_dir": snap_inf,
        }
