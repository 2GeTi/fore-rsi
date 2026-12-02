# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `inference` RSI workflow delivering bespoke inference code for a fixed target tuple.

`InferenceWorkflow` specializes `DefaultWorkflow` around one core thesis:
given one model architecture, one accelerator chip, and one specific cluster and workload state,
strip away general-purpose engine overhead and synthesize one cohesive, verified, customized
inference implementation.
"""

from pathlib import Path
from typing import ClassVar

from fore_rsi.config import WorkflowConfig
from fore_rsi.rsi_workflows.default import (
    KNOWLEDGE_BASE_DIR as DEFAULT_KNOWLEDGE_BASE_DIR,
)
from fore_rsi.rsi_workflows.default import (
    PROMPTS_DIR as DEFAULT_PROMPTS_DIR,
)
from fore_rsi.rsi_workflows.default.workflow import DefaultWorkflow

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR

__all__ = ["InferenceWorkflow"]


class InferenceWorkflow(DefaultWorkflow):
    """Specialize the five-role RSI loop for bespoke `(model x chip x cluster state)` inference code.

    Specialization architecture:
        Coordinator  --> lock fixed model/dtype, chip & deployment budget, and live cluster/workload
                         targets into versioned `TaskSubmission`s
        Explorer-1   --> inspect model `config.json` & engine hot paths --> write `target_profile.md`
        Checker-1    --> independently audit model shapes, hot paths, & feasibility/correctness invariants
        Experimenter --> inspect live chip SKU, interconnect (`topo`), NUMA, & load; warm shared
                         host compiler/kernel caches (`inference_cache_directory`) --> write `experiment_runbook.md`
        Workgroups   --> consult `knowledge_base` + `target_profile.md` + `experiment_runbook.md`
                         --> screen kernels/slices fast (`reference`) --> verify warm-server parity (`valid`)
                         --> synthesize orthogonal `mature` wins into one customized inference codebase
    """

    workflow_name = "inference"
    TARGET_PROFILE_FILENAME: ClassVar[str] = "target_profile.md"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR, DEFAULT_PROMPTS_DIR)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (
        KNOWLEDGE_BASE_DIR,
        DEFAULT_KNOWLEDGE_BASE_DIR,
    )

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Bind inference `knowledge_base`, session target profile, and persistent kernel cache root."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.target_profile_path = self.shared_docs.resolve_or_migrate_doc(
            self.TARGET_PROFILE_FILENAME
        )
        self.inference_cache_directory = self.shared_cache.workflow_dir(
            self.workflow_name
        ).resolve()

    def extra_prompt_context(self) -> dict[str, object]:
        """Expose session `target_profile.md` and persistent inference compiler cache paths."""
        return {
            **super().extra_prompt_context(),
            "target_profile_path": self.target_profile_path,
            "inference_cache_dir": self.inference_cache_directory,
        }
