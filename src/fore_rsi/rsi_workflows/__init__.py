# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Select a built-in RSI workflow by its CLI name."""

from pkgutil import resolve_name

from fore_rsi.config import Config
from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner

WORKFLOW_ENTRY_POINTS = {
    "default": "fore_rsi.rsi_workflows.default.workflow:DefaultWorkflow",
    "inference": "fore_rsi.rsi_workflows.inference.workflow:InferenceWorkflow",
}


def create_workflow_runner(config: Config) -> WorkflowRunner:
    """Load only the selected workflow and return its unstarted runner."""
    workflow_name = config.workflow.workflow_name
    entry_point = WORKFLOW_ENTRY_POINTS.get(workflow_name)
    if entry_point is None:
        available = ", ".join(sorted(WORKFLOW_ENTRY_POINTS))
        raise ValueError(f"Unknown workflow {workflow_name!r}. Available workflows: {available}.")
    return WorkflowRunner(
        workflow_class=resolve_name(entry_point),
        workflow_config=config.workflow,
        session_name=config.session,
        cache_dir=config.cache_dir,
    )
