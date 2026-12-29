# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `overlay_auditor.py`."""

from __future__ import annotations

import time
from collections.abc import Mapping

from overlay_auditor import (
    HOT_SWITCH_INCOMPATIBLE_OVERRIDES,
    OverlayHostSimulator,
    WorkflowValidationError,
    audit_overlay_compatibility,
)


def run_falsification_probe() -> None:
    """Verify third-party import support, exact 3-tuple blockers, and <1ms defect rollback."""
    started = time.perf_counter()

    assert set(HOT_SWITCH_INCOMPATIBLE_OVERRIDES) == {
        "__init__",
        "agent_roles",
        "extra_subflow_workers",
    }

    # Case 1: Valid candidate importing third-party environment packages (`loguru`, `scipy`)
    # alongside intra-package relative `.helpers` passes without false-positive rejection.
    clean_candidate = """
    import loguru
    import scipy.linalg
    from .helpers import score_threshold

    class KernelOverlayWorkflow:
        workflow_name = "task-kernel"
        skills = ("hot-reload-live-server",)
        knowledge = ("inference",)
        explorer_quota_cap = 4

        def format_hint(self) -> str:
            return f"threshold={score_threshold()}"

        def validate_direction_submission(self, payload: dict) -> None:
            super().validate_direction_submission(payload)
            if "expected_value" not in payload:
                raise WorkflowValidationError("Include quantitative expected_value.")
    """
    report_clean = audit_overlay_compatibility(
        clean_candidate,
        package_local_modules={"helpers"},
    )
    assert report_clean.is_live_overlay_compatible

    # Case 2: Falsify `HOT_SWITCH_INCOMPATIBLE_OVERRIDES` (`__init__`, `agent_roles`,
    # `extra_subflow_workers`), un-delegated `run_workflow`, bare local `import helpers`,
    # and parent-escaping `from ..outside import leak`.
    structural_candidate = """
    import helpers
    from ..outside import leak

    class StructuralWorkflow:
        agent_roles = ("coordinator", "explorer")

        def __init__(self) -> None:
            pass

        def extra_subflow_workers(self) -> tuple:
            return ()

        def run_workflow(self) -> None:
            pass
    """
    report_bad = audit_overlay_compatibility(
        structural_candidate,
        package_local_modules={"helpers"},
    )
    assert not report_bad.is_live_overlay_compatible
    assert set(report_bad.incompatible_overrides) == {
        "__init__",
        "agent_roles",
        "extra_subflow_workers",
    }
    assert report_bad.undelegated_overrides == ("run_workflow",)
    assert set(report_bad.unportable_imports) == {"..outside", "helpers"}

    # Case 3: WorkflowValidationError keeps overlay active; unhandled KeyError rolls back in <1ms.
    host = OverlayHostSimulator(lambda payload: None)

    def valid_hook(payload: Mapping[str, float]) -> None:
        if payload.get("sink_share", 0.0) <= 0.0:
            raise WorkflowValidationError("sink_share must exceed zero.")

    def defective_hook(payload: Mapping[str, float]) -> None:
        _ = payload["missing_internal_field"]

    host.mount_overlay(valid_hook)
    outcome, status = host.validate_turn({"sink_share": 0.0})
    assert outcome.startswith("rejected:")
    assert status == "active"

    host.mount_overlay(defective_hook)
    rb_start = time.perf_counter()
    outcome_rb, status_rb = host.validate_turn({"sink_share": 0.5})
    rollback_ms = (time.perf_counter() - rb_start) * 1000.0
    assert outcome_rb == "accepted_after_rollback"
    assert status_rb == "rolled_back:KeyError"
    assert rollback_ms < 1.0

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(f"Workflow overlay probe passed in {elapsed_ms:.2f} ms (rollback={rollback_ms:.4f} ms)")


if __name__ == "__main__":
    run_falsification_probe()
