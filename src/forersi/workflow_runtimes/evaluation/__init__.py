# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Objective experiment result records, report validation, and metric comparisons."""

from forersi.workflow_runtimes.evaluation.report import (
    PRIVILEGED_RESULT_ROLES,
    ExperimentResultRecord,
    ResultVisibilityRole,
    strip_evidence_locator,
)

__all__ = [
    "PRIVILEGED_RESULT_ROLES",
    "ExperimentResultRecord",
    "ResultVisibilityRole",
    "strip_evidence_locator",
]
