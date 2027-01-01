<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Sdk

- [Package Candidate Workflows for Both Standalone Launch and Sub-Millisecond Live Overlays](workflow-directory-and-overlay-contracts.md): Structuring every candidate workflow directory as a self-contained Python package with block-inherited Jinja2 templates and `TaskDefaultWorkflow` hook overrides guarantees identical behavior across standalone CLI launches and live `WorkflowOverlay` hot-switches. Separating `WorkflowValidationError` submission rejections from unhandled runtime defects…
