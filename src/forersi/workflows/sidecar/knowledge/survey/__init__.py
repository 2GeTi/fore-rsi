# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""One-shot multi-source deep literature & open-source survey workflow (`sidecar-knowledge-survey`)."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = PACKAGE_DIR / "prompts"
COMMON_PROMPTS_DIR = PACKAGE_DIR.parent / "common_prompts"

__all__ = ["COMMON_PROMPTS_DIR", "PACKAGE_DIR", "PROMPTS_DIR"]
