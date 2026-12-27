# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""In-session (`sidecar-knowledge-live`) continuous empirical knowledge curation sidecar."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = PACKAGE_DIR / "prompts"
COMMON_PROMPTS_DIR = PACKAGE_DIR.parent / "common_prompts"

__all__ = ["COMMON_PROMPTS_DIR", "PACKAGE_DIR", "PROMPTS_DIR"]
