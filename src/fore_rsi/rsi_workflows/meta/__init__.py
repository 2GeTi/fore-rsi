# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-2 (`meta_*`) online workflow evolution roles, subflow, and prompt templates."""

from pathlib import Path

PROMPTS_DIR = (Path(__file__).resolve().parent / "prompts").resolve()

__all__ = ["PROMPTS_DIR"]
