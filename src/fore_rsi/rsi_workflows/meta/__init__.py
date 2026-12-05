# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Layer-2 (`meta_*`) workflow evolution package, prompts, and isolated package store."""

from pathlib import Path

PROMPTS_DIR = (Path(__file__).resolve().parent / "prompts").resolve()

__all__ = ["PROMPTS_DIR"]
