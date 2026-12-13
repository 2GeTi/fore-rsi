# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""The default general-purpose workflow."""

from pathlib import Path

__all__ = [
    "KNOWLEDGE_BASE_DIR",
    "PROMPTS_DIR",
]

PROMPTS_DIR = Path(__file__).with_name("prompts")
KNOWLEDGE_BASE_DIR = Path(__file__).with_name("knowledge_base")
