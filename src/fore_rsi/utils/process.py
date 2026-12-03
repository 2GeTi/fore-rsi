# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Process creation flags for non-interactive background commands."""

import os
import subprocess

__all__ = ["BACKGROUND_PROCESS_FLAGS"]

BACKGROUND_PROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
