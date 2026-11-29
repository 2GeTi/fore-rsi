# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Display operator notifications in the active ForeRSI terminal."""

import subprocess
from pathlib import Path

from loguru import logger

from fore_rsi.config import read_ui_language, ui_language_path
from fore_rsi.utils.terminal import run_terminal


async def show_task_start_hint(session_name: str, task_file: Path) -> None:
    """Tell the operator how to start the supplied task without sending a prompt to the model."""
    if read_ui_language(ui_language_path()) == "zh":
        title = f"待启动任务：{task_file.name}"
        message = "准备好后，在 Coordinator 中输入“开始”或补充要求。"
    else:
        title = f"Task ready: {task_file.name}"
        message = 'When ready, send “continue” or additional instructions to the Coordinator.'
    try:
        await run_terminal(["notification", "show", title, "--body", message], session_name, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as error:
        logger.warning("Could not display task start hint: {}", error)
