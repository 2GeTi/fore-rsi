# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Open the human entry TUI, including when the terminal replays a saved pane command."""

import json
import os
import sys
from pathlib import Path
from uuid import UUID


def main() -> None:
    """Replace the launcher with agy, resuming only the ID last reported by this exact pane."""
    command = sys.argv[1:]
    status = Path(os.environ["FORE_RSI_AGY_STATUS_FILE"])
    if status.is_file() and (active := json.loads(status.read_bytes()).get("conversation_id")):
        command.extend(["--conversation", str(UUID(active))])
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
