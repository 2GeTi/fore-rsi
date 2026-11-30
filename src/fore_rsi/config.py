# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Application settings and command-line configuration for ForeRSI."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, ClassVar, Literal

from platformdirs import user_state_path
from tyro.conf import Positional, arg

from fore_rsi.utils.paths import write_private_text

type AgentHarness = Literal["pi", "codex", "claude", "antigravity", "agy"]
type CanonicalHarness = Literal["pi", "codex", "claude", "antigravity"]
type ReasoningEffort = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]
type UiLanguage = Literal["en", "zh"]


@dataclass
class AgentConfig:
    """Launch settings supplied when constructing a native agent runtime."""

    CONTEXT_WINDOW_TOKENS: ClassVar[int] = 1_000_000
    AUTO_COMPACT_PERCENT: ClassVar[int] = 80

    harness: str = "pi"
    model: str | None = None
    effort: ReasoningEffort | None = None


@dataclass
class WorkflowConfig:
    """Workflow and agent execution options."""

    GLOBAL_WORKGROUP_NAME: ClassVar[str] = "global"
    SESSIONS_DIR_NAME: ClassVar[str] = "workflows"
    SESSION_RECORD_NAME: ClassVar[str] = "workflow.json"
    RESUME_REQUEST_NAME: ClassVar[str] = ".resume-request"
    STOP_POLL_INTERVAL_SECONDS: ClassVar[float] = 0.1
    STOP_TIMEOUT_SECONDS: ClassVar[float] = 30.0

    # Registered workflow name or module:ClassName target.
    workflow_name: Annotated[str, arg(name="workflow", prefix_name=False)] = "default"
    # Markdown task file to start with. Omit to describe the task in the conversation.
    task: Annotated[Path | None, arg(prefix_name=False, help_behavior_hint="")] = None
    # Agent CLI backend: pi, codex, claude, or antigravity.
    harness: Annotated[str | None, arg(prefix_name=False, help_behavior_hint="(default: pi)")] = None
    # Model name for the entry agent (such as the Coordinator).
    entry_model: Annotated[str | None, arg(name="model", prefix_name=False, help_behavior_hint="")] = None
    # Reasoning effort for the entry agent.
    entry_effort: Annotated[ReasoningEffort | None, arg(name="effort", prefix_name=False, help_behavior_hint="")] = None

    # Maximum attempts per required tool call, direction proposal round, implementation review, or finish review.
    max_attempts: Annotated[int, arg(prefix_name=False)] = 3
    # Stop an exploration branch after N consecutive rounds without verified progress.
    max_rounds_without_progress: Annotated[int, arg(prefix_name=False, metavar="N")] = 3

    def __post_init__(self) -> None:
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("--max-attempts must be at least 1.")
        if type(self.max_rounds_without_progress) is not int or self.max_rounds_without_progress < 1:
            raise ValueError("--max-rounds-without-progress must be a positive integer.")

    @property
    def harness_or_default(self) -> str:
        """Return the selected harness name, defaulting to `AgentConfig.harness`."""
        return AgentConfig.harness if self.harness is None else self.harness


@dataclass
class LoggingConfig:
    """Python diagnostic logging options."""

    # Minimum diagnostic log level.
    level: Annotated[
        Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"],
        arg(name="log-level", prefix_name=False),
    ] = "INFO"
    # Optional file path for diagnostic logs.
    file: Annotated[Path | None, arg(name="log-file", prefix_name=False, help_behavior_hint="")] = None
    # Output format for stderr and --log-file.
    format: Annotated[Literal["text", "json"], arg(name="log-format", prefix_name=False)] = "text"


@dataclass
class Config:
    """Top-level command-line configuration for ForeRSI."""

    TERMINAL_EXECUTABLE_NAME: ClassVar[str] = (
        "fore-rsi-terminal.exe" if os.name == "nt" else "fore-rsi-terminal"
    )
    DEFAULT_SESSION_NAME: ClassVar[str] = "default"
    WORK_PROGRESS_PANE_KEY: ClassVar[str] = "fore-rsi.work-progress"
    WORK_PROGRESS_LABEL: ClassVar[str] = "Work progress"
    SESSION_INDEX_PATH: ClassVar[Path] = (
        user_state_path("fore-rsi", appauthor=False) / "sessions.sqlite3"
    )

    # Start or resume a workflow, open Work progress for an existing session, or manage sessions.
    session_action: Positional[
        Annotated[
            Literal["run", "resume", "list", "stop", "delete"] | None,
            arg(help_behavior_hint=""),
        ]
    ] = None
    # Session name shared by the workflow and terminal workspace.
    session: Annotated[str | None, arg(prefix_name=False, help_behavior_hint="(default: default)")] = None
    # Storage directory for a new session, relative to the Git root or current directory.
    cache_dir: Annotated[Path, arg(name="cache-dir", prefix_name=False)] = Path("./cache")

    workflow: WorkflowConfig = field(default_factory=WorkflowConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# ------------------------------------------------------------------
# Shared UI language preference helpers
# ------------------------------------------------------------------


def ui_language_path() -> Path:
    """Return the user-level UI language preference file shared with the terminal sidebar."""
    # Match terminal/src/config/io.rs. HERDR_CONFIG_PATH only overrides config.toml.
    base = os.environ.get("XDG_CONFIG_HOME")
    if base is not None:
        config_dir = Path(base)
    elif os.name == "nt" and (appdata := os.environ.get("APPDATA")) is not None:
        config_dir = Path(appdata)
    elif os.name == "nt" and (profile := os.environ.get("USERPROFILE")) is not None:
        config_dir = Path(profile) / "AppData" / "Roaming"
    else:
        config_dir = Path.home() / ".config"
    return config_dir / "fore-rsi" / "ui-language"


def read_ui_language(path: Path) -> UiLanguage:
    """Read the saved UI language preference, defaulting to English."""
    try:
        return "zh" if path.read_bytes().strip() == b"zh" else "en"
    except OSError:
        return "en"


def write_ui_language(path: Path, language: UiLanguage) -> None:
    """Persist the UI language preference atomically."""
    write_private_text(path, language + "\n")
