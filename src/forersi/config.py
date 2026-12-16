# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Application settings and command-line configuration for ForeRSI."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal

if TYPE_CHECKING:
    from tyro.conf import Positional, arg

__all__ = [
    "AgentConfig",
    "AgentHarness",
    "CanonicalHarness",
    "Config",
    "LoggingConfig",
    "ReasoningEffort",
    "UiLanguage",
    "WorkflowConfig",
    "read_ui_language",
    "session_index_path",
    "ui_language_path",
    "user_config_dir",
    "user_pricing_path",
    "user_state_dir",
]

type AgentHarness = Literal["pi", "codex", "claude", "agy", "antigravity"]
type CanonicalHarness = Literal["pi", "codex", "claude", "antigravity"]
type ReasoningEffort = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]
type UiLanguage = Literal["en", "zh"]


@dataclass
class AgentConfig:
    """Launch settings supplied when constructing a native agent runtime."""

    CONTEXT_WINDOW_TOKENS: ClassVar[int] = 500_000
    AUTO_COMPACT_PERCENT: ClassVar[int] = 80
    DEFAULT_MAX_SUBAGENTS: ClassVar[int] = 5

    harness: str = "pi"
    model: str | None = None
    effort: ReasoningEffort | None = None
    max_subagents: int | None = DEFAULT_MAX_SUBAGENTS
    context_window_tokens: int = CONTEXT_WINDOW_TOKENS
    auto_compact_percent: int = AUTO_COMPACT_PERCENT


@dataclass
class WorkflowConfig:
    """Workflow and agent execution options."""

    DEFAULT_WORKFLOW_NAME: ClassVar[str] = "task-default"
    GLOBAL_WORKGROUP_NAME: ClassVar[str] = "global"
    WORKSPACES_DIR_NAME: ClassVar[str] = "workspaces"
    SUBWORKFLOWS_DIR_NAME: ClassVar[str] = "subworkflows"
    RUNTIME_DIR_NAME: ClassVar[str] = "runtime"
    HARNESSES_DIR_NAME: ClassVar[str] = "harnesses"
    WORKFLOW_RUNTIME_DIR_NAME: ClassVar[str] = "workflow"
    SESSION_RECORD_NAME: ClassVar[str] = "workflow.json"
    SUBWORKFLOWS_RECORD_NAME: ClassVar[str] = "subworkflows.json"
    USAGE_RECORD_NAME: ClassVar[str] = "usage.json"
    HOST_LOG_NAME: ClassVar[str] = "workflow.log"
    RESUME_REQUEST_NAME: ClassVar[str] = ".resume-request"
    STOP_REQUEST_NAME: ClassVar[str] = ".stop-request"
    STOP_POLL_INTERVAL_SECONDS: ClassVar[float] = 0.1
    STOP_TIMEOUT_SECONDS: ClassVar[float] = 30.0

    # Built-in workflow (task-default, task-inference, rsi-default, forersi-maintain, sidecar-watchdog, sidecar-checker, sidecar-knowledge), workflow directory, .py file, plugin, or module:ClassName target.
    workflow_name: Annotated[str, arg(name="workflow", prefix_name=False)] = DEFAULT_WORKFLOW_NAME
    # Markdown task file to start with. Omit to describe the task in the conversation.
    task: Annotated[Path | None, arg(prefix_name=False, help_behavior_hint="")] = None
    # Prior session name(s) exposed read-only as references for this new session.
    references: Annotated[
        tuple[str, ...],
        arg(name="reference", prefix_name=False, help_behavior_hint=""),
    ] = ()
    # Agent CLI backend: pi, codex, claude, or agy.
    harness: Annotated[str | None, arg(prefix_name=False, help_behavior_hint="(default: pi)")] = (
        None
    )
    # Model name for the entry agent (such as the Coordinator).
    entry_model: Annotated[
        str | None, arg(name="model", prefix_name=False, help_behavior_hint="")
    ] = None
    # Reasoning effort for the entry agent.
    entry_effort: Annotated[
        ReasoningEffort | None, arg(name="effort", prefix_name=False, help_behavior_hint="")
    ] = None

    # Maximum attempts per required tool call, direction proposal round, implementation review, or finish review.
    max_attempts: Annotated[int, arg(prefix_name=False)] = 3
    # Stop an exploration branch after N consecutive rounds without verified progress.
    max_rounds_without_progress: Annotated[int, arg(prefix_name=False, metavar="N")] = 3
    # Allow opening up to 2x role slots while earlier members passively await queued or running downstream work.
    elastic_slots: Annotated[bool, arg(prefix_name=False)] = False
    # Automatically resume a quota-paused session once the provider's rolling quota reset window elapses.
    auto_resume_on_quota_reset: Annotated[bool, arg(prefix_name=False)] = False

    def __post_init__(self) -> None:
        """Validate positive retry/progress thresholds and normalize comma-separated `--reference` names."""
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("--max-attempts must be at least 1.")
        if (
            type(self.max_rounds_without_progress) is not int
            or self.max_rounds_without_progress < 1
        ):
            raise ValueError("--max-rounds-without-progress must be a positive integer.")
        normalized_refs: list[str] = []
        for entry in self.references:
            for part in entry.split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in normalized_refs:
                    normalized_refs.append(cleaned)
        self.references = tuple(normalized_refs)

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
    file: Annotated[Path | None, arg(name="log-file", prefix_name=False, help_behavior_hint="")] = (
        None
    )
    # Output format for stderr and --log-file.
    format: Annotated[Literal["text", "json"], arg(name="log-format", prefix_name=False)] = "text"


@dataclass
class Config:
    """Top-level command-line configuration for ForeRSI."""

    TERMINAL_EXECUTABLE_NAME: ClassVar[str] = (
        "forersi-terminal.exe" if os.name == "nt" else "forersi-terminal"
    )
    DEFAULT_SESSION_NAME: ClassVar[str] = "default"
    WORK_PROGRESS_PANE_KEY: ClassVar[str] = "forersi.work-progress"
    WORK_PROGRESS_LABEL: ClassVar[str] = "Work progress"

    # Start or resume a workflow, open Work progress for an existing session, or manage sessions.
    session_action: Positional[
        Annotated[
            Literal["run", "resume", "list", "stop", "delete", "export", "import"] | None,
            arg(help_behavior_hint=""),
        ]
    ] = None
    # Session name shared by the workflow and terminal workspace.
    session: Annotated[
        str | None, arg(prefix_name=False, help_behavior_hint="(default: default)")
    ] = None
    # Remote SSH host (`[user@]host` or SSH config alias) streamed as data deltas and rendered locally.
    ssh: Annotated[str | None, arg(name="ssh", prefix_name=False, help_behavior_hint="")] = None
    # Portable `.forersi.tar.gz` archive file path used by `forersi export` and `forersi import`.
    archive: Annotated[
        Path | None, arg(name="archive", prefix_name=False, help_behavior_hint="")
    ] = None
    # Output directory storing per-session deliverables and runtime records (<output-dir>/<session>/).
    output_dir: Annotated[Path, arg(name="output-dir", prefix_name=False)] = Path("./outputs")
    # Shared reusable cache directory across branches and sessions (repos, builds, environments).
    cache_dir: Annotated[Path, arg(name="cache-dir", prefix_name=False)] = Path("./cache")
    # Start or resume the session in the background without attaching an interactive terminal client.
    detach: Annotated[bool, arg(prefix_name=False)] = False

    workflow: WorkflowConfig = field(default_factory=WorkflowConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


# ------------------------------------------------------------------
# Shared user-level state and UI language preference helpers
# ------------------------------------------------------------------


def user_config_dir() -> Path:
    """Return the user-level configuration directory shared with `forersi-terminal`."""
    # Match terminal/src/config/io.rs::config_dir().
    if xdg := os.environ.get("XDG_CONFIG_HOME"):
        return Path(xdg) / "forersi"
    if os.name == "nt":
        if appdata := os.environ.get("APPDATA"):
            return Path(appdata) / "forersi"
        if profile := os.environ.get("USERPROFILE"):
            return Path(profile) / "AppData" / "Roaming" / "forersi"
    if home := os.environ.get("HOME"):
        return Path(home) / ".config" / "forersi"
    return Path.home() / ".config" / "forersi"


def user_state_dir() -> Path:
    """Return the user-level runtime state directory shared with `forersi-terminal`."""
    # Match terminal/src/config/io.rs::state_dir() so Python session bindings/locks and
    # native terminal sessions/sockets/logs live under one unified state directory.
    if xdg := os.environ.get("XDG_STATE_HOME"):
        return Path(xdg) / "forersi"
    if os.name == "nt":
        if local_appdata := os.environ.get("LOCALAPPDATA"):
            return Path(local_appdata) / "forersi"
        if profile := os.environ.get("USERPROFILE"):
            return Path(profile) / "AppData" / "Local" / "forersi"
    if home := os.environ.get("HOME"):
        return Path(home) / ".local" / "state" / "forersi"
    return Path(tempfile.gettempdir()) / "forersi-state"


def session_index_path() -> Path:
    """Return the user-level SQLite session binding and Codex thread ownership database path."""
    return user_state_dir() / "sessions.sqlite3"


def ui_language_path() -> Path:
    """Return the user-level UI language preference file shared with the terminal sidebar."""
    return user_config_dir() / "ui-language"


def user_pricing_path() -> Path:
    """Return the optional user-level model pricing override file (`pricing.toml`)."""
    return user_config_dir() / "pricing.toml"


def read_ui_language(path: Path) -> UiLanguage:
    """Read the saved UI language preference, defaulting to English."""
    try:
        return "zh" if path.read_bytes().strip() == b"zh" else "en"
    except OSError:
        return "en"
