# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Antigravity `.agents/` customization tree, settings materialization, and CLI flag mapping."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from hashlib import sha256
from pathlib import Path

from forersi.agent_runtimes.account_profiles import (
    default_harness_config_dir,
    isolated_profiles_directory,
    resolve_host_home,
    resolve_profile_config_dir,
)
from forersi.agent_runtimes.base_runtime import LOOPBACK_MCP_TIMEOUT_SECONDS
from forersi.agent_runtimes.lifecycle.context_window import resolve_auto_compact_tokens
from forersi.config import AgentConfig
from forersi.sessions.location import is_isolated_session_cwd
from forersi.utils.paths import remove_directory_tree, write_private_text

from .native_status import agy_python_command, status_line_settings

__all__ = [
    "AGY_EFFORT_SUFFIXES",
    "AGY_MCP_SERVER_NAME_RE",
    "AGY_STANDALONE_BUILTIN_MODELS",
    "AGY_SUFFIXED_EFFORT_FAMILIES",
    "agy_base_environment",
    "cleanup_agy_mcp_server_caches",
    "ensure_agy_mcp_server_name",
    "is_known_agy_model",
    "materialize_agy_ephemeral_workspace",
    "materialize_agy_member_workspace",
    "read_user_statusline_config",
    "refresh_agy_member_rules_and_skills",
    "resolve_agy_model_args",
    "sanitize_composer_prompt",
    "write_agy_skills_manifest",
]

AGY_MCP_SERVER_NAME_RE = re.compile(r"^frsi_[0-9a-f]{6,16}$")

AGY_SUFFIXED_EFFORT_FAMILIES: dict[str, frozenset[str]] = {
    "gemini-4-neon": frozenset({"low", "medium", "high", "xhigh"}),
    "gemini-4-hydrogen": frozenset({"low", "medium", "high", "xhigh"}),
    "gemini-4-carbon": frozenset({"low", "medium", "high"}),
    "gemini-helium": frozenset({"low", "medium", "high", "xhigh"}),
    "claude-opus-5-5": frozenset({"low", "medium", "high"}),
    "claude-sonnet-5-5": frozenset({"low", "medium", "high"}),
}
AGY_EFFORT_SUFFIXES: tuple[str, ...] = ("-low", "-medium", "-high", "-xhigh")
AGY_STANDALONE_BUILTIN_MODELS: frozenset[str] = frozenset(
    {
        "gemini-pro-orchestrator",
        "gemini-pro-orchestrator-neon",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-pro",
        "gemini-3.1-flash-lite",
        "gemini-3-pro",
        "gemini-3-flash",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    }
)


def is_known_agy_model(model: str | None) -> bool:
    """Return whether `model` is a valid built-in Antigravity family, tier slug, or Gemini ID."""
    cleaned = (model or "").strip().lower()
    if not cleaned:
        return False
    if cleaned in AGY_STANDALONE_BUILTIN_MODELS or cleaned in AGY_SUFFIXED_EFFORT_FAMILIES:
        return True
    for family, supported_tiers in AGY_SUFFIXED_EFFORT_FAMILIES.items():
        prefix = f"{family}-"
        if cleaned.startswith(prefix) and cleaned[len(prefix) :] in supported_tiers:
            return True
    return False


def agy_base_environment(
    *,
    model: str | None = None,
    auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
) -> dict[str, str]:
    """Return clean `os.environ` with ForeRSI's model-clamped auto-compaction trigger default."""
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("ANTIGRAVITY_")
    }
    compact_tokens = resolve_auto_compact_tokens(model, target=auto_compact_tokens)
    environment.setdefault("AGY_CLI_AUTO_COMPACT_OVERRIDE", str(compact_tokens))
    environment.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return environment


def resolve_agy_model_args(model: str | None, effort: str | None) -> list[str]:
    """Build `agy` `--model` / `--effort` flags, mapping suffixed tier families cleanly."""
    clean_model = (model or "").strip()
    clean_effort = (effort or "").strip().lower()
    if clean_model in AGY_SUFFIXED_EFFORT_FAMILIES:
        supported = AGY_SUFFIXED_EFFORT_FAMILIES[clean_model]
        tier = clean_effort
        if tier in {"max", "xhigh"} and "xhigh" not in supported:
            tier = "high"
        elif tier == "max":
            tier = "xhigh"
        if tier not in supported:
            tier = "high" if "high" in supported else "medium"
        return ["--model", f"{clean_model}-{tier}"]
    if clean_model.endswith(AGY_EFFORT_SUFFIXES):
        return ["--model", clean_model]
    args: list[str] = []
    if clean_model:
        args.extend(["--model", clean_model])
    if clean_effort:
        args.extend(["--effort", clean_effort])
    return args


def sanitize_composer_prompt(message: str) -> str:
    """Prevent workflow prompts starting with `/` or `@` from triggering TUI slash/mention menus."""
    stripped = message.lstrip(" ")
    if stripped.startswith(("/", "@")):
        return " " + stripped
    return message


def ensure_agy_mcp_server_name(
    workflow_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    name_file: Path | None = None,
) -> str:
    """Return a compact deterministic per-member MCP server identifier (`frsi_<10hex>`).

    Scopes `~/.gemini/antigravity-cli/mcp/frsi_<10hex>/` tool schema caches by
    `(workflow_directory.resolve(), workgroup_name, agent_name)` so concurrent roles
    (`Coordinator`, `Explorer`, `Experimenter`, `Checker`, `Watchdog`) never overwrite
    each other's role tool definitions on disk.
    """
    if name_file is not None and name_file.is_file():
        with suppress(OSError):
            existing = name_file.read_text(encoding="utf-8").strip()
            if AGY_MCP_SERVER_NAME_RE.fullmatch(existing):
                return existing
    seed = f"{workflow_directory.expanduser().resolve()}\0{workgroup_name}\0{agent_name}"
    name = f"frsi_{sha256(seed.encode('utf-8')).hexdigest()[:10]}"
    if name_file is not None:
        write_private_text(name_file, name + "\n")
    return name


def cleanup_agy_mcp_server_caches(
    server_names: Iterable[str],
    *,
    home: Path | None = None,
) -> None:
    """Remove owned `frsi_*` MCP schema cache directories across host and isolated `agy` stores."""
    valid_names = {
        cleaned
        for raw_name in server_names
        if AGY_MCP_SERVER_NAME_RE.fullmatch(cleaned := str(raw_name).strip())
    }
    if not valid_names:
        return
    resolved_home = resolve_host_home(home)
    mcp_roots: list[Path] = [
        resolved_home / ".gemini" / "antigravity-cli" / "mcp",
        resolved_home / ".gemini" / "antigravity" / "mcp",
    ]
    profiles_dir = isolated_profiles_directory("antigravity")
    if profiles_dir.is_dir():
        with suppress(OSError):
            for entry_dir in profiles_dir.iterdir():
                if entry_dir.is_dir():
                    mcp_roots.append(entry_dir / "mcp")
    for mcp_root in mcp_roots:
        for server_name in valid_names:
            target = mcp_root / server_name
            if target.is_dir():
                remove_directory_tree(target, ignore_errors=True)


def read_user_statusline_config(home: Path | None = None) -> tuple[str | None, bool]:
    """Return `(command, stack_with_default)` if user configured an active `statusLine` in `settings.json`."""
    candidates = (
        resolve_profile_config_dir("antigravity", home=home) / "settings.json",
        default_harness_config_dir("antigravity", home=home) / "settings.json",
    )
    settings_path = next((path for path in candidates if path.is_file()), None)
    if settings_path is None:
        return None, False
    try:
        raw = json.loads(settings_path.read_bytes()).get("statusLine")
    except (OSError, json.JSONDecodeError):
        return None, False
    if not isinstance(raw, dict) or raw.get("enabled", True) is False:
        return None, False
    command = raw.get("command")
    if not isinstance(command, str) or not command.strip():
        return None, False
    cleaned = command.strip()
    if "FORERSI_AGY_STATUSLINE" in cleaned or "native_status.py" in cleaned:
        return None, False
    return cleaned, bool(raw.get("stack_with_default", False))


def materialize_agy_member_workspace(
    *,
    member_workspace: Path,
    settings_file: Path,
    agent_working_directory: Path,
    server_name: str,
    has_tools: bool,
    stdio_server_descriptor: Mapping[str, object],
    skill_directories: Sequence[Path],
    effective_prompt: str | None,
    use_gemini_api_key: bool,
) -> tuple[str | None, bool]:
    """Materialize member-private `.agents/` (`mcp_config.json`, rules, skills, hooks) and `settings.json`.

    Returns `(user_statusline_command, has_mounted_skills)`.
    """
    agents_root = _ensure_agy_workspace_git_and_agents_dir(member_workspace)

    mcp_path = agents_root / "mcp_config.json"
    if has_tools:
        write_private_text(
            mcp_path,
            json.dumps(
                {
                    "mcpServers": {
                        server_name: {
                            **stdio_server_descriptor,
                            "timeoutSeconds": LOOPBACK_MCP_TIMEOUT_SECONDS,
                        }
                    }
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
    else:
        mcp_path.unlink(missing_ok=True)

    has_mounted_skills = write_agy_skills_manifest(agents_root, skill_directories)
    _write_agy_role_rule(agents_root, effective_prompt, has_tools=has_tools)

    hook_command = agy_python_command("FORERSI_AGY_TURN_HOOK")
    matcher = (
        "ask_question|ask_permission|ask_custom_permission|ask_user|ask_user_question|"
        "invoke_subagent|browser_subagent|"
        f"mcp_{server_name}_.*|mcp__{server_name}__.*"
    )
    hooks_config = {
        "forersi": {
            "PreInvocation": [{"type": "command", "command": hook_command, "timeout": 15}],
            "PreToolUse": [
                {
                    "matcher": matcher,
                    "hooks": [{"type": "command", "command": hook_command, "timeout": 15}],
                }
            ],
            "Stop": [{"type": "command", "command": hook_command, "timeout": 15}],
        }
    }
    write_private_text(agents_root / "hooks.json", json.dumps(hooks_config, indent=2) + "\n")

    user_sl_cmd, user_stack_default = read_user_statusline_config()
    stack_default = user_stack_default if user_sl_cmd else True
    settings: dict[str, object] = status_line_settings(stack_with_default=stack_default) | {
        "agentMode": "",
        "editorMode": "default",
        "artifactReviewPolicy": "always-proceed",
        "queuedMessages": "send-immediately",
        "allowNonWorkspaceAccess": True,
    }
    if is_isolated_session_cwd(agent_working_directory):
        settings["trustedWorkspaces"] = list(
            dict.fromkeys((str(member_workspace.resolve()), str(agent_working_directory)))
        )
    if use_gemini_api_key:
        settings["modelProvider"] = "gemini"
    write_private_text(settings_file, json.dumps(settings, ensure_ascii=False) + "\n")
    return user_sl_cmd, has_mounted_skills


def refresh_agy_member_rules_and_skills(
    member_workspace: Path,
    *,
    skill_directories: Sequence[Path],
    effective_prompt: str | None,
) -> None:
    """Update `.agents/skills.json` and `.agents/rules/forersi-role.md` in place."""
    agents_root = member_workspace / ".agents"
    if not agents_root.is_dir():
        return
    write_agy_skills_manifest(agents_root, skill_directories)
    _write_agy_role_rule(agents_root, effective_prompt, has_tools=True)


def materialize_agy_ephemeral_workspace(
    *,
    ephemeral_workspace: Path,
    settings_path: Path,
    tool_matcher: str,
    skill_directories: Sequence[Path],
    read_only: bool,
    use_gemini_api_key: bool,
) -> tuple[bool, list[Path]]:
    """Stage transient `.agents/` hooks/skills and `settings.json` for `run_agy_ephemeral_subagent`."""
    agents_dir = _ensure_agy_workspace_git_and_agents_dir(ephemeral_workspace)
    has_mounted_skills = False
    skill_parent_dirs: list[Path] = []
    if skill_directories:
        has_mounted_skills = write_agy_skills_manifest(agents_dir, skill_directories)
        if has_mounted_skills:
            for skill_dir in skill_directories:
                candidate_parent = Path(skill_dir).expanduser().resolve().parent
                if candidate_parent.is_dir():
                    skill_parent_dirs.append(candidate_parent)

    hook_command = agy_python_command("FORERSI_AGY_TURN_HOOK")
    hooks_config = {
        "forersi-ephemeral": {
            "SessionStart": [{"type": "command", "command": hook_command, "timeout": 10}],
            "PreToolUse": [
                {
                    "matcher": tool_matcher,
                    "hooks": [{"type": "command", "command": hook_command, "timeout": 10}],
                }
            ],
        }
    }
    write_private_text(agents_dir / "hooks.json", json.dumps(hooks_config) + "\n")

    settings: dict[str, object] = {
        "agentMode": "",
        "artifactReviewPolicy": "always-proceed",
        "allowNonWorkspaceAccess": not read_only,
    }
    if use_gemini_api_key:
        settings["modelProvider"] = "gemini"
    write_private_text(settings_path, json.dumps(settings, ensure_ascii=False) + "\n")
    return has_mounted_skills, skill_parent_dirs


def write_agy_skills_manifest(
    agents_root: Path,
    skill_directories: Sequence[Path],
) -> bool:
    """Write or remove `.agents/skills.json` for `skill_directories`; return `True` if written."""
    skills_path = agents_root / "skills.json"
    if skill_directories:
        from forersi.workflow_runtimes.knowledge.skills import build_antigravity_skills_manifest

        manifest = build_antigravity_skills_manifest(skill_directories)
        if manifest is not None:
            write_private_text(
                skills_path,
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            )
            return True
    skills_path.unlink(missing_ok=True)
    return False


def _ensure_agy_workspace_git_and_agents_dir(workspace_dir: Path) -> Path:
    """Ensure `workspace_dir/.agents` and a minimal `.git/HEAD` root marker exist (`0o700`)."""
    agents_root = workspace_dir / ".agents"
    agents_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    git_dir = workspace_dir / ".git"
    if not git_dir.exists():
        (git_dir / "objects").mkdir(mode=0o700, parents=True, exist_ok=True)
        (git_dir / "refs").mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(git_dir / "HEAD", "ref: refs/heads/main\n")
    return agents_root


def _write_agy_role_rule(
    agents_root: Path,
    effective_prompt: str | None,
    *,
    has_tools: bool,
) -> None:
    """Write or remove `.agents/rules/forersi-role.md` (`trigger: always_on`)."""
    rules_dir = agents_root / "rules"
    (rules_dir / "fore-rsi-role.md").unlink(missing_ok=True)
    rule_path = rules_dir / "forersi-role.md"
    if effective_prompt:
        body = effective_prompt.strip()
        if has_tools:
            body = (
                f"{body}\n\n"
                "Execution cadence note: in headless step runs, an assistant turn containing "
                "prose alone with zero tool calls ends the active turn immediately. Keep your "
                "plain-language causal reasoning in the same response as your next native tool "
                "call or step exit MCP tool call (including right after background task wakeups)."
            )
        write_private_text(
            rule_path,
            f"---\ntrigger: always_on\n---\n\n{body}\n",
        )
    elif has_tools:
        rule_path.unlink(missing_ok=True)
