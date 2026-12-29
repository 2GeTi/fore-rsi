# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Whitelist-projected runtime homes, config sanitization, and OAuth credential write-back.

Owns native CLI isolation wrappers for Codex (`CODEX_HOME`), Antigravity (`$HOME`), and Pi
(`PI_CODING_AGENT_DIR`) so workflow seats never inherit host personal `AGENTS.md`, hooks,
plugins, MCP servers, or unmounted skills while keeping OAuth refreshes, shared session stores,
and Windows `WinError 1314` fallbacks safe and fast (`<3 ms`).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.account_profiles.inspection import resolve_host_home
from forersi.agent_runtimes.account_profiles.provisioning import harness_profiles_root
from forersi.sessions.location import resolve_enclosing_git_root
from forersi.utils.paths import (
    exclusive_file_lock,
    is_link_or_junction,
    link_directory,
    link_or_copy_shared_file,
    merge_and_link_shared_subdir,
    read_unique_lines,
    remove_directory_tree,
    safe_expanduser,
    unlink_link_or_junction,
    write_private_bytes,
    write_private_text,
)
from forersi.workflow_runtimes.knowledge.skills import (
    SKILL_FILENAME,
    SKIPPED_SKILL_WALK_DIRS,
    assign_unique_skill_slugs,
    normalize_skill_directories,
)

__all__ = [
    "AGY_SOURCE_CLI_DIR_ENV",
    "agy_isolated_homes_root",
    "agy_isolated_workflow_homes_root",
    "read_isolated_agy_source_cli_dir",
    "remove_isolated_agy_home",
    "remove_isolated_agy_workflow_homes",
    "stage_isolated_agy_home",
    "stage_isolated_pi_dir",
    "stage_merged_codex_home",
    "sync_isolated_agy_credentials",
    "sync_isolated_codex_credentials",
    "sync_isolated_pi_credentials",
]

AGY_SOURCE_CLI_DIR_ENV = "FORERSI_AGY_SOURCE_CLI_DIR"

_AGY_SOURCE_CLI_DIR_FILENAME = ".forersi-source-cli-dir"
_PI_SOURCE_DIR_FILENAME = ".forersi-source-pi-dir"
_CODEX_SOURCE_HOME_FILENAME = ".forersi-source-codex-home"
_COPIED_MANIFEST_FILENAME = ".forersi-copied-files"
_CODEX_MIRRORED_MANIFEST_FILENAME = ".forersi-mirrored"
_CRED_SYNC_LOCK_FILENAME = ".forersi-cred-sync.lock"

_CODEX_ISOLATED_ALLOW_FILES = frozenset(
    {
        "auth.json",
        "models_cache.json",
        "version.json",
    }
)
_CODEX_RESERVED_NAMES = frozenset(
    {
        "skills",
        "sessions",
        "archived_sessions",
        "config.toml",
        _CODEX_MIRRORED_MANIFEST_FILENAME,
        _CODEX_SOURCE_HOME_FILENAME,
        "sqlite",
        "ipc",
        "app-server-control",
        "app-server-daemon",
        "process_manager",
        "thread-writer-locks",
        "tmp",
        ".tmp",
    }
)
_CODEX_LEGACY_MIRRORED_NAMES = frozenset(
    {
        "auth.json",
        "config.toml",
        "AGENTS.md",
        "hooks.json",
        "herdr-agent-state.sh",
        "rules",
        "plugins",
        "packages",
        "memories",
        "memories_v2",
    }
)
_CODEX_CONFIG_ALLOW_KEYS = frozenset(
    {
        "model",
        "model_provider",
        "model_providers",
        "model_reasoning_effort",
        "model_reasoning_summary",
        "model_verbosity",
        "model_context_window",
        "model_auto_compact_token_limit",
        "prompt_cache_retention",
        "chatgpt_base_url",
        "cli_auth_credentials_store",
        "forced_chatgpt_workspace_id",
        "forced_login_method",
        "profile",
        "profiles",
        "proxy",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "ca_bundle",
        "web_search",
        "projects",
        "features",
    }
)
_CODEX_PROFILE_ALLOW_KEYS = frozenset(
    {
        "model",
        "model_provider",
        "model_reasoning_effort",
        "model_reasoning_summary",
        "model_verbosity",
        "model_context_window",
        "model_auto_compact_token_limit",
        "prompt_cache_retention",
        "chatgpt_base_url",
        "web_search",
    }
)
_CODEX_DISABLED_FEATURES = frozenset({"codex_hooks", "plugins", "mcp"})

_AGY_ISOLATED_HOME_SKIP_DOT_NAMES = frozenset(
    {
        ".agents",
        ".gemini",
        ".codex",
        ".claude",
        ".pi",
        _COPIED_MANIFEST_FILENAME,
    }
)
_AGY_ISOLATED_SHARED_DIRS = (
    "conversations",
    "brain",
    "cache",
    "mcp",
    "log",
    "implicit",
    "media_cas",
    "presence",
    "crashes",
)
_AGY_ISOLATED_OPTIONAL_DIRS = ("bin", "builtin")
_AGY_ISOLATED_CREDENTIAL_FILES = frozenset(
    {
        "antigravity-oauth-token",
        "antigravity-oauth-token-unified",
        "antigravity-oauth-token-unified-session",
        "oauth_creds.json",
    }
)
_AGY_ISOLATED_ALLOW_FILES = _AGY_ISOLATED_CREDENTIAL_FILES | frozenset(
    {
        "google_accounts.json",
        "installation_id",
        "jetski_state.pbtxt",
        "antigravity_state.pbtxt",
    }
)
_AGY_ISOLATED_SETTINGS_ALLOW_KEYS = frozenset(
    {
        "modelProvider",
        "proxy",
        "httpProxy",
        "httpsProxy",
        "noProxy",
        "apiEndpoint",
        "baseUrl",
        "customModels",
        "custom_models",
        "models",
        "caCerts",
        "caBundle",
    }
)
_AGY_ISOLATED_TRANSIENT_FILES = frozenset(
    {
        "settings.json",
        _AGY_SOURCE_CLI_DIR_FILENAME,
        "conversation_summaries.db",
        "conversation_summaries.db-wal",
        "conversation_summaries.db-shm",
        "cli.log",
        "last_check.timestamp",
    }
)

_PI_ISOLATED_ALLOW_FILES = frozenset(
    {
        "auth.json",
        "models.json",
        "models-store.json",
    }
)
_PI_ISOLATED_SETTINGS_ALLOW_KEYS = frozenset(
    {
        "defaultProvider",
        "defaultModel",
        "enabledModels",
        "defaultThinkingLevel",
        "compaction",
        "proxy",
        "httpProxy",
        "httpsProxy",
        "noProxy",
        "caCerts",
        "retry",
        "transport",
    }
)

_TOML_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")


# ------------------------------------------------------------------
# Codex isolation
# ------------------------------------------------------------------


def stage_merged_codex_home(
    real_codex_home: Path,
    temp_root: Path,
    skill_directories: Sequence[Path],
    *,
    isolate_skills: bool = True,
    cwd: Path | None = None,
    host_home: Path | None = None,
) -> Path:
    """Create or refresh a `<3ms` whitelist-projected `CODEX_HOME` with exact seat `skill_directories`.

    Called by `CodexAgentRuntime.open_conversation` and `CodexAgentRuntime.run_ephemeral_subagent`.
    Returns `<temp_root>/codex_home` projecting only whitelisted auth/cache files, shared
    `sessions/` and `archived_sessions/`, a sanitized `config.toml` (stripping personal MCP,
    hooks, and plugins while disabling extraneous `$HOME/.agents/skills` and repo `.agents/skills`
    when `isolate_skills=True`), and exact `skills/<slug>/` entries.

    Staging flow:
        sync refreshed `auth.json` back to `real_codex_home`
            --> prune stale links and legacy host mirrors (preserving live runtime dirs)
            --> link shared `sessions/` & `archived_sessions/` + whitelisted auth/cache files
            --> write `.forersi-source-codex-home`, sanitized `config.toml`, and `.forersi-mirrored`
            --> materialize exact `skills/<slug>/` links and prune stale skill entries
    """
    resolved_dirs = normalize_skill_directories(skill_directories)
    merged_home = (temp_root / "codex_home").resolve()
    merged_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    source_home = real_codex_home.expanduser().resolve()
    manifest_path = merged_home / _CODEX_MIRRORED_MANIFEST_FILENAME
    disabled_skill_files = (
        _collect_codex_extraneous_skill_files(resolved_dirs, cwd=cwd, host_home=host_home)
        if isolate_skills
        else ()
    )

    # Stage 1: preserve any token refresh before re-linking auth.json.
    if source_home.is_dir():
        _sync_isolated_credential_file_back(merged_home / "auth.json", source_home / "auth.json")

    source_entries: dict[str, Path] = {}
    if source_home.is_dir():
        for allow_name in sorted(_CODEX_ISOLATED_ALLOW_FILES):
            candidate = source_home / allow_name
            if candidate.is_file() or candidate.is_symlink():
                source_entries[allow_name] = candidate

    prior_mirrored = set(read_unique_lines(manifest_path)) | _CODEX_LEGACY_MIRRORED_NAMES
    with os.scandir(merged_home) as entries:
        for member in entries:
            if member.name in _CODEX_RESERVED_NAMES or member.name in source_entries:
                continue
            member_path = Path(member.path)
            if is_link_or_junction(member_path) or member.name in prior_mirrored:
                _remove_isolated_entry(member_path)

    # Stage 2: project shared session archives, whitelisted files, and sanitized config.toml.
    for shared_session_subdir in ("sessions", "archived_sessions"):
        source_sessions = source_home / shared_session_subdir
        with suppress(OSError):
            source_sessions.mkdir(mode=0o700, parents=True, exist_ok=True)
            merge_and_link_shared_subdir(
                merged_home / shared_session_subdir,
                source_sessions.resolve(),
            )

    for entry_name, entry in source_entries.items():
        with suppress(OSError):
            _project_isolated_entry(entry, merged_home / entry_name)
    _write_source_dir_pointer(merged_home / _CODEX_SOURCE_HOME_FILENAME, source_home)
    _sync_isolated_codex_config_toml(
        source_home / "config.toml",
        merged_home / "config.toml",
        disabled_skill_files=disabled_skill_files,
    )
    with suppress(OSError):
        if source_entries:
            _write_private_text_if_changed(
                manifest_path,
                "\n".join(sorted(source_entries)) + "\n",
            )
        else:
            manifest_path.unlink(missing_ok=True)

    # Stage 3: materialize exact skill links under merged_home/skills/.
    merged_skills = merged_home / "skills"
    _ensure_private_real_dir(merged_skills)

    desired_skills: dict[str, Path] = {}
    if not isolate_skills:
        source_skills = source_home / "skills"
        if source_skills.is_dir():
            with suppress(OSError):
                for entry in sorted(source_skills.iterdir(), key=lambda p: p.name):
                    desired_skills[entry.name] = entry

    used_slugs = assign_unique_skill_slugs(resolved_dirs) if resolved_dirs else ()
    for skill_dir, slug in zip(resolved_dirs, used_slugs, strict=True):
        desired_skills[slug] = skill_dir

    for slug, skill_source in desired_skills.items():
        dest = merged_skills / slug
        with suppress(OSError):
            if skill_source.is_dir() and not is_link_or_junction(dest) and dest.is_dir():
                remove_directory_tree(dest, ignore_errors=True)
            _project_isolated_entry(skill_source, dest)

    with suppress(OSError), os.scandir(merged_skills) as existing_skills:
        for member in existing_skills:
            if member.name not in desired_skills:
                _remove_isolated_entry(Path(member.path))

    return merged_home


# ------------------------------------------------------------------
# Antigravity isolation
# ------------------------------------------------------------------


def agy_isolated_homes_root(*, home: Path | None = None) -> Path:
    """Return `<state_root>/account_profiles/antigravity/isolated_homes` outside project trees."""
    return (harness_profiles_root("antigravity", home=home) / "isolated_homes").resolve()


def agy_isolated_workflow_homes_root(
    workflow_directory: Path,
    *,
    home: Path | None = None,
) -> Path:
    """Return the isolated Antigravity homes root owned by `workflow_directory`."""
    digest = hashlib.sha256(
        str(workflow_directory.expanduser().resolve()).encode("utf-8")
    ).hexdigest()[:16]
    return agy_isolated_homes_root(home=home) / f"wf-{digest}"


def stage_isolated_agy_home(
    source_home: Path,
    temp_root: Path,
) -> Path:
    """Create or refresh a `<2ms` whitelist-projected Antigravity `$HOME`.

    Called by `AntigravityAgentRuntime.launch_environment` and `run_agy_ephemeral_subagent`.
    Staged outside project trees so `~/Desktop`, `~/projects`, and `FORERSI_HOST_HOME` unwrapping
    stay intact while blocking host `.agents/`, `.gemini/config/`, `GEMINI.md`, and personal MCP
    configs. Returns `<temp_root>/agy_home`.

    Staging flow:
        project non-agent entries of `source_home` (Windows skips copying non-dot files on 1314)
            --> materialize empty `0700` `.agents/` and `.gemini/config/`
            --> sync refreshed OAuth tokens back to `source_home/.gemini/antigravity-cli/`
            --> link shared subdirs (`conversations`, `brain`, `cache`, ...) + whitelisted auth files
            --> write `.forersi-source-cli-dir` & sanitized `settings.json` --> prune stale entries
    """
    isolated_home = (temp_root / "agy_home").resolve()
    isolated_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_source = source_home.expanduser().resolve()

    # Stage 1: mirror safe top-level home entries while excluding all agent dot-directories.
    expected_top: set[str] = {".agents", ".gemini", _COPIED_MANIFEST_FILENAME}
    copied_top: list[str] = []
    if resolved_source.is_dir() and resolved_source != isolated_home:
        try:
            top_entries = sorted(resolved_source.iterdir(), key=lambda p: p.name)
        except OSError as error:
            logger.warning("Failed to list {} for isolated agy home: {}", resolved_source, error)
            top_entries = []
        for entry in top_entries:
            if entry.name in _AGY_ISOLATED_HOME_SKIP_DOT_NAMES:
                continue
            with suppress(OSError):
                if entry.resolve() == isolated_home:
                    continue
            expected_top.add(entry.name)
            dest = isolated_home / entry.name
            try:
                copied = _project_isolated_entry(
                    entry,
                    dest,
                    allow_windows_copy=entry.name.startswith("."),
                )
            except OSError as error:
                logger.warning("Failed to link agy home entry {} -> {}: {}", entry, dest, error)
                continue
            if copied:
                copied_top.append(entry.name)
    _prune_isolated_dir_entries(
        isolated_home,
        expected_names=expected_top,
        copied_manifest_names=copied_top,
    )

    # Stage 2: enforce empty shadow barriers for `.agents/` and `.gemini/config/`.
    isolated_gemini = isolated_home / ".gemini"
    for barrier_dir, allowed_children in (
        (isolated_home / ".agents", set[str]()),
        (isolated_gemini, {"config", "antigravity-cli"}),
        (isolated_gemini / "config", set[str]()),
    ):
        _ensure_private_real_dir(barrier_dir)
        _prune_isolated_dir_entries(
            barrier_dir,
            expected_names={_COPIED_MANIFEST_FILENAME, *allowed_children},
            copied_manifest_names=(),
        )

    # Stage 3: project whitelisted auth/state files and shared subdirs into `.gemini/antigravity-cli/`.
    source_cli_dir = (resolved_source / ".gemini" / "antigravity-cli").resolve()
    source_cli_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    isolated_cli = isolated_gemini / "antigravity-cli"
    _ensure_private_real_dir(isolated_cli)

    expected_cli: set[str] = {_COPIED_MANIFEST_FILENAME, *_AGY_ISOLATED_TRANSIENT_FILES}
    for cred_name in sorted(_AGY_ISOLATED_CREDENTIAL_FILES):
        _sync_isolated_credential_file_back(isolated_cli / cred_name, source_cli_dir / cred_name)

    for subdir in _AGY_ISOLATED_SHARED_DIRS:
        source_subdir = source_cli_dir / subdir
        with suppress(OSError):
            source_subdir.mkdir(mode=0o700, parents=True, exist_ok=True)
            expected_cli.add(subdir)
            link_directory(isolated_cli / subdir, source_subdir.resolve(), replace_stale=True)

    for opt_subdir in _AGY_ISOLATED_OPTIONAL_DIRS:
        source_subdir = source_cli_dir / opt_subdir
        if source_subdir.is_dir():
            with suppress(OSError):
                expected_cli.add(opt_subdir)
                link_directory(
                    isolated_cli / opt_subdir, source_subdir.resolve(), replace_stale=True
                )

    projected_cli, copied_cli = _project_allow_files(
        source_cli_dir,
        isolated_cli,
        _AGY_ISOLATED_ALLOW_FILES,
        label="agy auth entry",
    )
    expected_cli.update(projected_cli)

    _write_source_dir_pointer(isolated_cli / _AGY_SOURCE_CLI_DIR_FILENAME, source_cli_dir)
    _sync_isolated_json_settings(
        source_cli_dir / "settings.json",
        isolated_cli / "settings.json",
        allow_keys=_AGY_ISOLATED_SETTINGS_ALLOW_KEYS,
    )
    _prune_isolated_dir_entries(
        isolated_cli,
        expected_names=expected_cli,
        copied_manifest_names=copied_cli,
    )
    return isolated_home


def read_isolated_agy_source_cli_dir(cli_dir: Path) -> Path | None:
    """Return the canonical real `antigravity-cli` source directory recorded inside `cli_dir`, if any."""
    return _read_source_dir_pointer(cli_dir / _AGY_SOURCE_CLI_DIR_FILENAME)


def remove_isolated_agy_home(isolated_home: Path) -> None:
    """Sync refreshed OAuth credentials back, then safely unlink and remove `isolated_home`.

    Never descends into symlinked or junctioned host directories: if `isolated_home` itself or
    any intermediate wrapper directory (`.gemini`, `antigravity-cli`, `config`, `.agents`) is a
    symbolic link or Windows junction, unlinks only the link itself without touching its target.
    """
    if is_link_or_junction(isolated_home):
        unlink_link_or_junction(isolated_home)
        return
    if not isolated_home.is_dir():
        return

    gem_dir = isolated_home / ".gemini"
    if is_link_or_junction(gem_dir):
        unlink_link_or_junction(gem_dir)
    elif gem_dir.is_dir():
        cli_dir = gem_dir / "antigravity-cli"
        cfg_dir = gem_dir / "config"
        if is_link_or_junction(cli_dir):
            unlink_link_or_junction(cli_dir)
        elif cli_dir.is_dir():
            source_cli = read_isolated_agy_source_cli_dir(cli_dir)
            sync_isolated_agy_credentials(isolated_home)
            removable_files = set(_AGY_ISOLATED_TRANSIENT_FILES)
            if source_cli is not None and source_cli != cli_dir.resolve():
                removable_files.update(_AGY_ISOLATED_ALLOW_FILES)
            for removable_name in removable_files:
                removable_path = cli_dir / removable_name
                if not is_link_or_junction(removable_path) and removable_path.is_file():
                    with suppress(OSError):
                        removable_path.unlink(missing_ok=True)
            _unlink_direct_links_and_manifest_copies(cli_dir)
            with suppress(OSError):
                cli_dir.rmdir()
        if is_link_or_junction(cfg_dir):
            unlink_link_or_junction(cfg_dir)
        elif cfg_dir.is_dir():
            _unlink_direct_links_and_manifest_copies(cfg_dir)
            with suppress(OSError):
                cfg_dir.rmdir()
        _unlink_direct_links_and_manifest_copies(gem_dir)
        with suppress(OSError):
            gem_dir.rmdir()

    agents_dir = isolated_home / ".agents"
    if is_link_or_junction(agents_dir):
        unlink_link_or_junction(agents_dir)
    elif agents_dir.is_dir():
        _unlink_direct_links_and_manifest_copies(agents_dir)
        with suppress(OSError):
            agents_dir.rmdir()

    _unlink_direct_links_and_manifest_copies(isolated_home)
    with suppress(OSError):
        isolated_home.rmdir()


def remove_isolated_agy_workflow_homes(
    workflow_directory: Path,
    *,
    home: Path | None = None,
) -> None:
    """Delete all member isolated Antigravity home wrappers owned by `workflow_directory`."""
    wf_root = agy_isolated_workflow_homes_root(workflow_directory, home=home)
    if is_link_or_junction(wf_root):
        unlink_link_or_junction(wf_root)
        return
    if not wf_root.is_dir():
        return
    with suppress(OSError):
        for member_root in sorted(wf_root.iterdir()):
            if is_link_or_junction(member_root):
                unlink_link_or_junction(member_root)
                continue
            if member_root.is_dir():
                remove_isolated_agy_home(member_root / "agy_home")
                with suppress(OSError):
                    member_root.rmdir()
    with suppress(OSError):
        wf_root.rmdir()


# ------------------------------------------------------------------
# Pi isolation
# ------------------------------------------------------------------


def stage_isolated_pi_dir(
    source_pi_dir: Path,
    temp_root: Path,
) -> Path:
    """Create or refresh a `<2ms` whitelist-projected `PI_CODING_AGENT_DIR`.

    Called by `PiAgentRuntime.launch_environment` and `PiAgentRuntime.run_ephemeral_subagent`.
    Projects only `auth.json`, `models.json`, `models-store.json`, and a whitelist-sanitized
    `settings.json` (model defaults, compaction, proxy/transport settings) while excluding host
    `mcp.json`, `trust.json`, `AGENTS.md`, `CLAUDE.md`, `extensions/`, `skills/`, and `prompts/`.
    """
    isolated_pi = (temp_root / "pi_agent").resolve()
    isolated_pi.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_source = source_pi_dir.expanduser().resolve()

    expected_names: set[str] = {
        "settings.json",
        _PI_SOURCE_DIR_FILENAME,
        _COPIED_MANIFEST_FILENAME,
    }
    copied_names: list[str] = []
    if resolved_source.is_dir() and resolved_source != isolated_pi:
        _sync_isolated_credential_file_back(
            isolated_pi / "auth.json", resolved_source / "auth.json"
        )
        projected_pi, copied_names = _project_allow_files(
            resolved_source,
            isolated_pi,
            _PI_ISOLATED_ALLOW_FILES,
            label="pi credential file",
        )
        expected_names.update(projected_pi)
        _write_source_dir_pointer(isolated_pi / _PI_SOURCE_DIR_FILENAME, resolved_source)
        _sync_isolated_json_settings(
            resolved_source / "settings.json",
            isolated_pi / "settings.json",
            allow_keys=_PI_ISOLATED_SETTINGS_ALLOW_KEYS,
        )
    else:
        _remove_isolated_entry(isolated_pi / "settings.json")

    _prune_isolated_dir_entries(
        isolated_pi,
        expected_names=expected_names,
        copied_manifest_names=copied_names,
    )
    return isolated_pi


# ------------------------------------------------------------------
# Locked OAuth credential write-back
# ------------------------------------------------------------------


def sync_isolated_agy_credentials(isolated_home: Path) -> None:
    """Write back any refreshed Antigravity OAuth token files from `isolated_home` to its source profile."""
    gem_dir = isolated_home / ".gemini"
    cli_dir = gem_dir / "antigravity-cli"
    if (
        is_link_or_junction(isolated_home)
        or is_link_or_junction(gem_dir)
        or is_link_or_junction(cli_dir)
    ):
        return
    _sync_isolated_credential_set(
        cli_dir,
        pointer_filename=_AGY_SOURCE_CLI_DIR_FILENAME,
        credential_filenames=sorted(_AGY_ISOLATED_CREDENTIAL_FILES),
    )


def sync_isolated_pi_credentials(isolated_pi_dir: Path) -> None:
    """Write back any refreshed Pi `auth.json` from `isolated_pi_dir` to its source profile."""
    _sync_isolated_credential_set(
        isolated_pi_dir,
        pointer_filename=_PI_SOURCE_DIR_FILENAME,
        credential_filenames=("auth.json",),
    )


def sync_isolated_codex_credentials(isolated_codex_home: Path) -> None:
    """Write back any refreshed Codex `auth.json` from `isolated_codex_home` to its source profile."""
    _sync_isolated_credential_set(
        isolated_codex_home,
        pointer_filename=_CODEX_SOURCE_HOME_FILENAME,
        credential_filenames=("auth.json",),
    )


# ------------------------------------------------------------------
# Internal Codex skill suppression, TOML/JSON projection, and fs helpers
# ------------------------------------------------------------------


def _sync_isolated_credential_file_back(isolated_file: Path, source_file: Path) -> bool:
    """Atomically write back an OAuth credential file replaced via CLI `tmp + rename` or Windows copy.

    Called before re-linking or tearing down isolated Codex, Antigravity, and Pi directories.
    Returns `True` when `source_file` was updated with newer valid bytes under an exclusive OS
    lock (`source_file.parent / ".forersi-cred-sync.lock"`), leaving malformed, stale, symlinked,
    or identical files untouched.
    """
    if is_link_or_junction(isolated_file) or not isolated_file.is_file():
        return False
    with suppress(OSError):
        if isolated_file.resolve() == source_file.resolve():
            return False
    try:
        iso_stat = isolated_file.stat()
        new_bytes = isolated_file.read_bytes()
    except OSError:
        return False
    if not new_bytes.strip():
        return False
    if isolated_file.suffix == ".json" or "oauth-token" in isolated_file.name:
        try:
            parsed = json.loads(new_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return False
        if not isinstance(parsed, dict) or not parsed:
            return False

    source_parent = source_file.parent
    source_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = source_parent / _CRED_SYNC_LOCK_FILENAME
    with suppress(OSError), exclusive_file_lock(lock_path):
        if source_file.is_file() and not is_link_or_junction(source_file):
            try:
                src_stat = source_file.stat()
                src_bytes = source_file.read_bytes()
            except OSError:
                return False
            if new_bytes == src_bytes or iso_stat.st_mtime_ns <= src_stat.st_mtime_ns:
                return False
        write_private_bytes(source_file, new_bytes)
        return True
    return False


def _sync_isolated_credential_set(
    isolated_dir: Path,
    *,
    pointer_filename: str,
    credential_filenames: Sequence[str],
) -> None:
    """Sync each named credential file from `isolated_dir` back to the recorded source directory."""
    source_dir = _read_source_dir_pointer(isolated_dir / pointer_filename)
    if source_dir is None or source_dir == isolated_dir.resolve():
        return
    for cred_name in credential_filenames:
        _sync_isolated_credential_file_back(isolated_dir / cred_name, source_dir / cred_name)


def _collect_leaf_skill_dirs_following_symlinks(root: Path) -> list[Path]:
    """Walk `root` following directory symlinks with `(st_dev, st_ino)` cycle guards."""
    expanded_root = safe_expanduser(root)
    if expanded_root is None or not expanded_root.is_dir():
        return []
    found: list[Path] = []
    visited: set[tuple[int, int]] = set()

    def walk(current: Path) -> None:
        try:
            st = current.stat()
        except OSError:
            return
        dir_key = (st.st_dev, st.st_ino)
        if dir_key in visited:
            return
        visited.add(dir_key)
        if (current / SKILL_FILENAME).is_file():
            found.append(current)
            return
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if child.name.startswith(".") or child.name in SKIPPED_SKILL_WALK_DIRS:
                continue
            if child.is_dir():
                walk(child)

    walk(expanded_root)
    return found


def _collect_codex_extraneous_skill_files(
    mounted_skill_dirs: Sequence[Path],
    *,
    cwd: Path | None = None,
    host_home: Path | None = None,
) -> tuple[Path, ...]:
    """Collect extraneous `$HOME/.agents/skills` and repo `.agents/skills` `SKILL.md` files to disable in Codex."""
    allowed_dirs = normalize_skill_directories(mounted_skill_dirs)
    resolved_home = (
        host_home.expanduser().resolve()
        if host_home is not None
        else resolve_host_home().expanduser().resolve()
    )
    scan_roots: list[Path] = []
    home_agents_skills = resolved_home / ".agents" / "skills"
    if home_agents_skills.is_dir():
        scan_roots.append(home_agents_skills)
    if cwd is not None:
        resolved_cwd = cwd.expanduser().resolve()
        git_root = resolve_enclosing_git_root(resolved_cwd)
        for directory in (resolved_cwd, *resolved_cwd.parents):
            if not directory.is_relative_to(git_root):
                break
            candidate = directory / ".agents" / "skills"
            if candidate.is_dir():
                scan_roots.append(candidate)

    extraneous: list[Path] = []
    seen: set[Path] = set()
    for scan_root in dict.fromkeys(scan_roots):
        for leaf_dir in _collect_leaf_skill_dirs_following_symlinks(scan_root):
            try:
                resolved_leaf = leaf_dir.resolve()
            except OSError:
                continue
            if any(
                resolved_leaf == allowed or resolved_leaf.is_relative_to(allowed)
                for allowed in allowed_dirs
            ):
                continue
            for candidate_file in (leaf_dir / SKILL_FILENAME, resolved_leaf / SKILL_FILENAME):
                if candidate_file.is_file() and candidate_file not in seen:
                    seen.add(candidate_file)
                    extraneous.append(candidate_file)
    return tuple(extraneous)


def _format_toml_string(value: str) -> str:
    """Serialize `value` as a valid TOML 1.0 basic string (preserving UTF-8, escaping DEL)."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _format_toml_key(key: str) -> str:
    """Format a TOML table key using bare identifier syntax when valid, else a quoted basic string."""
    if _TOML_BARE_KEY_RE.fullmatch(key):
        return key
    return _format_toml_string(key)


def _format_toml_value(value: object) -> str:
    """Serialize a TOML scalar, array, or inline table value cleanly."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, str):
        return _format_toml_string(value)
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, list):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        items = ", ".join(
            f"{_format_toml_key(str(k))} = {_format_toml_value(v)}" for k, v in value.items()
        )
        return "{" + items + "}"
    return _format_toml_string(str(value))


def _dump_toml_document(data: Mapping[str, object]) -> str:
    """Serialize a parsed TOML document dictionary into valid TOML 1.0 text."""
    lines: list[str] = []

    def emit_table(
        mapping: Mapping[str, object],
        prefix: tuple[str, ...],
        *,
        emit_header: bool,
    ) -> None:
        scalar_items: list[tuple[str, object]] = []
        subtables: list[tuple[str, Mapping[str, object]]] = []
        array_tables: list[tuple[str, list[Mapping[str, object]]]] = []
        for raw_key, value in mapping.items():
            key = str(raw_key)
            if isinstance(value, Mapping):
                subtables.append((key, value))
            elif (
                isinstance(value, list)
                and value
                and all(isinstance(entry, Mapping) for entry in value)
            ):
                array_tables.append((key, value))
            else:
                scalar_items.append((key, value))

        if emit_header and prefix and (scalar_items or (not subtables and not array_tables)):
            header = ".".join(_format_toml_key(part) for part in prefix)
            if lines:
                lines.append("")
            lines.append(f"[{header}]")
        for key, value in scalar_items:
            lines.append(f"{_format_toml_key(key)} = {_format_toml_value(value)}")
        for key, table_val in subtables:
            emit_table(table_val, (*prefix, key), emit_header=True)
        for key, entries in array_tables:
            header = ".".join(_format_toml_key(part) for part in (*prefix, key))
            for entry in entries:
                if lines:
                    lines.append("")
                lines.append(f"[[{header}]]")
                emit_table(entry, (*prefix, key), emit_header=False)

    emit_table(data, (), emit_header=True)
    return "\n".join(lines).rstrip() + "\n"


def _sanitize_codex_config_mapping(parsed_source: Mapping[str, object]) -> dict[str, object]:
    """Project only whitelisted auth/endpoint/model keys from a host Codex `config.toml`."""
    sanitized: dict[str, object] = {}
    for key, value in parsed_source.items():
        if key not in _CODEX_CONFIG_ALLOW_KEYS:
            continue
        if key == "profiles" and isinstance(value, Mapping):
            clean_profiles: dict[str, object] = {}
            for profile_name, profile_cfg in value.items():
                if not isinstance(profile_cfg, Mapping):
                    continue
                filtered_profile = {
                    str(k): v for k, v in profile_cfg.items() if str(k) in _CODEX_PROFILE_ALLOW_KEYS
                }
                if filtered_profile:
                    clean_profiles[str(profile_name)] = filtered_profile
            if clean_profiles:
                sanitized["profiles"] = clean_profiles
            continue
        if key == "features" and isinstance(value, Mapping):
            filtered_features = {
                str(k): v for k, v in value.items() if str(k) not in _CODEX_DISABLED_FEATURES
            }
            if filtered_features:
                sanitized["features"] = filtered_features
            continue
        sanitized[key] = value
    return sanitized


def _sync_isolated_codex_config_toml(
    source_config: Path,
    dest_config: Path,
    *,
    disabled_skill_files: Sequence[Path],
) -> None:
    """Write a whitelist-sanitized `merged_home/config.toml` stripped of personal MCP/hooks/rules."""
    parsed_source: dict[str, object] = {}
    if source_config.is_file():
        base_text = source_config.read_text(encoding="utf-8-sig", errors="replace")
        if base_text.strip():
            with suppress(tomllib.TOMLDecodeError):
                parsed = tomllib.loads(base_text)
                if isinstance(parsed, dict):
                    parsed_source = parsed
    merged_doc = _sanitize_codex_config_mapping(parsed_source)
    if disabled_skill_files:
        merged_doc["skills"] = {
            "config": [
                {"path": str(skill_file), "enabled": False} for skill_file in disabled_skill_files
            ]
        }
    if not merged_doc:
        _remove_isolated_entry(dest_config)
        return
    rendered = _dump_toml_document(merged_doc)
    tomllib.loads(rendered)
    _write_private_text_if_changed(dest_config, rendered)


def _sync_isolated_json_settings(
    source_settings: Path,
    dest_settings: Path,
    *,
    allow_keys: frozenset[str],
) -> None:
    """Write a whitelist-filtered JSON settings projection (removing stale output when empty)."""
    sanitized: dict[str, object] = {}
    if source_settings.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed = json.loads(source_settings.read_text(encoding="utf-8-sig"))
            if isinstance(parsed, dict):
                sanitized = {
                    str(key): value for key, value in parsed.items() if str(key) in allow_keys
                }
    if not sanitized:
        _remove_isolated_entry(dest_settings)
        return
    formatted = json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n"
    _write_private_text_if_changed(dest_settings, formatted)


def _ensure_private_real_dir(path: Path) -> None:
    """Ensure `path` is a real `0700` directory, unlinking any stale symlink, junction, or file."""
    if is_link_or_junction(path):
        unlink_link_or_junction(path)
    elif path.exists() and not path.is_dir():
        path.unlink(missing_ok=True)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)


def _remove_isolated_entry(path: Path) -> None:
    """Remove a stale link/junction, directory tree, or regular file inside an isolated root."""
    if is_link_or_junction(path):
        unlink_link_or_junction(path)
        return
    with suppress(OSError):
        if path.is_dir():
            remove_directory_tree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def _project_allow_files(
    source_dir: Path,
    dest_dir: Path,
    allow_files: frozenset[str],
    *,
    label: str,
) -> tuple[list[str], list[str]]:
    """Project existing whitelisted files from `source_dir` into `dest_dir`, returning `(projected, copied)`."""
    projected: list[str] = []
    copied_names: list[str] = []
    for allow_file in sorted(allow_files):
        source_file = source_dir / allow_file
        if not (source_file.is_file() or source_file.is_symlink()):
            continue
        projected.append(allow_file)
        dest_file = dest_dir / allow_file
        try:
            copied = _project_isolated_entry(source_file, dest_file, allow_windows_copy=True)
        except OSError as error:
            logger.warning(
                "Failed to project {} {} -> {}: {}", label, source_file, dest_file, error
            )
            continue
        if copied:
            copied_names.append(allow_file)
    return projected, copied_names


def _write_private_text_if_changed(path: Path, text: str) -> None:
    """Unlink any symlink/junction at `path` and atomically write `text` only when bytes differ."""
    if is_link_or_junction(path):
        unlink_link_or_junction(path)
    if path.is_file() and path.read_text(encoding="utf-8", errors="replace") == text:
        return
    write_private_text(path, text)


def _write_source_dir_pointer(pointer_path: Path, source_dir: Path) -> None:
    """Persist the canonical `source_dir` path inside an isolated directory for auth & sync back."""
    with suppress(OSError):
        _write_private_text_if_changed(
            pointer_path,
            str(source_dir.expanduser().resolve()) + "\n",
        )


def _read_source_dir_pointer(pointer_path: Path) -> Path | None:
    """Read the canonical source directory from `pointer_path`, returning `None` if absent."""
    if not pointer_path.is_file() or is_link_or_junction(pointer_path):
        return None
    with suppress(OSError, UnicodeError):
        raw = pointer_path.read_text(encoding="utf-8", errors="replace").strip()
        if raw and (expanded := safe_expanduser(raw)) is not None:
            return expanded.resolve()
    return None


def _project_isolated_entry(
    source: Path,
    destination: Path,
    *,
    allow_windows_copy: bool = True,
) -> bool:
    """Link `source` into an isolated directory; return `True` when materialized as a file copy.

    When `allow_windows_copy=False` (used for non-dot entries of host `$HOME` on Windows),
    `WinError 1314` symlink failures skip copying instead of duplicating large personal files.
    """
    if source.is_dir():
        if not is_link_or_junction(destination) and destination.is_file():
            destination.unlink(missing_ok=True)
        link_directory(destination, source, replace_stale=True)
        return False
    if not (source.is_file() or source.is_symlink()):
        return False
    if os.name == "nt" and not allow_windows_copy:
        resolved_source = source.resolve()
        if destination.is_symlink():
            with suppress(OSError):
                if destination.resolve() == resolved_source:
                    return False
        elif is_link_or_junction(destination):
            unlink_link_or_junction(destination)
        elif destination.is_file():
            destination.unlink(missing_ok=True)
        try:
            destination.symlink_to(resolved_source)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                return False
            raise
        return False
    link_or_copy_shared_file(destination, source)
    return destination.is_file() and not is_link_or_junction(destination)


def _prune_isolated_dir_entries(
    directory: Path,
    *,
    expected_names: set[str],
    copied_manifest_names: Sequence[str],
) -> None:
    """Remove stale symlinks and manifest-tracked fallback copies from an isolated directory."""
    manifest_path = directory / _COPIED_MANIFEST_FILENAME
    prior_copied = set(read_unique_lines(manifest_path))
    with suppress(OSError), os.scandir(directory) as existing:
        for member in existing:
            if member.name in expected_names:
                continue
            member_path = Path(member.path)
            if is_link_or_junction(member_path):
                unlink_link_or_junction(member_path)
            elif member.name in prior_copied and member_path.is_file():
                with suppress(OSError):
                    member_path.unlink(missing_ok=True)
    if copied_manifest_names:
        _write_private_text_if_changed(
            manifest_path,
            "\n".join(sorted(set(copied_manifest_names))) + "\n",
        )
    else:
        manifest_path.unlink(missing_ok=True)


def _unlink_direct_links_and_manifest_copies(directory: Path) -> None:
    """Unlink direct symlinks/junctions and delete manifest-tracked file copies without descending."""
    if not directory.exists() and not is_link_or_junction(directory):
        return
    if is_link_or_junction(directory):
        unlink_link_or_junction(directory)
        return
    manifest_path = directory / _COPIED_MANIFEST_FILENAME
    copied_names = set(read_unique_lines(manifest_path))
    with suppress(OSError):
        for child in list(directory.iterdir()):
            if is_link_or_junction(child):
                unlink_link_or_junction(child)
            elif (
                child.name in copied_names or child.name == _COPIED_MANIFEST_FILENAME
            ) and child.is_file():
                child.unlink(missing_ok=True)
