# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner Agent CLI environment purification, host-config blocking flags, and home isolation.

Strictly separates the Agent CLI subprocess authentication environment from the host and target
task/evaluation environment:
  - `build_isolated_harness_env` returns a sanitized environment copy strictly for the Agent CLI
    subprocess—never mutating `os.environ` or stripping inference/API variables needed by target
    tasks or evaluation scripts.
  - `isolated_harness_cli_flags` provides symmetric host-config blocking flags (`claude`, `pi`).
  - `stage_merged_codex_home` and `stage_isolated_agy_home` build isolated session homes that block
    host personal rules, skills, plugins, and MCP servers while read-only reusing the user's native
    single-account login/keychain.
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

from forersi.sessions.location import resolve_enclosing_git_root
from forersi.utils.paths import (
    is_link_or_junction,
    link_directory,
    link_or_copy_shared_file,
    merge_and_link_shared_subdir,
    read_unique_lines,
    remove_directory_tree,
    unlink_link_or_junction,
    write_private_text,
)

__all__ = [
    "BASE_URL_OVERRIDE_ENV_VARS",
    "CLAUDE_SECRET_ENV_KEYS",
    "HARNESS_AMBIENT_API_KEYS",
    "PAYG_API_KEY_ENV_VARS",
    "PI_AMBIENT_KEY_ENV_VARS",
    "SKIPPED_SKILL_WALK_DIRS",
    "agy_isolated_homes_root",
    "agy_isolated_workflow_homes_root",
    "assign_unique_skill_slugs",
    "build_isolated_harness_env",
    "collect_leaf_skill_dirs",
    "isolated_harness_cli_flags",
    "isolated_harness_env_unsets",
    "remove_isolated_agy_home",
    "remove_isolated_agy_workflow_homes",
    "stage_isolated_agy_home",
    "stage_merged_codex_home",
]

_PI_PROVIDER_PREFIXES: tuple[str, ...] = (
    "OPENAI",
    "ANTHROPIC",
    "GEMINI",
    "GOOGLE",
    "OPENROUTER",
    "XAI",
    "MISTRAL",
    "GROQ",
    "DEEPSEEK",
    "MOONSHOT",
)
PI_AMBIENT_KEY_ENV_VARS: tuple[str, ...] = tuple(
    f"{name}_API_KEY" for name in _PI_PROVIDER_PREFIXES
)
_CLAUDE_OAUTH_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_OAUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
)
_CLAUDE_CLOUD_PROVIDER_ENV_VARS: tuple[str, ...] = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)
CLAUDE_SECRET_ENV_KEYS: frozenset[str] = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        *_CLAUDE_OAUTH_ENV_VARS,
    }
)
HARNESS_AMBIENT_API_KEYS: dict[str, tuple[str, ...]] = {
    "antigravity": ("GEMINI_API_KEY", "GEMINI_API_KEYS"),
    "codex": ("OPENAI_API_KEY", "OPENAI_API_KEYS"),
    "claude": (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        *_CLAUDE_OAUTH_ENV_VARS,
        "ANTHROPIC_API_KEYS",
    ),
    "pi": (*PI_AMBIENT_KEY_ENV_VARS, "PI_API_KEYS"),
}
PAYG_API_KEY_ENV_VARS: tuple[str, ...] = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_API_KEYS",
    "OPENAI_API_KEY",
    "OPENAI_API_KEYS",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_API_KEYS",
    "ANTHROPIC_AUTH_TOKEN",
    "AGY_ADC_AUTH",
    "OPENROUTER_API_KEY",
    "XAI_API_KEY",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "DEEPSEEK_API_KEY",
    "MOONSHOT_API_KEY",
    "PI_API_KEYS",
)
BASE_URL_OVERRIDE_ENV_VARS: tuple[str, ...] = (
    "GOOGLE_GEMINI_BASE_URL",
    "GEMINI_API_BASE_URL",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "ANTHROPIC_BASE_URL",
    "OPENROUTER_BASE_URL",
    "XAI_BASE_URL",
    "MISTRAL_BASE_URL",
    "GROQ_BASE_URL",
    "DEEPSEEK_BASE_URL",
    "MOONSHOT_BASE_URL",
)

_HARNESS_OWN_API_KEY_VARS: dict[str, frozenset[str]] = {
    "antigravity": frozenset({"GEMINI_API_KEY", "GEMINI_API_KEYS", "AGY_ADC_AUTH"}),
    "codex": frozenset({"OPENAI_API_KEY", "OPENAI_API_KEYS"}),
    "claude": frozenset(
        {
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_API_KEYS",
            "ANTHROPIC_AUTH_TOKEN",
            *_CLAUDE_OAUTH_ENV_VARS,
        }
    ),
    "pi": frozenset({*PI_AMBIENT_KEY_ENV_VARS, "PI_API_KEYS"}),
}
_HARNESS_OWN_BASE_URL_VARS: dict[str, frozenset[str]] = {
    "antigravity": frozenset({"GEMINI_API_BASE_URL", "GOOGLE_GEMINI_BASE_URL"}),
    "codex": frozenset({"OPENAI_BASE_URL", "OPENAI_API_BASE"}),
    "claude": frozenset({"ANTHROPIC_BASE_URL"}),
    "pi": frozenset(BASE_URL_OVERRIDE_ENV_VARS),
}
_VALID_ENV_MODES: frozenset[str] = frozenset({"oauth", "default", "quota_probe", "api_key"})
_PROXY_ENV_VARS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_LOOPBACK_NO_PROXY_ENTRIES: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")
_PLURAL_TO_SINGULAR_KEY_ENV: dict[str, str] = {
    "GEMINI_API_KEYS": "GEMINI_API_KEY",
    "OPENAI_API_KEYS": "OPENAI_API_KEY",
    "ANTHROPIC_API_KEYS": "ANTHROPIC_API_KEY",
}
_DEFAULT_API_KEY_ENV_BY_HARNESS: dict[str, str] = {
    "antigravity": "GEMINI_API_KEY",
    "codex": "OPENAI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
}
_BASE_URL_ENV_BY_KEY_ENV: dict[str, str] = {
    "GOOGLE_API_KEY": "GOOGLE_GEMINI_BASE_URL",
    "GEMINI_API_KEY": "GEMINI_API_BASE_URL",
    "OPENAI_API_KEY": "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY": "ANTHROPIC_BASE_URL",
    "OPENROUTER_API_KEY": "OPENROUTER_BASE_URL",
    "XAI_API_KEY": "XAI_BASE_URL",
    "MISTRAL_API_KEY": "MISTRAL_BASE_URL",
    "GROQ_API_KEY": "GROQ_BASE_URL",
    "DEEPSEEK_API_KEY": "DEEPSEEK_BASE_URL",
    "MOONSHOT_API_KEY": "MOONSHOT_BASE_URL",
}
_DEFAULT_BASE_URL_ENV_BY_HARNESS: dict[str, str] = {
    "antigravity": "GEMINI_API_BASE_URL",
    "codex": "OPENAI_BASE_URL",
    "claude": "ANTHROPIC_BASE_URL",
}
_HARNESS_CLI_ISOLATION_FLAGS: dict[str, tuple[str, ...]] = {
    "claude": ("--strict-mcp-config", "--setting-sources", ""),
    "pi": (
        "--no-context-files",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-extensions",
    ),
    "codex": (),
    "antigravity": (),
}

_SKILL_FILENAME = "SKILL.md"
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_BARE_TOML_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")
SKIPPED_SKILL_WALK_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "build",
        "dist",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".claude-plugin",
        "shards",
    }
)
_CODEX_BASE_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "skills",
        "sessions",
        "archived_sessions",
        ".forersi-mirrored",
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
_CODEX_HOST_CONFIG_BLOCKED_NAMES: frozenset[str] = frozenset(
    {
        "AGENTS.md",
        "AGENTS.override.md",
        "hooks.json",
        "rules",
        "plugins",
        "packages",
        "memories",
        "memories_v2",
    }
)
_AGY_COPIED_MANIFEST_FILENAME = ".forersi-copied-files"
_AGY_ISOLATED_HOME_SKIP_DOT_NAMES: frozenset[str] = frozenset(
    {
        ".agents",
        ".gemini",
        ".codex",
        ".claude",
        ".pi",
        _AGY_COPIED_MANIFEST_FILENAME,
    }
)
_AGY_ISOLATED_GEMINI_SKIP_NAMES: frozenset[str] = frozenset(
    {
        "config",
        "antigravity-cli",
        "GEMINI.md",
        "mcp_config.json",
        "mcp.json",
        _AGY_COPIED_MANIFEST_FILENAME,
    }
)
_AGY_ISOLATED_CONFIG_SKIP_NAMES: frozenset[str] = frozenset(
    {
        "skills",
        "skills.json",
        "plugins",
        "plugins.json",
        "rules",
        "rules.json",
        "mcp_config.json",
        "mcp.json",
        "mcp_servers.json",
    }
)


def _normalize_harness(harness: str) -> str:
    """Normalize a harness name (`'agy'` -> `'antigravity'`) without reverse runtime imports."""
    lowered = harness.strip().lower()
    return "antigravity" if lowered == "agy" else lowered


# -------------------------------------------------------------------------
# Public Agent CLI environment purification and symmetric CLI flags
# -------------------------------------------------------------------------


def _ensure_loopback_no_proxy(env: dict[str, str]) -> None:
    """Ensure loopback hosts bypass configured HTTP(S)/ALL proxies in both `NO_PROXY` and `no_proxy`."""
    if not any((env.get(var) or "").strip() for var in _PROXY_ENV_VARS):
        return
    merged: list[str] = []
    seen_lower: set[str] = set()
    for key in ("NO_PROXY", "no_proxy"):
        raw = env.get(key) or ""
        for token in raw.split(","):
            cleaned = token.strip()
            if cleaned and cleaned.lower() not in seen_lower:
                seen_lower.add(cleaned.lower())
                merged.append(cleaned)
    for host in _LOOPBACK_NO_PROXY_ENTRIES:
        if host.lower() not in seen_lower:
            seen_lower.add(host.lower())
            merged.append(host)
    value = ",".join(merged)
    env["NO_PROXY"] = value
    env["no_proxy"] = value


def build_isolated_harness_env(
    harness: str,
    *,
    mode: str,
    base_env: Mapping[str, str] | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    base_url: str | None = None,
) -> dict[str, str]:
    """Return a purified environment dictionary strictly for an Agent CLI subprocess.

    Never mutates `os.environ` or target task/evaluation subprocess environments.

    Purification rules:
        mode in {"oauth", "quota_probe"}
            --> strip ALL `PAYG_API_KEY_ENV_VARS` & `BASE_URL_OVERRIDE_ENV_VARS`
                (+ `ANTIGRAVITY_*` / `FORERSI_AGY_*` IDE hooks on `antigravity` `quota_probe`)
        mode == "default"
            --> strip ONLY foreign providers' PAYG keys & `*_BASE_URL` overrides (plus
                `GOOGLE_API_KEY` on `antigravity`), preserving this harness's own ambient key
                and custom gateway `*_BASE_URL`
        mode == "api_key"
            --> strip ALL `PAYG_API_KEY_ENV_VARS`, foreign `BASE_URL_OVERRIDE_ENV_VARS`,
                and Claude OAuth env tokens on `claude`
            --> bind explicit `(api_key_env, api_key)` (supporting singular & plural names)
                plus explicit `base_url` (preserving matching ambient `*_BASE_URL` when `base_url is None`)
    """
    normalized = _normalize_harness(harness)
    clean_mode = mode.strip().lower()
    if clean_mode not in _VALID_ENV_MODES:
        raise ValueError(
            f"Unsupported isolated harness env mode {mode!r}; expected one of {sorted(_VALID_ENV_MODES)}."
        )

    source_env = os.environ if base_env is None else base_env
    env = dict(source_env)
    for var in isolated_harness_env_unsets(
        normalized,
        mode=clean_mode,
        include_oauth_tokens=(clean_mode == "api_key"),
    ):
        env.pop(var, None)

    if clean_mode == "quota_probe" and normalized == "antigravity":
        for key in tuple(env):
            if key.startswith(("ANTIGRAVITY_", "FORERSI_AGY_")):
                env.pop(key, None)

    _ensure_loopback_no_proxy(env)

    if clean_mode != "api_key":
        return env

    raw_key_env = (api_key_env or "").strip()
    target_key_env = (
        _PLURAL_TO_SINGULAR_KEY_ENV.get(raw_key_env, raw_key_env)
        if raw_key_env
        else _DEFAULT_API_KEY_ENV_BY_HARNESS.get(normalized, "")
    )
    resolved_key = (api_key or "").strip()
    if not resolved_key and raw_key_env:
        ambient_raw = source_env.get(raw_key_env, "").strip()
        if ambient_raw:
            tokens = [part.strip() for part in re.split(r"[\s,;]+", ambient_raw) if part.strip()]
            resolved_key = tokens[0] if tokens else ""

    if resolved_key:
        if not target_key_env:
            raise ValueError(
                f"Explicit api_key_env is required when binding an API key for harness {normalized!r}."
            )
        env[target_key_env] = resolved_key

    target_base_url_env = (
        _BASE_URL_ENV_BY_KEY_ENV.get(target_key_env)
        or (
            f"{target_key_env.removesuffix('_API_KEY')}_BASE_URL"
            if target_key_env.endswith("_API_KEY")
            else ""
        )
        or _DEFAULT_BASE_URL_ENV_BY_HARNESS.get(normalized, "")
    )
    if base_url is not None:
        for var in BASE_URL_OVERRIDE_ENV_VARS:
            env.pop(var, None)
        if (clean_base_url := base_url.strip()) and target_base_url_env:
            env[target_base_url_env] = clean_base_url

    return env


def isolated_harness_env_unsets(
    harness: str,
    *,
    mode: str = "oauth",
    include_oauth_tokens: bool = False,
) -> dict[str, str | None]:
    """Return a `{var: None}` unset map aligned with `build_isolated_harness_env(mode=...)`.

    - `oauth` / `quota_probe`: unset ALL `PAYG_API_KEY_ENV_VARS` & `BASE_URL_OVERRIDE_ENV_VARS`
      (plus Claude Bedrock/Vertex/Foundry cloud flags on `claude`).
    - `api_key`: unset ALL `PAYG_API_KEY_ENV_VARS`, foreign `BASE_URL_OVERRIDE_ENV_VARS`
      (and ALL ambient `BASE_URL_OVERRIDE_ENV_VARS` on `pi`), plus Claude cloud flags on `claude`.
    - `default`: unset only foreign `PAYG_API_KEY_ENV_VARS` & foreign `BASE_URL_OVERRIDE_ENV_VARS`
      so single ambient API keys and custom gateways stay functional on the `default` profile.
    """
    normalized = _normalize_harness(harness)
    clean_mode = mode.strip().lower()
    if clean_mode not in _VALID_ENV_MODES:
        raise ValueError(
            f"Unsupported isolated harness env mode {mode!r}; expected one of {sorted(_VALID_ENV_MODES)}."
        )
    own_keys = _HARNESS_OWN_API_KEY_VARS.get(normalized, frozenset())
    own_urls = _HARNESS_OWN_BASE_URL_VARS.get(normalized, frozenset())
    if clean_mode == "default":
        vars_to_unset = [
            *(v for v in PAYG_API_KEY_ENV_VARS if v not in own_keys),
            *(v for v in BASE_URL_OVERRIDE_ENV_VARS if v not in own_urls),
        ]
    elif clean_mode == "api_key":
        vars_to_unset = [
            *PAYG_API_KEY_ENV_VARS,
            *(
                BASE_URL_OVERRIDE_ENV_VARS
                if normalized == "pi"
                else (v for v in BASE_URL_OVERRIDE_ENV_VARS if v not in own_urls)
            ),
        ]
    else:
        vars_to_unset = [*PAYG_API_KEY_ENV_VARS, *BASE_URL_OVERRIDE_ENV_VARS]
    if normalized == "claude" and clean_mode != "default":
        vars_to_unset.extend(_CLAUDE_CLOUD_PROVIDER_ENV_VARS)
    if include_oauth_tokens and normalized == "claude":
        vars_to_unset.extend(_CLAUDE_OAUTH_ENV_VARS)
    return dict.fromkeys(vars_to_unset)


def isolated_harness_cli_flags(harness: str) -> tuple[str, ...]:
    """Return symmetric host-config blocking CLI flags for `harness`."""
    return _HARNESS_CLI_ISOLATION_FLAGS.get(_normalize_harness(harness), ())


# -------------------------------------------------------------------------
# Shared leaf-skill directory discovery and deterministic slugging
# -------------------------------------------------------------------------


def assign_unique_skill_slugs(directories: Sequence[Path]) -> list[str]:
    """Assign collision-free filesystem slugs across `directories`, using parent names on conflict."""
    base_slugs = [
        _SAFE_SLUG_RE.sub("-", directory.name.strip()).strip("-.") or "skill"
        for directory in directories
    ]
    counts: dict[str, int] = {}
    for slug in base_slugs:
        counts[slug] = counts.get(slug, 0) + 1

    assigned: list[str] = []
    occupied: set[str] = set()
    for directory, slug in zip(directories, base_slugs, strict=True):
        candidate = slug
        if counts[slug] > 1 and directory.parent.name:
            parent_slug = _SAFE_SLUG_RE.sub("-", directory.parent.name.strip()).strip("-.")
            if parent_slug and parent_slug not in {"skills", "local"}:
                candidate = f"{parent_slug}-{slug}"
        unique = candidate
        counter = 2
        while unique in occupied:
            unique = f"{candidate}-{counter}"
            counter += 1
        occupied.add(unique)
        assigned.append(unique)
    return assigned


def collect_leaf_skill_dirs(
    root: Path,
    *,
    follow_symlinks: bool = False,
) -> list[Path]:
    """Walk `root` in deterministic order and return leaf directories containing `SKILL.md`."""
    expanded_root = root.expanduser()
    if not expanded_root.is_dir():
        return []
    start = expanded_root if follow_symlinks else expanded_root.resolve()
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
        if (current / _SKILL_FILENAME).is_file():
            found.append(current if follow_symlinks else current.resolve())
            return
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if (
                child.name.startswith(".")
                or child.name in SKIPPED_SKILL_WALK_DIRS
                or (not follow_symlinks and child.is_symlink())
            ):
                continue
            if child.is_dir():
                walk(child)

    walk(start)
    return found


# -------------------------------------------------------------------------
# Codex and Antigravity isolated home staging and cleanup
# -------------------------------------------------------------------------


def stage_merged_codex_home(
    real_codex_home: Path,
    temp_root: Path,
    skill_directories: Sequence[Path],
    *,
    isolate_skills: bool = True,
    cwd: Path | None = None,
    host_home: Path | None = None,
) -> Path:
    """Create or refresh a `<3ms` isolated `CODEX_HOME` binding auth/sessions with exact mounted skills.

    When `isolate_skills=True`:
      - Blocks host personal `AGENTS.md`, `AGENTS.override.md`, `rules/`, `plugins/`, `packages/`,
        and `memories/` while read-only linking `auth.json`, `models_cache.json`, and
        `herdr-agent-state.sh`.
      - Writes a private copy of `config.toml` inside `merged_home` stripping host `[mcp_servers]`
        and disabling extraneous `$HOME/.agents/skills` or workspace `.agents/skills` entries via
        `[[skills.config]]` without ever mutating the user's real `~/.codex/config.toml`.
    """
    resolved_dirs = tuple(
        dict.fromkeys(
            Path(d).expanduser().resolve()
            for d in skill_directories
            if (Path(d).expanduser() / _SKILL_FILENAME).is_file()
        )
    )
    merged_home = (temp_root / "codex_home").resolve()
    merged_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    source_home = real_codex_home.expanduser().resolve()
    manifest_path = merged_home / ".forersi-mirrored"
    disabled_skill_files = (
        _collect_codex_extraneous_skill_files(
            resolved_dirs,
            cwd=cwd,
            host_home=host_home,
        )
        if isolate_skills
        else ()
    )
    reserved_names = (
        _CODEX_BASE_RESERVED_NAMES | _CODEX_HOST_CONFIG_BLOCKED_NAMES
        if isolate_skills
        else _CODEX_BASE_RESERVED_NAMES
    )
    source_entries: dict[str, Path] = {}
    if source_home.is_dir():
        with suppress(OSError):
            for entry in source_home.iterdir():
                if (
                    entry.name in reserved_names
                    or entry.name.startswith(("..", ".sqlite", ".codex-global-state"))
                    or entry.name.endswith((".lock", ".sqlite", ".sqlite-wal", ".sqlite-shm"))
                ):
                    continue
                source_entries[entry.name] = entry

    prior_mirrored = set(read_unique_lines(manifest_path)) | {
        "auth.json",
        "config.toml",
        "AGENTS.md",
        "AGENTS.override.md",
        "hooks.json",
        "herdr-agent-state.sh",
    }
    with os.scandir(merged_home) as entries:
        for member in entries:
            if member.name in _CODEX_BASE_RESERVED_NAMES or member.name in source_entries:
                continue
            if member.name == "config.toml" and (isolate_skills or disabled_skill_files):
                continue
            member_path = Path(member.path)
            if is_link_or_junction(member_path):
                unlink_link_or_junction(member_path)
            elif member.name in prior_mirrored or member.name in _CODEX_HOST_CONFIG_BLOCKED_NAMES:
                with suppress(OSError):
                    if member_path.is_dir():
                        remove_directory_tree(member_path, ignore_errors=True)
                    else:
                        member_path.unlink(missing_ok=True)

    if source_home.is_dir():
        for shared_session_subdir in ("sessions", "archived_sessions"):
            source_sessions = source_home / shared_session_subdir
            with suppress(OSError):
                source_sessions.mkdir(mode=0o700, parents=True, exist_ok=True)
                merge_and_link_shared_subdir(
                    merged_home / shared_session_subdir,
                    source_sessions.resolve(),
                )

    for entry_name, entry in source_entries.items():
        if entry_name == "config.toml":
            continue
        with suppress(OSError):
            _link_or_copy_isolated_entry(entry, merged_home / entry_name)

    _sync_isolated_codex_config_toml(
        source_home / "config.toml",
        merged_home / "config.toml",
        disabled_skill_files=disabled_skill_files,
        strip_host_mcp_servers=isolate_skills,
    )
    with suppress(OSError):
        if source_entries:
            expected_manifest = "\n".join(sorted(source_entries)) + "\n"
            if (
                not manifest_path.is_file()
                or manifest_path.is_symlink()
                or manifest_path.read_text(encoding="utf-8", errors="replace") != expected_manifest
            ):
                write_private_text(manifest_path, expected_manifest)
        else:
            manifest_path.unlink(missing_ok=True)

    desired_skills: dict[str, Path] = {}
    if not isolate_skills:
        source_skills = source_home / "skills"
        if source_skills.is_dir():
            with suppress(OSError):
                for entry in sorted(source_skills.iterdir(), key=lambda p: p.name):
                    desired_skills[entry.name] = entry
    _project_isolated_skills_subdir(
        merged_home / "skills",
        resolved_dirs,
        extra_entries=desired_skills,
    )
    return merged_home


def agy_isolated_homes_root(*, home: Path | None = None) -> Path:
    """Return `<state_root>/account_profiles/antigravity/isolated_homes` outside project trees."""
    from forersi.agent_runtimes.account_profiles.profile_store import harness_profiles_root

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
    *,
    cli_dir: Path | None = None,
    wrapper_home: Path | None = None,
    isolate_host_config: bool = True,
    signed_out: bool = False,
) -> Path:
    """Create or refresh a `<2ms` Antigravity `$HOME` wrapper sharing dotfiles while binding `cli_dir`.

    When `isolate_host_config=True` (workflow seats & ephemeral turns), blocks host `.agents/`,
    `.gemini/GEMINI.md`, `.gemini/mcp_config.json`, and `.gemini/config/{skills,plugins,rules,mcp*}`.
    When `isolate_host_config=False` (isolated profile wrapper homes owned by `provisioning.py`),
    mirrors non-auth `.gemini/*` entries while isolating `antigravity-cli` onto `cli_dir`.
    """
    isolated_home = (
        wrapper_home.expanduser().resolve()
        if wrapper_home is not None
        else (temp_root / "agy_home").resolve()
    )
    isolated_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_source = source_home.expanduser().resolve()
    home_skip = (
        _AGY_ISOLATED_HOME_SKIP_DOT_NAMES
        if isolate_host_config
        else frozenset({".gemini", _AGY_COPIED_MANIFEST_FILENAME})
    )
    if not signed_out and not isolate_host_config and resolved_source.is_dir():
        for base_dot in (".config", ".local", ".cache"):
            with suppress(OSError):
                (resolved_source / base_dot).mkdir(mode=0o700, parents=True, exist_ok=True)
    _mirror_isolated_agy_dir(
        None if (signed_out or resolved_source == isolated_home) else resolved_source,
        isolated_home,
        skip_names=home_skip,
        reserved_expected={".agents", ".gemini"} if isolate_host_config else {".gemini"},
        avoid_target=isolated_home,
        copy_only_dotfiles_on_windows=isolate_host_config,
    )

    if isolate_host_config:
        _ensure_private_real_dir(isolated_home / ".agents")
    isolated_gemini = _ensure_private_real_dir(isolated_home / ".gemini")

    source_gemini = resolved_source / ".gemini"
    target_cli_dir = (cli_dir or (source_gemini / "antigravity-cli")).expanduser()
    target_cli_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    link_directory(
        isolated_gemini / "antigravity-cli", target_cli_dir.resolve(), replace_stale=True
    )
    gemini_skip = (
        _AGY_ISOLATED_GEMINI_SKIP_NAMES
        if isolate_host_config
        else frozenset(
            {
                "antigravity-cli",
                "antigravity",
                "antigravity-unified-session",
                _AGY_COPIED_MANIFEST_FILENAME,
            }
        )
    )
    _mirror_isolated_agy_dir(
        None if signed_out else source_gemini,
        isolated_gemini,
        skip_names=gemini_skip,
        reserved_expected=(
            {"config", "antigravity-cli"} if isolate_host_config else {"antigravity-cli"}
        ),
        skip_substrings=() if isolate_host_config else ("oauth-token",),
    )

    if isolate_host_config:
        isolated_config = _ensure_private_real_dir(isolated_gemini / "config")
        _mirror_isolated_agy_dir(
            None if signed_out else (source_gemini / "config"),
            isolated_config,
            skip_names=_AGY_ISOLATED_CONFIG_SKIP_NAMES | {_AGY_COPIED_MANIFEST_FILENAME},
            reserved_expected=set(),
        )
    return isolated_home


def _ensure_private_real_dir(directory: Path) -> Path:
    """Replace any symlink/junction/file at `directory` with a private `0o700` directory."""
    if is_link_or_junction(directory):
        unlink_link_or_junction(directory)
    elif directory.is_file():
        directory.unlink(missing_ok=True)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


def _mirror_isolated_agy_dir(
    source_dir: Path | None,
    dest_dir: Path,
    *,
    skip_names: frozenset[str],
    reserved_expected: set[str],
    avoid_target: Path | None = None,
    copy_only_dotfiles_on_windows: bool = False,
    skip_substrings: tuple[str, ...] = (),
) -> None:
    """Mirror non-skipped entries from `source_dir` into `dest_dir` and prune stale links/copies."""
    expected: set[str] = {*reserved_expected, _AGY_COPIED_MANIFEST_FILENAME}
    copied_names: list[str] = []
    if source_dir is not None and source_dir.is_dir():
        try:
            entries = sorted(source_dir.iterdir(), key=lambda p: p.name)
        except OSError as error:
            logger.warning("Failed to list {} for isolated agy home: {}", source_dir, error)
            entries = []
        for entry in entries:
            if entry.name in skip_names or any(tok in entry.name for tok in skip_substrings):
                continue
            if avoid_target is not None:
                with suppress(OSError):
                    if entry.resolve() == avoid_target:
                        continue
            expected.add(entry.name)
            dest = dest_dir / entry.name
            try:
                copied = _link_or_copy_agy_home_entry(
                    entry,
                    dest,
                    allow_windows_copy=(
                        entry.name.startswith(".") if copy_only_dotfiles_on_windows else True
                    ),
                )
            except OSError as error:
                logger.warning("Failed to link agy entry {} -> {}: {}", entry, dest, error)
                continue
            if copied:
                copied_names.append(entry.name)
    _prune_isolated_dir_entries(
        dest_dir,
        expected_names=expected,
        copied_manifest_names=copied_names,
    )


def remove_isolated_agy_home(isolated_home: Path) -> None:
    """Safely tear down `isolated_home` by unlinking direct symlinks/junctions before removing dirs."""
    if not isolated_home.exists() and not is_link_or_junction(isolated_home):
        return
    gem_dir = isolated_home / ".gemini"
    cfg_dir = gem_dir / "config"
    agents_dir = isolated_home / ".agents"
    for subdir in (cfg_dir, gem_dir, agents_dir, isolated_home):
        _unlink_direct_links_and_manifest_copies(subdir)
    for subdir in (cfg_dir, gem_dir, agents_dir, isolated_home):
        if subdir.is_dir() and not is_link_or_junction(subdir):
            with suppress(OSError):
                subdir.rmdir()


def remove_isolated_agy_workflow_homes(
    workflow_directory: Path,
    *,
    home: Path | None = None,
) -> None:
    """Delete all member isolated Antigravity home wrappers owned by `workflow_directory`."""
    wf_root = agy_isolated_workflow_homes_root(workflow_directory, home=home)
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


# -------------------------------------------------------------------------
# Internal skill projection, Codex TOML sanitization, and link helpers
# -------------------------------------------------------------------------


def _project_isolated_skills_subdir(
    merged_skills: Path,
    skill_directories: Sequence[Path],
    *,
    extra_entries: Mapping[str, Path] | None = None,
) -> None:
    """Populate `merged_skills` strictly with `extra_entries` + `skill_directories` and prune stale ones."""
    if is_link_or_junction(merged_skills):
        unlink_link_or_junction(merged_skills)
    elif merged_skills.is_file():
        merged_skills.unlink(missing_ok=True)
    merged_skills.mkdir(mode=0o700, parents=True, exist_ok=True)

    desired: dict[str, Path] = dict(extra_entries or {})
    if skill_directories:
        for skill_dir, slug in zip(
            skill_directories, assign_unique_skill_slugs(skill_directories), strict=True
        ):
            desired[slug] = skill_dir

    for slug, skill_source in desired.items():
        dest = merged_skills / slug
        with suppress(OSError):
            if skill_source.is_dir() and not is_link_or_junction(dest) and dest.is_dir():
                remove_directory_tree(dest, ignore_errors=True)
            _link_or_copy_isolated_entry(skill_source, dest)

    with suppress(OSError), os.scandir(merged_skills) as existing_skills:
        for member in existing_skills:
            if member.name in desired:
                continue
            member_path = Path(member.path)
            if is_link_or_junction(member_path):
                unlink_link_or_junction(member_path)
            elif member_path.is_dir():
                remove_directory_tree(member_path, ignore_errors=True)
            else:
                member_path.unlink(missing_ok=True)


def _collect_codex_extraneous_skill_files(
    mounted_skill_dirs: Sequence[Path],
    *,
    cwd: Path | None = None,
    host_home: Path | None = None,
) -> tuple[Path, ...]:
    """Collect extraneous `$HOME/.agents/skills` and repo `.agents/skills` `SKILL.md` files to disable in Codex."""
    allowed_dirs = tuple(Path(d).expanduser().resolve() for d in mounted_skill_dirs)
    scan_roots: list[Path] = []
    if host_home is not None:
        resolved_home = host_home.expanduser().resolve()
    else:
        from forersi.agent_runtimes.account_profiles.profile_store import resolve_host_home

        resolved_home = resolve_host_home().expanduser().resolve()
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
        for leaf_dir in collect_leaf_skill_dirs(scan_root, follow_symlinks=True):
            try:
                resolved_leaf = leaf_dir.resolve()
            except OSError:
                continue
            if any(
                resolved_leaf == allowed or resolved_leaf.is_relative_to(allowed)
                for allowed in allowed_dirs
            ):
                continue
            for candidate_file in (leaf_dir / _SKILL_FILENAME, resolved_leaf / _SKILL_FILENAME):
                if candidate_file.is_file() and candidate_file not in seen:
                    seen.add(candidate_file)
                    extraneous.append(candidate_file)
    return tuple(extraneous)


def _format_toml_value(value: object) -> str:
    """Serialize a TOML 1.0 scalar, inline array, or inline table."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return (
            "nan"
            if math.isnan(value)
            else ("inf" if value > 0 else "-inf")
            if math.isinf(value)
            else repr(value)
        )
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, list):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    if isinstance(value, Mapping):
        items = ", ".join(
            f"{_format_toml_key(str(k))} = {_format_toml_value(v)}" for k, v in value.items()
        )
        return "{" + items + "}"
    return json.dumps(str(value), ensure_ascii=False).replace("\x7f", "\\u007f")


def _format_toml_key(key: str) -> str:
    """Format a TOML key bare when identifier-safe, else as a JSON-escaped basic string."""
    if _BARE_TOML_KEY_RE.fullmatch(key):
        return key
    return json.dumps(key, ensure_ascii=False).replace("\x7f", "\\u007f")


def _dump_toml_document(data: Mapping[str, object]) -> str:
    """Render a parsed TOML mapping back to valid TOML 1.0 text."""
    lines: list[str] = []

    def emit(mapping: Mapping[str, object], prefix: tuple[str, ...], *, write_header: bool) -> None:
        scalars: list[tuple[str, object]] = []
        subtables: list[tuple[str, Mapping[str, object]]] = []
        array_tables: list[tuple[str, list[Mapping[str, object]]]] = []
        for raw_key, value in mapping.items():
            key = str(raw_key)
            if isinstance(value, Mapping):
                subtables.append((key, value))
            elif isinstance(value, list) and value and all(isinstance(x, Mapping) for x in value):
                array_tables.append((key, value))
            else:
                scalars.append((key, value))
        if write_header and prefix and (scalars or (not subtables and not array_tables)):
            if lines:
                lines.append("")
            lines.append("[" + ".".join(_format_toml_key(p) for p in prefix) + "]")
        for key, value in scalars:
            lines.append(f"{_format_toml_key(key)} = {_format_toml_value(value)}")
        for key, subtable in subtables:
            emit(subtable, (*prefix, key), write_header=True)
        for key, entries in array_tables:
            header = ".".join(_format_toml_key(p) for p in (*prefix, key))
            for entry in entries:
                if lines:
                    lines.append("")
                lines.append(f"[[{header}]]")
                emit(entry, (*prefix, key), write_header=False)

    emit(data, (), write_header=False)
    return "\n".join(lines).rstrip() + "\n" if lines else ""


def _sanitize_isolated_codex_toml(
    base_text: str,
    *,
    disabled_skill_files: Sequence[Path],
    strip_host_mcp_servers: bool,
) -> str:
    """Strip host `[mcp_servers]` and merge `disabled_skill_files` into Codex `config.toml`."""
    parsed: dict[str, object] = tomllib.loads(base_text) if base_text.strip() else {}
    disabled_strs = [str(skill_file) for skill_file in disabled_skill_files]
    disabled_set = set(disabled_strs)
    if strip_host_mcp_servers:
        parsed.pop("mcp_servers", None)
    if disabled_strs:
        raw_skills = parsed.get("skills")
        skills_section: dict[str, object] = dict(raw_skills) if isinstance(raw_skills, dict) else {}
        raw_cfg = skills_section.get("config")
        new_cfg: list[dict[str, object]] = []
        seen_paths: set[str] = set()
        if isinstance(raw_cfg, list):
            for item in raw_cfg:
                if not isinstance(item, dict):
                    continue
                updated = dict(item)
                item_path = str(updated.get("path") or "")
                if item_path in disabled_set:
                    updated["enabled"] = False
                    seen_paths.add(item_path)
                new_cfg.append(updated)
        for path_str in disabled_strs:
            if path_str not in seen_paths:
                new_cfg.append({"path": path_str, "enabled": False})
        skills_section["config"] = new_cfg
        parsed["skills"] = skills_section
    rendered = _dump_toml_document(parsed)
    if rendered:
        tomllib.loads(rendered)
    return rendered


def _sync_isolated_codex_config_toml(
    source_config: Path,
    dest_config: Path,
    *,
    disabled_skill_files: Sequence[Path],
    strip_host_mcp_servers: bool,
) -> None:
    """Own `merged_home/config.toml` exclusively without mutating the user's real `~/.codex/config.toml`."""
    source_exists = source_config.is_file() or source_config.is_symlink()
    if not disabled_skill_files and not strip_host_mcp_servers:
        if source_exists:
            _link_or_copy_isolated_entry(source_config, dest_config)
        elif is_link_or_junction(dest_config):
            unlink_link_or_junction(dest_config)
        else:
            dest_config.unlink(missing_ok=True)
        return

    base_text = (
        source_config.read_text(encoding="utf-8-sig", errors="replace")
        if source_config.is_file()
        else ""
    )
    if not base_text.strip() and not disabled_skill_files:
        if is_link_or_junction(dest_config):
            unlink_link_or_junction(dest_config)
        else:
            dest_config.unlink(missing_ok=True)
        return

    needs_rewrite = bool(disabled_skill_files)
    if not needs_rewrite and strip_host_mcp_servers and base_text.strip():
        try:
            needs_rewrite = "mcp_servers" in tomllib.loads(base_text)
        except tomllib.TOMLDecodeError:
            needs_rewrite = False

    if not needs_rewrite:
        if source_exists:
            _link_or_copy_isolated_entry(source_config, dest_config)
        return

    sanitized_text = _sanitize_isolated_codex_toml(
        base_text,
        disabled_skill_files=disabled_skill_files,
        strip_host_mcp_servers=strip_host_mcp_servers,
    )
    if is_link_or_junction(dest_config):
        unlink_link_or_junction(dest_config)
    if not sanitized_text:
        dest_config.unlink(missing_ok=True)
        return
    if (
        not dest_config.is_file()
        or dest_config.read_text(encoding="utf-8", errors="replace") != sanitized_text
    ):
        write_private_text(dest_config, sanitized_text)


def _link_or_copy_isolated_entry(source: Path, destination: Path) -> None:
    """Bind directory `source` via symlink/junction or file `source` via symlink/byte-checked copy."""
    if source.is_dir():
        if not is_link_or_junction(destination) and destination.is_file():
            destination.unlink(missing_ok=True)
        link_directory(destination, source, replace_stale=True)
    elif source.is_file() or source.is_symlink():
        link_or_copy_shared_file(destination, source)


def _link_or_copy_agy_home_entry(
    source: Path,
    destination: Path,
    *,
    allow_windows_copy: bool,
) -> bool:
    """Link an isolated Antigravity home entry; return `True` if materialized as a regular-file copy."""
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
    manifest_path = directory / _AGY_COPIED_MANIFEST_FILENAME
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
        expected_text = "\n".join(sorted(set(copied_manifest_names))) + "\n"
        if (
            not manifest_path.is_file()
            or manifest_path.is_symlink()
            or manifest_path.read_text(encoding="utf-8", errors="replace") != expected_text
        ):
            write_private_text(manifest_path, expected_text)
    else:
        manifest_path.unlink(missing_ok=True)


def _unlink_direct_links_and_manifest_copies(directory: Path) -> None:
    """Unlink direct symlinks/junctions and delete manifest-tracked file copies without descending."""
    if not directory.exists() and not is_link_or_junction(directory):
        return
    if is_link_or_junction(directory):
        unlink_link_or_junction(directory)
        return
    manifest_path = directory / _AGY_COPIED_MANIFEST_FILENAME
    copied_names = set(read_unique_lines(manifest_path))
    with suppress(OSError):
        for child in list(directory.iterdir()):
            if is_link_or_junction(child):
                unlink_link_or_junction(child)
            elif (
                child.name in copied_names or child.name == _AGY_COPIED_MANIFEST_FILENAME
            ) and child.is_file():
                child.unlink(missing_ok=True)
