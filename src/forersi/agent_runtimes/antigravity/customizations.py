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
from typing import cast

from forersi.agent_runtimes.account_profiles import (
    GEMINI_FLASH_TIER_TOKENS,
    default_harness_config_dir,
    isolated_profiles_directory,
    resolve_host_home,
    resolve_profile_config_dir,
)
from forersi.agent_runtimes.lifecycle.context_window import resolve_auto_compact_tokens
from forersi.agent_runtimes.pane_state import LOOPBACK_MCP_TIMEOUT_SECONDS
from forersi.config import AgentConfig, ReasoningEffort
from forersi.sessions.location import is_isolated_session_cwd
from forersi.utils.paths import remove_directory_tree, write_private_text

from .auth_gate import read_cached_agy_models
from .native_status import agy_python_command, status_line_settings

__all__ = [
    "AGY_EFFORT_SUFFIXES",
    "AGY_MCP_SERVER_NAME_RE",
    "AGY_STANDALONE_BUILTIN_MODELS",
    "AGY_SUFFIXED_EFFORT_FAMILIES",
    "agy_base_environment",
    "agy_healthy_family_model_slugs",
    "agy_model_supported_efforts",
    "canonicalize_agy_model_slug",
    "cleanup_agy_mcp_server_caches",
    "ensure_agy_mcp_server_name",
    "is_known_agy_model",
    "materialize_agy_ephemeral_workspace",
    "materialize_agy_member_workspace",
    "normalize_and_validate_agy_model_effort",
    "read_frozen_agy_role_rule_body",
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
_AGY_DISPLAY_NAME_ALIASES: dict[str, str] = {
    "gemini neon": "gemini-4-neon",
    "gemini 4 neon": "gemini-4-neon",
    "gemini carbon": "gemini-4-carbon",
    "gemini 4 carbon": "gemini-4-carbon",
    "gemini helium": "gemini-helium",
    "gemini 4 helium": "gemini-helium",
    "gemini hydrogen": "gemini-4-hydrogen",
    "gemini 4 hydrogen": "gemini-4-hydrogen",
    "orchestrator neon": "gemini-pro-orchestrator-neon",
    "orchestrator (neon)": "gemini-pro-orchestrator-neon",
    "gemini pro orchestrator neon": "gemini-pro-orchestrator-neon",
    "orchestrator carbon": "gemini-pro-orchestrator",
    "orchestrator (carbon)": "gemini-pro-orchestrator",
    "orchestrator": "gemini-pro-orchestrator",
    "gemini pro orchestrator": "gemini-pro-orchestrator",
    "claude sonnet 5.5": "claude-sonnet-5-5",
    "claude sonnet 5-5": "claude-sonnet-5-5",
    "claude-sonnet-5.5": "claude-sonnet-5-5",
    "claude opus 5.5": "claude-opus-5-5",
    "claude opus 5-5": "claude-opus-5-5",
    "claude-opus-5.5": "claude-opus-5-5",
}
_AGY_EMBEDDED_EFFORT_PAREN_RE = re.compile(
    r"\s*\(\s*(low|medium|high|xhigh)\s*\)\s*$",
    re.IGNORECASE,
)
_AGY_EMBEDDED_EFFORT_DELIM_RE = re.compile(
    r"^(.*?)(?:\s*·\s*|\s+)(low|medium|high|xhigh)\s*$",
    re.IGNORECASE,
)
_AGY_SUFFIXED_SLUG_RE = re.compile(r"^(.+)-(low|medium|high|xhigh)$", re.IGNORECASE)
_AGY_API_KEY_DEFAULT_SLUGS: tuple[str, ...] = ("gemini-2.5-pro", "gemini-2.5-flash")
_AGY_SUPPORTED_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh"})
_AGY_FOREIGN_PROVIDER_PREFIXES: tuple[str, ...] = (
    "openai-codex/",
    "google-ai-ultra/",
    "google-gemini-cli/",
    "openrouter/",
    "deepseek/",
    "anthropic/",
    "openai/",
    "google/",
    "moonshot/",
    "moonshotai/",
    "kimi-coding/",
    "github-copilot/",
    "xai/",
)
_AGY_FOREIGN_MODEL_PREFIXES: tuple[str, ...] = (
    "gpt-4",
    "gpt-5",
    "gpt-6",
    "gpt-daybreak",
    "o1",
    "o3",
    "o4",
    "codex-",
    "deepseek-",
    "kimi-",
    "qwen",
    "glm-",
    "minimax-",
    "grok-",
    "llama-",
)


def _is_agy_flash_slug(slug: str) -> bool:
    """Return whether `slug` belongs to Antigravity's `Gemini Flash` physical quota bucket."""
    tokens = set(re.findall(r"[a-z0-9]+", slug.lower()))
    return bool(tokens & GEMINI_FLASH_TIER_TOKENS)


def _looks_like_foreign_non_agy_model(lowered: str) -> bool:
    """Return whether `lowered` is clearly a foreign-backend slug rather than an Antigravity model."""
    if lowered.startswith(_AGY_FOREIGN_PROVIDER_PREFIXES):
        return True
    if lowered.startswith("gpt-oss"):
        return False
    return lowered.startswith(_AGY_FOREIGN_MODEL_PREFIXES)


def _effective_agy_catalog(
    *,
    home: Path | None = None,
    include_cached: bool = True,
) -> tuple[dict[str, frozenset[str]], frozenset[str], dict[str, str]]:
    """Merge built-in `agy` families/standalones with cached `agy models` rows if present."""
    if not include_cached:
        return (
            AGY_SUFFIXED_EFFORT_FAMILIES,
            AGY_STANDALONE_BUILTIN_MODELS,
            _AGY_DISPLAY_NAME_ALIASES,
        )
    families: dict[str, set[str]] = {
        fam: set(tiers) for fam, tiers in AGY_SUFFIXED_EFFORT_FAMILIES.items()
    }
    standalones: set[str] = set(AGY_STANDALONE_BUILTIN_MODELS)
    aliases: dict[str, str] = dict(_AGY_DISPLAY_NAME_ALIASES)

    for raw_id, raw_label in read_cached_agy_models(home=home):
        clean_id = raw_id.strip().lower()
        clean_label = " ".join(raw_label.strip().lower().split())
        if not clean_id:
            continue
        if suffix_match := _AGY_SUFFIXED_SLUG_RE.match(clean_id):
            fam_slug = suffix_match.group(1)
            tier = suffix_match.group(2)
            families.setdefault(fam_slug, set()).add(tier)
            if clean_label:
                aliases[clean_label] = clean_id
                stripped_label = _AGY_EMBEDDED_EFFORT_PAREN_RE.sub("", clean_label).strip()
                if stripped_label and stripped_label not in aliases:
                    aliases[stripped_label] = fam_slug
        else:
            standalones.add(clean_id)
            if clean_label:
                aliases[clean_label] = clean_id

    return (
        {fam: frozenset(tiers) for fam, tiers in families.items()},
        frozenset(standalones),
        aliases,
    )


def _read_agy_custom_model_ids(*, home: Path | None = None) -> frozenset[str]:
    """Read custom model identifiers declared across active, default, and isolated `settings.json`."""
    candidates: list[Path] = [
        resolve_profile_config_dir("antigravity", home=home) / "settings.json",
        default_harness_config_dir("antigravity", home=home) / "settings.json",
    ]
    profiles_dir = isolated_profiles_directory("antigravity", home=home)
    if profiles_dir.is_dir():
        with suppress(OSError):
            for entry_dir in profiles_dir.iterdir():
                if entry_dir.is_dir():
                    candidates.append(entry_dir / "settings.json")
    found: set[str] = set()
    seen_paths: set[Path] = set()
    for path in candidates:
        if path in seen_paths or not path.is_file():
            continue
        seen_paths.add(path)
        try:
            parsed = json.loads(path.read_bytes())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(parsed, dict):
            continue
        for key in ("customModels", "custom_models", "models"):
            raw = parsed.get(key)
            if isinstance(raw, dict):
                for entry_key in raw:
                    if isinstance(entry_key, str) and entry_key.strip():
                        found.add(entry_key.strip().lower())
            elif isinstance(raw, list):
                for item in raw:
                    if isinstance(item, str) and item.strip():
                        found.add(item.strip().lower())
                    elif isinstance(item, dict):
                        for field_key in ("id", "model", "name"):
                            val = item.get(field_key)
                            if isinstance(val, str) and val.strip():
                                found.add(val.strip().lower())
    return frozenset(found)


def canonicalize_agy_model_slug(
    model: str | None,
    *,
    home: Path | None = None,
    include_cached: bool = True,
) -> tuple[str | None, str | None]:
    """Normalize an Antigravity slug or display name into `(canonical_slug, embedded_effort)`.

    Returns `(None, None)` when `model` does not match any known Antigravity family, suffixed
    tier slug, standalone built-in model, or cached `agy models` display name.
    """
    raw = " ".join((model or "").strip().split())
    if not raw:
        return None, None
    families, standalones, aliases = _effective_agy_catalog(
        home=home,
        include_cached=include_cached,
    )
    lowered = raw.lower()

    # Exact alias match first (preserves `Orchestrator (Neon)` and live display labels).
    if lowered in aliases:
        mapped = aliases[lowered]
        if suffix_match := _AGY_SUFFIXED_SLUG_RE.match(mapped):
            fam_slug, tier = suffix_match.group(1), suffix_match.group(2)
            if fam_slug in families:
                return fam_slug, tier
        return mapped, None

    if lowered in standalones:
        return lowered, None
    if lowered in families:
        return lowered, None

    # Direct suffixed slug match (e.g. `gemini-4-neon-high`, `claude-sonnet-5-5-medium`).
    if suffix_match := _AGY_SUFFIXED_SLUG_RE.match(lowered):
        fam_slug, tier = suffix_match.group(1), suffix_match.group(2)
        if fam_slug in families:
            return fam_slug, tier

    # Display name with embedded effort suffix (e.g. `Gemini 4 Carbon (High)`, `Gemini Neon · medium`).
    embedded_effort: str | None = None
    stripped = lowered
    if paren_match := _AGY_EMBEDDED_EFFORT_PAREN_RE.search(stripped):
        embedded_effort = paren_match.group(1).lower()
        stripped = _AGY_EMBEDDED_EFFORT_PAREN_RE.sub("", stripped).strip()
    elif delim_match := _AGY_EMBEDDED_EFFORT_DELIM_RE.match(stripped):
        candidate_head = delim_match.group(1).strip()
        if candidate_head in aliases or candidate_head in families or candidate_head in standalones:
            embedded_effort = delim_match.group(2).lower()
            stripped = candidate_head

    mapped_base = aliases.get(stripped, stripped)
    if mapped_base in families:
        return mapped_base, embedded_effort
    if mapped_base in standalones and embedded_effort is None:
        return mapped_base, None
    return None, None


def agy_healthy_family_model_slugs(
    family: str,
    *,
    is_api_key: bool = False,
    home: Path | None = None,
) -> tuple[str, ...]:
    """Return canonical non-Opus `agy` model slugs discovered for this account's quota `family`."""
    clean_family = family.strip().lower()
    if is_api_key:
        if "gemini" in clean_family:
            return _AGY_API_KEY_DEFAULT_SLUGS
        return ()

    cached_rows = read_cached_agy_models(home=home)
    if cached_rows:
        probed_slugs: list[str] = []
        for raw_id, _ in cached_rows:
            clean_id = raw_id.strip().lower()
            if not clean_id:
                continue
            suffix_match = _AGY_SUFFIXED_SLUG_RE.match(clean_id)
            base_slug = suffix_match.group(1) if suffix_match else clean_id
            if base_slug not in probed_slugs:
                probed_slugs.append(base_slug)
        if "claude" in clean_family or "3p" in clean_family:
            return tuple(
                slug for slug in probed_slugs if slug.startswith("claude-") and "opus" not in slug
            )
        if "flash" in clean_family:
            return tuple(
                slug
                for slug in probed_slugs
                if slug.startswith("gemini-") and _is_agy_flash_slug(slug)
            )
        if "gemini" in clean_family:
            return tuple(
                slug
                for slug in probed_slugs
                if slug.startswith("gemini-")
                and not _is_agy_flash_slug(slug)
                and "orchestrator" not in slug
            )
        return ()

    if "flash" in clean_family:
        return ("gemini-2.5-flash",)
    if "gemini" in clean_family:
        return ("gemini-2.5-pro",)
    return ()


def agy_model_supported_efforts(
    model: str | None,
    *,
    home: Path | None = None,
) -> frozenset[str] | None:
    """Return supported effort tiers for `model` (`frozenset()` if standalone, `None` if unknown)."""
    canonical, _ = canonicalize_agy_model_slug(model, home=home)
    if canonical is None:
        return None
    families, standalones, _ = _effective_agy_catalog(home=home)
    if canonical in families:
        return families[canonical]
    if canonical in standalones:
        return frozenset()
    return None


def is_known_agy_model(model: str | None, *, home: Path | None = None) -> bool:
    """Return whether `model` is an exact executable Antigravity slug (never a display label)."""
    raw = (model or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        return False
    lowered = raw.lower()
    families, standalones, _ = _effective_agy_catalog(home=home)
    if lowered in standalones or lowered in families:
        return True
    if suffix_match := _AGY_SUFFIXED_SLUG_RE.match(lowered):
        fam_slug, tier = suffix_match.group(1), suffix_match.group(2)
        return fam_slug in families and tier in families[fam_slug]
    return False


def normalize_and_validate_agy_model_effort(
    model: str,
    effort: ReasoningEffort | None,
    *,
    default_effort: ReasoningEffort | None = None,
    api_key_mode: bool = False,
    allowed_models: Iterable[str] = (),
    home: Path | None = None,
) -> tuple[str, ReasoningEffort | None]:
    """Canonicalize an Antigravity `(model, effort)` allocation and reject unsupported combinations.

    Called by `normalize_and_validate_harness_model_effort` at `submit_task` intake before pricing
    and backend readiness checks. Always normalizes known display names into executable slugs,
    forbids `--effort` on standalone or Gemini API models, and rejects space-containing display
    labels, invalid effort levels, and obvious foreign-backend slugs. Enforces strict live-catalog
    membership only when cached `agy models` rows are present (never blocking unlisted/newly
    released models under `AGY_ADC_AUTH=true`, cold OAuth caches, or explicit CLI `--model`).
    """
    cleaned_raw = " ".join((model or "").strip().split())
    if not cleaned_raw:
        raise ValueError("Antigravity model name cannot be empty.")

    cached_rows = read_cached_agy_models(home=home)
    families, standalones, _ = _effective_agy_catalog(home=home)
    canonical, embedded_effort = canonicalize_agy_model_slug(cleaned_raw, home=home)

    if canonical is not None and canonical in families:
        if api_key_mode and canonical.startswith("claude-"):
            raise ValueError(
                f"Antigravity is running in GEMINI_API_KEY mode, which does not serve third-party "
                f"model {cleaned_raw!r}. Choose a Gemini API model such as `gemini-2.5-pro`."
            )
        supported = families[canonical]
        if effort is not None:
            if embedded_effort is not None and effort != embedded_effort:
                raise ValueError(
                    f"Antigravity model {cleaned_raw!r} embeds effort {embedded_effort!r}, "
                    f"which conflicts with effort={effort!r}."
                )
            if effort not in supported:
                supported_text = ", ".join(sorted(supported))
                raise ValueError(
                    f"Antigravity model {canonical!r} does not support effort {effort!r} "
                    f"(supported: {supported_text})."
                )
            return canonical, effort
        if embedded_effort is not None:
            if embedded_effort not in supported:
                supported_text = ", ".join(sorted(supported))
                raise ValueError(
                    f"Antigravity model {canonical!r} does not support effort {embedded_effort!r} "
                    f"(supported: {supported_text})."
                )
            return canonical, cast(ReasoningEffort, embedded_effort)
        if default_effort is not None and default_effort in supported:
            return canonical, default_effort
        fallback_tier = "high" if "high" in supported else "medium"
        return canonical, cast(ReasoningEffort, fallback_tier)

    if canonical is not None and canonical in standalones:
        if effort is not None:
            raise ValueError(
                f"Antigravity standalone model {canonical!r} does not support `--effort` "
                f"(got effort={effort!r}); omit `effort` or set it to null."
            )
        return canonical, None

    lowered = cleaned_raw.lower()
    if any(ch.isspace() for ch in cleaned_raw):
        valid_slugs = [
            *agy_healthy_family_model_slugs("Gemini", is_api_key=api_key_mode, home=home),
            *(
                ()
                if api_key_mode
                else agy_healthy_family_model_slugs("Claude 3P", is_api_key=False, home=home)
            ),
        ]
        slug_hint = ", ".join(f"`{slug}`" for slug in valid_slugs) or "`gemini-2.5-pro`"
        raise ValueError(
            f"Model {cleaned_raw!r} looks like a display label rather than an executable "
            f"Antigravity (`agy`) slug. Use a canonical slug (for example: {slug_hint})."
        )

    if api_key_mode:
        if lowered.startswith(("gemini-", "gemma-")):
            if effort is not None:
                raise ValueError(
                    f"Antigravity Gemini API model {lowered!r} does not support `--effort` "
                    f"(got effort={effort!r}); omit `effort` or set it to null."
                )
            return lowered, None
        raise ValueError(
            f"Antigravity is running in GEMINI_API_KEY mode, which does not serve model "
            f"{cleaned_raw!r}. Choose a Gemini API model such as `gemini-2.5-pro`."
        )

    if effort is not None and effort not in _AGY_SUPPORTED_EFFORTS:
        supported_text = ", ".join(sorted(_AGY_SUPPORTED_EFFORTS))
        raise ValueError(
            f"Antigravity does not support effort {effort!r} (supported: {supported_text})."
        )

    allowed_lower = {m.strip().lower() for m in allowed_models if m and m.strip()}
    custom_models = _read_agy_custom_model_ids(home=home)
    if lowered in allowed_lower or lowered in custom_models:
        return cleaned_raw, effort

    # Without a live `agy models` table (e.g. `AGY_ADC_AUTH=true` or warm auth probe cache),
    # block clearly foreign slugs while letting valid newly released single-token `agy` IDs pass
    # without synthesizing an unsupported `--effort`.
    if not cached_rows and not _looks_like_foreign_non_agy_model(lowered):
        return cleaned_raw, effort

    valid_slugs = [
        *agy_healthy_family_model_slugs("Gemini", is_api_key=False, home=home),
        *agy_healthy_family_model_slugs("Gemini Flash", is_api_key=False, home=home),
        *agy_healthy_family_model_slugs("Claude 3P", is_api_key=False, home=home),
    ]
    slug_hint = ", ".join(f"`{slug}`" for slug in valid_slugs) or "`gemini-2.5-pro`"
    raise ValueError(
        f"Model {cleaned_raw!r} is not a recognized Antigravity (`agy`) model slug. "
        f"Use a canonical `agy` slug from a healthy family (for example: {slug_hint})."
    )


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
    return environment


def resolve_agy_model_args(model: str | None, effort: str | None) -> list[str]:
    """Build `agy` `--model` / `--effort` flags, normalizing display names and suffixed/standalone models."""
    clean_model = (model or "").strip()
    clean_effort = (effort or "").strip().lower()
    if not clean_model:
        return ["--effort", clean_effort] if clean_effort else []

    families, standalones, _ = _effective_agy_catalog()
    canonical, embedded_effort = canonicalize_agy_model_slug(clean_model)

    if canonical is not None and canonical in families:
        supported = families[canonical]
        tier = clean_effort or embedded_effort or ""
        if tier in {"max", "xhigh"} and "xhigh" not in supported:
            tier = "high"
        elif tier == "max":
            tier = "xhigh"
        if tier not in supported:
            tier = "high" if "high" in supported else "medium"
        return ["--model", f"{canonical}-{tier}"]

    if canonical is not None and canonical in standalones:
        return ["--model", canonical]

    if clean_model.lower().endswith(AGY_EFFORT_SUFFIXES):
        return ["--model", clean_model.lower()]

    args: list[str] = ["--model", clean_model]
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
    preserve_existing_role_rule: bool = False,
) -> tuple[str | None, bool]:
    """Materialize member-private `.agents/` (`mcp_config.json`, rules, skills, hooks) and `settings.json`.

    When `preserve_existing_role_rule=True`, leaves an existing non-empty
    `.agents/rules/forersi-role.md` untouched on disk so live resumed conversations keep their
    prompt-cached system prefix intact.

    Returns `(user_statusline_command, has_mounted_skills)`.
    """
    agents_root = _ensure_agy_workspace_git_and_agents_dir(member_workspace)

    mcp_path = agents_root / "mcp_config.json"
    if has_tools:
        mcp_text = (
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
            + "\n"
        )
        _write_private_text_if_changed(mcp_path, mcp_text)
    else:
        mcp_path.unlink(missing_ok=True)

    if preserve_existing_role_rule:
        skills_path = agents_root / "skills.json"
        has_mounted_skills = False
        if skills_path.is_file():
            with suppress(OSError):
                has_mounted_skills = skills_path.stat().st_size > 0
    else:
        has_mounted_skills = write_agy_skills_manifest(agents_root, skill_directories)
    _write_agy_role_rule(
        agents_root,
        effective_prompt,
        has_tools=has_tools,
        preserve_existing=preserve_existing_role_rule,
    )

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
    _write_private_text_if_changed(
        agents_root / "hooks.json",
        json.dumps(hooks_config, indent=2) + "\n",
    )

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
    _write_private_text_if_changed(settings_file, json.dumps(settings, ensure_ascii=False) + "\n")
    return user_sl_cmd, has_mounted_skills


def refresh_agy_member_rules_and_skills(
    member_workspace: Path,
    *,
    skill_directories: Sequence[Path],
    effective_prompt: str | None,
    preserve_existing_role_rule: bool = False,
) -> None:
    """Update `.agents/skills.json` and `.agents/rules/forersi-role.md` unless frozen for a live conversation."""
    agents_root = member_workspace / ".agents"
    if not agents_root.is_dir():
        return
    if not preserve_existing_role_rule:
        write_agy_skills_manifest(agents_root, skill_directories)
    _write_agy_role_rule(
        agents_root,
        effective_prompt,
        has_tools=True,
        preserve_existing=preserve_existing_role_rule,
    )


def read_frozen_agy_role_rule_body(member_workspace: Path) -> str | None:
    """Return the prompt body stored in `.agents/rules/forersi-role.md` (without frontmatter/cadence note)."""
    rule_path = member_workspace / ".agents" / "rules" / "forersi-role.md"
    if not rule_path.is_file():
        return None
    try:
        raw = rule_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    body = raw.removeprefix(_AGY_ROLE_RULE_FRONTMATTER).strip()
    if body.endswith(_AGY_ROLE_CADENCE_NOTE):
        body = body[: -len(_AGY_ROLE_CADENCE_NOTE)].rstrip()
    return body or None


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
            _write_private_text_if_changed(
                skills_path,
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            )
            return True
    skills_path.unlink(missing_ok=True)
    return False


_AGY_ROLE_RULE_FRONTMATTER = "---\ntrigger: always_on\n---\n\n"
_AGY_ROLE_CADENCE_NOTE = (
    "Execution cadence note: in headless step runs, an assistant turn containing "
    "prose alone with zero tool calls ends the active turn immediately. Keep your "
    "plain-language causal reasoning in the same response as your next native tool "
    "call or step exit MCP tool call (including right after background task wakeups)."
)


def _write_private_text_if_changed(path: Path, text: str) -> None:
    """Write `text` atomically only when `path` is missing or its UTF-8 content differs."""
    if path.is_file():
        with suppress(OSError, UnicodeDecodeError):
            if path.read_text(encoding="utf-8") == text:
                return
    write_private_text(path, text)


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
    preserve_existing: bool = False,
) -> None:
    """Write or remove `.agents/rules/forersi-role.md` (`trigger: always_on`), freezing live conversations."""
    rules_dir = agents_root / "rules"
    (rules_dir / "fore-rsi-role.md").unlink(missing_ok=True)
    rule_path = rules_dir / "forersi-role.md"
    if preserve_existing and rule_path.is_file():
        with suppress(OSError):
            if rule_path.stat().st_size > 0:
                return
    if effective_prompt:
        body = effective_prompt.strip()
        if has_tools:
            body = f"{body}\n\n{_AGY_ROLE_CADENCE_NOTE}"
        _write_private_text_if_changed(
            rule_path,
            f"{_AGY_ROLE_RULE_FRONTMATTER}{body}\n",
        )
    elif has_tools:
        rule_path.unlink(missing_ok=True)
