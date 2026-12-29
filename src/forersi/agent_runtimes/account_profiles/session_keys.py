# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped explicit API key sharding, live OAuth/account mode toggle, and slot homes.

Owns explicit per-session API key pools (`<session>/runtime/harnesses/<harness>/api_keys.json` and
`api_key`, mode `0o600`) across Antigravity (`agy`), Codex, Claude Code, and Pi:
- Paid API keys are bound strictly when explicitly authorized for a session (or passed via explicit
  environment variables); exhausted OAuth subscriptions never fall back to global paid key ledgers.
- Each member slot (`workgroup_name`, `agent_name`) maps deterministically to one pinned key so
  prompt KV caches stay warm across turns while multiplying per-key request and spend-rate caps.
- When one key in a multi-key pool hits a `429` spending cap or `401`/`403` fault, only slots
  pinned to that quarantined key remap onto healthy keys; healthy sibling slots keep their keys.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO, Literal, cast

from forersi.config import WorkflowConfig
from forersi.utils.paths import (
    read_json_object,
    read_text_optional,
    safe_expanduser,
    try_lock_file_nonblocking,
    unlock_file,
    write_private_text,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .inspection import (
    PI_ENV_KEY_TO_PROVIDER,
    default_harness_config_dir,
    inspect_profile_directory,
    state_root_for_home,
)
from .provisioning import (
    HARNESS_AMBIENT_API_KEYS,
    HARNESS_AMBIENT_OAUTH_GATEWAY_VARS,
    is_promoted_profile_dir,
    isolated_profiles_directory,
    resolve_profile_config_dir,
    sync_isolated_profile_links,
)

__all__ = [
    "API_KEY_PROBE_CACHE_FILENAME",
    "HOST_OCCUPANCY_STALE_SECONDS",
    "SESSION_API_KEYS_FILENAME",
    "SESSION_SINGLE_API_KEY_FILENAME",
    "DisabledKeyRecord",
    "SessionApiKeyEntry",
    "SessionAuthMode",
    "SessionAuthSnapshot",
    "candidate_session_harness_dirs",
    "clear_session_auth_override",
    "configure_session_api_keys",
    "configure_session_oauth_mode",
    "describe_session_auth",
    "deterministic_member_slot_index",
    "has_explicit_env_credentials",
    "infer_enclosing_session_dir",
    "invalidate_cached_private_json",
    "match_seat_assignment",
    "materialize_session_key_home",
    "mutate_locked_private_json",
    "normalize_member_base_seat",
    "parse_member_seat_and_generation",
    "parse_session_api_keys_input",
    "read_cached_private_json",
    "resolve_owning_pool_session_dir",
    "select_ephemeral_session_api_key",
    "select_member_session_api_key",
    "session_harness_dir",
    "session_key_launch_overrides",
    "session_member_credential_tag",
    "split_member_reference",
]

type SessionAuthMode = Literal["default", "oauth", "api_key"]

SESSION_API_KEYS_FILENAME = "api_keys.json"
SESSION_SINGLE_API_KEY_FILENAME = "api_key"
API_KEY_PROBE_CACHE_FILENAME = "api_key_probes.json"
HOST_OCCUPANCY_STALE_SECONDS = 3600.0

_HARNESS_RUNTIME_SUBDIR: dict[str, str] = {
    "antigravity": "agy",
    "codex": "codex",
    "claude": "claude",
    "pi": "pi",
}
_HARNESS_FIXED_PROVIDER: dict[str, str] = {
    "antigravity": "google",
    "codex": "openai",
    "claude": "anthropic",
}
_PI_SUPPORTED_PROVIDERS: frozenset[str] = frozenset(
    {
        "google",
        "openai",
        "anthropic",
        "openrouter",
        "deepseek",
        "moonshot",
        "moonshotai",
        "moonshotai-cn",
        "xai",
        "mistral",
        "groq",
    }
)
_PI_PROVIDER_ALIASES: dict[str, str] = {
    "gemini": "google",
    "google-ai-ultra": "google",
    "openai-codex": "openai",
    "claude": "anthropic",
}
_SINGLETON_ENTRY_PREFIXES: frozenset[str] = frozenset({"coordinator", "lead"})
_WORKGROUP_SLOT_OFFSETS: dict[str, int] = {
    "global": 0,
    "explorers": 0,
    "maintainers": 0,
    "experimenters": 1,
    "supervisors": 1,
    "checkers": 2,
    "knowledge": 2,
    "watchdogs": 3,
    "auditors": 3,
}
_MAX_PRIVATE_JSON_CACHE_ENTRIES = 256
_PRIVATE_JSON_LOCK = threading.Lock()
_PRIVATE_JSON_CACHE: OrderedDict[Path, tuple[int, int, dict[str, object] | list[object] | None]] = (
    OrderedDict()
)
_PRIVATE_JSON_WRITER_LOCKS_GUARD = threading.Lock()
_PRIVATE_JSON_WRITER_LOCKS: OrderedDict[Path, threading.RLock] = OrderedDict()


@dataclass(frozen=True, slots=True)
class SessionApiKeyEntry:
    """Normalized provider-qualified API key entry inside a session's explicit key pool."""

    raw_token: str
    provider: str
    secret: str
    fingerprint: str
    masked_tail: str


@dataclass(frozen=True, slots=True)
class DisabledKeyRecord:
    """Recorded `429` hard-cap or `401`/`403` auth quarantine for one key fingerprint."""

    fingerprint: str
    http_status: int
    kind: Literal["quota_exhausted", "unauthorized", "forbidden"]
    reason: str
    disabled_at: float


@dataclass(frozen=True, slots=True)
class SessionAuthSnapshot:
    """Resolved session authentication mode, healthy/quarantined key pool, and slot assignments."""

    harness: str
    mode: SessionAuthMode
    all_keys: tuple[SessionApiKeyEntry, ...]
    healthy_keys: tuple[SessionApiKeyEntry, ...]
    disabled_keys: dict[str, DisabledKeyRecord]
    assignments: dict[str, int | str]
    source: Literal["none", "file", "env"]


def session_harness_dir(harness_key: str, session_directory: Path) -> Path:
    """Return `<session>/runtime/harnesses/<agy|codex|claude|pi>` owning per-session auth state."""
    normalized = normalize_budget_harness_key(harness_key)
    subdir = _HARNESS_RUNTIME_SUBDIR[normalized]
    return (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.HARNESSES_DIR_NAME
        / subdir
    )


def has_explicit_env_credentials(harness_key: str) -> bool:
    """Return whether `os.environ` supplies explicit API key or ADC credentials for `harness_key`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized == "antigravity" and os.environ.get("AGY_ADC_AUTH", "").strip():
        return True
    return any(
        bool(os.environ.get(var, "").strip())
        for var in HARNESS_AMBIENT_API_KEYS.get(normalized, ())
    )


def parse_session_api_keys_input(
    harness_key: str,
    raw_text: str,
    *,
    default_model: str | None = None,
    session_directory: Path | None = None,
) -> tuple[SessionApiKeyEntry, ...]:
    """Parse 1+ comma-, semicolon-, or whitespace-separated API keys for `harness_key`.

    On `pi`, accepts `provider:key` (for example `deepseek:sk-...` or `openai:sk-...`) as well as
    unambiguous key prefixes (`AIza...`, `sk-ant-...`, `sk-or-...`, `xai-...`, `gsk_...`), falling
    back to the session's configured Pi provider when a bare `sk-...` key is supplied.
    """
    normalized = normalize_budget_harness_key(harness_key)
    tokens = [part.strip() for part in re.split(r"[\s,;]+", raw_text.strip()) if part.strip()]
    entries: list[SessionApiKeyEntry] = []
    seen_fingerprints: set[str] = set()
    inferred_pi_provider = (
        _infer_pi_default_provider(default_model=default_model, session_directory=session_directory)
        if normalized == "pi"
        else ""
    )
    for token in tokens:
        entry = _parse_single_key_token(
            normalized,
            token,
            inferred_pi_provider=inferred_pi_provider,
            strict=True,
        )
        assert entry is not None
        if entry.fingerprint not in seen_fingerprints:
            seen_fingerprints.add(entry.fingerprint)
            entries.append(entry)
    if not entries:
        raise ValueError(f"Enter at least one API key for {normalized}.")
    return tuple(entries)


def configure_session_oauth_mode(harness_key: str, session_directory: Path) -> None:
    """Switch `session_directory` live to OAuth / saved account profile mode on `harness_key`."""
    normalized = normalize_budget_harness_key(harness_key)
    owning_session = resolve_owning_pool_session_dir(
        normalized,
        session_directory,
        prefer_enclosing_root=True,
    )
    target_dir = session_harness_dir(normalized, owning_session)
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    pool_file = target_dir / SESSION_API_KEYS_FILENAME
    write_private_text(
        pool_file,
        json.dumps({"mode": "oauth", "keys": []}, ensure_ascii=False, indent=2) + "\n",
    )
    invalidate_cached_private_json(pool_file)
    (target_dir / SESSION_SINGLE_API_KEY_FILENAME).unlink(missing_ok=True)


def clear_session_auth_override(harness_key: str, session_directory: Path) -> None:
    """Remove session-local `api_keys.json` / `api_key` overrides across owning session ancestors."""
    normalized = normalize_budget_harness_key(harness_key)
    for target_dir in candidate_session_harness_dirs(normalized, session_directory):
        pool_file = target_dir / SESSION_API_KEYS_FILENAME
        pool_file.unlink(missing_ok=True)
        invalidate_cached_private_json(pool_file)
        (target_dir / SESSION_SINGLE_API_KEY_FILENAME).unlink(missing_ok=True)


def configure_session_api_keys(
    harness_key: str,
    session_directory: Path,
    keys: Sequence[str | SessionApiKeyEntry],
    *,
    disabled_keys: Mapping[str, DisabledKeyRecord] | None = None,
    assignments: Mapping[str, int | str] | None = None,
    default_model: str | None = None,
) -> tuple[SessionApiKeyEntry, ...]:
    """Persist 1+ slot-pinned API keys (`0o600`) for `(harness_key, session_directory)`."""
    normalized = normalize_budget_harness_key(harness_key)
    owning_session = resolve_owning_pool_session_dir(
        normalized,
        session_directory,
        prefer_enclosing_root=True,
    )
    raw_tokens = [
        item.raw_token if isinstance(item, SessionApiKeyEntry) else str(item).strip()
        for item in keys
    ]
    parsed = parse_session_api_keys_input(
        normalized,
        " ".join(token for token in raw_tokens if token),
        default_model=default_model,
        session_directory=owning_session,
    )
    target_dir = session_harness_dir(normalized, owning_session)
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    existing_pool = read_cached_private_json(target_dir / SESSION_API_KEYS_FILENAME)
    preserved_assignments: dict[str, int | str] = {}
    if assignments is not None:
        preserved_assignments = dict(assignments)
    elif isinstance(existing_pool, dict) and isinstance(existing_pool.get("assignments"), dict):
        preserved_assignments = _normalize_assignments_dict(existing_pool["assignments"])

    payload: dict[str, object] = {
        "mode": "api_key",
        "keys": [entry.raw_token for entry in parsed],
    }
    if preserved_assignments:
        payload["assignments"] = preserved_assignments
    if disabled_keys:
        valid_fps = {entry.fingerprint for entry in parsed}
        serialized_disabled = {
            fp: {
                "http_status": rec.http_status,
                "kind": rec.kind,
                "reason": rec.reason[:240],
                "disabled_at": rec.disabled_at,
            }
            for fp, rec in disabled_keys.items()
            if fp in valid_fps
        }
        if serialized_disabled:
            payload["disabled_keys"] = serialized_disabled

    pool_file = target_dir / SESSION_API_KEYS_FILENAME
    write_private_text(pool_file, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    invalidate_cached_private_json(pool_file)
    (target_dir / SESSION_SINGLE_API_KEY_FILENAME).unlink(missing_ok=True)
    return parsed


def describe_session_auth(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    default_model: str | None = None,
) -> SessionAuthSnapshot:
    """Return the active `SessionAuthSnapshot` for `(harness_key, session_directory)` in `<0.1ms`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized == "antigravity" and os.environ.get("AGY_ADC_AUTH", "").strip().lower() == "true":
        return SessionAuthSnapshot(normalized, "default", (), (), {}, {}, "none")

    inferred_pi_provider = (
        _infer_pi_default_provider(default_model=default_model, session_directory=session_directory)
        if normalized == "pi"
        else ""
    )

    for harness_dir in candidate_session_harness_dirs(normalized, session_directory):
        pool_file = harness_dir / SESSION_API_KEYS_FILENAME
        if pool_file.is_file():
            _ensure_private_permissions(pool_file)
            raw_pool = read_cached_private_json(pool_file)
            if isinstance(raw_pool, list):
                entries = _parse_stored_key_list(
                    normalized, raw_pool, inferred_pi_provider=inferred_pi_provider
                )
                if entries:
                    return SessionAuthSnapshot(
                        normalized, "api_key", entries, entries, {}, {}, "file"
                    )
            elif isinstance(raw_pool, dict):
                raw_mode = str(raw_pool.get("mode") or "").strip().lower()
                if raw_mode in ("oauth", "profile"):
                    return SessionAuthSnapshot(normalized, "oauth", (), (), {}, {}, "file")
                raw_keys = raw_pool.get("keys")
                entries = (
                    _parse_stored_key_list(
                        normalized, raw_keys, inferred_pi_provider=inferred_pi_provider
                    )
                    if isinstance(raw_keys, list)
                    else ()
                )
                assignments = _normalize_assignments_dict(raw_pool.get("assignments"))
                extra_assigned: list[SessionApiKeyEntry] = []
                known_fps = {item.fingerprint for item in entries}
                for target in assignments.values():
                    if isinstance(target, str) and not target.isdigit():
                        parsed_target = _parse_single_key_token(
                            normalized,
                            target,
                            inferred_pi_provider=inferred_pi_provider,
                            strict=False,
                        )
                        if parsed_target is not None and parsed_target.fingerprint not in known_fps:
                            known_fps.add(parsed_target.fingerprint)
                            extra_assigned.append(parsed_target)
                all_entries = (*entries, *extra_assigned)
                disabled = _parse_disabled_keys_dict(
                    raw_pool.get("disabled_keys"),
                    valid_fingerprints={item.fingerprint for item in all_entries},
                )
                healthy = tuple(item for item in all_entries if item.fingerprint not in disabled)
                if all_entries:
                    return SessionAuthSnapshot(
                        normalized,
                        "api_key",
                        all_entries,
                        healthy,
                        disabled,
                        assignments,
                        "file",
                    )

        single_file = harness_dir / SESSION_SINGLE_API_KEY_FILENAME
        if single_file.is_file():
            _ensure_private_permissions(single_file)
            with suppress(OSError, UnicodeError):
                for raw_line in single_file.read_text(encoding="utf-8").splitlines():
                    cleaned = raw_line.strip()
                    if cleaned and not cleaned.startswith("#"):
                        entry = _parse_single_key_token(
                            normalized,
                            cleaned,
                            inferred_pi_provider=inferred_pi_provider,
                            strict=False,
                        )
                        if entry is not None:
                            return SessionAuthSnapshot(
                                normalized, "api_key", (entry,), (entry,), {}, {}, "file"
                            )

    env_entries = _load_env_key_pool(normalized, inferred_pi_provider=inferred_pi_provider)
    if env_entries:
        return SessionAuthSnapshot(normalized, "api_key", env_entries, env_entries, {}, {}, "env")
    return SessionAuthSnapshot(normalized, "default", (), (), {}, {}, "none")


def split_member_reference(raw_name: str | None) -> tuple[str, str]:
    """Split `<member>`, `<workgroup>/<member>`, or `<subworkflow>/<workgroup>/<member>` into `(workgroup, member)`."""
    cleaned = (raw_name or "").strip()
    if not cleaned:
        return ("", "")
    if "/" not in cleaned:
        return ("", cleaned)
    parts = [part.strip() for part in cleaned.split("/") if part.strip()]
    if not parts:
        return ("", "")
    if len(parts) == 1:
        return ("", parts[0])
    return (parts[-2], parts[-1])


def parse_member_seat_and_generation(agent_name: str) -> tuple[str, int, int]:
    """Parse `agent_name` into `(role_prefix, seat_number, generation)` (`explorer-9-2` -> `('explorer', 9, 2)`)."""
    _, bare_agent = split_member_reference(agent_name)
    cleaned = bare_agent or agent_name.strip()
    parts = cleaned.split("-")
    if len(parts) >= 3 and parts[-2].isdecimal() and parts[-1].isdecimal():
        prefix = "-".join(parts[:-2])
        if prefix:
            return (prefix, int(parts[-2]), int(parts[-1]))
    if len(parts) >= 2 and parts[-1].isdecimal():
        prefix = "-".join(parts[:-1])
        if prefix:
            return (prefix, int(parts[-1]), 1)
    return (cleaned, 0, 1)


def normalize_member_base_seat(workgroup_name: str, agent_name: str) -> tuple[str, str, str, str]:
    """Normalize `(workgroup_name, agent_name)` into `(clean_group, clean_agent, base_agent, base_full_seat)`.

    Uses `split_member_reference` and `parse_member_seat_and_generation` in this module as the
    single authority (re-exported by `usage_store`) so rotated generations (`explorer-1-2` ->
    `explorer-1`, `coordinator-2` -> `coordinator`) inherit their predecessor's pinned credential
    and warm cloud KV cache.
    """
    ref_group, bare_agent = split_member_reference(agent_name)
    clean_group = (workgroup_name.strip() or ref_group).lower()
    clean_agent = (bare_agent or agent_name.strip()).lower()
    prefix, seat, _ = parse_member_seat_and_generation(clean_agent)
    if prefix in _SINGLETON_ENTRY_PREFIXES or (clean_group == "global" and "-" not in prefix):
        base_agent = prefix
    elif seat > 0:
        base_agent = f"{prefix}-{seat}"
    else:
        base_agent = clean_agent
    base_full_seat = f"{clean_group}/{base_agent}" if clean_group else base_agent
    return (clean_group, clean_agent, base_agent, base_full_seat)


def deterministic_member_slot_index(clean_group: str, base_agent: str) -> int:
    """Compute a stable non-negative slot hash index for `(clean_group, base_agent)`."""
    group_offset = _WORKGROUP_SLOT_OFFSETS.get(clean_group)
    if group_offset is None:
        group_offset = zlib.crc32(clean_group.encode())
    _, seat, _ = parse_member_seat_and_generation(base_agent)
    if seat > 0 and base_agent not in _SINGLETON_ENTRY_PREFIXES:
        slot_zero_based = max(0, seat - 1)
    elif base_agent in _SINGLETON_ENTRY_PREFIXES:
        slot_zero_based = 0
    else:
        slot_zero_based = zlib.crc32(base_agent.encode())
    return group_offset + slot_zero_based


def match_seat_assignment[T](
    assignments: Mapping[str, T],
    *,
    clean_group: str,
    clean_agent: str,
    base_agent: str,
    base_full_seat: str,
    session_scope: str = "",
    node_label: str = "",
) -> T | None:
    """Look up the most specific explicit assignment matching a node, session scope, seat, or role."""
    if not assignments:
        return None
    full_exact = f"{clean_group}/{clean_agent}" if clean_group else clean_agent
    role_prefix = parse_member_seat_and_generation(base_agent)[0]
    clean_node = node_label.strip().lower()
    clean_scope = session_scope.strip().lower()
    node_selectors = (
        (
            f"{clean_node}:{full_exact}",
            f"{clean_node}:{base_full_seat}",
            f"{clean_node}:{clean_agent}",
            f"{clean_node}:{base_agent}",
        )
        if clean_node
        else ()
    )
    scoped_selectors = (
        (
            f"{clean_scope}:{full_exact}",
            f"{clean_scope}:{base_full_seat}",
            f"{clean_scope}:{clean_agent}",
            f"{clean_scope}:{base_agent}",
        )
        if clean_scope
        else ()
    )
    for selector in (
        *node_selectors,
        *scoped_selectors,
        full_exact,
        base_full_seat,
        clean_agent,
        base_agent,
        role_prefix,
        clean_group,
    ):
        if selector and selector in assignments:
            return assignments[selector]
    return None


def select_member_session_api_key(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
) -> SessionApiKeyEntry | None:
    """Deterministically resolve the pinned healthy `SessionApiKeyEntry` for one member slot."""
    snapshot = describe_session_auth(
        harness_key,
        workflow_directory,
        default_model=default_model,
    )
    if snapshot.mode != "api_key" or not snapshot.healthy_keys:
        return None

    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name,
        agent_name,
    )
    target = match_seat_assignment(
        snapshot.assignments,
        clean_group=clean_group,
        clean_agent=clean_agent,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
    )
    if target is not None:
        chosen: SessionApiKeyEntry | None = None
        if isinstance(target, int):
            if 0 <= target < len(snapshot.all_keys):
                chosen = snapshot.all_keys[target]
        elif target.isdigit():
            idx = int(target)
            if 0 <= idx < len(snapshot.all_keys):
                chosen = snapshot.all_keys[idx]
        else:
            chosen = next(
                (item for item in snapshot.all_keys if target in (item.raw_token, item.secret)),
                None,
            )
        if chosen is not None and chosen.fingerprint not in snapshot.disabled_keys:
            return chosen

    if len(snapshot.all_keys) == 1:
        return snapshot.healthy_keys[0]

    slot_hash = deterministic_member_slot_index(clean_group, base_agent)
    primary = snapshot.all_keys[slot_hash % len(snapshot.all_keys)]
    if primary.fingerprint not in snapshot.disabled_keys:
        return primary
    return snapshot.healthy_keys[slot_hash % len(snapshot.healthy_keys)]


def select_ephemeral_session_api_key(
    harness_key: str,
    candidate_paths: Iterable[Path | None],
    *,
    shard_seed: str,
    default_model: str | None = None,
) -> tuple[SessionAuthMode, SessionApiKeyEntry | None, Path | None]:
    """Resolve `(auth_mode, pinned_key_entry, session_dir)` for an ephemeral subagent call."""
    session_dir = infer_enclosing_session_dir(candidate_paths)
    snapshot = describe_session_auth(
        harness_key,
        session_dir,
        default_model=default_model,
    )
    if snapshot.mode != "api_key" or not snapshot.healthy_keys:
        return snapshot.mode, None, session_dir
    shard_idx = zlib.crc32(shard_seed.encode()) % len(snapshot.healthy_keys)
    return "api_key", snapshot.healthy_keys[shard_idx], session_dir


def infer_enclosing_session_dir(paths: Iterable[Path | None]) -> Path | None:
    """Locate an enclosing ForeRSI session directory from `context_scope_root`, `cwd`, or extra dirs."""
    seen: set[Path] = set()
    for raw_path in paths:
        if raw_path is None:
            continue
        expanded_raw = safe_expanduser(raw_path)
        if expanded_raw is None:
            continue
        with suppress(OSError):
            resolved = expanded_raw.resolve()
            for candidate in (resolved, *resolved.parents):
                if candidate in seen:
                    continue
                seen.add(candidate)
                runtime_dir = candidate / WorkflowConfig.RUNTIME_DIR_NAME
                if (runtime_dir / WorkflowConfig.SESSION_RECORD_NAME).is_file() or (
                    runtime_dir / WorkflowConfig.HARNESSES_DIR_NAME
                ).is_dir():
                    return candidate
    return None


def session_member_credential_tag(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
) -> str:
    """Return a compact change-detection tag (`<mode>:<key_fingerprint>`) for one member slot."""
    snapshot = describe_session_auth(
        harness_key,
        workflow_directory,
        default_model=default_model,
    )
    if snapshot.mode == "api_key":
        selected = select_member_session_api_key(
            harness_key,
            workflow_directory,
            workgroup_name,
            agent_name,
            default_model=default_model,
        )
        return f"api_key:{selected.fingerprint if selected is not None else 'exhausted'}"
    return snapshot.mode


def materialize_session_key_home(
    harness_key: str,
    session_directory: Path | None,
    entry: SessionApiKeyEntry,
) -> Path:
    """Materialize a `0o700` slot config directory for `codex` or `pi` sharing non-auth assets.

    Both Codex (`CODEX_HOME/auth.json`) and Pi (`PI_CODING_AGENT_DIR/auth.json`) give on-disk
    `auth.json` files higher precedence than environment variables. Staging a key-scoped directory
    under `<session>/runtime/harnesses/<harness>/key-slots/slot-<fingerprint>/` binds the exact
    slot-pinned API key while symlinking shared `sessions/`, `skills/`, and model catalogs so live
    credential switches preserve conversation threads without touching global `~/.codex` or `~/.pi`.
    """
    normalized = normalize_budget_harness_key(harness_key)
    base_root = (
        session_harness_dir(normalized, session_directory)
        if session_directory is not None
        else (state_root_for_home() / "account_profiles" / normalized / "ephemeral-key-slots")
    )
    slot_dir = (base_root / "key-slots" / f"slot-{entry.fingerprint}").resolve()
    slot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    default_dir = default_harness_config_dir(normalized)

    if normalized == "codex":
        sync_isolated_profile_links("codex", slot_dir, default_dir)
        config_toml = slot_dir / "config.toml"
        if not config_toml.is_file():
            write_private_text(config_toml, 'cli_auth_credentials_store = "file"\n')
        auth_file = slot_dir / "auth.json"
        desired_auth = json.dumps({"OPENAI_API_KEY": entry.secret}, indent=2) + "\n"
        if (read_text_optional(auth_file) or "") != desired_auth:
            write_private_text(auth_file, desired_auth)
        return slot_dir

    if normalized == "pi":
        source_pi_dir = resolve_profile_config_dir("pi")
        if not source_pi_dir.is_dir():
            source_pi_dir = default_dir
        sync_isolated_profile_links("pi", slot_dir, source_pi_dir)
        provider_key = "moonshotai" if entry.provider == "moonshot" else entry.provider
        if provider_key == "moonshotai":
            default_prov = str(
                (read_json_object(slot_dir / "settings.json") or {}).get("defaultProvider") or ""
            ).strip()
            if default_prov == "moonshotai-cn":
                provider_key = "moonshotai-cn"
        auth_file = slot_dir / "auth.json"
        desired_auth = (
            json.dumps(
                {provider_key: {"type": "api_key", "key": entry.secret}},
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
        if (read_text_optional(auth_file) or "") != desired_auth:
            write_private_text(auth_file, desired_auth)
        return slot_dir

    raise ValueError(f"Harness {harness_key!r} does not use a key-slot directory.")


def session_key_launch_overrides(
    harness_key: str,
    session_directory: Path | None,
    *,
    entry: SessionApiKeyEntry | None,
    auth_mode: SessionAuthMode,
) -> dict[str, str | None]:
    """Return subprocess environment overrides (`None` to unset) enforcing `entry` or `auth_mode`."""
    normalized = normalize_budget_harness_key(harness_key)
    strip_ambient_keys = entry is None and (
        auth_mode == "oauth" or _has_signed_in_oauth_profile(normalized)
    )
    ambient_key_unsets: dict[str, str | None] = dict.fromkeys(
        HARNESS_AMBIENT_API_KEYS.get(normalized, ())
    )
    oauth_gateway_unsets: dict[str, str | None] = dict.fromkeys(
        HARNESS_AMBIENT_OAUTH_GATEWAY_VARS.get(normalized, ())
    )
    if normalized == "antigravity":
        if entry is not None:
            return {**ambient_key_unsets, "GEMINI_API_KEY": entry.secret}
        if strip_ambient_keys:
            return {**ambient_key_unsets, **oauth_gateway_unsets}
        return {"GEMINI_API_KEYS": None}

    if normalized == "claude":
        if entry is not None:
            return {**ambient_key_unsets, "ANTHROPIC_API_KEY": entry.secret}
        if strip_ambient_keys:
            return {**ambient_key_unsets, **oauth_gateway_unsets}
        return {"ANTHROPIC_API_KEYS": None}

    if normalized == "codex":
        if entry is not None:
            slot_home = materialize_session_key_home("codex", session_directory, entry)
            return {
                **ambient_key_unsets,
                "CODEX_HOME": str(slot_home),
                "OPENAI_API_KEY": entry.secret,
            }
        if strip_ambient_keys:
            return {**ambient_key_unsets, **oauth_gateway_unsets}
        return {"OPENAI_API_KEYS": None}

    if entry is not None:
        slot_home = materialize_session_key_home("pi", session_directory, entry)
        return {**ambient_key_unsets, "PI_CODING_AGENT_DIR": str(slot_home)}
    if strip_ambient_keys:
        return {**ambient_key_unsets, **oauth_gateway_unsets}
    return {"PI_API_KEYS": None}


def resolve_owning_pool_session_dir(
    normalized_harness: str,
    session_directory: Path,
    *,
    filenames: Sequence[str] = (SESSION_API_KEYS_FILENAME, SESSION_SINGLE_API_KEY_FILENAME),
    prefer_enclosing_root: bool = False,
) -> Path:
    """Return the session directory (authoritative outer/enclosing root or child) owning `filenames`."""
    candidates = candidate_session_harness_dirs(normalized_harness, session_directory)
    search_order = tuple(reversed(candidates)) if prefer_enclosing_root else tuple(candidates)
    for harness_dir in search_order:
        if any((harness_dir / name).is_file() for name in filenames):
            return harness_dir.parent.parent.parent
    if prefer_enclosing_root and candidates:
        return candidates[-1].parent.parent.parent
    return session_directory.expanduser().resolve()


def _resolve_coupled_outer_session_dir(session_directory: Path) -> Path | None:
    """Follow `<session>/runtime/parent_outer_session.json` to a live/local outer RSI session."""
    pointer_path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "parent_outer_session.json"
    if not pointer_path.is_file():
        return None
    raw_pointer = read_cached_private_json(pointer_path)
    if not isinstance(raw_pointer, Mapping):
        return None
    resolved_inner = session_directory.resolve()
    output_root = resolved_inner.parent
    for key in ("directory", "name"):
        raw_ref = str(raw_pointer.get(key) or "").strip()
        if not raw_ref or raw_ref in {".", ".."}:
            continue
        normalized_ref = raw_ref.replace("\\", "/").rstrip("/")
        direct = safe_expanduser(raw_ref)
        if (
            direct is not None
            and ("/" in normalized_ref or direct.is_absolute())
            and direct.is_dir()
        ):
            resolved_direct = direct.resolve()
            if resolved_direct != resolved_inner:
                return resolved_direct
        leaf = normalized_ref.rsplit("/", 1)[-1].strip()
        if not leaf or leaf in {".", ".."}:
            continue
        for candidate_parent in (output_root, output_root.parent / "coupled_inner" / "outputs"):
            sibling = candidate_parent / leaf
            if sibling.is_dir() and (resolved_sib := sibling.resolve()) != resolved_inner:
                return resolved_sib
    return None


def candidate_session_harness_dirs(
    normalized_harness: str,
    workflow_directory: Path | None,
) -> list[Path]:
    """Walk `workflow_directory`, `<root>/subworkflows/<name>` ancestors, and coupled outer RSI session."""
    candidates: list[Path] = []
    if workflow_directory is None:
        return candidates
    with suppress(OSError):
        current = workflow_directory.expanduser().resolve()
        for _ in range(4):
            target = session_harness_dir(normalized_harness, current)
            if target not in candidates:
                candidates.append(target)
            if current.parent.name != WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
                break
            current = current.parent.parent
        if (outer_dir := _resolve_coupled_outer_session_dir(current)) is not None:
            outer_target = session_harness_dir(normalized_harness, outer_dir)
            if outer_target not in candidates:
                candidates.append(outer_target)
    return candidates


def read_cached_private_json(path: Path) -> dict[str, object] | list[object] | None:
    """Read a `0o600` session JSON file in `<0.05ms` via a bounded `(st_mtime_ns, st_size)` LRU cache."""
    try:
        st = path.stat()
    except OSError:
        invalidate_cached_private_json(path)
        return None
    sig = (st.st_mtime_ns, st.st_size)
    with _PRIVATE_JSON_LOCK:
        if (cached := _PRIVATE_JSON_CACHE.get(path)) and cached[:2] == sig:
            _PRIVATE_JSON_CACHE.move_to_end(path)
            return cached[2]
    parsed: dict[str, object] | list[object] | None = None
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict | list):
            parsed = loaded
    with _PRIVATE_JSON_LOCK:
        _PRIVATE_JSON_CACHE[path] = (*sig, parsed)
        _PRIVATE_JSON_CACHE.move_to_end(path)
        while len(_PRIVATE_JSON_CACHE) > _MAX_PRIVATE_JSON_CACHE_ENTRIES:
            _PRIVATE_JSON_CACHE.popitem(last=False)
    return parsed


def invalidate_cached_private_json(path: Path) -> None:
    """Evict `path` from the shared bounded private-JSON stat cache."""
    with _PRIVATE_JSON_LOCK:
        _PRIVATE_JSON_CACHE.pop(path, None)


def _writer_lock_for_path(target_file: Path) -> threading.RLock:
    """Return a bounded per-file thread `RLock` without blocking `_PRIVATE_JSON_LOCK` readers."""
    key = target_file
    with suppress(OSError):
        key = target_file.resolve()
    with _PRIVATE_JSON_WRITER_LOCKS_GUARD:
        lock = _PRIVATE_JSON_WRITER_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PRIVATE_JSON_WRITER_LOCKS[key] = lock
            while len(_PRIVATE_JSON_WRITER_LOCKS) > _MAX_PRIVATE_JSON_CACHE_ENTRIES:
                _PRIVATE_JSON_WRITER_LOCKS.popitem(last=False)
        else:
            _PRIVATE_JSON_WRITER_LOCKS.move_to_end(key)
        return lock


@contextmanager
def mutate_locked_private_json(
    target_file: Path,
    *,
    timeout_seconds: float = 2.5,
) -> Generator[dict[str, object]]:
    """Atomically read-modify-write `target_file` (`0o600`) under per-file thread + OS file lock.

    Called off the `asyncio` event loop (`asyncio.to_thread` or synchronous CLI startup) by
    `oauth_pool` (`oauth_profiles.json`) and session auth writers. Yields a mutable JSON
    dictionary copy, persists `0o600` UTF-8 JSON only when modified or absent, and updates
    `_PRIVATE_JSON_CACHE` under `<1us` `_PRIVATE_JSON_LOCK` without holding `_PRIVATE_JSON_LOCK`
    across lock spin-waits, disk I/O, or caller computations.

    Locking & rollback flow:
        acquire per-path thread RLock (bounded by `timeout_seconds`)
          --> open `.<name>.lock` & spin `try_lock_file_nonblocking` up to monotonic `deadline`
              +-- [timeout] --> unlock/close handle, release per-path RLock, raise `TimeoutError`
              +-> read `before` --> yield mutable `payload`
                    +-- [caller raises] --> skip disk write, unlock OS lock & per-path RLock
                    +-> [changed / missing] --> `write_private_text` (`0o600`)
                                            --> brief `_PRIVATE_JSON_LOCK` cache update
    """
    target_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_file = target_file.parent / f".{target_file.name}.lock"
    bounded_timeout = max(0.05, timeout_seconds)
    deadline = time.monotonic() + bounded_timeout
    writer_lock = _writer_lock_for_path(target_file)
    if not writer_lock.acquire(timeout=bounded_timeout):
        raise TimeoutError(f"Timed out acquiring in-process writer lock for {target_file}")
    try:
        handle = cast(BinaryIO, lock_file.open("a+b"))
        locked = False
        try:
            while not (locked := try_lock_file_nonblocking(handle)):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring file lock for {target_file}")
                time.sleep(random.uniform(0.005, 0.015))
            before = dict(read_json_object(target_file) or {})
            payload = json.loads(json.dumps(before))
            yield payload
            if payload != before or not target_file.is_file():
                write_private_text(
                    target_file,
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                )
                with suppress(OSError):
                    st = target_file.stat()
                    cached_copy = dict(payload)
                    with _PRIVATE_JSON_LOCK:
                        _PRIVATE_JSON_CACHE[target_file] = (
                            st.st_mtime_ns,
                            st.st_size,
                            cached_copy,
                        )
                        _PRIVATE_JSON_CACHE.move_to_end(target_file)
                        while len(_PRIVATE_JSON_CACHE) > _MAX_PRIVATE_JSON_CACHE_ENTRIES:
                            _PRIVATE_JSON_CACHE.popitem(last=False)
        finally:
            try:
                if locked:
                    unlock_file(handle)
            finally:
                handle.close()
    finally:
        writer_lock.release()


# -------------------------------------------------------------------------
# Internal key parsing helpers
# -------------------------------------------------------------------------


def _has_signed_in_oauth_profile(normalized_harness: str) -> bool:
    """Return whether `normalized_harness` has any signed-in OAuth profile on disk."""
    default_dir = default_harness_config_dir(normalized_harness)
    if inspect_profile_directory(normalized_harness, default_dir, is_default=True).has_oauth:
        return True
    profiles_dir = isolated_profiles_directory(normalized_harness)
    if profiles_dir.is_dir():
        with suppress(OSError):
            for entry_dir in profiles_dir.iterdir():
                if (
                    entry_dir.is_dir()
                    and not entry_dir.name.startswith(".")
                    and is_promoted_profile_dir(entry_dir)
                    and inspect_profile_directory(
                        normalized_harness, entry_dir, is_default=False
                    ).has_oauth
                ):
                    return True
    return False


def _load_env_key_pool(
    normalized_harness: str,
    *,
    inferred_pi_provider: str,
) -> tuple[SessionApiKeyEntry, ...]:
    """Load explicit plural `*_API_KEYS`, or singular `*_API_KEY` strictly as fallback when no OAuth exists."""
    tokens: list[str] = []
    if normalized_harness == "antigravity":
        if raw_blob := os.environ.get("GEMINI_API_KEYS", "").strip():
            tokens.extend(part.strip() for part in re.split(r"[\s,;]+", raw_blob) if part.strip())
        elif (
            (
                raw_single := os.environ.get("GEMINI_API_KEY", "").strip()
                or os.environ.get("GOOGLE_API_KEY", "").strip()
            )
            and not _has_signed_in_oauth_profile("antigravity")
        ):
            tokens.extend(
                part.strip() for part in re.split(r"[\s,;]+", raw_single) if part.strip()
            )
    elif normalized_harness == "codex":
        if raw_blob := os.environ.get("OPENAI_API_KEYS", "").strip():
            tokens.extend(part.strip() for part in re.split(r"[\s,;]+", raw_blob) if part.strip())
        elif (
            (raw_single := os.environ.get("OPENAI_API_KEY", "").strip())
            and not _has_signed_in_oauth_profile("codex")
        ):
            tokens.extend(
                part.strip() for part in re.split(r"[\s,;]+", raw_single) if part.strip()
            )
    elif normalized_harness == "claude":
        if raw_blob := os.environ.get("ANTHROPIC_API_KEYS", "").strip():
            tokens.extend(part.strip() for part in re.split(r"[\s,;]+", raw_blob) if part.strip())
        elif (
            (raw_single := os.environ.get("ANTHROPIC_API_KEY", "").strip())
            and not _has_signed_in_oauth_profile("claude")
        ):
            tokens.extend(
                part.strip() for part in re.split(r"[\s,;]+", raw_single) if part.strip()
            )
    elif normalized_harness == "pi":
        if raw_blob := os.environ.get("PI_API_KEYS", "").strip():
            tokens.extend(part.strip() for part in re.split(r"[\s,;]+", raw_blob) if part.strip())
        elif not _has_signed_in_oauth_profile("pi"):
            by_provider: dict[str, list[str]] = {}
            for env_var, provider_name in PI_ENV_KEY_TO_PROVIDER.items():
                if raw_secret := os.environ.get(env_var, "").strip():
                    for part in re.split(r"[\s,;]+", raw_secret):
                        cleaned = part.strip()
                        if cleaned:
                            by_provider.setdefault(provider_name, []).append(
                                cleaned if ":" in cleaned else f"{provider_name}:{cleaned}"
                            )
            # Never mix distinct providers into one modulo-sharded Pi pool.
            if inferred_pi_provider:
                tokens.extend(by_provider.get(inferred_pi_provider, ()))
            elif len(by_provider) == 1:
                tokens.extend(next(iter(by_provider.values())))

    if not tokens:
        return ()
    entries: list[SessionApiKeyEntry] = []
    seen: set[str] = set()
    for token in tokens:
        entry = _parse_single_key_token(
            normalized_harness,
            token,
            inferred_pi_provider=inferred_pi_provider,
            strict=False,
        )
        if entry is not None and entry.fingerprint not in seen:
            seen.add(entry.fingerprint)
            entries.append(entry)
    return tuple(entries)


def _parse_stored_key_list(
    normalized_harness: str,
    raw_items: Sequence[object],
    *,
    inferred_pi_provider: str,
) -> tuple[SessionApiKeyEntry, ...]:
    """Parse stored JSON `keys` strings into deduplicated `SessionApiKeyEntry` items."""
    entries: list[SessionApiKeyEntry] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str) or not item.strip():
            continue
        entry = _parse_single_key_token(
            normalized_harness,
            item.strip(),
            inferred_pi_provider=inferred_pi_provider,
            strict=False,
        )
        if entry is not None and entry.fingerprint not in seen:
            seen.add(entry.fingerprint)
            entries.append(entry)
    return tuple(entries)


def _parse_single_key_token(
    normalized_harness: str,
    raw_token: str,
    *,
    inferred_pi_provider: str,
    strict: bool,
) -> SessionApiKeyEntry | None:
    """Validate one raw key token (with optional `provider:` prefix) into `SessionApiKeyEntry`."""
    cleaned = raw_token.strip()
    if any(ch.isspace() or ord(ch) < 33 or ch in {'"', "'"} for ch in cleaned):
        if strict:
            raise ValueError(f"Invalid API key token: {cleaned[:12]!r}")
        return None

    explicit_provider = ""
    secret = cleaned
    if ":" in cleaned:
        prefix, remainder = cleaned.split(":", 1)
        candidate_prov = _PI_PROVIDER_ALIASES.get(prefix.strip().lower(), prefix.strip().lower())
        if candidate_prov in _PI_SUPPORTED_PROVIDERS and remainder.strip():
            explicit_provider = (
                "moonshot" if candidate_prov in ("moonshotai", "moonshotai-cn") else candidate_prov
            )
            secret = remainder.strip()

    if len(secret) < 12:
        if strict:
            raise ValueError(f"API key is too short: {cleaned[:12]!r}")
        return None

    fixed_provider = _HARNESS_FIXED_PROVIDER.get(normalized_harness)
    if fixed_provider is not None:
        if explicit_provider and explicit_provider != fixed_provider:
            if strict:
                raise ValueError(
                    f"Harness {normalized_harness!r} expects {fixed_provider} API keys, "
                    f"got {explicit_provider!r}."
                )
            return None
        provider = fixed_provider
        canonical_raw = secret
    else:
        provider = (
            explicit_provider or _infer_provider_from_key_prefix(secret) or inferred_pi_provider
        )
        if not provider:
            if strict:
                raise ValueError(
                    "Prefix ambiguous Pi API keys with provider name "
                    "(e.g. openai:sk-..., deepseek:sk-..., moonshot:sk-...)."
                )
            provider = "openai"
        canonical_raw = (
            f"{provider}:{secret}"
            if explicit_provider or not _infer_provider_from_key_prefix(secret)
            else secret
        )

    fingerprint = sha256(f"{provider}:{secret}".encode()).hexdigest()[:16]
    tail = f"...{secret[-4:]}"
    masked = f"{provider}:{tail}" if normalized_harness == "pi" else tail
    return SessionApiKeyEntry(
        raw_token=canonical_raw,
        provider=provider,
        secret=secret,
        fingerprint=fingerprint,
        masked_tail=masked,
    )


def _infer_provider_from_key_prefix(secret: str) -> str:
    """Infer an unambiguous provider ID from standard key prefixes when possible."""
    if secret.startswith("AIza"):
        return "google"
    if secret.startswith("sk-ant-"):
        return "anthropic"
    if secret.startswith("sk-or-"):
        return "openrouter"
    if secret.startswith("xai-"):
        return "xai"
    if secret.startswith("gsk_"):
        return "groq"
    return ""


def _infer_pi_default_provider(
    *,
    default_model: str | None = None,
    session_directory: Path | None = None,
) -> str:
    """Infer the active Pi provider from `default_model`, `workflow.json`, or Pi `settings.json`."""
    candidates: list[str] = []
    if default_model and default_model.strip():
        candidates.append(default_model.strip())
    if session_directory is not None:
        wf_record = (
            read_json_object(
                session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
            )
            or {}
        )
        if entry_m := str(wf_record.get("entry_model") or "").strip():
            candidates.append(entry_m)
    for model_spec in candidates:
        lowered = model_spec.lower()
        if "/" in lowered:
            raw_prov = lowered.split("/", 1)[0].strip()
            mapped = _PI_PROVIDER_ALIASES.get(raw_prov, raw_prov)
            if mapped in _PI_SUPPORTED_PROVIDERS:
                return "moonshot" if mapped.startswith("moonshot") else mapped
        if lowered.startswith(("gemini", "gemma")):
            return "google"
        if lowered.startswith(("claude-",)):
            return "anthropic"
        if lowered.startswith(("deepseek",)):
            return "deepseek"
        if lowered.startswith(("kimi", "moonshot")):
            return "moonshot"
        if lowered.startswith(("grok",)):
            return "xai"
        if lowered.startswith(("gpt-", "o3", "o4", "codex")):
            return "openai"

    pi_settings = read_json_object(resolve_profile_config_dir("pi") / "settings.json") or {}
    raw_default = str(pi_settings.get("defaultProvider") or "").strip().lower()
    mapped_default = _PI_PROVIDER_ALIASES.get(raw_default, raw_default)
    if mapped_default in _PI_SUPPORTED_PROVIDERS:
        return "moonshot" if mapped_default.startswith("moonshot") else mapped_default
    return ""


def _normalize_assignments_dict(raw_assignments: object) -> dict[str, int | str]:
    """Normalize optional `assignments` slot overrides from `api_keys.json`."""
    normalized: dict[str, int | str] = {}
    if not isinstance(raw_assignments, Mapping):
        return normalized
    for raw_selector, raw_target in raw_assignments.items():
        if not isinstance(raw_selector, str):
            continue
        selector = raw_selector.strip().lower()
        if not selector:
            continue
        if not isinstance(raw_target, bool) and isinstance(raw_target, int):
            normalized[selector] = raw_target
        elif isinstance(raw_target, str) and raw_target.strip():
            normalized[selector] = raw_target.strip()
    return normalized


def _parse_disabled_keys_dict(
    raw_disabled: object,
    *,
    valid_fingerprints: set[str],
) -> dict[str, DisabledKeyRecord]:
    """Parse `disabled_keys` entries matching active pool fingerprints."""
    parsed: dict[str, DisabledKeyRecord] = {}
    if not isinstance(raw_disabled, Mapping):
        return parsed
    for fp, raw_rec in raw_disabled.items():
        if (
            not isinstance(fp, str)
            or fp not in valid_fingerprints
            or not isinstance(raw_rec, Mapping)
        ):
            continue
        raw_status = raw_rec.get("http_status")
        http_status = (
            int(raw_status)
            if isinstance(raw_status, int) and not isinstance(raw_status, bool)
            else 429
        )
        raw_kind = str(raw_rec.get("kind") or "quota_exhausted").strip()
        kind: Literal["quota_exhausted", "unauthorized", "forbidden"] = (
            raw_kind  # type: ignore[assignment]
            if raw_kind in ("quota_exhausted", "unauthorized", "forbidden")
            else "quota_exhausted"
        )
        raw_ts = raw_rec.get("disabled_at")
        ts = (
            float(raw_ts)
            if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
            else 0.0
        )
        parsed[fp] = DisabledKeyRecord(
            fingerprint=fp,
            http_status=http_status,
            kind=kind,
            reason=str(raw_rec.get("reason") or ""),
            disabled_at=ts,
        )
    return parsed


def _ensure_private_permissions(path: Path) -> None:
    """Tighten POSIX permissions on session key files to `0o600` when needed."""
    if os.name != "nt":
        with suppress(OSError):
            if (path.stat().st_mode & 0o777) != 0o600:
                os.chmod(path, 0o600)
