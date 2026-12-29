# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Account profile listing, failover selection, promotion, activation, deletion, and sign-out."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path

from forersi.utils.paths import (
    exclusive_file_lock,
    read_json_object,
    write_private_bytes,
    write_private_text,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .inspection import (
    AGY_FILE_TOKEN_FILENAME,
    AGY_UNIFIED_TOKEN_FILENAME,
    AUTH_PROBE_CACHE_FILENAME,
    CLAUDE_CLOUD_FLAGS,
    CLAUDE_GATEWAY_VARS,
    HARNESS_DIR_ENV_VAR,
    ISOLATED_PROFILE_HARNESSES,
    PI_AMBIENT_KEY_ENV_VARS,
    SIGNED_OUT_PROFILE_ID,
    LocalHarnessAccountSnapshot,
    claude_account_file_for_dir,
    compute_agy_oauth_digest,
    compute_agy_oauth_match_digests,
    configured_pi_providers,
    default_harness_config_dir,
    inspect_profile_directory,
    matches_agy_desktop_identity,
    parse_agy_oauth_token_dict,
    read_desktop_agy_oauth_payload,
    resolve_harness_cli_installed,
    resolve_host_home,
    state_root_for_home,
)
from .provisioning import (
    PROFILE_METADATA_FILENAME,
    active_account_profile_id,
    harness_profiles_root,
    is_promoted_profile_dir,
    isolated_profiles_directory,
    prepare_staged_login_directory,
    remove_isolated_profile_storage,
    resolve_effective_profile_id,
    resolve_profile_config_dir,
    sync_isolated_profile_links,
    write_active_profile_marker,
)
from .quota_state import (
    clear_profile_quota_exhaustion,
    harness_model_matches_quota_key,
    merge_exhausted_models,
    profile_exhausted_models,
)

__all__ = [
    "DEFAULT_PROFILE_METADATA_FILENAME",
    "DesktopAgyAccountStatus",
    "SavedAccountProfile",
    "account_key",
    "activate_account_profile",
    "delete_account_profile",
    "earliest_profile_quota_reset",
    "finalize_staged_account_profile",
    "import_desktop_agy_account",
    "inspect_desktop_agy_account",
    "inspect_local_harness_account",
    "list_account_profiles",
    "parse_subscription_expiry_timestamp",
    "pi_profile_model_tier",
    "set_account_profile_subscription_expiry",
    "sign_out_active_profile",
]

DEFAULT_PROFILE_METADATA_FILENAME = "default_profile.json"
AGY_MEMBERSHIP_LEDGER_ENV_VAR = "FORERSI_AGY_MEMBERSHIP_LEDGER"
_SUBSCRIPTION_EXPIRY_CLEAR_TOKENS: frozenset[str] = frozenset({"", "none", "null", "clear", "-"})
_SUBSCRIPTION_EXPIRY_METADATA_KEYS: tuple[str, ...] = (
    "subscription_expires_at",
    "membership_expires_at",
    "expires_at",
    "expires_date",
)
_AUTO_RENEW_ACTIVE_TOKENS: frozenset[str] = frozenset({"true", "1", "yes", "on", "active", "enabled"})
_LEDGER_EXPIRING_AUTO_RENEW_TOKENS: frozenset[str] = frozenset(
    {"canceled", "cancelled", "unconfirmed"}
)
_ISO_CALENDAR_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MAX_SUBSCRIPTION_EXPIRY_EPOCH: float = datetime(2200, 1, 1, tzinfo=UTC).timestamp()


_MAX_PROFILE_LIST_CACHE_ENTRIES = 32
_PROFILE_LIST_CACHE_LOCK = threading.Lock()
_PROFILE_LIST_CACHE: OrderedDict[
    tuple[str, str],
    tuple[tuple[object, ...], float, float | None, tuple[SavedAccountProfile, ...]],
] = OrderedDict()
_MEMBERSHIP_LEDGER_CACHE: OrderedDict[
    Path,
    tuple[tuple[int, int], dict[str, float]],
] = OrderedDict()


@dataclass(frozen=True, slots=True)
class SavedAccountProfile:
    """Metadata and quota state for one selectable account profile (`default` or isolated)."""

    harness: str
    profile_id: str
    label: str
    saved_at: float
    is_active: bool = False
    config_directory: Path | None = None
    exhausted_models: tuple[tuple[str, float | None], ...] = ()
    fingerprint: str = ""
    quota_account_key: str = ""
    subscription_expires_at: float | None = None
    credential_digests: frozenset[str] = frozenset()


def _validate_subscription_expiry_epoch(
    epoch: float,
    *,
    raw_label: object,
    strict: bool,
) -> float | None:
    """Validate that `epoch` is a representable Unix-seconds timestamp within `(0, 2200-01-01]`."""
    if not math.isfinite(epoch) or epoch <= 0.0 or epoch > _MAX_SUBSCRIPTION_EXPIRY_EPOCH:
        if strict:
            raise ValueError(
                f"Subscription expiry {raw_label!r} is out of valid range "
                "(expected YYYY-MM-DD, ISO-8601 timestamp, or Unix seconds)."
            )
        return None
    try:
        datetime.fromtimestamp(epoch)
    except (OSError, OverflowError, ValueError) as err:
        if strict:
            raise ValueError(
                f"Subscription expiry {raw_label!r} is not a representable timestamp."
            ) from err
        return None
    return epoch


def parse_subscription_expiry_timestamp(
    raw_value: object,
    *,
    strict: bool = False,
) -> float | None:
    """Parse a permanent subscription expiry date/timestamp into a Unix epoch, or `None` when absent.

    Accepts calendar dates (`YYYY-MM-DD`, interpreted as `23:59:59` local time so same-day
    subscriptions stay drainable through the final day), ISO-8601 timestamps (with `Z` or offset),
    or positive Unix-second numbers. Rejects millisecond/overflow timestamps and malformed inputs
    when `strict=True`.
    """
    if raw_value is None:
        return None
    if isinstance(raw_value, bool):
        if strict:
            raise ValueError(f"Invalid subscription expiry value: {raw_value!r}.")
        return None
    if isinstance(raw_value, int | float):
        return _validate_subscription_expiry_epoch(
            float(raw_value),
            raw_label=raw_value,
            strict=strict,
        )
    if not isinstance(raw_value, str):
        if strict:
            raise ValueError(f"Invalid subscription expiry value: {raw_value!r}.")
        return None
    cleaned = raw_value.strip()
    if cleaned.lower() in _SUBSCRIPTION_EXPIRY_CLEAR_TOKENS:
        return None
    if _ISO_CALENDAR_DATE_RE.match(cleaned):
        try:
            parsed_date = date.fromisoformat(cleaned)
        except ValueError as err:
            if strict:
                raise ValueError(
                    f"Invalid subscription expiry date {cleaned!r} (expected YYYY-MM-DD)."
                ) from err
            return None
        local_tz = datetime.now().astimezone().tzinfo
        epoch = datetime(
            parsed_date.year,
            parsed_date.month,
            parsed_date.day,
            23,
            59,
            59,
            tzinfo=local_tz,
        ).timestamp()
        return _validate_subscription_expiry_epoch(epoch, raw_label=cleaned, strict=strict)
    iso_candidate = f"{cleaned[:-1]}+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        parsed_dt = datetime.fromisoformat(iso_candidate)
    except ValueError as err:
        numeric_value: float | None = None
        with suppress(ValueError):
            numeric_value = float(cleaned)
        if numeric_value is not None:
            return _validate_subscription_expiry_epoch(
                numeric_value,
                raw_label=cleaned,
                strict=strict,
            )
        if strict:
            raise ValueError(
                f"Invalid subscription expiry {cleaned!r} "
                "(expected YYYY-MM-DD, ISO-8601 timestamp, or 'none')."
            ) from err
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.astimezone()
    return _validate_subscription_expiry_epoch(
        parsed_dt.timestamp(),
        raw_label=cleaned,
        strict=strict,
    )


def _is_metadata_auto_renew(metadata: Mapping[str, object] | None) -> bool:
    """Return `True` when profile metadata explicitly declares active auto-renewal."""
    if not isinstance(metadata, Mapping):
        return False
    raw_auto_renew = metadata.get("auto_renew")
    return raw_auto_renew is True or (
        isinstance(raw_auto_renew, str)
        and raw_auto_renew.strip().lower() in _AUTO_RENEW_ACTIVE_TOKENS
    )


def _read_profile_subscription_expiry(metadata: Mapping[str, object] | None) -> float | None:
    """Return permanent subscription cutoff epoch from profile metadata, or `None` if auto-renewing/unset."""
    if not isinstance(metadata, Mapping) or _is_metadata_auto_renew(metadata):
        return None
    for key in _SUBSCRIPTION_EXPIRY_METADATA_KEYS:
        if (
            (raw_val := metadata.get(key)) is not None
            and (parsed := parse_subscription_expiry_timestamp(raw_val, strict=False)) is not None
        ):
            return parsed
    return None


def resolve_agy_membership_ledger_path(*, home: Path | None = None) -> Path:
    """Return optional local `agy_membership_ledger.json` path (overridable via env var)."""
    if override := os.environ.get(AGY_MEMBERSHIP_LEDGER_ENV_VAR, "").strip():
        return Path(override).expanduser()
    return resolve_host_home(home) / ".gemini" / "antigravity" / "agy_membership_ledger.json"


def _read_agy_membership_ledger_expiries(*, home: Path | None = None) -> dict[str, float]:
    """Read `{email_lower: expiry_epoch}` fallback entries from local `agy_membership_ledger.json`."""
    ledger_path = resolve_agy_membership_ledger_path(home=home)
    sig = _stat_pair(ledger_path)
    if sig == (0, 0):
        with _PROFILE_LIST_CACHE_LOCK:
            _MEMBERSHIP_LEDGER_CACHE.pop(ledger_path, None)
        return {}
    with _PROFILE_LIST_CACHE_LOCK:
        cached = _MEMBERSHIP_LEDGER_CACHE.get(ledger_path)
        if cached is not None and cached[0] == sig:
            _MEMBERSHIP_LEDGER_CACHE.move_to_end(ledger_path)
            return cached[1]
    raw_payload = read_json_object(ledger_path)
    parsed: dict[str, float] = {}
    if isinstance(raw_payload, Mapping) and isinstance(
        raw_accounts := raw_payload.get("accounts"), Mapping
    ):
        for raw_email, raw_entry in raw_accounts.items():
            if not isinstance(raw_email, str) or not isinstance(raw_entry, Mapping):
                continue
            email_key = raw_email.strip().lower()
            if "@" not in email_key:
                continue
            raw_renew = str(raw_entry.get("autoRenew") or "").strip().lower()
            if raw_renew not in _LEDGER_EXPIRING_AUTO_RENEW_TOKENS:
                continue
            raw_exp = (
                raw_entry.get("expiresDate")
                or raw_entry.get("subscription_expires_at")
                or raw_entry.get("expires_at")
            )
            if raw_exp is None:
                continue
            if (epoch := parse_subscription_expiry_timestamp(raw_exp, strict=False)) is not None:
                parsed[email_key] = epoch
    with _PROFILE_LIST_CACHE_LOCK:
        _MEMBERSHIP_LEDGER_CACHE[ledger_path] = (sig, parsed)
        _MEMBERSHIP_LEDGER_CACHE.move_to_end(ledger_path)
        while len(_MEMBERSHIP_LEDGER_CACHE) > _MAX_PROFILE_LIST_CACHE_ENTRIES:
            _MEMBERSHIP_LEDGER_CACHE.popitem(last=False)
    return parsed


def _has_explicit_expiry_clear(metadata: Mapping[str, object] | None) -> bool:
    """Return `True` when profile metadata explicitly cleared expiry (`subscription_expires_at: null`)."""
    return (
        isinstance(metadata, Mapping)
        and "subscription_expires_at" in metadata
        and metadata.get("subscription_expires_at") is None
    )


def _lookup_ledger_expiry(
    emails: Sequence[str],
    ledger_expiries: Mapping[str, float],
) -> float | None:
    """Return earliest matching ledger expiry across candidate email strings."""
    if not ledger_expiries:
        return None
    matches = [
        ledger_expiries[cleaned]
        for raw in emails
        if isinstance(raw, str) and "@" in raw and (cleaned := raw.strip().lower()) in ledger_expiries
    ]
    return min(matches) if matches else None


def _resolve_profile_subscription_expiry(
    metadata: Mapping[str, object] | None,
    *,
    emails: Sequence[str] = (),
    ledger_expiries: Mapping[str, float] | None = None,
) -> float | None:
    """Resolve expiry with explicit metadata override (`auto_renew`, value, or explicit `null`) above ledger fallback."""
    if _is_metadata_auto_renew(metadata) or _has_explicit_expiry_clear(metadata):
        return None
    if (explicit := _read_profile_subscription_expiry(metadata)) is not None:
        return explicit
    return _lookup_ledger_expiry(emails, ledger_expiries) if ledger_expiries else None


def _write_profile_expiry_metadata(
    meta_path: Path,
    stored_value: str | float | None,
    *,
    unlink_when_empty: bool,
    preserve_explicit_clear: bool = False,
) -> None:
    """Atomically write or clear `subscription_expires_at` keys in one profile metadata file."""
    existing = dict(read_json_object(meta_path) or {})
    for alias in _SUBSCRIPTION_EXPIRY_METADATA_KEYS:
        existing.pop(alias, None)
    if stored_value is not None:
        existing["subscription_expires_at"] = stored_value
        existing.pop("auto_renew", None)
        write_private_text(meta_path, json.dumps(existing, indent=2, ensure_ascii=False) + "\n")
    elif preserve_explicit_clear:
        existing["subscription_expires_at"] = None
        write_private_text(meta_path, json.dumps(existing, indent=2, ensure_ascii=False) + "\n")
    elif existing or not unlink_when_empty:
        write_private_text(meta_path, json.dumps(existing, indent=2, ensure_ascii=False) + "\n")
    else:
        with suppress(OSError):
            meta_path.unlink(missing_ok=True)


def _default_profile_metadata_path(normalized_harness: str, *, home: Path | None = None) -> Path:
    """Return `<state_root>/account_profiles/<harness>/default_profile.json` without touching host dirs."""
    return harness_profiles_root(normalized_harness, home=home) / DEFAULT_PROFILE_METADATA_FILENAME


def _merge_subscription_expiry(*values: float | None) -> float | None:
    """Return the earliest non-`None` permanent subscription expiry across deduplicated profiles."""
    present = [v for v in values if v is not None]
    return min(present) if present else None


def set_account_profile_subscription_expiry(
    harness_key: str,
    profile_id: str,
    expires_at: str | float | int | None,
    *,
    home: Path | None = None,
) -> float | None:
    """Persist or clear permanent `subscription_expires_at` metadata for one saved account profile.

    Writes `<profile_dir>/.forersi-profile.json` for isolated profiles or
    `<state_root>/account_profiles/<harness>/default_profile.json` for `default` under the harness
    provisioning lock, leaving host native CLI config directories untouched. Also synchronizes any
    same-fingerprint twin (`default` <-> isolated `acct-*`) so clearing or extending an expiry date
    never revives a stale date from the hidden twin file.
    """
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        raise ValueError(f"Harness {harness_key!r} does not support account profile metadata.")
    clean_id = profile_id.strip()
    if not clean_id or clean_id == SIGNED_OUT_PROFILE_ID:
        raise ValueError(f"Invalid account profile identifier {profile_id!r}.")

    parsed_epoch = (
        parse_subscription_expiry_timestamp(expires_at, strict=True)
        if expires_at is not None
        else None
    )
    stored_value: str | float | None = None
    if parsed_epoch is not None:
        if isinstance(expires_at, str) and expires_at.strip():
            stored_value = expires_at.strip()
        else:
            stored_value = round(parsed_epoch, 3)

    resolved_home = resolve_host_home(home)
    profiles_root = harness_profiles_root(normalized, home=resolved_home)
    lock_path = profiles_root / ".provisioning.lock"
    preserve_clear = stored_value is None and normalized == "antigravity"
    with exclusive_file_lock(lock_path):
        default_dir = default_harness_config_dir(normalized, home=resolved_home)
        default_meta_path = _default_profile_metadata_path(normalized, home=resolved_home)
        profiles_dir = isolated_profiles_directory(normalized, home=resolved_home)
        target_fingerprint = ""
        updated_isolated_dirs: set[Path] = set()

        if clean_id == "default":
            target_fingerprint = inspect_profile_directory(
                normalized, default_dir, is_default=True, home=resolved_home
            ).fingerprint
            _write_profile_expiry_metadata(
                default_meta_path,
                stored_value,
                unlink_when_empty=True,
                preserve_explicit_clear=preserve_clear,
            )
        else:
            profile_dir = profiles_dir / clean_id
            if not is_promoted_profile_dir(profile_dir):
                raise ValueError(
                    f"Account profile {clean_id!r} was not found among isolated {normalized} profiles."
                )
            resolved_profile_dir = profile_dir.resolve()
            target_fingerprint = inspect_profile_directory(
                normalized, resolved_profile_dir, is_default=False, home=resolved_home
            ).fingerprint
            _write_profile_expiry_metadata(
                resolved_profile_dir / PROFILE_METADATA_FILENAME,
                stored_value,
                unlink_when_empty=False,
                preserve_explicit_clear=preserve_clear,
            )
            updated_isolated_dirs.add(resolved_profile_dir)
            if (
                target_fingerprint
                and inspect_profile_directory(
                    normalized, default_dir, is_default=True, home=resolved_home
                ).fingerprint
                == target_fingerprint
            ):
                _write_profile_expiry_metadata(
                    default_meta_path,
                    stored_value,
                    unlink_when_empty=True,
                    preserve_explicit_clear=preserve_clear,
                )

        if target_fingerprint and profiles_dir.is_dir():
            for entry_dir in sorted(profiles_dir.iterdir()):
                if (
                    not entry_dir.is_dir()
                    or entry_dir.name.startswith(".")
                    or not is_promoted_profile_dir(entry_dir)
                ):
                    continue
                resolved_entry = entry_dir.resolve()
                if resolved_entry in updated_isolated_dirs:
                    continue
                if (
                    inspect_profile_directory(
                        normalized, resolved_entry, is_default=False, home=resolved_home
                    ).fingerprint
                    == target_fingerprint
                ):
                    _write_profile_expiry_metadata(
                        resolved_entry / PROFILE_METADATA_FILENAME,
                        stored_value,
                        unlink_when_empty=False,
                        preserve_explicit_clear=preserve_clear,
                    )

    cache_key = (normalized, str(resolved_home))
    with _PROFILE_LIST_CACHE_LOCK:
        _PROFILE_LIST_CACHE.pop(cache_key, None)
    return parsed_epoch


@dataclass(frozen=True, slots=True)
class DesktopAgyAccountStatus:
    """Read-only comparison of Desktop `Antigravity.app` login against saved CLI `agy` profiles."""

    signed_in: bool
    identity: str
    fingerprint: str
    matched_profile_id: str | None = None
    matched_label: str = ""
    is_active_in_cli: bool = False


def inspect_local_harness_account(
    harness_key: str, *, profile_id: str | None = None, home: Path | None = None
) -> LocalHarnessAccountSnapshot:
    """Inspect CLI installation and credential state for `profile_id` (or active profile) in `<3ms`."""
    normalized = normalize_budget_harness_key(harness_key)
    cli_installed = resolve_harness_cli_installed(normalized, home=home)
    effective_id = resolve_effective_profile_id(normalized, profile_id, home)
    if effective_id == SIGNED_OUT_PROFILE_ID:
        return LocalHarnessAccountSnapshot(
            normalized, cli_installed, False, False, False, "", SIGNED_OUT_PROFILE_ID
        )
    config_dir = resolve_profile_config_dir(normalized, effective_id, home=home)
    info = inspect_profile_directory(
        normalized, config_dir, is_default=(effective_id == "default"), home=home
    )
    signed_in = (
        (cli_installed and info.signed_in)
        if normalized in ("antigravity", "pi")
        else info.signed_in
    )
    explicit_label = str(
        (read_json_object(config_dir / PROFILE_METADATA_FILENAME) or {}).get("label") or ""
    ).strip()
    if "@" in info.identity:
        label = info.identity
    elif effective_id != "default" and signed_in:
        label = explicit_label or info.identity or effective_id
    else:
        label = info.identity
    return LocalHarnessAccountSnapshot(
        normalized,
        cli_installed,
        signed_in,
        info.has_oauth,
        info.has_api_key,
        label if signed_in else "",
        effective_id,
    )


def account_key(harness: str, *, profile_id: str | None = None, home: Path | None = None) -> str:
    """Return a SHA-256 cache digest for the active or specified profile's OAuth credentials."""
    normalized = normalize_budget_harness_key(harness)
    if normalized not in ("antigravity", "codex", "claude") or not resolve_harness_cli_installed(
        normalized, home=home
    ):
        return ""
    effective_id = resolve_effective_profile_id(normalized, profile_id, home)
    if effective_id == SIGNED_OUT_PROFILE_ID:
        return ""
    config_dir = resolve_profile_config_dir(normalized, effective_id, home=home)
    info = inspect_profile_directory(
        normalized, config_dir, is_default=(effective_id == "default"), home=home
    )
    return sha256(info.quota_account_seed.encode()).hexdigest() if info.quota_account_seed else ""


def _quota_key_from_seed(normalized: str, quota_seed: str) -> str:
    """Compute the SHA-256 `AccountQuota.account` digest directly from `quota_account_seed`."""
    if normalized not in ("antigravity", "codex", "claude") or not quota_seed:
        return ""
    return sha256(quota_seed.encode()).hexdigest()


def _stat_pair(path: Path) -> tuple[int, int]:
    """Return `(st_mtime_ns, st_size)` for `path`, or `(0, 0)` when absent."""
    try:
        st = path.stat()
    except OSError:
        return (0, 0)
    return (st.st_mtime_ns, st.st_size)


def _profile_dir_watched_files(
    normalized: str,
    config_dir: Path,
    *,
    resolved_home: Path,
    is_default: bool,
) -> tuple[Path, ...]:
    """Return credential and metadata files whose `stat` governs `inspect_profile_directory`."""
    if normalized == "antigravity":
        return (
            config_dir / AGY_FILE_TOKEN_FILENAME,
            config_dir / AGY_UNIFIED_TOKEN_FILENAME,
            config_dir / "cli.log",
            config_dir / "log",
            config_dir / "antigravity_state.pbtxt",
        )
    if normalized == "codex":
        return (config_dir / "auth.json",)
    if normalized == "claude":
        return (
            claude_account_file_for_dir(
                resolved_home, profile_dir=config_dir, is_default=is_default
            ),
            config_dir / "settings.json",
        )
    return (config_dir / "auth.json", config_dir / "settings.json")


def _build_profile_list_signature(
    normalized: str,
    *,
    home: Path | None,
) -> tuple[object, ...]:
    """Build a lightweight stat + ambient-env signature for `list_account_profiles`."""
    resolved_home = resolve_host_home(home)
    state_root = state_root_for_home(home)
    acct_root = state_root / "account_profiles" / normalized
    default_dir = default_harness_config_dir(normalized, home=home)
    profiles_dir = isolated_profiles_directory(normalized, home=home)

    env_keys: tuple[str, ...]
    if normalized == "antigravity":
        env_keys = (
            "AGY_ADC_AUTH",
            "GEMINI_API_KEY",
            "GEMINI_API_KEYS",
            AGY_MEMBERSHIP_LEDGER_ENV_VAR,
        )
    elif normalized == "codex":
        env_keys = ("CODEX_HOME", "OPENAI_API_KEY")
    elif normalized == "claude":
        env_keys = ("CLAUDE_CONFIG_DIR", *CLAUDE_GATEWAY_VARS, *CLAUDE_CLOUD_FLAGS)
    else:
        env_keys = ("PI_CODING_AGENT_DIR", *PI_AMBIENT_KEY_ENV_VARS)
    if (dir_var := HARNESS_DIR_ENV_VAR.get(normalized)) and dir_var not in env_keys:
        env_keys = (dir_var, *env_keys)

    sig_parts: list[object] = [
        str(state_root),
        tuple((k, os.environ.get(k, "")) for k in env_keys),
        _stat_pair(acct_root / "active.json"),
        _stat_pair(acct_root / "quota_state.json"),
        _stat_pair(acct_root / DEFAULT_PROFILE_METADATA_FILENAME),
        _stat_pair(profiles_dir),
    ]
    if normalized == "antigravity":
        sig_parts.append(_stat_pair(state_root / "agy_headless_auth.json"))
        sig_parts.append(_stat_pair(state_root / AUTH_PROBE_CACHE_FILENAME))
        sig_parts.append(_stat_pair(resolve_agy_membership_ledger_path(home=home)))
    for watched in _profile_dir_watched_files(
        normalized, default_dir, resolved_home=resolved_home, is_default=True
    ):
        sig_parts.append(_stat_pair(watched))

    if profiles_dir.is_dir():
        with suppress(OSError):
            for entry_dir in sorted(profiles_dir.iterdir()):
                if not entry_dir.is_dir() or entry_dir.name.startswith("."):
                    continue
                meta_sig = _stat_pair(entry_dir / PROFILE_METADATA_FILENAME)
                if meta_sig == (0, 0):
                    continue
                entry_sigs = [
                    _stat_pair(w)
                    for w in _profile_dir_watched_files(
                        normalized, entry_dir, resolved_home=resolved_home, is_default=False
                    )
                ]
                sig_parts.append((entry_dir.name, meta_sig, tuple(entry_sigs)))
    return tuple(sig_parts)


def list_account_profiles(
    harness_key: str, *, home: Path | None = None, now: float | None = None
) -> tuple[SavedAccountProfile, ...]:
    """List deduplicated promoted profiles (`default` + promoted isolated profiles) for `harness_key`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return ()
    base_now = time.time() if now is None else now
    resolved_home = resolve_host_home(home)
    cache_key = (normalized, str(resolved_home))
    signature = _build_profile_list_signature(normalized, home=home)
    if now is None:
        with _PROFILE_LIST_CACHE_LOCK:
            cached = _PROFILE_LIST_CACHE.get(cache_key)
            if cached is not None:
                cached_sig, cached_at, earliest_expiry, cached_profiles = cached
                if (
                    cached_sig == signature
                    and base_now >= cached_at
                    and (earliest_expiry is None or base_now < earliest_expiry)
                ):
                    _PROFILE_LIST_CACHE.move_to_end(cache_key)
                    return cached_profiles

    active_id = active_account_profile_id(normalized, home=home)
    default_dir = default_harness_config_dir(normalized, home=home)
    default_info = inspect_profile_directory(normalized, default_dir, is_default=True, home=home)
    ledger_expiries = (
        _read_agy_membership_ledger_expiries(home=home) if normalized == "antigravity" else {}
    )

    isolated: list[tuple[SavedAccountProfile, str]] = []
    if (profiles_dir := isolated_profiles_directory(normalized, home=home)).is_dir():
        for entry_dir in sorted(profiles_dir.iterdir()):
            if (
                not entry_dir.is_dir()
                or entry_dir.name.startswith(".")
                or not is_promoted_profile_dir(entry_dir)
            ):
                continue
            resolved_entry = entry_dir.resolve()
            info = inspect_profile_directory(
                normalized, resolved_entry, is_default=False, home=home
            )
            if not info.signed_in or (normalized in ("codex", "pi") and not info.has_oauth):
                continue
            metadata = read_json_object(resolved_entry / PROFILE_METADATA_FILENAME) or {}
            raw_saved = metadata.get("saved_at")
            saved_at = (
                float(raw_saved)
                if isinstance(raw_saved, int | float) and not isinstance(raw_saved, bool)
                else 0.0
            )
            label = str(metadata.get("label") or info.identity or entry_dir.name).strip()
            exhausted = profile_exhausted_models(
                normalized, entry_dir.name, now=base_now, home=home
            )
            profile = SavedAccountProfile(
                normalized,
                entry_dir.name,
                label,
                saved_at,
                active_id == entry_dir.name,
                resolved_entry,
                exhausted,
                info.fingerprint,
                _quota_key_from_seed(normalized, info.quota_account_seed),
                _resolve_profile_subscription_expiry(
                    metadata,
                    emails=(label, info.identity),
                    ledger_expiries=ledger_expiries,
                ),
                info.credential_digests,
            )
            isolated.append((profile, info.fingerprint))

    if normalized == "pi":
        isolated.sort(
            key=lambda pair: (
                0
                if pair[0].config_directory is not None
                and "google-ai-ultra"
                in configured_pi_providers(pair[0].config_directory, include_ambient=False)
                else 1,
                pair[0].profile_id,
            )
        )

    results: list[SavedAccountProfile] = []
    matching_profiles = [
        profile
        for profile, fingerprint in isolated
        if default_info.fingerprint and fingerprint == default_info.fingerprint
    ]
    shared_exhaustion = merge_exhausted_models(
        profile_exhausted_models(normalized, "default", now=base_now, home=home),
        *(profile.exhausted_models for profile in matching_profiles),
    )
    duplicate_profile = matching_profiles[0] if matching_profiles else None
    default_metadata = read_json_object(
        _default_profile_metadata_path(normalized, home=home)
    )
    matching_metas = [
        read_json_object(profile.config_directory / PROFILE_METADATA_FILENAME)
        for profile in matching_profiles
        if profile.config_directory is not None
    ]
    twin_suppressed = (
        _is_metadata_auto_renew(default_metadata)
        or _has_explicit_expiry_clear(default_metadata)
        or any(
            _is_metadata_auto_renew(meta) or _has_explicit_expiry_clear(meta)
            for meta in matching_metas
        )
    )
    default_emails = (
        default_info.identity,
        *(profile.label for profile in matching_profiles),
    )
    default_expiry = (
        None
        if twin_suppressed
        else _merge_subscription_expiry(
            _resolve_profile_subscription_expiry(
                default_metadata,
                emails=default_emails,
                ledger_expiries=ledger_expiries,
            ),
            *(profile.subscription_expires_at for profile in matching_profiles),
        )
    )
    default_quota_key = _quota_key_from_seed(normalized, default_info.quota_account_seed) or (
        duplicate_profile.quota_account_key if duplicate_profile is not None else ""
    )
    shared_digests: frozenset[str] = default_info.credential_digests.union(
        *(profile.credential_digests for profile in matching_profiles)
    )
    # Never silently mix an API-key-only `default` directory into an active OAuth subscription pool
    # for Codex or Pi; pay-as-you-go API keys require explicit binding (`api_keys.json` or sole default).
    default_allowed_in_pool = default_info.signed_in and not (
        normalized in ("codex", "pi") and not default_info.has_oauth and bool(isolated)
    )
    if default_allowed_in_pool and (duplicate_profile is None or active_id == "default"):
        label = (
            duplicate_profile.label
            if duplicate_profile and duplicate_profile.label
            else (default_info.identity or "default")
        )
        results.append(
            SavedAccountProfile(
                normalized,
                "default",
                label,
                0.0,
                active_id == "default",
                default_dir,
                shared_exhaustion,
                default_info.fingerprint,
                default_quota_key,
                default_expiry,
                shared_digests,
            )
        )
    for profile, fingerprint in isolated:
        same_as_default = bool(default_info.fingerprint and fingerprint == default_info.fingerprint)
        if not (active_id == "default" and default_info.signed_in and same_as_default):
            results.append(
                replace(
                    profile,
                    exhausted_models=shared_exhaustion,
                    quota_account_key=profile.quota_account_key or default_quota_key,
                    subscription_expires_at=default_expiry,
                    credential_digests=shared_digests,
                )
                if same_as_default
                else profile
            )

    final_profiles = tuple(results)
    if now is None:
        future_resets = [
            reset_ts
            for prof in final_profiles
            for _, reset_ts in prof.exhausted_models
            if reset_ts is not None and reset_ts > base_now
        ]
        earliest_expiry = min(future_resets) if future_resets else None
        with _PROFILE_LIST_CACHE_LOCK:
            _PROFILE_LIST_CACHE[cache_key] = (
                signature,
                base_now,
                earliest_expiry,
                final_profiles,
            )
            _PROFILE_LIST_CACHE.move_to_end(cache_key)
            while len(_PROFILE_LIST_CACHE) > _MAX_PROFILE_LIST_CACHE_ENTRIES:
                _PROFILE_LIST_CACHE.popitem(last=False)
    return final_profiles


def pi_profile_model_tier(profile: SavedAccountProfile, target_model: str | None) -> int | None:
    """Rank Pi profile compatibility strictly isolating OAuth subscriptions from pay-as-you-go API keys.

    Returns `0` when the profile supports the requested provider (`google-ai-ultra` OAuth for
    subscription Gemini slugs, or exact explicit provider match) and `None` otherwise. Never falls
    back from `google-ai-ultra` subscription models to a pay-as-you-go `google` API key profile.
    """
    if profile.config_directory is None:
        return 0
    providers = configured_pi_providers(
        profile.config_directory,
        include_ambient=(profile.profile_id == "default"),
    )
    if not providers:
        return 0
    raw = (target_model or "").strip()
    is_bare_gemini = False
    settings_default_provider = ""
    if "/" in raw:
        requested_provider = raw.split("/", 1)[0].strip().lower()
    elif raw.lower().startswith("gemini"):
        requested_provider = "google-ai-ultra"
        is_bare_gemini = True
        settings = read_json_object(profile.config_directory / "settings.json") or {}
        settings_default_provider = str(settings.get("defaultProvider") or "").strip().lower()
    elif not raw:
        settings = read_json_object(profile.config_directory / "settings.json") or {}
        requested_provider = str(settings.get("defaultProvider") or "").strip().lower()
    else:
        requested_provider = ""

    if requested_provider == "google-ai-ultra":
        if "google-ai-ultra" in providers:
            return 0
        if (
            is_bare_gemini
            and profile.profile_id == "default"
            and settings_default_provider == "google"
            and "google" in providers
        ):
            return 0
        return None
    if requested_provider == "google":
        return 0 if "google" in providers else None
    if requested_provider:
        return 0 if requested_provider in providers else None
    return 0 if "google-ai-ultra" in providers else (0 if profile.profile_id == "default" else 1)


def earliest_profile_quota_reset(
    harness_key: str,
    *,
    model: str | None = None,
    candidate_models: Sequence[str | None] | None = None,
    max_exhausted_at: float | None = None,
    profile_ids: Collection[str] | None = None,
    home: Path | None = None,
) -> tuple[str, float] | None:
    """Return `(profile_id, earliest_resets_at)` across signed-in profiles unlocking a target model."""
    normalized = normalize_budget_harness_key(harness_key)
    cutoff = max_exhausted_at if max_exhausted_at is not None else 0.0
    allowed_ids = (
        {pid.strip() for pid in profile_ids if pid and pid.strip()}
        if profile_ids is not None
        else None
    )
    profile_entries = (
        [
            (profile.profile_id, profile.exhausted_models)
            for profile in list_account_profiles(normalized, home=home, now=cutoff)
            if allowed_ids is None or profile.profile_id in allowed_ids
        ]
        if normalized in ISOLATED_PROFILE_HARNESSES
        else [("default", profile_exhausted_models(normalized, "default", now=cutoff, home=home))]
    )
    models_to_check = tuple(candidate_models) if candidate_models else (model,)
    best: tuple[str, float] | None = None
    for profile_id, exhausted_models in profile_entries:
        for target_model in models_to_check:
            matching = [
                reset
                for recorded_key, reset in exhausted_models
                if harness_model_matches_quota_key(
                    normalized,
                    target_model,
                    recorded_key,
                    profile_id=profile_id,
                    home=home,
                )
            ]
            if matching and all(reset is not None for reset in matching):
                block_until = max(reset for reset in matching if reset is not None)
                if best is None or block_until < best[1]:
                    best = (profile_id, block_until)
    return best


def inspect_desktop_agy_account(
    *,
    home: Path | None = None,
    now: float | None = None,
) -> DesktopAgyAccountStatus:
    """Inspect Desktop `Antigravity.app`'s live OAuth login read-only against saved CLI profiles.

    Reads the unified Desktop OAuth payload via `read_desktop_agy_oauth_payload` (macOS Keychain
    `-s gemini -a antigravity-unified` on host runs, falling back to `antigravity-oauth-token-unified`).
    Called strictly for UI display and one-click import/switch discovery without mutating `active.json`
    or participating in `active_account_profile_stamp`.
    """
    payload = read_desktop_agy_oauth_payload(home=home, use_cache=True)
    if payload is None:
        return DesktopAgyAccountStatus(False, "", "")
    _, token_data = payload
    has_oauth, email, access_token, refresh_token = parse_agy_oauth_token_dict(token_data)
    if not has_oauth:
        return DesktopAgyAccountStatus(False, "", "")
    fingerprint, _ = compute_agy_oauth_digest(email, refresh_token, access_token)
    match_digests = compute_agy_oauth_match_digests(email, refresh_token, access_token)
    profiles = list_account_profiles("antigravity", home=home, now=now)
    email_lower = email.strip().lower() if "@" in email else ""
    matched = next(
        (
            profile
            for profile in profiles
            if matches_agy_desktop_identity(
                profile_fingerprint=profile.fingerprint,
                profile_label=profile.label,
                profile_credential_digests=profile.credential_digests,
                desktop_fingerprint=fingerprint,
                desktop_email_lower=email_lower,
                desktop_match_digests=match_digests,
            )
        ),
        None,
    )
    identity = email or (matched.label if matched is not None else "Desktop OAuth")
    return DesktopAgyAccountStatus(
        signed_in=True,
        identity=identity,
        fingerprint=fingerprint,
        matched_profile_id=matched.profile_id if matched is not None else None,
        matched_label=matched.label if matched is not None else "",
        is_active_in_cli=bool(matched is not None and matched.is_active),
    )


def import_desktop_agy_account(
    *,
    activate: bool = True,
    custom_label: str | None = None,
    home: Path | None = None,
) -> SavedAccountProfile | None:
    """Import or sync Desktop `Antigravity.app`'s live OAuth credentials into an isolated CLI profile.

    Import lifecycle:
        read fresh Desktop OAuth payload (macOS Keychain `antigravity-unified`, fallback `unified` file)
          +-- matching `default` profile --> pin `antigravity-oauth-token` on `default` (optional activate)
          +-- matching isolated profile  --> refresh its `antigravity-oauth-token` (optional activate)
          +-> brand-new Desktop account  --> allocate isolated `acct-<hex>` dir, write `0o600`
                                             `antigravity-oauth-token`, and promote `.forersi-profile.json`
    """
    payload = read_desktop_agy_oauth_payload(home=home, use_cache=False)
    if payload is None:
        return None
    unified_bytes, token_data = payload
    has_oauth, email, access_token, refresh_token = parse_agy_oauth_token_dict(token_data)
    if not has_oauth:
        return None

    default_dir = default_harness_config_dir("antigravity", home=home)
    fingerprint, _ = compute_agy_oauth_digest(email, refresh_token, access_token)
    match_digests = compute_agy_oauth_match_digests(email, refresh_token, access_token)
    profiles = list_account_profiles("antigravity", home=home)
    email_lower = email.strip().lower() if "@" in email else ""
    matched = next(
        (
            profile
            for profile in profiles
            if matches_agy_desktop_identity(
                profile_fingerprint=profile.fingerprint,
                profile_label=profile.label,
                profile_credential_digests=profile.credential_digests,
                desktop_fingerprint=fingerprint,
                desktop_email_lower=email_lower,
                desktop_match_digests=match_digests,
            )
        ),
        None,
    )
    if matched is not None:
        target_dir = default_dir if matched.profile_id == "default" else matched.config_directory
        if target_dir is not None:
            try:
                write_private_bytes(target_dir / AGY_FILE_TOKEN_FILENAME, unified_bytes)
            except OSError:
                return None
        clear_profile_quota_exhaustion(
            "antigravity",
            matched.profile_id,
            exact_key="*",
            home=home,
        )
        if activate and not activate_account_profile("antigravity", matched.profile_id, home=home):
            return None
        refreshed = list_account_profiles("antigravity", home=home)
        return next(
            (item for item in refreshed if item.profile_id == matched.profile_id),
            matched,
        )

    staging_dir = prepare_staged_login_directory("antigravity", home=home)
    try:
        write_private_bytes(staging_dir / AGY_FILE_TOKEN_FILENAME, unified_bytes)
    except OSError:
        remove_isolated_profile_storage("antigravity", staging_dir, home=home)
        return None
    resolved_label = (custom_label or "").strip() or (email if "@" in email else None)
    return finalize_staged_account_profile(
        "antigravity",
        staging_dir,
        custom_label=resolved_label,
        activate=activate,
        home=home,
    )


def finalize_staged_account_profile(
    harness_key: str,
    staging_dir: Path,
    *,
    custom_label: str | None = None,
    activate: bool = True,
    home: Path | None = None,
) -> SavedAccountProfile | None:
    """Promote `staging_dir` in place without renaming it, preserving OS Keychain path hashes."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or not staging_dir.is_dir():
        remove_isolated_profile_storage(normalized, staging_dir, home=home)
        return None
    final_dir = staging_dir.resolve()
    staged_info = inspect_profile_directory(normalized, final_dir, is_default=False, home=home)
    if not staged_info.signed_in:
        remove_isolated_profile_storage(normalized, final_dir, home=home)
        return None

    default_dir = default_harness_config_dir(normalized, home=home)
    default_info = inspect_profile_directory(normalized, default_dir, is_default=True, home=home)
    same_as_default = bool(
        default_info.signed_in
        and staged_info.fingerprint
        and staged_info.fingerprint == default_info.fingerprint
    )
    if same_as_default:
        clear_profile_quota_exhaustion(normalized, "default", home=home)

    profiles_dir = isolated_profiles_directory(normalized, home=home)
    profiles_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    explicit_custom = (custom_label or "").strip()
    matched_dir = (
        next(
            (
                entry_dir.resolve()
                for entry_dir in sorted(profiles_dir.iterdir())
                if entry_dir.is_dir()
                and entry_dir.resolve() != final_dir
                and is_promoted_profile_dir(entry_dir)
                and inspect_profile_directory(
                    normalized, entry_dir, is_default=False, home=home
                ).fingerprint
                == staged_info.fingerprint
            ),
            None,
        )
        if staged_info.fingerprint
        else None
    )
    if matched_dir is None and explicit_custom:
        target_label_key = explicit_custom.lower()
        matched_dir = next(
            (
                entry_dir.resolve()
                for entry_dir in sorted(profiles_dir.iterdir())
                if entry_dir.is_dir()
                and entry_dir.resolve() != final_dir
                and is_promoted_profile_dir(entry_dir)
                and str(
                    (read_json_object(entry_dir / PROFILE_METADATA_FILENAME) or {}).get("label")
                    or ""
                )
                .strip()
                .lower()
                == target_label_key
            ),
            None,
        )

    prior_metadata = (
        read_json_object(matched_dir / PROFILE_METADATA_FILENAME) or {} if matched_dir else {}
    )
    prior_label = str(prior_metadata.get("label") or "").strip()
    prior_expiry_raw = next(
        (
            prior_metadata[key]
            for key in _SUBSCRIPTION_EXPIRY_METADATA_KEYS
            if prior_metadata.get(key) is not None
        ),
        None,
    )
    prior_auto_renew = prior_metadata.get("auto_renew")
    was_matched_active = (
        matched_dir is not None
        and active_account_profile_id(normalized, home=home) == matched_dir.name
    )
    if matched_dir is not None:
        clear_profile_quota_exhaustion(normalized, matched_dir.name, home=home)
        remove_isolated_profile_storage(normalized, matched_dir, home=home)

    now = time.time()
    promoted_dirs = [
        entry
        for entry in sorted(profiles_dir.iterdir())
        if entry.is_dir() and entry.resolve() != final_dir and is_promoted_profile_dir(entry)
    ]
    count = len(promoted_dirs)
    label = explicit_custom or prior_label or staged_info.identity or f"acct-{count + 1}"
    label = f"acct-{count + 1}" if label in ("account", "chatgpt") else label
    if not explicit_custom and not prior_label and "@" not in label:
        existing_labels = {
            str(
                (read_json_object(entry / PROFILE_METADATA_FILENAME) or {}).get("label") or ""
            ).strip()
            for entry in promoted_dirs
        }
        if default_info.signed_in and not same_as_default and default_info.identity:
            existing_labels.add(default_info.identity)
        if label in existing_labels:
            suffix = 2
            while f"{label}-{suffix}" in existing_labels:
                suffix += 1
            label = f"{label}-{suffix}"
    profile_id = final_dir.name

    metadata: dict[str, object] = {"profile_id": profile_id, "label": label, "saved_at": now}
    if prior_expiry_raw is not None:
        metadata["subscription_expires_at"] = prior_expiry_raw
    if prior_auto_renew is not None:
        metadata["auto_renew"] = prior_auto_renew
    write_private_text(
        final_dir / PROFILE_METADATA_FILENAME,
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
    )
    sync_isolated_profile_links(normalized, final_dir, default_dir)
    clear_profile_quota_exhaustion(normalized, profile_id, home=home)
    should_activate = activate or was_matched_active
    if should_activate:
        write_active_profile_marker(normalized, profile_id, home=home)
    return SavedAccountProfile(
        normalized,
        profile_id,
        label,
        now,
        should_activate,
        final_dir,
        (),
        staged_info.fingerprint,
        _quota_key_from_seed(normalized, staged_info.quota_account_seed),
        _read_profile_subscription_expiry(metadata),
        staged_info.credential_digests,
    )


def activate_account_profile(
    harness_key: str, profile_id: str, *, home: Path | None = None
) -> bool:
    """Switch `active.json` to `profile_id` without overwriting any host global `auth.json`."""
    normalized = normalize_budget_harness_key(harness_key)
    clean_id = profile_id.strip()
    if (
        normalized not in ISOLATED_PROFILE_HARNESSES
        or not clean_id
        or clean_id == SIGNED_OUT_PROFILE_ID
    ):
        return False
    default_dir = default_harness_config_dir(normalized, home=home)
    if clean_id == "default":
        if not inspect_profile_directory(
            normalized, default_dir, is_default=True, home=home
        ).signed_in:
            return False
    else:
        target_dir = isolated_profiles_directory(normalized, home=home) / clean_id
        if not is_promoted_profile_dir(target_dir):
            return False
        resolved_target = target_dir.resolve()
        sync_isolated_profile_links(normalized, resolved_target, default_dir)
        if not inspect_profile_directory(
            normalized, resolved_target, is_default=False, home=home
        ).signed_in:
            return False
    write_active_profile_marker(normalized, clean_id, home=home)
    return True


def delete_account_profile(harness_key: str, profile_id: str, *, home: Path | None = None) -> bool:
    """Delete an isolated profile directory (`profile_id != 'default'`) without touching host files."""
    normalized = normalize_budget_harness_key(harness_key)
    clean_id = profile_id.strip()
    if normalized not in ISOLATED_PROFILE_HARNESSES or clean_id in (
        "",
        "default",
        SIGNED_OUT_PROFILE_ID,
    ):
        return False
    if not (target_dir := isolated_profiles_directory(normalized, home=home) / clean_id).is_dir():
        return False
    was_active = active_account_profile_id(normalized, home=home) == clean_id
    remove_isolated_profile_storage(normalized, target_dir, home=home)
    clear_profile_quota_exhaustion(normalized, clean_id, home=home)
    if was_active:
        remaining = list_account_profiles(normalized, home=home)
        write_active_profile_marker(
            normalized,
            remaining[0].profile_id if remaining else SIGNED_OUT_PROFILE_ID,
            home=home,
        )
    return True


def sign_out_active_profile(harness_key: str, *, home: Path | None = None) -> bool:
    """Detach ForeRSI from the active profile, deleting isolated dirs while leaving host `default` intact."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return False
    if (active_id := active_account_profile_id(normalized, home=home)) == SIGNED_OUT_PROFILE_ID:
        return False
    if active_id != "default":
        return delete_account_profile(normalized, active_id, home=home)
    clear_profile_quota_exhaustion(normalized, "default", home=home)
    remaining = [
        profile
        for profile in list_account_profiles(normalized, home=home)
        if profile.profile_id != "default"
    ]
    write_active_profile_marker(
        normalized,
        remaining[0].profile_id if remaining else SIGNED_OUT_PROFILE_ID,
        home=home,
    )
    return True
