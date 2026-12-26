# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Account profile listing, failover selection, promotion, activation, deletion, and sign-out."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

from forersi.utils.paths import write_private_bytes, write_private_text
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

from .inspection import (
    AGY_FILE_TOKEN_FILENAME,
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    LocalHarnessAccountSnapshot,
    compute_agy_oauth_digest,
    configured_pi_providers,
    default_harness_config_dir,
    inspect_profile_directory,
    parse_agy_oauth_token_dict,
    read_desktop_agy_oauth_payload,
    read_json_dict,
    resolve_harness_cli_installed,
)
from .provisioning import (
    PROFILE_METADATA_FILENAME,
    active_account_profile_id,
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
    merge_exhausted_models,
    models_match_quota_key,
    profile_exhausted_models,
)

__all__ = [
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
    "maybe_prefer_healthy_pi_oauth_profile",
    "select_healthy_backup_profile",
    "sign_out_active_profile",
]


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
        read_json_dict(config_dir / PROFILE_METADATA_FILENAME).get("label") or ""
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


def list_account_profiles(
    harness_key: str, *, home: Path | None = None, now: float | None = None
) -> tuple[SavedAccountProfile, ...]:
    """List deduplicated promoted profiles (`default` + promoted isolated profiles) for `harness_key`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return ()
    active_id = active_account_profile_id(normalized, home=home)
    default_dir = default_harness_config_dir(normalized, home=home)
    default_info = inspect_profile_directory(normalized, default_dir, is_default=True, home=home)

    isolated: list[tuple[SavedAccountProfile, str]] = []
    if (profiles_dir := isolated_profiles_directory(normalized)).is_dir():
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
            if not info.signed_in:
                continue
            metadata = read_json_dict(resolved_entry / PROFILE_METADATA_FILENAME)
            raw_saved = metadata.get("saved_at")
            saved_at = (
                float(raw_saved)
                if isinstance(raw_saved, int | float) and not isinstance(raw_saved, bool)
                else 0.0
            )
            label = str(metadata.get("label") or info.identity or entry_dir.name).strip()
            exhausted = profile_exhausted_models(normalized, entry_dir.name, now=now)
            profile = SavedAccountProfile(
                normalized,
                entry_dir.name,
                label,
                saved_at,
                active_id == entry_dir.name,
                resolved_entry,
                exhausted,
                info.fingerprint,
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
        profile_exhausted_models(normalized, "default", now=now),
        *(profile.exhausted_models for profile in matching_profiles),
    )
    duplicate_profile = matching_profiles[0] if matching_profiles else None
    if default_info.signed_in and (duplicate_profile is None or active_id == "default"):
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
            )
        )
    for profile, fingerprint in isolated:
        same_as_default = bool(default_info.fingerprint and fingerprint == default_info.fingerprint)
        if not (active_id == "default" and default_info.signed_in and same_as_default):
            results.append(
                replace(profile, exhausted_models=shared_exhaustion) if same_as_default else profile
            )
    return tuple(results)


def _pi_profile_model_tier(profile: SavedAccountProfile, target_model: str | None) -> int | None:
    """Rank Pi profile compatibility (`0` for `google-ai-ultra` OAuth / exact provider, `1` for `google` API key fallback, `None` when unsupported)."""
    if profile.config_directory is None:
        return 0
    providers = configured_pi_providers(
        profile.config_directory,
        include_ambient=(profile.profile_id == "default"),
    )
    if not providers:
        return 0
    raw = (target_model or "").strip()
    if "/" in raw:
        requested_provider = raw.split("/", 1)[0].strip().lower()
    elif raw.lower().startswith("gemini"):
        requested_provider = "google-ai-ultra"
    elif not raw:
        settings = read_json_dict(profile.config_directory / "settings.json")
        requested_provider = str(settings.get("defaultProvider") or "").strip().lower()
    else:
        requested_provider = ""

    if requested_provider in ("google-ai-ultra", "google"):
        if "google-ai-ultra" in providers:
            return 0
        if "google" in providers:
            return 1
        return None
    if requested_provider:
        return 0 if requested_provider in providers else None
    return 0 if "google-ai-ultra" in providers else 1


def select_healthy_backup_profile(
    harness_key: str,
    *,
    current_profile_id: str,
    model: str | None = None,
    candidate_models: Sequence[str | None] | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> SavedAccountProfile | None:
    """Return the highest-priority signed-in backup profile on `harness_key` able to run a target model."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return None
    models_to_check = tuple(candidate_models) if candidate_models else (model,)
    best: tuple[int, int, SavedAccountProfile] | None = None
    for idx, candidate in enumerate(list_account_profiles(normalized, home=home, now=now)):
        if candidate.profile_id == current_profile_id:
            continue
        candidate_tier: int | None = None
        for target in models_to_check:
            if any(models_match_quota_key(target, key) for key, _ in candidate.exhausted_models):
                continue
            tier = _pi_profile_model_tier(candidate, target) if normalized == "pi" else 0
            if tier is not None and (candidate_tier is None or tier < candidate_tier):
                candidate_tier = tier
        if candidate_tier is not None and (
            best is None or (candidate_tier, idx) < (best[0], best[1])
        ):
            best = (candidate_tier, idx, candidate)
    return best[2] if best is not None else None


def maybe_prefer_healthy_pi_oauth_profile(
    *,
    model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> str:
    """Prefer a healthy `google-ai-ultra` OAuth profile before falling back to `google` API Key profiles."""
    current_id = active_account_profile_id("pi", home=home)
    if current_id == SIGNED_OUT_PROFILE_ID:
        return current_id
    profiles = list_account_profiles("pi", home=home, now=now)
    current_profile = next((item for item in profiles if item.profile_id == current_id), None)
    current_exhausted = current_profile is None or any(
        models_match_quota_key(model, key) for key, _ in current_profile.exhausted_models
    )
    current_tier = (
        _pi_profile_model_tier(current_profile, model) if current_profile is not None else None
    )
    if not current_exhausted and current_tier == 0:
        return current_id
    backup = select_healthy_backup_profile(
        "pi",
        current_profile_id=current_id,
        model=model,
        home=home,
        now=now,
    )
    if backup is None:
        return current_id
    backup_tier = _pi_profile_model_tier(backup, model)
    if (
        current_exhausted or current_tier is None or (backup_tier == 0 and (current_tier or 0) > 0)
    ) and (activate_account_profile("pi", backup.profile_id, home=home)):
        return backup.profile_id
    return current_id


def earliest_profile_quota_reset(
    harness_key: str,
    *,
    model: str | None = None,
    candidate_models: Sequence[str | None] | None = None,
    max_exhausted_at: float | None = None,
    home: Path | None = None,
) -> tuple[str, float] | None:
    """Return `(profile_id, earliest_resets_at)` across signed-in profiles unlocking a target model."""
    normalized = normalize_budget_harness_key(harness_key)
    cutoff = max_exhausted_at if max_exhausted_at is not None else 0.0
    profile_entries = (
        [
            (profile.profile_id, profile.exhausted_models)
            for profile in list_account_profiles(normalized, home=home, now=cutoff)
        ]
        if normalized in ISOLATED_PROFILE_HARNESSES
        else [("default", profile_exhausted_models(normalized, "default", now=cutoff))]
    )
    models_to_check = tuple(candidate_models) if candidate_models else (model,)
    best: tuple[str, float] | None = None
    for profile_id, exhausted_models in profile_entries:
        for target_model in models_to_check:
            matching = [
                reset
                for recorded_key, reset in exhausted_models
                if models_match_quota_key(target_model, recorded_key)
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
    profiles = list_account_profiles("antigravity", home=home, now=now)
    email_lower = email.strip().lower() if "@" in email else ""
    matched = next(
        (
            profile
            for profile in profiles
            if (fingerprint and profile.fingerprint == fingerprint)
            or (email_lower and profile.label.strip().lower() == email_lower)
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
    profiles = list_account_profiles("antigravity", home=home)
    email_lower = email.strip().lower() if "@" in email else ""
    matched = next(
        (
            profile
            for profile in profiles
            if (fingerprint and profile.fingerprint == fingerprint)
            or (email_lower and profile.label.strip().lower() == email_lower)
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
        clear_profile_quota_exhaustion(normalized, "default")

    profiles_dir = isolated_profiles_directory(normalized)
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
                and str(read_json_dict(entry_dir / PROFILE_METADATA_FILENAME).get("label") or "")
                .strip()
                .lower()
                == target_label_key
            ),
            None,
        )

    prior_label = (
        str(read_json_dict(matched_dir / PROFILE_METADATA_FILENAME).get("label") or "").strip()
        if matched_dir
        else ""
    )
    was_matched_active = (
        matched_dir is not None
        and active_account_profile_id(normalized, home=home) == matched_dir.name
    )
    if matched_dir is not None:
        clear_profile_quota_exhaustion(normalized, matched_dir.name)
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
            str(read_json_dict(entry / PROFILE_METADATA_FILENAME).get("label") or "").strip()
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

    metadata = {"profile_id": profile_id, "label": label, "saved_at": now}
    write_private_text(
        final_dir / PROFILE_METADATA_FILENAME,
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
    )
    sync_isolated_profile_links(normalized, final_dir, default_dir)
    clear_profile_quota_exhaustion(normalized, profile_id)
    should_activate = activate or was_matched_active
    if should_activate:
        write_active_profile_marker(normalized, profile_id)
    return SavedAccountProfile(
        normalized,
        profile_id,
        label,
        now,
        should_activate,
        final_dir,
        (),
        staged_info.fingerprint,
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
        target_dir = isolated_profiles_directory(normalized) / clean_id
        if not is_promoted_profile_dir(target_dir):
            return False
        resolved_target = target_dir.resolve()
        sync_isolated_profile_links(normalized, resolved_target, default_dir)
        if not inspect_profile_directory(
            normalized, resolved_target, is_default=False, home=home
        ).signed_in:
            return False
    write_active_profile_marker(normalized, clean_id)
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
    if not (target_dir := isolated_profiles_directory(normalized) / clean_id).is_dir():
        return False
    was_active = active_account_profile_id(normalized, home=home) == clean_id
    remove_isolated_profile_storage(normalized, target_dir, home=home)
    clear_profile_quota_exhaustion(normalized, clean_id)
    if was_active:
        remaining = list_account_profiles(normalized, home=home)
        write_active_profile_marker(
            normalized, remaining[0].profile_id if remaining else SIGNED_OUT_PROFILE_ID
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
    clear_profile_quota_exhaustion(normalized, "default")
    remaining = [
        profile
        for profile in list_account_profiles(normalized, home=home)
        if profile.profile_id != "default"
    ]
    write_active_profile_marker(
        normalized, remaining[0].profile_id if remaining else SIGNED_OUT_PROFILE_ID
    )
    return True
