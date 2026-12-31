# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner turn sender attribution ledger for human-facing transcript replay views.

Keeps model-facing prompts 100% free of mechanical speaker prefixes (`Workflow:`, `coordinator:`)
while allowing human-facing member transcript panes (`saved_transcript.py`, `transcript_view.py`)
to display exact speaker labels:
  - Write side (`BaseAgent` dispatchers): `init_turn_senders_ledger` creates
    `<session>/runtime/turn_senders/` when live agents initialize, and
    `record_dispatched_turn_sender` appends `{fp, body_fp, sender}` recording both the full
    composed payload digest and the envelope-stripped step-body digest so Turn 1, compaction
    recovery, and task revisions sharing prepended headers never collide.
  - Read side (read-only transcript views): `load_turn_attribution_index` loads
    `TurnAttributionIndex` in `<1ms` without regex-guessing prose headers. Historical sessions
    created before `turn_senders/` existed report `resolve_speaker(...) -> None` so views degrade
    honestly without fabricating speaker names.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.agent_runtimes.usage.store import encode_member_stem, stat_sig
from forersi.config import WorkflowConfig
from forersi.utils.paths import append_unique_lines, exclusive_file_lock, write_private_text

__all__ = [
    "TURN_SENDERS_DIRNAME",
    "TurnAttributionIndex",
    "display_speaker_label",
    "extract_turn_step_body",
    "init_turn_senders_ledger",
    "load_turn_attribution_index",
    "record_dispatched_turn_sender",
    "turn_prompt_fingerprint",
]

TURN_SENDERS_DIRNAME = "turn_senders"
_ENTRY_MEMBERS_FILENAME = ".entry_members"
_TURN_1_VERIFICATION_MARKER = "Turn-1 disk reality check:"
_MAX_CACHED_ATTRIBUTION_INDICES = 256
_MAX_LEDGER_BYTES = 2 * 1024 * 1024
_MAX_LEDGER_ENTRIES = 16_384
_ATTRIBUTION_CACHE_LOCK = threading.Lock()
_ATTRIBUTION_CACHE: OrderedDict[
    tuple[Path, str],
    tuple[tuple[tuple[int, int] | None, tuple[int, int] | None], TurnAttributionIndex],
] = OrderedDict()


@dataclass(frozen=True, slots=True)
class TurnAttributionIndex:
    """Read-only lookup mapping normalized prompt digests to recorded turn senders."""

    has_ledger: bool
    is_operator_entry: bool
    by_fingerprint: Mapping[str, str]
    by_body_fingerprint: Mapping[str, str]
    signature_token: tuple[object, ...] = ()

    def cache_signature(self) -> tuple[object, ...]:
        """Return a stable lightweight cache key representing this attribution ledger snapshot."""
        if self.signature_token:
            return self.signature_token
        return (
            self.has_ledger,
            self.is_operator_entry,
            len(self.by_fingerprint),
            len(self.by_body_fingerprint),
        )

    def resolve_speaker(self, raw_text: str) -> str | None:
        """Return the recorded speaker identifier, `'you'` for direct entry input, or `None` on pre-ledger runs."""
        if not raw_text.strip():
            return "workflow" if self.has_ledger else None

        fp = turn_prompt_fingerprint(raw_text)
        if fp and fp in self.by_fingerprint:
            return self.by_fingerprint[fp]

        body_fp = turn_prompt_fingerprint(extract_turn_step_body(raw_text))
        if body_fp and body_fp in self.by_body_fingerprint:
            return self.by_body_fingerprint[body_fp]

        if not self.has_ledger:
            return None
        if self.is_operator_entry:
            return "you"
        return "workflow"


def turn_prompt_fingerprint(raw_text: str) -> str:
    """Compute a whitespace-normalized digest linking dispatched prompts to UI speaker labels."""
    normalized = " ".join(raw_text.strip().split())
    if not normalized:
        return ""
    return hashlib.blake2s(
        normalized.encode("utf-8", errors="replace"),
        digest_size=10,
    ).hexdigest()


def extract_turn_step_body(raw_text: str) -> str:
    """Strip canonical injected blocks, trailing working registers, and legacy handoff headers."""
    from forersi.agent_runtimes.usage.transcript_heritage import strip_injected_prompt_wrappers

    body = strip_injected_prompt_wrappers(raw_text)
    if not body:
        return ""

    if _TURN_1_VERIFICATION_MARKER in body:
        marker_pos = body.rfind(_TURN_1_VERIFICATION_MARKER)
        after_marker = body[marker_pos:]
        split_parts = after_marker.split("\n\n", 1)
        if len(split_parts) == 2 and split_parts[1].strip():
            body = split_parts[1].strip()

    return body


def init_turn_senders_ledger(
    session_directory: Path,
    *,
    entry_member: tuple[str, str] | None = None,
) -> None:
    """Ensure `<session>/runtime/turn_senders/` exists and record any operator-owned entry member."""
    senders_dir = (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / TURN_SENDERS_DIRNAME
    )
    with suppress(OSError, TimeoutError):
        senders_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if entry_member is not None:
            stem = encode_member_stem(entry_member[0], entry_member[1])
            entry_file = senders_dir / _ENTRY_MEMBERS_FILENAME
            lock_file = senders_dir / f".{_ENTRY_MEMBERS_FILENAME}.lock"
            with exclusive_file_lock(lock_file):
                append_unique_lines(entry_file, (stem,))


def _write_all_append(path: Path, data: bytes) -> None:
    """Append all bytes of `data` to `path` using a write-all loop under the caller's lock."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError(f"Short write appending to {path}")
            view = view[written:]
    finally:
        os.close(fd)


def _compact_turn_sender_ledger(target: Path, new_payload: Mapping[str, str]) -> None:
    """Deduplicate and bound an oversized `<member>.jsonl` ledger without dropping recent attribution."""
    deduped: OrderedDict[tuple[str, str, str], dict[str, str]] = OrderedDict()
    if target.is_file():
        for raw_line in target.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            with suppress(ValueError):
                parsed = json.loads(stripped)
                if isinstance(parsed, Mapping):
                    sender = str(parsed.get("sender") or "").strip()
                    fp = str(parsed.get("fp") or "").strip()
                    if not sender or not fp:
                        continue
                    body_fp = str(parsed.get("body_fp") or "").strip()
                    stripped_fp = str(parsed.get("stripped_fp") or "").strip()
                    row_obj: dict[str, str] = {"fp": fp, "body_fp": body_fp, "sender": sender}
                    if stripped_fp and stripped_fp != body_fp:
                        row_obj["stripped_fp"] = stripped_fp
                    key = (fp, body_fp, stripped_fp)
                    deduped[key] = row_obj
                    deduped.move_to_end(key)
    new_key = (
        str(new_payload.get("fp") or ""),
        str(new_payload.get("body_fp") or ""),
        str(new_payload.get("stripped_fp") or ""),
    )
    deduped[new_key] = dict(new_payload)
    deduped.move_to_end(new_key)
    while len(deduped) > _MAX_LEDGER_ENTRIES:
        deduped.popitem(last=False)
    serialized = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in deduped.values())
    write_private_text(target, serialized)


def record_dispatched_turn_sender(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    prompt_text: str,
    sender: str,
    *,
    step_text: str | None = None,
) -> None:
    """Append `{fp, body_fp, stripped_fp, sender}` under `<session>/runtime/turn_senders/<member>.jsonl`."""
    fp = turn_prompt_fingerprint(prompt_text)
    if not fp:
        return
    clean_sender = sender.strip() or "workflow"
    stripped_fp = turn_prompt_fingerprint(extract_turn_step_body(prompt_text))
    body_source = (
        extract_turn_step_body(step_text)
        if (step_text is not None and step_text.strip())
        else extract_turn_step_body(prompt_text)
    )
    body_fp = turn_prompt_fingerprint(body_source) or stripped_fp
    payload: dict[str, str] = {
        "fp": fp,
        "body_fp": body_fp,
        "sender": clean_sender,
    }
    if stripped_fp and stripped_fp != body_fp:
        payload["stripped_fp"] = stripped_fp

    senders_dir = (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / TURN_SENDERS_DIRNAME
    )
    target = senders_dir / f"{encode_member_stem(workgroup_name, agent_name)}.jsonl"
    lock_file = senders_dir / f".{target.name}.lock"
    row_bytes = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    with suppress(OSError, TimeoutError):
        senders_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with exclusive_file_lock(lock_file):
            if target.is_file() and target.stat().st_size + len(row_bytes) > _MAX_LEDGER_BYTES:
                _compact_turn_sender_ledger(target, payload)
            else:
                _write_all_append(target, row_bytes)


def load_turn_attribution_index(
    session_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
) -> TurnAttributionIndex:
    """Load `TurnAttributionIndex` for `(workgroup_name, agent_name)` in `<1ms`."""
    member_stem = encode_member_stem(workgroup_name, agent_name)
    default_is_entry = workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME
    if session_directory is None:
        return TurnAttributionIndex(
            has_ledger=False,
            is_operator_entry=default_is_entry,
            by_fingerprint={},
            by_body_fingerprint={},
        )

    resolved_session = session_directory.resolve()
    senders_dir = resolved_session / WorkflowConfig.RUNTIME_DIR_NAME / TURN_SENDERS_DIRNAME
    has_ledger = senders_dir.is_dir()
    entry_file = senders_dir / _ENTRY_MEMBERS_FILENAME
    ledger_path = senders_dir / f"{member_stem}.jsonl"
    entry_sig = stat_sig(entry_file)
    ledger_sig = stat_sig(ledger_path)
    combined_sig = (entry_sig, ledger_sig)
    cache_key = (resolved_session, member_stem)
    with _ATTRIBUTION_CACHE_LOCK:
        cached = _ATTRIBUTION_CACHE.get(cache_key)
        if cached is not None and cached[0] == combined_sig and has_ledger == cached[1].has_ledger:
            _ATTRIBUTION_CACHE.move_to_end(cache_key)
            return cached[1]

    if entry_sig is not None:
        with suppress(OSError):
            entry_stems = {
                ln.strip()
                for ln in entry_file.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            }
            is_entry = member_stem in entry_stems if entry_stems else default_is_entry
    else:
        is_entry = default_is_entry
    by_fp: dict[str, str] = {}
    by_body_fp: dict[str, str] = {}
    if ledger_sig is not None:
        with suppress(OSError):
            for raw_line in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                with suppress(ValueError):
                    parsed = json.loads(stripped)
                    if isinstance(parsed, Mapping):
                        sender = str(parsed.get("sender") or "").strip()
                        if not sender:
                            continue
                        fp = str(parsed.get("fp") or "").strip()
                        if fp:
                            by_fp[fp] = sender
                        body_fp = str(parsed.get("body_fp") or "").strip()
                        stripped_fp = str(parsed.get("stripped_fp") or "").strip()
                        if body_fp:
                            by_body_fp[body_fp] = sender
                        if stripped_fp:
                            by_body_fp[stripped_fp] = sender

    built = TurnAttributionIndex(
        has_ledger=has_ledger,
        is_operator_entry=is_entry,
        by_fingerprint=by_fp,
        by_body_fingerprint=by_body_fp,
        signature_token=(has_ledger, is_entry, entry_sig, ledger_sig),
    )
    with _ATTRIBUTION_CACHE_LOCK:
        _ATTRIBUTION_CACHE[cache_key] = (combined_sig, built)
        _ATTRIBUTION_CACHE.move_to_end(cache_key)
        while len(_ATTRIBUTION_CACHE) > _MAX_CACHED_ATTRIBUTION_INDICES:
            _ATTRIBUTION_CACHE.popitem(last=False)
    return built


def display_speaker_label(raw_speaker: str | None, *, is_zh: bool) -> str:
    """Map a recorded speaker identifier (or `None` on pre-ledger transcripts) to a UI label."""
    if raw_speaker is None:
        return "输入" if is_zh else "Input"
    cleaned = raw_speaker.strip()
    short = cleaned.rsplit("/", 1)[-1].strip()
    short_low = short.lower()
    if short_low in ("", "workflow", "system", "host"):
        return "工作流" if is_zh else "Workflow"
    if short_low in ("you", "user", "operator", "human"):
        return "你" if is_zh else "You"
    return short
