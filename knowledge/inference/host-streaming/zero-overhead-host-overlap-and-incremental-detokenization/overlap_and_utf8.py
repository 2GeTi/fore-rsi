# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""1-step future-token CPU-GPU overlap scheduler and O(1) UTF-8 + prefix + stop detokenizer.

Execution flow:
    simulate_overlapped_decode_loop    --> CPU prepares step t+1 with ping-pong negative future slots
                                       --> device resolve kernel substitutes concrete sampled IDs
                                       --> delayed EOS check trims 1 extra token with zero drift
    audit_future_token_bank_compaction --> exposes single-bank aliasing under batch slot compaction
    IncrementalUTF8Detokenizer         --> subword prefix window + UTF-8 tail + stop-prefix holdback
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "FutureBankAuditReport",
    "IncrementalUTF8Detokenizer",
    "OverlapTimelineReport",
    "audit_future_token_bank_compaction",
    "simulate_overlapped_decode_loop",
]


@dataclass(frozen=True, slots=True)
class OverlapTimelineReport:
    """Wall-clock latency and output equivalence comparing sync vs 1-step future-token overlap."""

    sync_wall_ms: float
    overlapped_wall_ms: float
    speedup_ratio: float
    gpu_utilization_sync: float
    gpu_utilization_overlap: float
    outputs_exact_match: bool


@dataclass(frozen=True, slots=True)
class FutureBankAuditReport:
    """Comparison of single-bank vs 2-bank ping-pong `future_token_map` under batch compaction."""

    single_bank_corrupted_count: int
    ping_pong_corrupted_count: int


@dataclass(slots=True)
class IncrementalUTF8Detokenizer:
    """O(1)-per-step byte-level BPE, SentencePiece prefix-window, and stop-holdback detokenizer.

    Preserves split multi-byte UTF-8 sequences (holding 1..3 trailing bytes), context-dependent
    subword leading spaces via a bounded suffix window (`context_window`), and multi-token stop
    sequences without flashing partial stop prefixes to streaming clients.
    """

    vocab_bytes: Mapping[int, bytes]
    subword_decoder: Callable[[Sequence[int]], bytes] | None = None
    stop_sequences: tuple[str, ...] = ()
    context_window: int = 6
    _pending_bytes: bytearray = field(default_factory=bytearray)
    _window_tokens: list[int] = field(default_factory=list)
    _window_emitted_bytes: int = 0
    _held_stop_text: str = ""
    _stopped: bool = False

    @property
    def stopped(self) -> bool:
        """Return True once any registered stop sequence has been matched and truncated."""
        return self._stopped

    def push_token(self, token_id: int) -> str:
        """Append `token_id` and emit newly completed text excluding held stop prefixes."""
        if self._stopped:
            return ""
        if token_id not in self.vocab_bytes:
            raise KeyError(f"Unknown token_id={token_id} in vocab_bytes.")

        if self.subword_decoder is not None:
            if len(self._window_tokens) >= self.context_window:
                dropped = self._window_tokens[:-2]
                dropped_len = len(self.subword_decoder(dropped))
                self._window_tokens = self._window_tokens[-2:]
                self._window_emitted_bytes = max(0, self._window_emitted_bytes - dropped_len)
            self._window_tokens.append(token_id)
            full_window_bytes = self.subword_decoder(self._window_tokens)
            new_raw = full_window_bytes[self._window_emitted_bytes :]
            self._window_emitted_bytes = len(full_window_bytes)
        else:
            new_raw = self.vocab_bytes[token_id]

        self._pending_bytes.extend(new_raw)
        safe_end = _find_complete_utf8_prefix_len(self._pending_bytes)
        if safe_end == 0:
            return ""
        ready_str = bytes(self._pending_bytes[:safe_end]).decode("utf-8", errors="replace")
        del self._pending_bytes[:safe_end]
        return self._apply_stop_holdback(ready_str)

    def flush_final(self) -> str:
        """Flush any held partial stop prefix and trailing bytes at stream EOS."""
        if self._stopped:
            self._pending_bytes.clear()
            self._held_stop_text = ""
            return ""
        tail = ""
        if self._pending_bytes:
            tail = bytes(self._pending_bytes).decode("utf-8", errors="replace")
            self._pending_bytes.clear()
        combined = self._held_stop_text + tail
        self._held_stop_text = ""
        if not self.stop_sequences:
            return combined
        emit, _held, hit = _split_stop_holdback(combined, self.stop_sequences, final_flush=True)
        if hit:
            self._stopped = True
        return emit

    def _apply_stop_holdback(self, chunk: str) -> str:
        if not self.stop_sequences:
            return chunk
        combined = self._held_stop_text + chunk
        emit, held, hit = _split_stop_holdback(combined, self.stop_sequences, final_flush=False)
        self._held_stop_text = held
        if hit:
            self._stopped = True
        return emit


def audit_future_token_bank_compaction(
    initial_tokens: Sequence[int],
    retire_slot_at_step0: int = 0,
) -> FutureBankAuditReport:
    """Contrast single-bank vs 2-bank ping-pong `future_token_map` when batch compaction shifts rows.

    When slot `retire_slot_at_step0` retires and active requests shift up by 1 row for step 2 while
    step 1 writes outputs into compacted indices `1..B-1`, a single flat bank overwrites unconsumed
    slot indices if concurrent streams/preparation overlap, whereas 2-bank ping-pong isolates banks.
    """
    batch_size = len(initial_tokens)
    if batch_size < 2 or not (0 <= retire_slot_at_step0 < batch_size):
        raise ValueError("Require batch_size >= 2 and valid retire_slot_at_step0.")

    step0_sampled = [tok + 1000 for tok in initial_tokens]
    surviving_indices = [idx for idx in range(batch_size) if idx != retire_slot_at_step0]
    expected_step1_inputs = [step0_sampled[idx] for idx in surviving_indices]

    # Single-bank failure mode: step 0 wrote `step0_sampled` into slots 1..B; an overlapped step-1
    # scratch/preload write into compacted slots 1..(B-1) clobbers slot `retire_slot_at_step0 + 1`
    # before step 1's shifted symbolic references `-(idx + 1)` finish resolving:
    single_bank = [0, *step0_sampled]
    preload_clobber = [999_000 + k for k in range(len(surviving_indices))]
    for new_row, val in enumerate(preload_clobber):
        single_bank[new_row + 1] = val
    resolved_single = [single_bank[idx + 1] for idx in surviving_indices]
    single_corrupted = sum(
        int(got != exp) for got, exp in zip(resolved_single, expected_step1_inputs, strict=True)
    )

    # 2-bank ping-pong: step 0 wrote into bank 0; step 1 resolves strictly from bank 0 while
    # writing its own outputs/preloads exclusively into bank 1:
    ping_pong = [[0, *step0_sampled], [0] * (batch_size + 1)]
    for new_row, val in enumerate(preload_clobber):
        ping_pong[1][new_row + 1] = val
    resolved_ping_pong = [ping_pong[0][idx + 1] for idx in surviving_indices]
    ping_pong_corrupted = sum(
        int(got != exp) for got, exp in zip(resolved_ping_pong, expected_step1_inputs, strict=True)
    )
    return FutureBankAuditReport(
        single_bank_corrupted_count=single_corrupted,
        ping_pong_corrupted_count=ping_pong_corrupted,
    )


def simulate_overlapped_decode_loop(
    prompt_last_tokens: Sequence[int],
    eos_step_per_seq: Sequence[int],
    *,
    num_steps: int = 40,
    cpu_sched_ms: float = 2.8,
    gpu_forward_ms: float = 8.4,
    sync_d2h_ms: float = 0.15,
    resolve_kernel_ms: float = 0.006,
    eos_token_id: int = 2,
) -> OverlapTimelineReport:
    """Compare synchronous decode loop against 2-bank ping-pong `future_token_ids` overlap."""
    batch_size = len(prompt_last_tokens)
    if len(eos_step_per_seq) != batch_size:
        raise ValueError("eos_step_per_seq must match prompt_last_tokens length.")

    def _gpu_step(in_ids: np.ndarray, step_idx: int) -> np.ndarray:
        next_ids = ((in_ids * 1103515245 + 12345 + step_idx) & 0x7FFF) + 10
        for s_idx, stop_at in enumerate(eos_step_per_seq):
            if step_idx == stop_at:
                next_ids[s_idx] = eos_token_id
        return next_ids

    sync_histories: list[list[int]] = [[] for _ in range(batch_size)]
    sync_active = [True] * batch_size
    curr_sync = np.array(prompt_last_tokens, dtype=np.int64)
    sync_clock = 0.0
    gpu_busy_sync = 0.0

    for step in range(num_steps):
        if not any(sync_active):
            break
        sync_clock += cpu_sched_ms
        out_sync = _gpu_step(curr_sync, step)
        sync_clock += gpu_forward_ms + sync_d2h_ms
        gpu_busy_sync += gpu_forward_ms
        for i in range(batch_size):
            if sync_active[i]:
                tok = int(out_sync[i])
                sync_histories[i].append(tok)
                if tok == eos_token_id:
                    sync_active[i] = False
        curr_sync = out_sync

    ovlp_histories: list[list[int]] = [[] for _ in range(batch_size)]
    ovlp_active = [True] * batch_size
    future_token_banks = np.zeros((2, batch_size + 1), dtype=np.int64)

    cpu_ready_at = 0.0
    gpu_free_at = 0.0
    gpu_busy_ovlp = 0.0
    prev_out_host: np.ndarray | None = None

    for step in range(num_steps):
        if not any(ovlp_active):
            break
        cpu_start = cpu_ready_at
        if step == 0:
            scheduled_in = np.array(prompt_last_tokens, dtype=np.int64)
        else:
            scheduled_in = -np.arange(1, batch_size + 1, dtype=np.int64)
        cpu_ready_at = cpu_start + cpu_sched_ms

        if prev_out_host is not None:
            for i in range(batch_size):
                if ovlp_active[i]:
                    tok = int(prev_out_host[i])
                    ovlp_histories[i].append(tok)
                    if tok == eos_token_id:
                        ovlp_active[i] = False
            if not any(ovlp_active):
                break

        gpu_start = max(gpu_free_at, cpu_ready_at)
        read_bank = (step - 1) & 1
        write_bank = step & 1
        if step > 0:
            resolved_in = np.where(
                scheduled_in < 0, future_token_banks[read_bank, -scheduled_in], scheduled_in
            )
            step_gpu_cost = resolve_kernel_ms + gpu_forward_ms
        else:
            resolved_in = scheduled_in
            step_gpu_cost = gpu_forward_ms

        out_dev = _gpu_step(resolved_in, step)
        future_token_banks[write_bank, 1 : batch_size + 1] = out_dev
        gpu_free_at = gpu_start + step_gpu_cost
        gpu_busy_ovlp += gpu_forward_ms
        prev_out_host = out_dev.copy()

    if prev_out_host is not None and any(ovlp_active):
        for i in range(batch_size):
            if ovlp_active[i]:
                tok = int(prev_out_host[i])
                ovlp_histories[i].append(tok)
                if tok == eos_token_id:
                    ovlp_active[i] = False

    exact_match = sync_histories == ovlp_histories
    return OverlapTimelineReport(
        sync_wall_ms=sync_clock,
        overlapped_wall_ms=gpu_free_at,
        speedup_ratio=sync_clock / max(gpu_free_at, 1e-9),
        gpu_utilization_sync=gpu_busy_sync / max(sync_clock, 1e-9),
        gpu_utilization_overlap=gpu_busy_ovlp / max(gpu_free_at, 1e-9),
        outputs_exact_match=exact_match,
    )


def _split_stop_holdback(
    text: str,
    stop_sequences: Sequence[str],
    *,
    final_flush: bool,
) -> tuple[str, str, bool]:
    earliest_pos: int | None = None
    for stop in stop_sequences:
        if stop and (pos := text.find(stop)) != -1:
            earliest_pos = pos if earliest_pos is None else min(earliest_pos, pos)
    if earliest_pos is not None:
        return text[:earliest_pos], "", True
    if final_flush:
        return text, "", False
    hold_len = 0
    for stop in stop_sequences:
        max_k = min(len(text), max(0, len(stop) - 1))
        for k in range(max_k, hold_len, -1):
            if text.endswith(stop[:k]):
                hold_len = k
                break
    if hold_len > 0:
        return text[:-hold_len], text[-hold_len:], False
    return text, "", False


def _find_complete_utf8_prefix_len(buf: bytearray) -> int:
    n_bytes = len(buf)
    if n_bytes == 0:
        return 0
    scan_limit = min(3, n_bytes)
    for back in range(1, scan_limit + 1):
        idx = n_bytes - back
        b_val = buf[idx]
        if (b_val & 0x80) == 0x00:
            return n_bytes
        if (b_val & 0xC0) == 0x80:
            continue
        if 0xC2 <= b_val <= 0xDF:
            expected_len = 2
        elif 0xE0 <= b_val <= 0xEF:
            expected_len = 3
        elif 0xF0 <= b_val <= 0xF4:
            expected_len = 4
        else:
            return n_bytes
        present_len = n_bytes - idx
        if present_len < expected_len:
            return idx
        return n_bytes
    return n_bytes
