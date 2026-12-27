# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `overlap_and_utf8.py`."""

from __future__ import annotations

import time
from collections.abc import Sequence

from overlap_and_utf8 import (
    IncrementalUTF8Detokenizer,
    audit_future_token_bank_compaction,
    simulate_overlapped_decode_loop,
)


def _sentencepiece_mock_decode(vocab: dict[int, bytes], ids: Sequence[int]) -> bytes:
    """Mimic SentencePiece stripping leading `▁` space on isolated 1-token calls vs context calls."""
    raw = b"".join(vocab[tid] for tid in ids).replace(b"\xe2\x96\x81", b" ")
    if len(ids) <= 1 and raw.startswith(b" "):
        return raw[1:]
    return raw.lstrip(b" ") if ids and ids[0] == 500 else raw


def run_falsification_probe() -> None:
    """Verify overlap speedup, ping-pong slot isolation, split UTF-8, spaces, and stop holdback."""
    t0 = time.perf_counter()

    rep = simulate_overlapped_decode_loop(
        prompt_last_tokens=[101, 202, 303, 404],
        eos_step_per_seq=[14, 27, 38, 39],
        num_steps=40,
        cpu_sched_ms=2.8,
        gpu_forward_ms=8.4,
    )
    assert rep.outputs_exact_match
    assert rep.speedup_ratio > 1.30
    assert rep.gpu_utilization_sync < 0.76
    assert rep.gpu_utilization_overlap > 0.98

    rep_cpu_bound = simulate_overlapped_decode_loop(
        prompt_last_tokens=[101, 202],
        eos_step_per_seq=[25, 25],
        num_steps=20,
        cpu_sched_ms=14.0,
        gpu_forward_ms=8.4,
    )
    assert rep_cpu_bound.outputs_exact_match
    assert rep_cpu_bound.gpu_utilization_overlap < 0.65

    # Counterexample 1: single-bank future_token_map slot aliasing vs 2-bank ping-pong isolation:
    bank_audit = audit_future_token_bank_compaction([11, 22, 33, 44], retire_slot_at_step0=0)
    assert bank_audit.single_bank_corrupted_count >= 2
    assert bank_audit.ping_pong_corrupted_count == 0

    # Counterexample 2: byte-split multi-byte UTF-8 CJK + emoji without mojibake:
    sample_text = "推理优化 🚀 多字节流式解码零乱码验证"
    raw_utf8 = sample_text.encode("utf-8")
    vocab = {b_idx: bytes([b_val]) for b_idx, b_val in enumerate(range(256))}
    vocab[500] = "▁Hello".encode()
    vocab[501] = "▁world".encode()
    vocab[502] = "▁again".encode()
    vocab[600] = b"Answer: ok"
    vocab[601] = b"</tool"
    vocab[602] = b"_call>trailing"
    vocab[603] = b"_other>"

    token_stream = list(raw_utf8)
    naive_pieces = [vocab[tid].decode("utf-8", errors="replace") for tid in token_stream]
    assert "\ufffd" in "".join(naive_pieces)

    detok = IncrementalUTF8Detokenizer(vocab_bytes=vocab)
    streamed = [detok.push_token(tid) for tid in token_stream] + [detok.flush_final()]
    assert "".join(streamed) == sample_text

    # Counterexample 3: SentencePiece bounded prefix-context window preserves inter-word spaces:
    sp_seq = [500, 501, 502]
    naive_sp = b"".join(_sentencepiece_mock_decode(vocab, [tid]) for tid in sp_seq).decode("utf-8")
    assert naive_sp == "Helloworldagain"
    sp_detok = IncrementalUTF8Detokenizer(
        vocab_bytes=vocab,
        subword_decoder=lambda ids: _sentencepiece_mock_decode(vocab, ids),
        context_window=4,
    )
    sp_out = "".join(sp_detok.push_token(tid) for tid in sp_seq) + sp_detok.flush_final()
    assert sp_out == "Hello world again"

    # Counterexample 4: multi-token stop sequence holdback suppresses partial `</tool` flash,
    # while diverging `</tool_other>` flushes cleanly without dropping characters:
    stop_detok = IncrementalUTF8Detokenizer(vocab_bytes=vocab, stop_sequences=("</tool_call>",))
    c0 = stop_detok.push_token(600)
    c1 = stop_detok.push_token(601)
    c2 = stop_detok.push_token(602)
    assert c0 == "Answer: ok"
    assert c1 == ""
    assert c2 == ""
    assert stop_detok.stopped
    assert c0 + c1 + c2 + stop_detok.flush_final() == "Answer: ok"

    diverge_detok = IncrementalUTF8Detokenizer(vocab_bytes=vocab, stop_sequences=("</tool_call>",))
    d_out = (
        diverge_detok.push_token(600)
        + diverge_detok.push_token(601)
        + diverge_detok.push_token(603)
        + diverge_detok.flush_final()
    )
    assert not diverge_detok.stopped
    assert d_out == "Answer: ok</tool_other>"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Host-overlap & UTF-8 probe passed in {elapsed_ms:.1f} ms "
        f"(overlap speedup={rep.speedup_ratio:.2f}x, single-bank alias={bank_audit.single_bank_corrupted_count} "
        f"vs ping-pong={bank_audit.ping_pong_corrupted_count}, UTF-8 + SentencePiece + stop exact)"
    )


if __name__ == "__main__":
    run_falsification_probe()
