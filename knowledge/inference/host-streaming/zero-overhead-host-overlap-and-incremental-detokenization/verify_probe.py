# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `overlap_and_utf8.py`."""

from __future__ import annotations

import time
from collections.abc import Sequence

from overlap_and_utf8 import IncrementalUTF8Detokenizer, simulate_overlapped_decode_loop


def _sentencepiece_mock_decode(vocab: dict[int, bytes], ids: Sequence[int]) -> bytes:
    """Mimic SentencePiece stripping leading `▁` space on isolated 1-token calls vs context calls."""
    raw = b"".join(vocab[tid] for tid in ids).replace(b"\xe2\x96\x81", b" ")
    if len(ids) <= 1 and raw.startswith(b" "):
        return raw[1:]
    return raw.lstrip(b" ") if ids and ids[0] == 500 else raw


def run_falsification_probe() -> None:
    """Verify 1-step overlap speedup, CPU-bound limit, split UTF-8 bytes, and SentencePiece spaces."""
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

    sample_text = "推理优化 🚀 DeepSeek 与 C500X 零乱码验证"
    raw_utf8 = sample_text.encode("utf-8")
    vocab = {b_idx: bytes([b_val]) for b_idx, b_val in enumerate(range(256))}
    vocab[500] = "▁Hello".encode()
    vocab[501] = "▁world".encode()
    vocab[502] = "▁again".encode()

    token_stream = list(raw_utf8)
    naive_pieces = [vocab[tid].decode("utf-8", errors="replace") for tid in token_stream]
    assert "\ufffd" in "".join(naive_pieces)

    detok = IncrementalUTF8Detokenizer(vocab_bytes=vocab)
    streamed = [detok.push_token(tid) for tid in token_stream] + [detok.flush_final()]
    assert "".join(streamed) == sample_text

    # Verify SentencePiece bounded prefix-context window preserves inter-word leading spaces:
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

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Host-overlap & UTF-8 probe passed in {elapsed_ms:.1f} ms "
        f"(overlap speedup={rep.speedup_ratio:.2f}x, GPU util {rep.gpu_utilization_sync:.1%} -> "
        f"{rep.gpu_utilization_overlap:.1%}, UTF-8 + SentencePiece exact)"
    )


if __name__ == "__main__":
    run_falsification_probe()
