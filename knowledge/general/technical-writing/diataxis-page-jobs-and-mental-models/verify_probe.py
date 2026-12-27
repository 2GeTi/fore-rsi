# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for Diataxis page job clarity and upfront mental-model shelves."""

from __future__ import annotations

import time

from page_structure_audit import audit_technical_page_structure


def run_probe() -> None:
    """Contrast a cold-math everything page against a clean mental-model-first page."""
    started = time.perf_counter()

    bad_page = (
        "# Caching System\n\n"
        "## Architecture\n\n"
        "$$\nH = \\sum_{i=1}^n p_i \\log p_i\n$$\n\n"
        "- Configuration: To run the cache server in production you must invoke "
        "`python3 -m pkg.server --port 8080 --workers 4 --wal` and also check `cfg.a`, "
        "`cfg.b`, `cfg.c`, and `cfg.d` whenever latency exceeds the threshold across "
        "multiple concurrent worker processes during peak traffic bursts on shared hosts "
        "because legacy blocking domain sockets otherwise stall active client threads under "
        "heavy concurrent multi-tenant load.\n"
    )
    bad_audit = audit_technical_page_structure(bad_page)
    assert not bad_audit.has_opening_lead
    assert not bad_audit.has_mental_shelf_before_heavy_block
    assert bad_audit.inline_cli_commands_in_prose == 1
    assert bad_audit.overloaded_capsule_sentences >= 1
    assert bad_audit.long_bullet_walls == 1
    assert not bad_audit.passes_ten_second_scan

    fence = "`" * 3
    clean_page = (
        "# Bound Tail Eviction Latency With Two-Queue Segmented LRU\n\n"
        "Separating one-hit scan keys in a probation FIFO from repeat-hit hot keys in a protected "
        "LRU prevents bulk table scans from evicting working-set cache entries.\n\n"
        "## Principles\n\n"
        "Incoming cold keys enter the probation queue of capacity $C_{\\text{prob}}$ first and "
        "promote into the protected queue only upon a second hit:\n\n"
        "$$\nH_{\\text{net}} = 1 - (1 - p_{\\text{repeat}})^{C_{\\text{prob}}}\n$$\n\n"
        "## Verification\n\n"
        "Run the replay benchmark from a clean workspace checkout:\n\n"
        f"{fence}bash\n"
        "python3 benchmarks/replay_slru.py --trace workloads/scan_mix.bin\n"
        f"{fence}\n"
    )
    clean_audit = audit_technical_page_structure(clean_page)
    assert clean_audit.passes_ten_second_scan

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Diataxis & mental-shelf audit probe passed in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    run_probe()
