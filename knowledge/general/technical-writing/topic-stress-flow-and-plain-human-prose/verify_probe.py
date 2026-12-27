# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe contrasting AI-template rhetoric against plain Given-New human prose."""

from __future__ import annotations

import time

from prose_craft_audit import audit_prose_craft


def run_probe() -> None:
    """Verify detection of WP:AISIGNS crutches and clean passage of Given-New prose."""
    started = time.perf_counter()

    bold_tok = "*" * 2
    ai_prose = (
        f"Crucially, binding-radius reload is not merely a "
        f"script, but a {bold_tok}paradigm shift{bold_tok} "
        "that performs an optimization of worker startup (achieving 5.18 s median latency "
        "versus 325.9 s warm disk restarts across 95 live updates on four NVLink GPUs), "
        "thereby ensuring seamless scalability and underscoring system robustness. "
        "我们通过热重绑底座对算子切换进行了赋能，实测消除了门禁失真！"
    )
    bad = audit_prose_craft(ai_prose)
    assert not bad.is_clean_human_prose
    assert bad.trailing_puffery_hits == 1
    assert bad.fake_contrast_hits == 1
    assert bad.weak_nominalization_hits >= 2
    assert bad.banned_buzzword_hits >= 5
    assert bad.long_parenthetical_dumps == 1
    assert bad.typography_violations >= 2

    human_prose = (
        "Binding-radius hot-rebinding updates graphed Python methods without reloading "
        "resident GPU weights. Across 95 updates on four NVLink GPUs, median swap time "
        "drops from 325.9 s on warm-disk restarts down to 5.18 s. "
        "调度器在进程内原子切换算子钩子与捕获图，实验验证零显存泄漏。"
    )
    good = audit_prose_craft(human_prose)
    assert good.is_clean_human_prose

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Prose-craft & Given-New audit probe passed in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    run_probe()
