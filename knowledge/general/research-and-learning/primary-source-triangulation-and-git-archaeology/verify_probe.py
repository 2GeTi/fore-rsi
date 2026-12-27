# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `git_archaeology.py`."""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from git_archaeology import classify_mechanism, resolve_paper_vs_code_convention


def _git(repo_dir: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=True,
    )


def run_falsification_probe() -> None:
    """Verify git log -S recovery past bulk formatting and asymmetric sign discrimination."""
    started = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "demo_repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "probe@example.com")
        _git(repo, "config", "user.name", "Probe")

        src = repo / "engine.py"
        src.write_text("def step(x: float) -> float:\n    return x\n", encoding="utf-8")
        _git(repo, "add", "engine.py")
        _git(repo, "commit", "-q", "-m", "Initial engine")

        src.write_text(
            "def step(x: float) -> float:\n    _ATOMIC_RENAME_GUARD = True\n    return x\n",
            encoding="utf-8",
        )
        _git(repo, "add", "engine.py")
        _git(
            repo,
            "commit",
            "-q",
            "-m",
            "Guard checkpoint persistence against torn writes\n\n"
            "Premise:posix_crash_can_tear_in_place_write",
        )

        src.write_text(
            "def step(x: float) -> float:\n"
            "    _ATOMIC_RENAME_GUARD = True\n"
            "    _LEGACY_PARSER_PAD_SHIM = 64\n"
            "    return x\n",
            encoding="utf-8",
        )
        _git(repo, "add", "engine.py")
        _git(
            repo,
            "commit",
            "-q",
            "-m",
            "Work around parser v1 off-by-64 buffer bug\n\nPremise:using_legacy_parser_v1",
        )

        src.write_text(
            "def step(value: float) -> float:\n"
            "    _ATOMIC_RENAME_GUARD = True  # fmt\n"
            "    _LEGACY_PARSER_PAD_SHIM = 64  # fmt\n"
            "    return value\n",
            encoding="utf-8",
        )
        _git(repo, "add", "engine.py")
        _git(repo, "commit", "-q", "-m", "Style: run bulk formatter across repo")

        live_facts = {
            "posix_crash_can_tear_in_place_write": True,
            "using_legacy_parser_v1": False,
        }
        guard_finding = classify_mechanism(
            repo, "engine.py", "_ATOMIC_RENAME_GUARD", 2, active_runtime_facts=live_facts
        )
        shim_finding = classify_mechanism(
            repo, "engine.py", "_LEGACY_PARSER_PAD_SHIM", 3, active_runtime_facts=live_facts
        )

        assert guard_finding.blame_commit_subject == "Style: run bulk formatter across repo"
        assert shim_finding.blame_commit_subject == "Style: run bulk formatter across repo"
        assert guard_finding.recommended_action == "preserve_physical_invariant"
        assert shim_finding.recommended_action == "delete_obsolete_workaround"

    target_rz = np.array([[np.exp(-0.35j), 0.0], [0.0, np.exp(0.35j)]], dtype=np.complex128)
    assert (
        resolve_paper_vs_code_convention(0.7, target_rz) == "negate_paper_angles_for_library_basis"
    )
    rejected_sym = False
    try:
        resolve_paper_vs_code_convention(0.0, np.eye(2, dtype=np.complex128))
    except ValueError:
        rejected_sym = True
    assert rejected_sym

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Triangulation & git-pickaxe probe passed in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    run_falsification_probe()
