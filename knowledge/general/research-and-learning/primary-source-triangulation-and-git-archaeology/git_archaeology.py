# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Primary-source triangulation and Git pickaxe (`git log -S`) archaeology verifier.

Archaeology flow:
    symbol / discrepancy --> trace_symbol_origin_via_pickaxe (git log -S past format commits)
                         --> classify_mechanism against live runtime facts
                         --> resolve_paper_vs_code_convention on asymmetric inputs
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "ArchaeologyFinding",
    "classify_mechanism",
    "resolve_paper_vs_code_convention",
    "trace_symbol_origin_via_pickaxe",
]


@dataclass(frozen=True, slots=True)
class ArchaeologyFinding:
    """Causal origin and live-premise classification for an inspected code mechanism."""

    symbol: str
    blame_commit_subject: str
    introducing_commit_subject: str
    forcing_premise: str
    premise_still_active: bool
    recommended_action: str


def trace_symbol_origin_via_pickaxe(
    repo_dir: Path,
    rel_file: str,
    symbol: str,
    line_no: int,
) -> tuple[str, str, str]:
    """Compare surface `git blame` against `git log -S` causal origin for `symbol`."""
    blame_proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "blame",
            "-L",
            f"{line_no},{line_no}",
            "--porcelain",
            rel_file,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    blame_summary = ""
    for line in blame_proc.stdout.splitlines():
        if line.startswith("summary "):
            blame_summary = line.removeprefix("summary ").strip()
            break

    pickaxe_proc = subprocess.run(
        ["git", "-C", str(repo_dir), "log", "--reverse", f"-S{symbol}", "--format=%s%n%b---END---"],
        capture_output=True,
        text=True,
        check=True,
    )
    commits = [chunk.strip() for chunk in pickaxe_proc.stdout.split("---END---") if chunk.strip()]
    if not commits:
        raise ValueError(f"Symbol {symbol!r} not found in git pickaxe history.")
    first_lines = commits[0].splitlines()
    intro_subject = first_lines[0].strip()
    forcing_premise = ""
    for line in first_lines[1:]:
        if line.startswith("Premise:"):
            forcing_premise = line.removeprefix("Premise:").strip()
            break
    return blame_summary, intro_subject, forcing_premise


def classify_mechanism(
    repo_dir: Path,
    rel_file: str,
    symbol: str,
    line_no: int,
    *,
    active_runtime_facts: Mapping[str, bool],
) -> ArchaeologyFinding:
    """Triangulate commit causality against live runtime facts to separate safeguards from debt."""
    blame_subj, intro_subj, premise_key = trace_symbol_origin_via_pickaxe(
        repo_dir, rel_file, symbol, line_no
    )
    still_active = active_runtime_facts.get(premise_key, True)
    action = "preserve_physical_invariant" if still_active else "delete_obsolete_workaround"
    return ArchaeologyFinding(
        symbol=symbol,
        blame_commit_subject=blame_subj,
        introducing_commit_subject=intro_subj,
        forcing_premise=premise_key,
        premise_still_active=still_active,
        recommended_action=action,
    )


def resolve_paper_vs_code_convention(
    asymmetric_angle: float,
    ground_truth_unitary: np.ndarray,
) -> str:
    """Resolve a paper (+i theta/2) vs library (-i theta/2) discrepancy on one asymmetric probe."""
    paper_mat = np.array(
        [[np.exp(0.5j * asymmetric_angle), 0.0], [0.0, np.exp(-0.5j * asymmetric_angle)]],
        dtype=np.complex128,
    )
    code_mat = np.array(
        [[np.exp(-0.5j * asymmetric_angle), 0.0], [0.0, np.exp(0.5j * asymmetric_angle)]],
        dtype=np.complex128,
    )
    err_paper = float(np.linalg.norm(paper_mat - ground_truth_unitary, ord="fro"))
    err_code = float(np.linalg.norm(code_mat - ground_truth_unitary, ord="fro"))
    if err_code < 1e-12 and err_paper > 1e-2:
        return "negate_paper_angles_for_library_basis"
    if err_paper < 1e-12 and err_code > 1e-2:
        return "use_paper_angles_verbatim"
    raise ValueError("Probe input was symmetric and failed to discriminate conventions.")
