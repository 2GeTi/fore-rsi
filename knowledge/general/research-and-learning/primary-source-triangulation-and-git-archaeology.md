<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Primary-Source Triangulation and Git Archaeology Separate Physical Safeguards From Obsolete Debt

Paper abstracts, docstrings, and static code snapshots routinely omit sign conventions, silent hyper-parameter guards, and the historical outage a strange conditional was written to prevent. Cross-checking full-text mathematical equations against upstream commit diffs (`git log -S` and `git log -L`) and live runtime outputs classifies every unfamiliar mechanism as an active physical invariant, an already-superseded historical workaround, or an undocumented upstream bug before a single line of production code is altered.

## Background and Motivation

Two opposite errors waste weeks in systems and research engineering. The first error is Chesterton's Fence vandalism: an engineer sees a 15-line lock, cache flush, or parameter clamp in an inherited module, assumes it is dead bloat from a static snapshot, deletes it, and re-triggers the exact race condition or numerical overflow solved six months earlier. The second error is cargo-cult preservation: an engineer treats a temporary workaround for an old compiler bug or paper convention as sacred law, wrapping layer upon layer of compatibility shims around a constraint whose root cause disappeared two major versions ago.

Reading a single source cannot distinguish those two cases. Academic papers omit 30% to 60% of boundary clamps and tensor-stride details [3]; READMEs lag behind code; and static source files record what the code currently executes without recording which external premise forced it. Triangulating three independent witnesses (primary mathematical specifications, upstream implementation source at exact commit hashes, and commit-history causality [1, 5]) resolves discrepancy before code edits start.

## Applicability

Run primary-source triangulation and Git archaeology at the start of any refactoring, bug diagnosis, paper reproduction, or external algorithm port:

```text
Symptom or claim --> [1] Full paper/spec eqs + [2] Upstream repo AST/callers + [3] git log -S/-L
                 --> Check whether forcing premise P_force still holds --> Preserve invariant or delete debt
```

Apply this workflow whenever porting equations into runnable code, deleting legacy branches, or investigating why a system behaves differently from its documentation. Skip multi-repo archaeology only on trivial local typos whose entire blast radius sits inside one self-contained pure function.

## Principles and Analysis

### Three-Witness Discrepancy Resolution

Treat every technical claim or code block as an observation drawn from three distinct channels with complementary failure modes:

| Witness Channel | What It Reveals Reliably | Typical Blind Spot or Distortion |
| --- | --- | --- |
| Full paper / official specification | Asymptotic bounds, invariants, coordinate definitions | Omits sign conventions, degenerate branch cuts, memory caps |
| Upstream source + all `rg` callers | Exact active control flow, default constants, hidden guards | Cannot tell whether a guard protects physics or an obsolete dependency |
| `git log -S <symbol>` / `git log -L` / PRs | Exact incident, benchmark, or bug that introduced the line | Commit message may describe a symptom whose upstream dependency later changed |

Let $P_{\text{force}}$ denote the historical premise recovered from the introducing commit $c_{\text{intro}}$ (for example, "library `foo < 2.1` deadlocks when two threads share one socket," or "Bell state $|\Psi^-\rangle$ carries negative parity on all three Pauli axes"). Let $V_{\text{probe}}(P_{\text{force}}) \in \{0, 1\}$ denote a sub-second live probe testing whether $P_{\text{force}}$ still holds in the active environment:

$$
\text{Action}(m) = \begin{cases} \text{Preserve invariant (or simplify owner)} & \text{if } V_{\text{probe}}(P_{\text{force}}) = 1 \\ \text{Delete obsolete debt cleanly in one cut} & \text{if } V_{\text{probe}}(P_{\text{force}}) = 0 \end{cases}
$$

When paper equation $E_{\text{paper}}$ disagrees with upstream code $E_{\text{code}}$, never average or guess: evaluate both formulas on a small non-symmetric test case with known ground truth $y^\star$ (for example, checking $U^\dagger V \propto I$ on an asymmetric input). Over 80% of paper-versus-code discrepancies trace to basis convention inversions (such as $\exp(+i\theta Z/2)$ versus $\exp(-i\theta Z/2)$, 0-indexed versus 1-indexed ranks, or row-major versus column-major strides) that expose themselves immediately on one asymmetric input.

### Information Gain From Structural Pickaxe Queries Over Blame Snapshots

Line-level `git blame` often stops at the most recent formatting, type-annotation, or file-move commit (`ruff format` or module split), hiding the true causal commit [1, 4]. By contrast, pickaxe diff search `git log -S "<identifier_or_constant>" -p` [5] scans the entire commit DAG solely for commits that changed the occurrence count of that symbol, jumping past pure reformatting and code motion straight to the introducing and modifying commits. Pairing `git log -L <start>,<end>:<file>` [5] with `rg "<symbol>"` across all upstream callers and downstream consumers maps both temporal origin and spatial blast radius in under two seconds.

## Method and Implementation

The companion directory packages the Git pickaxe archaeology classifier and paper-versus-code convention discriminator in [git_archaeology.py](./primary-source-triangulation-and-git-archaeology/git_archaeology.py) alongside its temporary Git repository falsification probe in [verify_probe.py](./primary-source-triangulation-and-git-archaeology/verify_probe.py). The pickaxe lookup below bypasses surface formatting commits to recover the original forcing premise and tests it against live runtime facts [4, 5]:

```python
from __future__ import annotations

import subprocess
from pathlib import Path


def trace_introducing_commit_via_pickaxe(repo_dir: Path, symbol: str) -> tuple[str, str]:
    """Return `(introducing_subject, forcing_premise)` for `symbol` via `git log -S`."""
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "log", "--reverse", f"-S{symbol}", "--format=%s%n%b---END---"],
        capture_output=True,
        text=True,
        check=True,
    )
    commits = [chunk.strip() for chunk in proc.stdout.split("---END---") if chunk.strip()]
    if not commits:
        raise ValueError(f"Symbol {symbol!r} not found in git pickaxe history.")
    lines = commits[0].splitlines()
    premise = next(
        (ln.removeprefix("Premise:").strip() for ln in lines[1:] if ln.startswith("Premise:")),
        "",
    )
    return lines[0].strip(), premise
```

Run the standalone falsification probe to confirm that `git log -S` recovers physical safeguards and expired workarounds buried beneath a bulk formatting commit that blinds `git blame`, and resolves sign-convention flips on asymmetric inputs:

```bash
python3 knowledge/general/research-and-learning/primary-source-triangulation-and-git-archaeology/verify_probe.py
```

## Experimental Setup

Empirical evidence for multi-source triangulation comes from large-scale software archaeology and ML reproducibility studies. Raff [3] examined hundreds of ML papers for independent implementability from text alone, finding substantial ambiguity without primary source inspection; Bird et al. [1] and Spinellis [4] measured how code motion and style commits obscure single-revision `git blame` across long-lived repositories. Cross-checking Vatan and Williams Figure 5 against Qiskit's `two_qubit_decompose.py` and PyZX's `simplify.py` [6] exposed exact angle-sign and phantom-slot invariants that neither paper abstract nor code comments stated alone.

### Baseline Credibility and Conditional Premises

Git archaeology relies on two repository premises that must be verified first. First, if a repository was imported via a squashed tarball commit (`Initial open-source release`), `git log -S` terminates at the squash boundary; in that case, pivot immediately to upstream Issues and PRs, release changelogs, and direct sub-3-second counterfactual deletion probes. Second, a commit message records what the original author thought caused an outage, which can itself be a misdiagnosis if the author never isolated the root mechanism. Always pair historical commit claims with a live `active_runtime_facts` probe rather than trusting commit prose blindly.

## Results and Boundaries

Combining pickaxe history search with asymmetric primary-source probes eliminates both blind deletion regressions and legacy shim accumulation:

| Diagnostic Method | Recovers Origin Past Bulk Formatting? | Separates Physics From Expired Workarounds? | Detects Paper vs Library Sign Flips? |
| --- | --- | --- | --- |
| Static file read + docstring skim | No | No (guesses from surface naming) | No |
| Single-line `git blame` | Fails whenever reformatted or moved | Partial | No |
| `git log -S` / `-L` + `rg` callers + sub-3s live probe | Yes (`O(log/linear)` in commit DAG) | Yes (tests forcing premise directly) | Yes (on asymmetric inputs) |

### Crossover Where Archaeology Yields to Direct Clean-Sheet Derivation

Do not spend an hour excavating 50 historical commits of a 2,000-line homegrown parser or UI glue layer once you have already verified that an official framework primitive (such as Pydantic boundary schemas, SQLite `WAL` transactions, or Textual declarative bindings) replaces the entire subsystem cleanly. Once `rg` confirms every external caller contract and `git log -S` extracts the handful of genuine physical edge cases (POSIX crash atomicity, lock ordering, auth checks), rewrite the module cleanly around one owner rather than preserving historical patch layers.

## Pitfalls and Troubleshooting

### Testing Paper-Versus-Code Formulas on Symmetric Inputs

Checking a quantum gate formula at $\theta = 0$ or $\theta = \pi$, checking a matrix transpose formula on a symmetric matrix $A = A^\top$, or checking a ranking loss on uniform scores silently passes even when signs, transposes, or endianness are inverted. Always pick an asymmetric, non-involutory probe input ($A \ne A^\top$, $A^2 \ne I$, $\theta = 0.41$) for witness triangulation.

### Stopping at `git blame` Without Copy-Move Flags or Pickaxe Search

Running bare `git blame file.py` attributes lines to whoever ran `ruff format` or split a large file into two modules. Pass `-w -M -C -C` when running blame; prefer `git log -S "<symbol>" -p` or `git log -L :<funcname>:<file>` to trace semantic evolution across file renames.

### Skimming Abstracts Instead of Reading Complete Proofs and Call Chains

Reading a paper's abstract and Section 3 summary while skipping Appendix B or reading a 40-line diff hunk without reading the full 400-line target file misses coupled invariants (such as a lock released in a `finally` block 120 lines below). Read complete modules (up to 800 lines in one pass) and complete algorithm sections end to end.

### Reopening Archived Dead Ends When Hardware or Framework Major Versions Shift

An archaeological finding that "zero-copy IPC leaked file descriptors under PyTorch 1.13" is conditional on that runtime generation. Record the exact version and premise attached to historical reverts so teams re-probe the clean design after upgrading major dependencies.

## Related Work

Chesterton's Fence articulated the classical rule against removing an unexplained safeguard before reconstructing why it was built. Zeller [2] formalized delta debugging across version histories and input spaces, while Bird et al. [1] and Spinellis [4] documented systematic Git history mining for production systems maintenance [5].

Within `knowledge/general/`, pair triangulated evidence with [epistemic-foraging-and-cross-disciplinary-domain-mastery](../research-and-learning/epistemic-foraging-and-cross-disciplinary-domain-mastery.md) for cross-disciplinary foraging and Mayo probe severity, feed extracted claims into [conditional-priors-and-falsification-probes](../research-and-learning/conditional-priors-and-falsification-probes.md) for sub-15-second empirical falsification, maintain contradiction-free cards with [atomic-knowledge-synthesis-and-dependency-aware-belief-revision](../research-and-learning/atomic-knowledge-synthesis-and-dependency-aware-belief-revision.md), bound hardware optimization headroom first with [roofline-and-amdahl-bottleneck-decomposition](../research-and-learning/roofline-and-amdahl-bottleneck-decomposition.md), and replace excavated shim debt using [single-owner-deep-modules](../architecture-and-code/single-owner-deep-modules.md).

## References

- [1] Christian Bird, Peter C. Rigby, Earl T. Barr, David J. Hamilton, Daniel M. German, and Premkumar Devanbu, "The Promises and Perils of Mining Git," Proceedings of IEEE MSR, pp. 1-10 (2009). [DOI: 10.1109/MSR.2009.5069475](https://doi.org/10.1109/MSR.2009.5069475)
- [2] Andreas Zeller, "Why Programs Fail: A Guide to Systematic Debugging," 2nd ed., Morgan Kaufmann (2009), Chapters 5 and 14 on delta debugging across revisions. [whyprogramsfail.com](https://www.whyprogramsfail.com/)
- [3] Edward Raff, "A Step Toward Quantifying Independently Reproducible Machine Learning Research," Advances in Neural Information Processing Systems 32 (NeurIPS 2019). [arXiv:1909.06674](https://arxiv.org/abs/1909.06674)
- [4] Diomidis Spinellis, "Git," IEEE Software, Vol. 29, No. 3, pp. 100-101 (2012), repository history mining practices. [DOI: 10.1109/MS.2012.61](https://doi.org/10.1109/MS.2012.61)
- [5] Git Official Reference Manual, pickaxe history search (`git log -S` and `-L`) and copy-or-move blame tracking. [git-scm.com/docs/git-log](https://git-scm.com/docs/git-log); [git-scm.com/docs/git-blame](https://git-scm.com/docs/git-blame)
- [6] Farrokh Vatan and Colin Williams, "Optimal Quantum Circuits for General Two-Qubit Gates," Physical Review A 69, 032315 (2004) [arXiv:quant-ph/0308006](https://arxiv.org/abs/quant-ph/0308006); [Qiskit/qiskit@941bd1a3 (two_qubit_decompose.py)](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/synthesis/two_qubit/two_qubit_decompose.py); [Quantomatic/pyzx@ded8379b (pyzx/simplify.py)](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/simplify.py)
