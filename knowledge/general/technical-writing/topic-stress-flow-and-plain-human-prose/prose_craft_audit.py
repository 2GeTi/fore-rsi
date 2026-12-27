# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic prose-craft auditor for Given-New rhythm and WP:AISIGNS anti-patterns.

Audit flow:
    Technical prose (EN / ZH) --> audit_prose_craft
                                --> detect trailing -ing puffery, fake 'not A, but B' contrasts,
                                    promotional/insider buzzwords, weak nominalizations,
                                    >3-comma sprawl, and long parenthetical dumps
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ProseCraftReport",
    "audit_prose_craft",
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")
_TRAILING_PUFFERY_RE = re.compile(
    r",\s*(?:thereby\s+)?(?:highlighting|underscoring|showcasing|ensuring|fostering|"
    r"paving the way|demonstrating the importance)\b[^.!?]*[.!?]$",
    re.IGNORECASE,
)
_FAKE_CONTRAST_RE = re.compile(
    r"\bnot\s+(?:merely|just|simply|only)\b[^.!?]{2,80}\bbut\s+(?:rather|also)?\b"
    r"|不是(?:简单|单纯)的[^。！？]{1,40}而是",
    re.IGNORECASE,
)
_WEAK_NOMINAL_RE = re.compile(
    r"\b(?:performs?|conducts?|carr(?:y|ies) out|makes?)\s+an?\s+\w+tion\s+of\b"
    r"|通过[^，。！？]{2,30}对[^，。！？]{2,30}进行(?:了)?",
    re.IGNORECASE,
)
_BANNED_BUZZWORDS_RE = re.compile(
    r"\b(?:pivotal|seamless|seamlessly|cornerstone|tapestry|delve|testament|boasts|"
    r"game-changer|paradigm shift|crucially)\b"
    r"|(?:实测|标尺|口径|考场|底座|沉淀|审计|失真|抓手|赋能|门禁|台账)",
    re.IGNORECASE,
)
_LONG_PAREN_RE = re.compile(r"\([^()\n]{75,}\)|（[^（）\n]{45,}）")


@dataclass(frozen=True, slots=True)
class ProseCraftReport:
    """Counts of structural rhythm violations and AI-template rhetorical crutches."""

    sentence_count: int
    trailing_puffery_hits: int
    fake_contrast_hits: int
    weak_nominalization_hits: int
    banned_buzzword_hits: int
    long_parenthetical_dumps: int
    comma_overloaded_sentences: int
    typography_violations: int

    @property
    def is_clean_human_prose(self) -> bool:
        """Return `True` when zero machine-prose clichés or rhythm overloads are present."""
        return (
            self.trailing_puffery_hits == 0
            and self.fake_contrast_hits == 0
            and self.weak_nominalization_hits == 0
            and self.banned_buzzword_hits == 0
            and self.long_parenthetical_dumps == 0
            and self.comma_overloaded_sentences == 0
            and self.typography_violations == 0
        )


def audit_prose_craft(prose_text: str) -> ProseCraftReport:
    """Scan non-code prose for Gopen-Swan rhythm overloads and WP:AISIGNS rhetorical clichés.

    Called during article editing and peer review on stripped prose paragraphs. Flags
    `--` / em-dash breaks, `**` bold emphasis, `>3` commas per sentence, 75+ char parenthetical
    data dumps, weak nominalized verbs, and EN/ZH banned buzzwords.
    """
    fence_prefix = "`" * 3
    clean_lines: list[str] = []
    in_fence = False
    for line in prose_text.splitlines():
        if line.strip().startswith(fence_prefix):
            in_fence = not in_fence
            continue
        if not in_fence and not line.lstrip().startswith("|"):
            clean_lines.append(line)

    body = "\n".join(clean_lines)
    bold_tok = "*" * 2
    typo_hits = body.count(bold_tok) + body.count("\u2014") + body.count(" -- ") + body.count("！")
    long_parens = len(_LONG_PAREN_RE.findall(body))

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(body) if s.strip()]
    puffery = 0
    contrasts = 0
    nominals = 0
    buzzwords = 0
    comma_sprawl = 0

    for sent in sentences:
        if _TRAILING_PUFFERY_RE.search(sent):
            puffery += 1
        if _FAKE_CONTRAST_RE.search(sent):
            contrasts += 1
        if _WEAK_NOMINAL_RE.search(sent):
            nominals += 1
        buzzwords += len(_BANNED_BUZZWORDS_RE.findall(sent))
        comma_count = sent.count(",") + sent.count("，")
        if comma_count >= 4:
            comma_sprawl += 1

    return ProseCraftReport(
        sentence_count=len(sentences),
        trailing_puffery_hits=puffery,
        fake_contrast_hits=contrasts,
        weak_nominalization_hits=nominals,
        banned_buzzword_hits=buzzwords,
        long_parenthetical_dumps=long_parens,
        comma_overloaded_sentences=comma_sprawl,
        typography_violations=typo_hits,
    )
