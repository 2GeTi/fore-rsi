# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Audit technical pages for Diataxis job clarity, mental-model staging, and prose/code separation.

Audit flow:
    Markdown text --> audit_technical_page_structure
                    --> check opening lead summary & mental-model shelf before display math/code
                    --> detect inline CLI command stuffing & >3 backtick capsule overload
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "PageStructureAudit",
    "audit_technical_page_structure",
]

_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_CLI_IN_PROSE_RE = re.compile(
    r"`(?:python3?|uv|pip|git|docker|kubectl|curl|forersi|pytest)\s+[^`\n]{18,}`"
)


@dataclass(frozen=True, slots=True)
class PageStructureAudit:
    """Quantitative cold-start readability and Diataxis hygiene diagnosis for one Markdown page."""

    has_opening_lead: bool
    has_mental_shelf_before_heavy_block: bool
    inline_cli_commands_in_prose: int
    overloaded_capsule_sentences: int
    long_bullet_walls: int

    @property
    def passes_ten_second_scan(self) -> bool:
        """Return `True` when the page satisfies cold-start orientation and block separation."""
        return (
            self.has_opening_lead
            and self.has_mental_shelf_before_heavy_block
            and self.inline_cli_commands_in_prose == 0
            and self.overloaded_capsule_sentences == 0
            and self.long_bullet_walls == 0
        )


def audit_technical_page_structure(markdown_text: str) -> PageStructureAudit:
    """Inspect Markdown text for ten-second orientation shelves and prose-vs-block separation.

    Flow:
        parse title, opening lead, and section stream
          --> verify prose/ASCII shelf appears before first `$$` equation or >=15-line code fence
          --> count inline CLI commands stuffed into prose paragraphs instead of `bash` blocks
          --> count sentences with >3 backtick capsules and bullets exceeding 55 words

    Called during documentation self-review and knowledge-card quality gating.
    """
    lines = markdown_text.strip().splitlines()
    has_title = bool(lines and lines[0].startswith("# ") and not lines[0].startswith("## "))
    lead_lines: list[str] = []
    idx = 1
    while idx < len(lines) and not lines[idx].startswith("## "):
        if lines[idx].strip():
            lead_lines.append(lines[idx].strip())
        idx += 1
    has_lead = has_title and len(" ".join(lead_lines)) >= 30

    prose_words_in_section = 0
    has_ascii_flow_in_section = False
    shelf_ok = True
    inline_cli_count = 0
    overloaded_sentences = 0
    bullet_walls = 0

    in_fence = False
    fence_lang = ""
    fence_lines = 0
    in_display_math = False

    for raw_line in lines[idx:]:
        stripped = raw_line.strip()
        if not in_fence and stripped.startswith("## ") and not stripped.startswith("### "):
            prose_words_in_section = 0
            has_ascii_flow_in_section = False
            continue

        if _FENCE_RE.match(stripped) is not None:
            if not in_fence:
                in_fence = True
                fence_lang = stripped.lstrip("`~").strip().lower()
                fence_lines = 0
            else:
                if fence_lang == "text":
                    has_ascii_flow_in_section = True
                elif (
                    fence_lines >= 15
                    and prose_words_in_section < 15
                    and not has_ascii_flow_in_section
                ):
                    shelf_ok = False
                in_fence = False
            continue

        if in_fence:
            fence_lines += 1
            continue

        if stripped.startswith("$$"):
            if (
                not in_display_math
                and prose_words_in_section < 12
                and not has_ascii_flow_in_section
            ):
                shelf_ok = False
            in_display_math = not in_display_math if stripped == "$$" else in_display_math
            continue
        if in_display_math or not stripped:
            continue

        prose_words_in_section += len(stripped.split())
        inline_cli_count += len(_CLI_IN_PROSE_RE.findall(raw_line))

        if not stripped.startswith("|"):
            no_links = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw_line)
            for sent in re.split(r"(?<=[.!?])\s+", no_links):
                if len(_INLINE_CODE_RE.findall(sent)) > 3:
                    overloaded_sentences += 1
            if (
                stripped.startswith(("- ", "* ")) or re.match(r"^\d+\.\s+", stripped)
            ) and len(stripped.split()) > 55:
                bullet_walls += 1

    return PageStructureAudit(
        has_opening_lead=has_lead,
        has_mental_shelf_before_heavy_block=shelf_ok,
        inline_cli_commands_in_prose=inline_cli_count,
        overloaded_capsule_sentences=overloaded_sentences,
        long_bullet_walls=bullet_walls,
    )
