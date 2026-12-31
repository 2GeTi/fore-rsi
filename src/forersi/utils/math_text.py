# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure-string LaTeX-to-Unicode math rendering helpers shared across transcripts and TUI views."""

from __future__ import annotations

import re

__all__ = [
    "CODE_SPAN_OR_FENCE_RE",
    "clean_inline_latex",
    "contains_cjk",
    "is_likely_math_dollar_span",
    "render_latex_math",
    "render_markdown_math",
]


def contains_cjk(text: str) -> bool:
    """Return whether `text` contains any CJK Unified Ideograph character."""
    return any("\u4e00" <= char <= "\u9fff" for char in text)


CODE_SPAN_OR_FENCE_RE = re.compile(r"(````[\s\S]*?````|```[\s\S]*?```|`[^`\n]+`)")
LATEX_DISPLAY_DOLLAR_RE = re.compile(r"\$\$((?:[^$]++|\$(?!\$))++)\$\$")
LATEX_DISPLAY_BRACKET_RE = re.compile(r"\\\[((?:[^\\]++|\\(?!\[|\]))++)\\\]")
LATEX_INLINE_PAREN_RE = re.compile(r"\\\(((?:[^\\\n]++|\\(?!\(|\)))++)\\\)")
LATEX_INLINE_DOLLAR_RE = re.compile(
    r"(?<!\\)(?<!\$)\$(?!\$)(?!\s)([^\n$]{1,180}?)(?<!\s)(?<!\\)\$(?![0-9$])"
)
PURE_CURRENCY_SPAN_RE = re.compile(r"^[0-9][0-9,]*(?:\.[0-9]+)?(?:\s*[A-Za-z]{0,4})?$")
CURRENCY_LEAD_PROSE_RE = re.compile(
    r"^[0-9][0-9,]*(?:\.[0-9]+)?[KMBkmb]?(?:\s+USD)?[\s，。、；：）)]"
)
COMPOUND_MATH_EXPR_RE = re.compile(r"[+\-=/ ]")
COMPACT_SCRIPT_TOKEN_RE = re.compile(r"^[^\s+\-=/(),]+$")
SIMPLE_ALNUM_TOKEN_RE = re.compile(r"^[A-Za-z0-9]+$")

MATHBB_MAP: dict[str, str] = {
    "C": "ℂ",
    "E": "𝔼",
    "F": "𝔽",
    "N": "ℕ",
    "P": "ℙ",
    "Q": "ℚ",
    "R": "ℝ",
    "Z": "ℤ",
}
SUPERSCRIPT_MAP = str.maketrans(
    "0123456789+-=()niT",
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵀ",
)
SUPERSCRIPT_CHARS = frozenset("0123456789+-=()niT")
SUBSCRIPT_MAP = str.maketrans(
    "0123456789+-=()aehijklmnoprstuvx",
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ",
)
SUBSCRIPT_CHARS = frozenset("0123456789+-=()aehijklmnoprstuvx")
COMBINING_ACCENTS: dict[str, str] = {
    "hat": "\u0302",
    "widehat": "\u0302",
    "bar": "\u0304",
    "overline": "\u0304",
    "tilde": "\u0303",
    "widetilde": "\u0303",
    "vec": "\u20d7",
    "dot": "\u0307",
}
TEXT_WRAPPER_COMMANDS = frozenset(
    {
        "text",
        "textbf",
        "textit",
        "textrm",
        "textsf",
        "texttt",
        "mathrm",
        "mathbf",
        "mathsf",
        "mathtt",
        "mathcal",
        "mathit",
        "operatorname",
    }
)
IGNORED_MODIFIER_COMMANDS = frozenset(
    {
        "left",
        "right",
        "middle",
        "big",
        "Big",
        "bigg",
        "Bigg",
        "bigl",
        "bigr",
        "Bigl",
        "Bigr",
        "biggl",
        "biggr",
        "limits",
        "nolimits",
        "displaystyle",
        "textstyle",
        "scriptstyle",
        "nonumber",
    }
)
NAMED_OPERATOR_COMMANDS = frozenset(
    {
        "arg",
        "cos",
        "cosh",
        "deg",
        "det",
        "dim",
        "exp",
        "gcd",
        "hom",
        "inf",
        "ker",
        "lg",
        "lim",
        "limsup",
        "liminf",
        "ln",
        "log",
        "max",
        "min",
        "Pr",
        "rank",
        "sin",
        "sinh",
        "sup",
        "tan",
        "tanh",
        "tr",
    }
)
LATEX_COMMAND_SYMBOLS: dict[str, str] = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "ϑ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "varpi": "ϖ",
    "rho": "ρ",
    "varrho": "ϱ",
    "sigma": "σ",
    "varsigma": "ς",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Upsilon": "Υ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "ell": "ℓ",
    "hbar": "ℏ",
    "partial": "∂",
    "nabla": "∇",
    "infty": "∞",
    "aleph": "ℵ",
    "le": "≤",
    "leq": "≤",
    "leqslant": "≤",
    "ge": "≥",
    "geq": "≥",
    "geqslant": "≥",
    "ne": "≠",
    "neq": "≠",
    "approx": "≈",
    "sim": "~",
    "simeq": "≃",
    "cong": "≅",
    "equiv": "≡",
    "propto": "∝",
    "ll": "≪",
    "gg": "≫",
    "prec": "≺",
    "preceq": "⪯",
    "succ": "≻",
    "succeq": "⪰",
    "perp": "⊥",
    "parallel": "∥",
    "mid": "|",
    "in": "∈",
    "notin": "∉",
    "ni": "∋",
    "subset": "⊂",
    "subseteq": "⊆",
    "supset": "⊃",
    "supseteq": "⊇",
    "cup": "∪",
    "bigcup": "⋃",
    "cap": "∩",
    "bigcap": "⋂",
    "setminus": "∖",
    "emptyset": "∅",
    "varnothing": "∅",
    "forall": "∀",
    "exists": "∃",
    "nexists": "∄",
    "land": "∧",
    "wedge": "∧",
    "lor": "∨",
    "vee": "∨",
    "neg": "¬",
    "lnot": "¬",
    "times": "×",
    "cdot": "·",
    "div": "÷",
    "pm": "±",
    "mp": "∓",
    "oplus": "⊕",
    "bigoplus": "⨁",
    "otimes": "⊗",
    "bigotimes": "⨂",
    "odot": "⊙",
    "star": "⋆",
    "ast": "*",
    "circ": "∘",
    "bullet": "•",
    "dagger": "†",
    "ddagger": "‡",
    "top": "⊤",
    "bot": "⊥",
    "sum": "∑",
    "prod": "∏",
    "coprod": "∐",
    "int": "∫",
    "oint": "∮",
    "langle": "⟨",
    "rangle": "⟩",
    "lfloor": "⌊",
    "rfloor": "⌋",
    "lceil": "⌈",
    "rceil": "⌉",
    "Vert": "‖",
    "vert": "|",
    "to": "→",
    "rightarrow": "→",
    "longrightarrow": "→",
    "leftarrow": "←",
    "longleftarrow": "←",
    "leftrightarrow": "↔",
    "mapsto": "↦",
    "longmapsto": "↦",
    "Rightarrow": "⇒",
    "implies": "⇒",
    "Leftarrow": "⇐",
    "impliedby": "⇐",
    "Leftrightarrow": "⇔",
    "iff": "⇔",
    "uparrow": "↑",
    "downarrow": "↓",
    "dots": "…",
    "ldots": "…",
    "cdots": "⋯",
    "vdots": "⋮",
    "ddots": "⋱",
    "quad": "  ",
    "qquad": "   ",
    "bmod": " mod ",
}


def render_markdown_math(source: str) -> str:
    """Render display (`$$...$$`, `\\[...\\]`) and inline (`$...$`, `\\(...\\)`) math outside code spans."""
    if not source or ("$" not in source and "\\" not in source):
        return source

    def convert_chunk(chunk: str) -> str:
        def replace_display(match: re.Match[str]) -> str:
            rendered = render_latex_math(match.group(1))
            if not rendered:
                return ""
            quoted = "\n".join(f"> {line}" for line in rendered.splitlines())
            return f"\n\n{quoted}\n\n"

        updated = LATEX_DISPLAY_DOLLAR_RE.sub(replace_display, chunk)
        updated = LATEX_DISPLAY_BRACKET_RE.sub(replace_display, updated)
        updated = LATEX_INLINE_PAREN_RE.sub(lambda m: render_latex_math(m.group(1)), updated)

        def replace_inline_dollar(match: re.Match[str]) -> str:
            inner = match.group(1)
            if inner is None or not is_likely_math_dollar_span(inner):
                return match.group(0)
            return render_latex_math(inner)

        return LATEX_INLINE_DOLLAR_RE.sub(replace_inline_dollar, updated)

    parts = CODE_SPAN_OR_FENCE_RE.split(source)
    return "".join(
        chunk if idx % 2 == 1 else convert_chunk(chunk) for idx, chunk in enumerate(parts)
    )


def clean_inline_latex(text: str) -> str:
    """Convert inline and display LaTeX math in titles or single-line summaries into Unicode."""
    if "$" not in text and "\\" not in text:
        return text
    return " ".join(render_markdown_math(text).replace("\n> ", " ").split())


def render_latex_math(expr: str) -> str:
    """Convert a LaTeX math expression into clean, monospace-aligned Unicode math text."""
    text = expr.replace("{,}", ",").strip()
    if not text:
        return ""
    output_parts: list[str] = []
    position = 0
    total_length = len(text)
    while position < total_length:
        char = text[position]
        if char == "\\":
            if position + 1 >= total_length:
                position += 1
                continue
            next_char = text[position + 1]
            if not next_char.isalpha():
                escaped = {
                    "{": "{",
                    "}": "}",
                    "%": "%",
                    "&": "&",
                    "_": "_",
                    "#": "#",
                    "$": "$",
                    "|": "‖",
                    ",": " ",
                    ";": " ",
                    ":": " ",
                    " ": " ",
                    "!": "",
                    "\\": "\n",
                }.get(next_char, next_char)
                output_parts.append(escaped)
                position += 2
                continue
            end = position + 1
            while end < total_length and text[end].isalpha():
                end += 1
            command_name = text[position + 1 : end]
            position = end

            if command_name in ("begin", "end"):
                if env_group := extract_balanced_group(text, position):
                    position = env_group[1]
                continue
            if command_name in IGNORED_MODIFIER_COMMANDS:
                while position < total_length and text[position] == " ":
                    position += 1
                continue
            if command_name in TEXT_WRAPPER_COMMANDS:
                if group := extract_balanced_group(text, position):
                    output_parts.append(render_latex_math(group[0]))
                    position = group[1]
                continue
            if command_name == "mathbb":
                if group := extract_balanced_group(text, position):
                    inner = render_latex_math(group[0]).strip()
                    output_parts.append(MATHBB_MAP.get(inner, inner))
                    position = group[1]
                continue
            if command_name in ("frac", "dfrac", "tfrac"):
                num_group = extract_balanced_group(text, position)
                if num_group is not None:
                    den_group = extract_balanced_group(text, num_group[1])
                    if den_group is not None:
                        num_text = wrap_fraction_term(render_latex_math(num_group[0]))
                        den_text = wrap_fraction_term(render_latex_math(den_group[0]))
                        fraction_text = f"{num_text}/{den_text}"
                        next_index = den_group[1]
                        while next_index < total_length and text[next_index] == " ":
                            next_index += 1
                        if next_index < total_length and (
                            text[next_index].isalnum() or text[next_index] == "("
                        ):
                            fraction_text = f"({fraction_text})"
                        output_parts.append(fraction_text)
                        position = den_group[1]
                        continue
            if command_name == "binom":
                top_group = extract_balanced_group(text, position)
                if top_group is not None:
                    bot_group = extract_balanced_group(text, top_group[1])
                    if bot_group is not None:
                        output_parts.append(
                            f"C({render_latex_math(top_group[0])}, {render_latex_math(bot_group[0])})"
                        )
                        position = bot_group[1]
                        continue
            if command_name == "sqrt":
                deg_group = extract_balanced_group(text, position, "[", "]")
                arg_pos = deg_group[1] if deg_group is not None else position
                if rad_group := extract_balanced_group(text, arg_pos):
                    rad_text = render_latex_math(rad_group[0]).strip()
                    prefix = (
                        f"{format_superscript(render_latex_math(deg_group[0]))}√"
                        if deg_group is not None
                        else "√"
                    )
                    if len(rad_text) <= 2 and SIMPLE_ALNUM_TOKEN_RE.match(rad_text):
                        output_parts.append(f"{prefix}{rad_text}")
                    else:
                        output_parts.append(f"{prefix}({rad_text})")
                    position = rad_group[1]
                    continue
            if command_name == "pmod" and (group := extract_balanced_group(text, position)):
                output_parts.append(f" (mod {render_latex_math(group[0]).strip()})")
                position = group[1]
                continue
            if (accent := COMBINING_ACCENTS.get(command_name)) and (
                group := extract_balanced_group(text, position)
            ):
                inner = render_latex_math(group[0]).strip()
                if len(inner) == 1:
                    output_parts.append(f"{inner}{accent}")
                elif inner:
                    output_parts.append(f"{inner[0]}{accent}{inner[1:]}")
                position = group[1]
                continue
            if command_name in NAMED_OPERATOR_COMMANDS:
                if output_parts and output_parts[-1] and output_parts[-1][-1].isalnum():
                    output_parts.append(" ")
                output_parts.append(command_name)
                if position < total_length and text[position].isalpha():
                    output_parts.append(" ")
                continue
            if symbol := LATEX_COMMAND_SYMBOLS.get(command_name):
                if (
                    symbol.isalpha()
                    and output_parts
                    and output_parts[-1]
                    and output_parts[-1][-1].isalnum()
                ):
                    output_parts.append(" ")
                output_parts.append(symbol)
                if position < total_length and text[position] == " ":
                    if position + 1 < total_length and text[position + 1] not in ")]},.;:^_ ":
                        output_parts.append(" ")
                    position += 1
                continue
            output_parts.append(command_name)
            continue

        if char == "^":
            atom, position = extract_script_atom(text, position + 1)
            output_parts.append(format_superscript(atom))
            continue
        if char == "_":
            atom, position = extract_script_atom(text, position + 1)
            output_parts.append(format_subscript(atom))
            continue
        if char == "{" and (group := extract_balanced_group(text, position)):
            output_parts.append(render_latex_math(group[0]))
            position = group[1]
            continue
        if char == "&":
            output_parts.append(" ")
            position += 1
            continue
        output_parts.append(char)
        position += 1

    rendered_lines = [" ".join(line.split()) for line in "".join(output_parts).splitlines()]
    return "\n".join(line for line in rendered_lines if line)


def is_likely_math_dollar_span(expr: str) -> bool:
    """Distinguish `$math$` spans from accidental prose between two USD `$1,000` amounts."""
    stripped = expr.strip()
    if not stripped or expr[0].isspace() or expr[-1].isspace():
        return False
    if PURE_CURRENCY_SPAN_RE.match(stripped):
        return False
    if CURRENCY_LEAD_PROSE_RE.match(stripped) and any(
        "\u4e00" <= ch <= "\u9fff" for ch in stripped
    ):
        return False
    return not (
        stripped[0].isdigit()
        and not any(
            token in stripped for token in ("\\", "^", "_", "=", "<", ">", "+", "-", "*", "/", "%")
        )
    )


def extract_balanced_group(
    text: str,
    position: int,
    open_char: str = "{",
    close_char: str = "}",
) -> tuple[str, int] | None:
    """Read a balanced `{...}` or `[...]` group at `position`, returning `(inner_content, next_pos)`."""
    while position < len(text) and text[position] == " ":
        position += 1
    if position >= len(text) or text[position] != open_char:
        return None
    depth = 1
    index = position + 1
    start = index
    while index < len(text) and depth > 0:
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            index += 2
            continue
        if char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth == 0:
                return (text[start:index], index + 1)
        index += 1
    return (text[start:], len(text))


def extract_script_atom(text: str, position: int) -> tuple[str, int]:
    """Extract the argument of `^` or `_` starting at `position` (`{...}`, `\\cmd`, or single char)."""
    if grouped := extract_balanced_group(text, position):
        return (render_latex_math(grouped[0]), grouped[1])
    while position < len(text) and text[position] == " ":
        position += 1
    if position >= len(text):
        return ("", position)
    if text[position] == "\\":
        end = position + 1
        if end < len(text) and text[end].isalpha():
            while end < len(text) and text[end].isalpha():
                end += 1
        elif end < len(text):
            end += 1
        return (render_latex_math(text[position:end]), end)
    return (text[position], position + 1)


def format_superscript(rendered: str) -> str:
    """Format a rendered exponent using Unicode superscripts when complete, else `^token` / `^(expr)`."""
    value = rendered.strip()
    if not value:
        return ""
    if all(char in SUPERSCRIPT_CHARS for char in value):
        return value.translate(SUPERSCRIPT_MAP)
    if len(value) == 1 or COMPACT_SCRIPT_TOKEN_RE.match(value):
        return f"^{value}"
    return f"^({value})"


def format_subscript(rendered: str) -> str:
    """Format short numeric/index subscripts in Unicode (`c₀`, `B₂₁`, `xᵢ₊₁`), and word tags as `_eff`."""
    value = rendered.strip()
    if not value:
        return ""
    alpha_count = sum(1 for char in value if char.isalpha())
    if alpha_count <= 1 and all(char in SUBSCRIPT_CHARS for char in value):
        return value.translate(SUBSCRIPT_MAP)
    if len(value) == 1 or COMPACT_SCRIPT_TOKEN_RE.match(value):
        return f"_{value}"
    return f"_({value})"


def wrap_fraction_term(term: str) -> str:
    """Parenthesize compound numerators or denominators so inline `a/b` remains unambiguous."""
    cleaned = term.strip()
    if (
        len(cleaned) > 1
        and COMPOUND_MATH_EXPR_RE.search(cleaned)
        and not (cleaned.startswith("(") and cleaned.endswith(")"))
    ):
        return f"({cleaned})"
    return cleaned
