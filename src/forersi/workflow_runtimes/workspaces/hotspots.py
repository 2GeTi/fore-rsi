# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure-Python cross-language hotspot symbol line-number map (`shared/codebase_hotspots.md`).

Generates a `< 4 KB` structural symbol span table across Python (`ast`), Rust, Go, Java/Kotlin/Scala,
C#, Swift, TypeScript/JavaScript, C/C++/Zig, Ruby/Lua, and SQL source files with zero external
dependencies so `Explorer`, `Maintainer`, and `Checker` jump straight to exact `Lstart-Lend` class,
type, and function spans instead of exploratory 100-line `read_file` slicing.
"""

from __future__ import annotations

import ast
import os
import re
from bisect import bisect_left
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from forersi.utils.paths import replace_path
from forersi.workflow_runtimes.knowledge.shared_docs import CODEBASE_HOTSPOTS_FILENAME

_DEFAULT_MAX_HOTSPOTS_BYTES = 3_900
_MAX_SCANNED_FILE_BYTES = 1_048_576
_MAX_SCANNED_FILES = 512

__all__ = [
    "CODEBASE_HOTSPOTS_FILENAME",
    "build_codebase_hotspots_markdown",
    "write_codebase_hotspots",
]

_IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "node_modules",
        "target",
        "dist",
        "build",
        "_site",
        "out",
        "coverage",
        "vendor",
        "third_party",
        "3rdparty",
        "external",
        "artifacts",
        "outputs",
        "checkpoints",
        "wandb",
        "logs",
        "tmp",
        "temp",
    }
)

_PYTHON_EXTS = frozenset({".py"})
_RUST_EXTS = frozenset({".rs"})
_GO_EXTS = frozenset({".go"})
_JVM_CS_SWIFT_EXTS = frozenset({".java", ".kt", ".scala", ".cs", ".swift"})
_TS_JS_EXTS = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"})
_C_FAMILY_EXTS = frozenset(
    {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".cu", ".cuh", ".zig"}
)
_RUBY_EXTS = frozenset({".rb"})
_LUA_EXTS = frozenset({".lua"})
_SQL_EXTS = frozenset({".sql"})
_SUPPORTED_HOTSPOT_EXTS = (
    _PYTHON_EXTS
    | _RUST_EXTS
    | _GO_EXTS
    | _JVM_CS_SWIFT_EXTS
    | _TS_JS_EXTS
    | _C_FAMILY_EXTS
    | _RUBY_EXTS
    | _LUA_EXTS
    | _SQL_EXTS
)

type _BraceLangMode = Literal["rust", "c_family", "ts_js", "go", "jvm_cs_swift"]

_CONTROL_KEYWORDS = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "else",
        "return",
        "sizeof",
        "alignof",
        "decltype",
        "static_assert",
        "typeof",
        "delete",
        "new",
    }
)

_RUST_FN_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:(?:async|unsafe|const|extern(?:\s+\"[^\"]*\")?)\s+)*fn\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_RUST_TYPE_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_RUST_IMPL_RE = re.compile(
    r"^\s*(?:unsafe\s+)?impl(?:\s*<[^>]*>)?\s+([A-Za-z_][A-Za-z0-9_:<>'_, ]*?(?:\s+for\s+[A-Za-z_][A-Za-z0-9_:]*)?)(?:\s*(?:<|\{|where\b|$))"
)

_TS_TYPE_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(class|interface|enum|type)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"
)
_TS_FN_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)\b"
)
_TS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)(?:const|let)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"
)

_CUDA_KERNEL_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(__global__|__device__)\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?"
    r"(?:(?:inline|static|constexpr|__forceinline__)\s+)*[\w:<>*&\s]+?\b([A-Za-z_][A-Za-z0-9_:]*)\s*\("
)
_CPP_TYPE_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?\b(class|struct|namespace)\s+(?:[A-Z0-9_]+\s+)?([A-Za-z_][A-Za-z0-9_]*)\b"
)
_CPP_FN_RE = re.compile(
    r"^[ \t]{0,4}(?:template\s*<[^>]*>\s*)?(?:(?:inline|static|virtual|constexpr|explicit|extern|__host__)\s+)*"
    r"[A-Za-z_][\w:<>*&\s]{0,64}?\b([A-Za-z_~][A-Za-z0-9_:]*)\s*\("
)

_GO_TYPE_RE = re.compile(r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(struct|interface)\b")
_GO_FN_RE = re.compile(
    r"^\s*func\s+(?:\(\s*(?:[A-Za-z_][A-Za-z0-9_]*\s+)?\*?([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?\s*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\b"
)

_JVM_CS_SWIFT_TYPE_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|open|final|abstract|sealed|static|data|case|partial| actor)\s+)*"
    r"(class|interface|enum|struct|object|trait|record|protocol|actor)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_JVM_CS_SWIFT_FN_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|open|override|final|static|async|virtual|suspend|inline)\s+)*"
    r"(?:(?:fun|func|def)\s+([A-Za-z_][A-Za-z0-9_]*)|(?:[A-Za-z_][\w<>\[\]?,.\s]{0,48}\s+)([A-Za-z_][A-Za-z0-9_]*))\s*(?:<[^>]*>)?\s*\("
)

_ZIG_TYPE_RE = re.compile(
    r"^\s*(?:pub\s+)?const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:packed\s+|extern\s+)?(struct|enum|union)\b"
)
_ZIG_FN_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:export\s+|inline\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)

_RUBY_DECL_RE = re.compile(r"^\s*(class|module|def)\s+(?:self\.)?([A-Za-z_][A-Za-z0-9_!?=]*)")
_RUBY_PREFIX_OPEN_RE = re.compile(
    r"^\s*(?:(?:[A-Za-z_][A-Za-z0-9_]*\s*(?:[+\-*/%&|^]?=|\|\|=|&&=)\s*)|return\s+|<<\s*)?"
    r"(class|module|def|case|begin|for|if|unless|while|until)\b"
)
_RUBY_DO_BLOCK_RE = re.compile(r"\bdo(?:\s*\|[^|]*\|)?\s*$")
_RUBY_END_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_:.])\bend\b(?![?!:])")

_LUA_FN_DECL_RE = re.compile(
    r"^\s*(?:local\s+)?function\s+([A-Za-z_][A-Za-z0-9_.:]*)\s*\("
    r"|^[ \t]{0,2}(?:local\s+)?([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*function\s*\("
)
_LUA_BLOCK_TOKEN_RE = re.compile(r"(?<!\.)\b(function|if|do|end)\b")

_SQL_CREATE_RE = re.compile(
    r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:(?:TEMP|TEMPORARY|MATERIALIZED|UNIQUE)\s+)*"
    r"(TABLE|VIEW|FUNCTION|PROCEDURE|INDEX|TRIGGER)\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z0-9_.\"']+)",
    flags=re.IGNORECASE,
)
_SQL_CTE_RE = re.compile(
    r"^\s*(?:WITH(?:\s+RECURSIVE)?|,)\s+([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(",
    flags=re.IGNORECASE,
)
_DOLLAR_TAG_RE = re.compile(r"\$[A-Za-z0-9_]*\$")
_BRACE_LEX_TOKEN_RE = re.compile(r'//|/\*|"""|[bc]?r#+"|[bc]?r"|R"[^()\\\s]{0,16}\(|["\'`{};\[\]]')
_DOUBLE_QUOTE_SCAN_RE = re.compile(r'\\.|"')
_SINGLE_QUOTE_SCAN_RE = re.compile(r"\\.|'")
_BACKTICK_SCAN_RE = re.compile(r"\\.|`")
_BLOCK_COMMENT_SCAN_RE = re.compile(r"/\*|\*/")


@dataclass(frozen=True, slots=True)
class _HotspotSymbolSpan:
    """One top-level or major class, type, or function symbol with 1-indexed line span."""

    label: str
    start_line: int
    end_line: int

    @property
    def span_lines(self) -> int:
        """Return total spanned lines (`>= 1`)."""
        return max(1, self.end_line - self.start_line + 1)

    def format_compact(self) -> str:
        """Format as ``label Lstart-Lend`` (or ``label Lstart`` on single-line declarations)."""
        if self.end_line <= self.start_line:
            return f"`{self.label}` L{self.start_line}"
        return f"`{self.label}` L{self.start_line}-L{self.end_line}"


@dataclass(frozen=True, slots=True)
class _HotspotFileEntry:
    """Ranked source file with total line count and top extracted symbol spans."""

    relative_path: str
    line_count: int
    symbols: tuple[_HotspotSymbolSpan, ...]
    priority_score: float


# ------------------------------------------------------------------
# Primary workspace scanner and `< 4 KB` Markdown writer
# ------------------------------------------------------------------


def write_codebase_hotspots(
    workspace_directory: Path,
    shared_directory: Path,
    *,
    max_bytes: int = _DEFAULT_MAX_HOTSPOTS_BYTES,
) -> Path | None:
    """Scan `workspace_directory` and atomically write `<shared_directory>/codebase_hotspots.md`."""
    ws_resolved = workspace_directory.expanduser().resolve()
    if not ws_resolved.is_dir():
        return None
    markdown = build_codebase_hotspots_markdown(ws_resolved, max_bytes=max_bytes)
    if not markdown:
        return None
    target = shared_directory.expanduser().resolve() / CODEBASE_HOTSPOTS_FILENAME
    tmp_target = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with suppress(OSError):
        target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        tmp_target.write_text(markdown, encoding="utf-8")
        with suppress(OSError):
            os.chmod(tmp_target, 0o644)
        replace_path(tmp_target, target)
        return target
    with suppress(OSError):
        tmp_target.unlink(missing_ok=True)
    return None


def build_codebase_hotspots_markdown(
    workspace_directory: Path,
    *,
    max_bytes: int = _DEFAULT_MAX_HOTSPOTS_BYTES,
) -> str:
    """Render a `< 4 KB` Markdown hotspot symbol table for `workspace_directory`."""
    entries, total_files, total_lines = _scan_workspace_hotspots(workspace_directory)
    if not entries:
        return ""

    effective_cap = max(512, min(4_000, int(max_bytes)))
    header_lines = [
        "# Codebase Hotspot Symbol Map",
        "",
        f"- Source checkout: `{workspace_directory.expanduser().resolve()}` ({total_files} source file(s), {total_lines:,} total lines).",
        "- Open files <= 800 lines in full, or jump directly to exact `Lstart-Lend` symbol spans below instead of blind 100-line slicing:",
        "",
    ]
    lines = list(header_lines)
    used_bytes = sum(len((ln + "\n").encode("utf-8")) for ln in lines)
    reserve_footer = 110
    included = 0

    for entry in entries:
        sym_limit = 8 if included < 8 else 5
        sym_parts = [sym.format_compact() for sym in entry.symbols[:sym_limit]]
        sym_tail = (
            f" (+{len(entry.symbols) - len(sym_parts)} more)"
            if len(entry.symbols) > len(sym_parts)
            else ""
        )
        sym_clause = f": {', '.join(sym_parts)}{sym_tail}" if sym_parts else ""
        bullet = f"- `{entry.relative_path}` ({entry.line_count}L){sym_clause}"
        bullet_bytes = len((bullet + "\n").encode("utf-8"))
        if used_bytes + bullet_bytes + reserve_footer > effective_cap:
            if sym_parts:
                short_parts = sym_parts[:3]
                short_bullet = (
                    f"- `{entry.relative_path}` ({entry.line_count}L): {', '.join(short_parts)}"
                )
                short_bytes = len((short_bullet + "\n").encode("utf-8"))
                if used_bytes + short_bytes + reserve_footer <= effective_cap:
                    lines.append(short_bullet)
                    used_bytes += short_bytes
                    included += 1
            break
        lines.append(bullet)
        used_bytes += bullet_bytes
        included += 1

    omitted = max(0, total_files - included)
    if omitted > 0:
        footer = f"\n- ({omitted} smaller/auxiliary file(s) omitted to stay under 4 KB; locate additional symbols with `rg`.)"
        if used_bytes + len((footer + "\n").encode("utf-8")) <= effective_cap:
            lines.append(footer)

    rendered = "\n".join(lines).rstrip() + "\n"
    if len(rendered.encode("utf-8")) > effective_cap:
        rendered = (
            rendered.encode("utf-8")[: effective_cap - 1]
            .decode("utf-8", errors="ignore")
            .rsplit("\n", 1)[0]
            .rstrip()
            + "\n"
        )
    return rendered


def _scan_workspace_hotspots(
    workspace_directory: Path,
) -> tuple[tuple[_HotspotFileEntry, ...], int, int]:
    """Walk `workspace_directory` and return `(ranked_entries, total_source_files, total_lines)`."""
    root = workspace_directory.expanduser().resolve()
    if not root.is_dir():
        return (), 0, 0

    candidates: list[tuple[str, Path, int]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d.lower() not in _IGNORED_DIR_NAMES
        )
        cur_dir = Path(dirpath)
        for fname in sorted(filenames):
            if fname.startswith(".") or fname.endswith((".min.js", ".min.cjs", ".d.ts")):
                continue
            fpath = cur_dir / fname
            ext = fpath.suffix.lower()
            if ext not in _SUPPORTED_HOTSPOT_EXTS or fpath.is_symlink():
                continue
            with suppress(OSError):
                st = fpath.stat()
                if 0 < st.st_size <= _MAX_SCANNED_FILE_BYTES:
                    rel = fpath.resolve().relative_to(root).as_posix()
                    candidates.append((rel, fpath, st.st_size))

    if len(candidates) > _MAX_SCANNED_FILES:
        candidates.sort(key=lambda item: (-item[2], item[0]))
        candidates = candidates[:_MAX_SCANNED_FILES]

    entries: list[_HotspotFileEntry] = []
    total_lines = 0
    for rel_posix, fpath, _ in candidates:
        text = ""
        with suppress(OSError, UnicodeDecodeError):
            text = fpath.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            continue
        raw_lines = text.splitlines()
        line_count = len(raw_lines)
        total_lines += line_count
        symbols = _extract_symbols_for_file(fpath.suffix.lower(), text, raw_lines)
        score = _score_hotspot_file(rel_posix, line_count, symbols)
        entries.append(
            _HotspotFileEntry(
                relative_path=rel_posix,
                line_count=line_count,
                symbols=symbols,
                priority_score=score,
            )
        )

    entries.sort(key=lambda e: (-e.priority_score, e.relative_path))
    return tuple(entries), len(entries), total_lines


# ------------------------------------------------------------------
# Per-language structural symbol scanners
# ------------------------------------------------------------------


def _extract_symbols_for_file(
    ext: str,
    source_text: str,
    lines: Sequence[str],
) -> tuple[_HotspotSymbolSpan, ...]:
    """Dispatch `source_text` to the matching language symbol span extractor."""
    if ext in _PYTHON_EXTS:
        return _extract_python_symbols(source_text)
    if ext in _RUST_EXTS:
        return _extract_rust_symbols(lines)
    if ext in _GO_EXTS:
        return _extract_go_symbols(lines)
    if ext in _JVM_CS_SWIFT_EXTS:
        return _extract_jvm_cs_swift_symbols(lines)
    if ext in _TS_JS_EXTS:
        return _extract_ts_js_symbols(lines)
    if ext in _C_FAMILY_EXTS:
        return _extract_c_family_symbols(lines, ext=ext)
    if ext in _RUBY_EXTS:
        return _extract_ruby_symbols(lines)
    if ext in _LUA_EXTS:
        return _extract_lua_symbols(lines)
    if ext in _SQL_EXTS:
        return _extract_sql_symbols(lines)
    return ()


def _extract_python_symbols(source_text: str) -> tuple[_HotspotSymbolSpan, ...]:
    """Extract Python top-level classes/functions and major class methods via stdlib `ast`."""
    try:
        tree = ast.parse(source_text)
    except (SyntaxError, ValueError):
        return ()

    spans: list[_HotspotSymbolSpan] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end_ln = node.end_lineno or node.lineno
            spans.append(_HotspotSymbolSpan(f"class {node.name}", node.lineno, end_ln))
            if (end_ln - node.lineno) >= 25:
                methods = [
                    child
                    for child in node.body
                    if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef)
                ]
                methods.sort(
                    key=lambda m: (
                        0 if m.name == "__init__" else (2 if m.name.startswith("_") else 1),
                        -((m.end_lineno or m.lineno) - m.lineno),
                        m.lineno,
                    )
                )
                for method in sorted(methods[:4], key=lambda m: m.lineno):
                    m_end = method.end_lineno or method.lineno
                    spans.append(
                        _HotspotSymbolSpan(f"{node.name}.{method.name}", method.lineno, m_end)
                    )
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            end_ln = node.end_lineno or node.lineno
            spans.append(_HotspotSymbolSpan(node.name, node.lineno, end_ln))
    return _rank_file_symbols(spans)


def _extract_rust_symbols(lines: Sequence[str]) -> tuple[_HotspotSymbolSpan, ...]:
    """Extract Rust `struct`, `enum`, `trait`, `impl`, and `fn` spans with lifetime-safe brace matching."""
    brace_index: _BraceSpanIndex | None = None
    spans: list[_HotspotSymbolSpan] = []
    for idx, line in enumerate(lines):
        if (
            "fn " not in line
            and "impl" not in line
            and "struct " not in line
            and "enum " not in line
            and "trait " not in line
        ):
            continue
        if m_type := _RUST_TYPE_RE.match(line):
            if brace_index is None:
                brace_index = _BraceSpanIndex.build(lines, lang="rust")
            kind, name = m_type.group(1), m_type.group(2)
            end_ln = brace_index.find_block_end(idx, max_header_lines=24)
            spans.append(_HotspotSymbolSpan(f"{kind} {name}", idx + 1, end_ln))
        elif m_impl := _RUST_IMPL_RE.match(line):
            if brace_index is None:
                brace_index = _BraceSpanIndex.build(lines, lang="rust")
            raw_target = re.sub(r"<[^>]*>", "", m_impl.group(1))
            target = " ".join(raw_target.split())
            end_ln = brace_index.find_block_end(idx, max_header_lines=24)
            spans.append(_HotspotSymbolSpan(f"impl {target}", idx + 1, end_ln))
        elif m_fn := _RUST_FN_RE.match(line):
            if brace_index is None:
                brace_index = _BraceSpanIndex.build(lines, lang="rust")
            name = m_fn.group(1)
            end_ln = brace_index.find_block_end(idx, require_body=True, max_header_lines=24)
            if end_ln > 0:
                spans.append(_HotspotSymbolSpan(f"fn {name}", idx + 1, end_ln))
    return _rank_file_symbols(spans)


def _extract_go_symbols(lines: Sequence[str]) -> tuple[_HotspotSymbolSpan, ...]:
    """Extract Go `type ... struct/interface` and top-level `func` / receiver methods."""
    brace_index = _BraceSpanIndex.build(lines, lang="go")
    spans: list[_HotspotSymbolSpan] = []
    for idx, line in enumerate(lines):
        if m_type := _GO_TYPE_RE.match(line):
            name, kind = m_type.group(1), m_type.group(2)
            end_ln = brace_index.find_block_end(idx)
            spans.append(_HotspotSymbolSpan(f"{kind} {name}", idx + 1, end_ln))
        elif m_fn := _GO_FN_RE.match(line):
            recv, name = m_fn.group(1), m_fn.group(2)
            end_ln = brace_index.find_block_end(idx, require_body=True)
            if end_ln > 0:
                label = f"{recv}.{name}" if recv else f"func {name}"
                spans.append(_HotspotSymbolSpan(label, idx + 1, end_ln))
    return _rank_file_symbols(spans)


def _extract_jvm_cs_swift_symbols(lines: Sequence[str]) -> tuple[_HotspotSymbolSpan, ...]:
    """Extract classes, interfaces, structs, traits, and methods across Java/Kotlin/Scala/C#/Swift."""
    brace_index = _BraceSpanIndex.build(lines, lang="jvm_cs_swift")
    spans: list[_HotspotSymbolSpan] = []
    for idx, line in enumerate(lines):
        if m_type := _JVM_CS_SWIFT_TYPE_RE.match(line):
            kind, name = m_type.group(1), m_type.group(2)
            end_ln = brace_index.find_block_end(idx)
            spans.append(_HotspotSymbolSpan(f"{kind} {name}", idx + 1, end_ln))
        elif m_fn := _JVM_CS_SWIFT_FN_RE.match(line):
            name = m_fn.group(1) or m_fn.group(2) or ""
            if name and name not in _CONTROL_KEYWORDS:
                end_ln = brace_index.find_block_end(idx, require_body=True, max_header_lines=8)
                if end_ln > 0:
                    spans.append(_HotspotSymbolSpan(name, idx + 1, end_ln))
    return _rank_file_symbols(spans)


def _extract_ts_js_symbols(lines: Sequence[str]) -> tuple[_HotspotSymbolSpan, ...]:
    """Extract TypeScript / JavaScript classes, interfaces, types, and functions."""
    brace_index = _BraceSpanIndex.build(lines, lang="ts_js")
    spans: list[_HotspotSymbolSpan] = []
    for idx, line in enumerate(lines):
        if m_type := _TS_TYPE_RE.match(line):
            kind, name = m_type.group(1), m_type.group(2)
            end_ln = (
                _find_statement_end(lines, idx)
                if kind == "type" and "{" not in line
                else brace_index.find_block_end(idx)
            )
            spans.append(_HotspotSymbolSpan(f"{kind} {name}", idx + 1, end_ln))
        elif m_fn := _TS_FN_RE.match(line):
            end_ln = brace_index.find_block_end(idx, require_body=True)
            if end_ln > 0:
                spans.append(_HotspotSymbolSpan(m_fn.group(1), idx + 1, end_ln))
        elif m_arr := _TS_ARROW_RE.match(line):
            end_ln = brace_index.find_block_end(idx)
            spans.append(_HotspotSymbolSpan(m_arr.group(1), idx + 1, end_ln))
    return _rank_file_symbols(spans)


def _extract_c_family_symbols(
    lines: Sequence[str],
    *,
    ext: str,
) -> tuple[_HotspotSymbolSpan, ...]:
    """Extract C/C++/CUDA/Zig types and functions via digit-separator-safe brace matching."""
    brace_index = _BraceSpanIndex.build(lines, lang="c_family")
    spans: list[_HotspotSymbolSpan] = []
    if ext == ".zig":
        for idx, line in enumerate(lines):
            if m_ztype := _ZIG_TYPE_RE.match(line):
                name, kind = m_ztype.group(1), m_ztype.group(2)
                end_ln = brace_index.find_block_end(idx)
                spans.append(_HotspotSymbolSpan(f"{kind} {name}", idx + 1, end_ln))
            elif m_zfn := _ZIG_FN_RE.match(line):
                name = m_zfn.group(1)
                end_ln = brace_index.find_block_end(idx, require_body=True)
                if end_ln > 0:
                    spans.append(_HotspotSymbolSpan(f"fn {name}", idx + 1, end_ln))
        return _rank_file_symbols(spans)

    idx = 0
    total = len(lines)
    while idx < total:
        line = lines[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "#", "/*")):
            idx += 1
            continue
        window = " ".join(s.strip() for s in lines[idx : min(total, idx + 3)])
        if m_cuda := _CUDA_KERNEL_RE.match(window):
            qual, name = m_cuda.group(1), m_cuda.group(2)
            if name not in _CONTROL_KEYWORDS:
                end_ln = brace_index.find_block_end(idx, require_body=True)
                if end_ln > 0:
                    spans.append(_HotspotSymbolSpan(f"{qual} {name}", idx + 1, end_ln))
                    idx = max(idx + 1, end_ln)
                    continue
        if m_type := _CPP_TYPE_RE.match(line):
            kind, name = m_type.group(1), m_type.group(2)
            end_ln = brace_index.find_block_end(idx, require_body=True, max_header_lines=8)
            if end_ln > 0:
                spans.append(_HotspotSymbolSpan(f"{kind} {name}", idx + 1, end_ln))
        elif m_fn := _CPP_FN_RE.match(line):
            name = m_fn.group(1)
            bare_name = name.rsplit("::", 1)[-1].lstrip("~")
            if bare_name and bare_name not in _CONTROL_KEYWORDS:
                end_ln = brace_index.find_block_end(idx, require_body=True, max_header_lines=10)
                if end_ln > 0:
                    spans.append(_HotspotSymbolSpan(name, idx + 1, end_ln))
        idx += 1
    return _rank_file_symbols(spans)


def _extract_lua_symbols(lines: Sequence[str]) -> tuple[_HotspotSymbolSpan, ...]:
    """Extract Lua `function` / `local function` / `M.fn = function` spans with `--` and `#` fidelity."""
    sanitized = _strip_lua_comments_and_strings(lines)
    spans: list[_HotspotSymbolSpan] = []
    total = len(sanitized)
    for idx, clean_line in enumerate(sanitized):
        m_decl = _LUA_FN_DECL_RE.match(clean_line)
        if not m_decl:
            continue
        name = m_decl.group(1) or m_decl.group(2) or ""
        if not name:
            continue
        depth = 0
        opened = False
        end_ln = idx + 1
        for cur in range(idx, total):
            for tok_match in _LUA_BLOCK_TOKEN_RE.finditer(sanitized[cur]):
                tok = tok_match.group(1)
                if tok in ("function", "if", "do"):
                    depth += 1
                    opened = True
                elif tok == "end" and opened:
                    depth -= 1
                    if depth <= 0:
                        end_ln = cur + 1
                        break
            if opened and depth <= 0:
                break
        spans.append(_HotspotSymbolSpan(name, idx + 1, end_ln))
    return _rank_file_symbols(spans)


def _extract_ruby_symbols(lines: Sequence[str]) -> tuple[_HotspotSymbolSpan, ...]:
    """Extract Ruby `class`, `module`, and `def` spans without conflating trailing `if/unless` modifiers."""
    sanitized = _strip_ruby_comments_and_strings(lines)
    spans: list[_HotspotSymbolSpan] = []
    total = len(sanitized)
    for idx, clean_line in enumerate(sanitized):
        m_decl = _RUBY_DECL_RE.match(clean_line)
        if not m_decl:
            continue
        kind, name = m_decl.group(1), m_decl.group(2)
        depth = 0
        opened = False
        end_ln = idx + 1
        for cur in range(idx, total):
            for clause in sanitized[cur].split(";"):
                if not clause.strip():
                    continue
                if _RUBY_PREFIX_OPEN_RE.match(clause) or _RUBY_DO_BLOCK_RE.search(clause):
                    depth += 1
                    opened = True
                for _ in _RUBY_END_TOKEN_RE.finditer(clause):
                    if opened:
                        depth -= 1
                        if depth <= 0:
                            end_ln = cur + 1
                            break
                if opened and depth <= 0:
                    break
            if opened and depth <= 0:
                break
        label = name if kind == "def" else f"{kind} {name}"
        spans.append(_HotspotSymbolSpan(label, idx + 1, end_ln))
    return _rank_file_symbols(spans)


def _extract_sql_symbols(lines: Sequence[str]) -> tuple[_HotspotSymbolSpan, ...]:
    """Extract SQL `CREATE TABLE/VIEW/FUNCTION/PROCEDURE/INDEX` statements and named CTEs."""
    spans: list[_HotspotSymbolSpan] = []
    for idx, line in enumerate(lines):
        if m_create := _SQL_CREATE_RE.match(line):
            kind = m_create.group(1).upper()
            name = m_create.group(2).strip("\"'")
            end_ln = _find_sql_statement_end(lines, idx)
            spans.append(_HotspotSymbolSpan(f"{kind} {name}", idx + 1, end_ln))
        elif m_cte := _SQL_CTE_RE.match(line):
            cte_name = m_cte.group(1)
            end_ln = _find_paren_block_end(lines, idx)
            spans.append(_HotspotSymbolSpan(f"CTE {cte_name}", idx + 1, end_ln))
    return _rank_file_symbols(spans)


# ------------------------------------------------------------------
# Comment/string-aware block end finders and file ranking helpers
# ------------------------------------------------------------------


def _consume_rust_char_literal(line: str, pos: int) -> int:
    """Return index past closing `'` if `line[pos]` opens a Rust char literal, else `pos + 1` (lifetime)."""
    n = len(line)
    if (pos + 1) >= n:
        return pos + 1
    if line[pos + 1] == "\\":
        cur = pos + 3
        limit = min(n, pos + 16)
        while cur < limit:
            if line[cur] == "'":
                return cur + 1
            cur += 1
        return pos + 1
    if (pos + 2) < n and line[pos + 1] != "'" and line[pos + 2] == "'":
        return pos + 3
    return pos + 1


def _is_c_digit_separator(line: str, pos: int) -> bool:
    """Return `True` when `line[pos] == "'"` is a C++14/C23/CUDA numeric digit separator (`1'024`)."""
    n = len(line)
    if pos <= 0 or (pos + 1) >= n or not line[pos + 1].isalnum():
        return False
    scan = pos - 1
    if not (line[scan].isalnum() or line[scan] == "_"):
        return False
    while scan > 0 and (line[scan - 1].isalnum() or line[scan - 1] in ("_", ".", "'")):
        scan -= 1
    return line[scan].isdigit()


def _consume_single_line_char_literal(line: str, pos: int) -> int:
    """Consume a single-line C-family `'...'` character literal without poisoning multi-line state."""
    n = len(line)
    cur = pos + 1
    while cur < n:
        if line[cur] == "\\":
            cur += 2
            continue
        if line[cur] == "'":
            return cur + 1
        cur += 1
    return pos + 1


@dataclass(slots=True)
class _BraceStructuralEvent:
    """One top-of-signature `{` block or `;` prototype terminator indexed in a single file pass."""

    line_idx: int
    kind: str
    depth_before: int
    close_line: int


@dataclass(frozen=True, slots=True)
class _BraceSpanIndex:
    """Single-pass per-file structural `{ ... }` and `;` index for O(1) symbol span lookups."""

    line_start_depths: tuple[int, ...]
    event_lines: tuple[int, ...]
    events: tuple[_BraceStructuralEvent, ...]

    @classmethod
    def build(cls, lines: Sequence[str], *, lang: _BraceLangMode) -> _BraceSpanIndex:
        """Tokenize `lines` once using C-accelerated regex jumps and language-specific quote rules."""
        total = len(lines)
        line_start_depths = [0] * total
        events: list[_BraceStructuralEvent] = []
        brace_stack: list[tuple[int, int]] = []
        cur_depth = 0
        bracket_depth = 0
        block_comment_depth = 0
        quote_char: str | None = None
        raw_close_delim: str | None = None
        nested_comments = lang in ("rust", "jvm_cs_swift")

        for idx, line in enumerate(lines):
            line_start_depths[idx] = cur_depth
            pos = 0
            line_len = len(line)
            while pos < line_len:
                if raw_close_delim is not None:
                    end_raw = line.find(raw_close_delim, pos)
                    if end_raw == -1:
                        break
                    pos = end_raw + len(raw_close_delim)
                    raw_close_delim = None
                    continue
                if block_comment_depth > 0:
                    if nested_comments:
                        m_bc = _BLOCK_COMMENT_SCAN_RE.search(line, pos)
                        if m_bc is None:
                            break
                        if m_bc.group(0) == "/*":
                            block_comment_depth += 1
                        else:
                            block_comment_depth -= 1
                        pos = m_bc.end()
                        continue
                    end_bc = line.find("*/", pos)
                    if end_bc == -1:
                        break
                    block_comment_depth = 0
                    pos = end_bc + 2
                    continue
                if quote_char is not None:
                    if quote_char == '"""':
                        end_tq = line.find('"""', pos)
                        if end_tq == -1:
                            break
                        quote_char = None
                        pos = end_tq + 3
                        continue
                    if quote_char == "`" and lang == "go":
                        end_bt = line.find("`", pos)
                        if end_bt == -1:
                            break
                        quote_char = None
                        pos = end_bt + 1
                        continue
                    q_re = (
                        _DOUBLE_QUOTE_SCAN_RE
                        if quote_char == '"'
                        else (_BACKTICK_SCAN_RE if quote_char == "`" else _SINGLE_QUOTE_SCAN_RE)
                    )
                    closed = False
                    while m_q := q_re.search(line, pos):
                        pos = m_q.end()
                        if m_q.group(0) == quote_char:
                            quote_char = None
                            closed = True
                            break
                    if not closed:
                        break
                    continue

                m_tok = _BRACE_LEX_TOKEN_RE.search(line, pos)
                if m_tok is None:
                    break
                tok = m_tok.group(0)
                t_start = m_tok.start()
                pos = m_tok.end()

                if tok == "//":
                    break
                if tok == "/*":
                    block_comment_depth = 1
                    continue
                if tok == '"""':
                    if lang == "jvm_cs_swift":
                        quote_char = '"""'
                    else:
                        quote_char = '"'
                        pos = t_start + 1
                    continue
                if len(tok) >= 2 and tok.endswith('"'):
                    prev_ok = t_start == 0 or not (
                        line[t_start - 1].isalnum() or line[t_start - 1] == "_"
                    )
                    if lang == "rust" and prev_ok:
                        hashes = tok.count("#")
                        raw_close_delim = '"' + ("#" * hashes)
                        continue
                    quote_char = '"'
                    continue
                if len(tok) >= 3 and tok.startswith('R"') and tok.endswith("("):
                    prev_ok = t_start == 0 or not (
                        line[t_start - 1].isalnum() or line[t_start - 1] in ("_", "'")
                    )
                    if lang == "c_family" and prev_ok:
                        delim = tok[2:-1]
                        raw_close_delim = f'){delim}"'
                        continue
                    pos = t_start + 2
                    quote_char = '"'
                    continue
                if tok == '"':
                    quote_char = '"'
                    continue
                if tok == "`":
                    if lang in ("ts_js", "go"):
                        quote_char = "`"
                    continue
                if tok == "'":
                    if lang == "rust":
                        pos = _consume_rust_char_literal(line, t_start)
                        continue
                    if lang == "c_family":
                        pos = (
                            t_start + 1
                            if _is_c_digit_separator(line, t_start)
                            else _consume_single_line_char_literal(line, t_start)
                        )
                        continue
                    if lang in ("go", "jvm_cs_swift"):
                        pos = _consume_single_line_char_literal(line, t_start)
                        continue
                    quote_char = "'"
                    continue
                if tok == "[":
                    bracket_depth += 1
                elif tok == "]":
                    bracket_depth = max(0, bracket_depth - 1)
                elif tok == "{":
                    ev_idx = -1
                    if bracket_depth == 0:
                        ev_idx = len(events)
                        events.append(
                            _BraceStructuralEvent(
                                line_idx=idx,
                                kind="{",
                                depth_before=cur_depth,
                                close_line=total,
                            )
                        )
                    brace_stack.append((ev_idx, bracket_depth))
                    cur_depth += 1
                elif tok == "}":
                    if brace_stack:
                        ev_idx, saved_bdepth = brace_stack.pop()
                        cur_depth = max(0, cur_depth - 1)
                        if ev_idx >= 0:
                            events[ev_idx].close_line = idx + 1
                        bracket_depth = 0 if cur_depth == 0 else saved_bdepth
                elif tok == ";" and bracket_depth == 0:
                    events.append(
                        _BraceStructuralEvent(
                            line_idx=idx,
                            kind=";",
                            depth_before=cur_depth,
                            close_line=idx + 1,
                        )
                    )

        return cls(
            line_start_depths=tuple(line_start_depths),
            event_lines=tuple(ev.line_idx for ev in events),
            events=tuple(events),
        )

    def find_block_end(
        self,
        start_idx: int,
        *,
        require_body: bool = False,
        max_header_lines: int = 12,
    ) -> int:
        """Return 1-indexed closing-brace line for declaration at `start_idx` (`0` if prototype)."""
        if start_idx < 0 or start_idx >= len(self.line_start_depths):
            return 0 if require_body else (start_idx + 1)
        target_depth = self.line_start_depths[start_idx]
        max_line = start_idx + max_header_lines
        cursor = bisect_left(self.event_lines, start_idx)
        n_events = len(self.events)
        while cursor < n_events:
            ev = self.events[cursor]
            if ev.line_idx > max_line:
                break
            if ev.depth_before < target_depth:
                return 0 if require_body else (start_idx + 1)
            if ev.depth_before == target_depth:
                if ev.kind == ";":
                    return 0 if require_body else ev.close_line
                if ev.kind == "{":
                    return ev.close_line
            cursor += 1
        return 0 if require_body else (start_idx + 1)


def _match_lua_long_bracket(line: str, pos: int) -> tuple[int, str] | None:
    """Match Lua `[=[` at `pos`, returning `(body_pos, ']=]')` or `None`."""
    n = len(line)
    if pos >= n or line[pos] != "[":
        return None
    cur = pos + 1
    eq_count = 0
    while cur < n and line[cur] == "=":
        eq_count += 1
        cur += 1
    if cur < n and line[cur] == "[":
        return cur + 1, "]" + ("=" * eq_count) + "]"
    return None


def _strip_lua_comments_and_strings(lines: Sequence[str]) -> list[str]:
    """Strip Lua `--` / `--[=[...]=]` comments and blank string interiors while preserving `#` operators."""
    out: list[str] = []
    long_close: str | None = None
    long_is_comment = False
    for line_idx, line in enumerate(lines):
        if line_idx == 0 and line.startswith("#!"):
            out.append("")
            continue
        buf: list[str] = []
        pos = 0
        n = len(line)
        while pos < n:
            if long_close is not None:
                end_pos = line.find(long_close, pos)
                if end_pos == -1:
                    break
                pos = end_pos + len(long_close)
                if not long_is_comment:
                    buf.append('""')
                long_close = None
                continue
            if line.startswith("--", pos):
                if lb := _match_lua_long_bracket(line, pos + 2):
                    pos, long_close = lb
                    long_is_comment = True
                    continue
                break
            if line[pos] == "[" and (lb := _match_lua_long_bracket(line, pos)):
                pos, long_close = lb
                long_is_comment = False
                continue
            if line[pos] in ('"', "'"):
                q = line[pos]
                buf.append(q)
                pos += 1
                while pos < n:
                    if line[pos] == "\\":
                        pos += 2
                        continue
                    if line[pos] == q:
                        pos += 1
                        break
                    pos += 1
                buf.append(q)
                continue
            buf.append(line[pos])
            pos += 1
        out.append("".join(buf))
    return out


def _strip_ruby_comments_and_strings(lines: Sequence[str]) -> list[str]:
    """Strip Ruby `#` / `=begin..=end` comments and blank string interiors."""
    out: list[str] = []
    in_embed_doc = False
    for line in lines:
        if in_embed_doc:
            if line.startswith("=end") and (len(line) == 4 or line[4].isspace()):
                in_embed_doc = False
            out.append("")
            continue
        if line.startswith("=begin") and (len(line) == 6 or line[6].isspace()):
            in_embed_doc = True
            out.append("")
            continue
        buf: list[str] = []
        pos = 0
        n = len(line)
        while pos < n:
            ch = line[pos]
            if ch == "#":
                break
            if ch in ('"', "'"):
                q = ch
                buf.append(q)
                pos += 1
                while pos < n:
                    if line[pos] == "\\":
                        pos += 2
                        continue
                    if line[pos] == q:
                        pos += 1
                        break
                    pos += 1
                buf.append(q)
                continue
            buf.append(ch)
            pos += 1
        out.append("".join(buf))
    return out


def _find_statement_end(lines: Sequence[str], start_idx: int) -> int:
    """Return 1-indexed semicolon/end line for a single statement or type alias."""
    for idx in range(start_idx, min(len(lines), start_idx + 30)):
        if ";" in lines[idx]:
            return idx + 1
    return start_idx + 1


def _find_paren_block_end(lines: Sequence[str], start_idx: int) -> int:
    """Return 1-indexed closing-parenthesis line for a SQL CTE `AS (...)` block."""
    depth = 0
    opened = False
    for idx in range(start_idx, len(lines)):
        line = lines[idx].split("--", 1)[0]
        for ch in line:
            if ch == "(":
                depth += 1
                opened = True
            elif ch == ")" and opened:
                depth -= 1
                if depth <= 0:
                    return idx + 1
    return start_idx + 1


def _find_sql_statement_end(lines: Sequence[str], start_idx: int) -> int:
    """Return 1-indexed end line of a SQL `CREATE ...` statement (honoring `$$` and `BEGIN..END`)."""
    dollar_tag: str | None = None
    begin_depth = 0
    for idx in range(start_idx, len(lines)):
        stripped = lines[idx].split("--", 1)[0]
        for match in _DOLLAR_TAG_RE.finditer(stripped):
            tag = match.group(0)
            if dollar_tag is None:
                dollar_tag = tag
            elif dollar_tag == tag:
                dollar_tag = None
        if dollar_tag is not None:
            continue
        upper = stripped.upper()
        if re.search(r"\bBEGIN\b", upper) and not re.search(r"\bBEGIN\s+TRANSACTION\b", upper):
            begin_depth += 1
        if begin_depth > 0 and re.search(r"\bEND\b\s*;", upper):
            begin_depth = max(0, begin_depth - 1)
            if begin_depth == 0:
                return idx + 1
            continue
        if begin_depth == 0 and ";" in stripped:
            return idx + 1
    return len(lines)


def _rank_file_symbols(spans: Sequence[_HotspotSymbolSpan]) -> tuple[_HotspotSymbolSpan, ...]:
    """Deduplicate symbol spans, keep top substantive declarations, and order by line number."""
    deduped: list[_HotspotSymbolSpan] = []
    seen: set[tuple[str, int]] = set()
    for sp in spans:
        key = (sp.label, sp.start_line)
        if key not in seen:
            seen.add(key)
            deduped.append(sp)
    if len(deduped) <= 10:
        return tuple(sorted(deduped, key=lambda s: s.start_line))
    ranked = sorted(
        deduped,
        key=lambda s: (
            0
            if s.label.startswith(
                (
                    "class ",
                    "struct ",
                    "interface ",
                    "trait ",
                    "impl ",
                    "module ",
                    "protocol ",
                    "enum ",
                    "actor ",
                    "record ",
                )
            )
            else 1,
            -s.span_lines,
            s.start_line,
        ),
    )[:10]
    return tuple(sorted(ranked, key=lambda s: s.start_line))


def _score_hotspot_file(
    rel_posix: str,
    line_count: int,
    symbols: Sequence[_HotspotSymbolSpan],
) -> float:
    """Rank substantive source modules ahead of tests and thin index stubs with zero domain bias."""
    low = rel_posix.lower()
    parts = low.split("/")
    fname = parts[-1]
    is_test_or_aux = (
        any(
            p in ("tests", "test", "__tests__", "examples", "docs", "benches", "fixtures")
            for p in parts[:-1]
        )
        or fname.startswith("test_")
        or fname.endswith(
            (
                "_test.py",
                "_test.rs",
                "_test.go",
                ".test.ts",
                ".spec.ts",
                ".test.js",
                "_test.cpp",
                "test.java",
                "tests.cs",
            )
        )
    )
    is_init_stub = (
        fname in ("__init__.py", "mod.rs", "index.ts", "index.js", "package-info.java")
        and line_count < 60
    )
    substantive_syms = sum(1 for sym in symbols if sym.span_lines >= 12)
    symbol_score = min(14, len(symbols)) * 22.0 + min(10, substantive_syms) * 18.0
    size_score = min(1_800, line_count) * 0.25
    base = symbol_score + size_score
    if is_test_or_aux:
        return base * 0.22
    if is_init_stub:
        return base * 0.30
    return base
