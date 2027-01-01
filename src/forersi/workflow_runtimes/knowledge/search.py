# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Local derived SQLite FTS5 + BM25 full-text search index over pure-Markdown knowledge trees.

The derived `.sqlite3` index is stored strictly outside knowledge Git trees (under
`<session>/runtime/cache/knowledge_fts.sqlite3` or `<XDG_CACHE_HOME>/forersi/knowledge-fts/`),
may be deleted at any time without data loss, and syncs incrementally by `(rel_path, mtime_ns, size)`.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import sqlite3
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field

from forersi.workflow_runtimes.knowledge.store import (
    FENCE_RE,
    HTML_COMMENT_RE,
    IGNORED_KNOWLEDGE_ASSET_NAMES,
    INDEX_FILENAME,
    find_enclosing_companion_card,
)
from forersi.workflow_runtimes.subworkflows import resolve_enclosing_parent_session_dir

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "KnowledgeSearchHit",
    "KnowledgeSearchSyncStats",
    "default_knowledge_search_db_path",
    "resolve_knowledge_search_session_dir",
    "search_agent_knowledge",
    "search_knowledge",
    "sync_knowledge_search_index",
    "tokenize_bilingual",
]

_SCHEMA_VERSION = "4"
_SQLITE_BUSY_TIMEOUT_MS = 30_000
_AUTO_FAST_SYNC_DOC_THRESHOLD = 2000
_MAX_APPLICABILITY_CHARS = 4000
_MAX_BOUNDARIES_CHARS = 8000
_MAX_BODY_EXCERPT_CHARS = 18000
_MAX_SNIPPET_CHARS = 260
_MAX_QUERY_TOKENS = 24

_SQLITE_BUSY = 5
_SQLITE_LOCKED = 6
_SQLITE_CORRUPT = 11
_SQLITE_NOTADB = 26

_TOKEN_EXTRACT_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")

_APPLICABILITY_HEADINGS: frozenset[str] = frozenset({"applicability", "适用场景"})
_BOUNDARY_HEADINGS: frozenset[str] = frozenset(
    {"results and boundaries", "效果与边界", "pitfalls and troubleshooting", "常见坑与排查"}
)

type _SyncMode = Literal["auto", "always", "never"]


@dataclass(frozen=True, slots=True)
class KnowledgeSearchHit:
    """One ranked BM25 hit returned by `search_knowledge()`."""

    root: Path
    relative_path: str
    path: Path
    title: str
    summary: str
    score: float
    snippet: str


@dataclass(frozen=True, slots=True)
class KnowledgeSearchSyncStats:
    """Counters reported by `sync_knowledge_search_index()`."""

    db_path: Path
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0


def tokenize_bilingual(text: str) -> str:
    """Tokenize English/ASCII words and CJK character bigrams into space-separated FTS5 terms."""
    if not text:
        return ""
    tokens: list[str] = []
    for match in _TOKEN_EXTRACT_RE.finditer(text.lower()):
        chunk = match.group(0)
        if chunk[0].isascii() or len(chunk) == 1:
            tokens.append(chunk)
        else:
            tokens.extend(chunk[idx : idx + 2] for idx in range(len(chunk) - 1))
    return " ".join(tokens)


def resolve_knowledge_search_session_dir(workflow: object) -> Path:
    """Return the enclosing parent session directory for attached sidecars so all seats share one FTS DB."""
    attached_parent = getattr(workflow, "attached_parent", None)
    if attached_parent is not None:
        parent_dir = getattr(attached_parent, "session_directory", None)
        if isinstance(parent_dir, Path):
            return parent_dir.expanduser().resolve()
    own_dir = getattr(workflow, "session_directory", None)
    if not isinstance(own_dir, Path):
        raise ValueError("Workflow object has no `session_directory` Path.")
    enclosing = resolve_enclosing_parent_session_dir(own_dir)
    if enclosing is not None:
        return enclosing.expanduser().resolve()
    return own_dir.expanduser().resolve()


def default_knowledge_search_db_path(
    roots: Sequence[Path | str] | Path | str,
    *,
    session_directory: Path | None = None,
) -> Path:
    """Return a local cache `.sqlite3` path strictly outside any knowledge package root."""
    if session_directory is not None:
        return (
            session_directory.expanduser().resolve() / "runtime" / "cache" / "knowledge_fts.sqlite3"
        )
    normalized = _normalize_roots(roots)
    digest = hashlib.sha256(
        "\n".join(str(r) for r in sorted(normalized)).encode("utf-8")
    ).hexdigest()[:24]
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        cache_base = Path(xdg_cache).expanduser()
    elif os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        cache_base = Path(local_app) / "cache" if local_app else Path.home() / ".cache"
    else:
        cache_base = Path.home() / ".cache"
    return (cache_base / "forersi" / "knowledge-fts" / f"{digest}.sqlite3").resolve()


def _root_key_token(root_str: str) -> str:
    return "rk" + hashlib.sha256(root_str.encode("utf-8")).hexdigest()[:16]


def _normalize_roots(roots: Sequence[Path | str] | Path | str) -> tuple[Path, ...]:
    raw_items: Sequence[Path | str] = (roots,) if isinstance(roots, (Path, str)) else roots
    ordered: list[Path] = []
    seen: set[Path] = set()
    for item in raw_items:
        cand = Path(item).expanduser().resolve()
        if cand not in seen and cand.is_dir() and not cand.is_symlink():
            seen.add(cand)
            ordered.append(cand)
    return tuple(ordered)


def _ensure_db_outside_roots(db_path: Path, roots: Sequence[Path]) -> Path:
    resolved_db = db_path.expanduser().resolve()
    for root in roots:
        if resolved_db == root or resolved_db.is_relative_to(root):
            raise ValueError(
                f"Derived FTS5 database {resolved_db} must not live inside knowledge root {root}."
            )
    return resolved_db


def _is_corrupt_sqlite_error(error: sqlite3.DatabaseError) -> bool:
    """Return `True` strictly for real on-disk database corruption, never for lock/busy contention."""
    code = getattr(error, "sqlite_errorcode", None)
    if isinstance(code, int):
        primary = code & 0xFF
        if primary in (_SQLITE_BUSY, _SQLITE_LOCKED):
            return False
        if primary in (_SQLITE_CORRUPT, _SQLITE_NOTADB):
            return True
    msg = str(error).lower()
    if "locked" in msg or "busy" in msg:
        return False
    return (
        "database disk image is malformed" in msg
        or "file is not a database" in msg
        or "malformed" in msg
    )


def _remove_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        with suppress(OSError):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)


@contextmanager
def _write_tx(conn: sqlite3.Connection) -> Generator[None]:
    """Run one explicit `BEGIN IMMEDIATE` write transaction to avoid WAL DEFERRED upgrade deadlocks."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.execute("COMMIT")
    except BaseException:
        with suppress(sqlite3.Error):
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        raise


def _open_search_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    for attempt in range(2):
        conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
        try:
            conn.execute(f"PRAGMA busy_timeout = {_SQLITE_BUSY_TIMEOUT_MS};")
            mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
            if not mode_row or str(mode_row[0]).lower() != "wal":
                conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA temp_store = MEMORY;")
            _ensure_schema(conn)
            return conn
        except sqlite3.DatabaseError as error:
            conn.close()
            if attempt == 0 and _is_corrupt_sqlite_error(error):
                _remove_sqlite_files(db_path)
                continue
            raise
    raise RuntimeError(f"Unable to open knowledge search database at {db_path}.")


def _ensure_schema(conn: sqlite3.Connection) -> None:
    # Fast read-only check: zero write locks and zero DDL on every healthy query.
    with suppress(sqlite3.OperationalError):
        row = conn.execute("SELECT value FROM kb_meta WHERE key = 'schema_version'").fetchone()
        if row is not None and row[0] == _SCHEMA_VERSION:
            return

    with _write_tx(conn):
        row = None
        with suppress(sqlite3.OperationalError):
            row = conn.execute("SELECT value FROM kb_meta WHERE key = 'schema_version'").fetchone()
        if row is not None and row[0] == _SCHEMA_VERSION:
            return
        if row is not None and row[0] != _SCHEMA_VERSION:
            conn.execute("DROP TABLE IF EXISTS kb_fts")
            conn.execute("DROP TABLE IF EXISTS kb_docs")
            conn.execute("DROP TABLE IF EXISTS kb_roots")
            conn.execute("DROP TABLE IF EXISTS kb_meta")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS kb_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_roots (
                root_path TEXT PRIMARY KEY,
                index_mtime_ns INTEGER NOT NULL,
                index_size INTEGER NOT NULL,
                doc_count INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_docs (
                doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                root_path TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                mtime_ns INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                snippet TEXT NOT NULL,
                UNIQUE(root_path, rel_path)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_kb_docs_root ON kb_docs(root_path)")
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(
                title_tok,
                summary_tok,
                applicability_tok,
                boundaries_tok,
                body_tok,
                rel_path_tok,
                root_key_tok,
                tokenize='unicode61 remove_diacritics 2'
            )
            """
        )
        conn.execute(
            "INSERT INTO kb_fts(kb_fts, rank) VALUES ('rank', 'bm25(6.0, 4.0, 3.0, 3.0, 1.0, 2.0, 0.0)')"
        )
        conn.execute(
            "INSERT OR REPLACE INTO kb_meta(key, value) VALUES ('schema_version', ?)",
            (_SCHEMA_VERSION,),
        )


def _extract_card_search_fields(
    markdown_text: str,
    *,
    fallback_stem: str,
) -> tuple[str, str, str, str, str, str]:
    """Extract `(title, summary, applicability, boundaries, body_excerpt, snippet)` in one pass."""
    cleaned = HTML_COMMENT_RE.sub("", markdown_text.lstrip("\ufeff"))
    title = ""
    lead_lines: list[str] = []
    app_lines: list[str] = []
    bound_lines: list[str] = []
    body_lines: list[str] = []
    current_bucket: list[str] | None = None
    active_fence: str | None = None

    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if m_fence := FENCE_RE.match(stripped):
            marker = m_fence.group(1)
            if active_fence is None:
                active_fence = marker[0] * len(marker)
            elif stripped.startswith(active_fence[0]) and len(marker) >= len(active_fence):
                active_fence = None
            continue
        if active_fence is not None:
            continue
        if not title and raw_line.startswith("# ") and not raw_line.startswith("## "):
            title = raw_line[2:].strip()
            continue
        if title and raw_line.startswith("## ") and not raw_line.startswith("### "):
            heading_norm = raw_line[3:].strip().lower()
            if heading_norm in _APPLICABILITY_HEADINGS:
                current_bucket = app_lines
            elif heading_norm in _BOUNDARY_HEADINGS:
                current_bucket = bound_lines
            else:
                current_bucket = body_lines
            continue
        if not stripped or not title:
            continue
        if current_bucket is None:
            if not stripped.startswith((">", "<!--")):
                lead_lines.append(stripped)
        else:
            current_bucket.append(stripped)

    clean_title = " ".join(title.split()) or fallback_stem.replace("-", " ").capitalize()
    summary = " ".join(" ".join(lead_lines).split())[:360]
    applicability = " ".join(" ".join(app_lines).split())[:_MAX_APPLICABILITY_CHARS]
    boundaries = " ".join(" ".join(bound_lines).split())[:_MAX_BOUNDARIES_CHARS]
    body_excerpt = " ".join(" ".join(body_lines).split())[:_MAX_BODY_EXCERPT_CHARS]
    snippet_source = summary or applicability or boundaries or body_excerpt
    snippet = (
        snippet_source
        if len(snippet_source) <= _MAX_SNIPPET_CHARS
        else snippet_source[: _MAX_SNIPPET_CHARS - 1].rstrip() + "…"
    )
    return clean_title, summary, applicability, boundaries, body_excerpt, snippet


def _scan_card_files(
    root: Path, *, start_dir: Path | None = None
) -> dict[str, tuple[int, int, str]]:
    """Scan all non-companion `<dir/...>/<slug>.md` cards under `root` (or `start_dir`) via `os.scandir`."""
    found: dict[str, tuple[int, int, str]] = {}
    base = start_dir if start_dir is not None else root
    if not base.is_dir() or base.is_symlink():
        return found
    init_rel = "" if base == root else base.relative_to(root).as_posix()
    stack: list[tuple[str, str]] = [(str(base), init_rel)]
    while stack:
        cur_dir, rel_dir = stack.pop()
        is_root = rel_dir == ""
        md_entries: list[tuple[str, str, os.stat_result]] = []
        subdir_entries: list[tuple[str, str]] = []
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith(".") or name in IGNORED_KNOWLEDGE_ASSET_NAMES:
                        continue
                    if entry.is_symlink():
                        continue
                    if entry.is_file(follow_symlinks=False):
                        if not is_root and name.endswith(".md") and name != INDEX_FILENAME:
                            st = entry.stat(follow_symlinks=False)
                            md_entries.append((name, entry.path, st))
                    elif entry.is_dir(follow_symlinks=False):
                        subdir_entries.append((name, entry.path))
        except OSError:
            continue

        card_stems = {name[:-3] for name, _, _ in md_entries}
        for name, full_path, st in md_entries:
            rel_posix = f"{rel_dir}/{name}" if rel_dir else name
            found[rel_posix] = (st.st_mtime_ns, st.st_size, full_path)
        for name, full_path in subdir_entries:
            if name in card_stems:
                continue
            next_rel = f"{rel_dir}/{name}" if rel_dir else name
            stack.append((full_path, next_rel))
    return found


def _stat_root_index(root: Path) -> tuple[int, int]:
    idx = root / INDEX_FILENAME
    with suppress(OSError):
        if idx.is_file() and not idx.is_symlink():
            st = idx.stat(follow_symlinks=False)
            return st.st_mtime_ns, st.st_size
    return 0, 0


def _upsert_card_row(
    conn: sqlite3.Connection,
    *,
    root_str: str,
    root_tok: str,
    rel_posix: str,
    full_path: Path,
    mtime_ns: int,
    size_bytes: int,
    existing_doc_id: int | None,
) -> None:
    try:
        raw_text = full_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    title, summary, applicability, boundaries, body_excerpt, snippet = _extract_card_search_fields(
        raw_text,
        fallback_stem=full_path.stem,
    )
    title_tok = tokenize_bilingual(title)
    summary_tok = tokenize_bilingual(summary)
    app_tok = tokenize_bilingual(applicability)
    bound_tok = tokenize_bilingual(boundaries)
    body_tok = tokenize_bilingual(body_excerpt)
    rel_tok = tokenize_bilingual(rel_posix.removesuffix(".md"))

    if existing_doc_id is not None:
        conn.execute(
            """
            UPDATE kb_docs
            SET mtime_ns = ?, size_bytes = ?, title = ?, summary = ?, snippet = ?
            WHERE doc_id = ?
            """,
            (mtime_ns, size_bytes, title, summary, snippet, existing_doc_id),
        )
        conn.execute("DELETE FROM kb_fts WHERE rowid = ?", (existing_doc_id,))
        doc_id = existing_doc_id
    else:
        cursor = conn.execute(
            """
            INSERT INTO kb_docs(root_path, rel_path, mtime_ns, size_bytes, title, summary, snippet)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (root_str, rel_posix, mtime_ns, size_bytes, title, summary, snippet),
        )
        doc_id = int(cursor.lastrowid or 0)

    conn.execute(
        """
        INSERT INTO kb_fts(
            rowid, title_tok, summary_tok, applicability_tok, boundaries_tok,
            body_tok, rel_path_tok, root_key_tok
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (doc_id, title_tok, summary_tok, app_tok, bound_tok, body_tok, rel_tok, root_tok),
    )


def _sync_single_root(
    conn: sqlite3.Connection,
    root: Path,
    *,
    dirty_paths: Iterable[Path | str] | None = None,
) -> tuple[int, int, int, int]:
    root_str = str(root)
    root_tok = _root_key_token(root_str)
    added = updated = removed = unchanged = 0

    if dirty_paths is not None:
        candidate_card_rels: set[str] = set()
        deleted_dir_prefixes: set[str] = set()
        for raw in dirty_paths:
            raw_p = Path(raw)
            cand = (
                raw_p.expanduser().resolve(strict=False)
                if raw_p.is_absolute()
                else (root / raw_p).resolve(strict=False)
            )
            if not cand.is_relative_to(root) or cand == root:
                continue
            if find_enclosing_companion_card(cand, root) is not None:
                continue
            rel = cand.relative_to(root).as_posix()
            if not rel or rel == "." or rel == INDEX_FILENAME or rel.endswith(f"/{INDEX_FILENAME}"):
                continue
            if cand.is_dir() and not cand.is_symlink():
                for sub_rel in _scan_card_files(root, start_dir=cand):
                    candidate_card_rels.add(sub_rel)
                continue
            if rel.endswith(".md"):
                if "/" in rel:
                    candidate_card_rels.add(rel)
            elif not cand.exists():
                deleted_dir_prefixes.add(rel.strip("/"))

        idx_mtime, idx_size = _stat_root_index(root)
        sorted_dir_prefixes = sorted(deleted_dir_prefixes)
        sorted_candidate_rels = sorted(candidate_card_rels)
        needs_write = False
        pre_unchanged = 0
        root_row = conn.execute(
            "SELECT index_mtime_ns, index_size FROM kb_roots WHERE root_path = ?",
            (root_str,),
        ).fetchone()
        if root_row is None or int(root_row[0]) != idx_mtime or int(root_row[1]) != idx_size:
            needs_write = True
        if not needs_write:
            for dir_prefix in sorted_dir_prefixes:
                escaped = _escape_like_prefix(dir_prefix)
                if conn.execute(
                    "SELECT 1 FROM kb_docs WHERE root_path = ? AND rel_path LIKE ? ESCAPE '\\' LIMIT 1",
                    (root_str, f"{escaped}/%"),
                ).fetchone():
                    needs_write = True
                    break
        if not needs_write:
            for rel in sorted_candidate_rels:
                row = conn.execute(
                    "SELECT mtime_ns, size_bytes FROM kb_docs WHERE root_path = ? AND rel_path = ?",
                    (root_str, rel),
                ).fetchone()
                card_file = root / rel
                if card_file.is_file() and not card_file.is_symlink():
                    escaped_stem = _escape_like_prefix(rel.removesuffix(".md"))
                    if conn.execute(
                        "SELECT 1 FROM kb_docs WHERE root_path = ? AND rel_path LIKE ? ESCAPE '\\' LIMIT 1",
                        (root_str, f"{escaped_stem}/%"),
                    ).fetchone():
                        needs_write = True
                        break
                    st = card_file.stat(follow_symlinks=False)
                    if row is None or int(row[0]) != st.st_mtime_ns or int(row[1]) != st.st_size:
                        needs_write = True
                        break
                    pre_unchanged += 1
                elif row is not None:
                    needs_write = True
                    break
        if not needs_write:
            return 0, 0, 0, pre_unchanged

        with _write_tx(conn):
            for dir_prefix in sorted_dir_prefixes:
                escaped = _escape_like_prefix(dir_prefix)
                stale_rows = conn.execute(
                    "SELECT doc_id FROM kb_docs WHERE root_path = ? AND rel_path LIKE ? ESCAPE '\\'",
                    (root_str, f"{escaped}/%"),
                ).fetchall()
                for (doc_id,) in stale_rows:
                    conn.execute("DELETE FROM kb_fts WHERE rowid = ?", (int(doc_id),))
                    conn.execute("DELETE FROM kb_docs WHERE doc_id = ?", (int(doc_id),))
                    removed += 1

            for rel in sorted_candidate_rels:
                row = conn.execute(
                    "SELECT doc_id, mtime_ns, size_bytes FROM kb_docs WHERE root_path = ? AND rel_path = ?",
                    (root_str, rel),
                ).fetchone()
                card_file = root / rel
                if card_file.is_file() and not card_file.is_symlink():
                    escaped_stem = _escape_like_prefix(rel.removesuffix(".md"))
                    ghost_rows = conn.execute(
                        "SELECT doc_id FROM kb_docs WHERE root_path = ? AND rel_path LIKE ? ESCAPE '\\'",
                        (root_str, f"{escaped_stem}/%"),
                    ).fetchall()
                    for (ghost_id,) in ghost_rows:
                        conn.execute("DELETE FROM kb_fts WHERE rowid = ?", (int(ghost_id),))
                        conn.execute("DELETE FROM kb_docs WHERE doc_id = ?", (int(ghost_id),))
                        removed += 1
                    st = card_file.stat(follow_symlinks=False)
                    if row is not None and row[1] == st.st_mtime_ns and row[2] == st.st_size:
                        unchanged += 1
                        continue
                    _upsert_card_row(
                        conn,
                        root_str=root_str,
                        root_tok=root_tok,
                        rel_posix=rel,
                        full_path=card_file,
                        mtime_ns=st.st_mtime_ns,
                        size_bytes=st.st_size,
                        existing_doc_id=int(row[0]) if row is not None else None,
                    )
                    if row is None:
                        added += 1
                    else:
                        updated += 1
                elif row is not None:
                    doc_id = int(row[0])
                    conn.execute("DELETE FROM kb_fts WHERE rowid = ?", (doc_id,))
                    conn.execute("DELETE FROM kb_docs WHERE doc_id = ?", (doc_id,))
                    removed += 1

            doc_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM kb_docs WHERE root_path = ?",
                    (root_str,),
                ).fetchone()[0]
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO kb_roots(root_path, index_mtime_ns, index_size, doc_count)
                VALUES (?, ?, ?, ?)
                """,
                (root_str, idx_mtime, idx_size, doc_count),
            )
        return added, updated, removed, unchanged

    live_cards = _scan_card_files(root)
    idx_mtime, idx_size = _stat_root_index(root)
    ro_existing = conn.execute(
        "SELECT rel_path, mtime_ns, size_bytes FROM kb_docs WHERE root_path = ?",
        (root_str,),
    ).fetchall()
    ro_root = conn.execute(
        "SELECT index_mtime_ns, index_size, doc_count FROM kb_roots WHERE root_path = ?",
        (root_str,),
    ).fetchone()
    if (
        ro_root is not None
        and int(ro_root[0]) == idx_mtime
        and int(ro_root[1]) == idx_size
        and int(ro_root[2]) == len(live_cards)
        and len(ro_existing) == len(live_cards)
        and all(
            (live := live_cards.get(str(rel))) is not None
            and live[0] == int(mtime)
            and live[1] == int(size)
            for rel, mtime, size in ro_existing
        )
    ):
        return 0, 0, 0, len(live_cards)

    with _write_tx(conn):
        existing_rows = conn.execute(
            "SELECT doc_id, rel_path, mtime_ns, size_bytes FROM kb_docs WHERE root_path = ?",
            (root_str,),
        ).fetchall()
        existing_map: dict[str, tuple[int, int, int]] = {
            str(rel): (int(doc_id), int(mtime), int(size))
            for doc_id, rel, mtime, size in existing_rows
        }

        to_delete_ids = [
            doc_id for rel, (doc_id, _, _) in existing_map.items() if rel not in live_cards
        ]
        to_upsert: list[tuple[str, int, int, Path, int | None]] = []
        for rel, (mtime_ns, size_bytes, full_path_str) in live_cards.items():
            prev = existing_map.get(rel)
            if prev is not None and prev[1] == mtime_ns and prev[2] == size_bytes:
                unchanged += 1
                continue
            to_upsert.append(
                (
                    rel,
                    mtime_ns,
                    size_bytes,
                    Path(full_path_str),
                    prev[0] if prev is not None else None,
                )
            )

        for doc_id in to_delete_ids:
            conn.execute("DELETE FROM kb_fts WHERE rowid = ?", (doc_id,))
            conn.execute("DELETE FROM kb_docs WHERE doc_id = ?", (doc_id,))
            removed += 1
        for rel, mtime_ns, size_bytes, full_path, prev_doc_id in to_upsert:
            _upsert_card_row(
                conn,
                root_str=root_str,
                root_tok=root_tok,
                rel_posix=rel,
                full_path=full_path,
                mtime_ns=mtime_ns,
                size_bytes=size_bytes,
                existing_doc_id=prev_doc_id,
            )
            if prev_doc_id is None:
                added += 1
            else:
                updated += 1
        conn.execute(
            """
            INSERT OR REPLACE INTO kb_roots(root_path, index_mtime_ns, index_size, doc_count)
            VALUES (?, ?, ?, ?)
            """,
            (root_str, idx_mtime, idx_size, len(live_cards)),
        )
    return added, updated, removed, unchanged


def sync_knowledge_search_index(
    roots: Sequence[Path | str] | Path | str,
    *,
    db_path: Path | None = None,
    session_directory: Path | None = None,
    dirty_paths: Iterable[Path | str] | None = None,
) -> KnowledgeSearchSyncStats:
    """Incrementally synchronize one or more pure-Markdown knowledge roots into the local FTS5 cache."""
    resolved_roots = _normalize_roots(roots)
    target_db = _ensure_db_outside_roots(
        db_path
        if db_path is not None
        else default_knowledge_search_db_path(resolved_roots, session_directory=session_directory),
        resolved_roots,
    )
    if not resolved_roots:
        return KnowledgeSearchSyncStats(db_path=target_db)

    conn = _open_search_db(target_db)
    total_added = total_updated = total_removed = total_unchanged = 0
    try:
        for root in resolved_roots:
            a, u, r, un = _sync_single_root(conn, root, dirty_paths=dirty_paths)
            total_added += a
            total_updated += u
            total_removed += r
            total_unchanged += un
    finally:
        conn.close()
    return KnowledgeSearchSyncStats(
        db_path=target_db,
        added=total_added,
        updated=total_updated,
        removed=total_removed,
        unchanged=total_unchanged,
    )


def _build_fts_queries(query: str) -> tuple[str | None, str | None]:
    raw_tokens = tokenize_bilingual(query).split()
    unique_tokens: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if tok not in seen:
            seen.add(tok)
            unique_tokens.append(tok)
            if len(unique_tokens) >= _MAX_QUERY_TOKENS:
                break
    if not unique_tokens:
        return None, None
    quoted = [f'"{tok}"' for tok in unique_tokens]
    and_expr = " ".join(quoted)
    or_expr = " OR ".join(quoted) if len(quoted) > 1 else None
    return and_expr, or_expr


def _escape_like_prefix(prefix: str) -> str:
    return prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def search_knowledge(
    roots: Sequence[Path | str] | Path | str,
    query: str,
    *,
    limit: int = 10,
    path_prefix: str | None = None,
    db_path: Path | None = None,
    session_directory: Path | None = None,
    sync: _SyncMode = "auto",
) -> list[KnowledgeSearchHit]:
    """Search pure-Markdown knowledge trees with bilingual EN+ZH SQLite FTS5 + BM25 ranking."""
    resolved_roots = _normalize_roots(roots)
    if not resolved_roots:
        return []
    bounded_limit = max(1, min(int(limit), 50))
    and_expr, or_expr = _build_fts_queries(query)
    if and_expr is None:
        return []

    clean_prefix = (path_prefix or "").strip().replace("\\", "/").strip("/")
    if clean_prefix and ".." in clean_prefix.split("/"):
        raise ValueError(f"Invalid path_prefix {path_prefix!r}: parent traversal is not allowed.")
    clean_prefix_stem = clean_prefix.removesuffix(".md") if clean_prefix else ""

    target_db = _ensure_db_outside_roots(
        db_path
        if db_path is not None
        else default_knowledge_search_db_path(resolved_roots, session_directory=session_directory),
        resolved_roots,
    )
    root_strs = [str(r) for r in resolved_roots]
    root_tokens = [_root_key_token(r) for r in root_strs]

    def _run_query(conn: sqlite3.Connection) -> list[KnowledgeSearchHit]:
        for root in resolved_roots:
            root_str = str(root)
            row = conn.execute(
                "SELECT index_mtime_ns, index_size, doc_count FROM kb_roots WHERE root_path = ?",
                (root_str,),
            ).fetchone()
            if row is None or sync == "always":
                _sync_single_root(conn, root)
            elif sync == "auto":
                idx_mtime, idx_size = _stat_root_index(root)
                prev_mtime, prev_size, prev_count = int(row[0]), int(row[1]), int(row[2])
                if (
                    prev_count <= _AUTO_FAST_SYNC_DOC_THRESHOLD
                    or idx_mtime != prev_mtime
                    or idx_size != prev_size
                ):
                    _sync_single_root(conn, root)

        placeholders = ", ".join("?" for _ in root_strs)
        root_fts_clause = (
            "root_key_tok : (" + " OR ".join(f'"{tok}"' for tok in root_tokens) + ") AND "
        )
        prefix_sql = ""
        prefix_params: list[object] = []
        prefix_fts_clause = ""
        if clean_prefix_stem:
            escaped = _escape_like_prefix(clean_prefix_stem)
            prefix_sql = " AND (d.rel_path LIKE ? ESCAPE '\\' OR d.rel_path = ?)"
            prefix_params = [f"{escaped}/%", f"{clean_prefix_stem}.md"]
            prefix_tokens = tokenize_bilingual(clean_prefix_stem).split()
            if prefix_tokens:
                quoted_pfx = " ".join(f'"{tok}"' for tok in prefix_tokens[:12])
                prefix_fts_clause = f"rel_path_tok : ({quoted_pfx}) AND "

        # Drive the join strictly from `kb_fts` using FTS5's native `ORDER BY rank` index while
        # filtering `root_key_tok` (and optional `rel_path_tok`) inside FTS5 to prevent cross-root
        # Top-K starvation.
        inner_limit = max(bounded_limit * 4, 64)
        sql = (
            "SELECT d.root_path, d.rel_path, d.title, d.summary, d.snippet, f.rank AS rank_score "
            "FROM ("
            "  SELECT rowid, rank FROM kb_fts WHERE kb_fts MATCH ? ORDER BY rank LIMIT ?"
            ") AS f "
            "JOIN kb_docs AS d ON d.doc_id = f.rowid "
            f"WHERE d.root_path IN ({placeholders}){prefix_sql} "
            "ORDER BY f.rank ASC "
            "LIMIT ?"
        )

        hits: list[KnowledgeSearchHit] = []
        seen_keys: set[tuple[str, str]] = set()
        for expr in (and_expr, or_expr):
            if expr is None or hits:
                break
            match_expr = f"{root_fts_clause}{prefix_fts_clause}({expr})"
            rows = conn.execute(
                sql,
                [match_expr, inner_limit, *root_strs, *prefix_params, bounded_limit],
            ).fetchall()
            for r_root, r_rel, r_title, r_summary, r_snippet, r_score in rows:
                key = (str(r_root), str(r_rel))
                if key in seen_keys:
                    continue
                root_path = Path(str(r_root))
                card_path = root_path / str(r_rel)
                if not card_path.is_file() or card_path.is_symlink():
                    continue
                seen_keys.add(key)
                hits.append(
                    KnowledgeSearchHit(
                        root=root_path,
                        relative_path=str(r_rel),
                        path=card_path,
                        title=str(r_title),
                        summary=str(r_summary),
                        score=round(-float(r_score), 4),
                        snippet=str(r_snippet),
                    )
                )
                if len(hits) >= bounded_limit:
                    break
        return hits

    for attempt in range(2):
        conn = _open_search_db(target_db)
        try:
            return _run_query(conn)
        except sqlite3.DatabaseError as error:
            conn.close()
            if attempt == 0 and _is_corrupt_sqlite_error(error):
                _remove_sqlite_files(target_db)
                continue
            raise
        finally:
            with suppress(Exception):
                conn.close()
    return []


async def search_agent_knowledge(
    query: Annotated[
        str,
        Field(description="Search keywords or phrase in English or Chinese."),
    ],
    limit: Annotated[
        int,
        Field(default=10, ge=1, le=30, description="Maximum number of ranked cards to return."),
    ] = 10,
    path_prefix: Annotated[
        str | None,
        Field(
            default=None,
            description="Optional relative directory prefix filter (for example `gpu/sm90` or `kernels`).",
        ),
    ] = None,
    *,
    caller: BaseAgent,
) -> dict[str, object]:
    """Search mounted and session knowledge cards via local FTS5 + BM25 without loading full card bodies."""
    roots = caller.knowledge_search_roots()
    if not roots:
        return {"query": query, "total_returned": 0, "hits": []}
    search_session_dir = resolve_knowledge_search_session_dir(caller.base_workflow)
    hits = await asyncio.to_thread(
        search_knowledge,
        roots,
        query,
        limit=limit,
        path_prefix=path_prefix,
        session_directory=search_session_dir,
    )
    return {
        "query": query,
        "total_returned": len(hits),
        "hits": [
            {
                "relative_path": hit.relative_path,
                "path": str(hit.path),
                "title": hit.title,
                "summary": hit.summary,
                "score": hit.score,
                "snippet": hit.snippet,
            }
            for hit in hits
        ],
    }


search_agent_knowledge.__name__ = "search_knowledge"
