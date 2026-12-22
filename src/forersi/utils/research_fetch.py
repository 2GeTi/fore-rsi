# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-key multi-source academic snowball, full-text LaTeX/HTML/PDF fetcher, and repo cloner.

Provides pure Python standard-library retrieval across all four CLI backends (`pi`, `codex`,
`claude_code`, `antigravity`) without third-party dependencies or paid API keys:
  - OpenAlex keyword search and forward/backward citation snowballing (explicitly tagging
    `abstract_filter_only` as a negative-filtering snippet rather than a citable source)
  - arXiv e-print source tarball extraction (`__`-flattened safe filenames preventing path
    traversal and basename collisions, falling back to full HTML and PDF) into `cache/literature/`
  - OpenReview public review and rebuttal search
  - GitHub repository and issue search plus atomic `--depth 1` shallow cloning into `cache/repos/`
  - Honest network reachability reporting (`open` / `search_only` / `offline`) that never bypasses
    host sandboxes or access controls
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import html.parser
import io
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.utils.paths import replace_path
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS

if TYPE_CHECKING:
    from forersi.agent_runtimes.tool_mcp import AgentTool

__all__ = [
    "NETWORK_REACHABILITY_ENV_VAR",
    "NetworkReachability",
    "ResearchFetchKind",
    "ResearchSearchSource",
    "build_research_mcp_tools",
    "clone_github_repositories",
    "count_cached_corpus_entries",
    "extract_session_untested_leads",
    "extract_untested_corpus_leads",
    "fetch_arxiv_fulltext",
    "fetch_direct_urls",
    "http_get_bytes",
    "probe_network_reachability",
    "search_github",
    "search_openalex_works",
    "search_openreview_notes",
    "snowball_openalex_citations",
]

type NetworkReachability = Literal["open", "search_only", "offline"]
type ResearchSearchSource = Literal[
    "openalex",
    "snowball",
    "openreview",
    "github_repos",
    "github_issues",
]
type ResearchFetchKind = Literal["arxiv_fulltext", "github_clone", "direct_url"]

NETWORK_REACHABILITY_ENV_VAR = "FORERSI_NETWORK_REACHABILITY"
USER_AGENT = "ForeRSI-ResearchFetch/1.0 (mailto:research@forersi.org)"
ALLOWED_ARCHIVE_SUFFIXES = frozenset({".tex", ".bbl", ".bib", ".md", ".txt", ".sty", ".cls"})
MAX_ARCHIVE_MEMBER_BYTES = 16 * 1024 * 1024
SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
EXTERNAL_URL_OR_ARXIV_RE = re.compile(
    r"(?:https?://[^\s<>()\[\]\"'`,;]+|arXiv:\d{4}\.\d{4,5})",
    re.IGNORECASE,
)
FETCH_EXCEPTIONS = (OSError, urllib.error.URLError, tarfile.TarError, ValueError, RuntimeError)

CACHED_REACHABILITY: tuple[float, NetworkReachability] | None = None
REACHABILITY_TTL_SECONDS = 120.0


def build_research_mcp_tools(
    *,
    literature_dir: Path,
    repos_dir: Path,
) -> tuple[AgentTool, AgentTool]:
    """Build read-only `research_search` and `research_fetch_fulltext` loopback MCP tools."""

    async def research_search(
        source: ResearchSearchSource,
        query_or_id: str,
        limit: int = 10,
    ) -> dict[str, object]:
        """Search OpenAlex, bidirectional citation snowball, OpenReview, or GitHub repos/issues.

        Abstracts and previews (`abstract_filter_only`) are strictly for discarding irrelevant hits;
        call `research_fetch_fulltext` to unpack full LaTeX/HTML/PDF papers or shallow-clone repos
        before citing or implementing any external mechanism.
        """
        cleaned = query_or_id.strip()
        if not cleaned:
            raise ToolError("`query_or_id` must be non-empty.")
        reachability = await asyncio.to_thread(probe_network_reachability)
        papers_n, repos_n = count_cached_corpus_entries(
            literature_dir=literature_dir,
            repos_dir=repos_dir,
        )
        corpus_status = {
            "cached_fulltext_papers": papers_n,
            "cached_repos": repos_n,
        }
        if reachability == "offline":
            return {
                "status": "offline",
                "network_reachability": "offline",
                "results": [],
                "corpus_status": corpus_status,
                "note": "External network is unreachable in this sandbox; inspect cached corpus or local code directly.",
            }

        def run_query() -> dict[str, object]:
            if source == "openalex":
                return search_openalex_works(cleaned, limit=limit)
            if source == "snowball":
                return snowball_openalex_citations(cleaned, limit=limit)
            if source == "openreview":
                return search_openreview_notes(cleaned, limit=limit)
            if source == "github_repos":
                return search_github("repositories", cleaned, limit=limit)
            if source == "github_issues":
                return search_github("issues", cleaned, limit=limit)
            raise ValueError(f"Unsupported research search source: {source!r}")

        try:
            payload = await asyncio.wait_for(asyncio.to_thread(run_query), timeout=60.0)
        except (OSError, TimeoutError, urllib.error.URLError, ValueError) as error:
            return {
                "status": "error",
                "network_reachability": reachability,
                "error": str(error),
                "corpus_status": corpus_status,
            }
        return {
            "status": "ok",
            "network_reachability": reachability,
            **payload,
            "corpus_status": corpus_status,
        }

    async def research_fetch_fulltext(
        kind: ResearchFetchKind,
        identifiers: list[str],
    ) -> dict[str, object]:
        """Unpack arXiv full-text papers or direct tutorial/source URLs into `cache/literature/`, or shallow-clone GitHub repos into `cache/repos/`."""
        clean_ids = [item.strip() for item in identifiers if item and item.strip()]
        if not clean_ids:
            raise ToolError(
                "`identifiers` must contain at least one arXiv ID, GitHub repo, or direct HTTP(S) URL."
            )
        reachability = await asyncio.to_thread(probe_network_reachability)
        if reachability == "offline":
            papers_n, repos_n = count_cached_corpus_entries(
                literature_dir=literature_dir,
                repos_dir=repos_dir,
            )
            return {
                "status": "offline",
                "network_reachability": "offline",
                "items": [],
                "corpus_status": {
                    "cached_fulltext_papers": papers_n,
                    "cached_repos": repos_n,
                },
                "note": "External network is unreachable in this sandbox; inspect already-cached directories directly.",
            }

        def run_fetch() -> dict[str, object]:
            if kind == "arxiv_fulltext":
                return fetch_arxiv_fulltext(clean_ids[:12], literature_dir=literature_dir)
            if kind == "github_clone":
                return clone_github_repositories(clean_ids[:8], repos_dir=repos_dir)
            if kind == "direct_url":
                return fetch_direct_urls(clean_ids[:12], literature_dir=literature_dir)
            raise ValueError(f"Unsupported fetch kind: {kind!r}")

        try:
            payload = await asyncio.wait_for(asyncio.to_thread(run_fetch), timeout=250.0)
        except TimeoutError:
            return {
                "status": "timeout",
                "network_reachability": reachability,
                "kind": kind,
                "items": [],
                "error": "research_fetch_fulltext hit the 250s total timeout.",
            }
        papers_n, repos_n = count_cached_corpus_entries(
            literature_dir=literature_dir,
            repos_dir=repos_dir,
        )
        return {
            "status": "ok",
            "network_reachability": reachability,
            **payload,
            "corpus_status": {
                "cached_fulltext_papers": papers_n,
                "cached_repos": repos_n,
            },
        }

    return (
        register_agent_tool(research_search),
        register_agent_tool(research_fetch_fulltext),
    )


def probe_network_reachability(
    timeout_seconds: float = 0.8,
    *,
    force_refresh: bool = False,
) -> NetworkReachability:
    """Detect current external network reachability (`open`, `search_only`, or `offline`).

    Respects `FORERSI_NETWORK_REACHABILITY` when set by the environment or sandbox tests and never
    attempts to bypass proxy, firewall, or sandbox controls.
    """
    global CACHED_REACHABILITY
    env_override = os.environ.get(NETWORK_REACHABILITY_ENV_VAR, "").strip().lower()
    if env_override in ("open", "search_only", "offline"):
        return env_override  # type: ignore[return-value]

    now = time.monotonic()
    if (
        not force_refresh
        and CACHED_REACHABILITY is not None
        and (now - CACHED_REACHABILITY[0]) < REACHABILITY_TTL_SECONDS
    ):
        return CACHED_REACHABILITY[1]

    bound_timeout = max(0.3, float(timeout_seconds))
    reachable = False
    for host in ("api.openalex.org", "arxiv.org", "api.github.com"):
        try:
            with socket.create_connection((host, 443), timeout=bound_timeout):
                reachable = True
                break
        except OSError:
            continue

    status: NetworkReachability
    if not reachable:
        status = "offline"
    elif shutil.which("git") is None:
        status = "search_only"
    else:
        status = "open"
    CACHED_REACHABILITY = (now, status)
    return status


def count_cached_corpus_entries(
    *,
    literature_dir: Path | None,
    repos_dir: Path | None,
) -> tuple[int, int]:
    """Return `(cached_fulltext_papers, cached_git_repos)` on disk in O(entries)."""
    papers = 0
    if literature_dir is not None and literature_dir.is_dir():
        with suppress(OSError):
            for entry in literature_dir.iterdir():
                if not entry.name.startswith(".") and (entry.is_dir() or entry.is_file()):
                    papers += 1
    repos = 0
    if repos_dir is not None and repos_dir.is_dir():
        with suppress(OSError):
            for entry in repos_dir.iterdir():
                if (
                    not entry.name.startswith(".")
                    and entry.is_dir()
                    and ((entry / ".git").exists() or (entry / "HEAD").is_file())
                ):
                    repos += 1
    return papers, repos


def extract_session_untested_leads(corpus_path: Path, items: Sequence[object]) -> list[str]:
    """Read `corpus_path` and return external leads not yet referenced across non-rejected `items`."""
    if not corpus_path.is_file():
        return []
    corpus_text = ""
    with suppress(OSError, UnicodeError):
        corpus_text = corpus_path.read_text(encoding="utf-8", errors="replace")
    if not corpus_text.strip():
        return []
    tested_refs: list[str] = []
    for item in items:
        if getattr(item, "status", None) == "rejected":
            continue
        tested_refs.extend(getattr(item, "external_refs", ()) or ())
        if desc := getattr(item, "description", None):
            tested_refs.append(str(desc))
        if summary := getattr(item, "analysis_summary", None):
            tested_refs.append(str(summary))
    return extract_untested_corpus_leads(corpus_text, tested_references=tested_refs)


def extract_untested_corpus_leads(
    corpus_markdown: str,
    *,
    tested_references: Sequence[str],
) -> list[str]:
    """Return distinct external URLs / arXiv IDs in `corpus_markdown` absent from `tested_references`."""
    if not corpus_markdown.strip():
        return []
    tested_blob = "\n".join(tested_references).lower()
    untested: list[str] = []
    seen: set[str] = set()
    for match in EXTERNAL_URL_OR_ARXIV_RE.finditer(corpus_markdown):
        lead = match.group(0).rstrip(".,;:)]}")
        norm = lead.lower()
        arxiv_num_match = re.search(r"(\d{4}\.\d{4,5})", norm)
        key = arxiv_num_match.group(1) if arxiv_num_match else norm
        if key in seen:
            continue
        seen.add(key)
        if key not in tested_blob and norm not in tested_blob:
            untested.append(lead)
    return untested


def search_openalex_works(
    query: str,
    *,
    limit: int = 10,
    sort: str = "",
) -> dict[str, object]:
    """Query OpenAlex works by keyword, tagging abstracts strictly for negative filtering."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("`query` must be non-empty.")
    bounded_limit = max(1, min(25, int(limit)))
    params: dict[str, str] = {"search": clean_query, "per-page": str(bounded_limit)}
    if sort.strip():
        params["sort"] = sort.strip()
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    payload = json.loads(http_get_bytes(url, timeout=30).decode("utf-8", errors="replace"))
    results = [
        format_openalex_work(entry)
        for entry in (payload.get("results") or ())
        if isinstance(entry, Mapping)
    ]
    return {
        "source": "openalex",
        "query": clean_query,
        "count": len(results),
        "snippet_policy": "abstract_filter_only is solely for discarding irrelevant hits; fetch full text before citing.",
        "results": results,
    }


def snowball_openalex_citations(
    work_id: str,
    *,
    limit: int = 10,
) -> dict[str, object]:
    """Traverse backward references and forward citations (including recent 2-year follow-ups) for `work_id`."""
    ident = work_id.strip()
    if not ident:
        raise ValueError("`work_id` must be non-empty.")
    bounded_limit = max(1, min(25, int(limit)))
    clean_arxiv = re.sub(r"v\d+$", "", ident)
    if re.fullmatch(r"\d{4}\.\d{4,5}", clean_arxiv):
        ident = f"https://doi.org/10.48550/arXiv.{clean_arxiv}"
    elif clean_arxiv.lower().startswith("arxiv:"):
        ident = f"https://doi.org/10.48550/arXiv.{clean_arxiv.split(':', 1)[1]}"

    seed_url = f"https://api.openalex.org/works/{urllib.parse.quote(ident, safe=':/')}"
    seed = json.loads(http_get_bytes(seed_url, timeout=30).decode("utf-8", errors="replace"))
    if not isinstance(seed, Mapping):
        raise ValueError(f"Unexpected OpenAlex response for {work_id!r}.")
    oid = str(seed.get("id") or "").rsplit("/", 1)[-1]

    raw_refs = seed.get("referenced_works")
    ref_ids = [
        str(ref).rsplit("/", 1)[-1]
        for ref in (raw_refs if isinstance(raw_refs, list) else ())[:25]
        if isinstance(ref, str) and ref.strip()
    ]
    backward: list[dict[str, object]] = []
    if ref_ids:
        b_url = "https://api.openalex.org/works?per-page=25&filter=openalex_id:" + "|".join(ref_ids)
        b_data = json.loads(http_get_bytes(b_url, timeout=30).decode("utf-8", errors="replace"))
        backward = sorted(
            [
                format_openalex_work(entry)
                for entry in (b_data.get("results") or ())
                if isinstance(entry, Mapping)
            ],
            key=lambda item: (
                -(cited if isinstance(cited := item.get("cited_by_count"), int) else 0)
            ),
        )

    recent_year = max(2025, datetime.now(UTC).year - 1)
    recent_since = f"{recent_year}-01-01"
    f_top_url = (
        f"https://api.openalex.org/works?per-page={bounded_limit}"
        f"&sort=cited_by_count:desc&filter=cites:{oid}"
    )
    f_recent_url = (
        f"https://api.openalex.org/works?per-page={bounded_limit}"
        f"&sort=publication_date:desc&filter=cites:{oid},from_publication_date:{recent_since}"
    )
    top_data = json.loads(http_get_bytes(f_top_url, timeout=30).decode("utf-8", errors="replace"))
    rec_data = json.loads(
        http_get_bytes(f_recent_url, timeout=30).decode("utf-8", errors="replace")
    )
    return {
        "source": "snowball",
        "snippet_policy": "abstract_filter_only is solely for discarding irrelevant hits; fetch full text before citing.",
        "seed": format_openalex_work(seed),
        "backward_references_top": backward[:bounded_limit],
        "forward_citations_top": [
            format_openalex_work(entry)
            for entry in (top_data.get("results") or ())
            if isinstance(entry, Mapping)
        ],
        "forward_citations_recent": [
            format_openalex_work(entry)
            for entry in (rec_data.get("results") or ())
            if isinstance(entry, Mapping)
        ],
        "recent_since": recent_since,
    }


def search_openreview_notes(query: str, *, limit: int = 10) -> dict[str, object]:
    """Search public OpenReview review critiques, author rebuttals, and decision notes."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("`query` must be non-empty.")
    bounded_limit = max(1, min(25, int(limit)))
    params = urllib.parse.urlencode({"term": clean_query, "limit": str(bounded_limit)})
    url = f"https://api2.openreview.net/notes/search?{params}"
    payload = json.loads(http_get_bytes(url, timeout=30).decode("utf-8", errors="replace"))
    notes: list[dict[str, object]] = []
    for note in payload.get("notes") or ():
        if not isinstance(note, Mapping):
            continue
        content = note.get("content")
        cmap = content if isinstance(content, Mapping) else {}

        def extract_val(field_key: str, bound_cmap: Mapping[str, object] = cmap) -> object:
            raw_field = bound_cmap.get(field_key)
            return raw_field.get("value") if isinstance(raw_field, Mapping) else raw_field

        invitations = note.get("invitations")
        inv_head = (
            invitations[0]
            if isinstance(invitations, list) and invitations
            else note.get("invitation")
        )
        preview = str(
            extract_val("review")
            or extract_val("comment")
            or extract_val("summary")
            or extract_val("abstract")
            or ""
        )[:500]
        notes.append(
            {
                "id": note.get("id"),
                "forum": note.get("forum"),
                "invitation": inv_head,
                "title": extract_val("title"),
                "preview_filter_only": preview,
            }
        )
    return {"source": "openreview", "query": clean_query, "count": len(notes), "results": notes}


def search_github(
    kind: Literal["repositories", "issues"],
    query: str,
    *,
    limit: int = 10,
    sort: str = "",
) -> dict[str, object]:
    """Search public GitHub repositories or engineering issues/PR discussions without an API key."""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("`query` must be non-empty.")
    bounded_limit = max(1, min(25, int(limit)))
    params: dict[str, str] = {"q": clean_query, "per_page": str(bounded_limit)}
    if sort.strip():
        params["sort"] = sort.strip()
    url = f"https://api.github.com/search/{kind}?" + urllib.parse.urlencode(params)
    payload = json.loads(
        http_get_bytes(
            url,
            timeout=30,
            extra_headers={"Accept": "application/vnd.github+json"},
        ).decode("utf-8", errors="replace")
    )
    items: list[dict[str, object]] = []
    for entry in payload.get("items") or ():
        if not isinstance(entry, Mapping):
            continue
        if kind == "repositories":
            items.append(
                {
                    "full_name": entry.get("full_name"),
                    "stars": entry.get("stargazers_count"),
                    "updated_at": entry.get("updated_at"),
                    "description": entry.get("description"),
                    "html_url": entry.get("html_url"),
                }
            )
        else:
            repo_obj = entry.get("repository")
            repo_name = (
                repo_obj.get("full_name")
                if isinstance(repo_obj, Mapping)
                else "/".join(str(entry.get("repository_url") or "").rsplit("/", 2)[-2:])
            )
            items.append(
                {
                    "title": entry.get("title"),
                    "repo": repo_name,
                    "state": entry.get("state"),
                    "comments": entry.get("comments"),
                    "html_url": entry.get("html_url"),
                    "body_preview_filter_only": str(entry.get("body") or "")[:360],
                }
            )
    return {
        "source": f"github_{kind}",
        "query": clean_query,
        "count": len(items),
        "results": items,
    }


def fetch_arxiv_fulltext(
    arxiv_ids: Sequence[str],
    *,
    literature_dir: Path,
    max_total_seconds: float = 240.0,
) -> dict[str, object]:
    """Fetch full LaTeX/HTML/PDF texts for `arxiv_ids` into `literature_dir` within a hard deadline."""
    deadline = time.monotonic() + max(10.0, float(max_total_seconds))
    results: list[dict[str, object]] = []
    for raw_id in arxiv_ids:
        if not str(raw_id).strip():
            continue
        if time.monotonic() >= deadline:
            results.append(
                {
                    "id": str(raw_id).strip(),
                    "status": "timeout",
                    "error": f"Batch deadline ({max_total_seconds:.0f}s) reached.",
                }
            )
            continue
        try:
            results.append(fetch_single_arxiv_fulltext(str(raw_id), literature_dir))
        except FETCH_EXCEPTIONS as error:
            results.append({"id": str(raw_id).strip(), "status": "error", "error": str(error)})
    return {
        "kind": "arxiv_fulltext",
        "literature_dir": str(literature_dir.resolve()),
        "items": results,
    }


def clone_github_repositories(
    repos: Sequence[str],
    *,
    repos_dir: Path,
) -> dict[str, object]:
    """Atomically shallow-clone (`--depth 1`) repositories into `repos_dir`."""
    git_bin = shutil.which("git")
    if git_bin is None:
        return {
            "kind": "github_clone",
            "status": "git_unavailable",
            "repos_dir": str(repos_dir.resolve()),
            "items": [],
        }
    out_root = repos_dir.expanduser().resolve()
    out_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    items: list[dict[str, object]] = []

    for raw_spec in repos:
        if not str(raw_spec).strip():
            continue
        try:
            url, slug = normalize_github_clone_target(str(raw_spec))
            short_repo = slug.split("__", 1)[1]
            final_dir = (
                (out_root / short_repo).resolve()
                if (out_root / short_repo / ".git").exists()
                else (out_root / slug).resolve()
            )
            if final_dir.is_dir() and (final_dir / ".git").exists():
                items.append(
                    {
                        "repo": str(raw_spec).strip(),
                        "status": "cached",
                        "directory": str(final_dir),
                    }
                )
                continue

            tmp_dir = out_root / f".{slug}.tmp-{os.getpid()}-{time.time_ns()}"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            try:
                proc = subprocess.run(
                    [git_bin, "clone", "--depth", "1", "--single-branch", "--", url, str(tmp_dir)],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                    env=git_env,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
            except subprocess.TimeoutExpired:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                items.append(
                    {
                        "repo": str(raw_spec).strip(),
                        "status": "timeout",
                        "error": "git clone timed out after 90s",
                    }
                )
                continue
            if proc.returncode != 0:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                items.append(
                    {
                        "repo": str(raw_spec).strip(),
                        "status": "error",
                        "error": proc.stderr.strip()[:280] or f"git clone exited {proc.returncode}",
                    }
                )
                continue

            replace_path(tmp_dir, final_dir)
            head_proc = subprocess.run(
                [git_bin, "-C", str(final_dir), "rev-parse", "--short", "HEAD"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
                env=git_env,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            items.append(
                {
                    "repo": str(raw_spec).strip(),
                    "status": "cloned",
                    "commit": head_proc.stdout.strip(),
                    "directory": str(final_dir),
                }
            )
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
            items.append({"repo": str(raw_spec).strip(), "status": "error", "error": str(error)})

    return {"kind": "github_clone", "repos_dir": str(out_root), "items": items}


_SKIPPED_HTML_TAGS: frozenset[str] = frozenset(
    {"script", "style", "noscript", "svg", "nav", "footer", "iframe"}
)
_BLOCK_HTML_TAGS: frozenset[str] = frozenset(
    {
        "article",
        "blockquote",
        "br",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "p",
        "pre",
        "section",
        "tr",
    }
)
_DIRECT_URL_SUFFIXES: frozenset[str] = frozenset(
    {
        ".c",
        ".cc",
        ".cpp",
        ".cu",
        ".diff",
        ".go",
        ".h",
        ".hpp",
        ".html",
        ".j2",
        ".json",
        ".md",
        ".patch",
        ".pdf",
        ".py",
        ".rs",
        ".rst",
        ".sh",
        ".sql",
        ".tex",
        ".toml",
        ".ts",
        ".tsx",
        ".txt",
        ".xml",
        ".yaml",
        ".yml",
    }
)


class _ReadableHtmlExtractor(html.parser.HTMLParser):
    """Extract readable headings, paragraphs, list items, and `<pre>` code blocks from HTML docs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._pre_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        lower = tag.lower()
        if lower in _SKIPPED_HTML_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if lower == "pre":
            self._pre_depth += 1
            self._chunks.append("\n```\n")
        elif lower in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(lower[1])
            self._chunks.append(f"\n\n{'#' * level} ")
        elif lower == "li":
            self._chunks.append("\n- ")
        elif lower in _BLOCK_HTML_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _SKIPPED_HTML_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if lower == "pre" and self._pre_depth > 0:
            self._pre_depth -= 1
            self._chunks.append("\n```\n")
        elif lower in _BLOCK_HTML_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth or not data:
            return
        if self._pre_depth > 0:
            self._chunks.append(data)
        else:
            collapsed = re.sub(r"[ \t\r\f\v]+", " ", data)
            if collapsed.strip():
                self._chunks.append(collapsed)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        cleaned = re.sub(r"\n{3,}", "\n\n", raw)
        return cleaned.strip() + "\n"


def _normalize_and_validate_direct_url(raw_url: str) -> tuple[str, str, str]:
    """Validate an external HTTP(S) URL, normalize GitHub blob links to raw source, and build a cache slug."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Direct URL must be non-empty.")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError(f"Direct URL must use http:// or https:// with a valid host: {raw_url!r}")
    host = parsed.hostname.strip().lower()
    if host in {"localhost", "0.0.0.0"} or host.endswith((".localhost", ".local")):
        raise ValueError(f"Refusing loopback or local host in direct_url: {host!r}")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and (
        ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
    ):
        raise ValueError(f"Refusing non-public IP address in direct_url: {host!r}")
    try:
        addr_infos = socket.getaddrinfo(host, None)
    except OSError:
        addr_infos = []
    for family, _, _, _, sockaddr in addr_infos:
        if family in (socket.AF_INET, socket.AF_INET6) and sockaddr:
            addr_str = str(sockaddr[0]).split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(addr_str)
            except ValueError:
                resolved_ip = None
            if resolved_ip is not None and (
                resolved_ip.is_loopback
                or resolved_ip.is_private
                or resolved_ip.is_link_local
                or resolved_ip.is_reserved
            ):
                raise ValueError(
                    f"Refusing direct_url resolving to non-public address {addr_str!r}."
                )

    fetch_url = cleaned
    if host == "github.com":
        parts = [part for part in parsed.path.strip("/").split("/") if part]
        if len(parts) >= 5 and parts[2] == "blob":
            owner, repo = parts[0], parts[1]
            ref_and_path = "/".join(parts[3:])
            fetch_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref_and_path}"

    effective_parsed = urllib.parse.urlsplit(fetch_url)
    raw_tail = Path(urllib.parse.unquote(effective_parsed.path)).name or "index"
    raw_suffix = Path(raw_tail).suffix.lower()
    ext = raw_suffix if raw_suffix in _DIRECT_URL_SUFFIXES else ""
    safe_host = SAFE_SLUG_RE.sub("_", host).strip("._-")[:36] or "site"
    stem_source = Path(raw_tail).stem if ext else raw_tail
    safe_stem = SAFE_SLUG_RE.sub("_", stem_source).strip("._-")[:44] or "doc"
    digest = hashlib.sha256(fetch_url.encode("utf-8")).hexdigest()[:10]
    slug = f"url__{safe_host}__{safe_stem}__{digest}"
    return fetch_url, slug, ext


def fetch_direct_urls(
    urls: Sequence[str],
    *,
    literature_dir: Path,
    max_total_seconds: float = 180.0,
) -> dict[str, object]:
    """Fetch official framework tutorials, architecture guides, and reference source files into `cache/literature/`."""
    out_root = literature_dir.expanduser().resolve()
    out_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    deadline = time.monotonic() + max(15.0, float(max_total_seconds))
    items: list[dict[str, object]] = []

    for raw_url in urls:
        if time.monotonic() >= deadline:
            items.append(
                {
                    "url": str(raw_url).strip(),
                    "status": "skipped_timeout",
                    "error": "Batch fetch time budget reached.",
                }
            )
            continue
        try:
            fetch_url, slug, ext = _normalize_and_validate_direct_url(raw_url)
            final_dir = (out_root / slug).resolve()
            if not final_dir.is_relative_to(out_root):
                raise ValueError(f"Refusing path outside literature cache: {final_dir}")
            if final_dir.is_dir():
                existing = sorted(p.name for p in final_dir.iterdir() if p.is_file())
                if existing:
                    primary = "content.md" if "content.md" in existing else existing[0]
                    items.append(
                        {
                            "url": str(raw_url).strip(),
                            "resolved_url": fetch_url,
                            "status": "cached",
                            "directory": str(final_dir),
                            "primary_file": str(final_dir / primary),
                            "files": existing,
                        }
                    )
                    continue

            remaining_timeout = max(8, min(45, int(deadline - time.monotonic())))
            blob = http_get_bytes(fetch_url, timeout=remaining_timeout)
            if not blob:
                raise ValueError(f"Empty response payload from {fetch_url!r}.")
            if len(blob) > MAX_ARCHIVE_MEMBER_BYTES:
                blob = blob[:MAX_ARCHIVE_MEMBER_BYTES]

            head_lower = blob[:512].lstrip().lower()
            is_pdf = blob.startswith(b"%PDF")
            is_html = not is_pdf and (
                ext == ".html"
                or head_lower.startswith((b"<!doctype html", b"<html", b"<!--"))
                or b"<body" in blob[:4096].lower()
                or b"<article" in blob[:4096].lower()
            )
            chosen_ext = ".pdf" if is_pdf else (".html" if is_html else (ext or ".txt"))
            raw_filename = f"source{chosen_ext}"

            tmp_dir = out_root / f".{slug}.tmp-{os.getpid()}-{time.time_ns()}"
            shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
            written_files: list[str] = []
            try:
                (tmp_dir / raw_filename).write_bytes(blob)
                written_files.append(raw_filename)
                if is_html:
                    parser = _ReadableHtmlExtractor()
                    parser.feed(blob.decode("utf-8", errors="replace"))
                    extracted_text = parser.get_text()
                    if extracted_text.strip():
                        header = (
                            f"# Cached Official Reference\n"
                            f"- Source URL: {fetch_url}\n"
                            f"- Fetched At (UTC): {datetime.now(UTC).isoformat()}\n\n"
                        )
                        (tmp_dir / "content.md").write_text(
                            header + extracted_text,
                            encoding="utf-8",
                        )
                        written_files.append("content.md")
                metadata = {
                    "requested_url": str(raw_url).strip(),
                    "resolved_url": fetch_url,
                    "bytes": len(blob),
                    "fetched_at_utc": datetime.now(UTC).isoformat(),
                    "files": sorted(written_files),
                }
                (tmp_dir / "meta.json").write_text(
                    json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                written_files.append("meta.json")
                replace_path(tmp_dir, final_dir)
            except BaseException:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise

            sorted_files = sorted(written_files)
            primary = "content.md" if "content.md" in sorted_files else raw_filename
            items.append(
                {
                    "url": str(raw_url).strip(),
                    "resolved_url": fetch_url,
                    "status": "fetched",
                    "directory": str(final_dir),
                    "primary_file": str(final_dir / primary),
                    "files": sorted_files,
                    "bytes": len(blob),
                }
            )
        except (*FETCH_EXCEPTIONS, subprocess.SubprocessError) as error:
            items.append(
                {
                    "url": str(raw_url).strip(),
                    "status": "error",
                    "error": str(error),
                }
            )

    return {"kind": "direct_url", "literature_dir": str(out_root), "items": items}


def http_get_bytes(
    url: str,
    *,
    timeout: int = 45,
    extra_headers: Mapping[str, str] | None = None,
) -> bytes:
    """Fetch raw bytes from `url` via `curl` with retries when present, falling back to `urllib`."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("https", "http"):
        raise ValueError(f"Unsupported URL scheme {parsed.scheme!r} in {url!r}.")

    curl_bin = shutil.which("curl")
    if curl_bin:
        cmd = [
            curl_bin,
            "-fsSL",
            "--retry",
            "2",
            "--retry-delay",
            "1",
            "--connect-timeout",
            "10",
            "--max-time",
            str(max(5, int(timeout))),
            "-A",
            USER_AGENT,
        ]
        for header_name, header_val in (extra_headers or {}).items():
            cmd.extend(["-H", f"{header_name}: {header_val}"])
        cmd.append(url)
        with suppress(OSError, subprocess.TimeoutExpired):
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=max(10, int(timeout) + 10),
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout

    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=max(5, int(timeout))) as resp:
        return resp.read()


def fetch_single_arxiv_fulltext(raw_id: str, literature_dir: Path) -> dict[str, object]:
    """Download and atomically stage one arXiv paper's LaTeX source (or HTML/PDF fallback)."""
    clean_id, slug = sanitize_arxiv_identifier(raw_id)
    out_root = literature_dir.expanduser().resolve()
    out_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    final_dir = (out_root / slug).resolve()
    if not final_dir.is_relative_to(out_root):
        raise ValueError(f"Refusing path outside literature cache: {final_dir}")

    if final_dir.is_dir():
        existing = sorted(p.name for p in final_dir.iterdir() if p.is_file())
        if existing:
            return {
                "id": clean_id,
                "status": "cached",
                "directory": str(final_dir),
                "files": existing[:24],
                "file_count": len(existing),
            }

    tmp_dir = out_root / f".{slug}.tmp-{os.getpid()}-{time.time_ns()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    extracted: list[str] = []
    try:
        with suppress(*FETCH_EXCEPTIONS):
            eprint_blob = http_get_bytes(f"https://arxiv.org/e-print/{clean_id}", timeout=75)
            extracted = unpack_arxiv_eprint_blob(eprint_blob, tmp_dir, slug=slug)

        if not extracted:
            with suppress(*FETCH_EXCEPTIONS):
                html_blob = http_get_bytes(f"https://arxiv.org/html/{clean_id}", timeout=60)
                if b"<article" in html_blob or b"ltx_document" in html_blob:
                    html_name = f"{slug}.html"
                    (tmp_dir / html_name).write_bytes(html_blob)
                    extracted.append(html_name)

        if not extracted:
            pdf_blob = http_get_bytes(f"https://arxiv.org/pdf/{clean_id}.pdf", timeout=75)
            if not pdf_blob.startswith(b"%PDF"):
                raise ValueError(f"No valid e-print, HTML, or PDF payload found for {clean_id!r}.")
            pdf_name = f"{slug}.pdf"
            (tmp_dir / pdf_name).write_bytes(pdf_blob)
            extracted.append(pdf_name)

        replace_path(tmp_dir, final_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return {
        "id": clean_id,
        "status": "fetched",
        "directory": str(final_dir),
        "files": sorted(extracted)[:24],
        "file_count": len(extracted),
    }


def unpack_arxiv_eprint_blob(blob: bytes, dest_dir: Path, *, slug: str) -> list[str]:
    """Safely extract flat `__`-joined text/LaTeX files from `blob` into `dest_dir` without traversal."""
    extracted: list[str] = []
    resolved_dest = dest_dir.resolve()
    if tarfile.is_tarfile(io.BytesIO(blob)):
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as archive:
            for member in archive.getmembers():
                if (
                    not member.isfile()
                    or member.size <= 0
                    or member.size > MAX_ARCHIVE_MEMBER_BYTES
                ):
                    continue
                raw_parts = Path(member.name.replace("\\", "/")).parts
                if any(part == ".." for part in raw_parts):
                    continue
                safe_parts = [
                    SAFE_SLUG_RE.sub("_", part)
                    for part in raw_parts
                    if part not in ("", ".", "..", "/")
                ]
                safe_parts = [part for part in safe_parts if part and part not in (".", "..")]
                if not safe_parts:
                    continue
                flat_name = "__".join(safe_parts)
                if Path(flat_name).suffix.lower() not in ALLOWED_ARCHIVE_SUFFIXES:
                    continue
                target_file = (resolved_dest / flat_name).resolve()
                if not target_file.is_relative_to(resolved_dest):
                    continue
                handle = archive.extractfile(member)
                if handle is not None:
                    target_file.write_bytes(handle.read(MAX_ARCHIVE_MEMBER_BYTES))
                    extracted.append(flat_name)
        return extracted

    try:
        decompressed = gzip.decompress(blob)
        if len(decompressed) <= MAX_ARCHIVE_MEMBER_BYTES:
            (resolved_dest / "main.tex").write_bytes(decompressed)
            extracted.append("main.tex")
    except OSError:
        if blob.startswith(b"%PDF"):
            pdf_name = f"{slug}.pdf"
            (resolved_dest / pdf_name).write_bytes(blob)
            extracted.append(pdf_name)
    return extracted


def sanitize_arxiv_identifier(raw_id: str) -> tuple[str, str]:
    """Normalize `raw_id` into `(clean_arxiv_id, safe_directory_slug)`."""
    cleaned = raw_id.strip()
    if cleaned.lower().startswith("arxiv:"):
        cleaned = cleaned.split(":", 1)[1].strip()
    match = re.search(r"(\d{4}\.\d{4,5}|[a-zA-Z-]+/\d{7})(?:v\d+)?", cleaned)
    clean_id = match.group(1) if match else re.sub(r"v\d+$", "", cleaned)
    clean_id = clean_id.strip().strip("/")
    if not clean_id or ".." in clean_id:
        raise ValueError(f"Invalid arXiv identifier: {raw_id!r}")
    slug = SAFE_SLUG_RE.sub("_", clean_id.replace("/", "_")).strip("._-")
    if not slug:
        raise ValueError(f"Invalid arXiv identifier: {raw_id!r}")
    return clean_id, slug


def normalize_github_clone_target(spec: str) -> tuple[str, str]:
    """Normalize `owner/repo` or an HTTPS GitHub/Git URL into `(clone_url, safe_repo_slug)`."""
    cleaned = spec.strip().rstrip("/")
    if not cleaned:
        raise ValueError("Repository identifier must be non-empty.")
    if cleaned.startswith(("https://", "http://")):
        parsed = urllib.parse.urlsplit(cleaned)
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Invalid Git repository URL: {spec!r}")
        owner, repo = parts[-2], parts[-1].removesuffix(".git")
        url = cleaned if cleaned.endswith(".git") else f"{cleaned}.git"
    else:
        if cleaned.count("/") != 1 or cleaned.startswith("-"):
            raise ValueError(f"Pass `owner/repo` or an `https://` repository URL, got {spec!r}.")
        owner, repo = cleaned.split("/", 1)
        repo = repo.removesuffix(".git")
        url = f"https://github.com/{owner}/{repo}.git"

    safe_owner = SAFE_SLUG_RE.sub("-", owner).strip("._-")
    safe_repo = SAFE_SLUG_RE.sub("-", repo).strip("._-")
    if not safe_owner or not safe_repo:
        raise ValueError(f"Invalid repository owner/name in {spec!r}.")
    return url, f"{safe_owner}__{safe_repo}"


def format_openalex_work(work: Mapping[str, object]) -> dict[str, object]:
    """Project an OpenAlex work record into a compact metadata row."""
    oa = work.get("open_access")
    oa_map = oa if isinstance(oa, Mapping) else {}
    raw_authorships = work.get("authorships")
    authors: list[str] = []
    if isinstance(raw_authorships, list):
        for entry in raw_authorships[:5]:
            if isinstance(entry, Mapping) and isinstance(author := entry.get("author"), Mapping):
                name = str(author.get("display_name") or "").strip()
                if name:
                    authors.append(name)
    refs = work.get("referenced_works")
    return {
        "openalex_id": str(work.get("id") or "").rsplit("/", 1)[-1],
        "title": work.get("display_name") or work.get("title"),
        "year": work.get("publication_year"),
        "cited_by_count": work.get("cited_by_count", 0),
        "doi": work.get("doi"),
        "arxiv_id": extract_arxiv_id_from_work(work),
        "oa_url": oa_map.get("oa_url"),
        "authors": authors,
        "referenced_works_count": len(refs) if isinstance(refs, list) else 0,
        "abstract_filter_only": decode_inverted_abstract(work.get("abstract_inverted_index"))[:360],
    }


def extract_arxiv_id_from_work(work: Mapping[str, object]) -> str | None:
    """Extract canonical arXiv identifier from an OpenAlex work dictionary when available."""
    ids = work.get("ids")
    id_map = ids if isinstance(ids, Mapping) else {}
    primary_loc = work.get("primary_location")
    loc_map = primary_loc if isinstance(primary_loc, Mapping) else {}
    candidates: list[object] = [
        id_map.get("arxiv"),
        work.get("doi"),
        loc_map.get("landing_page_url"),
    ]
    locations = work.get("locations")
    if isinstance(locations, list):
        for loc in locations:
            if isinstance(loc, Mapping):
                candidates.append(loc.get("landing_page_url"))
                candidates.append(loc.get("pdf_url"))
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        url_match = re.search(
            r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5}|[a-z-]+/\d{7})",
            candidate,
            re.IGNORECASE,
        )
        if url_match:
            return url_match.group(1)
        doi_match = re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", candidate, re.IGNORECASE)
        if doi_match:
            return doi_match.group(1)
    return None


def decode_inverted_abstract(inv: object) -> str:
    """Reconstruct plain abstract text from OpenAlex's inverted word-position mapping."""
    if not isinstance(inv, Mapping) or not inv:
        return ""
    words: dict[int, str] = {}
    for token, positions in inv.items():
        if isinstance(token, str) and isinstance(positions, list):
            for pos in positions:
                if isinstance(pos, int):
                    words[pos] = token
    return " ".join(words[idx] for idx in sorted(words))
