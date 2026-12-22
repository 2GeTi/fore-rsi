# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the InferRSI-Serving and ForeRSI projects
# Adapted from Truth-Ke/InferRSI-Serving (inferrsi_serving/eager/scripts/scan_env_gates.py, Apache-2.0).

"""Discover environment-variable readers on observed Eager call stacks and verify source `if` gates.

Prevents tuning agents from trusting stale `environ.py` section comments:
  1. Lead discovery (no `--env-var`): walks AST function scopes of every Python frame observed in
     `op_inventory.json` / `op_inventory.csv` and lists all `envs.X`, `os.getenv("X")`, and
     `get_*_env_var("X")` reads actually reachable on the active forward stack.
  2. Gate inspection (`--env-var` / `--symbol` + `--ids`): scans engine/plugin source roots for
     every declaration, conditional `if` gate, and read site of the named setting.
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import json
import os
import re
from pathlib import Path
from typing import Any

__all__ = ["discover_readers", "is_steady", "load_inventory", "main", "scan"]

SKIP_DIRS = {".git", "__pycache__", "build", "dist", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
_FRAME_RE = re.compile(r"(.+?\.py)(?:\((\d+)\)|:(\d+)):?\s*(.*)")


def load_inventory(path: str) -> list[dict[str, Any]]:
    """Load `op_inventory.json` or `op_inventory.csv` emitted by `stage_trace_inventory.py`."""
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as fh:
            return list(json.load(fh))
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        for row in rows:
            if "id" in row and str(row["id"]).isdigit():
                row["id"] = int(row["id"])
        return rows


def is_steady(row: dict[str, Any]) -> bool:
    """Return True when `row` belongs to steady-state execution rather than first-use compile/init."""
    val = row.get("steady", True)
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


def patterns_for(var: str) -> list[re.Pattern[str]]:
    v = re.escape(var)
    return [
        re.compile(rf"""["']{v}["']"""),
        re.compile(rf"\benvs\.{v}\b"),
        re.compile(rf"get_(?:bool|int|str|float)_env_var\(\s*[\"']{v}[\"']"),
        re.compile(rf"os\.getenv\(\s*[\"']{v}[\"']"),
        re.compile(rf"os\.environ(?:\.get)?[\(\[]\s*[\"']{v}[\"']"),
    ]


def symbol_pattern(symbol: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(symbol)}\b")


def binding(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "worker": row.get("worker", f"rank-{row.get('rank', 0)}"),
        "phase": row.get("phase"),
        "rank": row.get("rank"),
        "id": row.get("id"),
    }


def eligible(row: dict[str, Any]) -> bool:
    return is_steady(row) and any(
        row.get(k) for k in ("stack", "code_leaf", "code_layer", "code_model")
    )


def _resolve_frame_path(raw_file: str, roots: list[str]) -> Path | None:
    cand = Path(raw_file)
    if cand.is_absolute() and cand.is_file():
        for root in roots:
            base = Path(root).resolve()
            if cand.resolve().is_relative_to(base):
                return cand.resolve()
        return cand.resolve()
    for root in roots:
        base = Path(root).resolve()
        rel_try = (
            base / Path(*cand.parts[1:])
            if (cand.parts and cand.parts[0] == base.name)
            else (base / cand)
        ).resolve()
        if rel_try.is_relative_to(base) and rel_try.is_file():
            return rel_try
        raw_str = raw_file.replace("\\", "/")
        marker = f"/{base.name}/"
        if marker in raw_str:
            suffix = raw_str.split(marker, 1)[1]
            sub_try = (base / suffix).resolve()
            if sub_try.is_relative_to(base) and sub_try.is_file():
                return sub_try
    return None


def discover_readers(inventories: list[str], roots: list[str]) -> dict[str, Any]:
    """Bind environment reads sitting inside Python functions observed on active Eager stacks."""
    files: dict[Path, list[tuple[int, str, dict[str, Any]]]] = collections.defaultdict(list)
    missing: set[str] = set()
    for inventory in inventories:
        for row in load_inventory(inventory):
            if not eligible(row):
                continue
            frames = set(str(row.get("stack", "")).split(" <- "))
            frames.update(str(row.get(key, "")) for key in ("code_leaf", "code_layer", "code_model"))
            for frame in sorted(frames):
                match = _FRAME_RE.match(frame.strip())
                if not match:
                    continue
                resolved = _resolve_frame_path(match[1], roots)
                if resolved is not None:
                    line_no = int(match[2] or match[3])
                    func_name = match[4].strip()
                    files[resolved].append((line_no, func_name, binding(row)))
                else:
                    missing.add(match[1])

    readers: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for path, sites in sorted(files.items()):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError):
            missing.add(str(path))
            continue
        functions = [
            n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        scopes: dict[ast.AST, list[dict[str, Any]]] = collections.defaultdict(list)
        for line, name, evidence in sites:
            for fn in functions:
                end_ln = getattr(fn, "end_lineno", fn.lineno) or fn.lineno
                if fn.lineno <= line <= end_ln and fn.name == name and evidence not in scopes[fn]:
                    scopes[fn].append(evidence)
        for node in ast.walk(tree):
            name_hit: str | None = None
            if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "envs":
                name_hit = node.attr
            elif (
                isinstance(node, ast.Call)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and re.fullmatch(
                    r"(?:os\.)?(?:getenv|environ\.get|get_(?:bool|int|str|float)_env_var)",
                    ast.unparse(node.func),
                )
            ):
                name_hit = node.args[0].value
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
                and ast.unparse(node.value) in {"os.environ", "environ"}
            ):
                name_hit = node.slice.value
            if not isinstance(name_hit, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", name_hit):
                continue
            node_ln = getattr(node, "lineno", -1)
            owner = max(
                (
                    fn
                    for fn in functions
                    if fn.lineno <= node_ln <= (getattr(fn, "end_lineno", fn.lineno) or fn.lineno)
                ),
                key=lambda fn: fn.lineno,
                default=None,
            )
            if owner in scopes and owner is not None:
                readers[name_hit].append(
                    {
                        "file": str(path),
                        "line": node_ln,
                        "function": owner.name,
                        "evidence": scopes[owner],
                    }
                )
    return {
        "files": sorted(map(str, files)),
        "missing": sorted(missing),
        "leads": dict(sorted(readers.items())),
    }


def scan(root: str, matchers: list[re.Pattern[str]], context: int) -> list[dict[str, Any]]:
    """Scan `.py`, `.cpp`, `.cc`, `.cu`, `.hip`, `.h`, `.hpp`, and `.cuh` files under `root`."""
    hits: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if not fn.endswith((".py", ".cpp", ".cc", ".cu", ".hip", ".h", ".hpp", ".cuh")):
                continue
            path = os.path.join(dirpath, fn)
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    lines = fh.read().splitlines()
            except OSError:
                continue
            for idx, line in enumerate(lines):
                if line.lstrip().startswith("#"):
                    continue
                if not any(p.search(line) for p in matchers):
                    continue
                hits.append(
                    {
                        "file": os.path.relpath(path, root),
                        "abs_file": path,
                        "line": idx + 1,
                        "kind": classify(lines, idx),
                        "code": line.strip(),
                        "context": "\n".join(lines[max(0, idx - context) : idx + context + 1]),
                    }
                )
    return hits


def declared_default(defaults_file: str | None, var: str) -> dict[str, Any] | None:
    if not defaults_file or not os.path.exists(defaults_file):
        return None
    pat = re.compile(rf"^\s*{re.escape(var)}\s*=\s*(Env\w+)\((.*?)\)\s*(?:#.*)?$")
    with open(defaults_file, encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh, 1):
            m = pat.match(line)
            if m:
                return {"line": idx, "kind": m.group(1), "value": m.group(2).strip()}
    return None


def classify(lines: list[str], idx: int) -> str:
    line = lines[idx]
    if re.search(r"^\s*[\w.]+\s*=\s*Env\w+\(", line):
        return "declaration"
    if re.search(r"\b(if|elif|while|and|or|not|return)\b", line):
        return "gate"
    prev = lines[idx - 1] if idx > 0 else ""
    if re.search(r"(if|elif|while|and|or)\s*\(?\s*$", prev.strip()):
        return "gate"
    return "read"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for lead discovery and named env-gate scanning."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--env-var", action="append", default=[])
    ap.add_argument(
        "--symbol",
        action="append",
        default=[],
        help="follow symbol uses, including stored attributes and decorators",
    )
    ap.add_argument("--inventory", action="append", required=True, help="observed op_inventory file")
    ap.add_argument("--ids", nargs="+", type=int, help="row ids in one observed worker/rank and phase")
    ap.add_argument("--source-root", action="append", required=True)
    ap.add_argument("--defaults-file", default=None)
    ap.add_argument("--context", type=int, default=2)
    ap.add_argument("--out", default="env_gates")
    args = ap.parse_args(argv)

    if not args.env_var and not args.symbol:
        if args.ids:
            ap.error("--ids is only used with --env-var or --symbol lookups")
        discovery = discover_readers(args.inventory, args.source_root)
        os.makedirs(args.out, exist_ok=True)
        Path(args.out, "env_leads.json").write_text(
            json.dumps(discovery, indent=2), encoding="utf-8"
        )
        print(
            f"{len(discovery['files'])} source files, {len(discovery['missing'])} unresolved paths, "
            f"{len(discovery['leads'])} potential settings. See {args.out}/env_leads.json"
        )
        return 0

    if len(args.inventory) != 1:
        ap.error("named lookups require a single --inventory file")
    inv_rows = load_inventory(args.inventory[0])
    if args.ids:
        rows = [r for r in inv_rows if int(r.get("id", -1)) in args.ids and eligible(r)]
        if {int(r["id"]) for r in rows} != set(args.ids):
            ap.error("--ids must identify steady rows with resolved Python call stacks")
    else:
        rows = [r for r in inv_rows if eligible(r)][:10]
    evidence = [binding(r) for r in rows]

    queries: dict[str, list[re.Pattern[str]]] = {var: patterns_for(var) for var in args.env_var}
    queries.update({f"symbol:{sym}": [symbol_pattern(sym)] for sym in args.symbol})
    results: dict[str, dict[str, Any]] = {
        key: {
            "default": declared_default(args.defaults_file, key) if key in args.env_var else None,
            "evidence": evidence,
            "hits": [],
        }
        for key in queries
    }
    matchers = [pattern for patterns in queries.values() for pattern in patterns]
    for root in args.source_root:
        for hit in scan(root, matchers, args.context):
            for key, patterns in queries.items():
                if any(p.search(hit["code"]) for p in patterns):
                    results[key]["hits"].append(hit)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "env_gates.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    md = ["# Named environment and symbol gates", "", f"Observed evidence: `{evidence}`", ""]
    for var, data in results.items():
        md.append(f"## `{var}`")
        md.append("")
        if data["default"]:
            d = data["default"]
            md.append(f"Declared default: `{d['kind']}({d['value']})` at line {d['line']}.")
        else:
            md.append("Declared default: not found in the supplied defaults file.")
        md.append("")
        md.append("| file:line | kind | code |")
        md.append("|---|---|---|")
        for h in data["hits"]:
            md.append(f"| `{h['file']}:{h['line']}` | {h['kind']} | `{h['code'][:140]}` |")
        md.append("")
    with open(os.path.join(args.out, "env_gates.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))

    for var, data in results.items():
        print(f"=== {var}: {len(data['hits'])} hits, default={data['default']}")
        for h in data["hits"][:40]:
            print(f"  {h['kind']:<11} {h['file']}:{h['line']}: {h['code'][:120]}")
    print(f"wrote {args.out}/env_gates.json and {args.out}/env_gates.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
