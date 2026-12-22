# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the InferRSI-Serving and ForeRSI projects
# Adapted from Truth-Ke/InferRSI-Serving (inferrsi_serving/eager/scripts/diff_inventory.py, Apache-2.0).

"""Diff two operator inventories (`op_inventory.csv` or `op_inventory.json`) across A/B trials.

Compares at kernel-family level by default so C++ template instantiations and per-shape BLAS
specializations (`cublas`, `cutlass`, `rocblas`, `hipblaslt`, `mcblas`, `mctlass`, `aclnn`) merge
cleanly. Pass `--level code` to also split by `code_leaf` when verifying whether an env var or
backend flag actually changed dispatch at a specific Python call site, or `--level row` for exact
kernel name and `input_dims` comparison.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
from typing import Any

__all__ = ["family", "key_of", "load_inventory", "main"]


def load_inventory(path: str) -> list[dict[str, Any]]:
    """Load an `op_inventory.json` or `op_inventory.csv` file."""
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as fh:
            return list(json.load(fh))
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def family(kernel: str) -> str:
    """Normalize C++/vendor template kernel names to a canonical operator family."""
    k = kernel.strip()
    k = re.sub(r"^void\s+", "", k)
    k = k.split("<")[0]
    k = re.sub(r"\(.*$", "", k)
    for prefix in ("mcblas__", "rocblas_", "hipblaslt_", "cublasLt", "Cijk_"):
        if k.startswith(prefix):
            return prefix.rstrip("_")
    return k


def key_of(row: dict[str, Any], level: str) -> tuple[str, ...]:
    """Build an aggregation key at `family`, `code`, or `row` granularity."""
    if level == "row":
        return (
            str(row["phase"]),
            str(row["cpu_op"]),
            str(row["gpu_kernel"]),
            str(row.get("input_dims", "")),
        )
    if level == "code":
        return (
            str(row["phase"]),
            str(row["cpu_op"]),
            family(str(row["gpu_kernel"])),
            str(row.get("code_leaf", "")),
        )
    return (str(row["phase"]), str(row["cpu_op"]), family(str(row["gpu_kernel"])))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point writing `diff.json` and `diff.md`."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", default="diff")
    ap.add_argument(
        "--level",
        choices=["family", "code", "row"],
        default="family",
        help="family: merge templates; code: also split by code_leaf; row: exact name+dims",
    )
    ap.add_argument("--ignore-unmatched", action="store_true")
    ap.add_argument("--min-delta", type=int, default=0, help="only report abs(call delta) >= this")
    args = ap.parse_args(argv)

    agg: dict[str, dict[tuple[str, ...], dict[str, float]]] = {}
    for tag, path in (("baseline", args.baseline), ("variant", args.variant)):
        acc: dict[tuple[str, ...], dict[str, float]] = collections.defaultdict(
            lambda: {"calls": 0.0, "gpu_us": 0.0}
        )
        for row in load_inventory(path):
            raw_steady = row.get("steady")
            if raw_steady is not None and str(raw_steady).lower() not in ("true", "1"):
                continue
            if args.ignore_unmatched and row["cpu_op"] == "<unmatched>":
                continue
            k = key_of(row, args.level)
            acc[k]["calls"] += int(row["calls"])
            acc[k]["gpu_us"] += float(row["gpu_us"])
        agg[tag] = acc

    rows: list[dict[str, Any]] = []
    for k in sorted(set(agg["baseline"]) | set(agg["variant"])):
        b = agg["baseline"].get(k, {"calls": 0.0, "gpu_us": 0.0})
        v = agg["variant"].get(k, {"calls": 0.0, "gpu_us": 0.0})
        b_calls, v_calls = int(b["calls"]), int(v["calls"])
        dc = v_calls - b_calls
        if abs(dc) < args.min_delta:
            continue
        if dc == 0:
            kind = "same"
        elif b_calls == 0:
            kind = "added"
        elif v_calls == 0:
            kind = "removed"
        else:
            kind = "changed"
        rows.append(
            {
                "kind": kind,
                "phase": k[0],
                "cpu_op": k[1],
                "kernel": k[2],
                "dims": k[3] if args.level == "row" and len(k) > 3 else "",
                "code": k[3] if args.level == "code" and len(k) > 3 else "",
                "baseline_calls": b_calls,
                "variant_calls": v_calls,
                "calls_delta": dc,
                "baseline_gpu_us": round(b["gpu_us"], 2),
                "variant_gpu_us": round(v["gpu_us"], 2),
                "gpu_us_delta": round(v["gpu_us"] - b["gpu_us"], 2),
            }
        )

    order = {"added": 0, "removed": 1, "changed": 2, "same": 3}
    rows.sort(key=lambda r: (r["phase"], order[r["kind"]], -abs(r["gpu_us_delta"])))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "diff.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    with open(os.path.join(args.out, "diff.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Operator inventory diff ({args.level})\n\n")
        fh.write(f"- baseline: `{args.baseline}`\n- variant: `{args.variant}`\n\n")
        if args.level == "code":
            fh.write(
                "| phase | kind | cpu_op | kernel family | code leaf | base calls | var calls | call delta | us delta |\n"
            )
            fh.write("|---|---|---|---|---|---:|---:|---:|---:|\n")
            for r in rows:
                fh.write(
                    f"| {r['phase']} | {r['kind']} | `{r['cpu_op']}` | `{r['kernel']}` | "
                    f"`{r['code']}` | {r['baseline_calls']} | {r['variant_calls']} | "
                    f"{r['calls_delta']:+d} | {r['gpu_us_delta']:+.1f} |\n"
                )
        else:
            fh.write(
                "| phase | kind | cpu_op | kernel family | base calls | var calls | call delta | us delta |\n"
            )
            fh.write("|---|---|---|---|---:|---:|---:|---:|\n")
            for r in rows:
                fh.write(
                    f"| {r['phase']} | {r['kind']} | `{r['cpu_op']}` | `{r['kernel']}` | "
                    f"{r['baseline_calls']} | {r['variant_calls']} | {r['calls_delta']:+d} | "
                    f"{r['gpu_us_delta']:+.1f} |\n"
                )
    print(f"wrote {args.out}/diff.json and {args.out}/diff.md ({len(rows)} rows)")
    for kind in ("removed", "added", "changed"):
        sel = [r for r in rows if r["kind"] == kind]
        print(f"\n=== {kind}: {len(sel)} ===")
        for r in sel[:25]:
            print(
                f"{r['phase']:<8} {r['calls_delta']:+6d} ({r['gpu_us_delta']:+9.1f}us)  "
                f"{r['cpu_op']:<28} -> {r['kernel'][:64]}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
