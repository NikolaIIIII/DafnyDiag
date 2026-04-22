#!/usr/bin/env python3
"""
scripts/merge_naive_baseline.py

Merge 4 parallel naive-baseline output directories into a single summary.

Usage:
    python3 scripts/merge_naive_baseline.py \
        --base-dir results/naive_baseline_v1 \
        --out-dir  results/naive_baseline_v1/merged
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.96
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z / denom) * ((phat * (1 - phat) / n) + z * z / (4 * n * n)) ** 0.5
    return max(0.0, center - half), min(1.0, center + half)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="results/naive_baseline_v1")
    parser.add_argument("--out-dir", default="results/naive_baseline_v1/merged")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    base = args.base_dir if os.path.isabs(args.base_dir) else os.path.join(repo_root, args.base_dir)
    out = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(repo_root, args.out_dir)
    os.makedirs(out, exist_ok=True)

    all_per_sample = []
    loaded_splits = 0
    for i in range(4):
        rpath = os.path.join(base, f"out_{i}", "results.json")
        if not os.path.exists(rpath):
            print(f"WARNING: missing {rpath}")
            continue
        with open(rpath) as f:
            data = json.load(f)
        per = data.get("per_sample", [])
        all_per_sample.extend(per)
        loaded_splits += 1
        print(f"split_{i}: loaded {len(per)} samples")

    print(f"\nTotal merged: {len(all_per_sample)} samples from {loaded_splits} splits")

    n_total = len(all_per_sample)
    n_resolved = sum(1 for r in all_per_sample if r.get("final_status") == "resolved")
    n_unresolved = sum(1 for r in all_per_sample if r.get("final_status") == "unresolved")
    n_skipped = sum(1 for r in all_per_sample if r.get("final_status") == "skipped")

    lo, hi = wilson_ci_95(n_resolved, n_total)
    rate = n_resolved / n_total if n_total > 0 else 0.0

    by_mul: Counter = Counter()
    for r in all_per_sample:
        mul = r.get("resolved_at_multiplier")
        if mul:
            by_mul[mul] += 1

    by_project: dict = {}
    for r in all_per_sample:
        p = r.get("project", "unknown")
        if p not in by_project:
            by_project[p] = {"total": 0, "resolved": 0}
        by_project[p]["total"] += 1
        if r.get("final_status") == "resolved":
            by_project[p]["resolved"] += 1
    for p in by_project:
        t = by_project[p]["total"]
        rv = by_project[p]["resolved"]
        by_project[p]["rate"] = round(rv / t, 4) if t else 0.0

    summary = {
        "timestamp": datetime.now().isoformat(),
        "n_candidates": n_total,
        "n_resolved": n_resolved,
        "n_unresolved": n_unresolved,
        "n_skipped": n_skipped,
        "repair_rate": round(rate, 4),
        "wilson_ci_95_low": round(lo, 4),
        "wilson_ci_95_high": round(hi, 4),
        "resolved_by_multiplier": dict(sorted(by_mul.items())),
        "by_project": by_project,
        "note": (
            "Naive baseline: re-run Dafny with multiplied timeout on original source, "
            "no annotation or source modification. Resolved = any multiplier succeeds."
        ),
    }

    merged_path = os.path.join(out, "naive_baseline_merged.json")
    with open(merged_path, "w") as f:
        json.dump({"summary": summary, "per_sample": all_per_sample}, f, indent=2)

    csv_path = os.path.join(out, "naive_baseline_summary.csv")
    csv_rows = []
    for r in all_per_sample:
        csv_rows.append({
            "sample_key": r.get("sample_key", ""),
            "project": r.get("project", ""),
            "method_qual": r.get("method_qual", ""),
            "base_timeout": r.get("base_timeout", ""),
            "final_status": r.get("final_status", ""),
            "resolved_at_multiplier": r.get("resolved_at_multiplier", ""),
        })
    with open(csv_path, "w", newline="") as f:
        if csv_rows:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    print("\n" + "=" * 60)
    print("Naive baseline MERGED summary:")
    print(f"  Candidates : {n_total}")
    print(f"  Resolved   : {n_resolved}  ({rate:.1%})")
    print(f"  Unresolved : {n_unresolved}")
    print(f"  Skipped    : {n_skipped}")
    print(f"  Wilson 95% CI: [{lo:.3f}, {hi:.3f}]")
    print(f"  By multiplier: {dict(sorted(by_mul.items()))}")
    print(f"  By project:")
    for p, v in sorted(by_project.items()):
        print(f"    {p}: {v['resolved']}/{v['total']} = {v['rate']:.1%}")
    print(f"\n  Output: {merged_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
