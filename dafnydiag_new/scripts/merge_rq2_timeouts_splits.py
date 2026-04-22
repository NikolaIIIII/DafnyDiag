#!/usr/bin/env python3
"""
Merge per-split outputs of `run_real_timeouts_eval.py` into a single, paper-ready
summary.

Typical usage:
  python3 scripts/merge_rq2_timeouts_splits.py \
    --base-dir results/re_eval_20260414_timeouts_safe_rule_parallel_v2 \
    --out-dir  results/re_eval_20260414_timeouts_safe_rule_parallel_v2/merged
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from glob import glob


def _read_csv_rows(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        raise SystemExit(f"no rows to write: {path}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.96
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2 * n)) / denom
    half = (z / denom) * ((phat * (1 - phat) / n) + (z * z) / (4 * n * n)) ** 0.5
    return max(0.0, center - half), min(1.0, center + half)


def is_candidate(r: dict, status_col: str) -> bool:
    st = (r.get(status_col) or "").strip()
    return st not in ("skipped", "already_passing", "")


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge per-split rq2_timeouts audit CSVs")
    ap.add_argument("--base-dir", required=True, help="Directory containing out_*/rq2_timeouts_per_sample_audit.csv")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    audit_paths = sorted(glob(os.path.join(args.base_dir, "out_*", "rq2_timeouts_per_sample_audit.csv")))
    if not audit_paths:
        raise SystemExit(f"No audit CSVs found under: {args.base_dir}")

    rows_all: list[dict] = []
    for p in audit_paths:
        rows_all.extend(_read_csv_rows(p))

    # De-duplicate by sample_key (keep first occurrence).
    merged = []
    seen = set()
    for r in rows_all:
        k = (r.get("sample_key") or "").strip()
        if not k:
            # Fall back to id if sample_key is missing (shouldn't happen).
            k = f"__missing_sample_key__:{(r.get('id') or '').strip()}"
        if k in seen:
            continue
        seen.add(k)
        merged.append(r)

    out_audit = os.path.join(args.out_dir, "rq2_timeouts_per_sample_audit_merged.csv")
    _write_csv(out_audit, merged)

    systems = [
        ("z3_tuning", "z3_status"),
        ("rule_only", "rule_status"),
        ("llm_direct", "llm_direct_status"),
        ("dafnydiag_full", "dafnydiag_full_status"),
        ("llm_lemma_predict", "llm_lemma_predict_status"),
    ]

    # System summary
    sys_rows = []
    for sys_name, col in systems:
        n = len(merged)
        n_skipped = sum(1 for r in merged if (r.get(col) or "") == "skipped")
        n_already = sum(1 for r in merged if (r.get(col) or "") == "already_passing")
        candidates = [r for r in merged if is_candidate(r, col)]
        n_cand = len(candidates)
        n_resolved = sum(1 for r in candidates if (r.get(col) or "") == "resolved")
        lo, hi = wilson_ci_95(n_resolved, n_cand)
        sys_rows.append({
            "system": sys_name,
            "n_samples": n,
            "n_skipped": n_skipped,
            "n_already_passing": n_already,
            "n_repair_candidates": n_cand,
            "n_resolved": n_resolved,
            "fix_rate": f"{(n_resolved / n_cand):.1%}" if n_cand else "N/A",
            "fix_rate_ci95_low": f"{lo:.3f}" if n_cand else "N/A",
            "fix_rate_ci95_high": f"{hi:.3f}" if n_cand else "N/A",
        })
    out_sys = os.path.join(args.out_dir, "rq2_timeouts_system_comparison_merged.csv")
    _write_csv(out_sys, sys_rows)

    # Per-project summary
    by_proj: dict[str, list[dict]] = defaultdict(list)
    for r in merged:
        by_proj[(r.get("project") or "N/A")].append(r)
    proj_rows = []
    for proj, rows in sorted(by_proj.items()):
        for sys_name, col in systems:
            candidates = [r for r in rows if is_candidate(r, col)]
            n_cand = len(candidates)
            n_resolved = sum(1 for r in candidates if (r.get(col) or "") == "resolved")
            lo, hi = wilson_ci_95(n_resolved, n_cand)
            proj_rows.append({
                "project": proj,
                "system": sys_name,
                "n_samples": len(rows),
                "n_repair_candidates": n_cand,
                "n_resolved": n_resolved,
                "fix_rate": f"{(n_resolved / n_cand):.1%}" if n_cand else "N/A",
                "fix_rate_ci95_low": f"{lo:.3f}" if n_cand else "N/A",
                "fix_rate_ci95_high": f"{hi:.3f}" if n_cand else "N/A",
            })
    out_proj = os.path.join(args.out_dir, "rq2_timeouts_per_project_merged.csv")
    _write_csv(out_proj, proj_rows)

    # Per-category summary
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in merged:
        by_cat[(r.get("auto_diagnosis") or "unknown")].append(r)
    cat_rows = []
    for cat, rows in sorted(by_cat.items()):
        for sys_name, col in systems:
            candidates = [r for r in rows if is_candidate(r, col)]
            n_cand = len(candidates)
            n_resolved = sum(1 for r in candidates if (r.get(col) or "") == "resolved")
            lo, hi = wilson_ci_95(n_resolved, n_cand)
            cat_rows.append({
                "category": cat,
                "system": sys_name,
                "n_samples": len(rows),
                "n_repair_candidates": n_cand,
                "n_resolved": n_resolved,
                "fix_rate": f"{(n_resolved / n_cand):.1%}" if n_cand else "N/A",
                "fix_rate_ci95_low": f"{lo:.3f}" if n_cand else "N/A",
                "fix_rate_ci95_high": f"{hi:.3f}" if n_cand else "N/A",
            })
    out_cat = os.path.join(args.out_dir, "rq2_timeouts_per_category_merged.csv")
    _write_csv(out_cat, cat_rows)

    print(f"Wrote: {out_audit}")
    print(f"Wrote: {out_sys}")
    print(f"Wrote: {out_proj}")
    print(f"Wrote: {out_cat}")


if __name__ == "__main__":
    main()

