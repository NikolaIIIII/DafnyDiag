#!/usr/bin/env python3
"""
Compute a "pipeline" repair rate by combining:

  - baseline rule-only audit (e.g., safe timeout structuring annotations), and
  - a second-stage lemma-search audit run on the remaining unresolved candidates.

This script is intended for the workflow:
  1) Run rule-only on the full `real_timeouts_merged.csv` set.
  2) Extract unresolved repair candidates.
  3) Run `--lemma-search` only on that subset.
  4) Merge both into a single, paper-ready pipeline fix rate.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict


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


def is_rule_candidate(r: dict) -> bool:
    st = (r.get("rule_status") or "").strip()
    return st not in ("skipped", "already_passing", "")


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge rule-only + lemma-search audits into a pipeline fix rate")
    ap.add_argument("--baseline-audit", required=True,
                    help="Merged audit CSV from the rule-only run (full dataset).")
    ap.add_argument("--lemma-audit", required=True,
                    help="Merged audit CSV from the lemma-search run (typically only unresolved subset).")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    baseline = _read_csv_rows(args.baseline_audit)
    lemma = _read_csv_rows(args.lemma_audit)

    base_by_key: dict[str, dict] = {}
    for r in baseline:
        k = (r.get("sample_key") or "").strip()
        if not k:
            continue
        base_by_key.setdefault(k, r)

    lemma_by_key: dict[str, dict] = {}
    for r in lemma:
        k = (r.get("sample_key") or "").strip()
        if not k:
            continue
        lemma_by_key.setdefault(k, r)

    # Per-sample pipeline audit
    per_sample = []
    for k, r in sorted(base_by_key.items()):
        rule_status = (r.get("rule_status") or "").strip()
        lemma_row = lemma_by_key.get(k, {})
        lemma_status = (lemma_row.get("llm_lemma_predict_status") or "").strip() or "missing"

        if rule_status == "resolved":
            pipeline_status = "resolved"
        elif lemma_status == "resolved":
            pipeline_status = "resolved"
        elif rule_status in ("skipped", "already_passing"):
            pipeline_status = rule_status
        else:
            pipeline_status = "unresolved"

        per_sample.append({
            "sample_key": k,
            "project": (r.get("project") or "").strip(),
            "relative_path": (r.get("relative_path") or "").strip(),
            "method_qual": (r.get("method_qual") or "").strip(),
            "method_name": (r.get("method_name") or "").strip(),
            "timeout_setting": (r.get("timeout_setting") or "").strip(),
            "auto_diagnosis": (r.get("auto_diagnosis") or "").strip(),
            "rule_status": rule_status,
            "llm_lemma_predict_status": lemma_status,
            "pipeline_status": pipeline_status,
            "baseline_case_dir": (r.get("case_dir") or "").strip(),
            "lemma_case_dir": (lemma_row.get("case_dir") or "").strip(),
        })

    out_per_sample = os.path.join(args.out_dir, "rq2_timeouts_pipeline_per_sample_audit.csv")
    _write_csv(out_per_sample, per_sample)

    # System-level summary (rule-only vs pipeline)
    candidates = [r for r in per_sample if is_rule_candidate(r)]
    n_cand = len(candidates)
    n_rule_resolved = sum(1 for r in candidates if r.get("rule_status") == "resolved")
    n_pipeline_resolved = sum(1 for r in candidates if r.get("pipeline_status") == "resolved")
    n_lemma_extra = n_pipeline_resolved - n_rule_resolved

    rule_lo, rule_hi = wilson_ci_95(n_rule_resolved, n_cand)
    pipe_lo, pipe_hi = wilson_ci_95(n_pipeline_resolved, n_cand)

    sys_rows = [
        {
            "system": "rule_only",
            "n_samples": len(per_sample),
            "n_repair_candidates": n_cand,
            "n_resolved": n_rule_resolved,
            "fix_rate": f"{(n_rule_resolved / n_cand):.1%}" if n_cand else "N/A",
            "fix_rate_ci95_low": f"{rule_lo:.3f}" if n_cand else "N/A",
            "fix_rate_ci95_high": f"{rule_hi:.3f}" if n_cand else "N/A",
            "note": "",
        },
        {
            "system": "rule_plus_lemma_search",
            "n_samples": len(per_sample),
            "n_repair_candidates": n_cand,
            "n_resolved": n_pipeline_resolved,
            "fix_rate": f"{(n_pipeline_resolved / n_cand):.1%}" if n_cand else "N/A",
            "fix_rate_ci95_low": f"{pipe_lo:.3f}" if n_cand else "N/A",
            "fix_rate_ci95_high": f"{pipe_hi:.3f}" if n_cand else "N/A",
            "note": f"incremental_resolved_by_lemma_search={n_lemma_extra}",
        },
    ]
    out_sys = os.path.join(args.out_dir, "rq2_timeouts_pipeline_system_comparison.csv")
    _write_csv(out_sys, sys_rows)

    # Per-project summary
    by_proj: dict[str, list[dict]] = defaultdict(list)
    for r in per_sample:
        by_proj[(r.get("project") or "N/A")].append(r)
    proj_rows = []
    for proj, rows in sorted(by_proj.items()):
        cand = [r for r in rows if is_rule_candidate(r)]
        n_c = len(cand)
        n_rule = sum(1 for r in cand if r.get("rule_status") == "resolved")
        n_pipe = sum(1 for r in cand if r.get("pipeline_status") == "resolved")
        lo_r, hi_r = wilson_ci_95(n_rule, n_c)
        lo_p, hi_p = wilson_ci_95(n_pipe, n_c)
        proj_rows.append({
            "project": proj,
            "n_samples": len(rows),
            "n_repair_candidates": n_c,
            "rule_only_resolved": n_rule,
            "rule_only_fix_rate": f"{(n_rule / n_c):.1%}" if n_c else "N/A",
            "rule_only_ci95_low": f"{lo_r:.3f}" if n_c else "N/A",
            "rule_only_ci95_high": f"{hi_r:.3f}" if n_c else "N/A",
            "pipeline_resolved": n_pipe,
            "pipeline_fix_rate": f"{(n_pipe / n_c):.1%}" if n_c else "N/A",
            "pipeline_ci95_low": f"{lo_p:.3f}" if n_c else "N/A",
            "pipeline_ci95_high": f"{hi_p:.3f}" if n_c else "N/A",
            "incremental_by_lemma_search": n_pipe - n_rule,
        })
    out_proj = os.path.join(args.out_dir, "rq2_timeouts_pipeline_per_project.csv")
    _write_csv(out_proj, proj_rows)

    # Per-category summary
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in per_sample:
        by_cat[(r.get("auto_diagnosis") or "unknown")].append(r)
    cat_rows = []
    for cat, rows in sorted(by_cat.items()):
        cand = [r for r in rows if is_rule_candidate(r)]
        n_c = len(cand)
        n_rule = sum(1 for r in cand if r.get("rule_status") == "resolved")
        n_pipe = sum(1 for r in cand if r.get("pipeline_status") == "resolved")
        lo_r, hi_r = wilson_ci_95(n_rule, n_c)
        lo_p, hi_p = wilson_ci_95(n_pipe, n_c)
        cat_rows.append({
            "category": cat,
            "n_samples": len(rows),
            "n_repair_candidates": n_c,
            "rule_only_resolved": n_rule,
            "rule_only_fix_rate": f"{(n_rule / n_c):.1%}" if n_c else "N/A",
            "rule_only_ci95_low": f"{lo_r:.3f}" if n_c else "N/A",
            "rule_only_ci95_high": f"{hi_r:.3f}" if n_c else "N/A",
            "pipeline_resolved": n_pipe,
            "pipeline_fix_rate": f"{(n_pipe / n_c):.1%}" if n_c else "N/A",
            "pipeline_ci95_low": f"{lo_p:.3f}" if n_c else "N/A",
            "pipeline_ci95_high": f"{hi_p:.3f}" if n_c else "N/A",
            "incremental_by_lemma_search": n_pipe - n_rule,
        })
    out_cat = os.path.join(args.out_dir, "rq2_timeouts_pipeline_per_category.csv")
    _write_csv(out_cat, cat_rows)

    print(f"Wrote: {out_per_sample}")
    print(f"Wrote: {out_sys}")
    print(f"Wrote: {out_proj}")
    print(f"Wrote: {out_cat}")


if __name__ == "__main__":
    main()

