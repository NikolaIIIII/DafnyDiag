#!/usr/bin/env python3
"""
Build an extended real-failures CSV by merging multiple collection runs.

Inputs:
  - results/real_failures.csv (existing 3s dataset; already enriched)
  - benchmarks/real_results/daisy-nfsd-1s/failures.csv (raw; enrich via parsing saved logs)
  - benchmarks/real_results/dafny-vmc-1s-filterpos/failures.csv (already enriched)
  - optional: other filterpos collectors (already enriched)

Output:
  results/real_failures_extended.csv

Hard rule: all rows are traceable to on-disk Dafny logs; this script does not
fabricate any outcomes.
"""

import argparse
import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier
from dafnydiag.extractor import MultiLayerFeatureExtractor
from dafnydiag.diagnoser import TimeoutDiagnoser


def read_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def method_name_suffix(name: str) -> str:
    parts = (name or "").split(".")
    return parts[-1] if parts else name


def enrich_daisy_nfsd_1s(failures_csv: str, results_dir: str, commit: str) -> list[dict]:
    verifier = DafnyVerifier(timeout_seconds=1, cores=2)
    extractor = MultiLayerFeatureExtractor()
    diagnoser = TimeoutDiagnoser()

    rows = []
    for r in read_csv(failures_csv):
        # Keep only correctness rows to avoid double-counting well-formedness checks
        if "(correctness)" not in (r.get("method_raw") or ""):
            continue

        rel_path = r["relative_path"]
        dfy_file = r["dfy_file"]
        case_dir = os.path.join(results_dir, rel_path.replace("/", "__"))

        file_result = verifier.load_from_output_dir(dfy_file, case_dir)
        candidates = [
            m for m in file_result.methods
            if m.vc_type == "correctness"
            and m.outcome != "Passed"
            and method_name_suffix(m.method_name) == r["method_name"]
        ]
        if not candidates:
            continue

        method = candidates[0]
        feats = extractor.extract_all(dfy_file, method, file_result)
        diags = diagnoser.diagnose(feats)
        top = diags[0]

        rows.append({
            "project": "daisy-nfsd",
            "commit": commit,
            "relative_path": rel_path,
            "method_name": r["method_name"],
            "outcome": method.outcome,
            "duration_ms": int(method.duration_ms) if method.duration_ms else "",
            "resources": int(method.resource_count) if method.resource_count else "",
            "timeout_setting": r.get("timeout_setting", "1"),
            "auto_diagnosis": top.category,
            "auto_confidence": round(top.confidence, 3),
            "auto_evidence": " | ".join(top.evidence[:3]),
            "source_run": "daisy-nfsd-1s",
        })
    return rows


def load_enriched_failures(path: str, source_run: str) -> list[dict]:
    rows = []
    for r in read_csv(path):
        rows.append({
            "project": r.get("project", ""),
            "commit": r.get("commit", ""),
            "relative_path": r.get("relative_path", ""),
            "method_name": r.get("method_name", ""),
            "outcome": r.get("outcome", ""),
            "duration_ms": r.get("duration_ms", ""),
            "resources": r.get("resources", ""),
            "timeout_setting": r.get("timeout_setting", ""),
            "auto_diagnosis": r.get("auto_diagnosis", ""),
            "auto_confidence": r.get("auto_confidence", ""),
            "auto_evidence": r.get("auto_evidence", ""),
            "source_run": source_run,
        })
    return rows


def load_existing_real_failures(path: str) -> list[dict]:
    rows = []
    for r in read_csv(path):
        rows.append({
            "project": r.get("project", ""),
            "commit": r.get("commit", ""),
            "relative_path": r.get("relative_path", ""),
            "method_name": r.get("method_name", ""),
            "outcome": r.get("outcome", ""),
            "duration_ms": r.get("duration_ms", ""),
            "resources": r.get("resources", ""),
            "timeout_setting": r.get("timeout_setting", ""),
            "auto_diagnosis": r.get("auto_diagnosis", ""),
            "auto_confidence": r.get("auto_confidence", ""),
            "auto_evidence": r.get("auto_evidence", ""),
            "source_run": "real_failures_3s",
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results/real_failures_extended.csv")
    ap.add_argument("--base", default="results/real_failures.csv")
    ap.add_argument("--daisy-1s-failures", default="benchmarks/real_results/daisy-nfsd-1s/failures.csv")
    ap.add_argument("--daisy-1s-results", default="benchmarks/real_results/daisy-nfsd-1s")
    ap.add_argument("--daisy-commit", default="68530c3b")
    ap.add_argument("--vmc-1s-filterpos", default="benchmarks/real_results/dafny-vmc-1s-filterpos/failures.csv")
    ap.add_argument("--stdlib-std", default="benchmarks/real_results/dafny-stdlib-3s-filterpos-std/failures.csv")
    args = ap.parse_args()

    all_rows: list[dict] = []
    if os.path.exists(args.base):
        all_rows.extend(load_existing_real_failures(args.base))

    if os.path.exists(args.daisy_1s_failures):
        all_rows.extend(enrich_daisy_nfsd_1s(args.daisy_1s_failures, args.daisy_1s_results, args.daisy_commit))

    if os.path.exists(args.vmc_1s_filterpos):
        all_rows.extend(load_enriched_failures(args.vmc_1s_filterpos, "dafny-vmc-1s-filterpos"))

    if os.path.exists(args.stdlib_std):
        all_rows.extend(load_enriched_failures(args.stdlib_std, "dafny-stdlib-3s-filterpos-std"))

    # Add id + sample_key
    out_rows = []
    for i, r in enumerate(all_rows, 1):
        sample_key = f"{r['project']}:{r['relative_path']}:{r['method_name']}:{r['timeout_setting']}"
        out_rows.append({"id": i, "sample_key": sample_key, **r})

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else [])
        if out_rows:
            w.writeheader()
            w.writerows(out_rows)

    cats = Counter(r.get("auto_diagnosis", "unknown") or "unknown" for r in out_rows)
    projs = Counter(r.get("project", "") for r in out_rows)
    print(f"Wrote: {args.output}")
    print(f"Rows: {len(out_rows)}")
    print(f"Projects: {dict(projs)}")
    print(f"Auto diagnosis: {dict(cats)}")


if __name__ == "__main__":
    main()

