#!/usr/bin/env python3
"""
DafnyDiag: Dataset collection from verification results.

Scans run_verification.sh output directories, parses results.csv and meta.json,
and builds the unified full_dataset.json + annotations.csv.

Also runs the DafnyDiag rule-engine diagnosis on all failing samples to
pre-populate automatic diagnosis labels (for comparison with manual labels).

Usage:
  python scripts/collect_dataset.py \
      --results-dir benchmarks/real_results/ \
      --dataset     dataset/full_dataset.json \
      --annotations dataset/annotations.csv \
      [--run-diagnosis]
"""

import argparse
import csv
import json
import os
import re
import sys
from typing import Dict, List, Optional

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_results_dir(results_dir: str) -> List[Dict]:
    """Scan results directory and build dataset entries."""
    entries = []
    entry_id = 0

    for case_dir in sorted(os.listdir(results_dir)):
        case_path = os.path.join(results_dir, case_dir)
        if not os.path.isdir(case_path):
            continue

        meta_file   = os.path.join(case_path, "meta.json")
        csv_file    = os.path.join(case_path, "results.csv")
        stdout_file = os.path.join(case_path, "stdout.txt")
        boogie_file = os.path.join(case_path, "boogie.bpl")

        if not os.path.exists(meta_file):
            continue

        with open(meta_file) as f:
            meta = json.load(f)

        dfy_file = meta.get("file", "")

        # Parse CSV log
        methods = []
        if os.path.exists(csv_file):
            with open(csv_file, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    name    = row.get("TestResult.DisplayName", "")
                    outcome = row.get("TestResult.Outcome", "")
                    rc      = int(row.get("TestResult.ResourceCount", "0") or 0)
                    dur     = row.get("TestResult.Duration", "")
                    methods.append({
                        "name": name, "outcome": outcome,
                        "resource_count": rc, "duration": dur,
                    })

        has_failure    = meta.get("exit_code", 0) != 0
        failed_methods = [m["name"] for m in methods if m["outcome"] != "Passed"]

        # Collect SMT2 files if any
        smt2_files = [
            os.path.join(case_path, f)
            for f in os.listdir(case_path)
            if f.endswith(".smt2")
        ]

        # Infer project from path
        project = _infer_project(dfy_file)

        entries.append({
            "id": entry_id,
            "project": project,
            "dfy_file": dfy_file,
            "relative_path": os.path.relpath(dfy_file),
            "case_dir": case_path,
            "has_failure": has_failure,
            "failed_methods": failed_methods,
            "all_methods": methods,
            "exit_code": meta.get("exit_code", 0),
            "elapsed_ms": meta.get("elapsed_ms", 0),
            "timeout_setting": meta.get("timeout_setting", 30),
            "dafny_version": meta.get("dafny_version", ""),
            "smt2_file_count": len(smt2_files),
            "boogie_available": os.path.exists(boogie_file),
            # Human annotation fields (filled manually)
            "manual_diagnosis":   None,
            "manual_confidence":  None,
            "manual_annotator":   None,
            "manual_notes":       None,
            # Auto-diagnosis (filled by --run-diagnosis)
            "auto_diagnosis":     None,
            "auto_confidence":    None,
        })
        entry_id += 1

    return entries


def run_auto_diagnosis(
    entries: List[Dict], dafny_path: str = "dafny"
) -> List[Dict]:
    """Run DafnyDiag rule engine on all failing entries."""
    from dafnydiag.verifier import DafnyVerifier, FileVerificationResult
    from dafnydiag.extractor import MultiLayerFeatureExtractor
    from dafnydiag.diagnoser import TimeoutDiagnoser

    verifier  = DafnyVerifier(dafny_path, timeout_seconds=20)
    extractor = MultiLayerFeatureExtractor()
    diagnoser = TimeoutDiagnoser()

    failing = [e for e in entries if e["has_failure"]]
    print(f"Running auto-diagnosis on {len(failing)} failing samples...")

    for i, entry in enumerate(failing, 1):
        fpath = entry["dfy_file"]
        print(f"  [{i}/{len(failing)}] {os.path.basename(fpath)}")

        if not os.path.exists(fpath):
            entry["auto_diagnosis"]  = "file_not_found"
            entry["auto_confidence"] = 0.0
            continue

        try:
            out_dir = os.path.join(entry.get("case_dir", "/tmp"), "auto_diag")
            os.makedirs(out_dir, exist_ok=True)
            file_result = verifier.verify_and_collect(fpath, out_dir, try_export_boogie=False)

            if not file_result.timeout_methods:
                entry["auto_diagnosis"]  = "no_timeout_detected"
                entry["auto_confidence"] = 0.0
                continue

            method   = file_result.timeout_methods[0]
            features = extractor.extract_all(fpath, method, file_result)
            diagnoses = diagnoser.diagnose(features)

            if diagnoses:
                entry["auto_diagnosis"]  = diagnoses[0].category
                entry["auto_confidence"] = round(diagnoses[0].confidence, 3)
            else:
                entry["auto_diagnosis"]  = "unknown"
                entry["auto_confidence"] = 0.0
        except Exception as exc:
            entry["auto_diagnosis"]  = f"error: {exc}"
            entry["auto_confidence"] = 0.0

    return entries


def save_dataset(entries: List[Dict], dataset_path: str, annotations_path: str) -> None:
    os.makedirs(os.path.dirname(dataset_path) or ".", exist_ok=True)
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)

    os.makedirs(os.path.dirname(annotations_path) or ".", exist_ok=True)
    with open(annotations_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "project", "relative_path", "has_failure",
            "failed_methods", "auto_diagnosis", "auto_confidence",
            "manual_diagnosis", "manual_confidence",
            "manual_annotator", "manual_notes",
        ])
        for e in entries:
            writer.writerow([
                e["id"], e["project"], e["relative_path"], e["has_failure"],
                "|".join(e.get("failed_methods", [])),
                e.get("auto_diagnosis", ""),
                e.get("auto_confidence", ""),
                e.get("manual_diagnosis", ""),
                e.get("manual_confidence", ""),
                e.get("manual_annotator", ""),
                e.get("manual_notes", ""),
            ])

    failing = [e for e in entries if e["has_failure"]]
    cats: Dict[str, int] = {}
    for e in failing:
        c = e.get("auto_diagnosis", "unknown") or "unknown"
        cats[c] = cats.get(c, 0) + 1

    print(f"\nDataset saved: {dataset_path}")
    print(f"Annotations:  {annotations_path}")
    print(f"Total: {len(entries)}  Failing: {len(failing)}")
    print(f"Auto-diagnosis distribution: {json.dumps(cats, indent=2)}")


def _infer_project(fpath: str) -> str:
    for marker in ["ironfleet", "Ironclad", "daisy-nfsd", "aws-encryption",
                   "DafnyStandard", "dafny-source", "synthetic"]:
        if marker.lower() in fpath.lower():
            return marker
    return "unknown"


def main():
    parser = argparse.ArgumentParser(description="DafnyDiag Dataset Collection")
    parser.add_argument("--results-dir",  required=True,
                        help="Directory with run_verification.sh outputs")
    parser.add_argument("--dataset",      default="dataset/full_dataset.json")
    parser.add_argument("--annotations",  default="dataset/annotations.csv")
    parser.add_argument("--run-diagnosis", action="store_true",
                        help="Run DafnyDiag rule engine to auto-diagnose failing samples")
    parser.add_argument("--dafny",        default="dafny")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(proj_root)

    print(f"Scanning results: {args.results_dir}")
    entries = parse_results_dir(args.results_dir)
    print(f"Found {len(entries)} entries ({sum(1 for e in entries if e['has_failure'])} failing)")

    if args.run_diagnosis:
        entries = run_auto_diagnosis(entries, args.dafny)

    save_dataset(entries, args.dataset, args.annotations)


if __name__ == "__main__":
    main()
