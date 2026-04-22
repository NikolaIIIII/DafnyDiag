#!/usr/bin/env python3
"""
Recompute the Path-B blind diagnosis accuracy with the current detector.

This script intentionally re-runs the current extractor/diagnoser on the blind
annotation CSV instead of reusing the stored auto_diagnosis column from older
repair audits.  It writes a per-sample CSV and a compact JSON summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dafnydiag.diagnoser import TimeoutDiagnoser  # noqa: E402
from dafnydiag.extractor import MultiLayerFeatureExtractor  # noqa: E402
from dafnydiag.verifier import (  # noqa: E402
    DafnyVerifier,
    FileVerificationResult,
    MethodVerificationResult,
)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (center - radius) / denom, 100 * (center + radius) / denom


def load_audit_by_key(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    with path.open(newline="") as fh:
        return {
            (row.get("relative_path", ""), row.get("method_name", "")): row
            for row in csv.DictReader(fh)
        }


def copy_method_with_short_name(
    row_method: str,
    dfy_file: str,
    base: MethodVerificationResult | None,
    original_outcome: str,
) -> MethodVerificationResult:
    if base is None:
        return MethodVerificationResult(
            method_name=row_method,
            dfy_file=dfy_file,
            line=0,
            vc_type="correctness",
            outcome=original_outcome or "TimedOut",
            duration_ms=0.0,
            resource_count=0,
        )

    return MethodVerificationResult(
        method_name=row_method,
        dfy_file=dfy_file,
        line=base.line,
        vc_type=base.vc_type,
        outcome=base.outcome,
        duration_ms=base.duration_ms,
        resource_count=base.resource_count,
        error_messages=list(base.error_messages),
        assertion_batches=list(base.assertion_batches),
        text_log_section=base.text_log_section,
    )


def find_precheck_method(
    verifier: DafnyVerifier,
    dfy_file: str,
    method_name: str,
    precheck_dir: Path,
) -> tuple[MethodVerificationResult | None, str]:
    if not precheck_dir.is_dir():
        return None, ""

    file_result = verifier.load_from_output_dir(dfy_file, str(precheck_dir))
    for method in file_result.methods:
        if method.method_name == method_name or method.method_name.endswith("." + method_name):
            return method, str(precheck_dir)
    return None, str(precheck_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--annotations",
        default="results/dafny_libraries_blind_annotation.csv",
        help="Blind annotation CSV with manual_diagnosis.",
    )
    ap.add_argument(
        "--audit",
        default="results/rq2_timeouts_per_sample_audit.csv",
        help="Old audit CSV used only to locate saved precheck logs.",
    )
    ap.add_argument("--fixed-correct", type=int, default=48)
    ap.add_argument("--fixed-total", type=int, default=53)
    ap.add_argument("--out-dir", default="results/revised_blind_eval")
    args = ap.parse_args()

    annotations = ROOT / args.annotations
    audit_path = ROOT / args.audit
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with annotations.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    labeled = [
        row
        for row in rows
        if row.get("manual_diagnosis", "").strip() not in ("", "unknown")
    ]
    audit_by_key = load_audit_by_key(audit_path)

    verifier = DafnyVerifier()
    extractor = MultiLayerFeatureExtractor()
    diagnoser = TimeoutDiagnoser()

    sample_rows: list[dict] = []
    for row in labeled:
        dfy_file = row["dfy_file"]
        method_name = row["method_name"]
        manual = row["manual_diagnosis"].strip()

        audit_row = audit_by_key.get((row["relative_path"], method_name), {})
        precheck_dir = Path(audit_row.get("case_dir", "")) / "precheck"
        base_method, output_dir = find_precheck_method(
            verifier, dfy_file, method_name, precheck_dir
        )

        method = copy_method_with_short_name(
            method_name,
            dfy_file,
            base_method,
            row.get("original_outcome", "TimedOut"),
        )
        file_result = FileVerificationResult(
            dfy_file=dfy_file,
            total_verified=0,
            total_errors=1,
            total_out_of_resource=0,
            elapsed_ms=0.0,
            exit_code=4,
            dafny_version="4.11.0",
            methods=[method],
            output_dir=output_dir,
        )

        features = extractor.extract_all(dfy_file, method, file_result)
        diagnoses = diagnoser.diagnose(features)
        top = diagnoses[0]
        sample_rows.append(
            {
                "id": row["id"],
                "method_name": method_name,
                "relative_path": row["relative_path"],
                "manual_diagnosis": manual,
                "revised_auto_diagnosis": top.category,
                "revised_auto_confidence": f"{top.confidence:.3f}",
                "correct": str(top.category == manual).lower(),
                "method_source_found": str(bool(features.get("_method_source"))).lower(),
                "evidence": " | ".join(top.evidence[:4]),
                "top2": json.dumps(
                    [
                        {
                            "category": d.category,
                            "confidence": round(d.confidence, 3),
                        }
                        for d in diagnoses[:2]
                    ]
                ),
            }
        )

    correct = sum(1 for row in sample_rows if row["correct"] == "true")
    total = len(sample_rows)
    fixed_correct = args.fixed_correct
    fixed_total = args.fixed_total
    combined_correct = fixed_correct + correct
    combined_total = fixed_total + total
    blind_ci = wilson_ci(correct, total)
    combined_ci = wilson_ci(combined_correct, combined_total)

    confusion = Counter(
        (row["manual_diagnosis"], row["revised_auto_diagnosis"])
        for row in sample_rows
    )
    per_manual = Counter(row["manual_diagnosis"] for row in sample_rows)
    per_auto = Counter(row["revised_auto_diagnosis"] for row in sample_rows)

    summary = {
        "annotations": args.annotations,
        "audit_for_precheck_logs": args.audit,
        "blind_total": total,
        "blind_correct": correct,
        "blind_accuracy": round(100 * correct / total, 1) if total else None,
        "blind_wilson_95": [round(blind_ci[0], 1), round(blind_ci[1], 1)],
        "fixed_total": fixed_total,
        "fixed_correct": fixed_correct,
        "fixed_accuracy": round(100 * fixed_correct / fixed_total, 1),
        "combined_total": combined_total,
        "combined_correct": combined_correct,
        "combined_accuracy": round(100 * combined_correct / combined_total, 1),
        "combined_wilson_95": [round(combined_ci[0], 1), round(combined_ci[1], 1)],
        "manual_counts": dict(per_manual),
        "revised_auto_counts": dict(per_auto),
        "confusion_manual_to_auto": {
            f"{manual}->{auto}": count
            for (manual, auto), count in sorted(confusion.items())
        },
        "wrong": [
            row
            for row in sample_rows
            if row["correct"] != "true"
        ],
    }

    csv_path = out_dir / "revised_blind_eval.csv"
    json_path = out_dir / "revised_blind_eval_summary.json"
    fieldnames = [
        "id",
        "method_name",
        "relative_path",
        "manual_diagnosis",
        "revised_auto_diagnosis",
        "revised_auto_confidence",
        "correct",
        "method_source_found",
        "evidence",
        "top2",
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_rows)
    with json_path.open("w") as fh:
        json.dump(summary, fh, indent=2)

    print(
        "revised blind top-1: "
        f"{correct}/{total} = {100 * correct / total:.1f}% "
        f"Wilson95=[{blind_ci[0]:.1f}, {blind_ci[1]:.1f}]"
    )
    print(
        "combined with fixed set: "
        f"{combined_correct}/{combined_total} = "
        f"{100 * combined_correct / combined_total:.1f}% "
        f"Wilson95=[{combined_ci[0]:.1f}, {combined_ci[1]:.1f}]"
    )
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
