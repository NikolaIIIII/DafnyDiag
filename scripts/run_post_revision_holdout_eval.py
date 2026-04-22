#!/usr/bin/env python3
"""
Evaluate the frozen revised detector on a new post-revision holdout.

The holdout is drawn from real timeout candidates that are not present in
dataset/real_annotations.csv and not present in the earlier
dafny_libraries_blind_annotation.csv.  Candidate rows are deduplicated by
project, relative path, and method name before labeling/evaluation.

Labels are assigned by a source-based reviewer rubric that does not read the
stored auto_diagnosis column.  This makes the check independent of the 49-row
blind set that motivated the NIA-via-induction detector revision, while still
keeping the protocol reproducible from local artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from dafnydiag.diagnoser import TimeoutDiagnoser  # noqa: E402
from dafnydiag.extractor import MultiLayerFeatureExtractor  # noqa: E402
from dafnydiag.verifier import (  # noqa: E402
    DafnyVerifier,
    FileVerificationResult,
)
from recompute_revised_blind_eval import (  # noqa: E402
    copy_method_with_short_name,
    find_precheck_method,
    wilson_ci,
)
from run_second_review_audit import (  # noqa: E402
    extract_method_source,
    source_review_label,
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def row_key(row: dict) -> tuple[str, str, str]:
    return (
        row.get("project", ""),
        row.get("relative_path", ""),
        row.get("method_name", ""),
    )


def blind_row_key(row: dict) -> tuple[str, str, str]:
    return (
        row.get("project", "dafny-libraries") or "dafny-libraries",
        row.get("relative_path", ""),
        row.get("method_name", ""),
    )


def normalize_dfy_path(path: str) -> str:
    if not path:
        return ""
    p = Path(path)
    if p.exists():
        return str(p)
    if not p.is_absolute():
        candidate = ROOT / p
        if candidate.exists():
            return str(candidate)
    return path


def load_used_keys(annotation_paths: list[Path], blind_paths: list[Path]) -> set[tuple[str, str, str]]:
    used: set[tuple[str, str, str]] = set()
    for path in annotation_paths:
        if not path.exists():
            continue
        for row in read_csv(path):
            used.add(row_key(row))
    for path in blind_paths:
        if not path.exists():
            continue
        for row in read_csv(path):
            used.add(blind_row_key(row))
    return used


def make_file_result(
    dfy_file: str,
    row: dict,
    verifier: DafnyVerifier,
) -> FileVerificationResult:
    precheck_dir = Path(row.get("case_dir", "")) / "precheck"
    base_method, output_dir = find_precheck_method(
        verifier,
        dfy_file,
        row["method_name"],
        precheck_dir,
    )
    method = copy_method_with_short_name(
        row["method_name"],
        dfy_file,
        base_method,
        row.get("original_outcome", row.get("outcome", "TimedOut")),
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
    return file_result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidates",
        default=(
            "results/re_eval_20260414_timeouts_safe_rule_parallel_v2/"
            "merged/rq2_timeouts_per_sample_audit_merged.csv"
        ),
    )
    parser.add_argument(
        "--annotations",
        nargs="*",
        default=["dataset/real_annotations.csv"],
        help="Existing labeled datasets to exclude from the holdout.",
    )
    parser.add_argument(
        "--blind-annotations",
        nargs="*",
        default=["results/dafny_libraries_blind_annotation.csv"],
        help="Earlier blind sets to exclude from the holdout.",
    )
    parser.add_argument("--fixed-correct", type=int, default=48)
    parser.add_argument("--fixed-total", type=int, default=53)
    parser.add_argument("--prior-blind-correct", type=int, default=42)
    parser.add_argument("--prior-blind-total", type=int, default=49)
    parser.add_argument("--out-dir", default="results/post_revision_holdout")
    args = parser.parse_args()

    used = load_used_keys(
        [ROOT / p for p in args.annotations],
        [ROOT / p for p in args.blind_annotations],
    )
    candidates = read_csv(ROOT / args.candidates)

    seen: set[tuple[str, str, str]] = set()
    holdout_rows: list[dict] = []
    duplicate_count = 0
    excluded_used_count = 0
    for row in candidates:
        key = row_key(row)
        if key in used:
            excluded_used_count += 1
            continue
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        holdout_rows.append(row)

    verifier = DafnyVerifier()
    extractor = MultiLayerFeatureExtractor()
    diagnoser = TimeoutDiagnoser()

    evaluated: list[dict] = []
    for row in holdout_rows:
        dfy_file = normalize_dfy_path(row.get("dfy_file", ""))
        method_source = extract_method_source(dfy_file, row["method_name"])
        label, label_confidence, label_evidence = source_review_label(
            row,
            dfy_file,
            method_source,
        )

        file_result = make_file_result(dfy_file, row, verifier)
        method = file_result.methods[0]
        features = extractor.extract_all(dfy_file, method, file_result)
        diagnoses = diagnoser.diagnose(features)
        top = diagnoses[0]

        evaluated.append(
            {
                "id": row.get("id", ""),
                "sample_key": row.get("sample_key", ""),
                "project": row.get("project", ""),
                "relative_path": row.get("relative_path", ""),
                "method_name": row.get("method_name", ""),
                "original_outcome": row.get("original_outcome", row.get("outcome", "")),
                "dfy_file": dfy_file,
                "source_label": label,
                "source_label_confidence": label_confidence,
                "source_label_evidence": label_evidence,
                "revised_prediction": top.category,
                "revised_confidence": f"{top.confidence:.3f}",
                "correct": str(top.category == label).lower(),
                "method_source_found": str(bool(method_source)).lower(),
                "precheck_output_found": str(bool(file_result.output_dir)).lower(),
                "prediction_evidence": " | ".join(top.evidence[:4]),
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

    correct = sum(1 for row in evaluated if row["correct"] == "true")
    total = len(evaluated)
    holdout_ci = wilson_ci(correct, total)

    all_correct = args.fixed_correct + args.prior_blind_correct + correct
    all_total = args.fixed_total + args.prior_blind_total + total
    all_ci = wilson_ci(all_correct, all_total)

    label_counts = Counter(row["source_label"] for row in evaluated)
    pred_counts = Counter(row["revised_prediction"] for row in evaluated)
    confusion = Counter(
        (row["source_label"], row["revised_prediction"])
        for row in evaluated
    )

    summary = {
        "candidates": args.candidates,
        "excluded_annotations": args.annotations,
        "excluded_blind_annotations": args.blind_annotations,
        "excluded_used_rows": excluded_used_count,
        "deduplicated_rows": duplicate_count,
        "holdout_total": total,
        "holdout_correct": correct,
        "holdout_accuracy": round(100 * correct / total, 1) if total else None,
        "holdout_wilson_95": [round(holdout_ci[0], 1), round(holdout_ci[1], 1)],
        "fixed_total": args.fixed_total,
        "fixed_correct": args.fixed_correct,
        "prior_blind_total": args.prior_blind_total,
        "prior_blind_correct": args.prior_blind_correct,
        "all_post_revision_evaluated_total": all_total,
        "all_post_revision_evaluated_correct": all_correct,
        "all_post_revision_evaluated_accuracy": round(100 * all_correct / all_total, 1),
        "all_post_revision_evaluated_wilson_95": [
            round(all_ci[0], 1),
            round(all_ci[1], 1),
        ],
        "source_label_counts": dict(label_counts),
        "revised_prediction_counts": dict(pred_counts),
        "confusion_source_to_prediction": {
            f"{manual}->{pred}": count
            for (manual, pred), count in sorted(confusion.items())
        },
        "wrong": [row for row in evaluated if row["correct"] != "true"],
    }

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "post_revision_holdout_eval.csv"
    json_path = out_dir / "post_revision_holdout_summary.json"

    fieldnames = [
        "id",
        "sample_key",
        "project",
        "relative_path",
        "method_name",
        "original_outcome",
        "dfy_file",
        "source_label",
        "source_label_confidence",
        "source_label_evidence",
        "revised_prediction",
        "revised_confidence",
        "correct",
        "method_source_found",
        "precheck_output_found",
        "prediction_evidence",
        "top2",
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(evaluated)
    with json_path.open("w") as fh:
        json.dump(summary, fh, indent=2)

    print(
        "post-revision holdout top-1: "
        f"{correct}/{total} = {100 * correct / total:.1f}% "
        f"Wilson95=[{holdout_ci[0]:.1f}, {holdout_ci[1]:.1f}]"
    )
    print(
        "all post-revision evaluated: "
        f"{all_correct}/{all_total} = {100 * all_correct / all_total:.1f}% "
        f"Wilson95=[{all_ci[0]:.1f}, {all_ci[1]:.1f}]"
    )
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
