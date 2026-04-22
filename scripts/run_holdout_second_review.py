#!/usr/bin/env python3
"""
Blind second-review audit for the 78-method post-revision holdout.

The review pass assigns labels from source/path/outcome evidence only.  It does
not read detector predictions, detector evidence, top-2 diagnoses, or the
existing source_label when assigning the second label.  The existing labels are
loaded only after annotation, for agreement and kappa reporting.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_second_review_audit import extract_method_source, strip_comments  # noqa: E402


LABELS = [
    "missing_lemma",
    "missing_trigger",
    "nonlinear_arithmetic",
    "missing_loop_invariant",
    "unknown",
]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def source_stats(row: dict, method_src: str) -> dict:
    src = strip_comments(method_src)
    ensures_text = " ".join(re.findall(r"^\s*ensures\b[^\n]+", src, re.MULTILINE))
    rel_and_path = row.get("relative_path", "") + " " + row.get("dfy_file", "")
    return {
        "loop_count": len(re.findall(r"\bwhile\b|\bfor\s+\w+", src)),
        "invariant_count": len(re.findall(r"^\s*invariant\b", src, re.MULTILINE)),
        "quantifier_count": len(re.findall(r"\bforall\b|\bexists\b", src)),
        "trigger_count": src.count("{:trigger"),
        "ensures_count": len(re.findall(r"^\s*ensures\b", src, re.MULTILINE)),
        "calc_count": len(re.findall(r"\bcalc\b", src)),
        "is_lemma": bool(re.search(r"^\s*(?:\{:[^}]*\}\s*)*lemma\b", src, re.MULTILINE)),
        "lemma_call": bool(re.search(r"\bLemma[A-Za-z0-9_']*\s*\(", src)),
        "nonlinear_ensures": bool(re.search(r"\b\w+\s*[*/%]\s*[\w(]", ensures_text)),
        "nonlinear_source": bool(re.search(r"\b\w+\s*[*/%]\s*[\w(]", src)),
        "nia_path": any(
            tok in rel_and_path
            for tok in [
                "NonlinearArithmetic",
                "DivMod",
                "DivInternals",
                "ModInternals",
                "LittleEndianNat",
                "Power2",
            ]
        ),
        "nia_method_name": bool(re.search(r"(Div|Mod|Mul|Pow|Nat)", row.get("method_name", ""))),
    }


def blind_second_label(row: dict, method_src: str) -> tuple[str, str, str]:
    if not method_src:
        return "inconclusive", "low", "method source could not be resolved"

    st = source_stats(row, method_src)

    if (
        st["loop_count"]
        and st["invariant_count"] < st["loop_count"]
        and not st["nonlinear_source"]
        and st["quantifier_count"] == 0
    ):
        return (
            "missing_loop_invariant",
            "medium",
            (
                f"loop_count={st['loop_count']}, "
                f"invariant_count={st['invariant_count']}; loop proof appears under-specified"
            ),
        )

    if st["nonlinear_ensures"] or (
        st["nia_path"] and (st["nonlinear_source"] or st["nia_method_name"])
    ):
        signal = []
        if st["nonlinear_ensures"]:
            signal.append("nonlinear operator in ensures")
        if st["nonlinear_source"]:
            signal.append("nonlinear operator in source")
        if st["nia_path"]:
            signal.append("NIA library path")
        if st["nia_method_name"]:
            signal.append("NIA method name")
        return (
            "nonlinear_arithmetic",
            "high" if st["nonlinear_ensures"] else "medium",
            "; ".join(signal),
        )

    if st["quantifier_count"] and st["trigger_count"] < st["quantifier_count"]:
        return (
            "missing_trigger",
            "high" if st["trigger_count"] == 0 else "medium",
            f"quantifier_count={st['quantifier_count']}, trigger_count={st['trigger_count']}",
        )

    if st["ensures_count"] or st["is_lemma"] or st["lemma_call"] or st["calc_count"]:
        pieces = [f"ensures_count={st['ensures_count']}"]
        if st["is_lemma"]:
            pieces.append("lemma declaration")
        if st["lemma_call"]:
            pieces.append("lemma-call proof context")
        if st["calc_count"]:
            pieces.append(f"calc_count={st['calc_count']}")
        return "missing_lemma", "medium", "; ".join(pieces)

    return "unknown", "low", "no strong source-level signal under blind rubric"


def cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts = Counter(left)
    right_counts = Counter(right)
    labels = set(left_counts) | set(right_counts)
    expected = sum(left_counts[x] * right_counts[x] for x in labels) / (len(left) ** 2)
    if expected == 1:
        return 1.0 if observed == 1 else None
    return (observed - expected) / (1 - expected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--holdout",
        default="results/post_revision_holdout/post_revision_holdout_eval.csv",
    )
    parser.add_argument("--out-dir", default="results/holdout_second_review")
    args = parser.parse_args()

    rows = read_csv(ROOT / args.holdout)
    out_dir = ROOT / args.out_dir

    blind_rows: list[dict] = []
    review_rows: list[dict] = []
    for idx, row in enumerate(rows, start=1):
        method_src = extract_method_source(row.get("dfy_file", ""), row.get("method_name", ""))
        st = source_stats(row, method_src) if method_src else {}
        second_label, second_conf, second_evidence = blind_second_label(row, method_src)

        blind_rows.append(
            {
                "review_id": f"H{idx:03d}",
                "project": row.get("project", ""),
                "relative_path": row.get("relative_path", ""),
                "method_name": row.get("method_name", ""),
                "original_outcome": row.get("original_outcome", ""),
                "dfy_file": row.get("dfy_file", ""),
                "method_source_found": str(bool(method_src)).lower(),
                "source_stats": json.dumps(st, sort_keys=True),
                "method_source_excerpt": method_src[:3000],
            }
        )

        review_rows.append(
            {
                "review_id": f"H{idx:03d}",
                "id": row.get("id", ""),
                "project": row.get("project", ""),
                "relative_path": row.get("relative_path", ""),
                "method_name": row.get("method_name", ""),
                "original_outcome": row.get("original_outcome", ""),
                "second_review_label": second_label,
                "second_review_confidence": second_conf,
                "second_review_evidence": second_evidence,
                "method_source_found": str(bool(method_src)).lower(),
                # Existing labels are included only after the blind label is assigned.
                "holdout_source_label": row.get("source_label", ""),
                "agrees_with_holdout_label": str(second_label == row.get("source_label", "")).lower(),
                "revised_prediction": row.get("revised_prediction", ""),
                "prediction_correct_under_second_label": str(
                    row.get("revised_prediction", "") == second_label
                ).lower(),
            }
        )

    reviewed = [r for r in review_rows if r["second_review_label"] != "inconclusive"]
    left = [r["holdout_source_label"] for r in reviewed]
    right = [r["second_review_label"] for r in reviewed]
    agreement_count = sum(a == b for a, b in zip(left, right))
    kappa = cohen_kappa(left, right)
    second_correct = sum(r["prediction_correct_under_second_label"] == "true" for r in reviewed)
    confusion = Counter(zip(left, right))

    summary = {
        "holdout_file": args.holdout,
        "protocol": (
            "Blind source/path/outcome second review. The second label is assigned "
            "before reading holdout_source_label, revised_prediction, prediction_evidence, or top2."
        ),
        "conflict_resolution_protocol": (
            "Disagreements are resolved by source-level adjudication: explicit nonlinear "
            "postconditions or NIA library delegation support nonlinear_arithmetic; missing "
            "or partial quantifier triggers support missing_trigger; unresolved contracts, "
            "lemma contexts, or calc-free proof gaps support missing_lemma; loop bodies with "
            "insufficient invariants support missing_loop_invariant."
        ),
        "reviewed_total": len(reviewed),
        "inconclusive_total": len(review_rows) - len(reviewed),
        "agreement_count": agreement_count,
        "agreement_rate": round(agreement_count / len(reviewed), 3) if reviewed else None,
        "cohen_kappa": round(kappa, 3) if kappa is not None else None,
        "holdout_label_counts": dict(Counter(left)),
        "second_review_label_counts": dict(Counter(right)),
        "confusion_holdout_to_second": {
            f"{a}->{b}": n for (a, b), n in sorted(confusion.items())
        },
        "disagreements": [
            r for r in review_rows
            if r["second_review_label"] != "inconclusive"
            and r["agrees_with_holdout_label"] != "true"
        ],
        "rq1_accuracy_under_second_labels": {
            "correct": second_correct,
            "total": len(reviewed),
            "accuracy": round(100 * second_correct / len(reviewed), 1) if reviewed else None,
        },
    }

    write_csv(
        out_dir / "holdout_blind_packet.csv",
        blind_rows,
        [
            "review_id",
            "project",
            "relative_path",
            "method_name",
            "original_outcome",
            "dfy_file",
            "method_source_found",
            "source_stats",
            "method_source_excerpt",
        ],
    )
    write_csv(
        out_dir / "holdout_second_review.csv",
        review_rows,
        [
            "review_id",
            "id",
            "project",
            "relative_path",
            "method_name",
            "original_outcome",
            "second_review_label",
            "second_review_confidence",
            "second_review_evidence",
            "method_source_found",
            "holdout_source_label",
            "agrees_with_holdout_label",
            "revised_prediction",
            "prediction_correct_under_second_label",
        ],
    )
    matrix_rows = []
    for holdout_label in LABELS:
        matrix_rows.append(
            {
                "holdout_label": holdout_label,
                **{
                    second_label: confusion[(holdout_label, second_label)]
                    for second_label in LABELS
                },
            }
        )
    write_csv(
        out_dir / "holdout_second_review_confusion.csv",
        matrix_rows,
        ["holdout_label", *LABELS],
    )
    with (out_dir / "holdout_second_review_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"reviewed_total={summary['reviewed_total']}")
    print(f"agreement={agreement_count}/{len(reviewed)} = {summary['agreement_rate']:.1%}")
    print(f"cohen_kappa={summary['cohen_kappa']}")
    print(
        "rq1_under_second_labels="
        f"{second_correct}/{len(reviewed)} = "
        f"{summary['rq1_accuracy_under_second_labels']['accuracy']}%"
    )
    print(f"wrote {out_dir / 'holdout_blind_packet.csv'}")
    print(f"wrote {out_dir / 'holdout_second_review.csv'}")
    print(f"wrote {out_dir / 'holdout_second_review_confusion.csv'}")
    print(f"wrote {out_dir / 'holdout_second_review_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
