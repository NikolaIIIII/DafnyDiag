#!/usr/bin/env python3
"""
Layer ablation for DafnyDiag diagnosis (RQ1).

Goal: quantify the contribution of each feature layer in MultiLayerFeatureExtractor:
  - Dafny source
  - verification text log
  - Boogie IR
  - SMT2 queries

This script runs Dafny verification with Boogie/SMT2 export enabled, then re-runs
TimeoutDiagnoser under different layer masks and computes:
  - coverage (top-1 != unknown)
  - top-1 accuracy
  - macro F1 (over the 5 core categories; unknown excluded from label set)
  - confusion matrix

Outputs:
  results/ablation_layers_synth.csv
  results/ablation_layers_synth_confusion.csv
  results/ablation_layers_synth_per_sample.csv

Usage:
  cd /path/to/DafnyDiag-artifact
  PYTHONUNBUFFERED=1 python3 -u scripts/run_ablation_layers.py \
      --dataset dataset/full_dataset.json \
      --bench benchmarks/synthetic \
      --timeout 10
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier
from dafnydiag.extractor import MultiLayerFeatureExtractor
from dafnydiag.diagnoser import TimeoutDiagnoser


CATEGORIES = [
    "missing_loop_invariant",
    "missing_trigger",
    "complex_bitvector",
    "missing_lemma",
    "nonlinear_arithmetic",
]


LAYER_CONFIGS = {
    "full":        {"dafny": True, "log": True, "boogie": True,  "smt2": True},
    "no_smt2":     {"dafny": True, "log": True, "boogie": True,  "smt2": False},
    "no_boogie":   {"dafny": True, "log": True, "boogie": False, "smt2": True},
    "source_log":  {"dafny": True, "log": True, "boogie": False, "smt2": False},
    "source_only": {"dafny": True, "log": False, "boogie": False, "smt2": False},
}


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def compute_macro_f1(rows: list[dict]) -> float:
    # rows: [{"true": ..., "pred": ...}, ...]
    per_cat = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CATEGORIES}
    for r in rows:
        true = r["true"]
        pred = r["pred"]
        if true not in per_cat:
            continue
        if pred == true:
            per_cat[true]["tp"] += 1
        else:
            per_cat[true]["fn"] += 1
            if pred in per_cat:
                per_cat[pred]["fp"] += 1
    f1s = []
    for c in CATEGORIES:
        tp, fp, fn = per_cat[c]["tp"], per_cat[c]["fp"], per_cat[c]["fn"]
        _, _, f1 = precision_recall_f1(tp, fp, fn)
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0


def pick_failing_method(file_result, preferred_method_name: str | None):
    failing = file_result.timeout_methods
    if preferred_method_name:
        for m in failing:
            if m.method_name == preferred_method_name:
                return m
    return failing[0] if failing else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset/full_dataset.json")
    ap.add_argument("--bench", default="benchmarks/synthetic")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--timeout", type=int, default=10)
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=0, help="0=all failing")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.dataset) as f:
        dataset = json.load(f)

    failing = [s for s in dataset if s.get("has_failure")]
    if args.max_samples:
        failing = failing[:args.max_samples]

    verifier = DafnyVerifier(timeout_seconds=args.timeout, cores=args.cores)
    extractor = MultiLayerFeatureExtractor()
    diagnoser = TimeoutDiagnoser()

    per_sample_rows = []
    per_config_predictions: dict[str, list[dict]] = {k: [] for k in LAYER_CONFIGS}

    total = len(failing)
    for i, sample in enumerate(failing, 1):
        rel = sample["relative_path"]
        dfy_file = os.path.join(args.bench, rel)
        true_cat = sample.get("manual_diagnosis", "unknown")
        failed_methods = (sample.get("failed_methods") or "").split("|")[0].split(",")[0].strip()
        preferred = failed_methods or None

        print(f"[{i:2d}/{total}] {rel}  true={true_cat}")

        out_dir = os.path.join(args.output_dir, "ablation_layers", rel.replace("/", "__"))
        file_result = verifier.verify_and_collect(dfy_file, out_dir, try_export_boogie=True)
        method = pick_failing_method(file_result, preferred)
        if not method:
            print("  skip: no failing method in current run")
            continue

        for cfg_name, layer_mask in LAYER_CONFIGS.items():
            feats = extractor.extract_all(dfy_file, method, file_result, layers=layer_mask)
            diags = diagnoser.diagnose(feats)
            pred = diags[0].category if diags else "unknown"
            conf = diags[0].confidence if diags else 0.0

            per_config_predictions[cfg_name].append({"true": true_cat, "pred": pred})
            per_sample_rows.append({
                "relative_path": rel,
                "method_name": method.method_name,
                "true_category": true_cat,
                "config": cfg_name,
                "pred_category": pred,
                "pred_confidence": round(conf, 3),
                "boogie_available": bool(feats.get("boogie_available", False)),
                "smt2_available": bool(feats.get("smt2_available", False)),
            })

    # Summary per config
    summary_rows = []
    confusion_rows = []

    for cfg_name, preds in per_config_predictions.items():
        n = len(preds)
        if n == 0:
            continue
        correct = sum(1 for r in preds if r["true"] == r["pred"])
        covered = sum(1 for r in preds if r["pred"] != "unknown")
        macro_f1 = compute_macro_f1(preds)

        summary_rows.append({
            "config": cfg_name,
            "n_samples": n,
            "coverage": f"{covered/n:.1%}",
            "top1_accuracy": f"{correct/n:.1%}",
            "macro_f1": round(macro_f1, 4),
        })

        # Confusion matrix
        cm = defaultdict(int)
        for r in preds:
            cm[(r["true"], r["pred"])] += 1
        labels = CATEGORIES + ["unknown"]
        for t in labels:
            for p in labels:
                confusion_rows.append({
                    "config": cfg_name,
                    "true": t,
                    "pred": p,
                    "count": cm.get((t, p), 0),
                })

    out_summary = os.path.join(args.output_dir, "ablation_layers_synth.csv")
    with open(out_summary, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    out_conf = os.path.join(args.output_dir, "ablation_layers_synth_confusion.csv")
    with open(out_conf, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(confusion_rows[0].keys()))
        w.writeheader()
        w.writerows(confusion_rows)

    out_per_sample = os.path.join(args.output_dir, "ablation_layers_synth_per_sample.csv")
    with open(out_per_sample, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_sample_rows[0].keys()))
        w.writeheader()
        w.writerows(per_sample_rows)

    print("\nSaved:")
    print(f"  {out_summary}")
    print(f"  {out_conf}")
    print(f"  {out_per_sample}")


if __name__ == "__main__":
    main()
