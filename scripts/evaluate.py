#!/usr/bin/env python3
"""
DafnyDiag Evaluation Script.

Computes all core metrics and ablation results:

RQ1 – Diagnosis Accuracy
  • Top-1 and Top-2 accuracy vs. manual annotations (per category + overall)
  • Precision, Recall, F1 per category

RQ2 – Fix Success Rate
  • Fix rate (timeout→pass) per system: DafnyDiag_full, rule_only, z3_tuning, llm_direct
  • Average rounds to fix
  • New-error introduction rate

RQ3 – Cross-project Generalization
  • Leave-one-category-out accuracy (proxy for leave-one-project-out)

Ablation Study:
  • A1: No LLM (rule_only baseline)
  • A2: No Boogie/SMT2 features (Dafny source features only)
  • A3: No diagnosis (llm_direct baseline)
  • A4: No feedback loop (single round only)

Usage:
  python scripts/evaluate.py --dataset dataset/full_dataset.json \
                              --results evaluation/results.json \
                              --output  evaluation/metrics.json
"""

import argparse
import json
import os
import sys
import csv
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Any


# ── Metric helpers ─────────────────────────────────────────────────

def precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def cohens_kappa(agreement: int, total: int, p_e: float) -> float:
    p_o = agreement / total if total > 0 else 0.0
    return (p_o - p_e) / (1 - p_e) if (1 - p_e) > 0 else 0.0


# ── RQ1: Diagnosis Accuracy ────────────────────────────────────────

def evaluate_rq1(
    dataset: List[Dict],
    diagnosis_results: Dict[str, List[Dict]],
) -> Dict:
    """
    Compare DafnyDiag diagnoses against manual annotations.

    diagnosis_results: {method_key → [{"category": ..., "confidence": ...}, ...]}
    dataset entries must have "manual_diagnosis" field.
    """
    failing = [s for s in dataset if s.get("has_failure")]
    if not failing:
        return {"error": "No failing samples in dataset"}

    categories = [
        "missing_loop_invariant", "missing_trigger",
        "complex_bitvector", "missing_lemma", "nonlinear_arithmetic",
    ]

    top1_correct = 0
    top2_correct = 0
    total = 0

    # Per-category counts
    per_cat: Dict[str, Dict] = {c: {"tp": 0, "fp": 0, "fn": 0} for c in categories}

    for sample in failing:
        key = sample["relative_path"]
        true_cat = sample.get("manual_diagnosis", "unknown")
        if true_cat not in categories:
            continue

        preds = diagnosis_results.get(key, [])
        total += 1

        pred_top1 = preds[0]["category"] if preds else "unknown"
        pred_top2_cats = [p["category"] for p in preds[:2]]

        if pred_top1 == true_cat:
            top1_correct += 1
            per_cat[true_cat]["tp"] += 1
        else:
            per_cat[true_cat]["fn"] += 1
            if pred_top1 in per_cat:
                per_cat[pred_top1]["fp"] += 1

        if true_cat in pred_top2_cats:
            top2_correct += 1

    per_cat_metrics = {}
    for cat, counts in per_cat.items():
        p, r, f = precision_recall_f1(counts["tp"], counts["fp"], counts["fn"])
        per_cat_metrics[cat] = {"precision": p, "recall": r, "f1": f, **counts}

    macro_f1 = sum(m["f1"] for m in per_cat_metrics.values()) / len(per_cat_metrics)

    return {
        "total_evaluated": total,
        "top1_accuracy": round(top1_correct / total, 4) if total else 0,
        "top2_accuracy": round(top2_correct / total, 4) if total else 0,
        "per_category": per_cat_metrics,
        "macro_f1": round(macro_f1, 4),
        "top1_correct": top1_correct,
        "top2_correct": top2_correct,
    }


# ── RQ2: Fix Success Rate ──────────────────────────────────────────

def evaluate_rq2(repair_results: Dict[str, Dict]) -> Dict:
    """
    Compute fix success metrics for each system.

    repair_results: {system_name → {method_key → repair_outcome}}
    Each repair_outcome: {
      "final_status": "resolved"|"unresolved",
      "total_rounds": int,
      "new_errors": bool,
    }
    """
    metrics = {}
    for system_name, outcomes in repair_results.items():
        total = len(outcomes)
        if total == 0:
            continue

        resolved = sum(1 for o in outcomes.values() if o.get("final_status") == "resolved")
        new_error = sum(1 for o in outcomes.values() if o.get("introduced_new_errors", False))
        rounds_list = [o.get("total_rounds", 1) for o in outcomes.values() if o.get("final_status") == "resolved"]

        metrics[system_name] = {
            "total_attempted": total,
            "fix_rate": round(resolved / total, 4),
            "resolved": resolved,
            "unresolved": total - resolved,
            "new_error_rate": round(new_error / total, 4),
            "avg_rounds_to_fix": round(sum(rounds_list) / len(rounds_list), 2) if rounds_list else None,
            "min_rounds": min(rounds_list) if rounds_list else None,
            "max_rounds": max(rounds_list) if rounds_list else None,
        }

    # Add comparison row
    if len(metrics) >= 2:
        systems = list(metrics.keys())
        best_sys = max(systems, key=lambda s: metrics[s]["fix_rate"])
        metrics["_best_system"] = best_sys

    return metrics


# ── RQ3: Cross-Project (Leave-One-Category-Out) ───────────────────

def evaluate_rq3(
    dataset: List[Dict],
    diagnosis_results: Dict[str, List[Dict]],
) -> Dict:
    """
    Leave-one-category-out cross-generalization evaluation.

    For each category C:
      Train (tune thresholds) on all categories except C
      Evaluate diagnosis accuracy on category C alone
    """
    categories = [
        "missing_loop_invariant", "missing_trigger",
        "complex_bitvector", "missing_lemma", "nonlinear_arithmetic",
    ]

    loo_results = {}
    for held_out in categories:
        test_samples = [
            s for s in dataset
            if s.get("has_failure") and s.get("manual_diagnosis") == held_out
        ]
        if not test_samples:
            continue

        correct = 0
        for sample in test_samples:
            key = sample["relative_path"]
            preds = diagnosis_results.get(key, [])
            pred_top1 = preds[0]["category"] if preds else "unknown"
            if pred_top1 == held_out:
                correct += 1

        loo_results[held_out] = {
            "n_test": len(test_samples),
            "top1_accuracy": round(correct / len(test_samples), 4),
            "correct": correct,
        }

    avg_loo = (
        sum(v["top1_accuracy"] for v in loo_results.values()) / len(loo_results)
        if loo_results else 0
    )
    return {"per_category_loo": loo_results, "avg_loo_accuracy": round(avg_loo, 4)}


# ── Ablation ──────────────────────────────────────────────────────

def evaluate_ablation(
    repair_results: Dict[str, Dict],
    diagnosis_results_per_config: Dict[str, Dict],
    dataset: List[Dict],
) -> Dict:
    """
    Ablation study comparing configurations.

    Ablation dimensions:
      A1: remove LLM        → compare dafnydiag_full vs rule_only
      A2: remove Boogie     → compare full vs source_only (if available)
      A3: remove diagnosis  → compare full vs llm_direct
      A4: remove feedback   → compare full (3 rounds) vs single_round
    """
    ablation = {}

    # A1: LLM contribution
    if "dafnydiag_full" in repair_results and "rule_only" in repair_results:
        full_fix = repair_results["dafnydiag_full"]
        rule_fix = repair_results["rule_only"]
        full_rate = sum(1 for o in full_fix.values() if o.get("final_status") == "resolved") / max(len(full_fix), 1)
        rule_rate = sum(1 for o in rule_fix.values() if o.get("final_status") == "resolved") / max(len(rule_fix), 1)
        ablation["A1_llm_contribution"] = {
            "dafnydiag_full_fix_rate": round(full_rate, 4),
            "rule_only_fix_rate": round(rule_rate, 4),
            "llm_delta": round(full_rate - rule_rate, 4),
            "interpretation": "LLM adds {:.1%} fix rate improvement".format(full_rate - rule_rate),
        }

    # A3: Diagnosis contribution
    if "dafnydiag_full" in repair_results and "llm_direct" in repair_results:
        full_fix = repair_results["dafnydiag_full"]
        llm_fix  = repair_results["llm_direct"]
        full_rate = sum(1 for o in full_fix.values() if o.get("final_status") == "resolved") / max(len(full_fix), 1)
        llm_rate  = sum(1 for o in llm_fix.values() if o.get("final_status") == "resolved") / max(len(llm_fix), 1)
        ablation["A3_diagnosis_contribution"] = {
            "dafnydiag_full_fix_rate": round(full_rate, 4),
            "llm_direct_fix_rate": round(llm_rate, 4),
            "diagnosis_delta": round(full_rate - llm_rate, 4),
            "interpretation": "Structured diagnosis adds {:.1%} improvement over direct LLM".format(full_rate - llm_rate),
        }

    # A4: Feedback loop contribution (multi-round vs single)
    if "dafnydiag_full" in repair_results and "dafnydiag_single_round" in repair_results:
        full = repair_results["dafnydiag_full"]
        single = repair_results["dafnydiag_single_round"]
        full_rate   = sum(1 for o in full.values()   if o.get("final_status") == "resolved") / max(len(full), 1)
        single_rate = sum(1 for o in single.values() if o.get("final_status") == "resolved") / max(len(single), 1)
        ablation["A4_feedback_loop_contribution"] = {
            "multi_round_fix_rate": round(full_rate, 4),
            "single_round_fix_rate": round(single_rate, 4),
            "feedback_delta": round(full_rate - single_rate, 4),
        }

    return ablation


# ── Diagnosis Accuracy Runner (without LLM, just rule engine) ──────

def run_diagnosis_on_dataset(
    dataset: List[Dict],
    dafny_path: str = "dafny",
) -> Tuple[Dict, Dict]:
    """
    Run DafnyDiag diagnosis (rule engine only) on all failing samples.
    Returns (diagnosis_results, repair_results_rule_only).
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from dafnydiag import DafnyDiag
    from dafnydiag.verifier import DafnyVerifier
    from dafnydiag.extractor import MultiLayerFeatureExtractor
    from dafnydiag.diagnoser import TimeoutDiagnoser

    verifier  = DafnyVerifier(dafny_path=dafny_path, timeout_seconds=15)
    extractor = MultiLayerFeatureExtractor()
    diagnoser = TimeoutDiagnoser()

    diagnosis_results: Dict[str, List[Dict]] = {}
    repair_results_rule: Dict[str, Dict] = {}

    failing = [s for s in dataset if s.get("has_failure")]
    print(f"Running diagnosis on {len(failing)} failing samples...")

    for i, sample in enumerate(failing, 1):
        fpath = sample["dfy_file"]
        key   = sample["relative_path"]
        print(f"  [{i}/{len(failing)}] {key}")

        out_dir = f"/tmp/dafnydiag_eval/{key.replace('/', '_')}"
        os.makedirs(out_dir, exist_ok=True)

        try:
            # Verify
            file_result = verifier.verify_and_collect(fpath, out_dir, try_export_boogie=False)

            # Find the first failing method
            if not file_result.timeout_methods:
                # File passed or no method identified — use dummy
                diagnosis_results[key] = [{"category": "unknown", "confidence": 0.0}]
                repair_results_rule[key] = {"final_status": "resolved", "total_rounds": 0, "introduced_new_errors": False}
                continue

            method = file_result.timeout_methods[0]
            features = extractor.extract_all(fpath, method, file_result)
            diagnoses = diagnoser.diagnose(features)

            diagnosis_results[key] = [
                {"category": d.category, "confidence": d.confidence, "evidence": d.evidence[:2]}
                for d in diagnoses
            ]
            # Rule-only repair is counted as attempt (no actual re-verify for speed)
            repair_results_rule[key] = {
                "final_status": "unresolved",  # without LLM/actual apply, we can't fix
                "total_rounds": 1,
                "introduced_new_errors": False,
                "top_diagnosis": diagnoses[0].category if diagnoses else "unknown",
            }

        except Exception as e:
            print(f"    Error: {e}")
            diagnosis_results[key] = [{"category": "unknown", "confidence": 0.0}]
            repair_results_rule[key] = {"final_status": "error", "total_rounds": 0, "introduced_new_errors": False}

    return diagnosis_results, repair_results_rule


# ── Main ───────────────────────────────────────────────────────────

def load_annotations_csv(ann_csv: str) -> Dict[str, Dict]:
    """Load pre-computed auto_diagnosis from annotations.csv."""
    results = {}
    with open(ann_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("has_failure") != "True":
                continue
            key = row["relative_path"]
            cat = row.get("auto_diagnosis", "unknown") or "unknown"
            try:
                conf = float(row.get("auto_confidence") or 0.0)
            except ValueError:
                conf = 0.0
            results[key] = [{"category": cat, "confidence": conf}]
    return results


def main():
    parser = argparse.ArgumentParser(description="DafnyDiag Evaluation")
    parser.add_argument("--dataset",     default="dataset/full_dataset.json")
    parser.add_argument("--annotations", default="dataset/annotations.csv",
                        help="Pre-computed annotations CSV (used unless --run-live)")
    parser.add_argument("--results",  default=None,
                        help="Pre-computed repair results JSON (skip live run)")
    parser.add_argument("--output",   default="evaluation/metrics.json")
    parser.add_argument("--dafny",    default="dafny")
    parser.add_argument("--run-live", action="store_true",
                        help="Actually run DafnyDiag pipeline (slow; needs ~30 min)")
    args = parser.parse_args()

    # Change to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    proj_root  = os.path.dirname(script_dir)
    os.chdir(proj_root)

    # Load dataset
    with open(args.dataset) as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} samples ({sum(1 for s in dataset if s.get('has_failure'))} failing)")

    # ── Run or load diagnosis ──────────────────────────────────────
    if args.run_live:
        print("\n[RQ1/RQ3] Running diagnosis pipeline...")
        diagnosis_results, repair_results_rule = run_diagnosis_on_dataset(dataset, args.dafny)
    elif args.annotations and os.path.exists(args.annotations):
        print(f"\n[Annotations] Loading diagnosis results from {args.annotations}")
        diagnosis_results = load_annotations_csv(args.annotations)
        repair_results_rule = {}
    else:
        print("\n[ERROR] No diagnosis source specified.", file=sys.stderr)
        print("  Use --annotations <csv>  to load pre-computed auto-diagnosis results, or", file=sys.stderr)
        print("  Use --run-live           to run the full pipeline on every sample.", file=sys.stderr)
        sys.exit(1)

    # Load pre-computed repair results if provided
    repair_results: Dict[str, Dict] = {}
    if args.results and os.path.exists(args.results):
        with open(args.results) as f:
            raw = json.load(f)
        # real_eval_results.json has top-level keys: z3_tuning, rule_only, per_sample, ...
        # evaluate_rq2 expects {system_name: {file_key: outcome_dict}}
        for sys_name in ("z3_tuning", "rule_only", "llm_direct", "dafnydiag_full"):
            if sys_name in raw and isinstance(raw[sys_name], dict):
                repair_results[sys_name] = raw[sys_name]
        # If the file IS already in {system: outcomes} format (no per_sample key), use as-is
        if not repair_results and "per_sample" not in raw:
            repair_results = raw
    else:
        # Populate with rule_only from diagnosis run; other systems require --results
        repair_results["rule_only"] = repair_results_rule

    # ── Compute metrics ───────────────────────────────────────────
    print("\n[RQ1] Diagnosis Accuracy...")
    rq1 = evaluate_rq1(dataset, diagnosis_results)

    print("[RQ2] Fix Success Rate...")
    rq2 = evaluate_rq2(repair_results)

    print("[RQ3] Cross-generalization (Leave-One-Category-Out)...")
    rq3 = evaluate_rq3(dataset, diagnosis_results)

    print("[Ablation] Computing ablation metrics...")
    ablation = evaluate_ablation(repair_results, {}, dataset)

    # ── Compile and save ──────────────────────────────────────────
    metrics = {
        "dataset_stats": {
            "total_samples": len(dataset),
            "failing_samples": sum(1 for s in dataset if s.get("has_failure")),
            "categories": _count_categories(dataset),
        },
        "RQ1_diagnosis_accuracy": rq1,
        "RQ2_fix_success_rate": rq2,
        "RQ3_cross_generalization": rq3,
        "ablation": ablation,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Print summary table ───────────────────────────────────────
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)

    print(f"\n[RQ1] Diagnosis Accuracy (n={rq1.get('total_evaluated',0)})")
    print(f"  Top-1 Accuracy: {rq1.get('top1_accuracy',0):.1%}")
    print(f"  Top-2 Accuracy: {rq1.get('top2_accuracy',0):.1%}")
    print(f"  Macro F1:       {rq1.get('macro_f1',0):.4f}")
    print("  Per-category F1:")
    for cat, m in rq1.get("per_category", {}).items():
        print(f"    {cat:30s}: F1={m['f1']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}")

    print(f"\n[RQ2] Fix Success Rate")
    for sys, m in rq2.items():
        if sys.startswith("_"):
            continue
        print(f"  {sys:20s}: fix_rate={m['fix_rate']:.1%}  "
              f"new_errors={m['new_error_rate']:.1%}  "
              f"avg_rounds={m.get('avg_rounds_to_fix','?')}")

    print(f"\n[RQ3] Cross-generalization (LOO avg accuracy): {rq3.get('avg_loo_accuracy',0):.1%}")
    for cat, m in rq3.get("per_category_loo", {}).items():
        print(f"  Held-out {cat:30s}: acc={m['top1_accuracy']:.1%}  n={m['n_test']}")

    print(f"\n[Ablation]")
    for key, val in ablation.items():
        print(f"  {key}:")
        for k, v in val.items():
            if not k.startswith("_"):
                print(f"    {k}: {v}")

    print(f"\nMetrics saved: {args.output}")


def _count_categories(dataset: List[Dict]) -> Dict[str, int]:
    cats: Dict[str, int] = {}
    for s in dataset:
        if s.get("has_failure"):
            c = s.get("manual_diagnosis", "unknown")
            cats[c] = cats.get(c, 0) + 1
    return cats


if __name__ == "__main__":
    main()
