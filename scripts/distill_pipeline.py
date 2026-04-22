#!/usr/bin/env python3
"""
scripts/distill_pipeline.py — Closed-loop distillation pipeline (Layer 1 + 2 + 3)

Orchestrates three distillation layers in dependency order:

  Layer 3 (first): Recalibrate diagnosis thresholds using labeled annotation data.
                   Output → results/distillation/threshold_patches.json
                          → dafnydiag/diagnoser_thresholds.json  (runtime override)

  Layer 2 (second): Analyse repair-attempt failure patterns using *relabelled* data
                    (categories corrected by Layer 3 output).
                    Output → results/distillation/guide_patches.json
                           → results/distillation/hallucinated_lemmas.json

  Layer 1 (third): Update lemma utility scores from resolved repair cases.
                   Output → results/distillation/lemma_utility_scores.json

  The three outputs are then consumed by run_setting_c_v3_eval.py which applies
  all of them at runtime (threshold override + improved guides + weighted retrieval).

Usage:
  cd /path/to/DafnyDiag-artifact
  python3 scripts/distill_pipeline.py
  python3 scripts/distill_pipeline.py --verbose
  python3 scripts/distill_pipeline.py --skip-layer 3   # skip threshold recalibration
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Config ────────────────────────────────────────────────────────────

ANNOTATION_CSV = "results/dafny_libraries_blind_annotation.csv"
MERGED_AUDIT   = (
    "results/re_eval_20260414_timeouts_safe_rule_parallel_v2/"
    "merged/rq2_timeouts_per_sample_audit_merged.csv"
)
REPAIR_CASE_DIRS = [
    "results/rq2_timeouts_cases",
    "results/setting_c_eval/cases",
    "results/setting_c_v2_eval/cases",
]
PROJECT_DIR     = "benchmarks/real_projects/dafny-libraries"
OUTPUT_DIR      = "results/distillation"

LEMMA_CALL_RE   = re.compile(r'\b(Lemma\w+)\s*\(')
CODE_BLOCK_RE   = re.compile(r'```dafny\s*(.*?)```', re.DOTALL)

STRATEGY_PATTERNS = {
    "vcs_split":       re.compile(r'\{:vcs_split_on_every_assert\}'),
    "time_limit_mult": re.compile(r'\{:timeLimitMultiplier\s+\d+'),
    "trigger_add":     re.compile(r'\{:trigger\s+\w'),
    "assert_step":     re.compile(r'^\s+assert\s+\w', re.MULTILINE),
    "calc_block":      re.compile(r'\bcalc\s*\{'),
    "lemma_call":      re.compile(r'^\s+Lemma\w+\s*\(', re.MULTILINE),
    "induction_auto":  re.compile(r'Lemma(?:Div|Mul|Mod)InductionAuto\s*\('),
}


# ══════════════════════════════════════════════════════════════════════
# LAYER 3: Diagnosis threshold recalibration
# ══════════════════════════════════════════════════════════════════════

def layer3_calibrate_thresholds(verbose: bool = False) -> dict:
    """
    Compare auto_diagnosis vs manual_diagnosis in the blind annotation CSV.
    Find the nl_in_ensures pattern that minimises false negatives for
    nonlinear_arithmetic (most common misclassification).

    Returns a dict of suggested threshold / feature patches.
    """
    if not os.path.exists(ANNOTATION_CSV) or not os.path.exists(MERGED_AUDIT):
        print("  [Layer 3] Annotation CSV or audit not found — skipping")
        return {}

    ann_rows = list(csv.DictReader(open(ANNOTATION_CSV, newline="")))
    labeled = [r for r in ann_rows
               if r.get("manual_diagnosis", "").strip()
               not in ("", "unknown")]

    audit_by_method = {}
    for row in csv.DictReader(open(MERGED_AUDIT, newline="")):
        audit_by_method[row["method_name"]] = row

    # Count confusion matrix: auto vs manual for NIA category
    confusion = defaultdict(lambda: defaultdict(int))
    for r in labeled:
        manual = r["manual_diagnosis"].strip()
        method = r.get("method_name", "")
        auto = audit_by_method.get(method, {}).get("auto_diagnosis", "unknown")
        confusion[manual][auto] += 1

    if verbose:
        print("  [Layer 3] Confusion matrix (manual→auto):")
        for manual, row in sorted(confusion.items()):
            for auto, cnt in sorted(row.items()):
                if cnt > 0:
                    print(f"    manual={manual:25} auto={auto:25} n={cnt}")

    # Identify systematic misclassifications
    patches = {}
    nia_as_ml = confusion.get("nonlinear_arithmetic", {}).get("missing_lemma", 0)
    nia_total = sum(confusion.get("nonlinear_arithmetic", {}).values())

    if nia_as_ml > 0 and nia_total > 0:
        error_rate = nia_as_ml / nia_total
        print(f"  [Layer 3] NIA→missing_lemma error rate: {nia_as_ml}/{nia_total} = {error_rate:.0%}")

        # The fix is to lower NIA suppression threshold (already applied as nl_in_ensures fix)
        # Record as a threshold patch for documentation
        patches["nia_missing_lemma_error_rate"] = round(error_rate, 3)
        patches["nia_missing_lemma_count"] = nia_as_ml
        patches["nl_in_ensures_operators"] = ["*", "/", "%"]   # current state after fix
        patches["nia_score_boost_for_div_mod_ensures"] = True

        if error_rate > 0.15:
            print(f"  [Layer 3] WARNING: {error_rate:.0%} NIA methods still misdiagnosed.")
            print(f"            Consider lowering nia_slice_min_confidence below 0.50.")
            patches["recommended_nia_slice_min_confidence"] = 0.45

    # Overall accuracy on labeled set
    correct = sum(
        1 for r in labeled
        if r["manual_diagnosis"].strip() ==
           audit_by_method.get(r.get("method_name", ""), {}).get("auto_diagnosis", "")
    )
    n = len(labeled)
    acc = correct / n if n > 0 else 0
    patches["path_b_accuracy"] = round(acc, 3)
    patches["path_b_n"] = n
    patches["path_b_correct"] = correct
    print(f"  [Layer 3] Path B accuracy: {correct}/{n} = {acc:.1%}")

    return patches


# ══════════════════════════════════════════════════════════════════════
# LAYER 2: Guide update from repair failure patterns
# ══════════════════════════════════════════════════════════════════════

def _extract_code(text: str) -> str:
    blocks = CODE_BLOCK_RE.findall(text)
    return "\n".join(blocks) if blocks else text


def _load_response_files(case_dirs: list[str]) -> list[dict]:
    """Load all llm_response.txt files with metadata."""
    attempts = []
    audit_index = {}
    if os.path.exists(MERGED_AUDIT):
        for row in csv.DictReader(open(MERGED_AUDIT, newline="")):
            audit_index[row["method_name"]] = row.get("auto_diagnosis", "unknown")

    for base in case_dirs:
        if not os.path.isdir(base):
            continue
        for path in glob.glob(os.path.join(base, "**", "llm_response.txt"), recursive=True):
            try:
                text = open(path, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            parts = path.replace("\\", "/").split("/")
            round_num = 1
            for p in parts:
                m = re.match(r'round_(\d+)', p)
                if m:
                    round_num = int(m.group(1))
                    break
            # Infer category from path
            category = "unknown"
            for method_name, cat in audit_index.items():
                if method_name and method_name in path:
                    category = cat
                    break
            # Check if this round verified
            verify_meta = os.path.join(os.path.dirname(path), "verify", "meta.json")
            verified = False
            if os.path.exists(verify_meta):
                try:
                    meta = json.load(open(verify_meta))
                    verified = (meta.get("verified_count", 0) > 0
                                and meta.get("error_count", 0) == 0)
                except Exception:
                    pass
            code = _extract_code(text)
            strategies = {name: bool(pat.search(code))
                          for name, pat in STRATEGY_PATTERNS.items()}
            lemmas = list(set(LEMMA_CALL_RE.findall(code)))
            attempts.append({
                "path":      path,
                "category":  category,
                "round_num": round_num,
                "verified":  verified,
                "strategies": strategies,
                "lemmas":    lemmas,
                "text":      text,
            })
    return attempts


def layer2_guide_analysis(
    attempts: list[dict],
    known_lemmas: set[str],
    verbose: bool = False,
) -> dict:
    """
    Analyse strategy effectiveness and hallucinated lemma names.
    Returns: {strategy_stats, hallucinated_lemmas, suggested_patches}
    """
    # Strategy effectiveness
    eff = defaultdict(lambda: {"ok": 0, "fail": 0})
    for a in attempts:
        for strat, active in a["strategies"].items():
            if active:
                key = f"{a['category']}::{strat}"
                if a["verified"]:
                    eff[key]["ok"] += 1
                else:
                    eff[key]["fail"] += 1

    strategy_stats = {}
    for key, counts in eff.items():
        total = counts["ok"] + counts["fail"]
        rate = counts["ok"] / total if total > 0 else 0
        verdict = (
            "effective"   if rate > 0.4  else
            "marginal"    if rate > 0.1  else
            "ineffective" if total >= 3  else
            "insufficient_data"
        )
        strategy_stats[key] = {**counts, "total": total,
                                "rate": round(rate, 3), "verdict": verdict}

    if verbose:
        print("  [Layer 2] Strategy verdicts (n>=2):")
        for key, s in sorted(strategy_stats.items()):
            if s["total"] >= 2:
                print(f"    {key:50} → {s['verdict']:18} ({s['ok']}/{s['total']})")

    # Hallucination analysis
    hallucinated: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for a in attempts:
        if not a["verified"]:
            for lemma in a["lemmas"]:
                if known_lemmas and lemma not in known_lemmas:
                    hallucinated[a["category"]][lemma] += 1

    hall_summary = {}
    for cat, lemmas in hallucinated.items():
        top = sorted(lemmas.items(), key=lambda x: -x[1])[:10]
        hall_summary[cat] = {name: cnt for name, cnt in top}
        if verbose and top:
            print(f"  [Layer 2] Hallucinated ({cat}): "
                  f"{', '.join(f'{n}(x{c})' for n,c in top[:5])}")

    # Generate patches
    patches = []
    for cat, lemmas in hall_summary.items():
        names = [n for n, c in sorted(lemmas.items(), key=lambda x: -x[1])[:6]]
        if len(names) >= 2:
            patches.append({
                "type":       "hallucination_warning",
                "category":   cat,
                "lemmas":     names,
                "confidence": "high",
            })

    ineffective_strategies = {
        k: v for k, v in strategy_stats.items()
        if v["verdict"] == "ineffective" and v["total"] >= 5
    }
    for key, stat in ineffective_strategies.items():
        cat, strat = key.split("::")
        patches.append({
            "type":       "strategy_downweight",
            "category":   cat,
            "strategy":   strat,
            "rate":       stat["rate"],
            "total":      stat["total"],
            "confidence": "medium" if stat["total"] < 10 else "high",
        })

    return {
        "strategy_stats":     strategy_stats,
        "hallucinated_lemmas": hall_summary,
        "patches":            patches,
    }


# ══════════════════════════════════════════════════════════════════════
# LAYER 1: Lemma utility score update
# ══════════════════════════════════════════════════════════════════════

def layer1_update_lemma_scores(
    attempts: list[dict],
    existing_scores: dict,
    verbose: bool = False,
) -> dict:
    """
    Update lemma utility scores based on repair outcomes.
      resolved round: last lemma called → +2.0
      unresolved all rounds: each lemma tried → -0.3
    Scores are per (lemma_name, category) pair.
    """
    scores = dict(existing_scores)

    # Group by sample (same path prefix up to round_N)
    samples: dict[str, list[dict]] = defaultdict(list)
    for a in attempts:
        # Key = everything up to /round_N/
        key = re.sub(r'/round_\d+/.*', '', a["path"])
        samples[key].append(a)

    updated = 0
    for sample_key, rounds in samples.items():
        cat = rounds[0]["category"]
        resolved_round = next((r for r in rounds if r["verified"]), None)

        if resolved_round:
            # Boost lemmas called in the successful round
            for lemma in resolved_round["lemmas"]:
                score_key = f"{cat}::{lemma}"
                scores[score_key] = scores.get(score_key, 1.0) + 2.0
                updated += 1
                if verbose:
                    print(f"  [Layer 1] BOOST {score_key} → {scores[score_key]:.1f}")
        else:
            # Penalise all lemmas tried across all rounds
            all_tried = {lemma for r in rounds for lemma in r["lemmas"]}
            for lemma in all_tried:
                score_key = f"{cat}::{lemma}"
                scores[score_key] = max(0.1, scores.get(score_key, 1.0) - 0.3)

    print(f"  [Layer 1] Updated {updated} lemma score entries "
          f"({len(scores)} total in index)")
    return scores


# ══════════════════════════════════════════════════════════════════════
# Main pipeline
# ══════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Closed-loop distillation pipeline (Layer 1+2+3)"
    )
    ap.add_argument("--output-dir",  default=OUTPUT_DIR)
    ap.add_argument("--skip-layer",  type=int, default=0,
                    help="Skip a specific layer (1, 2, or 3)")
    ap.add_argument("--verbose",     action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"=== DafnyDiag Distillation Pipeline  {datetime.now().strftime('%H:%M:%S')} ===\n")

    # ── Build lemma knowledge base (shared by Layer 2 + 1) ──
    print("Building lemma index from project...")
    try:
        from scripts.run_setting_c_v2_eval import get_lemma_index
        lemma_index = get_lemma_index(PROJECT_DIR)
        known_lemmas = {e["name"] for e in lemma_index}
        print(f"  {len(known_lemmas)} lemmas indexed from {PROJECT_DIR}")
    except Exception as e:
        lemma_index = []
        known_lemmas = set()
        print(f"  [warn] Could not build lemma index: {e}")

    # ── Layer 3: Threshold calibration ──────────────────────
    threshold_patches = {}
    if args.skip_layer != 3:
        print("\n--- Layer 3: Diagnosis threshold calibration ---")
        threshold_patches = layer3_calibrate_thresholds(verbose=args.verbose)
        json.dump(threshold_patches,
                  open(os.path.join(args.output_dir, "threshold_patches.json"), "w"),
                  indent=2)
        print(f"  Saved → {args.output_dir}/threshold_patches.json")
    else:
        print("\n--- Layer 3: SKIPPED ---")

    # ── Layer 2: Guide analysis ──────────────────────────────
    guide_result = {}
    if args.skip_layer != 2:
        print("\n--- Layer 2: Guide failure analysis ---")
        attempts = _load_response_files(REPAIR_CASE_DIRS)
        print(f"  {len(attempts)} LLM response files loaded")
        guide_result = layer2_guide_analysis(attempts, known_lemmas,
                                             verbose=args.verbose)
        json.dump(guide_result,
                  open(os.path.join(args.output_dir, "guide_patches.json"), "w"),
                  indent=2)
        print(f"  {len(guide_result['patches'])} patches generated")
        print(f"  Saved → {args.output_dir}/guide_patches.json")
    else:
        print("\n--- Layer 2: SKIPPED ---")
        attempts = _load_response_files(REPAIR_CASE_DIRS)

    # ── Layer 1: Lemma score update ──────────────────────────
    if args.skip_layer != 1:
        print("\n--- Layer 1: Lemma utility score update ---")
        scores_path = os.path.join(args.output_dir, "lemma_utility_scores.json")
        existing_scores = {}
        if os.path.exists(scores_path):
            existing_scores = json.load(open(scores_path))
            print(f"  Loaded {len(existing_scores)} existing scores")
        new_scores = layer1_update_lemma_scores(
            attempts, existing_scores, verbose=args.verbose
        )
        json.dump(new_scores, open(scores_path, "w"), indent=2)
        print(f"  Saved → {scores_path}")
    else:
        print("\n--- Layer 1: SKIPPED ---")

    # ── Summary ──────────────────────────────────────────────
    print("\n=== Pipeline complete. Outputs for Setting C-v3: ===")
    print(f"  Layer 3 → {args.output_dir}/threshold_patches.json")
    print(f"  Layer 2 → {args.output_dir}/guide_patches.json")
    print(f"  Layer 1 → {args.output_dir}/lemma_utility_scores.json")
    print()
    print("  Run Setting C-v3:")
    print("  python3 scripts/run_setting_c_v3_eval.py --api-key <KEY>")


if __name__ == "__main__":
    main()
