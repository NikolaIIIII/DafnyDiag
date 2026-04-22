#!/usr/bin/env python3
"""
scripts/distill_guide_updates.py — Layer 2: Repair guide self-update distillation

Reads LLM response files from past repair runs, extracts what strategies were
attempted, identifies which patterns consistently fail by category, and outputs
suggested patch updates to CATEGORY_GUIDES.

Input:
  - results/rq2_timeouts_cases/  (Setting D case dirs with llm_response.txt)
  - results/setting_c_eval/      (Setting C case dirs, optional)
  - results/setting_c_v2_eval/   (Setting C-v2 case dirs, optional)
  - rq2_timeouts_per_sample_audit_merged.csv  (ground truth)

Output:
  - results/distillation/guide_patches.json   — suggested old→new patches
  - results/distillation/strategy_analysis.json — per-category strategy stats
  - results/distillation/summary.txt          — human-readable report

Usage:
  cd /path/to/DafnyDiag-artifact
  python3 scripts/distill_guide_updates.py
  python3 scripts/distill_guide_updates.py --apply   # auto-apply high-confidence patches
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MERGED_AUDIT = (
    "results/re_eval_20260414_timeouts_safe_rule_parallel_v2/"
    "merged/rq2_timeouts_per_sample_audit_merged.csv"
)

CASE_DIRS = [
    "results/rq2_timeouts_cases",      # Setting D
    "results/setting_c_eval/cases",    # Setting C
    "results/setting_c_v2_eval/cases", # Setting C-v2
]

# ── Strategy pattern detectors ────────────────────────────────────────

STRATEGY_PATTERNS = [
    ("vcs_split",       re.compile(r'\{:vcs_split_on_every_assert\}')),
    ("time_limit_mult", re.compile(r'\{:timeLimitMultiplier\s+\d+')),
    ("trigger_add",     re.compile(r'\{:trigger\s+\w')),
    ("assert_step",     re.compile(r'^\s+assert\s+\w', re.MULTILINE)),
    ("calc_block",      re.compile(r'\bcalc\s*\{')),
    ("lemma_call",      re.compile(r'^\s+Lemma\w+\s*\(', re.MULTILINE)),
    ("forall_stmt",     re.compile(r'^\s+forall\s+\w', re.MULTILINE)),
    ("induction_auto",  re.compile(r'Lemma(?:Div|Mul|Mod)InductionAuto\s*\(')),
    ("reveal_call",     re.compile(r'^\s+reveal\s+\w', re.MULTILINE)),
    ("assume_stmt",     re.compile(r'^\s+assume\s+', re.MULTILINE)),
]

LEMMA_CALL_RE = re.compile(r'\b(Lemma\w+)\s*\(')
ATTR_RE       = re.compile(r'\{:([\w_]+)')


def detect_strategies(llm_response: str) -> dict[str, bool]:
    """Return which strategies appear in this LLM response."""
    code_blocks = re.findall(r'```dafny\s*(.*?)```', llm_response, re.DOTALL)
    code = "\n".join(code_blocks) if code_blocks else llm_response
    return {name: bool(pat.search(code)) for name, pat in STRATEGY_PATTERNS}


def extract_lemma_calls(llm_response: str) -> list[str]:
    code_blocks = re.findall(r'```dafny\s*(.*?)```', llm_response, re.DOTALL)
    code = "\n".join(code_blocks) if code_blocks else llm_response
    return list(set(LEMMA_CALL_RE.findall(code)))


def extract_attributes(llm_response: str) -> list[str]:
    code_blocks = re.findall(r'```dafny\s*(.*?)```', llm_response, re.DOTALL)
    code = "\n".join(code_blocks) if code_blocks else llm_response
    return list(set(ATTR_RE.findall(code)))


# ── Load all repair attempts ──────────────────────────────────────────

def load_repair_attempts(case_dirs: list[str], audit_csv: str) -> list[dict]:
    """
    For each sample that has llm_response.txt files, load all rounds
    and annotate with category, final status.
    """
    # Load audit for category + status lookup
    audit_by_key = {}
    if os.path.exists(audit_csv):
        for row in csv.DictReader(open(audit_csv, newline="")):
            audit_by_key[row["sample_key"]] = row

    attempts = []
    for base_dir in case_dirs:
        if not os.path.isdir(base_dir):
            continue
        for response_path in glob.glob(
            os.path.join(base_dir, "**", "llm_response.txt"), recursive=True
        ):
            # Parse path: .../cases/<sample_key>/llm_*/round_N/llm_response.txt
            parts = Path(response_path).parts
            # Find round number
            round_num = 1
            for p in parts:
                m = re.match(r'round_(\d+)', p)
                if m:
                    round_num = int(m.group(1))
                    break

            # Find sample dir (2 levels up from round_N)
            try:
                round_idx = next(
                    i for i, p in enumerate(parts) if re.match(r'round_\d+', p)
                )
                sample_dir_name = parts[round_idx - 2]  # cases/<name>/llm_*/round_N
                run_type = parts[round_idx - 1]  # llm_direct / llm_guided_patch / etc
            except Exception:
                sample_dir_name = ""
                run_type = ""

            try:
                text = open(response_path, encoding="utf-8", errors="replace").read()
            except OSError:
                continue

            # Look up audit info - try to match by sample_dir substring
            category = "unknown"
            final_status = "unresolved"
            sample_key = ""
            for key, row in audit_by_key.items():
                # sample_dir_name contains fragments of sample_key
                method = row.get("method_name", "")
                project = row.get("project", "")
                if method and project and method in sample_dir_name and project in sample_dir_name:
                    category = row.get("auto_diagnosis", "unknown")
                    final_status = row.get("rule_status", "unresolved")
                    sample_key = key
                    break

            # Try to determine if this round's patch eventually led to success
            # by checking sibling verify/ result
            verify_dir = os.path.join(os.path.dirname(response_path), "verify")
            round_verified = False
            if os.path.exists(os.path.join(verify_dir, "meta.json")):
                try:
                    meta = json.load(open(os.path.join(verify_dir, "meta.json")))
                    round_verified = meta.get("verified_count", 0) > 0 and \
                                     meta.get("error_count", 0) == 0
                except Exception:
                    pass

            strategies = detect_strategies(text)
            lemmas = extract_lemma_calls(text)
            attrs = extract_attributes(text)

            attempts.append({
                "sample_dir":     sample_dir_name,
                "sample_key":     sample_key,
                "run_type":       run_type,
                "round_num":      round_num,
                "category":       category,
                "round_verified": round_verified,
                "strategies":     strategies,
                "lemma_calls":    lemmas,
                "attributes":     attrs,
                "response_path":  response_path,
            })

    return attempts


# ── Strategy effectiveness analysis ───────────────────────────────────

def analyze_strategies(attempts: list[dict]) -> dict:
    """
    For each (category, strategy) pair, count how often it appears in
    verified vs unverified rounds. A strategy is "overused but ineffective"
    if it appears in >= 50% of failed rounds and < 20% of successful rounds.
    """
    stats = defaultdict(lambda: {"verified": 0, "failed": 0, "lemmas_tried": defaultdict(int)})

    for a in attempts:
        cat = a["category"]
        ok = a["round_verified"]
        for strategy, active in a["strategies"].items():
            if active:
                key = (cat, strategy)
                if ok:
                    stats[key]["verified"] += 1
                else:
                    stats[key]["failed"] += 1
        for lemma in a["lemma_calls"]:
            if ok:
                stats[(cat, "lemma_call")]["lemmas_tried"][lemma] += 0  # success case
            else:
                stats[(cat, "lemma_call")]["lemmas_tried"][lemma] += 1  # failed attempt

    # Compute effectiveness ratio
    result = {}
    for (cat, strategy), counts in stats.items():
        total = counts["verified"] + counts["failed"]
        if total == 0:
            continue
        success_rate = counts["verified"] / total
        result[f"{cat}::{strategy}"] = {
            "category":     cat,
            "strategy":     strategy,
            "total":        total,
            "verified":     counts["verified"],
            "failed":       counts["failed"],
            "success_rate": round(success_rate, 3),
            "verdict":      (
                "effective"    if success_rate > 0.4  else
                "marginal"     if success_rate > 0.1  else
                "ineffective"  if counts["failed"] >= 3 else
                "insufficient_data"
            ),
        }

    return result


def find_hallucinated_lemmas(attempts: list[dict], lemma_index_path: str = "") -> dict:
    """
    Find LemmaXxx() calls that appear in failed patches and likely don't exist
    in the project (hallucinations).
    """
    # Load known lemma names if index available
    known_lemmas: set[str] = set()
    if lemma_index_path and os.path.exists(lemma_index_path):
        data = json.load(open(lemma_index_path))
        known_lemmas = {e["name"] for e in data if "name" in e}

    hallucination_counts = defaultdict(lambda: defaultdict(int))
    for a in attempts:
        if not a["round_verified"]:
            for lemma in a["lemma_calls"]:
                if known_lemmas and lemma not in known_lemmas:
                    hallucination_counts[a["category"]][lemma] += 1

    return {cat: dict(lemmas) for cat, lemmas in hallucination_counts.items()}


# ── Guide patch generator ─────────────────────────────────────────────

def generate_guide_patches(
    strategy_stats: dict,
    hallucinations: dict,
) -> list[dict]:
    """
    Generate suggested patches to CATEGORY_GUIDES based on analysis.
    Each patch: {category, old_fragment, new_fragment, reason, confidence}
    """
    patches = []

    for key, stat in strategy_stats.items():
        cat = stat["category"]
        strategy = stat["strategy"]

        # Pattern: vcs_split is consistently tried but ineffective for NIA
        if cat == "nonlinear_arithmetic" and strategy == "vcs_split" \
                and stat["verdict"] == "ineffective" and stat["total"] >= 3:
            patches.append({
                "category":   cat,
                "old_fragment": "1. Add `{:vcs_split_on_every_assert}` to isolate the NIA sub-obligation.",
                "new_fragment": (
                    "1. Add `{:vcs_split_on_every_assert}` to isolate the NIA sub-obligation.\n"
                    "   **Note: empirically ineffective for pure NIA in dafny-libraries —\n"
                    "   skip this if the ensures clause contains `/`, `*`, or `%`.\n"
                    "   Prioritize induction lemma calls instead (action 2).**"
                ),
                "reason":     f"vcs_split success_rate={stat['success_rate']} on {stat['total']} NIA attempts",
                "confidence": "high" if stat["total"] >= 5 else "medium",
            })

        # Pattern: assert_step ineffective for missing_lemma
        if cat == "missing_lemma" and strategy == "assert_step" \
                and stat["verdict"] in ("ineffective", "marginal") and stat["total"] >= 3:
            patches.append({
                "category":   cat,
                "old_fragment": "3. Insert explicit `assert` steps to bridge the proof gap:",
                "new_fragment": (
                    "3. Insert explicit `assert` steps to bridge the proof gap\n"
                    "   (effective only if Z3 can verify each step independently;\n"
                    "   if the step itself requires a missing lemma, this will not help):"
                ),
                "reason":     f"assert_step success_rate={stat['success_rate']} on {stat['total']} missing_lemma attempts",
                "confidence": "medium",
            })

    # Pattern: hallucinated lemma names → add warning to missing_lemma guide
    for cat, lemmas in hallucinations.items():
        if cat == "missing_lemma" and len(lemmas) >= 3:
            top_hallucinations = sorted(lemmas.items(), key=lambda x: -x[1])[:5]
            names = ", ".join(f"`{n}`" for n, _ in top_hallucinations)
            patches.append({
                "category":   cat,
                "old_fragment": "**What NOT to do:** Do NOT change the method signature, requires, or ensures.",
                "new_fragment": (
                    "**What NOT to do:**\n"
                    "- Do NOT change the method signature, requires, or ensures.\n"
                    f"- Do NOT invent lemma names that may not exist ({names} were\n"
                    "  hallucinated in past repair attempts). Only call lemmas whose\n"
                    "  signatures appear in the 'Potentially relevant lemmas' section above."
                ),
                "reason":     f"top hallucinated lemmas in missing_lemma category: {names}",
                "confidence": "high",
            })
        break  # one patch per category

    return patches


# ── Apply patches to CATEGORY_GUIDES ─────────────────────────────────

GUIDES_FILE = os.path.join(
    os.path.dirname(__file__), "..", "scripts", "run_setting_c_v2_eval.py"
)


def apply_patches_to_guides(patches: list[dict], dry_run: bool = True) -> None:
    """
    Apply old→new fragment patches to CATEGORY_GUIDES in run_setting_c_v2_eval.py.
    """
    if not os.path.exists(GUIDES_FILE):
        print(f"  [apply] Cannot find {GUIDES_FILE}")
        return

    src = open(GUIDES_FILE, encoding="utf-8").read()
    applied = 0
    for patch in patches:
        if patch["confidence"] not in ("high",) and not dry_run:
            continue  # only auto-apply high-confidence patches
        old = patch["old_fragment"]
        new = patch["new_fragment"]
        if old in src:
            if dry_run:
                print(f"  [dry-run] Would patch ({patch['category']}/{patch['confidence']}): "
                      f"{old[:60]}...")
            else:
                src = src.replace(old, new, 1)
                applied += 1
                print(f"  [applied] ({patch['category']}/{patch['confidence']}): "
                      f"{old[:60]}...")
        else:
            print(f"  [skip] Fragment not found in source: {old[:60]}...")

    if not dry_run and applied > 0:
        open(GUIDES_FILE, "w", encoding="utf-8").write(src)
        print(f"  [{applied} patches applied to {GUIDES_FILE}]")


# ── Main ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Layer 2: Repair guide distillation")
    ap.add_argument("--audit-csv",   default=MERGED_AUDIT)
    ap.add_argument("--output-dir",  default="results/distillation")
    ap.add_argument("--apply",       action="store_true",
                    help="Auto-apply high-confidence patches to run_setting_c_v2_eval.py")
    ap.add_argument("--lemma-index", default="",
                    help="Path to lemma_index.json for hallucination detection")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading repair attempts...")
    attempts = load_repair_attempts(CASE_DIRS, args.audit_csv)
    print(f"  {len(attempts)} LLM response files loaded across "
          f"{len(set(a['sample_dir'] for a in attempts))} samples")

    # Per-category breakdown
    cat_counts = defaultdict(int)
    for a in attempts:
        cat_counts[a["category"]] += 1
    print("  Attempts by category:", dict(cat_counts))

    print("\nAnalyzing strategy effectiveness...")
    strategy_stats = analyze_strategies(attempts)

    print("\nStrategy verdicts:")
    for key, stat in sorted(strategy_stats.items()):
        if stat["total"] >= 2:
            print(f"  {stat['category']:22} / {stat['strategy']:18} "
                  f"→ {stat['verdict']:18} "
                  f"(verified={stat['verified']}, failed={stat['failed']}, "
                  f"rate={stat['success_rate']:.0%})")

    print("\nDetecting hallucinated lemma names...")
    # Build inline lemma index if no external path given
    lemma_index_path = args.lemma_index
    if not lemma_index_path:
        sys.path.insert(0, ".")
        try:
            from scripts.run_setting_c_v2_eval import get_lemma_index
            inline_idx = get_lemma_index("benchmarks/real_projects/dafny-libraries")
            # Write to temp file for use by find_hallucinated_lemmas
            tmp_path = os.path.join(args.output_dir, "_lemma_index_tmp.json")
            json.dump(inline_idx, open(tmp_path, "w"), default=lambda x: list(x) if isinstance(x, set) else x)
            lemma_index_path = tmp_path
        except Exception as e:
            print(f"  [warn] Could not build inline lemma index: {e}")
    hallucinations = find_hallucinated_lemmas(attempts, lemma_index_path)
    for cat, lemmas in hallucinations.items():
        top = sorted(lemmas.items(), key=lambda x: -x[1])[:5]
        print(f"  {cat}: {[n for n,_ in top]}")

    print("\nGenerating guide patches...")
    patches = generate_guide_patches(strategy_stats, hallucinations)
    print(f"  {len(patches)} patches generated")
    for p in patches:
        print(f"  [{p['confidence']}] {p['category']}: {p['reason'][:80]}")

    # Save outputs
    json.dump(strategy_stats, open(
        os.path.join(args.output_dir, "strategy_analysis.json"), "w"), indent=2)
    json.dump(patches, open(
        os.path.join(args.output_dir, "guide_patches.json"), "w"), indent=2)

    # Human-readable summary
    report_lines = [
        f"# Repair Guide Distillation Report",
        f"# Generated: {datetime.now().isoformat()}",
        f"# Total LLM responses analyzed: {len(attempts)}",
        f"",
        "## Strategy Effectiveness by Category",
    ]
    for key, stat in sorted(strategy_stats.items()):
        if stat["total"] >= 2:
            report_lines.append(
                f"  {stat['category']:22} / {stat['strategy']:18} "
                f"→ {stat['verdict']} "
                f"({stat['verified']}/{stat['total']} verified)"
            )
    report_lines += ["", "## Hallucinated Lemma Names (appeared in failed patches)"]
    for cat, lemmas in hallucinations.items():
        top = sorted(lemmas.items(), key=lambda x: -x[1])[:8]
        report_lines.append(f"  {cat}: {', '.join(n for n, _ in top)}")
    report_lines += ["", "## Suggested Guide Patches"]
    for p in patches:
        report_lines.append(f"\n### [{p['confidence']}] {p['category']}")
        report_lines.append(f"Reason: {p['reason']}")
        report_lines.append(f"OLD: {p['old_fragment'][:120]}")
        report_lines.append(f"NEW: {p['new_fragment'][:120]}")

    open(os.path.join(args.output_dir, "summary.txt"), "w").write(
        "\n".join(report_lines)
    )

    print(f"\nResults saved to {args.output_dir}/")
    print(f"  strategy_analysis.json")
    print(f"  guide_patches.json")
    print(f"  summary.txt")

    # Apply patches if requested
    if args.apply:
        print("\nApplying high-confidence patches...")
        apply_patches_to_guides(patches, dry_run=False)
    else:
        print("\nDry-run patch preview:")
        apply_patches_to_guides(patches, dry_run=True)


if __name__ == "__main__":
    main()
