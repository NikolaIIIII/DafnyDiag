#!/usr/bin/env python3
"""
DafnyDiag — Statistical tests for paper.

Computes:
  - Wilson 95% CI for fix-rate proportions (each system × category)
  - McNemar test for pairwise system comparisons on same sample set
  - Fisher's exact test for small-sample comparisons

Usage:
    python3 scripts/statistical_tests.py \
        --per-sample results/rq2_real_projects_per_sample_audit.csv \
        --output     results/statistical_tests.json

Outputs:
    results/statistical_tests.json   — all test results
    results/wilson_ci_table.csv      — fix rates with 95% CI per system
    results/mcnemar_table.csv        — pairwise McNemar results
"""

import argparse
import csv
import json
import math
import os
from itertools import combinations
from pathlib import Path


# ── Wilson score interval (two-tailed 95%) ───────────────────────────

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """
    Wilson score interval for proportion k/n.
    Returns (proportion, lower, upper) all in [0,1].
    """
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p_hat = k / n
    centre = (p_hat + z**2 / (2 * n)) / (1 + z**2 / n)
    half = (z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))) / (1 + z**2 / n)
    return (p_hat, max(0.0, centre - half), min(1.0, centre + half))


# ── McNemar test ─────────────────────────────────────────────────────

def mcnemar_test(a_wins: int, b_wins: int) -> dict:
    """
    McNemar's test: system A fixes b_wins methods that B doesn't;
    system B fixes a_wins methods that A doesn't.
    Uses continuity-corrected chi-square (standard for n<25) or
    exact binomial when b+a is tiny.

    Returns dict with chi2, p_value, significant (p<0.05).
    """
    n_discordant = a_wins + b_wins
    if n_discordant == 0:
        return {"n_discordant": 0, "chi2": 0.0, "p_value": 1.0, "significant": False}

    # Two-sided binomial p-value (exact) — no scipy needed
    # P(X >= max(a,b) | X ~ Binomial(n, 0.5))
    import math
    n = n_discordant
    k = max(a_wins, b_wins)

    def binom_coef(n, k):
        if k < 0 or k > n:
            return 0
        result = 1
        for i in range(k):
            result = result * (n - i) // (i + 1)
        return result

    p_one = sum(binom_coef(n, i) * (0.5**n) for i in range(k, n + 1))
    p_value = min(1.0, 2 * p_one)  # two-tailed

    # Chi-square with continuity correction
    chi2 = (abs(a_wins - b_wins) - 1) ** 2 / n_discordant if n_discordant > 0 else 0.0

    return {
        "n_discordant": n_discordant,
        "chi2": round(chi2, 4),
        "p_value": round(p_value, 4),
        "significant": p_value < 0.05,
    }


# ── Fisher's exact test (2x2) ────────────────────────────────────────

def fisher_exact(a_fix: int, a_n: int, b_fix: int, b_n: int) -> dict:
    """
    One-sided Fisher's exact (A better than B?).
    Table: [[a_fix, a_n-a_fix], [b_fix, b_n-b_fix]]
    """
    import math

    def log_binom(n, k):
        if k < 0 or k > n:
            return float("-inf")
        return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1))

    R1 = a_fix + b_fix        # row 1 sum
    R2 = (a_n - a_fix) + (b_n - b_fix)  # row 2 sum
    N  = a_n + b_n
    C1 = a_n
    C2 = b_n

    # Compute probability of observed table
    def table_log_p(k):
        return (log_binom(C1, k) + log_binom(C2, R1 - k)
                - log_binom(N, R1))

    # p-value: sum over tables as extreme or more extreme than observed
    obs = a_fix
    log_p_obs = table_log_p(obs)
    lo = max(0, R1 - C2)
    hi = min(C1, R1)

    # Two-tailed: sum tables with p <= p_obs
    log_total = float("-inf")
    def logsumexp(a, b):
        if a == float("-inf"):
            return b
        if b == float("-inf"):
            return a
        m = max(a, b)
        return m + math.log(math.exp(a - m) + math.exp(b - m))

    for k in range(lo, hi + 1):
        lp = table_log_p(k)
        if lp <= log_p_obs + 1e-9:
            log_total = logsumexp(log_total, lp)

    p_value = math.exp(log_total) if log_total != float("-inf") else 0.0
    p_value = min(1.0, p_value)

    return {
        "p_value": round(p_value, 4),
        "significant": p_value < 0.05,
    }


# ── Load per-sample audit CSV ─────────────────────────────────────────

def load_per_sample(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# Column name mapping (handles both old and new audit CSV formats)
_STATUS_COLS = {
    "z3_tuning":       "z3_status",
    "rule_only":       "rule_status",
    "llm_direct":      "llm_direct_status",
    "dafnydiag_full":  "dafnydiag_status",
}

# Outcome column: old="original_outcome", new="orig_outcome"
def _outcome_col(row: dict) -> str:
    if "orig_outcome" in row:
        return "orig_outcome"
    return "original_outcome"

# Category column: old="manual_diagnosis", also accept "category"
def _category(row: dict) -> str:
    for col in ("category", "manual_diagnosis"):
        if col in row and row[col].strip():
            return row[col].strip()
    return "unknown"


def resolved(row: dict, system: str) -> bool:
    """Return True if this system resolved the sample (TimedOut→Passed)."""
    col = _STATUS_COLS.get(system)
    if col and col in row:
        return row[col].strip().lower() == "resolved"
    return False


# ── Build contingency table for McNemar ──────────────────────────────

def contingency(rows: list[dict], sys_a: str, sys_b: str) -> dict:
    """
    Count paired outcomes for two systems on the same sample set.
    Returns counts for: both_win, a_only, b_only, both_lose.
    """
    both_win = a_only = b_only = both_lose = 0
    for r in rows:
        a = resolved(r, sys_a)
        b = resolved(r, sys_b)
        if a and b:
            both_win += 1
        elif a:
            a_only += 1
        elif b:
            b_only += 1
        else:
            both_lose += 1
    return {
        "both_win": both_win,
        "a_only": a_only,
        "b_only": b_only,
        "both_lose": both_lose,
    }


# ── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sample", default="results/rq2_real_projects_per_sample_audit.csv")
    ap.add_argument("--output", default="results/statistical_tests.json")
    args = ap.parse_args()

    rows = load_per_sample(args.per_sample)

    # Filter to TimedOut samples only (RQ2 target)
    timed_out_rows = [r for r in rows
                      if r.get(_outcome_col(rows[0]) if rows else "original_outcome", "").strip()
                      in ("TimedOut", "OutOfResource")]
    print(f"Total samples: {len(rows)},  TimedOut/OOR: {len(timed_out_rows)}")

    # ── Systems to compare ────────────────────────────────────────────
    systems = ["z3_tuning", "rule_only", "llm_direct", "dafnydiag_full"]

    # ── Wilson CI per system (TimedOut samples) ───────────────────────
    wilson_rows = []
    system_fix = {}  # sys -> fix count
    for sys in systems:
        # Only count samples where the system actually attempted (not skipped)
        attempted = [r for r in timed_out_rows
                     if _was_attempted(r, sys)]
        k = sum(1 for r in attempted if resolved(r, sys))
        n = len(attempted)
        p, lo, hi = wilson_ci(k, n)
        system_fix[sys] = (k, n)
        wilson_rows.append({
            "system": sys,
            "n_samples": n,
            "n_resolved": k,
            "fix_rate": f"{100*p:.1f}%" if not math.isnan(p) else "N/A",
            "ci_lower": f"{100*lo:.1f}%" if not math.isnan(lo) else "N/A",
            "ci_upper": f"{100*hi:.1f}%" if not math.isnan(hi) else "N/A",
            "wilson_95ci": (f"[{100*lo:.1f}%, {100*hi:.1f}%]"
                            if not math.isnan(lo) else "N/A"),
        })
        print(f"  {sys:20s}: {k}/{n} = {100*p:.1f}%  95%CI [{100*lo:.1f}%, {100*hi:.1f}%]"
              if n > 0 else f"  {sys:20s}: N/A")

    # ── McNemar pairwise (on common attempted set) ────────────────────
    mcnemar_rows = []
    for sys_a, sys_b in combinations(systems, 2):
        common = [r for r in timed_out_rows
                  if _was_attempted(r, sys_a) and _was_attempted(r, sys_b)]
        if not common:
            continue
        ct = contingency(common, sys_a, sys_b)
        mc = mcnemar_test(ct["a_only"], ct["b_only"])
        fe = fisher_exact(
            sum(1 for r in common if resolved(r, sys_a)), len(common),
            sum(1 for r in common if resolved(r, sys_b)), len(common),
        )
        mcnemar_rows.append({
            "system_a": sys_a,
            "system_b": sys_b,
            "n_common": len(common),
            "a_only_wins": ct["a_only"],
            "b_only_wins": ct["b_only"],
            "both_win": ct["both_win"],
            "both_lose": ct["both_lose"],
            "mcnemar_chi2": mc["chi2"],
            "mcnemar_p": mc["p_value"],
            "mcnemar_sig": "yes" if mc["significant"] else "no",
            "fisher_p": fe["p_value"],
            "fisher_sig": "yes" if fe["significant"] else "no",
        })

    # ── Category breakdown ────────────────────────────────────────────
    categories = sorted(set(_category(r) for r in timed_out_rows))
    cat_rows = []
    for cat in categories:
        cat_samples = [r for r in timed_out_rows if _category(r) == cat]
        for sys in systems:
            attempted = [r for r in cat_samples if _was_attempted(r, sys)]
            k = sum(1 for r in attempted if resolved(r, sys))
            n = len(attempted)
            p, lo, hi = wilson_ci(k, n)
            cat_rows.append({
                "category": cat,
                "system": sys,
                "n_samples": n,
                "n_resolved": k,
                "fix_rate": f"{100*p:.1f}%" if not math.isnan(p) else "N/A",
                "ci_lower": f"{100*lo:.1f}%" if not math.isnan(lo) else "N/A",
                "ci_upper": f"{100*hi:.1f}%" if not math.isnan(hi) else "N/A",
            })

    # ── Write outputs ─────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    wilson_path = str(Path(args.output).parent / "wilson_ci_table.csv")
    mcnemar_path = str(Path(args.output).parent / "mcnemar_table.csv")
    cat_path = str(Path(args.output).parent / "category_ci_table.csv")

    def write_csv(path, rows):
        if not rows:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(wilson_path, wilson_rows)
    write_csv(mcnemar_path, mcnemar_rows)
    write_csv(cat_path, cat_rows)

    result = {
        "n_total_samples": len(rows),
        "n_timed_out": len(timed_out_rows),
        "wilson_ci": wilson_rows,
        "mcnemar": mcnemar_rows,
        "category_breakdown": cat_rows,
    }
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nWritten:")
    print(f"  {args.output}")
    print(f"  {wilson_path}")
    print(f"  {mcnemar_path}")
    print(f"  {cat_path}")


def _was_attempted(row: dict, system: str) -> bool:
    """Return True if the system attempted this sample (not skipped/N/A)."""
    status_col = {
        "z3_tuning":       "z3_status",
        "rule_only":       "rule_status",
        "llm_direct":      "llm_direct_status",
        "dafnydiag_full":  "dafnydiag_status",
    }
    col = status_col.get(system)
    if not col or col not in row:
        return False
    val = row[col].strip().lower()
    return val not in ("", "n/a", "skipped", "skipped_failed", "not_run", "pending")


if __name__ == "__main__":
    main()
