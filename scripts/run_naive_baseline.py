#!/usr/bin/env python3
"""
scripts/run_naive_baseline.py

Naive timeout-scaling baseline for RQ2 comparison.

For each method in the repair-candidate pool (default: splits from Setting A),
we simply re-run Dafny with --verification-time-limit = base_timeout * multiplier
and NO source modifications.  This represents the "just increase the budget"
strategy that a developer would apply without any diagnosis.

Three multiplier levels are tested in sequence:
  x2  (matches DafnyDiag round 1 budget ceiling)
  x4  (matches DafnyDiag round 2 budget ceiling)
  x8  (matches DafnyDiag round 3 budget ceiling)

A sample is counted "resolved" by the baseline if ANY multiplier level succeeds.
This is the most favourable possible naive baseline.

Usage:
    python3 scripts/run_naive_baseline.py \
        --samples results/real_timeouts_merged.csv \
        --output-dir results/naive_baseline_v1 \
        --multipliers 2 4 8 \
        --cores 4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# Helpers shared with run_real_timeouts_eval.py
# ──────────────────────────────────────────────────────────────────────────────

_TIMEOUT_STDOUT_RE = re.compile(r"Verification of '([^']+)' timed out", re.IGNORECASE)
_OOR_STDOUT_RE = re.compile(r"Verification of '([^']+)'[^'\n]*out of resource", re.IGNORECASE)


def _normalize_outcome(raw: str) -> str:
    o = (raw or "").strip()
    if o in ("Passed", "Valid"):
        return "Passed"
    if o in ("TimedOut", "Timeout"):
        return "TimedOut"
    if o in ("OutOfResource", "OutOfResources"):
        return "OutOfResource"
    return "Failed"


def _method_suffix(qual: str) -> str:
    qual = (qual or "").strip()
    return qual.rsplit(".", 1)[-1].strip()


def _display_to_method_qual(display: str) -> str:
    raw = (display or "").strip()
    if not raw:
        return ""
    raw = re.sub(r"\(\s*(correctness|well-formedness)\s*\)", " ", raw)
    raw = re.sub(r"\(\s*assertion\s+batch\s+\d+\s*\)", " ", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.96
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z / denom) * ((phat * (1 - phat) / n) + z * z / (4 * n * n)) ** 0.5
    return max(0.0, center - half), min(1.0, center + half)


# ──────────────────────────────────────────────────────────────────────────────
# Core verification runner (no source modification)
# ──────────────────────────────────────────────────────────────────────────────

def run_dafny_direct(
    *,
    target: str,
    filter_position: str,
    method_name: str,
    method_qual: str,
    verification_time_limit: int,
    out_dir: str,
    cores: int,
    wall_timeout: int,
) -> dict:
    """
    Run dafny verify on the ORIGINAL source (no annotation inserted).
    Returns a dict with 'resolved', 'elapsed_s', etc.
    """
    os.makedirs(out_dir, exist_ok=True)
    target = os.path.abspath(target)
    csv_path = os.path.join(out_dir, "results.csv")
    txt_path = os.path.join(out_dir, "results.txt")
    stdout_path = os.path.join(out_dir, "stdout.txt")
    cmd_path = os.path.join(out_dir, "cmd.txt")

    method_suffix = _method_suffix(method_name)

    cmd = [
        "dafny", "verify", "--allow-warnings",
        f"--cores:{cores}",
        f"--verification-time-limit:{verification_time_limit}",
    ]
    if filter_position:
        cmd += ["--filter-position", filter_position]
    cmd += [f"--filter-symbol:{method_suffix}"]
    cmd += ["--log-format", f"csv;LogFileName={csv_path}",
            "--log-format", f"text;LogFileName={txt_path}"]
    cmd += [target]

    Path(cmd_path).write_text(" ".join(cmd) + "\n", encoding="utf-8")

    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=wall_timeout)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    except subprocess.TimeoutExpired:
        stdout = ""
        stderr = "wall-clock timeout"
    elapsed_s = round(time.time() - t0, 2)

    Path(stdout_path).write_text(stdout + "\n" + stderr, encoding="utf-8", errors="ignore")

    # Parse CSV
    rows = []
    if os.path.exists(csv_path):
        try:
            with open(csv_path, newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            rows = []

    matched_rows = []
    if rows and method_qual:
        for r in rows:
            disp = (r.get("TestResult.DisplayName") or "").strip()
            if _display_to_method_qual(disp) == method_qual:
                matched_rows.append(r)
    if not matched_rows and rows:
        for r in rows:
            disp = (r.get("TestResult.DisplayName") or "").strip()
            if _method_suffix(_display_to_method_qual(disp)) == method_suffix:
                matched_rows.append(r)

    combined = stdout + "\n" + stderr
    stdout_to = {m.group(1).strip() for m in _TIMEOUT_STDOUT_RE.finditer(combined)}
    stdout_oor = {m.group(1).strip() for m in _OOR_STDOUT_RE.finditer(combined)}

    matched_any = len(matched_rows) > 0
    passed = sum(1 for r in matched_rows if _normalize_outcome(r.get("TestResult.Outcome")) == "Passed")
    failed = sum(1 for r in matched_rows if _normalize_outcome(r.get("TestResult.Outcome")) == "Failed")
    timed = sum(1 for r in matched_rows if _normalize_outcome(r.get("TestResult.Outcome")) in ("TimedOut", "OutOfResource"))

    # Stdout-based timeout/oor detection (Dafny 4.x compatibility)
    timed_from_stdout = (
        method_qual in stdout_to or
        any(_method_suffix(n) == method_suffix for n in stdout_to)
    )
    oor_from_stdout = (
        method_qual in stdout_oor or
        any(_method_suffix(n) == method_suffix for n in stdout_oor)
    )
    if timed_from_stdout or oor_from_stdout:
        matched_any = True
        if timed == 0:
            timed = 1
            failed = 0

    resolved = matched_any and (failed == 0) and (timed == 0) and (passed > 0)
    spec_error = matched_any and (timed == 0) and (failed > 0) and (elapsed_s < 2.5)

    return {
        "resolved": resolved,
        "matched_any": matched_any,
        "passed": passed,
        "failed": failed,
        "timed_out": timed,
        "spec_error": spec_error,
        "elapsed_s": elapsed_s,
        "vtl": verification_time_limit,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Per-sample evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_sample(
    row: dict,
    multipliers: list[int],
    out_dir: str,
    cores: int,
    wall_vc_factor: int,
) -> dict:
    base_timeout = int(row.get("timeout_setting") or 2)
    project = row.get("project", "")
    method_qual = row.get("method_qual", "")
    method_name = row.get("method_name", "")
    dfy_file = row.get("dfy_file", "")
    verify_target = row.get("verify_target", "") or dfy_file
    relative_path = row.get("relative_path", "")

    # Resolve paths relative to DafnyDiag root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    if dfy_file and not os.path.isabs(dfy_file):
        dfy_file = os.path.join(repo_root, dfy_file)
    if verify_target and not os.path.isabs(verify_target):
        verify_target = os.path.join(repo_root, verify_target)
    if not verify_target:
        verify_target = dfy_file

    target = verify_target if os.path.exists(verify_target) else dfy_file
    filter_position = relative_path if (verify_target and verify_target.endswith(".toml")) else ""

    if not target or not os.path.exists(target):
        return {
            "sample_key": row.get("sample_key", ""),
            "project": project,
            "method_qual": method_qual,
            "base_timeout": base_timeout,
            "final_status": "skipped",
            "reason": f"target not found: {target}",
            "resolved_at_multiplier": None,
            "attempts": [],
        }

    attempts = []
    resolved_at = None

    for mul in multipliers:
        vtl = base_timeout * mul
        wall = max(30, vtl * wall_vc_factor + 10)
        mul_dir = os.path.join(out_dir, f"x{mul}")
        r = run_dafny_direct(
            target=target,
            filter_position=filter_position,
            method_name=method_name,
            method_qual=method_qual,
            verification_time_limit=vtl,
            out_dir=mul_dir,
            cores=cores,
            wall_timeout=wall,
        )
        attempts.append({"multiplier": mul, **r})
        if r["resolved"]:
            resolved_at = mul
            break  # stop at first success (best-case baseline)

    return {
        "sample_key": row.get("sample_key", ""),
        "project": project,
        "method_qual": method_qual,
        "base_timeout": base_timeout,
        "final_status": "resolved" if resolved_at is not None else "unresolved",
        "resolved_at_multiplier": resolved_at,
        "attempts": attempts,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Naive timeout-scaling baseline")
    parser.add_argument("--samples", default="results/real_timeouts_merged.csv",
                        help="CSV of TimedOut/OOR methods (same pool as Setting A)")
    parser.add_argument("--output-dir", default="results/naive_baseline_v1")
    parser.add_argument("--multipliers", nargs="+", type=int, default=[8],
                        help="Timeout multipliers to try (in order, stop at first success). "
                             "Default: [8] (single-shot at 8x budget, matching DafnyDiag's max ceiling)")
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument("--wall-vc-factor", type=int, default=8,
                        help="Wall-clock cap = vtl * factor + 10s. "
                             "Default 8 allows ~8 assertion batches before wall timeout.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Process only first N samples (0 = all)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "run.log")
    results_path = os.path.join(args.output_dir, "results.json")
    csv_out_path = os.path.join(args.output_dir, "baseline_summary.csv")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    samples_path = args.samples if os.path.isabs(args.samples) else os.path.join(repo_root, args.samples)

    with open(samples_path, newline="") as f:
        all_rows = list(csv.DictReader(f))

    # Apply same "repair candidate" filter as Setting A:
    # exclude samples where dfy_file doesn't exist (these were excluded from the 220 pool)
    candidates = []
    skipped_missing = 0
    for row in all_rows:
        dfy = row.get("dfy_file", "")
        if dfy and not os.path.isabs(dfy):
            dfy = os.path.join(repo_root, dfy)
        vt = row.get("verify_target", "") or dfy
        if vt and not os.path.isabs(vt):
            vt = os.path.join(repo_root, vt)
        target = vt if (vt and os.path.exists(vt)) else dfy
        if not target or not os.path.exists(target):
            skipped_missing += 1
        else:
            candidates.append(row)

    if args.limit > 0:
        candidates = candidates[: args.limit]

    print(f"Naive baseline: {len(candidates)} repair candidates "
          f"(skipped {skipped_missing} with missing files)")
    print(f"Multipliers: {args.multipliers}  Output: {args.output_dir}")

    all_results = []
    n_resolved = 0
    n_total = len(candidates)

    with open(log_path, "w") as log:
        log.write(f"[{datetime.now().isoformat()}] naive baseline start\n")
        log.write(f"samples: {samples_path}\n")
        log.write(f"multipliers: {args.multipliers}\n")
        log.write(f"candidates: {n_total}\n\n")

        for idx, row in enumerate(candidates, 1):
            sample_key = row.get("sample_key", f"row_{idx}")
            safe_key = re.sub(r"[^A-Za-z0-9_.-]", "_", sample_key)[:80]
            sample_dir = os.path.join(args.output_dir, "cases", safe_key)

            line = f"[{idx:3d}/{n_total}] {sample_key}"
            print(line, end=" ... ", flush=True)

            result = evaluate_sample(
                row=row,
                multipliers=args.multipliers,
                out_dir=sample_dir,
                cores=args.cores,
                wall_vc_factor=args.wall_vc_factor,
            )
            all_results.append(result)

            status = result["final_status"]
            if status == "resolved":
                n_resolved += 1
                mul = result["resolved_at_multiplier"]
                elapsed = next((a["elapsed_s"] for a in result["attempts"] if a["multiplier"] == mul), "?")
                outcome = f"RESOLVED at x{mul} ({elapsed}s)"
            elif status == "skipped":
                outcome = f"SKIPPED ({result.get('reason', '')})"
            else:
                outcome = "UNRESOLVED"

            print(outcome)
            log.write(f"{line} -> {outcome}\n")
            log.flush()

    # ── Summary ──────────────────────────────────────────────────────────────
    lo, hi = wilson_ci_95(n_resolved, n_total)
    rate = n_resolved / n_total if n_total > 0 else 0.0

    by_mul: Counter = Counter()
    for r in all_results:
        if r["final_status"] == "resolved" and r["resolved_at_multiplier"]:
            by_mul[r["resolved_at_multiplier"]] += 1

    by_project: Counter = Counter()
    by_project_resolved: Counter = Counter()
    for r in all_results:
        p = r["project"]
        by_project[p] += 1
        if r["final_status"] == "resolved":
            by_project_resolved[p] += 1

    summary = {
        "timestamp": datetime.now().isoformat(),
        "samples_csv": str(samples_path),
        "multipliers": args.multipliers,
        "n_candidates": n_total,
        "n_resolved": n_resolved,
        "repair_rate": round(rate, 4),
        "wilson_ci_95_low": round(lo, 4),
        "wilson_ci_95_high": round(hi, 4),
        "resolved_by_multiplier": dict(by_mul),
        "by_project": {
            p: {"total": by_project[p], "resolved": by_project_resolved[p],
                "rate": round(by_project_resolved[p] / by_project[p], 4) if by_project[p] else 0.0}
            for p in by_project
        },
    }

    with open(results_path, "w") as f:
        json.dump({"summary": summary, "per_sample": all_results}, f, indent=2)

    # CSV output for paper table
    csv_rows = []
    for r in all_results:
        csv_rows.append({
            "sample_key": r["sample_key"],
            "project": r["project"],
            "method_qual": r["method_qual"],
            "base_timeout": r["base_timeout"],
            "final_status": r["final_status"],
            "resolved_at_multiplier": r.get("resolved_at_multiplier", ""),
        })
    with open(csv_out_path, "w", newline="") as f:
        if csv_rows:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    print("\n" + "=" * 60)
    print(f"Naive baseline results:")
    print(f"  Candidates : {n_total}")
    print(f"  Resolved   : {n_resolved}  ({rate:.1%})")
    print(f"  Wilson 95% CI: [{lo:.3f}, {hi:.3f}]")
    print(f"  Breakdown by multiplier: {dict(by_mul)}")
    print(f"  Output: {args.output_dir}")
    print("=" * 60)

    with open(log_path, "a") as log:
        log.write(f"\n[{datetime.now().isoformat()}] DONE\n")
        log.write(f"resolved {n_resolved}/{n_total} = {rate:.1%}\n")
        log.write(f"Wilson CI [{lo:.3f}, {hi:.3f}]\n")


if __name__ == "__main__":
    main()
