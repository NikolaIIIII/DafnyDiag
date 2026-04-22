#!/usr/bin/env python3
"""
Compute a "timeout budget curve" on the real-timeout dataset:
for each sample, run Dafny verification under increasing --verification-time-limit
budgets and record the smallest budget where the target method verifies.

This is an upper-bound style evaluation: it answers "how much of the timeout set
disappears if we only give more budget?"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


_TIMEOUT_STDOUT_RE = re.compile(r"Verification of '(.+?)' timed out", re.IGNORECASE)
_OOR_STDOUT_RE = re.compile(r"Verification out of resource for '(.+?)'", re.IGNORECASE)
_PARSE_ERRORS_RE = re.compile(r"\bparse errors detected\b", re.IGNORECASE)


def _read_csv_rows(path: str) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _normalize_outcome(raw: str) -> str:
    o = (raw or "").strip()
    if o in ("Passed", "Valid", "Correct"):
        return "Passed"
    if o in ("TimedOut", "Timeout"):
        return "TimedOut"
    if o in ("OutOfResource", "OutOfResources"):
        return "OutOfResource"
    return "Failed"


def _display_to_method_qual(display: str) -> str:
    raw = (display or "").strip()
    if not raw:
        return ""
    raw = re.sub(r"\(\s*(correctness|well-formedness)\s*\)", " ", raw)
    raw = re.sub(r"\(\s*assertion\s+batch\s+\d+\s*\)", " ", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def _pick_filter_symbol(method_qual: str, method_name: str) -> str:
    # Dafny's --filter-symbol matches by substring; appending "." enforces "symbol ends with this name"
    # (helps avoid prefix collisions like flat vs from_to_flat_id).
    if method_qual:
        return method_qual + "."
    if method_name:
        return method_name + "."
    return ""


def _run_dafny_once(
    *,
    target: str,
    method_qual: str,
    method_name: str,
    timeout_s: int,
    cores: int,
    wall_vc_factor: int,
    wall_add_s: int,
    wall_min_s: int,
) -> dict:
    target = os.path.abspath(target)
    filter_sym = _pick_filter_symbol(method_qual, method_name)
    if not filter_sym:
        return {"status": "error", "reason": "missing_method_name"}

    with tempfile.TemporaryDirectory(prefix="ddiag_budget_curve_") as tdir:
        csv_path = os.path.join(tdir, "results.csv")
        stdout_path = os.path.join(tdir, "stdout.txt")
        stderr_path = os.path.join(tdir, "stderr.txt")
        meta_path = os.path.join(tdir, "meta.json")

        cmd = [
            "dafny", "verify",
            "--allow-warnings",
            f"--cores:{cores}",
            f"--filter-symbol:{filter_sym}",
            f"--verification-time-limit:{timeout_s}",
            "--log-format", f"csv;LogFileName={csv_path}",
        ]
        cmd.append(target)

        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=max(int(wall_min_s), int(timeout_s) * int(wall_vc_factor) + int(wall_add_s)),
            )
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            stdout = ""
            stderr = "wall-clock timeout"
            exit_code = -1
        elapsed_s = round(time.time() - t0, 2)

        Path(stdout_path).write_text(stdout, encoding="utf-8", errors="ignore")
        Path(stderr_path).write_text(stderr, encoding="utf-8", errors="ignore")

        rows = []
        if os.path.exists(csv_path):
            try:
                rows = _read_csv_rows(csv_path)
            except Exception:
                rows = []

        # Match rows by method_qual when possible; fallback to suffix match on method_name
        matched = []
        if rows:
            if method_qual:
                for r in rows:
                    disp = (r.get("TestResult.DisplayName") or "").strip()
                    if disp and _display_to_method_qual(disp) == method_qual:
                        matched.append(r)
            if not matched and method_name:
                for r in rows:
                    disp = (r.get("TestResult.DisplayName") or "").strip()
                    if not disp:
                        continue
                    if _display_to_method_qual(disp).endswith("." + method_name) or _display_to_method_qual(disp) == method_name:
                        matched.append(r)

        passed = sum(1 for r in matched if _normalize_outcome(r.get("TestResult.Outcome")) == "Passed")
        failed = sum(1 for r in matched if _normalize_outcome(r.get("TestResult.Outcome")) == "Failed")
        timed = sum(1 for r in matched if _normalize_outcome(r.get("TestResult.Outcome")) in ("TimedOut", "OutOfResource"))

        combined = stdout + "\n" + stderr
        stdout_to = {m.group(1).strip() for m in _TIMEOUT_STDOUT_RE.finditer(combined)}
        stdout_oor = {m.group(1).strip() for m in _OOR_STDOUT_RE.finditer(combined)}
        timed_from_stdout = (method_qual in stdout_to) if method_qual else any(n.endswith("." + method_name) or n == method_name for n in stdout_to)
        oor_from_stdout = (method_qual in stdout_oor) if method_qual else any(n.endswith("." + method_name) or n == method_name for n in stdout_oor)

        matched_any = bool(matched) or bool(timed_from_stdout) or bool(oor_from_stdout)
        if timed_from_stdout or oor_from_stdout:
            if timed == 0:
                timed = 1
                failed = 0

        # Detect parse/type resolution errors that prevent matching any row.
        parse_error = bool(_PARSE_ERRORS_RE.search(combined)) or (exit_code == 2)

        resolved = matched_any and passed > 0 and failed == 0 and timed == 0
        status = "resolved" if resolved else ("timed_out" if timed > 0 else ("failed" if failed > 0 else ("parse_error" if parse_error else "no_match")))

        meta = {
            "timestamp": datetime.now().isoformat(),
            "cmd": cmd,
            "exit_code": exit_code,
            "elapsed_s": elapsed_s,
            "matched_rows": len(matched),
            "passed": passed,
            "failed": failed,
            "timed": timed,
            "timed_from_stdout": bool(timed_from_stdout),
            "oor_from_stdout": bool(oor_from_stdout),
            "status": status,
        }
        Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return {
            "status": status,
            "elapsed_s": elapsed_s,
            "matched_rows": len(matched),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute fix-rate vs timeout budget curve")
    ap.add_argument("--samples", default="results/real_timeouts_merged.csv")
    ap.add_argument("--budgets", default="1,2,5,10,20",
                    help="Comma-separated verification-time-limit seconds, increasing.")
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--wall-vc-factor", type=int, default=15,
                    help="Wall-time cap heuristic: allow ~N assertion batches at full time limit.")
    ap.add_argument("--wall-add-s", type=int, default=30,
                    help="Wall-time cap additive seconds.")
    ap.add_argument("--wall-min-s", type=int, default=60,
                    help="Wall-time cap minimum seconds.")
    ap.add_argument("--max-samples", type=int, default=0, help="0=all")
    ap.add_argument("--out", default="results/timeout_budget_curve.csv")
    args = ap.parse_args()

    budgets = []
    for part in args.budgets.split(","):
        part = part.strip()
        if not part:
            continue
        budgets.append(int(part))
    budgets = sorted(set(budgets))
    if not budgets:
        raise SystemExit("No budgets specified")

    rows = _read_csv_rows(args.samples)
    if args.max_samples and args.max_samples > 0:
        rows = rows[:args.max_samples]

    out_path = args.out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # For each sample, find the smallest budget where it resolves.
    per_sample = []
    for r in rows:
        sid = r.get("id") or ""
        project = r.get("project") or ""
        rel = r.get("relative_path") or ""
        dfy_file = r.get("dfy_file") or ""
        verify_target = r.get("verify_target") or dfy_file
        method_qual = r.get("method_qual") or ""
        method_name = r.get("method_name") or ""

        sample_rec = {
            "id": sid,
            "project": project,
            "relative_path": rel,
            "dfy_file": dfy_file,
            "verify_target": verify_target,
            "method_qual": method_qual,
            "method_name": method_name,
        }

        minimal_budget: Optional[int] = None
        last_status = ""
        for b in budgets:
            rr = _run_dafny_once(
                target=verify_target,
                method_qual=method_qual,
                method_name=method_name,
                timeout_s=b,
                cores=args.cores,
                wall_vc_factor=args.wall_vc_factor,
                wall_add_s=args.wall_add_s,
                wall_min_s=args.wall_min_s,
            )
            last_status = rr.get("status", "")
            sample_rec[f"status_{b}s"] = last_status
            sample_rec[f"elapsed_{b}s"] = rr.get("elapsed_s", "")
            if last_status == "resolved":
                minimal_budget = b
                break
            if last_status in ("parse_error", "no_match"):
                # No point escalating budgets if the file doesn't compile or symbol doesn't match.
                break

        sample_rec["minimal_resolved_budget_s"] = minimal_budget if minimal_budget is not None else ""
        sample_rec["final_status"] = last_status
        per_sample.append(sample_rec)

    # Write per-sample CSV
    fieldnames = ["id", "project", "relative_path", "dfy_file", "verify_target", "method_qual", "method_name"]
    for b in budgets:
        fieldnames += [f"status_{b}s", f"elapsed_{b}s"]
    fieldnames += ["minimal_resolved_budget_s", "final_status"]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in per_sample:
            w.writerow(row)

    # Print a compact aggregate summary to stdout
    counts_by_budget = Counter()
    counts_final = Counter(r["final_status"] for r in per_sample)
    for b in budgets:
        counts_by_budget[b] = sum(1 for r in per_sample if r.get("minimal_resolved_budget_s") == b)
    n = len(per_sample)
    resolved_total = sum(counts_by_budget.values())
    print(f"Wrote: {out_path}")
    print(f"samples={n} resolved={resolved_total} unresolved={n - resolved_total}")
    for b in budgets:
        cum = sum(counts_by_budget[x] for x in budgets if x <= b)
        print(f"  <= {b}s: {cum}/{n} = {cum / n:.1%}")
    print("final_status:", dict(counts_final))


if __name__ == "__main__":
    main()
