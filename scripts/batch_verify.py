#!/usr/bin/env python3
"""
DafnyDiag batch verifier — Phase A data collection.

Runs Dafny 4.x on each .dfy file, captures per-method outcomes,
and writes structured results. Resumable (skips already-done files).

Usage:
    python3 scripts/batch_verify.py \
        --input  benchmarks/real_projects/daisy-nfsd/src \
        --output benchmarks/real_results/daisy-nfsd \
        --timeout 10 \
        --project daisy-nfsd \
        --commit  <sha>

Outputs:
    <output>/<basename>/results.csv    – Dafny CSV log
    <output>/<basename>/results.txt    – text log
    <output>/<basename>/stdout.txt
    <output>/<basename>/stderr.txt
    <output>/<basename>/meta.json
    <output>/summary.csv              – one row per file
    <output>/failures.csv             – one row per failing method
    <output>/run.log                  – all stdout+events
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


# ── Helpers ─────────────────────────────────────────────────────────

def run_dafny(dfy_file: str, out_dir: str, timeout_s: int, dafny_bin: str = "dafny") -> dict:
    """Run dafny verify on one file; return metadata dict."""
    os.makedirs(out_dir, exist_ok=True)
    csv_log  = os.path.join(out_dir, "results.csv")
    txt_log  = os.path.join(out_dir, "results.txt")
    stdout_f = os.path.join(out_dir, "stdout.txt")
    stderr_f = os.path.join(out_dir, "stderr.txt")

    cmd = [
        dafny_bin, "verify",
        f"--verification-time-limit:{timeout_s}",
        "--allow-warnings",
        "--cores:2",
        f"--log-format:csv;LogFileName={csv_log}",
        f"--log-format:text;LogFileName={txt_log}",
        dfy_file,
    ]

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s * 20 + 60,  # wall-clock guard
        )
        stdout = proc.stdout
        stderr = proc.stderr
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        stdout = ""
        stderr = "wall-clock timeout"
        exit_code = -1
    elapsed_ms = int((time.time() - t0) * 1000)

    with open(stdout_f, "w") as f: f.write(stdout)
    with open(stderr_f, "w") as f: f.write(stderr)

    # Parse summary line from stdout
    verified = failed = timed_out = oor = 0
    m = re.search(
        r'(\d+)\s+verified.*?(\d+)\s+error.*?(\d+)\s+time\s+out',
        stdout, re.IGNORECASE
    )
    if m:
        verified, failed, timed_out = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m2 = re.search(r'(\d+)\s+verified.*?(\d+)\s+error', stdout, re.IGNORECASE)
        if m2:
            verified, failed = int(m2.group(1)), int(m2.group(2))
        m3 = re.search(r'(\d+)\s+time\s+out', stdout, re.IGNORECASE)
        if m3:
            timed_out = int(m3.group(1))
        m4 = re.search(r'(\d+)\s+out\s+of\s+resource', stdout, re.IGNORECASE)
        if m4:
            oor = int(m4.group(1))

    # Count timed_out + oor from CSV log for accuracy
    csv_timeout_methods = []
    csv_failed_methods  = []
    if os.path.exists(csv_log):
        try:
            with open(csv_log, newline="") as f:
                for row in csv.DictReader(f):
                    outcome = row.get("TestResult.Outcome", "").strip()
                    name    = row.get("TestResult.DisplayName", "").strip()
                    if outcome in ("TimedOut", "OutOfResource"):
                        csv_timeout_methods.append({"name": name, "outcome": outcome,
                            "ms": row.get("TestResult.DurationInMs",""),
                            "resources": row.get("TestResult.ResourceCount","")})
                    elif outcome in ("Failed",):
                        csv_failed_methods.append({"name": name, "outcome": outcome,
                            "ms": row.get("TestResult.DurationInMs",""),
                            "resources": row.get("TestResult.ResourceCount","")})
        except Exception:
            pass

    # ── Fallback: parse stdout for per-method timeout lines ──────────
    # Dafny 4.x CSV log often omits timed-out rows entirely; the only
    # authoritative source for "which method timed out" is the stdout line:
    #   "<file>(<line>,<col>): Error: Verification of '<DisplayName>' timed out after N seconds."
    # Similarly for out-of-resource:
    #   "<file>(<line>,<col>): Error: ... out of resource ..."
    stdout_timeout_names = set(m.group(1) for m in re.finditer(
        r"Verification of '([^']+)' timed out", stdout
    ))
    stdout_oor_names = set(m.group(1) for m in re.finditer(
        r"Verification of '([^']+)'.*out of resource", stdout, re.IGNORECASE
    ))
    # Also pick up resource-count lines from newer Dafny stdout format
    for m in re.finditer(r"'([^']+)'[^'\n]*\bout of resource\b", stdout, re.IGNORECASE):
        stdout_oor_names.add(m.group(1))
    # Stdlib sometimes prints: "Verification out of resource (Qualified.Name)"
    for m in re.finditer(r"Verification\s+out\s+of\s+resource\s*\(([^)]+)\)", stdout, re.IGNORECASE):
        stdout_oor_names.add(m.group(1).strip())

    # Merge: add any stdout-only timeouts not already in csv_timeout_methods
    known_timeout_names = {e["name"] for e in csv_timeout_methods}
    for raw_name in stdout_timeout_names:
        if raw_name not in known_timeout_names:
            csv_timeout_methods.append({
                "name": raw_name, "outcome": "TimedOut",
                "ms": "", "resources": "",
                "_source": "stdout",
            })
            known_timeout_names.add(raw_name)
    known_oor_names = {e["name"] for e in csv_timeout_methods if e["outcome"]=="OutOfResource"}
    for raw_name in stdout_oor_names:
        if raw_name not in known_oor_names and raw_name not in known_timeout_names:
            csv_timeout_methods.append({
                "name": raw_name, "outcome": "OutOfResource",
                "ms": "", "resources": "",
                "_source": "stdout",
            })

    # Remove from csv_failed_methods any method that actually timed out.
    # Normalize names by stripping trailing " (correctness)" etc. before comparing.
    def _norm(n: str) -> str:
        return re.sub(r'\s*\([^)]*\)\s*$', '', n).strip()

    all_timeout_norm = {_norm(e["name"]) for e in csv_timeout_methods}
    csv_failed_methods = [e for e in csv_failed_methods
                          if _norm(e["name"]) not in all_timeout_norm]

    has_issue = (exit_code != 0 or failed > 0 or timed_out > 0 or oor > 0 or
                 bool(csv_timeout_methods) or bool(csv_failed_methods))

    meta = {
        "file": dfy_file,
        "exit_code": exit_code,
        "elapsed_ms": elapsed_ms,
        "timeout_setting": timeout_s,
        "verified": verified,
        "failed": failed,
        "timed_out": timed_out,
        "out_of_resource": oor,
        "has_issue": has_issue,
        "timeout_methods": csv_timeout_methods,
        "failed_methods": csv_failed_methods,
        "dafny_version": "4.11.0",
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return meta


def parse_method_name(raw: str) -> str:
    """Extract clean method/lemma name from Dafny CSV display name."""
    # Format: "Namespace.ClassName.MethodName (correctness)"
    raw = raw.strip()
    raw = re.sub(r'\s*\(.*?\)\s*$', '', raw)  # strip trailing (correctness)
    parts = raw.rsplit(".", 1)
    return parts[-1].strip() if parts else raw


# ── Main ────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",   required=True,  help="Directory or file of .dfy files")
    ap.add_argument("--output",  required=True,  help="Output directory for results")
    ap.add_argument("--timeout", type=int, default=10, help="Dafny --verification-time-limit (s)")
    ap.add_argument("--project", default="unknown", help="Project label")
    ap.add_argument("--commit",  default="", help="Git commit SHA")
    ap.add_argument("--dafny",   default="dafny", help="Dafny binary path")
    ap.add_argument("--max-files", type=int, default=0, help="Limit files (0=all)")
    ap.add_argument("--resume",  action="store_true", help="Skip already-done files")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    log_path     = os.path.join(args.output, "run.log")
    summary_path = os.path.join(args.output, "summary.csv")
    fail_path    = os.path.join(args.output, "failures.csv")

    # Collect .dfy files
    inp = Path(args.input)
    if inp.is_file():
        dfy_files = [str(inp)]
    else:
        dfy_files = sorted(str(p) for p in inp.rglob("*.dfy")
                           if "_fixed" not in p.name and "_test" not in p.name.lower())

    if args.max_files:
        dfy_files = dfy_files[:args.max_files]

    total = len(dfy_files)
    print(f"=== DafnyDiag Batch Verify ===")
    print(f"Project:  {args.project}  ({args.commit[:8] if args.commit else 'no-sha'})")
    print(f"Input:    {args.input}")
    print(f"Output:   {args.output}")
    print(f"Timeout:  {args.timeout}s per VC")
    print(f"Files:    {total}")
    print()

    summary_rows = []
    failure_rows = []
    total_timeout_methods = 0
    total_failed_methods  = 0

    with open(log_path, "w") as logf:
        logf.write(f"# DafnyDiag batch run  project={args.project}  "
                   f"commit={args.commit}  timeout={args.timeout}s\n")
        logf.write(f"# started: {datetime.now().isoformat()}\n\n")

        for i, dfy_file in enumerate(dfy_files, 1):
            basename = Path(dfy_file).stem
            rel_path = os.path.relpath(dfy_file, args.input)
            out_dir  = os.path.join(args.output, rel_path.replace(os.sep, "__"))

            # Resume: skip if meta.json exists
            if args.resume and os.path.exists(os.path.join(out_dir, "meta.json")):
                print(f"[{i:3d}/{total}] SKIP (resume)  {rel_path}")
                # Still read meta for summary
                with open(os.path.join(out_dir, "meta.json")) as f:
                    meta = json.load(f)
            else:
                print(f"[{i:3d}/{total}] {rel_path} ...", end=" ", flush=True)
                meta = run_dafny(dfy_file, out_dir, args.timeout, args.dafny)
                status = "TIMEOUT" if meta["timed_out"] > 0 else \
                         "FAIL"    if meta["failed"] > 0 else \
                         "PASS"    if meta["exit_code"] == 0 else "ERROR"
                print(f"{status}  "
                      f"v={meta['verified']} f={meta['failed']} t={meta['timed_out']}  "
                      f"({meta['elapsed_ms']}ms)")
                logf.write(f"[{i}/{total}] {rel_path}  status={status}  "
                           f"v={meta['verified']} f={meta['failed']} t={meta['timed_out']}  "
                           f"elapsed={meta['elapsed_ms']}ms\n")

            # Summary row
            summary_rows.append({
                "project": args.project,
                "commit":  args.commit[:8] if args.commit else "",
                "relative_path": rel_path,
                "dfy_file": dfy_file,
                "exit_code": meta["exit_code"],
                "verified":  meta["verified"],
                "failed":    meta["failed"],
                "timed_out": meta["timed_out"],
                "out_of_resource": meta.get("out_of_resource", 0),
                "has_issue": meta["has_issue"],
                "elapsed_ms": meta["elapsed_ms"],
                "timeout_setting": meta["timeout_setting"],
            })

            # Failure rows (one per failing/timeout method)
            for meth in meta.get("timeout_methods", []) + meta.get("failed_methods", []):
                failure_rows.append({
                    "project":      args.project,
                    "relative_path": rel_path,
                    "method_raw":   meth["name"],
                    "method_name":  parse_method_name(meth["name"]),
                    "outcome":      meth["outcome"],
                    "duration_ms":  meth.get("ms", ""),
                    "resources":    meth.get("resources", ""),
                    "timeout_setting": args.timeout,
                    "dfy_file":     dfy_file,
                })
                if meth["outcome"] in ("TimedOut", "OutOfResource"):
                    total_timeout_methods += 1
                else:
                    total_failed_methods += 1

        logf.write(f"\n# finished: {datetime.now().isoformat()}\n")
        logf.write(f"# total timeout methods: {total_timeout_methods}\n")
        logf.write(f"# total failed methods:  {total_failed_methods}\n")

    # Write summary.csv
    if summary_rows:
        fields = list(summary_rows[0].keys())
        with open(summary_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(summary_rows)

    # Write failures.csv
    if failure_rows:
        fields = list(failure_rows[0].keys())
        with open(fail_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(failure_rows)

    # Summary
    files_with_issues = sum(1 for r in summary_rows if r["has_issue"])
    print()
    print("=== Results ===")
    print(f"  Files processed:       {total}")
    print(f"  Files with issues:     {files_with_issues}")
    print(f"  Timeout methods:       {total_timeout_methods}")
    print(f"  Failed methods:        {total_failed_methods}")
    print(f"  Summary CSV:           {summary_path}")
    print(f"  Failures CSV:          {fail_path}")
    print(f"  Run log:               {log_path}")


if __name__ == "__main__":
    main()
