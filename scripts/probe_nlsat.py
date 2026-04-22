"""
Probe nl_sat (smt.arith.solver=6) on unresolved dafny-libraries
NonlinearArithmetic methods.

The first pass preserves the historical per-file probe. The second pass
verifies each target method with --filter-symbol and records method-level
evidence in results/probe_nlsat_results.json.
"""

import csv
import json
import subprocess
import sys
import os
import re
import tempfile
import time
from collections import defaultdict

DAFNY = os.path.expanduser("~/.dotnet/tools/dafny")
TIMEOUT_S = 3
BENCHMARK_ROOT = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "real_projects")
NL_SAT_ARGS = ["--boogie", "/proverOpt:O:smt.arith.solver=6"]
RESULTS_JSON = os.path.join(
    os.path.dirname(__file__), "..", "results", "probe_nlsat_results.json"
)


def run_dafny(dfy_file: str, extra_args: list, wall_timeout: int = 30) -> dict:
    cmd = [
        DAFNY, "verify",
        f"--verification-time-limit:{TIMEOUT_S}",
        "--allow-warnings",
    ] + extra_args + [dfy_file]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=wall_timeout)
        elapsed = time.time() - t0
        stdout = r.stdout
        # Count verified / timed-out / error
        verified = stdout.count("verified") - stdout.count("not verified")
        timed_out = "timed out" in stdout.lower() or "time out" in stdout.lower()
        errors = r.returncode not in (0, 4)
        return {
            "exit": r.returncode,
            "elapsed": round(elapsed, 2),
            "timed_out": timed_out,
            "stdout": stdout[:500],
        }
    except subprocess.TimeoutExpired:
        return {"exit": -1, "elapsed": wall_timeout, "timed_out": True, "stdout": ""}


def _method_from_display_name(display_name: str) -> str:
    name = (display_name or "").strip()
    if not name:
        return ""
    # Dafny CSV display names are usually fully qualified, sometimes with
    # correctness suffixes. Keep the suffix-based matcher conservative.
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name)
    name = name.rsplit(".", 1)[-1]
    return name


def run_dafny_method(dfy_file: str, method_name: str, extra_args: list,
                     wall_timeout: int = 30) -> dict:
    with tempfile.TemporaryDirectory(prefix="probe_nlsat_") as tdir:
        csv_log = os.path.join(tdir, "results.csv")
        cmd = [
            DAFNY, "verify",
            f"--verification-time-limit:{TIMEOUT_S}",
            "--allow-warnings",
            f"--filter-symbol:{method_name}",
            f"--log-format:csv;LogFileName={csv_log}",
        ] + extra_args + [dfy_file]

        t0 = time.time()
        wall_timeout_expired = False
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=wall_timeout)
            elapsed = time.time() - t0
            stdout = (proc.stdout or "") + "\n" + (proc.stderr or "")
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            wall_timeout_expired = True
            elapsed = wall_timeout
            stdout = ((exc.stdout or "") if isinstance(exc.stdout, str) else "")
            stdout += "\nwall-clock timeout"
            exit_code = -1

        rows = []
        if os.path.exists(csv_log):
            with open(csv_log, newline="") as f:
                rows = list(csv.DictReader(f))

    matched_rows = []
    for row in rows:
        display = row.get("TestResult.DisplayName") or ""
        if _method_from_display_name(display) == method_name or method_name in display:
            matched_rows.append({
                "display_name": display,
                "outcome": row.get("TestResult.Outcome") or "",
                "duration": row.get("TestResult.Duration") or "",
            })

    stdout_timeout = set(re.findall(
        r"Verification of '([^']+)' timed out", stdout, re.IGNORECASE
    ))
    stdout_oor = set(re.findall(
        r"Verification of '([^']+)'[^'\n]*out of resource", stdout, re.IGNORECASE
    ))
    stdout_bad = {
        name for name in stdout_timeout | stdout_oor
        if _method_from_display_name(name) == method_name or method_name in name
    }

    passed = sum(1 for r in matched_rows if r["outcome"] == "Passed")
    failed = sum(1 for r in matched_rows if r["outcome"] == "Failed")
    timed_out = sum(
        1 for r in matched_rows
        if r["outcome"] in ("TimedOut", "OutOfResource")
    )
    if stdout_bad and timed_out == 0:
        timed_out = 1
        failed = 0

    matched_any = bool(matched_rows) or bool(stdout_bad)
    if wall_timeout_expired:
        matched_any = True
        timed_out = max(timed_out, 1)
        failed = 0
    resolved = matched_any and failed == 0 and timed_out == 0 and passed > 0

    return {
        "command": cmd,
        "exit": exit_code,
        "elapsed": round(elapsed, 2),
        "matched_any": matched_any,
        "passed_count": passed,
        "failed_count": failed,
        "timed_out_count": timed_out,
        "resolved": resolved,
        "matched_rows": matched_rows,
        "stdout_head": stdout[:1000],
        "stdout_tail": stdout[-1000:],
    }


def main():
    # Load unresolved NIA methods from rq2_dafny_libraries audit
    audit_path = os.path.join(
        os.path.dirname(__file__), "..",
        "results", "rq2_dafny_libraries", "rq2_real_projects_per_sample_audit.csv"
    )
    with open(audit_path) as f:
        rows = list(csv.DictReader(f))

    nia_unresolved = [
        r for r in rows
        if "dafny-libraries" in r.get("project", "")
        and "NonlinearArithmetic" in r.get("relative_path", "")
        and r.get("z3_status") == "unresolved"
    ]

    # Deduplicate by dfy file (run per-file, not per-method)
    files_seen = {}
    for r in nia_unresolved:
        rel = r["relative_path"]
        dfy_path = os.path.join(BENCHMARK_ROOT, "dafny-libraries", rel)
        if not os.path.isfile(dfy_path):
            continue
        if rel not in files_seen:
            files_seen[rel] = {"path": dfy_path, "methods": []}
        files_seen[rel]["methods"].append(r["method_name"])

    print(f"Files with unresolved NIA methods: {len(files_seen)}")
    print(f"Total unresolved NIA methods: {sum(len(v['methods']) for v in files_seen.values())}")
    print()

    file_results = []
    for i, (rel, info) in enumerate(sorted(files_seen.items())):
        dfy = info["path"]
        methods = info["methods"]
        print(f"[{i+1}/{len(files_seen)}] {rel} ({len(methods)} methods)")

        # Baseline
        base = run_dafny(dfy, [], wall_timeout=TIMEOUT_S * 3 + 10)
        base_pass = base["exit"] == 0

        # nl_sat
        nl = run_dafny(dfy, NL_SAT_ARGS, wall_timeout=TIMEOUT_S * 3 + 10)
        nl_pass = nl["exit"] == 0

        status = "RESOLVED" if (nl_pass and not base_pass) else ("ALREADY_PASS" if base_pass else "FAIL")
        print(f"  baseline exit={base['exit']} {base['elapsed']}s | nl_sat exit={nl['exit']} {nl['elapsed']}s => {status}")

        file_results.append({
            "relative_path": rel,
            "methods": methods,
            "baseline_exit": base["exit"],
            "baseline_elapsed": base["elapsed"],
            "nl_sat_exit": nl["exit"],
            "nl_sat_elapsed": nl["elapsed"],
            "status": status,
        })

    print()
    print("=" * 60)
    resolved = [r for r in file_results if r["status"] == "RESOLVED"]
    already  = [r for r in file_results if r["status"] == "ALREADY_PASS"]
    fail     = [r for r in file_results if r["status"] == "FAIL"]
    total_methods = sum(len(r["methods"]) for r in file_results)
    resolved_methods = sum(len(r["methods"]) for r in resolved)

    print(f"Files:   {len(file_results)} total | {len(resolved)} resolved | {len(fail)} fail")
    print(f"Methods: {total_methods} total | ~{resolved_methods} resolved by nl_sat")
    print()
    if resolved:
        print("Resolved by nl_sat:")
        for r in resolved:
            print(f"  {r['relative_path']}")
    else:
        print("nl_sat resolved 0 files.")

    print()
    print("Method-level nl_sat probe:")
    method_results = []
    for idx, row in enumerate(nia_unresolved, 1):
        rel = row["relative_path"]
        method_name = row["method_name"]
        dfy_path = os.path.join(BENCHMARK_ROOT, "dafny-libraries", rel)
        print(f"[{idx}/{len(nia_unresolved)}] {rel}::{method_name}")
        result = run_dafny_method(
            dfy_path,
            method_name,
            NL_SAT_ARGS,
            wall_timeout=TIMEOUT_S * 3 + 10,
        )
        status = "RESOLVED" if result["resolved"] else "FAIL"
        print(
            "  nl_sat "
            f"exit={result['exit']} matched={result['matched_any']} "
            f"passed={result['passed_count']} failed={result['failed_count']} "
            f"to={result['timed_out_count']} {result['elapsed']}s => {status}"
        )
        method_results.append({
            "id": row.get("id", ""),
            "project": row.get("project", ""),
            "relative_path": rel,
            "method_name": method_name,
            "original_outcome": row.get("original_outcome", ""),
            "manual_diagnosis": row.get("manual_diagnosis", ""),
            "auto_diagnosis": row.get("auto_diagnosis", ""),
            "audit_z3_status": row.get("z3_status", ""),
            "audit_z3_strategy": row.get("z3_strategy", ""),
            "nl_sat": result,
        })

    method_resolved = [r for r in method_results if r["nl_sat"]["resolved"]]
    method_unmatched = [r for r in method_results if not r["nl_sat"]["matched_any"]]
    artifact = {
        "probe": "dafny-libraries NonlinearArithmetic nl_sat",
        "dafny": DAFNY,
        "verification_time_limit_s": TIMEOUT_S,
        "solver_option": " ".join(NL_SAT_ARGS),
        "audit_source": audit_path,
        "file_level": {
            "total_files": len(file_results),
            "resolved_files": len(resolved),
            "failed_files": len(fail),
            "already_pass_files": len(already),
            "results": file_results,
        },
        "method_level": {
            "total_methods": len(method_results),
            "resolved_methods": len(method_resolved),
            "unmatched_methods": len(method_unmatched),
            "results": method_results,
        },
    }
    os.makedirs(os.path.dirname(RESULTS_JSON), exist_ok=True)
    with open(RESULTS_JSON, "w") as f:
        json.dump(artifact, f, indent=2)

    print()
    print("=" * 60)
    print(
        f"Method-level: {len(method_results)} total | "
        f"{len(method_resolved)} resolved by nl_sat | "
        f"{len(method_unmatched)} unmatched"
    )
    print(f"Wrote {RESULTS_JSON}")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    main()
