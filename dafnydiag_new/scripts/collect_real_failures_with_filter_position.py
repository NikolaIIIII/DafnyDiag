#!/usr/bin/env python3
"""
Collect real timeout/failed samples from a dfyconfig-based project using --filter-position.

Why:
  Some real Dafny projects (e.g., DafnyStandardLibraries) rely on a project context
  (dfyconfig.toml) for module resolution. Verifying individual .dfy files directly
  can fail with resolution/type errors. This collector verifies the project config
  and filters verification to one source file at a time, preserving a per-file
  mapping for failures.

Outputs:
  <output>/run.log
  <output>/summary.csv        one row per source file verified
  <output>/failures.csv       one row per failing method (timeout/failed/oor)
  <output>/<relpath__/...>/   per-file DafnyVerifier output (results.csv, results.txt, boogie.bpl, solver.smt2*)

Usage example (Dafny stdlib):
  cd /path/to/DafnyDiag-artifact
  python3 scripts/collect_real_failures_with_filter_position.py \
      --project dafny-stdlib \
      --commit  "" \
      --input-dir benchmarks/real_projects/dafny-stdlib/Source/DafnyStandardLibraries/src/Std \
      --verify-target benchmarks/real_projects/dafny-stdlib/Source/DafnyStandardLibraries/src/Std/dfyconfig.toml \
      --timeout 3 \
      --output benchmarks/real_results/dafny-stdlib-3s-filterpos \
      --max-files 60 \
      --max-failures 60 \
      --resume
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier
from dafnydiag.extractor import MultiLayerFeatureExtractor
from dafnydiag.diagnoser import TimeoutDiagnoser


def parse_method_suffix(raw: str) -> str:
    """Extract short method name suffix from 'Module.Type.Method'."""
    raw = (raw or "").strip()
    raw = raw.rsplit(".", 1)[-1]
    return raw.strip()


def _read_existing_csv_rows(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def _append_csv_row(path: str, fieldnames: list[str], row: dict) -> None:
    """
    Append one row to a CSV. If the file doesn't exist yet, write header first.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--commit", default="")
    ap.add_argument("--input-dir", required=True, help="Directory of .dfy files to iterate")
    ap.add_argument("--verify-target", required=True, help="dfyconfig.toml (or .dfy) to pass to `dafny verify`")
    ap.add_argument("--output", required=True, help="Output directory")
    ap.add_argument("--timeout", type=int, default=3)
    ap.add_argument("--use-resource-limit", action="store_true",
                    help="Use --resource-limit instead of --verification-time-limit (collect OutOfResource samples)")
    ap.add_argument("--resource-limit", type=int, default=50_000,
                    help="Resource limit used when --use-resource-limit is set")
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--export-boogie", action="store_true",
                    help="Export Boogie/SMT2 logs (slower, larger output)")
    ap.add_argument("--include", action="append", default=[],
                    help="Only keep .dfy files whose path contains this substring (repeatable)")
    ap.add_argument("--max-files", type=int, default=0, help="0=all")
    ap.add_argument("--max-failures", type=int, default=0, help="0=all")
    ap.add_argument("--stop-after-timeouts", type=int, default=0,
                    help="Stop after collecting N TimedOut/OutOfResource methods (0=disabled)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    input_dir = os.path.abspath(args.input_dir)
    verify_target = os.path.abspath(args.verify_target)
    os.makedirs(args.output, exist_ok=True)

    run_log_path = os.path.join(args.output, "run.log")
    summary_path = os.path.join(args.output, "summary.csv")
    failures_path = os.path.join(args.output, "failures.csv")

    verifier = DafnyVerifier(
        timeout_seconds=args.timeout,
        cores=args.cores,
        use_resource_limit=bool(args.use_resource_limit),
        resource_limit=int(args.resource_limit),
    )
    extractor = MultiLayerFeatureExtractor()
    diagnoser = TimeoutDiagnoser()

    dfy_files = sorted(str(p) for p in Path(input_dir).rglob("*.dfy"))
    if args.include:
        keep = []
        for p in dfy_files:
            if any(token in p for token in args.include):
                keep.append(p)
        dfy_files = keep
    if args.max_files:
        dfy_files = dfy_files[:args.max_files]

    # In resume mode, keep any previously written rows and avoid duplicates.
    summary_rows_existing = _read_existing_csv_rows(summary_path) if args.resume else []
    failure_rows_existing = _read_existing_csv_rows(failures_path) if args.resume else []
    seen_summary = {(r.get("relative_path") or "").strip() for r in summary_rows_existing}
    seen_failure = {
        (
            (r.get("relative_path") or "").strip(),
            (r.get("method_qual") or "").strip(),
            (r.get("timeout_setting") or "").strip(),
        )
        for r in failure_rows_existing
    }

    failures_seen = 0
    timeouts_seen = 0

    with open(run_log_path, "w") as logf:
        logf.write(f"# collect_real_failures_with_filter_position\n")
        logf.write(f"# started: {datetime.now().isoformat()}\n")
        logf.write(f"# project={args.project} commit={args.commit} timeout={args.timeout}s cores={args.cores}\n")
        logf.write(f"# use_resource_limit={bool(args.use_resource_limit)} resource_limit={int(args.resource_limit)}\n")
        logf.write(f"# input_dir={input_dir}\n")
        logf.write(f"# verify_target={verify_target}\n\n")

        total = len(dfy_files)
        for idx, dfy_file in enumerate(dfy_files, 1):
            rel_path = os.path.relpath(dfy_file, input_dir).replace(os.sep, "/")
            out_dir = os.path.join(args.output, rel_path.replace("/", "__"))
            meta_path = os.path.join(out_dir, "meta.json")

            file_result = None
            if args.resume and os.path.exists(meta_path):
                try:
                    with open(meta_path) as f:
                        meta = json.load(f)
                except Exception:
                    meta = {}
                try:
                    file_result = verifier.load_from_output_dir(verify_target, out_dir)
                except Exception:
                    file_result = None
            else:
                os.makedirs(out_dir, exist_ok=True)
                t0 = time.time()
                file_result = verifier.verify_and_collect(
                    verify_target,
                    out_dir,
                    extra_args=["--filter-position", rel_path],
                    try_export_boogie=args.export_boogie,
                )
                elapsed_s = round(time.time() - t0, 2)

                meta = {
                    "project": args.project,
                    "commit": args.commit,
                    "input_dir": input_dir,
                    "verify_target": verify_target,
                    "filtered_file": dfy_file,
                    "filter_position": rel_path,
                    "timeout_setting": args.timeout,
                    "use_resource_limit": bool(args.use_resource_limit),
                    "resource_limit": int(args.resource_limit),
                    "elapsed_s": elapsed_s,
                    "exit_code": file_result.exit_code,
                    "total_verified": file_result.total_verified,
                    "total_errors": file_result.total_errors,
                    "total_out_of_resource": file_result.total_out_of_resource,
                    "dafny_version": file_result.dafny_version,
                    "n_methods": len(file_result.methods),
                    "n_fail_methods": len(file_result.timeout_methods),
                }
                with open(meta_path, "w") as f:
                    json.dump(meta, f, indent=2)

            # Summarize per file
            summary_row = {
                "project": args.project,
                "commit": args.commit,
                "relative_path": rel_path,
                "dfy_file": dfy_file,
                "verify_target": verify_target,
                "timeout_setting": args.timeout,
                "use_resource_limit": bool(args.use_resource_limit),
                "resource_limit": int(args.resource_limit) if args.use_resource_limit else "",
                "exit_code": meta.get("exit_code", ""),
                "total_verified": meta.get("total_verified", ""),
                "total_errors": meta.get("total_errors", ""),
                "total_out_of_resource": meta.get("total_out_of_resource", ""),
                "n_methods": meta.get("n_methods", ""),
                "n_fail_methods": meta.get("n_fail_methods", ""),
                "elapsed_s": meta.get("elapsed_s", ""),
            }
            if rel_path not in seen_summary:
                _append_csv_row(summary_path, list(summary_row.keys()), summary_row)
                seen_summary.add(rel_path)

            # Extract failing methods from DafnyVerifier outputs
            if file_result:
                for m in file_result.timeout_methods:
                    feats = extractor.extract_all(dfy_file, m, file_result)
                    diags = diagnoser.diagnose(feats)
                    top = diags[0]
                    failure_row = {
                        "project": args.project,
                        "commit": args.commit,
                        "relative_path": rel_path,
                        # Keep both qualified + suffix names for reproducible evaluation.
                        "method_qual": m.method_name,
                        "method_name": parse_method_suffix(m.method_name),
                        "method_raw": f"{m.method_name} ({m.vc_type})",
                        "outcome": m.outcome,
                        "duration_ms": int(m.duration_ms),
                        "resources": int(m.resource_count),
                        "timeout_setting": args.timeout,
                        "use_resource_limit": bool(args.use_resource_limit),
                        "resource_limit": int(args.resource_limit) if args.use_resource_limit else "",
                        "dfy_file": dfy_file,
                        "verify_target": verify_target,
                        "case_dir": os.path.abspath(out_dir),
                        "auto_diagnosis": top.category,
                        "auto_confidence": round(top.confidence, 3),
                        "auto_evidence": " | ".join(top.evidence[:3]),
                    }
                    fkey = (rel_path, m.method_name, str(args.timeout))
                    if fkey not in seen_failure:
                        _append_csv_row(failures_path, list(failure_row.keys()), failure_row)
                        seen_failure.add(fkey)

                    if m.outcome in ("TimedOut", "OutOfResource"):
                        timeouts_seen += 1

                    failures_seen += 1
                    if args.max_failures and failures_seen >= args.max_failures:
                        break
                    if args.stop_after_timeouts and timeouts_seen >= args.stop_after_timeouts:
                        break

            if args.max_failures and failures_seen >= args.max_failures:
                logf.write(f"Reached max_failures={args.max_failures}, stopping.\n")
                break
            if args.stop_after_timeouts and timeouts_seen >= args.stop_after_timeouts:
                logf.write(f"Reached stop_after_timeouts={args.stop_after_timeouts}, stopping.\n")
                break

            if idx % 10 == 0 or idx == total:
                logf.write(f"[{idx}/{total}] {rel_path} failures_seen={failures_seen} timeouts_seen={timeouts_seen}\n")

    print(f"Summary:  {summary_path}")
    print(f"Failures: {failures_path}")
    # Re-read failures.csv for accurate count (resume/append mode).
    all_failures = _read_existing_csv_rows(failures_path)
    print(f"Total failing methods collected: {len(all_failures)}")


if __name__ == "__main__":
    main()
