#!/usr/bin/env python3
"""
Reprocess existing benchmarks/real_results/<run>/ directories to correct
TimedOut classification.

Problem:
  Dafny 4.x --log-format:csv often emits an *empty* CSV (header only) when a
  method verification times out.  batch_verify.py therefore classified these
  methods as "Failed" (no CSV rows → nothing in csv_timeout_methods).
  However, the stdout.txt file always contains lines like:
    "<file>(...): Error: Verification of '<Name>' timed out after N seconds."

Fix applied here:
  1. For every per-file subdir in a run, read stdout.txt and regex-extract
     timed-out method display-names.
  2. Compare against the existing failures.csv; reclassify "Failed → TimedOut"
     where the method name matches a stdout timeout line.
  3. Write corrected failures.csv and a diff summary.

Usage:
    python3 scripts/reprocess_timeouts.py \
        --run-dirs benchmarks/real_results/daisy-nfsd-1s \
                   benchmarks/real_results/dafny-vmc-1s-filterpos \
        --output   results/reprocessed_failures.csv \
        --dry-run
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path


# ── Helpers ─────────────────────────────────────────────────────────

_TIMEOUT_RE = re.compile(
    r"Verification of '([^']+)' timed out",
    re.IGNORECASE,
)
_OOR_RE = re.compile(
    r"Verification of '([^']+)'[^'\n]*out of resource",
    re.IGNORECASE,
)


def stdout_timed_out_names(stdout_path: str) -> dict[str, str]:
    """Return {display_name: outcome} for methods that timed out or went OOR."""
    if not os.path.exists(stdout_path):
        return {}
    try:
        txt = open(stdout_path).read()
    except Exception:
        return {}
    result = {}
    for m in _TIMEOUT_RE.finditer(txt):
        result[m.group(1)] = "TimedOut"
    for m in _OOR_RE.finditer(txt):
        n = m.group(1)
        if n not in result:
            result[n] = "OutOfResource"
    return result


def parse_method_name(raw: str) -> str:
    """Strip namespace prefix and trailing '(correctness)' etc."""
    raw = re.sub(r'\s*\(.*?\)\s*$', '', raw.strip())
    parts = raw.rsplit(".", 1)
    return parts[-1].strip() if parts else raw


def process_run_dir(run_dir: str, project_override: str = "") -> list[dict]:
    """
    Walk all per-file subdirs in run_dir, read stdout.txt, and return
    a list of corrected failure dicts (with outcome=TimedOut/OutOfResource
    where appropriate).
    """
    run_dir = Path(run_dir)
    failures_csv = run_dir / "failures.csv"

    # Load existing failures if present
    existing = []
    fieldnames = []
    if failures_csv.exists():
        rows = list(csv.DictReader(open(failures_csv)))
        if rows:
            fieldnames = list(rows[0].keys())
            existing = rows

    # Build lookup: multiple keys -> row
    # Dafny stdout omits the trailing " (correctness)" suffix that CSV includes.
    # We index by: method_raw  /  method_name  /  method_raw-without-suffix
    def _strip_suffix(s: str) -> str:
        return re.sub(r'\s*\([^)]*\)\s*$', '', s).strip()

    existing_by_raw: dict[str, dict] = {}
    for r in existing:
        raw  = r.get("method_raw", "")
        name = r.get("method_name", "")
        for key in (raw, name, _strip_suffix(raw), parse_method_name(raw)):
            if key and key not in existing_by_raw:
                existing_by_raw[key] = r

    # Walk subdirs for stdout.txt
    corrected = []
    reclassified = 0

    for sub in sorted(run_dir.iterdir()):
        if not sub.is_dir():
            continue
        stdout_path = sub / "stdout.txt"
        timed_out = stdout_timed_out_names(str(stdout_path))
        if not timed_out:
            continue

        # Load meta.json for file info
        meta_path = sub / "meta.json"
        meta = {}
        if meta_path.exists():
            try:
                meta = json.load(open(meta_path))
            except Exception:
                pass

        dfy_file = meta.get("file", "")
        timeout_setting = meta.get("timeout_setting", "")

        for display_name, outcome in timed_out.items():
            short_name = parse_method_name(display_name)
            # Look for matching row in existing failures using multiple key forms
            row = (existing_by_raw.get(display_name)
                   or existing_by_raw.get(_strip_suffix(display_name))
                   or existing_by_raw.get(short_name))
            if row:
                if row.get("outcome") == "Failed":
                    row = dict(row)
                    row["outcome"] = outcome
                    row["_reclassified"] = "yes"
                    reclassified += 1
            else:
                # New row: not in existing failures.csv (method might have been
                # previously omitted because CSV log was empty)
                row = {
                    "project": project_override or meta.get("project", run_dir.name),
                    "relative_path": "",
                    "method_raw": display_name,
                    "method_name": short_name,
                    "outcome": outcome,
                    "duration_ms": "",
                    "resources": "",
                    "timeout_setting": str(timeout_setting),
                    "dfy_file": dfy_file,
                    "_reclassified": "new",
                }
            corrected.append(row)

    # Also keep all existing rows that were NOT in the stdout-timed-out set
    # (i.e., genuine Failed rows that didn't time out)
    all_timeout_raw = set()
    for sub in run_dir.iterdir():
        if not sub.is_dir():
            continue
        stdout_path = sub / "stdout.txt"
        timed_out = stdout_timed_out_names(str(stdout_path))
        for n in timed_out:
            all_timeout_raw.add(n)
            all_timeout_raw.add(parse_method_name(n))

    for row in existing:
        raw = row.get("method_raw", row.get("method_name", ""))
        short = parse_method_name(raw)
        if raw not in all_timeout_raw and short not in all_timeout_raw:
            if not any(r.get("method_raw") == raw for r in corrected):
                corrected.append(row)

    print(f"  {run_dir.name}: {reclassified} reclassified, {len(corrected)} total")
    return corrected


def main():
    ap = argparse.ArgumentParser(description="Reprocess timeouts from existing stdout.txt files")
    ap.add_argument("--run-dirs", nargs="+", required=True, help="benchmarks/real_results/<run> directories")
    ap.add_argument("--output", default="results/reprocessed_failures.csv", help="Output CSV path")
    ap.add_argument("--dry-run", action="store_true", help="Print stats without writing")
    ap.add_argument("--project", default="", help="Override project name")
    args = ap.parse_args()

    all_rows = []
    seen_keys = set()

    for run_dir in args.run_dirs:
        print(f"\nProcessing: {run_dir}")
        rows = process_run_dir(run_dir, args.project)
        for r in rows:
            key = (r.get("method_raw", ""), r.get("dfy_file", ""), r.get("timeout_setting", ""))
            if key not in seen_keys:
                seen_keys.add(key)
                all_rows.append(r)

    timed_out = [r for r in all_rows if r.get("outcome") in ("TimedOut", "OutOfResource")]
    failed    = [r for r in all_rows if r.get("outcome") == "Failed"]
    print(f"\nTotal unique rows: {len(all_rows)}")
    print(f"  TimedOut/OOR: {len(timed_out)}")
    print(f"  Failed:       {len(failed)}")

    if args.dry_run:
        print("\n[dry-run] Not writing output.")
        return

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # Determine fieldnames
    all_keys = []
    for r in all_rows:
        for k in r:
            if k not in all_keys:
                all_keys.append(k)

    # Add id + sample_key columns
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "sample_key"] + all_keys, extrasaction="ignore")
        writer.writeheader()
        for i, r in enumerate(all_rows, 1):
            sample_key = f"{r.get('project','')}:{r.get('relative_path','')}:{r.get('method_name','')}:{r.get('timeout_setting','')}"
            writer.writerow({"id": i, "sample_key": sample_key, **r})

    print(f"\nWritten: {args.output}")


if __name__ == "__main__":
    main()
