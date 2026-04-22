#!/usr/bin/env python3
"""
Merge multiple benchmarks/real_results/<run>/ directories into a single CSV.

Goals:
  - Standardize outcome labels: TimedOut / OutOfResource / Failed
  - Prefer stdout/stderr timeout lines over Dafny CSV Outcome (Dafny 4.x often
    records timeouts as Failed in --log-format:csv)
  - Deduplicate by (project, commit, relative_path, method_qual, timeout_setting)
  - Make every row traceable to on-disk logs (paths included)

This script supports merging two run schemas:

  (A) "batch_verify.py"-style runs:
    - failures.csv columns include: project, relative_path, method_raw, method_name, outcome, timeout_setting, dfy_file
    - per-file case_dir: <run_dir>/<relative_path with '/' replaced by '__'> containing:
        stdout.txt, stderr.txt, results.csv, results.txt, meta.json

  (B) "collect_real_failures_with_filter_position.py"-style runs:
    - failures.csv columns include: project, commit, relative_path, method_qual, method_name, method_raw, outcome,
      timeout_setting, dfy_file, verify_target, case_dir
    - case_dir is an absolute path to a per-file directory containing the same logs:
        stdout.txt, stderr.txt, results.csv, results.txt, meta.json (and optionally boogie/smt2)

Usage:
  python3 scripts/merge_real_failures_runs.py \
    --run-dirs benchmarks/real_results/daisy-nfsd-1s \
              benchmarks/real_results/daisy-nfsd-2s \
              benchmarks/real_results/dafny-libraries-2s \
    --output results/real_failures_merged.csv
"""

import argparse
import csv
import os
import re
from pathlib import Path


_TIMEOUT_RE = re.compile(r"Verification of '([^']+)' timed out", re.IGNORECASE)
_OOR_RE = re.compile(r"Verification of '([^']+)'[^'\n]*out of resource", re.IGNORECASE)
_OOR_PAREN_RE = re.compile(r"Verification\s+out\s+of\s+resource\s*\(([^)]+)\)", re.IGNORECASE)


def parse_method_suffix(raw: str) -> str:
    raw = (raw or "").strip()
    raw = re.sub(r"\s*\(.*?\)\s*$", "", raw)  # strip trailing (correctness)
    parts = raw.rsplit(".", 1)
    return parts[-1].strip() if parts else raw


def parse_method_qual_and_vc(method_raw: str) -> tuple[str, str]:
    """
    Normalize various method_raw formats into (qualified_method_name, vc_type).

    Examples seen in logs:
      - "Bank.Bank.Transfer"
      - "Bank.Bank.Transfer (correctness)"
      - "LittleEndianNat.LemmaSeqAdd (correctness) (assertion batch 15)"

    If vc suffix is not present, vc_type is "".
    """
    raw = (method_raw or "").strip()
    if not raw:
        return "", ""

    vc_type = ""
    m = re.search(r"\((correctness|well-formedness)\)", raw)
    if m:
        vc_type = m.group(1).strip()
        raw = raw.replace(m.group(0), " ")

    # Strip isolate-assertions suffix if present.
    raw = re.sub(r"\(\s*assertion\s+batch\s+\d+\s*\)", " ", raw, flags=re.IGNORECASE)

    # Collapse whitespace.
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw, vc_type


def read_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def timeout_names_from_stdout(stdout_path: str) -> tuple[set[str], set[str]]:
    if not os.path.exists(stdout_path):
        return set(), set()
    try:
        txt = Path(stdout_path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return set(), set()
    to = {m.group(1).strip() for m in _TIMEOUT_RE.finditer(txt)}
    oor = {m.group(1).strip() for m in _OOR_RE.finditer(txt)}
    oor |= {m.group(1).strip() for m in _OOR_PAREN_RE.finditer(txt)}
    return to, oor


def normalize_outcome(outcome: str) -> str:
    o = (outcome or "").strip()
    if o in ("TimedOut", "Timeout"):
        return "TimedOut"
    if o in ("OutOfResource", "OutOfResources"):
        return "OutOfResource"
    if o in ("Passed", "Valid"):
        return "Passed"
    return "Failed"


def choose_better(existing: dict, candidate: dict) -> dict:
    """
    Prefer:
      1) TimedOut/OutOfResource over Failed
      2) rows with existing stdout/csv/text paths
    """
    rank = {"TimedOut": 3, "OutOfResource": 3, "Failed": 2, "Passed": 1, "": 0}
    e_rank = rank.get(existing.get("outcome", ""), 0)
    c_rank = rank.get(candidate.get("outcome", ""), 0)
    if c_rank != e_rank:
        return candidate if c_rank > e_rank else existing

    def has_logs(r: dict) -> int:
        score = 0
        for k in ("stdout_path", "stderr_path", "results_csv_path", "results_txt_path", "meta_path"):
            if r.get(k) and os.path.exists(r[k]):
                score += 1
        return score

    return candidate if has_logs(candidate) > has_logs(existing) else existing


def merge_runs(run_dirs: list[str], commit_overrides: dict[str, str]) -> list[dict]:
    merged_by_key: dict[tuple[str, str, str, str, str], dict] = {}

    for run_dir in run_dirs:
        run_dir = os.path.abspath(run_dir)
        failures_csv = os.path.join(run_dir, "failures.csv")
        if not os.path.exists(failures_csv):
            raise FileNotFoundError(f"missing failures.csv: {failures_csv}")

        rows = read_csv(failures_csv)
        if not rows:
            continue

        cols = set(rows[0].keys())
        is_filterpos = "case_dir" in cols and "verify_target" in cols and "method_qual" in cols
        is_batch = "method_raw" in cols and "relative_path" in cols and "timeout_setting" in cols and "project" in cols
        if not (is_filterpos or is_batch):
            raise ValueError(
                f"{failures_csv} has an unknown schema (cols={sorted(cols)})"
            )

        for r in rows:
            project = (r.get("project") or "").strip()
            rel = (r.get("relative_path") or "").strip().replace("\\", "/")
            timeout_setting = str(r.get("timeout_setting") or "").strip()
            commit = (r.get("commit") or "").strip() or commit_overrides.get(project, "")

            method_raw = (r.get("method_raw") or "").strip()
            method_qual = (r.get("method_qual") or "").strip()
            if not method_qual:
                method_qual, vc_type = parse_method_qual_and_vc(method_raw)
            else:
                _, vc_type = parse_method_qual_and_vc(method_raw)
            method_name = (r.get("method_name") or "").strip() or parse_method_suffix(method_qual or method_raw)
            method_name = parse_method_suffix(method_name)  # keep suffix for convenience

            if is_filterpos:
                case_dir = os.path.abspath((r.get("case_dir") or "").strip())
            else:
                case_dir = os.path.join(run_dir, rel.replace("/", "__"))
            stdout_path = os.path.join(case_dir, "stdout.txt")
            stderr_path = os.path.join(case_dir, "stderr.txt")
            results_csv_path = os.path.join(case_dir, "results.csv")
            results_txt_path = os.path.join(case_dir, "results.txt")
            meta_path = os.path.join(case_dir, "meta.json")

            outcome = normalize_outcome(r.get("outcome"))

            # Reclassify using stdout (authoritative)
            to, oor = timeout_names_from_stdout(stdout_path)
            if method_qual and method_qual in to:
                outcome = "TimedOut"
            elif method_qual and method_qual in oor:
                outcome = "OutOfResource"
            else:
                to_short = {parse_method_suffix(n) for n in to}
                oor_short = {parse_method_suffix(n) for n in oor}
                if method_name and method_name in to_short:
                    outcome = "TimedOut"
                elif method_name and method_name in oor_short:
                    outcome = "OutOfResource"

            key_method = method_qual or method_name
            sample_key = f"{project}:{commit}:{rel}:{key_method}:{timeout_setting}"
            key = (project, commit, rel, key_method, timeout_setting)

            out = {
                "sample_key": sample_key,
                "project": project,
                "commit": commit,
                "relative_path": rel,
                "method_qual": method_qual or "",
                "method_name": method_name,
                "method_raw": method_raw,
                "vc_type": vc_type,
                "outcome": outcome,
                "timeout_setting": timeout_setting,
                "dfy_file": (r.get("dfy_file") or "").strip(),
                "verify_target": (r.get("verify_target") or "").strip(),
                "source_run": os.path.basename(run_dir.rstrip("/")),
                "run_dir": run_dir,
                "case_dir": case_dir,
                "stdout_path": stdout_path,
                "stderr_path": stderr_path,
                "results_csv_path": results_csv_path,
                "results_txt_path": results_txt_path,
                "meta_path": meta_path,
            }

            if key not in merged_by_key:
                merged_by_key[key] = out
            else:
                merged_by_key[key] = choose_better(merged_by_key[key], out)

    # Stable id assignment
    rows = list(merged_by_key.values())
    rows.sort(key=lambda r: r["sample_key"])
    for i, r in enumerate(rows, 1):
        r["id"] = str(i)

    # Put id first
    final = []
    for r in rows:
        final.append({"id": r.pop("id"), **r})
    return final


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        raise ValueError("no rows to write")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge batch_verify real_results runs into a unified failures CSV")
    ap.add_argument("--run-dirs", nargs="+", required=True, help="benchmarks/real_results/<run> directories")
    ap.add_argument("--output", default="results/real_failures_merged.csv")
    ap.add_argument("--timeouts-only-output", default="results/real_timeouts_merged.csv",
                    help="Write a filtered CSV containing only TimedOut/OutOfResource rows")
    ap.add_argument("--commit", action="append", default=[],
                    help="Override commit per project as project=SHA (repeatable)")
    args = ap.parse_args()

    commit_overrides = {}
    for item in args.commit:
        if "=" not in item:
            raise ValueError("--commit must be project=SHA")
        p, sha = item.split("=", 1)
        commit_overrides[p.strip()] = sha.strip()

    merged = merge_runs(args.run_dirs, commit_overrides)
    write_csv(args.output, merged)

    timeouts_only = [r for r in merged if r["outcome"] in ("TimedOut", "OutOfResource")]
    if timeouts_only:
        write_csv(args.timeouts_only_output, timeouts_only)

    print(f"Wrote: {args.output} ({len(merged)} rows)")
    print(f"Wrote: {args.timeouts_only_output} ({len(timeouts_only)} rows)")


if __name__ == "__main__":
    main()
