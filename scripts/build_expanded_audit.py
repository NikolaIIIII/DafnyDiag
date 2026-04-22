#!/usr/bin/env python3
"""
Build an expanded per-sample audit CSV from the merged failures dataset.

For each TimedOut sample:
1. Run auto-diagnosis (rule-based diagnoser)
2. Run z3_tuning baseline (--isolate-assertions + resource limit)
3. Run rule_only repair
4. Mark llm_direct and dafnydiag_full as "pending" if ANTHROPIC_API_KEY not set

Usage:
    python3 scripts/build_expanded_audit.py \
        --failures results/merged_failures_dataset.csv \
        --output   results/rq2_expanded_per_sample_audit.csv \
        --timeout-setting 2 \
        --n-samples 200  # limit for testing
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# ── project root ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dafnydiag.diagnoser import TimeoutDiagnoser
from dafnydiag.suggester import AnnotationSuggester
from dafnydiag.validator import SuggestionValidator


def dafny_bin():
    return "dafny"


def z3_path():
    import shutil
    return shutil.which("z3") or "z3"


def find_dfy_file(project: str, relative_path: str) -> Path | None:
    """Find the .dfy file for a given project + relative path."""
    candidates = [
        ROOT / "benchmarks" / "real_projects" / project / relative_path,
        ROOT / "benchmarks" / "real_projects" / project / "src" / relative_path,
        ROOT / "benchmarks" / "real_projects" / project / "Source" / relative_path,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def run_z3_tuning(dfy_file: Path, method: str, timeout: int) -> dict:
    """
    Run z3_tuning baseline: try --isolate-assertions at doubled timeout.
    Returns dict with status ('resolved'/'unresolved'), strategy used.
    """
    strategies = [
        ("isolate_assertions", ["--isolate-assertions"]),
        ("resource_limit",     ["--resource-limit", "200000000"]),
        ("both",               ["--isolate-assertions", "--resource-limit", "200000000"]),
    ]
    for name, extra_args in strategies:
        cmd = [
            dafny_bin(), "verify",
            "--solver-path", z3_path(),
            "--verification-time-limit", str(timeout * 3),
            "--filter-symbol", method,
        ] + extra_args + [str(dfy_file)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout * 3 + 10)
            out = r.stdout + r.stderr
            if "0 errors" in out and "verified" in out.lower():
                return {"status": "resolved", "strategy": name}
            if "timed out" in out.lower():
                continue
        except subprocess.TimeoutExpired:
            pass
    return {"status": "unresolved", "strategy": "none"}


def run_rule_repair(dfy_file: Path, method: str, timeout: int,
                    diagnosis: str, max_rounds: int = 3) -> dict:
    """
    Run rule_only repair pipeline (no LLM).
    Returns dict with final_status, total_rounds, round_details.
    """
    src = dfy_file.read_text(encoding="utf-8")
    suggester = Suggester()
    validator = Validator()

    rounds = []
    current_src = src
    for rnd in range(1, max_rounds + 1):
        suggestions = suggester.suggest(current_src, method, diagnosis)
        if not suggestions:
            rounds.append(f"r{rnd}:no_suggestions")
            break

        applied = False
        for sug in suggestions:
            result = validator.apply(current_src, method, sug)
            if result is None:
                continue
            new_src, annotation_desc = result
            # Verify the new source
            with tempfile.NamedTemporaryFile(suffix=".dfy", mode="w",
                                            delete=False, encoding="utf-8") as tf:
                tf.write(new_src)
                tmppath = tf.name
            try:
                cmd = [
                    dafny_bin(), "verify",
                    "--solver-path", z3_path(),
                    "--verification-time-limit", str(timeout * 2),
                    "--filter-symbol", method,
                    tmppath,
                ]
                r = subprocess.run(cmd, capture_output=True, text=True,
                                   timeout=timeout * 2 + 10)
                out = r.stdout + r.stderr
                if "0 errors" in out and "verified" in out.lower():
                    rounds.append(f"r{rnd}:{annotation_desc}→passed")
                    return {
                        "final_status": "resolved",
                        "total_rounds": rnd,
                        "new_errors": False,
                        "round_detail": " | ".join(rounds),
                    }
                elif "timed out" in out.lower():
                    rounds.append(f"r{rnd}:{annotation_desc}→still_timedout")
                else:
                    rounds.append(f"r{rnd}:{annotation_desc}→still_failed")
                current_src = new_src
                applied = True
            except subprocess.TimeoutExpired:
                rounds.append(f"r{rnd}:{annotation_desc}→timeout_expired")
            finally:
                os.unlink(tmppath)
            break  # try first valid suggestion only

        if not applied:
            rounds.append(f"r{rnd}:apply_failed")
            break

    return {
        "final_status": "unresolved",
        "total_rounds": len(rounds),
        "new_errors": False,
        "round_detail": " | ".join(rounds),
    }


def auto_diagnose(dfy_file: Path, method: str, src: str) -> tuple[str, float]:
    """Run auto-diagnosis on source. Returns (category, confidence)."""
    diagnoser = Diagnoser()
    try:
        diag = diagnoser.diagnose(src, method)
        return diag.get("category", "unknown"), diag.get("confidence", 0.0)
    except Exception:
        return "unknown", 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--failures", default="results/merged_failures_dataset.csv")
    ap.add_argument("--output", default="results/rq2_expanded_per_sample_audit.csv")
    ap.add_argument("--timeout-setting", type=int, default=2)
    ap.add_argument("--n-samples", type=int, default=None,
                    help="Limit to first N TimedOut samples (for testing)")
    ap.add_argument("--resume", action="store_true",
                    help="Skip samples already in output CSV")
    args = ap.parse_args()

    # Load failures
    with open(args.failures, newline="") as f:
        failures = list(csv.DictReader(f))

    # Filter to TimedOut only
    timed_out = [r for r in failures if r.get("outcome", "") == "TimedOut"]
    print(f"TimedOut samples: {len(timed_out)}")

    if args.n_samples:
        timed_out = timed_out[:args.n_samples]
        print(f"  (limited to {args.n_samples})")

    # Load existing output for resume
    done_keys: set[str] = set()
    existing_rows: list[dict] = []
    if args.resume and Path(args.output).exists():
        with open(args.output, newline="") as f:
            existing_rows = list(csv.DictReader(f))
        done_keys = {
            (r["project"], r["method_raw"]) for r in existing_rows
        }
        print(f"  Resuming: {len(done_keys)} already done")

    has_llm = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())

    fieldnames = [
        "id", "project", "relative_path", "method_name", "method_raw",
        "original_outcome", "timeout_setting",
        "auto_diagnosis", "auto_confidence",
        "z3_status", "z3_strategy",
        "rule_status", "rule_rounds", "rule_new_errors", "rule_round_detail",
        "llm_direct_status", "dafnydiag_status",
        "note",
    ]

    outpath = Path(args.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    write_header = not (args.resume and outpath.exists())
    out_f = open(outpath, "a" if args.resume else "w", newline="")
    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
        # Write existing rows if resuming a fresh file
        for er in existing_rows:
            writer.writerow({k: er.get(k, "") for k in fieldnames})

    total_resolved_z3 = 0
    total_resolved_rule = 0

    for idx, row in enumerate(timed_out, start=1):
        project = row["project"]
        rel_path = row["relative_path"]
        method_raw = row.get("method_raw", row.get("method_name", ""))
        method_name = row.get("method_name", method_raw)

        key = (project, method_raw)
        if key in done_keys:
            continue

        dfy_file = find_dfy_file(project, rel_path)
        if dfy_file is None:
            note = f"dfy_file_not_found:{rel_path}"
            writer.writerow({
                "id": idx,
                "project": project,
                "relative_path": rel_path,
                "method_name": method_name,
                "method_raw": method_raw,
                "original_outcome": "TimedOut",
                "timeout_setting": args.timeout_setting,
                "auto_diagnosis": "unknown",
                "auto_confidence": 0.0,
                "z3_status": "skipped",
                "z3_strategy": "none",
                "rule_status": "skipped",
                "rule_rounds": 0,
                "rule_new_errors": False,
                "rule_round_detail": "",
                "llm_direct_status": "pending",
                "dafnydiag_status": "pending",
                "note": note,
            })
            out_f.flush()
            print(f"  [{idx}/{len(timed_out)}] {project}/{method_name}: FILE NOT FOUND")
            continue

        src = dfy_file.read_text(encoding="utf-8")

        # Auto-diagnose
        diag_cat, diag_conf = auto_diagnose(dfy_file, method_name, src)

        print(f"  [{idx}/{len(timed_out)}] {project}/{method_name} ({diag_cat})", end="", flush=True)

        # Z3 tuning
        z3_out = run_z3_tuning(dfy_file, method_name, args.timeout_setting)
        z3_resolved = z3_out["status"] == "resolved"
        if z3_resolved:
            total_resolved_z3 += 1
            print(f" z3=✓({z3_out['strategy']})", end="", flush=True)
        else:
            print(f" z3=✗", end="", flush=True)

        # Rule repair (skip Failed samples)
        rule_out = run_rule_repair(dfy_file, method_name, args.timeout_setting, diag_cat)
        rule_resolved = rule_out["final_status"] == "resolved"
        if rule_resolved:
            total_resolved_rule += 1
            print(f" rule=✓", flush=True)
        else:
            print(f" rule=✗", flush=True)

        writer.writerow({
            "id": idx,
            "project": project,
            "relative_path": rel_path,
            "method_name": method_name,
            "method_raw": method_raw,
            "original_outcome": "TimedOut",
            "timeout_setting": args.timeout_setting,
            "auto_diagnosis": diag_cat,
            "auto_confidence": round(diag_conf, 2),
            "z3_status": z3_out["status"],
            "z3_strategy": z3_out["strategy"],
            "rule_status": rule_out["final_status"],
            "rule_rounds": rule_out["total_rounds"],
            "rule_new_errors": rule_out["new_errors"],
            "rule_round_detail": rule_out["round_detail"],
            "llm_direct_status": "pending" if not has_llm else "not_run",
            "dafnydiag_status": "pending" if not has_llm else "not_run",
            "note": "",
        })
        out_f.flush()

    out_f.close()
    total = idx
    print(f"\n=== Summary ===")
    print(f"  Samples processed: {total}")
    print(f"  Z3 tuning resolved: {total_resolved_z3} / {total}  ({100*total_resolved_z3/total:.1f}%)")
    print(f"  Rule repair resolved: {total_resolved_rule} / {total}  ({100*total_resolved_rule/total:.1f}%)")
    print(f"  Written: {args.output}")


if __name__ == "__main__":
    main()
