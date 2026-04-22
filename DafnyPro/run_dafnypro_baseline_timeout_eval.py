#!/usr/bin/env python3
"""
Batch evaluation runner: DafnyPro-style baseline on DafnyDiag timeout pool.

Matches Setting D defaults unless overridden:
  - max_attempts = 3
  - dafny timeout per method = 10s
  - pool = methods unresolved by Setting A (rule_status in {unresolved,skipped,apply_failed})

Outputs:
  results/<out>/
    per_sample.json
    per_sample.csv
    summary.json
    run.log
    cases/<sample>/... intermediate artifacts
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier
from DafnyPro.dafnypro_baseline import DafnyProBaselinePatcher


class GLMClient:
    BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

    def __init__(self, api_key: str, model: str = "glm-4-flash", max_tokens: int = 4096, temperature: float = 0.1):
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }).encode("utf-8")

        req = urllib.request.Request(
            self.BASE_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read())
        return body["choices"][0]["message"]["content"].strip()


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


MERGED_AUDIT = (
    "results/re_eval_20260414_timeouts_safe_rule_parallel_v2/"
    "merged/rq2_timeouts_per_sample_audit_merged.csv"
)

UNRESOLVED_STATUSES = {"unresolved", "skipped", "apply_failed"}


def load_target_samples(audit_csv: str, include_all: bool = False) -> list[dict]:
    rows = list(csv.DictReader(open(audit_csv, newline="")))
    if not include_all:
        rows = [r for r in rows if r["rule_status"] in UNRESOLVED_STATUSES]
    accessible = [r for r in rows if os.path.exists(r["dfy_file"])]
    return accessible


def _safe_name(sample: dict) -> str:
    key = sample.get("sample_key", sample.get("id", "unknown"))
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(key))[:80]


def _make_row(sample: dict, final_status: str, total_rounds: int, round_results: list[str], error: str, elapsed_s: float) -> dict:
    return {
        "id": sample["id"],
        "sample_key": sample["sample_key"],
        "project": sample["project"],
        "method_name": sample["method_name"],
        "method_qual": sample.get("method_qual", ""),
        "auto_diagnosis": sample.get("auto_diagnosis", ""),
        "rule_status": sample.get("rule_status", ""),
        "dafnypro_baseline_status": final_status,
        "total_rounds": total_rounds,
        "round_results": "|".join(round_results),
        "elapsed_s": round(elapsed_s, 1),
        "error": error,
    }


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    resolved = [r for r in rows if r["dafnypro_baseline_status"] == "resolved"]
    k = len(resolved)
    lo, hi = wilson_ci(k, n)
    by_proj = {}
    for proj, group in _groupby(rows, "project").items():
        kg = sum(1 for r in group if r["dafnypro_baseline_status"] == "resolved")
        ng = len(group)
        by_proj[proj] = {"resolved": kg, "total": ng, "rate": round(kg / ng, 4) if ng else 0}
    by_cat = {}
    for cat, group in _groupby(rows, "auto_diagnosis").items():
        kg = sum(1 for r in group if r["dafnypro_baseline_status"] == "resolved")
        ng = len(group)
        by_cat[cat] = {"resolved": kg, "total": ng, "rate": round(kg / ng, 4) if ng else 0}
    return {
        "n_samples": n,
        "n_resolved": k,
        "fix_rate": round(k / n, 4) if n else 0,
        "wilson_95ci": [round(lo, 4), round(hi, 4)],
        "by_project": by_proj,
        "by_category": by_cat,
        "status_counts": dict(Counter(r["dafnypro_baseline_status"] for r in rows)),
    }


def _groupby(rows: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r.get(key, ""), []).append(r)
    return out


def run_one_sample(sample: dict, llm: GLMClient, verifier: DafnyVerifier, output_dir: str,
                   max_attempts: int, max_syntax_rounds: int, verbose: bool,
                   mode: str = "adapted", allow_vcs_split: bool = True) -> dict:
    method_name = sample["method_name"]
    method_qual = sample.get("method_qual", method_name)
    dfy_file = sample["dfy_file"]

    work_dir = os.path.join(output_dir, "cases", _safe_name(sample))
    os.makedirs(work_dir, exist_ok=True)

    t0 = time.time()

    # Load baseline result (avoids re-running initial verification)
    file_result = None
    reeval_case_dir = sample.get("case_dir", "")
    orig_case_dir = ""

    meta_path = os.path.join(reeval_case_dir, "sample_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            orig_case_dir = meta.get("sample", {}).get("case_dir", "")
        except Exception:
            pass

    for candidate_dir in [orig_case_dir, reeval_case_dir]:
        if candidate_dir and os.path.exists(os.path.join(candidate_dir, "results.csv")):
            try:
                file_result = verifier.load_from_output_dir(dfy_file, candidate_dir)
                break
            except Exception:
                file_result = None

    if file_result is None:
        p1_dir = os.path.join(work_dir, "p1_baseline")
        try:
            file_result = verifier.verify_and_collect(dfy_file, p1_dir, try_export_boogie=False)
        except Exception as e:
            return _make_row(sample, "error", 0, [], str(e), time.time() - t0)

    failing = [
        m for m in file_result.timeout_methods
        if m.method_name == method_qual
        or m.method_name == method_name
        or m.method_name.endswith("." + method_name)
    ]
    if not failing:
        return _make_row(sample, "not_found", 0, [], "not in initial failing list", time.time() - t0)

    patcher = DafnyProBaselinePatcher(
        llm_client=llm,
        verifier=verifier,
        max_attempts=max_attempts,
        max_syntax_rounds=max_syntax_rounds,
        mode=mode,
        allow_vcs_split=allow_vcs_split,
        verbose=verbose,
    )

    try:
        result = patcher.repair(
            dfy_file=dfy_file,
            method_name=method_name,
            method_result=failing[0],
            output_dir=os.path.join(work_dir, "dafnypro_baseline"),
            method_qual=method_qual,
        )
    except Exception as e:
        return _make_row(sample, "error", 0, [], str(e), time.time() - t0)

    round_results = [r.result for r in result.rounds]
    final_status = "resolved" if result.final_status == "resolved" else "unresolved"
    return _make_row(sample, final_status, len(result.rounds), round_results, "", time.time() - t0)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="DafnyPro-style baseline on DafnyDiag timeout pool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  adapted   N=3, allow {:vcs_split_on_every_assert}.  Matches DafnyDiag Setting D
            attempt/time budget for direct comparison.  (default)
  faithful  N=10, forbid {:vcs_split_on_every_assert}.  Closer to the DafnyPro
            paper setup; --max-attempts and --timeout can still be overridden.
""",
    )
    ap.add_argument("--audit-csv", default=MERGED_AUDIT)
    ap.add_argument("--include-all", action="store_true")
    ap.add_argument("--output-dir", default="results/dafnypro_baseline_eval_v1")
    ap.add_argument("--api-key", default="", help="Zhipu API key (or set ZHIPU_API_KEY)")
    ap.add_argument("--model", default="glm-4-flash")
    ap.add_argument(
        "--mode", choices=("adapted", "faithful"), default="adapted",
        help="adapted=N3/vcs-split-allowed (Setting D budget); faithful=N10/no-vcs-split",
    )
    ap.add_argument(
        "--max-attempts", type=int, default=0,
        help="Override max attempts (0 = use mode default: adapted=3, faithful=10)",
    )
    ap.add_argument("--max-syntax-rounds", type=int, default=2)
    ap.add_argument(
        "--timeout", type=int, default=0,
        help="Dafny verification timeout per method in seconds (0 = use mode default: 10s)",
    )
    ap.add_argument(
        "--allow-vcs-split", action="store_true", default=None,
        help="Explicitly allow {:vcs_split_on_every_assert} (overrides mode default)",
    )
    ap.add_argument(
        "--no-vcs-split", dest="allow_vcs_split", action="store_false",
        help="Explicitly forbid {:vcs_split_on_every_assert} (overrides mode default)",
    )
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    # Apply mode defaults (CLI overrides take precedence when non-zero / explicitly set).
    mode = args.mode
    MODE_DEFAULTS = {
        "adapted":  {"max_attempts": 3,  "timeout": 10, "allow_vcs_split": True},
        "faithful": {"max_attempts": 10, "timeout": 10, "allow_vcs_split": False},
    }
    defaults = MODE_DEFAULTS[mode]
    max_attempts   = args.max_attempts or defaults["max_attempts"]
    timeout        = args.timeout      or defaults["timeout"]
    allow_vcs_split = defaults["allow_vcs_split"] if args.allow_vcs_split is None \
                      else args.allow_vcs_split

    api_key = args.api_key or os.environ.get("ZHIPU_API_KEY", "")
    if not api_key:
        print("ERROR: provide --api-key or set ZHIPU_API_KEY", file=sys.stderr)
        return 2

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "run.log")
    per_sample_path = os.path.join(args.output_dir, "per_sample.json")
    summary_path = os.path.join(args.output_dir, "summary.json")
    csv_path = os.path.join(args.output_dir, "per_sample.csv")

    samples = load_target_samples(args.audit_csv, include_all=args.include_all)
    if args.max_samples:
        samples = samples[: args.max_samples]

    done_keys: set[str] = set()
    completed_rows: list[dict] = []
    if args.resume and os.path.exists(per_sample_path):
        with open(per_sample_path) as f:
            completed_rows = json.load(f)
        done_keys = {r["sample_key"] for r in completed_rows}

    remaining = [s for s in samples if s["sample_key"] not in done_keys]

    llm = GLMClient(api_key=api_key, model=args.model)
    verifier = DafnyVerifier(timeout_seconds=timeout, cores=2)

    total = len(samples)
    print("=== DafnyPro baseline timeout eval ===")
    print(f"Samples:       {total} ({len(remaining)} remaining)")
    print(f"Model:         {args.model}")
    print(f"Mode:          {mode}")
    print(f"max_attempts:  {max_attempts}")
    print(f"timeout:       {timeout}s")
    print(f"allow_vcs_split: {allow_vcs_split}")
    print(f"Output:        {args.output_dir}")
    print(f"Started:       {datetime.now().isoformat()}")
    print()

    with open(log_path, "a") as logf:
        logf.write(f"\n# run started {datetime.now().isoformat()}\n")
        logf.write(
            f"# total={total} remaining={len(remaining)} model={args.model} "
            f"mode={mode} max_attempts={max_attempts} timeout={timeout}s "
            f"allow_vcs_split={allow_vcs_split}\n"
        )
        logf.flush()

        for i, sample in enumerate(remaining, 1):
            done_so_far = len(completed_rows)
            print(f"[{done_so_far + 1:3d}/{total}] {sample['project']} / {sample['method_name']}", flush=True)
            row = run_one_sample(
                sample, llm, verifier, args.output_dir,
                max_attempts, args.max_syntax_rounds, args.verbose,
                mode=mode, allow_vcs_split=allow_vcs_split,
            )
            completed_rows.append(row)

            status = row["dafnypro_baseline_status"]
            mark = "✓" if status == "resolved" else ("!" if status == "error" else "✗")
            print(f"  {mark} {status}  rounds={row['total_rounds']}  {row['elapsed_s']}s  [{row['round_results']}]")

            logf.write(f"[{done_so_far + 1}/{total}] {sample['sample_key']} -> {status} ({row['elapsed_s']}s)\n")
            logf.flush()

            with open(per_sample_path, "w") as f:
                json.dump(completed_rows, f, indent=2, ensure_ascii=False)

    agg = aggregate(completed_rows)
    agg["model"] = args.model
    agg["mode"] = mode
    agg["timestamp"] = datetime.now().isoformat()
    agg["max_attempts"] = max_attempts
    agg["max_syntax_rounds"] = args.max_syntax_rounds
    agg["dafny_timeout_s"] = timeout
    agg["allow_vcs_split"] = allow_vcs_split

    with open(summary_path, "w") as f:
        json.dump(agg, f, indent=2)

    if completed_rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(completed_rows[0].keys()))
            w.writeheader()
            w.writerows(completed_rows)

    print()
    print("=" * 50)
    print("DAFNYPRO BASELINE RESULTS")
    print("=" * 50)
    print(f"  Samples:   {agg['n_samples']}")
    print(f"  Resolved:  {agg['n_resolved']}")
    print(f"  Fix rate:  {agg['fix_rate']:.1%} (Wilson 95% CI: [{agg['wilson_95ci'][0]:.1%}, {agg['wilson_95ci'][1]:.1%}])")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

