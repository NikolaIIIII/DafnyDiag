#!/usr/bin/env python3
"""
scripts/run_llm_patch_eval.py — Setting D: LLM Patcher batch evaluation

Target samples: methods unresolved by Setting A (rule-based annotation repair),
loaded from the merged Setting A audit CSV.

LLM: GLM-4-Flash via Zhipu AI API (OpenAI-compatible, urllib fallback)

Output:
  results/llm_patch_eval/
    per_sample.json       — per-sample results
    per_sample.csv        — same, CSV format
    summary.json          — aggregate metrics (fix rate, Wilson CI, per-project/category)
    run.log               — progress log

Usage:
  cd /path/to/DafnyDiag-artifact
  export ZHIPU_API_KEY="<your-key>"
  python3 scripts/run_llm_patch_eval.py

  # or pass key directly:
  python3 scripts/run_llm_patch_eval.py --api-key "<your-key>"

  # dry run on first 5 samples:
  python3 scripts/run_llm_patch_eval.py --max-samples 5

  # resume interrupted run:
  python3 scripts/run_llm_patch_eval.py --resume
"""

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
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier
from dafnydiag.llm_patcher import LLMPatcher, LLMPatchResult


# ── GLM-4-Flash client (urllib, no openai dependency) ─────────────────

class GLMClient:
    """
    Minimal GLM-4-Flash client via Zhipu AI OpenAI-compatible API.
    Uses urllib so no extra pip install is needed.
    max_tokens set to 4096 for code generation (avoids truncated patches).
    """
    BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

    def __init__(self, api_key: str, model: str = "glm-4-flash",
                 max_tokens: int = 4096, temperature: float = 0.1):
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
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read())
            return body["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"GLM API error {e.code}: {e.read().decode()[:200]}")
        except Exception as e:
            raise RuntimeError(f"GLM request failed: {e}")


# ── Wilson 95% CI ─────────────────────────────────────────────────────

def wilson_ci(k: int, n: int, z: float = 1.96):
    """Return (lower, upper) Wilson 95% CI for k successes out of n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


# ── Load target samples ───────────────────────────────────────────────

MERGED_AUDIT = (
    "results/re_eval_20260414_timeouts_safe_rule_parallel_v2/"
    "merged/rq2_timeouts_per_sample_audit_merged.csv"
)

UNRESOLVED_STATUSES = {"unresolved", "skipped", "apply_failed"}


def load_target_samples(audit_csv: str, include_all: bool = False) -> list[dict]:
    """
    Load samples from Setting A audit CSV.

    If include_all=False (default): only samples unresolved by Setting A.
    If include_all=True: all 233 samples (for full comparison table).
    """
    rows = list(csv.DictReader(open(audit_csv, newline="")))
    if not include_all:
        rows = [r for r in rows if r["rule_status"] in UNRESOLVED_STATUSES]
    accessible = [r for r in rows if os.path.exists(r["dfy_file"])]
    return accessible


# ── Per-sample runner ─────────────────────────────────────────────────

def run_one_sample(
    sample: dict,
    llm: GLMClient,
    verifier: DafnyVerifier,
    output_dir: str,
    max_proof_rounds: int,
    max_syntax_rounds: int,
    verbose: bool,
) -> dict:
    """Run LLM patcher on one sample. Returns a flat result dict."""
    method_name = sample["method_name"]
    method_qual = sample.get("method_qual", method_name)
    dfy_file    = sample["dfy_file"]
    diagnosis   = sample.get("auto_diagnosis", "")

    work_dir = os.path.join(output_dir, "cases", _safe_name(sample))
    os.makedirs(work_dir, exist_ok=True)

    t0 = time.time()

    # Phase 1: load MethodVerificationResult from the original benchmark
    # case_dir (stored in sample_meta.json inside the re-eval case_dir).
    # This avoids re-running the slow baseline verification.
    file_result = None
    reeval_case_dir = sample.get("case_dir", "")
    orig_case_dir = ""

    # Try to read orig case_dir from sample_meta.json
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
            file_result = verifier.verify_and_collect(
                dfy_file, p1_dir, try_export_boogie=False
            )
        except Exception as e:
            return _make_row(sample, "error", 0, [], str(e), time.time() - t0)

    # Find the failing method — try qualified name first, then short name
    failing = [
        m for m in file_result.timeout_methods
        if m.method_name == method_qual
        or m.method_name == method_name
        or m.method_name.endswith("." + method_name)
    ]
    if not failing:
        # Method may have already passed in baseline — treat as skip
        return _make_row(sample, "not_found", 0, [], "not in initial failing list",
                         time.time() - t0)

    patcher = LLMPatcher(
        llm_client=llm,
        verifier=verifier,
        max_proof_rounds=max_proof_rounds,
        max_syntax_rounds=max_syntax_rounds,
        verbose=verbose,
    )

    patch_dir = os.path.join(work_dir, "llm_patch")
    try:
        result: LLMPatchResult = patcher.repair(
            dfy_file=dfy_file,
            method_name=method_name,
            method_result=failing[0],
            output_dir=patch_dir,
            diagnosis_hint=diagnosis,
            method_qual=method_qual,
        )
    except Exception as e:
        return _make_row(sample, "error", 0, [], str(e), time.time() - t0)

    round_results = [r.result for r in result.rounds]
    return _make_row(
        sample,
        result.final_status,
        result.total_rounds,
        round_results,
        "",
        time.time() - t0,
    )


def _make_row(sample, final_status, total_rounds, round_results, error, elapsed_s):
    return {
        "id":             sample["id"],
        "sample_key":     sample["sample_key"],
        "project":        sample["project"],
        "method_name":    sample["method_name"],
        "auto_diagnosis": sample.get("auto_diagnosis", ""),
        "rule_status":    sample.get("rule_status", ""),
        "llm_patch_status": final_status,       # "resolved" | "unresolved" | "not_found" | "error"
        "total_rounds":   total_rounds,
        "round_results":  "|".join(round_results),
        "elapsed_s":      round(elapsed_s, 1),
        "error":          error,
    }


def _safe_name(sample: dict) -> str:
    key = sample.get("sample_key", sample.get("id", "unknown"))
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(key))[:80]


# ── Aggregate metrics ─────────────────────────────────────────────────

def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    resolved = [r for r in rows if r["llm_patch_status"] == "resolved"]
    k = len(resolved)
    lo, hi = wilson_ci(k, n)
    by_proj = {}
    for proj, group in _groupby(rows, "project").items():
        kg = sum(1 for r in group if r["llm_patch_status"] == "resolved")
        ng = len(group)
        by_proj[proj] = {"resolved": kg, "total": ng,
                         "rate": round(kg / ng, 4) if ng else 0}
    by_cat = {}
    for cat, group in _groupby(rows, "auto_diagnosis").items():
        kg = sum(1 for r in group if r["llm_patch_status"] == "resolved")
        ng = len(group)
        by_cat[cat] = {"resolved": kg, "total": ng,
                        "rate": round(kg / ng, 4) if ng else 0}
    return {
        "n_samples":   n,
        "n_resolved":  k,
        "fix_rate":    round(k / n, 4) if n else 0,
        "wilson_95ci": [round(lo, 4), round(hi, 4)],
        "by_project":  by_proj,
        "by_category": by_cat,
        "status_counts": dict(Counter(r["llm_patch_status"] for r in rows)),
    }


def _groupby(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    return groups


# ── Main ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Setting D: LLM patcher batch evaluation"
    )
    ap.add_argument("--audit-csv", default=MERGED_AUDIT,
                    help="Setting A per-sample audit CSV")
    ap.add_argument("--include-all", action="store_true",
                    help="Run on all 233 samples, not just unresolved ones")
    ap.add_argument("--output-dir", default="results/llm_patch_eval")
    ap.add_argument("--api-key", default="",
                    help="Zhipu API key (else reads ZHIPU_API_KEY env var)")
    ap.add_argument("--model", default="glm-4-flash")
    ap.add_argument("--max-proof-rounds", type=int, default=3)
    ap.add_argument("--max-syntax-rounds", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=10,
                    help="Dafny verification timeout per method (seconds)")
    ap.add_argument("--max-samples", type=int, default=0,
                    help="Limit to first N samples (0 = all, for testing)")
    ap.add_argument("--resume", action="store_true",
                    help="Skip samples already in per_sample.json")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("ZHIPU_API_KEY", "")
    if not api_key:
        print("ERROR: provide --api-key or set ZHIPU_API_KEY", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "run.log")
    per_sample_path = os.path.join(args.output_dir, "per_sample.json")
    summary_path    = os.path.join(args.output_dir, "summary.json")
    csv_path        = os.path.join(args.output_dir, "per_sample.csv")

    # Load samples
    samples = load_target_samples(args.audit_csv, include_all=args.include_all)
    if args.max_samples:
        samples = samples[: args.max_samples]

    # Resume: load already-done sample keys
    done_keys: set[str] = set()
    completed_rows: list[dict] = []
    if args.resume and os.path.exists(per_sample_path):
        with open(per_sample_path) as f:
            completed_rows = json.load(f)
        done_keys = {r["sample_key"] for r in completed_rows}
        print(f"Resume: {len(done_keys)} already done, skipping")

    remaining = [s for s in samples if s["sample_key"] not in done_keys]

    # Setup
    llm      = GLMClient(api_key=api_key, model=args.model)
    verifier = DafnyVerifier(timeout_seconds=args.timeout, cores=2)

    total = len(samples)
    print(f"=== Setting D: LLM Patcher Evaluation ===")
    print(f"Samples: {total} ({len(remaining)} remaining)")
    print(f"Model:   {args.model}")
    print(f"Output:  {args.output_dir}")
    print(f"Started: {datetime.now().isoformat()}")
    print()

    with open(log_path, "a") as logf:
        logf.write(f"\n# run started {datetime.now().isoformat()}\n")
        logf.write(f"# total={total} remaining={len(remaining)} model={args.model}\n")

        for i, sample in enumerate(remaining, 1):
            done_so_far = len(completed_rows)
            pct = 100 * done_so_far / total if total else 0
            print(f"[{done_so_far + 1:3d}/{total}] {sample['project']} / "
                  f"{sample['method_name']} "
                  f"({sample.get('auto_diagnosis','?')})", flush=True)

            row = run_one_sample(
                sample, llm, verifier,
                args.output_dir,
                args.max_proof_rounds,
                args.max_syntax_rounds,
                args.verbose,
            )
            completed_rows.append(row)

            status = row["llm_patch_status"]
            mark = "✓" if status == "resolved" else ("!" if status == "error" else "✗")
            print(f"  {mark} {status}  rounds={row['total_rounds']}  "
                  f"{row['elapsed_s']}s  [{row['round_results']}]")

            logf.write(
                f"[{done_so_far+1}/{total}] {sample['sample_key']} "
                f"→ {status} ({row['elapsed_s']}s)\n"
            )
            logf.flush()

            # Save after every sample (resume-safe)
            with open(per_sample_path, "w") as f:
                json.dump(completed_rows, f, indent=2, ensure_ascii=False)

    # Final summary
    agg = aggregate(completed_rows)
    agg["model"] = args.model
    agg["timestamp"] = datetime.now().isoformat()
    agg["max_proof_rounds"] = args.max_proof_rounds
    agg["max_syntax_rounds"] = args.max_syntax_rounds
    agg["dafny_timeout_s"] = args.timeout

    with open(summary_path, "w") as f:
        json.dump(agg, f, indent=2)

    # CSV
    if completed_rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(completed_rows[0].keys()))
            w.writeheader()
            w.writerows(completed_rows)

    # Print summary
    print()
    print("=" * 50)
    print("SETTING D RESULTS")
    print("=" * 50)
    print(f"  Samples:    {agg['n_samples']}")
    print(f"  Resolved:   {agg['n_resolved']}")
    print(f"  Fix rate:   {agg['fix_rate']:.1%}  "
          f"(Wilson 95% CI: [{agg['wilson_95ci'][0]:.1%}, {agg['wilson_95ci'][1]:.1%}])")
    print()
    print("  By project:")
    for proj, m in agg["by_project"].items():
        print(f"    {proj:20s}  {m['resolved']}/{m['total']}  ({m['rate']:.1%})")
    print()
    print("  By diagnosis category:")
    for cat, m in agg["by_category"].items():
        print(f"    {cat:30s}  {m['resolved']}/{m['total']}  ({m['rate']:.1%})")
    print()
    print(f"  Summary: {summary_path}")
    print(f"  CSV:     {csv_path}")


if __name__ == "__main__":
    main()
