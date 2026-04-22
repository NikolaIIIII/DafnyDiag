#!/usr/bin/env python3
"""
Batch evaluation runner: Misu-adapted repair on DafnyDiag timeout pool.

Three modes: contextless_repair | signature_repair | dynamic_few_shot_repair

Outputs (same schema as DafnyPro / Setting C):
  results/<out>/
    per_sample.json
    per_sample.csv
    summary.json
    run.log
    cases/<sample>/...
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
from MisuAdapted.corpus import load_corpus
from MisuAdapted.retrieval import TFIDFRetriever
from MisuAdapted.misu_baseline import MisuBaselinePatcher


# ── GLM client (same as DafnyPro runner) ─────────────────────────────────────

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


# ── Statistics ────────────────────────────────────────────────────────────────

def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _groupby(rows: list[dict], key: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r.get(key, ""), []).append(r)
    return out


def aggregate(rows: list[dict], status_field: str = "misu_status") -> dict:
    n = len(rows)
    resolved = [r for r in rows if r[status_field] == "resolved"]
    k = len(resolved)
    lo, hi = wilson_ci(k, n)
    by_proj = {}
    for proj, group in _groupby(rows, "project").items():
        kg = sum(1 for r in group if r[status_field] == "resolved")
        ng = len(group)
        by_proj[proj] = {"resolved": kg, "total": ng, "rate": round(kg / ng, 4) if ng else 0}
    by_cat = {}
    for cat, group in _groupby(rows, "auto_diagnosis").items():
        kg = sum(1 for r in group if r[status_field] == "resolved")
        ng = len(group)
        by_cat[cat] = {"resolved": kg, "total": ng, "rate": round(kg / ng, 4) if ng else 0}
    return {
        "n_samples": n,
        "n_resolved": k,
        "fix_rate": round(k / n, 4) if n else 0,
        "wilson_95ci": [round(lo, 4), round(hi, 4)],
        "by_project": by_proj,
        "by_category": by_cat,
        "status_counts": dict(Counter(r[status_field] for r in rows)),
    }


# ── Sample loading (shared with DafnyPro runner) ─────────────────────────────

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


def _make_row(
    sample: dict,
    final_status: str,
    total_rounds: int,
    round_results: list[str],
    round_details: list[str],
    error: str,
    elapsed_s: float,
    mode: str,
) -> dict:
    return {
        "id": sample["id"],
        "sample_key": sample["sample_key"],
        "project": sample["project"],
        "method_name": sample["method_name"],
        "method_qual": sample.get("method_qual", ""),
        "auto_diagnosis": sample.get("auto_diagnosis", ""),
        "rule_status": sample.get("rule_status", ""),
        "misu_status": final_status,
        "misu_mode": mode,
        "total_rounds": total_rounds,
        "round_results": "|".join(round_results),
        "round_details": " || ".join(d for d in round_details if d),
        "elapsed_s": round(elapsed_s, 1),
        "error": error,
    }


# ── Per-sample runner ─────────────────────────────────────────────────────────

def run_one_sample(
    sample: dict,
    llm: GLMClient,
    verifier: DafnyVerifier,
    retriever: TFIDFRetriever,
    output_dir: str,
    mode: str,
    max_attempts: int,
    k_exemplars: int,
    allow_vcs_split: bool,
    verbose: bool,
) -> dict:
    method_name = sample["method_name"]
    method_qual = sample.get("method_qual", method_name)
    dfy_file = sample["dfy_file"]
    work_dir = os.path.join(output_dir, "cases", _safe_name(sample))
    os.makedirs(work_dir, exist_ok=True)
    t0 = time.time()

    # Load cached baseline result or re-verify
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
            return _make_row(sample, "error", 0, [], [], str(e), time.time() - t0, mode)

    failing = [
        m for m in file_result.timeout_methods
        if m.method_name == method_qual
        or m.method_name == method_name
        or m.method_name.endswith("." + method_name)
    ]
    if not failing:
        return _make_row(sample, "not_found", 0, [], [], "not in initial failing list", time.time() - t0, mode)

    patcher = MisuBaselinePatcher(
        llm_client=llm,
        verifier=verifier,
        retriever=retriever,
        mode=mode,
        max_attempts=max_attempts,
        k_exemplars=k_exemplars,
        allow_vcs_split=allow_vcs_split,
        verbose=verbose,
    )

    try:
        result = patcher.repair(
            dfy_file=dfy_file,
            method_name=method_name,
            method_result=failing[0],
            output_dir=os.path.join(work_dir, f"misu_{mode}"),
            method_qual=method_qual,
        )
    except Exception as e:
        return _make_row(sample, "error", 0, [], [], str(e), time.time() - t0, mode)

    round_results = [r.result for r in result.rounds]
    round_details = [r.detail for r in result.rounds]
    error = ""
    if result.final_status != "resolved":
        details = [f"r{r.round_num}:{r.result}:{r.detail}" for r in result.rounds if r.detail]
        error = " || ".join(details[:3])
    final_status = "resolved" if result.final_status == "resolved" else "unresolved"
    return _make_row(
        sample,
        final_status,
        len(result.rounds),
        round_results,
        round_details,
        error,
        time.time() - t0,
        mode,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Misu-adapted repair baseline on DafnyDiag timeout pool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  contextless_repair       No plan, no exemplars.  Analogue of Misu RQ1.
  signature_repair         Phase-1 repair plan, no exemplars.  Analogue of Misu RQ2.
  dynamic_few_shot_repair  Phase-1 plan + top-k exemplar CoT.  Analogue of Misu DFS.
""",
    )
    ap.add_argument("--audit-csv", default=MERGED_AUDIT)
    ap.add_argument("--include-all", action="store_true")
    ap.add_argument("--output-dir", default="results/misu_eval_v1")
    ap.add_argument("--api-key", default="", help="Zhipu API key (or set ZHIPU_API_KEY)")
    ap.add_argument("--model", default="glm-4-flash")
    ap.add_argument(
        "--mode",
        choices=("contextless_repair", "signature_repair", "dynamic_few_shot_repair"),
        default="dynamic_few_shot_repair",
    )
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=10, help="Dafny timeout per method in seconds")
    ap.add_argument("--k-exemplars", type=int, default=5, help="Number of exemplars for DFS mode")
    ap.add_argument(
        "--allow-vcs-split", action="store_true", default=True,
        help="Allow {:vcs_split_on_every_assert} in merged output",
    )
    ap.add_argument("--no-vcs-split", dest="allow_vcs_split", action="store_false")
    ap.add_argument("--project-root", default=".", help="Project root for corpus building")
    ap.add_argument("--corpus-cache", default="", help="Override corpus cache path")
    ap.add_argument("--rebuild-corpus", action="store_true")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("ZHIPU_API_KEY", "")
    if not api_key:
        print("ERROR: provide --api-key or set ZHIPU_API_KEY", file=sys.stderr)
        return 2

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "run.log")
    per_sample_path = os.path.join(args.output_dir, "per_sample.json")
    summary_path = os.path.join(args.output_dir, "summary.json")
    csv_path = os.path.join(args.output_dir, "per_sample.csv")

    # Load corpus and build retriever
    corpus_cache = args.corpus_cache or os.path.join(
        os.path.dirname(__file__), "exemplars", "corpus.json"
    )
    if args.rebuild_corpus and os.path.exists(corpus_cache):
        os.remove(corpus_cache)

    print(f"[corpus] Loading corpus from {corpus_cache} ...", flush=True)
    corpus = load_corpus(corpus_cache, args.project_root)
    print(f"[corpus] {len(corpus)} entries loaded", flush=True)

    retriever: TFIDFRetriever | None = None
    if args.mode == "dynamic_few_shot_repair":
        retriever = TFIDFRetriever(corpus)
        print(f"[retriever] TF-IDF index built over {len(corpus)} entries", flush=True)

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
    verifier = DafnyVerifier(timeout_seconds=args.timeout, cores=2)

    total = len(samples)
    print("=== Misu-adapted repair baseline ===")
    print(f"Samples:        {total} ({len(remaining)} remaining)")
    print(f"Model:          {args.model}")
    print(f"Mode:           {args.mode}")
    print(f"max_attempts:   {args.max_attempts}")
    print(f"k_exemplars:    {args.k_exemplars}")
    print(f"timeout:        {args.timeout}s")
    print(f"allow_vcs_split:{args.allow_vcs_split}")
    print(f"Output:         {args.output_dir}")
    print(f"Started:        {datetime.now().isoformat()}")
    print()

    with open(log_path, "a") as logf:
        logf.write(f"\n# run started {datetime.now().isoformat()}\n")
        logf.write(
            f"# total={total} remaining={len(remaining)} model={args.model} "
            f"mode={args.mode} max_attempts={args.max_attempts} timeout={args.timeout}s "
            f"k_exemplars={args.k_exemplars} allow_vcs_split={args.allow_vcs_split}\n"
        )
        logf.flush()

        for i, sample in enumerate(remaining, 1):
            done_so_far = len(completed_rows)
            print(f"[{done_so_far + 1:3d}/{total}] {sample['project']} / {sample['method_name']}", flush=True)
            row = run_one_sample(
                sample, llm, verifier, retriever, args.output_dir,
                mode=args.mode,
                max_attempts=args.max_attempts,
                k_exemplars=args.k_exemplars,
                allow_vcs_split=args.allow_vcs_split,
                verbose=args.verbose,
            )
            completed_rows.append(row)

            status = row["misu_status"]
            mark = "✓" if status == "resolved" else ("!" if status == "error" else "✗")
            print(f"  {mark} {status}  rounds={row['total_rounds']}  {row['elapsed_s']}s  [{row['round_results']}]")
            if row.get("error"):
                print(f"    detail: {row['error']}")

            logf.write(
                f"[{done_so_far + 1}/{total}] {sample['sample_key']} -> "
                f"{status} ({row['elapsed_s']}s) [{row['round_results']}]"
            )
            if row.get("error"):
                logf.write(f" detail={row['error']}")
            logf.write("\n")
            logf.flush()

            with open(per_sample_path, "w") as f:
                json.dump(completed_rows, f, indent=2, ensure_ascii=False)

    agg = aggregate(completed_rows)
    agg["model"] = args.model
    agg["mode"] = args.mode
    agg["timestamp"] = datetime.now().isoformat()
    agg["max_attempts"] = args.max_attempts
    agg["k_exemplars"] = args.k_exemplars
    agg["dafny_timeout_s"] = args.timeout
    agg["allow_vcs_split"] = args.allow_vcs_split

    with open(summary_path, "w") as f:
        json.dump(agg, f, indent=2)

    if completed_rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(completed_rows[0].keys()))
            w.writeheader()
            w.writerows(completed_rows)

    print()
    print("=" * 50)
    print("MISU BASELINE RESULTS")
    print("=" * 50)
    print(f"  Samples:   {agg['n_samples']}")
    print(f"  Resolved:  {agg['n_resolved']}")
    print(f"  Fix rate:  {agg['fix_rate']:.1%} (Wilson 95% CI: [{agg['wilson_95ci'][0]:.1%}, {agg['wilson_95ci'][1]:.1%}])")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
