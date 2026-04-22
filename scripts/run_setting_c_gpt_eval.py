#!/usr/bin/env python3
"""
scripts/run_setting_c_gpt_eval.py — Setting C-GPT: Diagnosis-guided GPT-4.1 patch repair

Same structure as Setting C (run_setting_c_eval.py) but replaces GLM-4-Flash
with OpenAI gpt-4.1.  Allows a direct apples-to-apples comparison of:

  Setting C      : diagnosis-guided + GLM-4-Flash
  Setting C-GPT  : diagnosis-guided + GPT-4.1

Pool = same 119 methods unresolved by Setting A.

Usage:
  cd /path/to/DafnyDiag-artifact
  python3 scripts/run_setting_c_gpt_eval.py --api-key <OPENAI_KEY>
  python3 scripts/run_setting_c_gpt_eval.py --api-key <KEY> --resume
  python3 scripts/run_setting_c_gpt_eval.py --api-key <KEY> --model gpt-4o
  python3 scripts/run_setting_c_gpt_eval.py --api-key <KEY> --max-samples 10
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier
from dafnydiag.llm_patcher import LLMPatcher, LLMPatchResult

# Re-use shared helpers from Setting C
from scripts.run_setting_c_eval import (
    CATEGORY_GUIDES,
    _DEFAULT_GUIDE,
    build_guided_prompt,
    load_target_samples,
    wilson_ci,
    _groupby,
    _make_row,
    _safe_name,
    compare_with_setting_d,
    MERGED_AUDIT,
    UNRESOLVED_STATUSES,
)


# ── OpenAI client ─────────────────────────────────────────────────────────────

class OpenAIClient:
    BASE_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self, api_key: str, model: str = "gpt-4.1",
                 max_tokens: int = 4096, temperature: float = 0.1):
        self.api_key    = api_key
        self.model      = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, prompt: str, retries: int = 4, backoff: float = 5.0) -> str:
        payload = json.dumps({
            "model":       self.model,
            "messages":    [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens":  self.max_tokens,
        }).encode("utf-8")
        last_exc = None
        for attempt in range(1, retries + 1):
            req = urllib.request.Request(
                self.BASE_URL,
                data=payload,
                headers={
                    "Content-Type":  "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    body = json.loads(resp.read())
                return body["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as e:
                body_text = e.read().decode()[:300]
                # Rate-limit: back off longer
                if e.code == 429:
                    wait = backoff * attempt * 2
                    print(f"    [GPT rate-limit] retrying in {wait:.0f}s")
                    time.sleep(wait)
                    last_exc = RuntimeError(f"429 rate-limit: {body_text}")
                else:
                    raise RuntimeError(f"OpenAI API error {e.code}: {body_text}")
            except Exception as e:
                last_exc = e
                if attempt < retries:
                    wait = backoff * attempt
                    print(f"    [GPT retry {attempt}/{retries}] {e} — retrying in {wait:.0f}s")
                    time.sleep(wait)
        raise RuntimeError(f"OpenAI request failed after {retries} attempts: {last_exc}")


# ── Guided LLM wrapper ────────────────────────────────────────────────────────

class GuidedGPTClient:
    """
    Intercepts LLMPatcher prompts and rebuilds them with category-specific
    repair guides — identical logic to GuidedGLMClient in run_setting_c_eval.py.
    """

    def __init__(self, base_client: OpenAIClient, diagnosis: str):
        self._base      = base_client
        self._diagnosis = diagnosis

    def complete(self, prompt: str) -> str:
        method_name = ""
        m = re.search(r"## Method: (.+)", prompt)
        if m:
            method_name = m.group(1).strip()

        method_source = ""
        ms = re.search(r"```dafny\s*(.*?)```", prompt, re.DOTALL)
        if ms:
            method_source = ms.group(1).strip()

        error_text = ""
        es = re.search(r"## Verification output\s*```\s*(.*?)```", prompt, re.DOTALL)
        if es:
            error_text = es.group(1).strip()

        round_num = 1
        rn = re.search(r"attempt (\d+)", prompt)
        if rn:
            round_num = int(rn.group(1))

        if method_name and method_source:
            guided = build_guided_prompt(
                method_name=method_name,
                method_source=method_source,
                error_text=error_text,
                diagnosis=self._diagnosis,
                round_num=round_num,
            )
        else:
            guided = prompt

        return self._base.complete(guided)


# ── Per-sample runner ─────────────────────────────────────────────────────────

def run_one_sample(
    sample: dict,
    base_llm: OpenAIClient,
    verifier: DafnyVerifier,
    output_dir: str,
    max_proof_rounds: int,
    max_syntax_rounds: int,
    verbose: bool,
) -> dict:
    method_name = sample["method_name"]
    method_qual = sample.get("method_qual", method_name)
    dfy_file    = sample["dfy_file"]
    diagnosis   = sample.get("auto_diagnosis", "")

    work_dir = os.path.join(output_dir, "cases", _safe_name(sample))
    os.makedirs(work_dir, exist_ok=True)

    t0 = time.time()

    file_result = None
    reeval_case_dir = sample.get("case_dir", "")
    meta_path = os.path.join(reeval_case_dir, "sample_meta.json")
    orig_case_dir = ""
    if os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path))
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

    failing = [
        m for m in file_result.timeout_methods
        if m.method_name == method_qual
        or m.method_name == method_name
        or m.method_name.endswith("." + method_name)
    ]
    if not failing:
        return _make_row(sample, "not_found", 0, [],
                         "not in initial failing list", time.time() - t0)

    guided_llm = GuidedGPTClient(base_llm, diagnosis)
    patcher = LLMPatcher(
        llm_client=guided_llm,
        verifier=verifier,
        max_proof_rounds=max_proof_rounds,
        max_syntax_rounds=max_syntax_rounds,
        verbose=verbose,
    )

    patch_dir = os.path.join(work_dir, "llm_guided_patch")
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


# ── Aggregate ─────────────────────────────────────────────────────────────────

def aggregate(rows: list[dict], model: str) -> dict:
    n = len(rows)
    k = sum(1 for r in rows if r["llm_guided_status"] == "resolved")
    lo, hi = wilson_ci(k, n)
    by_cat = {}
    for cat, group in _groupby(rows, "auto_diagnosis").items():
        kg = sum(1 for r in group if r["llm_guided_status"] == "resolved")
        ng = len(group)
        by_cat[cat] = {"resolved": kg, "total": ng,
                        "rate": round(kg / ng, 4) if ng else 0}
    by_proj = {}
    for proj, group in _groupby(rows, "project").items():
        kg = sum(1 for r in group if r["llm_guided_status"] == "resolved")
        ng = len(group)
        by_proj[proj] = {"resolved": kg, "total": ng,
                          "rate": round(kg / ng, 4) if ng else 0}
    return {
        "setting":       f"C-GPT (diagnosis-guided {model})",
        "model":         model,
        "n_samples":     n,
        "n_resolved":    k,
        "fix_rate":      round(k / n, 4) if n else 0,
        "fix_rate_pct":  round(k / n * 100, 1) if n else 0,
        "wilson_95ci":   [round(lo * 100, 1), round(hi * 100, 1)],
        "by_category":   by_cat,
        "by_project":    by_proj,
        "status_counts": dict(Counter(r["llm_guided_status"] for r in rows)),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Setting C-GPT: Diagnosis-guided GPT-4.1 patch repair"
    )
    ap.add_argument("--audit-csv",         default=MERGED_AUDIT)
    ap.add_argument("--output-dir",        default="results/setting_c_gpt_eval")
    ap.add_argument("--api-key",           default="",
                    help="OpenAI API key (else reads OPENAI_API_KEY env var)")
    ap.add_argument("--model",             default="gpt-4.1")
    ap.add_argument("--max-proof-rounds",  type=int, default=3)
    ap.add_argument("--max-syntax-rounds", type=int, default=2)
    ap.add_argument("--timeout",           type=int, default=10)
    ap.add_argument("--max-samples",       type=int, default=0)
    ap.add_argument("--resume",            action="store_true")
    ap.add_argument("--compare-with",      default="",
                    help="Path to Setting D per_sample.json for comparison")
    ap.add_argument("--verbose",           action="store_true")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("ERROR: provide --api-key or set OPENAI_API_KEY", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "per_sample.json")
    out_csv  = os.path.join(args.output_dir, "per_sample.csv")
    out_summ = os.path.join(args.output_dir, "summary.json")
    log_path = os.path.join(args.output_dir, "run.log")

    samples = load_target_samples(args.audit_csv)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    done_keys: set[str] = set()
    existing_rows: list[dict] = []
    if args.resume and os.path.exists(out_json):
        existing_rows = json.load(open(out_json))
        done_keys = {r["sample_key"] for r in existing_rows}
        samples = [s for s in samples if s["sample_key"] not in done_keys]
        print(f"[resume] 跳过 {len(done_keys)} 个已完成，剩余 {len(samples)} 个")

    llm      = OpenAIClient(api_key=api_key, model=args.model)
    verifier = DafnyVerifier(timeout_seconds=args.timeout, dafny_path="dafny")

    total    = len(samples)
    all_rows = list(existing_rows)

    print(f"\n[C-GPT] 使用模型: {args.model}，共 {total} 个样本\n")

    with open(log_path, "a") as logf:
        logf.write(f"# Setting C-GPT run started {datetime.now().isoformat()}\n")
        logf.write(f"# total={total} model={args.model}\n")

        for idx, sample in enumerate(samples, 1):
            key = sample.get("sample_key", sample["id"])
            cat = sample.get("auto_diagnosis", "?")
            print(f"[{idx}/{total}] {key} (cat={cat}) ...", flush=True)

            row = run_one_sample(
                sample=sample,
                base_llm=llm,
                verifier=verifier,
                output_dir=args.output_dir,
                max_proof_rounds=args.max_proof_rounds,
                max_syntax_rounds=args.max_syntax_rounds,
                verbose=args.verbose,
            )
            all_rows.append(row)

            status  = row["llm_guided_status"]
            elapsed = row["elapsed_s"]
            logf.write(f"[{idx}/{total}] {key} → {status} ({elapsed}s)\n")
            logf.flush()
            print(f"  → {status} ({elapsed}s)", flush=True)

            json.dump(all_rows, open(out_json, "w"), indent=2)

    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    summary = aggregate(all_rows, args.model)
    json.dump(summary, open(out_summ, "w"), indent=2)

    print(f"\n===== Setting C-GPT ({args.model}) Summary =====")
    print(f"  Pool:     {summary['n_samples']} 个样本（Setting A 残差）")
    print(f"  Resolved: {summary['n_resolved']}/{summary['n_samples']} "
          f"= {summary['fix_rate_pct']}%  CI={summary['wilson_95ci']}")
    print()
    print("  Per-category:")
    for cat, v in sorted(summary["by_category"].items()):
        print(f"    {cat:<28}: {v['resolved']}/{v['total']} = {v['rate']*100:.0f}%")

    if args.compare_with:
        compare_with_setting_d(all_rows, args.compare_with)

    print(f"\n结果保存至 {args.output_dir}/")


if __name__ == "__main__":
    main()
