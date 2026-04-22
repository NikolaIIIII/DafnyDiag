"""
半自动标注流水线：为扩充 real_annotations.csv 准备新批次。

步骤：
  1. 从 real_timeouts_merged.csv 筛出未标注候选
  2. 按类别缺口优先排序（nonlinear > loop_inv > bitvector > trigger > lemma）
  3. 规则分类器自动预标注
  4. GLM/LLM 对 unknown/低置信度样本辅助标注
  5. 输出 review CSV（人工在 "manual_diagnosis" 列填写/确认即可）

用法：
  python3 scripts/prepare_annotation_batch.py \
    --merged   results/real_timeouts_merged.csv \
    --existing dataset/real_annotations.csv \
    --bench    benchmarks/real_projects \
    --output   dataset/annotation_batch_v2.csv \
    --target   97 \
    --llm-provider glm \
    --llm-api-key  YOUR_KEY
"""
from __future__ import annotations
import argparse, csv, os, sys, json
from pathlib import Path
from collections import Counter, defaultdict
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# 目标每类数量（现有 + 新增 = 150 总）
EXISTING_COUNTS = {
    "missing_lemma": 35,
    "missing_trigger": 11,
    "nonlinear_arithmetic": 5,
    "missing_loop_invariant": 2,
    "complex_bitvector": 0,
}
TARGET_COUNTS = {
    "missing_lemma": 35,        # 已够，不需要再加
    "missing_trigger": 30,
    "nonlinear_arithmetic": 30,
    "missing_loop_invariant": 30,
    "complex_bitvector": 25,
}
# 每类还需要多少
NEED = {cat: max(0, TARGET_COUNTS[cat] - EXISTING_COUNTS[cat])
        for cat in TARGET_COUNTS}

# 路径关键词 → 倾向类别
PATH_HINTS = {
    "nonlinear_arithmetic":   ["NonlinearArithmetic","DivMod","Multiply","Power",
                                "Arith","arith","modular","pow"],
    "complex_bitvector":      ["LittleEndianNat","BoundedInt","Bit","bv","Bitwise",
                                "Uint","uint","byte","Byte","Word","word"],
    "missing_trigger":        ["Seq","seq","Map","map","Set","set","forall","Quant",
                                "Monad","Rand","Prob","Distribution"],
    "missing_loop_invariant": ["Loop","loop","while","Array","array","sort","Sort",
                                "Search","search","List","list"],
}

def _path_hint(rel_path: str, method_name: str) -> Optional[str]:
    text = (rel_path + "/" + method_name).lower()
    for cat, keywords in PATH_HINTS.items():
        if any(k.lower() in text for k in keywords):
            return cat
    return None

def _run_rule_diagnosis(dfy_file: str, method_name: str):
    """Run rule-based diagnoser on one method."""
    try:
        from dafnydiag.verifier import MethodVerificationResult, FileVerificationResult
        from dafnydiag.extractor import MultiLayerFeatureExtractor
        from dafnydiag.diagnoser import TimeoutDiagnoser

        extractor = MultiLayerFeatureExtractor()
        diagnoser = TimeoutDiagnoser()

        stub_method = MethodVerificationResult(
            method_name=method_name, dfy_file=dfy_file, line=0,
            vc_type="correctness", outcome="TimedOut",
            duration_ms=0.0, resource_count=0,
        )
        stub_file = FileVerificationResult(
            dfy_file=dfy_file, total_verified=0, total_errors=1,
            total_out_of_resource=0, elapsed_ms=0.0, exit_code=4,
            dafny_version="4.11.0", methods=[stub_method], output_dir="",
        )
        feats = extractor.extract_all(dfy_file, stub_method, stub_file)
        diags = diagnoser.diagnose(feats)
        if not diags:
            return "unknown", 0.0, ""
        top = diags[0]
        return top.category, round(top.confidence, 2), " | ".join(top.evidence[:2])
    except Exception as e:
        return "unknown", 0.0, f"error: {e}"

def _run_llm_diagnosis(dfy_file: str, method_name: str, llm_client) -> tuple:
    """Run LLM diagnoser on one method."""
    try:
        from dafnydiag_new.llm_diagnoser import LLMDiagnoser
        source = Path(dfy_file).read_text(encoding="utf-8", errors="replace")[:3000]
        diag = LLMDiagnoser(client=llm_client)
        result = diag.classify(source, f"Verification timeout/failure in method {method_name}")
        return result["category"], round(result["confidence"], 2), result["reason"]
    except Exception as e:
        return "unknown", 0.0, f"error: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged",   required=True)
    ap.add_argument("--existing", required=True)
    ap.add_argument("--bench",    default="benchmarks/real_projects")
    ap.add_argument("--output",   required=True)
    ap.add_argument("--target",   type=int, default=97,
                    help="Number of new samples to select")
    ap.add_argument("--llm-provider", default="glm",
                    choices=["none","glm","zhipu","qwen","claude_cli","anthropic"])
    ap.add_argument("--llm-model",   default=None)
    ap.add_argument("--llm-api-key", default=None)
    ap.add_argument("--llm-base-url",default=None)
    ap.add_argument("--no-llm",  action="store_true",
                    help="Skip LLM, use rule only")
    args = ap.parse_args()

    # Load existing annotation keys
    with open(args.existing, newline="") as f:
        ann_rows = list(csv.DictReader(f))
    annotated_keys = {r["project"]+"/"+r["relative_path"]+"/"+r["method_name"]
                      for r in ann_rows}
    next_id = max(int(r["id"]) for r in ann_rows) + 1
    print(f"已标注: {len(annotated_keys)} 条，新起始 id={next_id}")

    # Load candidates
    with open(args.merged, newline="") as f:
        all_candidates = [r for r in csv.DictReader(f)
                          if r["project"]+"/"+r["relative_path"]+"/"+r["method_name"]
                          not in annotated_keys]
    print(f"候选池: {len(all_candidates)} 条")

    # Build LLM client
    llm_client = None
    if not args.no_llm and args.llm_provider != "none":
        from dafnydiag_new.llm_diagnoser import make_client
        llm_client = make_client(
            provider=args.llm_provider,
            model=args.llm_model,
            api_key=args.llm_api_key,
            base_url=args.llm_base_url,
        )
        print(f"LLM: {args.llm_provider} / {args.llm_model or '(default)'}")

    # Priority score per candidate based on category need
    def priority_score(r):
        hint = _path_hint(r.get("relative_path",""), r.get("method_name",""))
        need = NEED.get(hint, 0) if hint else 0
        # Higher need → higher priority
        # dafny-libraries first (most diverse)
        proj_bonus = 2 if r.get("project") == "dafny-libraries" else 0
        return need + proj_bonus

    candidates_sorted = sorted(all_candidates, key=priority_score, reverse=True)

    # Select up to target, respecting per-category budget
    selected = []
    selected_counts = defaultdict(int)
    still_needed = dict(NEED)

    for r in candidates_sorted:
        if len(selected) >= args.target:
            break
        hint = _path_hint(r.get("relative_path",""), r.get("method_name",""))
        cat_need = still_needed.get(hint, 0) if hint else 0
        # Include if still needed, or if we have slots left and it's unknown category
        if cat_need > 0 or (hint is None and len(selected) < args.target):
            selected.append(r)
            if hint:
                still_needed[hint] = max(0, still_needed.get(hint,0) - 1)
                selected_counts[hint] += 1

    # Fill remaining slots if still short
    if len(selected) < args.target:
        remaining_keys = {r["project"]+"/"+r["relative_path"]+"/"+r["method_name"]
                          for r in selected}
        for r in candidates_sorted:
            if len(selected) >= args.target:
                break
            key = r["project"]+"/"+r["relative_path"]+"/"+r["method_name"]
            if key not in remaining_keys:
                selected.append(r)
                remaining_keys.add(key)

    print(f"\n已选 {len(selected)} 条样本")
    print(f"预期类别分布: {dict(selected_counts)}")
    print(f"\n开始自动预标注（共 {len(selected)} 条）...\n")

    fieldnames = [
        "id","project","relative_path","method_name","outcome",
        "auto_diagnosis","auto_confidence","auto_evidence",
        "llm_diagnosis","llm_confidence","llm_reason",
        "suggested_diagnosis",   # 供人工参考的建议（rule或llm中置信度更高者）
        "manual_diagnosis",      # ← 人工填写此列
        "manual_confidence",     # ← 人工填写（0.5-1.0）
        "agreement",             # ← 人工填写：auto_accepted / manual_override
        "manual_evidence",       # ← 人工填写：一句说明
        "dfy_file",
    ]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    rows_out = []

    for i, r in enumerate(selected):
        proj   = r.get("project","")
        rel    = r.get("relative_path","")
        method = r.get("method_name","")
        outcome= r.get("outcome","TimedOut")
        dfy    = r.get("dfy_file","")

        # Resolve actual file path
        if not dfy or not os.path.exists(dfy):
            dfy = os.path.join(args.bench, proj, rel)

        print(f"[{i+1}/{len(selected)}] {proj}/{method}", end=" ", flush=True)

        # Rule diagnosis
        auto_cat, auto_conf, auto_evidence = _run_rule_diagnosis(dfy, method)
        print(f"rule={auto_cat}({auto_conf})", end=" ", flush=True)

        # LLM diagnosis (only for unknown or low confidence)
        llm_cat, llm_conf, llm_reason = "skipped", 0.0, ""
        if llm_client and (auto_cat == "unknown" or auto_conf < 0.45):
            llm_cat, llm_conf, llm_reason = _run_llm_diagnosis(dfy, method, llm_client)
            print(f"llm={llm_cat}({llm_conf})", end=" ", flush=True)

        # Suggested diagnosis (best of rule + llm)
        if auto_cat != "unknown" and auto_conf >= 0.45:
            suggested = auto_cat
        elif llm_cat not in ("skipped","unknown") and llm_conf >= 0.5:
            suggested = llm_cat
        else:
            hint = _path_hint(rel, method)
            suggested = hint or "unknown"

        print(f"→ suggest={suggested}")

        rows_out.append({
            "id": next_id + i,
            "project": proj,
            "relative_path": rel,
            "method_name": method,
            "outcome": outcome,
            "auto_diagnosis": auto_cat,
            "auto_confidence": auto_conf,
            "auto_evidence": auto_evidence,
            "llm_diagnosis": llm_cat,
            "llm_confidence": llm_conf,
            "llm_reason": llm_reason,
            "suggested_diagnosis": suggested,
            "manual_diagnosis": suggested,   # 预填，人工可直接修改
            "manual_confidence": "0.7" if suggested != "unknown" else "0.5",
            "agreement": "auto_accepted" if (auto_cat == suggested and auto_cat != "unknown") else "pending",
            "manual_evidence": auto_evidence or llm_reason or "",
            "dfy_file": dfy,
        })

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    # Summary
    print(f"\n{'='*55}")
    print(f"输出: {args.output}  ({len(rows_out)} 条)")
    sug_dist = Counter(r["suggested_diagnosis"] for r in rows_out)
    print(f"建议类别分布:")
    for cat, n in sug_dist.most_common():
        print(f"  {cat}: {n}")
    need_human = sum(1 for r in rows_out if r["agreement"] == "pending")
    auto_ok = len(rows_out) - need_human
    print(f"\n自动确认: {auto_ok} 条（agreement=auto_accepted）")
    print(f"需人工确认: {need_human} 条（agreement=pending）")
    print(f"\n人工任务：打开 {args.output}，检查/修改 manual_diagnosis / manual_confidence / manual_evidence 列")
    print(f"完成后运行 merge 脚本合并进 dataset/real_annotations.csv")


if __name__ == "__main__":
    main()
