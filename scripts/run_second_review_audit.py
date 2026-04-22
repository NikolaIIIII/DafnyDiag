#!/usr/bin/env python3
"""
Create a stratified second-review audit for dataset/real_annotations.csv.

The audit intentionally does not use the stored auto_diagnosis field to assign
the second label.  It samples all manual_override rows plus a stratified random
sample of auto_accepted rows, extracts method source when possible, and applies
a source-based reviewer rubric.  The result is an auditable CSV plus a compact
agreement summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dafnydiag.extractor import MultiLayerFeatureExtractor  # noqa: E402


PROJECT_ROOT = ROOT / "benchmarks" / "real_projects"


def strip_comments(src: str) -> str:
    return re.sub(r"//[^\n]*", "", src)


def load_audit_paths(path: Path) -> dict[tuple[str, str, str], str]:
    if not path.exists():
        return {}
    out = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row.get("project", ""), row.get("relative_path", ""), row.get("method_name", ""))
            dfy = row.get("dfy_file", "")
            if dfy and Path(dfy).exists():
                out[key] = dfy
    return out


def candidate_paths(project: str, rel: str) -> list[Path]:
    base = PROJECT_ROOT / project
    relp = Path(rel)
    candidates = [
        base / relp,
        base / "src" / relp,
    ]
    rel_s = rel.replace("\\", "/")
    transforms = []
    if rel_s.startswith("src/"):
        transforms.append(rel_s[4:])
    transforms.extend([
        rel_s.replace("src/FisherYates/", "src/Util/FisherYates/"),
        rel_s.replace("src/Uniform/", "src/Distributions/Uniform/"),
        rel_s.replace("src/Uniform/Interface/Trait.dfy", "src/Distributions/Uniform/Interface.dfy"),
        rel_s.replace("src/Uniform/Interface/Trait32.dfy", "src/Distributions/Uniform/Interface.dfy"),
        rel_s.replace("src/FisherYates/Model.dfy", "src/Util/FisherYates/Model.dfy"),
        rel_s.replace("src/FisherYates/Correctness.dfy", "src/Util/FisherYates/Correctness.dfy"),
        rel_s.replace("src/FisherYates/Implementation/Trait.dfy", "src/Util/FisherYates/Implementation.dfy"),
        rel_s.replace("FisherYates/Implementation/Trait.dfy", "Util/FisherYates/Implementation.dfy"),
        rel_s.replace("src/Rand.dfy", "src/ProbabilisticProgramming/RandomSource.dfy"),
        rel_s.replace("src/Monad.dfy", "src/ProbabilisticProgramming/Monad.dfy"),
    ])
    for t in transforms:
        candidates.append(base / t)
    return list(dict.fromkeys(candidates))


def resolve_dfy(row: dict, audit_paths: dict[tuple[str, str, str], str]) -> str:
    key = (row["project"], row["relative_path"], row["method_name"])
    if key in audit_paths:
        return audit_paths[key]

    for cand in candidate_paths(row["project"], row["relative_path"]):
        if cand.exists():
            return str(cand)

    base = PROJECT_ROOT / row["project"]
    if not base.exists():
        return ""

    basename = Path(row["relative_path"]).name
    matches = list(base.rglob(basename))
    if not matches:
        return ""

    extractor = MultiLayerFeatureExtractor()
    method = row["method_name"]
    for path in matches:
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if extractor._extract_method_source(source, method):
            return str(path)
    return str(matches[0]) if len(matches) == 1 else ""


def extract_method_source(dfy_file: str, method_name: str) -> str:
    if not dfy_file:
        return ""
    try:
        source = Path(dfy_file).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    method_src = MultiLayerFeatureExtractor._extract_method_source(source, method_name)
    if method_src:
        return method_src
    return extract_constructor_source(source, method_name)


def extract_constructor_source(source: str, method_name: str) -> str:
    pattern = re.compile(
        rf"(?:^|\n)(?P<indent>[ \t]*)constructor\b"
        rf"(?:\s+\{{:[^}}]*\}})*\s+{re.escape(method_name)}(?![A-Za-z0-9_'])",
        re.MULTILINE,
    )
    m = pattern.search(source)
    if not m:
        return ""
    start = m.start()
    if source[start] == "\n":
        start += 1
    open_pos = source.find("{", m.end())
    if open_pos < 0:
        return source[start: min(len(source), m.end() + 1200)]
    depth = 0
    for i in range(open_pos, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[start: i + 1]
    return source[start:]


def source_review_label(row: dict, dfy_file: str, method_src: str) -> tuple[str, str, str]:
    if not method_src:
        return "inconclusive", "low", "method source could not be resolved"

    src = strip_comments(method_src)
    rel = row.get("relative_path", "")
    method = row.get("method_name", "")

    loop_count = len(re.findall(r"\bwhile\b|\bfor\s+\w+", src))
    inv_count = len(re.findall(r"^\s*invariant\b", src, re.MULTILINE))
    quant_count = len(re.findall(r"\bforall\b|\bexists\b", src))
    trigger_count = src.count("{:trigger")
    ensures_count = len(re.findall(r"^\s*ensures\b", src, re.MULTILINE))
    calc_count = len(re.findall(r"\bcalc\b", src))
    is_lemma = bool(re.search(r"^\s*(?:\{:[^}]*\}\s*)*lemma\b", src, re.MULTILINE))
    calls_lemma = bool(re.search(r"\bLemma[A-Za-z0-9_']*\s*\(", src))

    ensures_text = " ".join(re.findall(r"^\s*ensures\b[^\n]+", src, re.MULTILINE))
    has_nl_ensures = bool(re.search(r"\b\w+\s*[*/%]\s*[\w(]", ensures_text))
    has_nl_source = bool(re.search(r"\b\w+\s*[*/%]\s*[\w(]", src))
    nia_path = any(tok in (rel + " " + dfy_file) for tok in [
        "NonlinearArithmetic", "DivMod", "ModInternals", "LittleEndianNat",
    ])
    nia_name = bool(re.search(r"(Div|Mod|Mul|Pow|Nat)", method))

    if loop_count and inv_count < loop_count and quant_count == 0 and not has_nl_source:
        return (
            "missing_loop_invariant",
            "medium",
            f"loop_count={loop_count}, invariant_count={inv_count}; loop proof appears under-specified",
        )

    if has_nl_ensures or (nia_path and (has_nl_source or nia_name)):
        ops = sorted(set(re.findall(r"[*/%]", ensures_text if has_nl_ensures else src)))
        return (
            "nonlinear_arithmetic",
            "high" if has_nl_ensures else "medium",
            f"NIA signal from {'ensures' if has_nl_ensures else 'source/path'}; ops={''.join(ops) or 'path/name'}",
        )

    if quant_count and trigger_count < quant_count:
        return (
            "missing_trigger",
            "high" if trigger_count == 0 else "medium",
            f"quantifier_count={quant_count}, trigger_count={trigger_count}; trigger coverage incomplete",
        )

    if ensures_count or is_lemma or calls_lemma or calc_count:
        pieces = [f"ensures_count={ensures_count}"]
        if is_lemma:
            pieces.append("lemma declaration")
        if calls_lemma:
            pieces.append("lemma-call proof context")
        if calc_count:
            pieces.append(f"calc_count={calc_count}")
        return "missing_lemma", "medium", "; ".join(pieces)

    return "unknown", "low", "no strong source-level signal under reviewer rubric"


def sample_rows(rows: list[dict], seed: int, auto_sample_n: int) -> list[dict]:
    rng = random.Random(seed)
    manual_override = [r for r in rows if r.get("agreement") == "manual_override"]
    auto_rows = [r for r in rows if r.get("agreement") == "auto_accepted"]

    by_cat = defaultdict(list)
    for row in auto_rows:
        by_cat[row["manual_diagnosis"]].append(row)
    for group in by_cat.values():
        rng.shuffle(group)

    total_auto = sum(len(v) for v in by_cat.values())
    quotas = {
        cat: int(round(auto_sample_n * len(group) / total_auto))
        for cat, group in by_cat.items()
    }
    while sum(quotas.values()) < auto_sample_n:
        cat = max(by_cat, key=lambda c: len(by_cat[c]) - quotas.get(c, 0))
        quotas[cat] += 1
    while sum(quotas.values()) > auto_sample_n:
        cat = max(quotas, key=lambda c: quotas[c])
        quotas[cat] -= 1

    sampled = list(manual_override)
    for cat, quota in quotas.items():
        sampled.extend(by_cat[cat][:quota])
    sampled.sort(key=lambda r: int(r["id"]))
    return sampled


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="dataset/real_annotations.csv")
    ap.add_argument(
        "--audit",
        default="results/re_eval_20260414_timeouts_safe_rule_parallel_v2/merged/rq2_timeouts_per_sample_audit_merged.csv",
    )
    ap.add_argument("--seed", type=int, default=20260422)
    ap.add_argument("--auto-sample-n", type=int, default=26)
    ap.add_argument("--out-dir", default="results/label_second_review")
    args = ap.parse_args()

    ann_path = ROOT / args.annotations
    audit_paths = load_audit_paths(ROOT / args.audit)
    with ann_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    sampled = sample_rows(rows, args.seed, args.auto_sample_n)
    out_rows = []
    for row in sampled:
        dfy = resolve_dfy(row, audit_paths)
        method_src = extract_method_source(dfy, row["method_name"])
        second_label, second_conf, second_evidence = source_review_label(row, dfy, method_src)
        out_rows.append({
            "id": row["id"],
            "project": row["project"],
            "relative_path": row["relative_path"],
            "method_name": row["method_name"],
            "outcome": row["outcome"],
            "original_manual_diagnosis": row["manual_diagnosis"],
            "original_manual_confidence": row["manual_confidence"],
            "original_agreement": row["agreement"],
            "second_review_diagnosis": second_label,
            "second_review_confidence": second_conf,
            "second_review_agrees": str(second_label == row["manual_diagnosis"]).lower(),
            "second_review_evidence": second_evidence,
            "dfy_file": dfy,
            "method_source_found": str(bool(method_src)).lower(),
        })

    reviewed = [r for r in out_rows if r["second_review_diagnosis"] != "inconclusive"]
    agree = sum(r["second_review_agrees"] == "true" for r in reviewed)
    confusion = Counter(
        (r["original_manual_diagnosis"], r["second_review_diagnosis"])
        for r in reviewed
    )
    old_counts = Counter(r["original_manual_diagnosis"] for r in reviewed)
    new_counts = Counter(r["second_review_diagnosis"] for r in reviewed)
    labels = set(old_counts) | set(new_counts)
    observed = agree / len(reviewed) if reviewed else 0.0
    expected = (
        sum(old_counts[label] * new_counts[label] for label in labels) / (len(reviewed) ** 2)
        if reviewed else 0.0
    )
    kappa = (observed - expected) / (1 - expected) if reviewed and expected != 1 else None
    summary = {
        "annotation_file": args.annotations,
        "seed": args.seed,
        "sample_design": (
            "all manual_override rows plus a stratified random sample of "
            f"{args.auto_sample_n} auto_accepted rows"
        ),
        "sample_total": len(out_rows),
        "reviewed_total": len(reviewed),
        "inconclusive_total": len(out_rows) - len(reviewed),
        "agreement_count": agree,
        "agreement_rate": round(observed, 3) if reviewed else None,
        "cohen_kappa": round(kappa, 3) if kappa is not None else None,
        "sample_original_label_counts": dict(Counter(r["original_manual_diagnosis"] for r in out_rows)),
        "sample_original_agreement_counts": dict(Counter(r["original_agreement"] for r in out_rows)),
        "second_review_label_counts": dict(Counter(r["second_review_diagnosis"] for r in out_rows)),
        "confusion_original_to_second": {
            f"{old}->{new}": n
            for (old, new), n in sorted(confusion.items())
        },
        "disagreements": [
            r for r in out_rows
            if r["second_review_diagnosis"] != "inconclusive"
            and r["second_review_agrees"] != "true"
        ],
    }

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "second_review_audit.csv"
    json_path = out_dir / "second_review_summary.json"
    fieldnames = list(out_rows[0].keys()) if out_rows else []
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    with json_path.open("w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"sample_total={summary['sample_total']}")
    print(f"reviewed_total={summary['reviewed_total']}")
    print(f"agreement={agree}/{len(reviewed)} = {summary['agreement_rate']:.1%}")
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
