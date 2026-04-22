"""
MisuAdapted/corpus.py — Build and load exemplar corpus for DFS retrieval.

Two corpus tiers (mirroring Misu §3.2 / §3.4.3 design, adapted for repair):

  FAITHFUL corpus  — MBPP-DFY-50 verified Dafny methods.
    Each entry is a fully verified method with annotations.
    Used as "annotation pattern" exemplars: shows HOW invariants / asserts /
    triggers are written in verified Dafny, without a paired failing version.
    Source: benchmarks/real_projects/dafny-synthesis/MBPP-DFY-50/

  AUGMENTED corpus — DafnyDiag / DafnyPro resolved repair cases.
    Each entry is a (failing, fixed) pair extracted from run artifacts.
    These are direct timeout-repair examples and are the most relevant for our
    task, but they are NOT from the Misu paper.  All results using augmented
    exemplars must be labelled "augmented-corpus" in reports.

Exemplar record schema (JSON):
{
  "id":           str,    # unique id
  "source":       str,    # "mbpp_dfy_50" | "dafnydiag_resolved"
  "method_text":  str,    # verified / repaired method text
  "failing_text": str,    # "" for mbpp (no paired failing); original for resolved
  "description":  str,    # natural-language description or method_name
  "keywords":     [str],  # lowercase Dafny tokens for TF-IDF
  "annotation_lines": [str],  # annotation-only lines added/present
}
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import List, Optional

# Ensure project root on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dafnydiag.llm_patcher import MethodLocator


# ── Token extraction ───────────────────────────────────────────────────────────

_DAFNY_KEYWORDS = {
    "invariant", "ensures", "requires", "forall", "exists", "assert", "assume",
    "calc", "decreases", "modifies", "reads", "ghost", "lemma", "method",
    "function", "predicate", "class", "datatype", "returns", "while", "if",
    "else", "var", "seq", "set", "map", "multiset", "array", "int", "bool",
    "nat", "string", "real", "true", "false", "old", "fresh", "null", "new",
    "reveal", "opaque", "static", "abstract", "import", "module", "twostate",
    "least", "greatest", "iterator",
}

_ATTR_RE = re.compile(r"\{:[^}]+\}")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")
_ANNOTATION_PREFIXES = (
    "invariant ", "assert ", "decreases ", "forall ", "calc ", "ghost ",
    "reveal ", "ensures ", "requires ",
)


def extract_tokens(text: str) -> List[str]:
    """Extract meaningful Dafny tokens from method text for TF-IDF."""
    tokens: List[str] = []
    # Include attribute names
    for m in _ATTR_RE.finditer(text):
        tokens.append(m.group(0).lower())
    # Include all identifiers, weight keywords double
    for m in _IDENT_RE.finditer(text):
        tok = m.group(0).lower()
        tokens.append(tok)
        if tok in _DAFNY_KEYWORDS:
            tokens.append(tok)  # double-weight keywords
    return tokens


def extract_annotation_lines(method_text: str) -> List[str]:
    """Extract annotation-only lines from a method."""
    lines = []
    for ln in method_text.splitlines():
        t = ln.strip()
        if not t or t.startswith("//"):
            continue
        if any(t.startswith(p) for p in _ANNOTATION_PREFIXES):
            lines.append(t)
        elif _ATTR_RE.match(t):
            lines.append(t)
    return lines


def diff_annotations(base: str, fixed: str) -> List[str]:
    """Return annotation lines present in fixed but not in base."""
    base_set = set(extract_annotation_lines(base))
    fixed_set = set(extract_annotation_lines(fixed))
    return sorted(fixed_set - base_set)


# ── MBPP-DFY-50 loader ─────────────────────────────────────────────────────────

_MBPP_DB_PATH = os.path.join(
    os.path.dirname(__file__), "..",
    "benchmarks/real_projects/dafny-synthesis/MBPP-DFY-50/mbpp-dfy-50-examples-db.json",
)


def load_mbpp_dfy50(db_path: str = _MBPP_DB_PATH) -> List[dict]:
    """Load MBPP-DFY-50 exemplars as corpus entries."""
    with open(db_path, encoding="utf-8") as f:
        raw = json.load(f)

    entries = []
    for task_id, item in raw.items():
        code = item.get("code", "")
        spec = item.get("specification", {})
        desc = item.get("task_description", "")

        if not code.strip():
            continue

        entries.append({
            "id": f"mbpp_{task_id}",
            "source": "mbpp_dfy_50",
            "method_text": code,
            "failing_text": "",   # no paired failing version
            "description": desc or spec.get("postconditions", ""),
            "keywords": extract_tokens(code),
            "annotation_lines": extract_annotation_lines(code),
        })

    return entries


# ── DafnyDiag resolved cases loader ───────────────────────────────────────────

def _find_resolved_method_text(case_dir: str) -> Optional[str]:
    """
    Find the repaired method text in a Setting C / DafnyPro case directory.
    Looks for llm_patch.dfy in the first successful proof_round.
    """
    for rnd in sorted(os.listdir(case_dir)):
        rnd_dir = os.path.join(case_dir, rnd)
        if not os.path.isdir(rnd_dir):
            continue
        patch = os.path.join(rnd_dir, "llm_patch.dfy")
        if os.path.exists(patch):
            with open(patch, encoding="utf-8", errors="replace") as f:
                return f.read()
    # DafnyPro uses merged_method.dfy
    for rnd in sorted(os.listdir(case_dir)):
        rnd_dir = os.path.join(case_dir, rnd)
        if not os.path.isdir(rnd_dir):
            continue
        merged = os.path.join(rnd_dir, "merged_method.dfy")
        if os.path.exists(merged):
            with open(merged, encoding="utf-8", errors="replace") as f:
                return f.read()
    return None


def load_resolved_repair_cases(
    per_sample_path: str,
    cases_root: str,
    status_field: str = "llm_guided_status",
) -> List[dict]:
    """
    Load resolved repair cases from a Setting C / DafnyPro run as corpus entries.
    Extracts (failing_text, fixed_text) pairs where available.
    """
    if not os.path.exists(per_sample_path):
        return []

    with open(per_sample_path, encoding="utf-8") as f:
        rows = json.load(f)

    resolved = [r for r in rows if r.get(status_field) == "resolved"]
    locator = MethodLocator()
    entries = []

    for r in resolved:
        method_name = r.get("method_name", "")
        dfy_file = r.get("dfy_file", "")
        sample_key = r.get("sample_key", "")

        safe_key = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in str(sample_key)
        )[:80]
        case_dir_candidates = [
            os.path.join(cases_root, safe_key),
        ]

        # Find case directory
        case_dir = None
        for cd in case_dir_candidates:
            if os.path.isdir(cd):
                case_dir = cd
                break

        if case_dir is None:
            # Try scanning by prefix
            if os.path.isdir(cases_root):
                for d in os.listdir(cases_root):
                    if d.startswith(safe_key[:40]):
                        case_dir = os.path.join(cases_root, d)
                        break

        # Get the original failing method text from source file
        failing_text = ""
        if dfy_file and os.path.exists(dfy_file) and method_name:
            try:
                with open(dfy_file, encoding="utf-8", errors="replace") as f:
                    src = f.read()
                span = locator.find_span(src, method_name)
                if span:
                    failing_text = src[span.start : span.end]
            except Exception:
                pass

        # Get the fixed method text from case artifacts
        fixed_text = ""
        if case_dir:
            for sub in ["llm_guided_patch", "dafnypro_baseline"]:
                sub_dir = os.path.join(case_dir, sub)
                if os.path.isdir(sub_dir):
                    fixed_text = _find_resolved_method_text(sub_dir) or ""
                    if fixed_text:
                        break

        if not (failing_text or fixed_text):
            continue

        method_text = fixed_text or failing_text
        added_anns = diff_annotations(failing_text, fixed_text) if (failing_text and fixed_text) else []

        entries.append({
            "id": f"resolved_{safe_key[:40]}",
            "source": "dafnydiag_resolved",
            "method_text": method_text,
            "failing_text": failing_text,
            "description": method_name,
            "keywords": extract_tokens(method_text),
            "annotation_lines": extract_annotation_lines(method_text),
            "added_annotations": added_anns,
        })

    return entries


# ── Build full corpus ──────────────────────────────────────────────────────────

_DEFAULT_CACHE = os.path.join(os.path.dirname(__file__), "exemplars", "corpus.json")

_SETTING_C_PER_SAMPLE = "results/setting_c_eval/per_sample.json"
_SETTING_C_CASES = "results/setting_c_eval/cases"
_DAFNYPRO_PER_SAMPLE = "results/dafnypro_baseline_eval_v2/per_sample.json"
_DAFNYPRO_CASES = "results/dafnypro_baseline_eval_v2/cases"


def build_corpus(project_root: str = ".", cache_path: str = _DEFAULT_CACHE) -> List[dict]:
    """
    Build the full exemplar corpus and cache to disk.

    Faithful corpus:   MBPP-DFY-50 (50 verified methods)
    Augmented corpus:  DafnyDiag Setting C + DafnyPro resolved cases
    """
    entries: List[dict] = []

    # Faithful
    mbpp_path = os.path.join(
        project_root,
        "benchmarks/real_projects/dafny-synthesis/MBPP-DFY-50/mbpp-dfy-50-examples-db.json",
    )
    if os.path.exists(mbpp_path):
        mbpp = load_mbpp_dfy50(mbpp_path)
        entries.extend(mbpp)
        print(f"[corpus] MBPP-DFY-50: {len(mbpp)} faithful exemplars")
    else:
        print(f"[corpus] MBPP-DFY-50 not found at {mbpp_path}")

    # Augmented: Setting C
    sc_path = os.path.join(project_root, _SETTING_C_PER_SAMPLE)
    sc_cases = os.path.join(project_root, _SETTING_C_CASES)
    if os.path.exists(sc_path):
        sc = load_resolved_repair_cases(sc_path, sc_cases, status_field="llm_guided_status")
        entries.extend(sc)
        print(f"[corpus] Setting C resolved: {len(sc)} augmented repair exemplars")

    # Augmented: DafnyPro
    dp_path = os.path.join(project_root, _DAFNYPRO_PER_SAMPLE)
    dp_cases = os.path.join(project_root, _DAFNYPRO_CASES)
    if os.path.exists(dp_path):
        dp = load_resolved_repair_cases(dp_path, dp_cases, status_field="dafnypro_baseline_status")
        entries.extend(dp)
        print(f"[corpus] DafnyPro resolved: {len(dp)} augmented repair exemplars")

    # Deduplicate by id
    seen: set[str] = set()
    unique = []
    for e in entries:
        if e["id"] not in seen:
            seen.add(e["id"])
            unique.append(e)

    # Cache
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(unique, f, indent=2, ensure_ascii=False)
    print(f"[corpus] Total: {len(unique)} exemplars → {cache_path}")
    return unique


def load_corpus(cache_path: str = _DEFAULT_CACHE, project_root: str = ".") -> List[dict]:
    """Load corpus from cache, rebuilding if necessary."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    print(f"[corpus] Cache not found, building from scratch...")
    return build_corpus(project_root, cache_path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    cache = os.path.join(os.path.dirname(__file__), "exemplars", "corpus.json")
    if args.rebuild and os.path.exists(cache):
        os.remove(cache)
    corpus = load_corpus(cache, args.project_root)
    sources = {}
    for e in corpus:
        sources[e["source"]] = sources.get(e["source"], 0) + 1
    print(f"Corpus: {len(corpus)} entries — {sources}")
