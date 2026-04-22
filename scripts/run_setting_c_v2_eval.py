#!/usr/bin/env python3
"""
scripts/run_setting_c_v2_eval.py — Setting C-v2: Diagnosis-guided + lemma-index LLM patch repair

Extends Setting C with static lemma retrieval for missing_lemma cases:
  For missing_lemma methods, before building the prompt, grep the project's .dfy
  files for lemmas whose names/ensures contain terms that overlap with the failing
  method's ensures/requires.  Up to 8 candidate lemma signatures are injected into
  the prompt so GLM can pick the right one to call.

  Setting D:   vague one-liner hint
  Setting C:   category-specific repair guide (3-4 actions + examples)
  Setting C-v2: Setting C + static lemma-index retrieval for missing_lemma

Pool = same 123 methods unresolved by Setting A.

LLM: GLM-4-Flash via Zhipu AI API (same model as Setting D)

Output:
  results/setting_c_eval/
    per_sample.json   — per-sample results
    per_sample.csv    — same, CSV
    summary.json      — aggregate metrics + per-category breakdown
    run.log           — progress log

Usage:
  cd /path/to/DafnyDiag-artifact
  export ZHIPU_API_KEY="<your-key>"
  python3 scripts/run_setting_c_eval.py

  # dry run on first 5 samples (API calls do happen):
  python3 scripts/run_setting_c_eval.py --max-samples 5

  # resume interrupted run:
  python3 scripts/run_setting_c_eval.py --resume

  # compare with Setting D when done:
  python3 scripts/run_setting_c_v2_eval.py --compare-with results/llm_patch_eval_v1/per_sample.json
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
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier
from dafnydiag.llm_patcher import LLMPatcher, LLMPatchResult


# ── GLM-4-Flash client (same as Setting D) ────────────────────────────

class GLMClient:
    BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

    def __init__(self, api_key: str, model: str = "glm-4-flash",
                 max_tokens: int = 4096, temperature: float = 0.1):
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, prompt: str, retries: int = 4, backoff: float = 3.0) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }).encode("utf-8")
        last_exc = None
        for attempt in range(1, retries + 1):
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
                last_exc = e
                if attempt < retries:
                    wait = backoff * attempt
                    print(f"    [GLM retry {attempt}/{retries}] {e} — retrying in {wait:.0f}s")
                    time.sleep(wait)
        raise RuntimeError(f"GLM request failed after {retries} attempts: {last_exc}")


# ── Static lemma index (for missing_lemma retrieval) ─────────────────

import glob as _glob

def build_lemma_index(project_dir: str) -> list[dict]:
    """
    Scan all .dfy files under project_dir and extract lemma signatures.
    Each entry: {name, signature, file_rel, keywords}
    """
    entries = []
    base = os.path.abspath(project_dir)
    sig_re = re.compile(
        r'^\s*(?:ghost\s+|static\s+|opaque\s+)*lemma\s+(\w+)\s*'
        r'(\([^)]*\))?\s*$',
        re.MULTILINE,
    )
    clause_re = re.compile(r'^\s*(requires|ensures|decreases)\s+(.+)', re.MULTILINE)

    for dfy_path in _glob.glob(os.path.join(base, "**", "*.dfy"), recursive=True):
        try:
            src = open(dfy_path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        rel = os.path.relpath(dfy_path, base)
        for m in sig_re.finditer(src):
            name = m.group(1)
            # Collect the signature: declaration line + next 4 lines (requires/ensures)
            start = m.start()
            snippet_lines = src[start:start + 400].splitlines()[:6]
            # Stop at first '{' line (body start)
            sig_lines = []
            for ln in snippet_lines:
                if "{" in ln and not ln.strip().startswith("requires") \
                        and not ln.strip().startswith("ensures"):
                    break
                sig_lines.append(ln.rstrip())
            signature = "\n".join(sig_lines).strip()
            # Keywords: tokens from name + ensures clauses
            kw_text = name.lower()
            for cm in clause_re.finditer(signature):
                kw_text += " " + cm.group(2).lower()
            keywords = set(re.findall(r'[a-z][a-z0-9]*', kw_text))
            entries.append({
                "name":      name,
                "signature": signature,
                "file_rel":  rel,
                "keywords":  keywords,
            })
    return entries


_STOPWORDS = {
    "a", "an", "the", "is", "are", "in", "of", "to", "for", "and", "or",
    "by", "at", "it", "if", "as", "be", "do", "so", "on", "no", "not",
    "that", "this", "with", "from", "all", "any", "has", "have", "get",
    "set", "let", "var", "val", "int", "nat", "bool", "true", "false",
    "returns", "requires", "ensures", "decreases", "modifies", "reads",
    "lemma", "method", "function", "predicate", "ghost", "static", "opaque",
    "forall", "exists", "old", "new", "then", "else", "while", "match",
    "case", "return", "import", "module", "class", "trait", "datatype",
    "type", "seq", "set", "map", "multiset", "array", "string", "char",
    "x", "y", "z", "n", "m", "k", "d", "p", "q", "i", "j", "s", "t",
}


def _extract_tokens(text: str) -> dict[str, int]:
    """
    Extract weighted tokens from text.
    CamelCase identifiers split into sub-words and given weight 3.
    Lowercase identifiers (length >= 3) given weight 1.
    Stopwords excluded.
    """
    weights: dict[str, int] = {}
    # CamelCase tokens (function/type names) — split and keep originals
    for camel in re.findall(r'\b[A-Z][A-Za-z0-9]+', text):
        parts = re.findall(r'[A-Z][a-z0-9]*', camel)
        for p in parts:
            tok = p.lower()
            if tok not in _STOPWORDS and len(tok) >= 3:
                weights[tok] = weights.get(tok, 0) + 3
        # Also keep the full camelCase name lower-cased for exact match
        full = camel.lower()
        if full not in _STOPWORDS:
            weights[full] = weights.get(full, 0) + 5
    # Plain lowercase tokens
    for tok in re.findall(r'\b[a-z][a-z0-9]{2,}\b', text):
        if tok not in _STOPWORDS:
            weights[tok] = weights.get(tok, 0) + 1
    return weights


def retrieve_relevant_lemmas(
    index: list[dict],
    method_source: str,
    top_k: int = 8,
) -> list[str]:
    """
    Score each lemma by weighted token overlap with the method source.
    Prioritises CamelCase identifiers (function/type names) over plain words.
    """
    method_weights = _extract_tokens(method_source)

    scored = []
    for entry in index:
        # Build entry weight map from name + ensures/requires tokens
        entry_weights = _extract_tokens(entry["name"] + " " + entry["signature"])
        # Score = sum of min(method_weight, entry_weight) for shared tokens
        score = sum(
            min(method_weights[tok], entry_weights[tok])
            for tok in method_weights
            if tok in entry_weights
        )
        if score > 0:
            scored.append((score, entry))
    scored.sort(key=lambda x: -x[0])

    seen_names: set[str] = set()
    results = []
    for _, entry in scored:
        if entry["name"] not in seen_names:
            seen_names.add(entry["name"])
            results.append(f"// [{entry['file_rel']}]\n{entry['signature']}")
        if len(results) >= top_k:
            break
    return results


# Lazily built per-project index cache
_LEMMA_INDEX_CACHE: dict[str, list[dict]] = {}

def get_lemma_index(project_dir: str) -> list[dict]:
    if project_dir not in _LEMMA_INDEX_CACHE:
        _LEMMA_INDEX_CACHE[project_dir] = build_lemma_index(project_dir)
    return _LEMMA_INDEX_CACHE[project_dir]


# ── Category-specific repair guides ──────────────────────────────────

CATEGORY_GUIDES: dict[str, str] = {
    "missing_trigger": """
## Root-cause diagnosis: MISSING QUANTIFIER TRIGGER

The verification timed out because Z3's E-matching heuristic cannot find the
right ground terms to instantiate a `forall` or `exists` quantifier.

**Concrete repair actions (try in order):**
1. Add `{:trigger f(x)}` inside the outermost `forall`/`exists` that appears
   in the method or its called lemmas. Choose as trigger the function application
   that appears in both the antecedent and consequent.
   ```dafny
   // BEFORE:
   forall x :: P(x) ==> Q(f(x))
   // AFTER:
   forall x :: {:trigger f(x)} P(x) ==> Q(f(x))
   ```
2. Add `{:vcs_split_on_every_assert}` on the method to isolate the failing VC.
3. If the forall appears in a lemma call argument, add an explicit `assert`
   statement before the call to force ground-term instantiation.
4. Add `{:timeLimitMultiplier 4}` on the method as a last resort.

**What NOT to do:** Do NOT add triggers on standalone statements — triggers
are only valid *inside* quantifier bodies (`forall x :: {:trigger ...}`).
""",

    "missing_lemma": """
## Root-cause diagnosis: MISSING INTERMEDIATE LEMMA CALL

The verification timed out because Z3 cannot close a proof gap that requires
an algebraic or structural fact not directly visible in the method body.
The method likely calls a helper lemma that itself cannot close its obligations,
or the method body is missing a required lemma invocation.

**Concrete repair actions (try in order):**
1. Add `{:vcs_split_on_every_assert}` on the method — this decomposes the
   large VC into per-assert sub-VCs, each solvable within the time limit.
2. Add `{:timeLimitMultiplier 2}` (then 4 if needed) to give Z3 more time.
3. Insert explicit `assert` steps to bridge the proof gap:
   ```dafny
   // Introduce intermediate assertions that lead from requires to ensures
   assert IntermediateFact(x, y);
   assert FinalClaim(x, y);
   ```
4. If the method uses a `calc` block, split it into smaller `calc` segments
   with explicit justification hints:
   ```dafny
   calc {
     a;
     == { LemmaA(x); }
     b;
   }
   ```

**What NOT to do:**
- Do NOT change the method signature, requires, or ensures.
- Do NOT invent lemma names. The following names were hallucinated in past
  repair attempts and do NOT exist in dafny-libraries — calling them will
  cause a compile error:
  `LemmaModProperties`, `LemmaQuotientAndRemainder`, `LemmaModInductionForall2`,
  `LemmaFilterDistributesOverConcat`, `LemmaSeqSub`, `LemmaSeqAdd`.
  (Note: `LemmaToNatLeftEqToNatRight` does NOT exist; the correct name is
  `LemmaToNatLeftEqToNatRightAuto`.)
- ONLY call lemmas whose exact signatures appear in the
  'Potentially relevant lemmas' section above.
""",

    "nonlinear_arithmetic": """
## Root-cause diagnosis: NONLINEAR ARITHMETIC (NIA)

The verification timed out because the proof obligation involves variable
multiplication, division, or modulo (e.g., `x * y`, `x / d`, `x % m`), which
exceeds Z3's default linear arithmetic decision procedure.

**Concrete repair actions (try in order):**
1. Add `{:vcs_split_on_every_assert}` to isolate the NIA sub-obligation.
2. Insert a call to the appropriate dafny-libraries induction lemma if the
   proof follows an inductive argument over multiplication/division/modulo:
   ```dafny
   LemmaMulInductionAuto(n, x => ...);   // for * induction
   LemmaDivInductionAuto(d, x => ...);   // for / or % induction
   ```
3. Add explicit `assert` steps that reduce the NIA fact to smaller linear steps:
   ```dafny
   assert a * b == a * (b - 1) + a;   // unfold one step
   ```
4. Use a `calc` block to chain equalities step-by-step with lemma hints.
5. Add `{:timeLimitMultiplier 8}` — NIA sometimes just needs more Z3 time
   when the search space is small.

**Critical:** For NIA, annotation changes rarely help if Z3's nl_sat is not
engaged. Focus on *decomposing* the obligation rather than adding triggers.
""",

    "unknown": """
## Root-cause diagnosis: UNKNOWN (insufficient signal)

The automated diagnosis could not determine the root cause with confidence.
Apply a general-purpose repair strategy:

**Concrete repair actions (try in order):**
1. Add `{:vcs_split_on_every_assert}` on the method — works for both trigger
   and lemma-gap issues.
2. Add `{:timeLimitMultiplier 4}` for a quick win on budget-limited VCs.
3. Inspect the ensures clauses: if they involve `*`, `/`, or `%`, treat this
   as a nonlinear arithmetic case and add NIA-specific lemma calls.
4. If the method has quantifiers, add `{:trigger f(x)}` on the relevant
   `forall`/`exists`.
5. Insert intermediate `assert` steps to guide Z3 through the proof.
""",
}

# Fallback for any category not in the dict
_DEFAULT_GUIDE = """
## Root-cause diagnosis: {category}

Apply general repair: add `{{:vcs_split_on_every_assert}}`, insert intermediate
`assert` steps, and add `{{:timeLimitMultiplier 4}}` if needed.
"""


def build_guided_prompt(
    method_name: str,
    method_source: str,
    error_text: str,
    diagnosis: str,
    round_num: int,
    lemma_candidates: list[str] | None = None,
) -> str:
    """
    Build a Setting C-v2 prompt: category-specific guide + optional lemma candidates
    (injected for missing_lemma diagnosis only).
    """
    retry_note = (
        "" if round_num == 1
        else f"\n\nThis is attempt {round_num}. Your previous patch did not resolve "
             "the verification failure. Please try a DIFFERENT repair strategy — "
             "if you added triggers last time, try lemma calls; if you added asserts, "
             "try splitting VCs with {:vcs_split_on_every_assert}."
    )

    guide = CATEGORY_GUIDES.get(
        diagnosis,
        _DEFAULT_GUIDE.format(category=diagnosis or "unspecified")
    )

    # For missing_lemma: append retrieved lemma candidates
    lemma_section = ""
    if diagnosis == "missing_lemma" and lemma_candidates:
        lemma_section = (
            "\n## Potentially relevant lemmas in this project\n"
            "These lemmas exist in the codebase and may be the missing piece.\n"
            "Call one or more of them inside the method body if appropriate:\n"
            "```dafny\n"
            + "\n\n".join(lemma_candidates)
            + "\n```\n"
        )

    return f"""You are a Dafny 4.x formal verification expert.
The following Dafny method fails to verify (timeout or proof failure).{retry_note}
{guide}{lemma_section}
## Method: {method_name}
```dafny
{method_source}
```

## Verification output
```
{error_text or "(no specific error — verification timed out)"}
```

## Dafny 4.x syntax reference (avoid these common mistakes)
- Loop invariant: `invariant <expr>` inside `while` body (NOT standalone)
- Assert: `assert <expr>;` — semicolon required
- Lemma call: `LemmaName(args);` — no `call` keyword
- Trigger: `forall x :: {{:trigger f(x)}} P(x)` — ONLY inside quantifiers
- Method attribute: `{{:vcs_split_on_every_assert}}` or `{{:timeLimitMultiplier N}}` before `method`/`lemma`
- Calc block: every `==` step needs `{{ hint_stmt; }}` braces; count braces carefully
- No semicolon after `}}` closing a block

## Output format
Return a SINGLE ```dafny ... ``` code block with the complete fixed method.
After the block, briefly explain your repair strategy.
"""


# ── Guided patcher: wraps LLMPatcher with a custom prompt injector ────

class GuidedGLMClient:
    """
    Thin wrapper around GLMClient that intercepts the prompt produced by
    LLMPatcher._build_proof_prompt and replaces it with our guided version.

    Strategy: we subclass nothing — instead we pre-populate `diagnosis_hint`
    with a sentinel, then post-intercept at the .complete() level by checking
    whether the prompt contains that sentinel and rebuilding it.

    Simpler approach used here: store (method_name, method_source, error_text,
    diagnosis, round) metadata on self and override complete().
    """

    def __init__(self, base_client: GLMClient, diagnosis: str,
                 lemma_candidates: list[str] | None = None):
        self._base = base_client
        self._diagnosis = diagnosis
        self._lemma_candidates = lemma_candidates or []

    def complete(self, prompt: str) -> str:
        """
        Intercept the prompt from LLMPatcher and rebuild it with guided content
        + lemma candidates (for missing_lemma only).
        """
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
                lemma_candidates=self._lemma_candidates if round_num <= 2 else None,
            )
        else:
            guided = prompt

        return self._base.complete(guided)


# ── Setting A audit CSV ───────────────────────────────────────────────

MERGED_AUDIT = (
    "results/re_eval_20260414_timeouts_safe_rule_parallel_v2/"
    "merged/rq2_timeouts_per_sample_audit_merged.csv"
)

UNRESOLVED_STATUSES = {"unresolved", "skipped", "apply_failed"}


def load_target_samples(audit_csv: str) -> list[dict]:
    rows = list(csv.DictReader(open(audit_csv, newline="")))
    rows = [r for r in rows if r["rule_status"] in UNRESOLVED_STATUSES]
    return [r for r in rows if os.path.exists(r["dfy_file"])]


# ── Per-sample runner ─────────────────────────────────────────────────

def run_one_sample(
    sample: dict,
    base_llm: GLMClient,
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

    # Load existing baseline file_result if available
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
        return _make_row(sample, "not_found", 0, [], "not in initial failing list",
                         time.time() - t0)

    # For missing_lemma: retrieve relevant lemmas from the project
    lemma_candidates: list[str] = []
    if diagnosis == "missing_lemma":
        project_src = os.path.dirname(dfy_file)
        # Walk up to find the project root (contains a src/ or examples/ dir)
        candidate = project_src
        for _ in range(6):
            if os.path.isdir(os.path.join(candidate, "src")) or \
               os.path.isdir(os.path.join(candidate, "examples")):
                break
            candidate = os.path.dirname(candidate)
        try:
            with open(dfy_file, encoding="utf-8", errors="replace") as fh:
                full_src = fh.read()
            # Extract just the failing method source for retrieval
            pat = re.compile(
                rf'(?:^|\n)[ \t]*(?:ghost\s+|static\s+|opaque\s+)*'
                rf'(?:method|lemma|function)\s+{re.escape(method_name)}\b',
                re.MULTILINE,
            )
            mm = pat.search(full_src)
            method_src_for_retrieval = full_src[mm.start():mm.start()+600] if mm else full_src[:600]
        except Exception:
            method_src_for_retrieval = method_name

        index = get_lemma_index(candidate)
        lemma_candidates = retrieve_relevant_lemmas(index, method_src_for_retrieval, top_k=8)
        if verbose and lemma_candidates:
            print(f"  [lemma-index] {len(lemma_candidates)} candidates retrieved")

    # Wrap the base LLM with the guided interceptor for this sample's diagnosis
    guided_llm = GuidedGLMClient(base_llm, diagnosis, lemma_candidates)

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
            diagnosis_hint=diagnosis,    # still passed so LLMPatcher logs it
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
        "id":              sample["id"],
        "sample_key":      sample["sample_key"],
        "project":         sample["project"],
        "method_name":     sample["method_name"],
        "auto_diagnosis":  sample.get("auto_diagnosis", ""),
        "rule_status":     sample.get("rule_status", ""),
        "llm_guided_status": final_status,
        "total_rounds":    total_rounds,
        "round_results":   "|".join(round_results),
        "elapsed_s":       round(elapsed_s, 1),
        "error":           error,
    }


def _safe_name(sample: dict) -> str:
    key = sample.get("sample_key", sample.get("id", "unknown"))
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(key))[:80]


# ── Aggregate metrics ─────────────────────────────────────────────────

def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def aggregate(rows: list[dict]) -> dict:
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
        "setting":       "C (diagnosis-guided LLM patch)",
        "n_samples":     n,
        "n_resolved":    k,
        "fix_rate":      round(k / n, 4) if n else 0,
        "fix_rate_pct":  round(k / n * 100, 1) if n else 0,
        "wilson_95ci":   [round(lo * 100, 1), round(hi * 100, 1)],
        "by_category":   by_cat,
        "by_project":    by_proj,
        "status_counts": dict(Counter(r["llm_guided_status"] for r in rows)),
    }


def _groupby(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    return groups


def compare_with_setting_d(setting_c_rows: list[dict], setting_d_path: str) -> None:
    """Print a side-by-side comparison of Setting C vs Setting D."""
    try:
        setting_d = json.load(open(setting_d_path))
    except Exception as e:
        print(f"  [compare] Cannot load Setting D results: {e}")
        return

    d_by_key = {r["sample_key"]: r for r in setting_d}
    cats = sorted({r["auto_diagnosis"] for r in setting_c_rows})

    print("\n===== Setting C vs Setting D Comparison =====")
    print(f"{'Category':<25}  {'D resolved':>12}  {'C resolved':>12}  {'Delta':>8}")
    print("-" * 65)

    for cat in cats:
        c_group = [r for r in setting_c_rows if r["auto_diagnosis"] == cat]
        d_group = [r for r in setting_d if r.get("auto_diagnosis") == cat]
        c_res = sum(1 for r in c_group if r["llm_guided_status"] == "resolved")
        d_res = sum(1 for r in d_group if r.get("llm_patch_status") == "resolved")
        nc = len(c_group)
        nd = len(d_group)
        delta = f"+{c_res - d_res}" if c_res >= d_res else str(c_res - d_res)
        print(f"  {cat:<23}  {d_res}/{nd:>3} ({d_res/nd*100 if nd else 0:.0f}%)  "
              f"{c_res}/{nc:>3} ({c_res/nc*100 if nc else 0:.0f}%)  {delta:>8}")

    c_total = sum(1 for r in setting_c_rows if r["llm_guided_status"] == "resolved")
    d_total = sum(1 for r in setting_d if r.get("llm_patch_status") == "resolved")
    nc_all = len(setting_c_rows)
    nd_all = len(setting_d)
    delta_all = f"+{c_total - d_total}" if c_total >= d_total else str(c_total - d_total)
    print("-" * 65)
    print(f"  {'TOTAL':<23}  {d_total}/{nd_all:>3} ({d_total/nd_all*100 if nd_all else 0:.1f}%)  "
          f"{c_total}/{nc_all:>3} ({c_total/nc_all*100 if nc_all else 0:.1f}%)  {delta_all:>8}")
    print()


# ── Main ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Setting C: Diagnosis-guided LLM patch repair"
    )
    ap.add_argument("--audit-csv", default=MERGED_AUDIT)
    ap.add_argument("--output-dir", default="results/setting_c_v2_eval")
    ap.add_argument("--api-key", default="",
                    help="Zhipu API key (else reads ZHIPU_API_KEY env var)")
    ap.add_argument("--model", default="glm-4-flash")
    ap.add_argument("--max-proof-rounds", type=int, default=3)
    ap.add_argument("--max-syntax-rounds", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=10,
                    help="Dafny verification timeout per method (seconds)")
    ap.add_argument("--max-samples", type=int, default=0,
                    help="Limit to first N samples (0=all)")
    ap.add_argument("--resume", action="store_true",
                    help="Skip samples already written to per_sample.json")
    ap.add_argument("--compare-with", default="",
                    help="Path to Setting D per_sample.json for comparison")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("ZHIPU_API_KEY", "")
    if not api_key:
        print("ERROR: provide --api-key or set ZHIPU_API_KEY", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "run.log")
    out_json = os.path.join(args.output_dir, "per_sample.json")
    out_csv  = os.path.join(args.output_dir, "per_sample.csv")
    out_summ = os.path.join(args.output_dir, "summary.json")

    # Load pool
    samples = load_target_samples(args.audit_csv)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    # Resume: skip already-done
    done_keys: set[str] = set()
    existing_rows: list[dict] = []
    if args.resume and os.path.exists(out_json):
        existing_rows = json.load(open(out_json))
        done_keys = {r["sample_key"] for r in existing_rows}
        samples = [s for s in samples if s["sample_key"] not in done_keys]
        print(f"[resume] Skipping {len(done_keys)} already-done samples; "
              f"{len(samples)} remaining.")

    llm      = GLMClient(api_key=api_key, model=args.model)
    verifier = DafnyVerifier(timeout_seconds=args.timeout, dafny_path="dafny")

    total = len(samples)
    all_rows = list(existing_rows)

    with open(log_path, "a") as logf:
        logf.write(f"# Setting C-v2 run started {datetime.now().isoformat()}\n")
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

            status = row["llm_guided_status"]
            elapsed = row["elapsed_s"]
            log_line = f"[{idx}/{total}] {key} → {status} ({elapsed}s)\n"
            logf.write(log_line)
            logf.flush()
            print(f"  → {status} ({elapsed}s)", flush=True)

            # Save incrementally after each sample
            json.dump(all_rows, open(out_json, "w"), indent=2)

    # Write CSV
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    # Write summary
    summary = aggregate(all_rows)
    json.dump(summary, open(out_summ, "w"), indent=2)

    # Print summary
    print("\n===== Setting C-v2 Summary =====")
    print(f"  Pool:     {summary['n_samples']} samples (Setting A residuals)")
    print(f"  Resolved: {summary['n_resolved']}/{summary['n_samples']} "
          f"= {summary['fix_rate_pct']}%  CI={summary['wilson_95ci']}")
    print()
    print("  Per-category:")
    for cat, v in sorted(summary["by_category"].items()):
        pct = v['rate'] * 100
        print(f"    {cat:<28}: {v['resolved']}/{v['total']} = {pct:.0f}%")

    # Compare with Setting D if requested
    if args.compare_with:
        compare_with_setting_d(all_rows, args.compare_with)

    print(f"\nResults saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
