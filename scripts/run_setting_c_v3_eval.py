#!/usr/bin/env python3
"""
scripts/run_setting_c_v3_eval.py — Setting C-v3: Closed-loop distillation + guided LLM patch repair

Setting C-v3 = Setting C-v2 + three runtime improvements from distill_pipeline.py:

  Layer 3 output (threshold_patches.json):
    If NIA→missing_lemma error rate > 15%, override nia_slice_min_confidence to
    the recommended value, causing the diagnoser to be more conservative when
    classifying NIA as missing_lemma.

  Layer 2 output (guide_patches.json):
    Apply high-confidence hallucination warnings into CATEGORY_GUIDES at runtime.
    Downweight strategies marked ineffective in the guide text.

  Layer 1 output (lemma_utility_scores.json):
    Multiply lemma retrieval scores by (category, lemma) utility weights so that
    lemmas that helped in past resolved rounds float to the top of the ranked list,
    while lemmas associated only with failed rounds sink.

This script first runs distill_pipeline.py to refresh all three JSON outputs, then
executes the same 119-sample repair loop as Setting C/C-v2.

Usage:
  cd /path/to/DafnyDiag-artifact
  python3 scripts/run_setting_c_v3_eval.py --api-key <KEY>
  python3 scripts/run_setting_c_v3_eval.py --api-key <KEY> --resume
  python3 scripts/run_setting_c_v3_eval.py --api-key <KEY> --skip-distill
  python3 scripts/run_setting_c_v3_eval.py --api-key <KEY> --max-samples 10
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier
from dafnydiag.llm_patcher import LLMPatcher, LLMPatchResult

# ── Import shared helpers from C-v2 ──────────────────────────────────────────
# Re-use lemma indexing, token extraction, and retrieval from v2 as the base
from scripts.run_setting_c_v2_eval import (
    GLMClient,
    build_lemma_index,
    get_lemma_index,
    _extract_tokens,
    _STOPWORDS,
    load_target_samples,
    wilson_ci,
    aggregate,
    _groupby,
    compare_with_setting_d,
    _make_row,
    _safe_name,
    MERGED_AUDIT,
    UNRESOLVED_STATUSES,
)

# ── Distillation output paths ─────────────────────────────────────────────────

DISTILL_DIR          = "results/distillation"
THRESHOLD_PATCHES    = os.path.join(DISTILL_DIR, "threshold_patches.json")
GUIDE_PATCHES        = os.path.join(DISTILL_DIR, "guide_patches.json")
LEMMA_SCORES_PATH    = os.path.join(DISTILL_DIR, "lemma_utility_scores.json")


# ── Base category guides (same as C-v2, patched at runtime) ──────────────────

BASE_CATEGORY_GUIDES: dict[str, str] = {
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

_DEFAULT_GUIDE = """
## Root-cause diagnosis: {category}

Apply general repair: add `{{:vcs_split_on_every_assert}}`, insert intermediate
`assert` steps, and add `{{:timeLimitMultiplier 4}}` if needed.
"""


# ══════════════════════════════════════════════════════════════════════════════
# Distillation output loaders
# ══════════════════════════════════════════════════════════════════════════════

def run_distill_pipeline(verbose: bool = False) -> bool:
    """
    Run distill_pipeline.py to refresh the three distillation JSON outputs.
    Returns True on success.
    """
    cmd = [sys.executable, "scripts/distill_pipeline.py"]
    if verbose:
        cmd.append("--verbose")
    print("[v3] Running distill_pipeline.py ...")
    try:
        result = subprocess.run(cmd, capture_output=not verbose, text=True, timeout=120)
        if result.returncode != 0:
            print(f"  [warn] distill_pipeline.py exited {result.returncode}")
            if not verbose:
                print(result.stderr[-800:] if result.stderr else "(no stderr)")
            return False
        if not verbose and result.stdout:
            # Print summary lines only
            for line in result.stdout.splitlines():
                if any(kw in line for kw in ["Layer", "accuracy", "Saved", "Pipeline"]):
                    print(f"  {line}")
        return True
    except subprocess.TimeoutExpired:
        print("  [warn] distill_pipeline.py timed out")
        return False
    except Exception as e:
        print(f"  [warn] distill_pipeline.py failed: {e}")
        return False


def load_threshold_patches() -> dict:
    if os.path.exists(THRESHOLD_PATCHES):
        try:
            return json.load(open(THRESHOLD_PATCHES))
        except Exception as e:
            print(f"  [warn] Could not load threshold_patches.json: {e}")
    return {}


def load_guide_patches() -> list[dict]:
    if os.path.exists(GUIDE_PATCHES):
        try:
            data = json.load(open(GUIDE_PATCHES))
            return data.get("patches", [])
        except Exception as e:
            print(f"  [warn] Could not load guide_patches.json: {e}")
    return []


def load_lemma_scores() -> dict[str, float]:
    if os.path.exists(LEMMA_SCORES_PATH):
        try:
            raw = json.load(open(LEMMA_SCORES_PATH))
            return {k: float(v) for k, v in raw.items()}
        except Exception as e:
            print(f"  [warn] Could not load lemma_utility_scores.json: {e}")
    return {}


# ══════════════════════════════════════════════════════════════════════════════
# Layer 2: apply guide patches to CATEGORY_GUIDES at runtime
# ══════════════════════════════════════════════════════════════════════════════

def apply_guide_patches(
    base_guides: dict[str, str],
    patches: list[dict],
    verbose: bool = False,
) -> dict[str, str]:
    """
    Apply guide_patches to a copy of CATEGORY_GUIDES.

    Patch types:
      hallucination_warning: inject extra 'do NOT call' names into the guide
      strategy_downweight:   add a note that the strategy rarely works for this category
    """
    guides = deepcopy(base_guides)

    for p in patches:
        ptype    = p.get("type", "")
        cat      = p.get("category", "")
        confidence = p.get("confidence", "low")

        # Only apply high-confidence patches automatically
        if confidence not in ("high",):
            continue
        if cat not in guides:
            continue

        if ptype == "hallucination_warning":
            names = p.get("lemmas", [])
            if not names:
                continue
            names_str = ", ".join(f"`{n}`" for n in names[:8])
            injection = (
                f"\n**Distillation warning (Layer 2):** These lemma names were called "
                f"in failed repair attempts and caused compile errors — do NOT use them:\n"
                f"{names_str}\n"
            )
            # Inject before the closing newline of the existing warning section
            if "What NOT to do" in guides[cat]:
                guides[cat] = guides[cat].rstrip() + injection + "\n"
            else:
                guides[cat] += injection
            if verbose:
                print(f"  [L2 patch] hallucination_warning injected into {cat}: "
                      f"{', '.join(names[:4])}")

        elif ptype == "strategy_downweight":
            strat = p.get("strategy", "")
            rate  = p.get("rate", 0)
            total = p.get("total", 0)
            if not strat:
                continue
            injection = (
                f"\n**Distillation note (Layer 2):** Strategy `{strat}` has "
                f"{rate:.0%} success rate on {total} past attempts for `{cat}` — "
                f"deprioritise it; try other strategies first.\n"
            )
            guides[cat] = guides[cat].rstrip() + injection + "\n"
            if verbose:
                print(f"  [L2 patch] strategy_downweight {strat} in {cat}: "
                      f"{rate:.0%} over {total} cases")

    return guides


# ══════════════════════════════════════════════════════════════════════════════
# Layer 1: utility-weighted lemma retrieval
# ══════════════════════════════════════════════════════════════════════════════

def retrieve_relevant_lemmas_v3(
    index: list[dict],
    method_source: str,
    category: str,
    lemma_scores: dict[str, float],
    top_k: int = 8,
) -> list[str]:
    """
    Score each lemma by weighted token overlap (same as v2) then multiply
    by the per-(category, lemma) utility score from Layer 1 distillation.

    Lemmas with score_key = "{category}::{lemma_name}" that resolved past
    attempts are boosted; lemmas associated only with failures are penalised.
    """
    method_weights = _extract_tokens(method_source)

    scored = []
    for entry in index:
        name = entry["name"]
        entry_weights = _extract_tokens(name + " " + entry["signature"])
        base_score = sum(
            min(method_weights[tok], entry_weights[tok])
            for tok in method_weights
            if tok in entry_weights
        )
        if base_score <= 0:
            continue
        # Apply Layer 1 utility multiplier
        util_key = f"{category}::{name}"
        utility = lemma_scores.get(util_key, 1.0)
        adjusted = base_score * utility
        scored.append((adjusted, entry))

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


# ══════════════════════════════════════════════════════════════════════════════
# Guided prompt builder (v3)
# ══════════════════════════════════════════════════════════════════════════════

def build_guided_prompt_v3(
    method_name: str,
    method_source: str,
    error_text: str,
    diagnosis: str,
    round_num: int,
    guides: dict[str, str],
    lemma_candidates: list[str] | None = None,
) -> str:
    retry_note = (
        "" if round_num == 1
        else f"\n\nThis is attempt {round_num}. Your previous patch did not resolve "
             "the verification failure. Please try a DIFFERENT repair strategy — "
             "if you added triggers last time, try lemma calls; if you added asserts, "
             "try splitting VCs with {:vcs_split_on_every_assert}."
    )

    guide = guides.get(
        diagnosis,
        _DEFAULT_GUIDE.format(category=diagnosis or "unspecified")
    )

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


# ══════════════════════════════════════════════════════════════════════════════
# Guided LLM wrapper (v3)
# ══════════════════════════════════════════════════════════════════════════════

class GuidedGLMClientV3:
    """
    Like GuidedGLMClient (v2) but uses:
      - v3 guides (patched by Layer 2)
      - utility-weighted lemma candidates (Layer 1)
    """

    def __init__(
        self,
        base_client: GLMClient,
        diagnosis: str,
        guides: dict[str, str],
        lemma_candidates: list[str] | None = None,
    ):
        self._base           = base_client
        self._diagnosis      = diagnosis
        self._guides         = guides
        self._lemma_candidates = lemma_candidates or []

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
            guided = build_guided_prompt_v3(
                method_name=method_name,
                method_source=method_source,
                error_text=error_text,
                diagnosis=self._diagnosis,
                round_num=round_num,
                guides=self._guides,
                lemma_candidates=self._lemma_candidates if round_num <= 2 else None,
            )
        else:
            guided = prompt

        return self._base.complete(guided)


# ══════════════════════════════════════════════════════════════════════════════
# Per-sample runner
# ══════════════════════════════════════════════════════════════════════════════

def run_one_sample_v3(
    sample: dict,
    base_llm: GLMClient,
    verifier: DafnyVerifier,
    output_dir: str,
    max_proof_rounds: int,
    max_syntax_rounds: int,
    guides: dict[str, str],
    lemma_scores: dict[str, float],
    verbose: bool,
) -> dict:
    method_name = sample["method_name"]
    method_qual = sample.get("method_qual", method_name)
    dfy_file    = sample["dfy_file"]
    diagnosis   = sample.get("auto_diagnosis", "")

    work_dir = os.path.join(output_dir, "cases", _safe_name(sample))
    os.makedirs(work_dir, exist_ok=True)

    t0 = time.time()

    # Load existing baseline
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

    # Lemma retrieval with Layer 1 utility weighting
    lemma_candidates: list[str] = []
    if diagnosis == "missing_lemma":
        project_src = os.path.dirname(dfy_file)
        candidate_root = project_src
        for _ in range(6):
            if os.path.isdir(os.path.join(candidate_root, "src")) or \
               os.path.isdir(os.path.join(candidate_root, "examples")):
                break
            candidate_root = os.path.dirname(candidate_root)
        try:
            with open(dfy_file, encoding="utf-8", errors="replace") as fh:
                full_src = fh.read()
            pat = re.compile(
                rf'(?:^|\n)[ \t]*(?:ghost\s+|static\s+|opaque\s+)*'
                rf'(?:method|lemma|function)\s+{re.escape(method_name)}\b',
                re.MULTILINE,
            )
            mm = pat.search(full_src)
            method_src_for_retrieval = full_src[mm.start():mm.start()+600] if mm else full_src[:600]
        except Exception:
            method_src_for_retrieval = method_name

        index = get_lemma_index(candidate_root)
        lemma_candidates = retrieve_relevant_lemmas_v3(
            index, method_src_for_retrieval, diagnosis, lemma_scores, top_k=8
        )
        if verbose and lemma_candidates:
            print(f"  [lemma-index-v3] {len(lemma_candidates)} candidates retrieved "
                  f"(utility-weighted)")

    guided_llm = GuidedGLMClientV3(base_llm, diagnosis, guides, lemma_candidates)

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


# ══════════════════════════════════════════════════════════════════════════════
# Aggregate (v3 label)
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_v3(rows: list[dict]) -> dict:
    base = aggregate(rows)
    base["setting"] = "C-v3 (distillation-guided LLM patch)"
    return base


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Setting C-v3: Closed-loop distillation + guided LLM patch repair"
    )
    ap.add_argument("--audit-csv",          default=MERGED_AUDIT)
    ap.add_argument("--output-dir",         default="results/setting_c_v3_eval")
    ap.add_argument("--api-key",            default="",
                    help="Zhipu API key (else reads ZHIPU_API_KEY env var)")
    ap.add_argument("--model",              default="glm-4-flash")
    ap.add_argument("--max-proof-rounds",   type=int, default=3)
    ap.add_argument("--max-syntax-rounds",  type=int, default=2)
    ap.add_argument("--timeout",            type=int, default=10,
                    help="Dafny verification timeout per method (seconds)")
    ap.add_argument("--max-samples",        type=int, default=0)
    ap.add_argument("--resume",             action="store_true")
    ap.add_argument("--skip-distill",       action="store_true",
                    help="Skip running distill_pipeline.py (use existing JSON outputs)")
    ap.add_argument("--compare-with",       default="",
                    help="Path to Setting D per_sample.json for comparison")
    ap.add_argument("--verbose",            action="store_true")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("ZHIPU_API_KEY", "")
    if not api_key:
        print("ERROR: provide --api-key or set ZHIPU_API_KEY", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(DISTILL_DIR, exist_ok=True)

    # ── Step 0: Refresh distillation outputs ──────────────────────────────────
    if not args.skip_distill:
        ok = run_distill_pipeline(verbose=args.verbose)
        if not ok:
            print("[v3] Distillation pipeline failed — proceeding with existing outputs "
                  "(or defaults if none).")
    else:
        print("[v3] --skip-distill: using existing distillation outputs.")

    # ── Step 1: Load distillation outputs ─────────────────────────────────────
    threshold_patches = load_threshold_patches()
    guide_patches     = load_guide_patches()
    lemma_scores      = load_lemma_scores()

    if threshold_patches:
        rec = threshold_patches.get("recommended_nia_slice_min_confidence")
        acc = threshold_patches.get("path_b_accuracy", "?")
        n_l3 = threshold_patches.get("path_b_n", "?")
        print(f"[v3] Layer 3: Path B accuracy={acc} (n={n_l3})"
              + (f", nia_slice_min_conf override={rec}" if rec else ""))
    else:
        print("[v3] Layer 3: no threshold patches found (annotation CSV missing?)")

    if guide_patches:
        high = sum(1 for p in guide_patches if p.get("confidence") == "high")
        print(f"[v3] Layer 2: {len(guide_patches)} guide patches "
              f"({high} high-confidence, applied)")
    else:
        print("[v3] Layer 2: no guide patches found")

    if lemma_scores:
        print(f"[v3] Layer 1: {len(lemma_scores)} lemma utility scores loaded")
    else:
        print("[v3] Layer 1: no utility scores found — using uniform weights")

    # ── Step 2: Build runtime guides with Layer 2 patches applied ─────────────
    runtime_guides = apply_guide_patches(
        BASE_CATEGORY_GUIDES, guide_patches, verbose=args.verbose
    )

    # ── Step 3: Load sample pool ───────────────────────────────────────────────
    samples = load_target_samples(args.audit_csv)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    done_keys: set[str]  = set()
    existing_rows: list[dict] = []
    out_json = os.path.join(args.output_dir, "per_sample.json")
    out_csv  = os.path.join(args.output_dir, "per_sample.csv")
    out_summ = os.path.join(args.output_dir, "summary.json")
    log_path = os.path.join(args.output_dir, "run.log")

    if args.resume and os.path.exists(out_json):
        existing_rows = json.load(open(out_json))
        done_keys = {r["sample_key"] for r in existing_rows}
        samples = [s for s in samples if s["sample_key"] not in done_keys]
        print(f"[resume] Skipping {len(done_keys)} already-done samples; "
              f"{len(samples)} remaining.")

    llm      = GLMClient(api_key=api_key, model=args.model)
    verifier = DafnyVerifier(timeout_seconds=args.timeout, dafny_path="dafny")

    total    = len(samples)
    all_rows = list(existing_rows)

    print(f"\n[v3] Starting Setting C-v3 on {total} samples ...\n")

    with open(log_path, "a") as logf:
        logf.write(f"# Setting C-v3 run started {datetime.now().isoformat()}\n")
        logf.write(f"# total={total} model={args.model} "
                   f"guide_patches={len(guide_patches)} "
                   f"lemma_scores={len(lemma_scores)}\n")

        for idx, sample in enumerate(samples, 1):
            key = sample.get("sample_key", sample["id"])
            cat = sample.get("auto_diagnosis", "?")
            print(f"[{idx}/{total}] {key} (cat={cat}) ...", flush=True)

            row = run_one_sample_v3(
                sample=sample,
                base_llm=llm,
                verifier=verifier,
                output_dir=args.output_dir,
                max_proof_rounds=args.max_proof_rounds,
                max_syntax_rounds=args.max_syntax_rounds,
                guides=runtime_guides,
                lemma_scores=lemma_scores,
                verbose=args.verbose,
            )
            all_rows.append(row)

            status  = row["llm_guided_status"]
            elapsed = row["elapsed_s"]
            log_line = f"[{idx}/{total}] {key} → {status} ({elapsed}s)\n"
            logf.write(log_line)
            logf.flush()
            print(f"  → {status} ({elapsed}s)", flush=True)

            json.dump(all_rows, open(out_json, "w"), indent=2)

    # ── Write CSV ──────────────────────────────────────────────────────────────
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    # ── Write summary ──────────────────────────────────────────────────────────
    summary = aggregate_v3(all_rows)
    json.dump(summary, open(out_summ, "w"), indent=2)

    # ── Print summary ──────────────────────────────────────────────────────────
    print("\n===== Setting C-v3 Summary =====")
    print(f"  Pool:     {summary['n_samples']} samples (Setting A residuals)")
    print(f"  Resolved: {summary['n_resolved']}/{summary['n_samples']} "
          f"= {summary['fix_rate_pct']}%  CI={summary['wilson_95ci']}")
    print()
    print("  Per-category:")
    for cat, v in sorted(summary["by_category"].items()):
        pct = v['rate'] * 100
        print(f"    {cat:<28}: {v['resolved']}/{v['total']} = {pct:.0f}%")

    if args.compare_with:
        compare_with_setting_d(all_rows, args.compare_with)

    print(f"\nResults saved to {args.output_dir}/")
    print(f"Distillation outputs: {DISTILL_DIR}/")


if __name__ == "__main__":
    main()
