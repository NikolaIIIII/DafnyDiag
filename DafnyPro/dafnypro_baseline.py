"""
DafnyPro-style baseline patcher (Algorithm 1) adapted to DafnyDiag timeout pool.

Two modes are supported (controlled by DafnyProBaselinePatcher.mode):
  "adapted"  — N=3, allow {:vcs_split_on_every_assert} (matches DafnyDiag Setting D budget)
  "faithful" — N=10, forbid {:vcs_split_on_every_assert} (closer to DafnyPro paper)

Soundness guarantees:
  - assume lines are NEVER emitted by merge_annotations (forbidden regardless of mode).
  - syntax-fix sub-rounds re-apply merge_annotations + validate_signature before accepting
    any LLM output; they cannot bypass the diff-check.
  - validate_signature rejects any candidate that changes method name, kind, requires,
    or ensures vs. the base method for that attempt.
  - {:vcs_split_on_every_assert} is only allowed in "adapted" mode.
  - Budget-altering attrs (timeLimitMultiplier, resourceLimit) are always forbidden.
"""

from __future__ import annotations

import difflib
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from dafnydiag.verifier import DafnyVerifier, FileVerificationResult, MethodVerificationResult
from dafnydiag.llm_patcher import DafnyResolver, MethodLocator


_ERROR_RE = re.compile(r"^(.+\.dfy)\((\d+),(\d+)\): Error: (.+)$", re.MULTILINE)


# ── Code extraction ────────────────────────────────────────────────────────────

def _extract_code_block(response: str) -> str:
    m = re.search(r"```dafny\s*(.*?)```", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)```", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    return ""


# ── Annotation / merge helpers ─────────────────────────────────────────────────

def _strip_dafny_attrs(s: str) -> str:
    return re.sub(r"\{:[^}]*\}", "", s)


def _normalize_for_diff(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _is_annotation_line(line: str) -> bool:
    """
    True if this line is annotation-like for skeleton-comparison purposes.
    NOTE: assume IS annotation-like (not executable code), but it is still
    forbidden from the merged output — see _is_safe_annotation_line.
    """
    t = line.strip()
    if not t:
        return True
    if t.startswith("//") or t.startswith("/*") or t.startswith("*/") or t.startswith("*"):
        return True
    annotation_prefixes = (
        "invariant ",
        "assert ",
        "assume ",   # annotation-like for diff; but NOT safe to emit — banned below
        "decreases ",
        "forall ",
        "calc ",
        "ghost ",
        "reveal ",
    )
    if any(t.startswith(p) for p in annotation_prefixes):
        return True
    if t.startswith("{:") and t.endswith("}"):
        return True
    return False


def _is_safe_standalone_attribute_line(line: str, allow_vcs_split: bool) -> bool:
    """
    True if this standalone attribute line is safe to include in merged output.
    Budget-altering attrs are always forbidden.
    {:vcs_split_on_every_assert} is only allowed when allow_vcs_split=True.
    """
    t = line.strip()
    if not (t.startswith("{:") and t.endswith("}")):
        return False
    body = t[2:-1].strip()
    lowered = body.lower()
    if "timelimitmultiplier" in lowered or "resourcelimit" in lowered or "verify" in lowered:
        return False
    if body == "vcs_split_on_every_assert":
        return allow_vcs_split
    return False


def _is_safe_annotation_line(line: str, allow_vcs_split: bool) -> bool:
    """
    True if this line is safe to include in the merged output.
    assume is explicitly FORBIDDEN regardless of allow_vcs_split.
    """
    t = line.strip()
    if not t:
        return True
    if t.startswith("//") or t.startswith("/*") or t.startswith("*/") or t.startswith("*"):
        return True
    # assume is ALWAYS forbidden in merged output (soundness).
    if re.match(r"assume\b", t):
        return False
    if t.startswith("{:") and t.endswith("}"):
        return _is_safe_standalone_attribute_line(line, allow_vcs_split)
    return _is_annotation_line(line)


def _anchor_key(line: str) -> str:
    no_comment = re.sub(r"//.*$", "", line)
    return _normalize_for_diff(_strip_dafny_attrs(no_comment))


def _split_anchors_and_annotations(
    lines: List[str],
) -> Tuple[List[str], List[List[str]], List[str]]:
    anchors: List[str] = []
    ann_before: List[List[str]] = []
    buf: List[str] = []
    for ln in lines:
        if _is_annotation_line(ln):
            buf.append(ln)
            continue
        ann_before.append(buf)
        buf = []
        anchors.append(ln)
    suffix = buf
    return anchors, ann_before, suffix


def merge_annotations(
    base_method: str,
    candidate_method: str,
    allow_vcs_split: bool = True,
) -> str:
    """
    Merge candidate into base while preventing executable code edits.

    Guarantees:
      - Non-annotation (executable/spec) lines are always taken from base.
      - Only annotation-safe lines from candidate are inserted.
      - assume lines from candidate are always stripped.
      - {:vcs_split_on_every_assert} is stripped when allow_vcs_split=False.
    """
    base_lines = base_method.splitlines(keepends=True)
    cand_lines = candidate_method.splitlines(keepends=True)

    base_anchors, _, _ = _split_anchors_and_annotations(base_lines)
    cand_anchors, cand_ann_before, cand_suffix = _split_anchors_and_annotations(cand_lines)

    base_keys = [_anchor_key(ln) for ln in base_anchors]
    cand_keys = [_anchor_key(ln) for ln in cand_anchors]

    def _safe(ln: str) -> bool:
        return _is_safe_annotation_line(ln, allow_vcs_split)

    if base_keys == cand_keys and len(cand_ann_before) == len(base_anchors):
        merged: List[str] = []
        for i, anchor in enumerate(base_anchors):
            for ann in cand_ann_before[i]:
                if _safe(ann):
                    merged.append(ann)
            merged.append(anchor)
        for ann in cand_suffix:
            if _safe(ann):
                merged.append(ann)
        return "".join(merged)

    # Conservative fallback: use SequenceMatcher but never change non-annotation lines.
    sm = difflib.SequenceMatcher(a=base_lines, b=cand_lines)
    merged2: List[str] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            merged2.extend(base_lines[i1:i2])
            continue
        if tag == "delete":
            for bl in base_lines[i1:i2]:
                if _is_annotation_line(bl):
                    continue
                merged2.append(bl)
            continue
        if tag == "insert":
            for ln in cand_lines[j1:j2]:
                if _safe(ln):
                    merged2.append(ln)
            continue
        base_chunk = base_lines[i1:i2]
        cand_chunk = cand_lines[j1:j2]
        if len(base_chunk) == len(cand_chunk):
            for bl, cl in zip(base_chunk, cand_chunk):
                if _is_annotation_line(bl) and _is_annotation_line(cl) and _safe(cl):
                    merged2.append(cl)
                else:
                    merged2.append(bl)
        else:
            merged2.extend(base_chunk)
            for ln in cand_chunk:
                if _safe(ln):
                    merged2.append(ln)

    return "".join(merged2)


# ── Signature validation ───────────────────────────────────────────────────────

_DECL_KW_RE = re.compile(
    r"\b(method|function|lemma|predicate|iterator"
    r"|twostate\s+lemma|least\s+lemma|greatest\s+lemma)\s+"
    r"(?:\{:[^}]*\}\s*)*"
    r"([A-Za-z_][A-Za-z0-9_']*)",
    re.MULTILINE,
)


def _extract_method_components(method_text: str) -> Optional[Dict[str, Any]]:
    """
    Extract structural components from a standalone method text.
    Returns None if the text cannot be parsed as a Dafny declaration.
    """
    kw_m = _DECL_KW_RE.search(method_text)
    if not kw_m:
        return None
    kind = re.sub(r"\s+", " ", kw_m.group(1)).strip()
    name = kw_m.group(2)

    # Find body-opening { using the same logic as MethodLocator (reuse static method).
    body_open = MethodLocator._find_body_open(method_text, 0)
    if body_open < 0:
        return None
    header = method_text[:body_open]

    # Strip comments for cleaner clause parsing.
    header_clean = re.sub(r"//[^\n]*", "", header)
    header_clean = re.sub(r"/\*.*?\*/", "", header_clean, flags=re.DOTALL)

    requires: List[str] = []
    ensures: List[str] = []
    for ln in header_clean.splitlines():
        t = ln.strip()
        if t.startswith("requires ") or t == "requires":
            requires.append(re.sub(r"\s+", " ", t))
        elif t.startswith("ensures ") or t == "ensures":
            ensures.append(re.sub(r"\s+", " ", t))

    return {"kind": kind, "name": name, "requires": requires, "ensures": ensures}


def validate_signature(base_method: str, candidate_method: str) -> Tuple[bool, str]:
    """
    Validate that candidate preserves method name, kind, requires, and ensures
    relative to base.  Returns (ok, reason).

    If base cannot be parsed, validation is skipped (returns True) to avoid
    false rejections on unusual syntax.
    """
    base_comp = _extract_method_components(base_method)
    if base_comp is None:
        return True, "base parse failed — skipping signature validation"

    cand_comp = _extract_method_components(candidate_method)
    if cand_comp is None:
        return False, "candidate parse failed: no method kind/name found"

    if base_comp["name"] != cand_comp["name"]:
        return False, (
            f"name changed: {base_comp['name']!r} → {cand_comp['name']!r}"
        )
    if base_comp["kind"] != cand_comp["kind"]:
        return False, (
            f"kind changed: {base_comp['kind']!r} → {cand_comp['kind']!r}"
        )
    if base_comp["requires"] != cand_comp["requires"]:
        return False, (
            f"requires changed\n"
            f"  base: {base_comp['requires']}\n"
            f"  cand: {cand_comp['requires']}"
        )
    if base_comp["ensures"] != cand_comp["ensures"]:
        return False, (
            f"ensures changed\n"
            f"  base: {base_comp['ensures']}\n"
            f"  cand: {cand_comp['ensures']}"
        )
    return True, "ok"


# ── Verifier result helpers ────────────────────────────────────────────────────

def _collect_error_text(mv: MethodVerificationResult) -> str:
    parts: List[str] = []
    parts.extend(mv.error_messages[:8])
    if mv.text_log_section:
        parts.append(mv.text_log_section[:1200])
    return "\n".join(p for p in parts if p).strip()


def _check_method_outcome(
    file_result: FileVerificationResult, method_name: str
) -> Tuple[str, str]:
    target_rows = [
        m for m in file_result.methods
        if m.method_name == method_name or m.method_name.endswith("." + method_name)
    ]
    if not target_rows:
        if file_result.methods:
            return "filter_mismatch", f"no row for '{method_name}'"
        return "syntax_failed", "no methods in results"

    method_failed = any(m.outcome != "Passed" for m in target_rows)
    if not method_failed:
        return "verified", f"all {len(target_rows)} VC(s) passed"
    first = target_rows[0]
    return "still_failed", f"outcome={first.outcome} rc={first.resource_count}"


def _extract_all_errors_from_verify_dir(verify_dir: str) -> List[Tuple[int, str]]:
    out = ""
    for fn in ("stdout.txt", "stderr.txt"):
        p = os.path.join(verify_dir, fn)
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                out += f.read() + "\n"
        except OSError:
            pass

    errs: List[Tuple[int, str]] = []
    for m in _ERROR_RE.finditer(out):
        try:
            line = int(m.group(2))
        except ValueError:
            continue
        msg = m.group(4).strip()
        errs.append((line, msg))
    return errs


def _prune_non_inductive_invariants(
    file_source: str,
    method_name: str,
    line_hint: int,
    error_lines: List[Tuple[int, str]],
    locator: MethodLocator,
) -> Tuple[str, int]:
    """
    Greedily remove invariant lines referenced by invariant-related errors.
    Returns (new_source, n_removed).
    """
    span = locator.find_span(file_source, method_name, line_hint)
    if span is None:
        return file_source, 0

    method_text = file_source[span.start : span.end]
    method_lines = method_text.splitlines(keepends=True)

    start_line = span.start_line
    candidates: List[int] = []
    for line_no, msg in error_lines:
        if "invariant" not in msg.lower():
            continue
        if line_no < start_line:
            continue
        rel = line_no - start_line
        if 0 <= rel < len(method_lines):
            candidates.append(rel)

    if not candidates:
        return file_source, 0

    to_remove: set[int] = set()
    for rel in candidates:
        for k in range(0, 4):
            idx = rel - k
            if 0 <= idx < len(method_lines) and method_lines[idx].lstrip().startswith("invariant "):
                to_remove.add(idx)
                break

    if not to_remove:
        return file_source, 0

    new_lines = [ln for i, ln in enumerate(method_lines) if i not in to_remove]
    new_method = "".join(new_lines)
    new_source = locator.replace_method(file_source, span, new_method)
    return new_source, len(to_remove)


# ── Hint library ───────────────────────────────────────────────────────────────

class HintLibrary:
    """
    A small set of problem-independent tactics (8) adapted from DafnyPro Appendix A.3.
    Retrieval is lightweight pattern matching (not LLM-based retrieval).
    """

    def __init__(self) -> None:
        self.hints = [
            ("array_slice_bridge",
             "Bridging partial and full array slices: if invariants use `a[..i]` but "
             "postconditions use `a[..]`, add `assert a[..a.Length] == a[..];` after the loop."),
            ("loop_local_to_final",
             "Connecting loop-local sequences to final arrays: add explicit asserts after "
             "the loop to connect intermediate sequence/array-slice reasoning to method-level "
             "postconditions."),
            ("recursive_slice_growth",
             "Assisting recursive reasoning over growing slices: add asserts that expose slice "
             "growth, e.g. `assert arr[..i+1] == arr[..i] + [arr[i]];`, and connect final "
             "`arr[..]` to the last slice."),
            ("simplify_invariants",
             "Simplifying overly complex invariants: replace brittle slice-local membership "
             "conditions with stronger global properties; remove redundant bounds implied elsewhere."),
            ("lexicographic_decreases",
             "Lexicographic decreases for mixed-sign recursion: use `decreases x < 0, x` instead "
             "of absolute-value decreases when recursion normalizes sign then decreases magnitude."),
            ("invariant_initialization",
             "Verify invariant initialization: ensure variable initialization makes all invariants "
             "true at loop entry (common off-by-one source)."),
            ("set_comprehension_updates",
             "Make set comprehension updates explicit: add asserts that explain how comprehensions "
             "change when adding/moving elements, especially when tracking cardinalities."),
            ("conditional_invariants",
             "Conditional invariants for boundary cases: replace strict bounds with "
             "`edge_case || normal_case` when loops may not execute (e.g. `n==0`/`n==1`)."),
        ]

    def retrieve(self, method_text: str, error_text: str) -> List[str]:
        et = (error_text or "").lower()
        picked: List[str] = []

        def add(hid: str) -> None:
            for k, v in self.hints:
                if k == hid and v not in picked:
                    picked.append(v)

        if "..]" in method_text and "[.." in method_text and "..i" in method_text:
            add("array_slice_bridge")
        if "seq" in method_text or "sequence" in et:
            add("loop_local_to_final")
        if re.search(r"\[\.\.[^\]]*i\s*\]", method_text) and re.search(
            r"[A-Za-z0-9_]+\([^)]*\[\.\.", method_text
        ):
            add("recursive_slice_growth")
        if "decreases" in et or "termination" in et:
            add("lexicographic_decreases")
        if "invariant" in et:
            add("invariant_initialization")
            add("simplify_invariants")
        if "set " in method_text or "cardinality" in et or "comprehension" in et:
            add("set_comprehension_updates")
        if any(tok in et for tok in ("n == 0", "n==0", "n == 1", "n==1")):
            add("conditional_invariants")

        return picked[:4]


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class BaselineRound:
    attempt: int
    syntax_rounds: int
    result: str  # verified | still_failed | syntax_failed | apply_failed | llm_error | filter_mismatch | sig_rejected
    detail: str = ""
    hints_used: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0


@dataclass
class BaselineResult:
    method_name: str
    dfy_file: str
    final_status: str  # resolved | unresolved
    rounds: List[BaselineRound] = field(default_factory=list)


# ── Main patcher ───────────────────────────────────────────────────────────────

class DafnyProBaselinePatcher:
    """
    DafnyPro Algorithm 1 patcher.

    mode="adapted"  — N=3, allow {:vcs_split_on_every_assert}.
                      Matches DafnyDiag Setting D attempt/time budget for comparison.
    mode="faithful" — N=10, forbid {:vcs_split_on_every_assert}.
                      Closer to the DafnyPro paper setup.

    allow_vcs_split is derived from mode unless overridden explicitly.
    """

    MODES = ("adapted", "faithful")

    def __init__(
        self,
        llm_client,
        verifier: DafnyVerifier,
        dafny_path: str = "dafny",
        max_attempts: int = 3,
        max_syntax_rounds: int = 2,
        mode: str = "adapted",
        allow_vcs_split: Optional[bool] = None,
        verbose: bool = True,
    ):
        if llm_client is None or not hasattr(llm_client, "complete"):
            raise ValueError("llm_client must provide .complete(prompt: str) -> str")
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        self.llm = llm_client
        self.verifier = verifier
        self.resolver = DafnyResolver(dafny_path=dafny_path)
        self.locator = MethodLocator()
        self.max_attempts = max_attempts
        self.max_syntax_rounds = max_syntax_rounds
        self.mode = mode
        # allow_vcs_split defaults to True in adapted, False in faithful.
        if allow_vcs_split is None:
            self.allow_vcs_split = (mode == "adapted")
        else:
            self.allow_vcs_split = allow_vcs_split
        self.verbose = verbose
        self.hints = HintLibrary()

    def repair(
        self,
        dfy_file: str,
        method_name: str,
        method_result: MethodVerificationResult,
        output_dir: str,
        method_qual: str = "",
    ) -> BaselineResult:
        os.makedirs(output_dir, exist_ok=True)
        base_abs = os.path.abspath(dfy_file)
        res = BaselineResult(
            method_name=method_name, dfy_file=base_abs, final_status="unresolved"
        )

        try:
            with open(base_abs, encoding="utf-8") as f:
                base_source = f.read()
        except OSError as e:
            res.rounds.append(BaselineRound(0, 0, "apply_failed", f"read failed: {e}"))
            return res

        line_hint = method_result.line or 0
        if self.locator.find_span(base_source, method_name, line_hint) is None:
            res.rounds.append(BaselineRound(0, 0, "apply_failed", "method not found"))
            return res

        filter_sym = method_qual or method_name

        attempt_summaries: List[str] = []
        accumulated_hints: List[str] = []
        error_text = _collect_error_text(method_result) or "(no specific error; likely timeout)"
        current_source = base_source

        for attempt in range(1, self.max_attempts + 1):
            t0 = time.time()
            round_dir = os.path.join(output_dir, f"attempt_{attempt}")
            os.makedirs(round_dir, exist_ok=True)

            span = self.locator.find_span(current_source, method_name, line_hint)
            if span is None:
                res.rounds.append(
                    BaselineRound(
                        attempt, 0, "apply_failed", "method not found in current_source",
                        accumulated_hints[:], time.time() - t0,
                    )
                )
                break
            # base_method: the method as it exists in current_source before this attempt.
            # merge_annotations and validate_signature always compare against this.
            base_method = current_source[span.start : span.end]

            new_hints = self.hints.retrieve(base_method, error_text)
            for h in new_hints:
                if h not in accumulated_hints:
                    accumulated_hints.append(h)

            prompt = self._build_prompt(
                method_name=method_name,
                base_method=base_method,
                error_text=error_text,
                hints=accumulated_hints,
                attempt=attempt,
                history=attempt_summaries[-3:],
            )

            try:
                llm_response = self.llm.complete(prompt)
            except Exception as e:
                res.rounds.append(
                    BaselineRound(attempt, 0, "llm_error", str(e), accumulated_hints[:], time.time() - t0)
                )
                break

            self._write(os.path.join(round_dir, "llm_response.txt"), llm_response)
            cand_method = _extract_code_block(llm_response)
            if not cand_method.strip():
                res.rounds.append(
                    BaselineRound(
                        attempt, 0, "apply_failed", "empty code block",
                        accumulated_hints[:], time.time() - t0,
                    )
                )
                continue

            # Step 1: diff-check + merge (Algorithm 1, line 6-7).
            merged_method = merge_annotations(base_method, cand_method, self.allow_vcs_split)
            self._write(os.path.join(round_dir, "merged_method.dfy"), merged_method)

            # Step 2: signature validation — reject if name/kind/requires/ensures changed.
            sig_ok, sig_reason = validate_signature(base_method, merged_method)
            if not sig_ok:
                res.rounds.append(
                    BaselineRound(
                        attempt, 0, "sig_rejected",
                        f"signature check failed: {sig_reason}",
                        accumulated_hints[:], time.time() - t0,
                    )
                )
                attempt_summaries.append(
                    f"attempt {attempt}: sig_rejected: {sig_reason[:80]}"
                )
                continue

            base_name, ext = os.path.splitext(os.path.basename(base_abs))
            work_file = os.path.join(
                os.path.dirname(base_abs),
                f"_dafnypro_{base_name}_a{attempt}{ext}",
            )
            assert os.path.abspath(work_file) != base_abs

            patched_source = self.locator.replace_method(current_source, span, merged_method)

            try:
                resolve_ok, patched_source, final_method, syntax_iters, resolve_detail = \
                    self._syntax_fix_loop(
                        patched_source=patched_source,
                        work_file=work_file,
                        method_name=method_name,
                        line_hint=line_hint,
                        current_method_text=merged_method,
                        base_method=base_method,   # kept for re-merge inside fix loop
                        round_dir=round_dir,
                    )

                if not resolve_ok:
                    res.rounds.append(
                        BaselineRound(
                            attempt, syntax_iters, "syntax_failed", resolve_detail,
                            accumulated_hints[:], time.time() - t0,
                        )
                    )
                    attempt_summaries.append(
                        f"attempt {attempt}: syntax_failed: {resolve_detail[:120]}"
                    )
                    continue

                verify_dir = os.path.join(round_dir, "verify")
                file_result = self.verifier.verify_and_collect(
                    work_file, verify_dir, try_export_boogie=False,
                    extra_args=[f"--filter-symbol:{filter_sym}"],
                )
            finally:
                try:
                    os.remove(work_file)
                except OSError:
                    pass

            outcome, detail = _check_method_outcome(file_result, method_name)
            final_file_result = file_result

            # Optional prune step (Algorithm 1, lines 10-13).
            pruned = False
            n_removed = 0
            if outcome == "still_failed":
                errs = _extract_all_errors_from_verify_dir(verify_dir)
                pruned_source, n_removed = _prune_non_inductive_invariants(
                    file_source=patched_source,
                    method_name=method_name,
                    line_hint=line_hint,
                    error_lines=errs,
                    locator=self.locator,
                )
                if n_removed > 0:
                    pruned = True
                    base_name2, ext2 = os.path.splitext(os.path.basename(base_abs))
                    work_file2 = os.path.join(
                        os.path.dirname(base_abs),
                        f"_dafnypro_{base_name2}_a{attempt}_pruned{ext2}",
                    )
                    try:
                        self._write(work_file2, pruned_source)
                        verify_dir2 = os.path.join(round_dir, "verify_pruned")
                        file_result2 = self.verifier.verify_and_collect(
                            work_file2, verify_dir2, try_export_boogie=False,
                            extra_args=[f"--filter-symbol:{filter_sym}"],
                        )
                        outcome2, detail2 = _check_method_outcome(file_result2, method_name)
                        if outcome2 == "verified":
                            res.rounds.append(
                                BaselineRound(
                                    attempt, syntax_iters, "verified",
                                    f"pruned {n_removed} invariant(s); {detail2}",
                                    accumulated_hints[:], time.time() - t0,
                                )
                            )
                            res.final_status = "resolved"
                            return res
                        final_file_result = file_result2
                        patched_source = pruned_source
                        outcome, detail = outcome2, f"pruned {n_removed}; {detail2}"
                    finally:
                        try:
                            os.remove(work_file2)
                        except OSError:
                            pass

            res.rounds.append(
                BaselineRound(
                    attempt, syntax_iters, outcome, detail,
                    accumulated_hints[:], time.time() - t0,
                )
            )

            if outcome == "verified":
                res.final_status = "resolved"
                return res

            mv = self._find_method_result(final_file_result, method_name)
            if mv:
                error_text = _collect_error_text(mv) or error_text

            suffix = " (pruned)" if pruned else ""
            attempt_summaries.append(f"attempt {attempt}: {outcome}{suffix}: {detail}")
            current_source = patched_source

        return res

    def _find_method_result(
        self, file_result: FileVerificationResult, method_name: str
    ) -> Optional[MethodVerificationResult]:
        for m in file_result.methods:
            if m.method_name == method_name or m.method_name.endswith("." + method_name):
                return m
        return None

    def _syntax_fix_loop(
        self,
        patched_source: str,
        work_file: str,
        method_name: str,
        line_hint: int,
        current_method_text: str,
        base_method: str,       # original method (pre-merge) for this attempt
        round_dir: str,
    ) -> Tuple[bool, str, str, int, str]:
        """
        Write patched_source to work_file and run dafny resolve.
        On syntax errors, ask LLM to fix them (up to max_syntax_rounds times).

        After each LLM syntax fix, the result is:
          1. Re-merged against base_method (same merge safety rules as the main loop).
          2. Validated with validate_signature against base_method.
        This ensures the syntax-fix sub-loop cannot bypass the diff-check or alter
        the method's name/kind/requires/ensures.

        Returns (resolve_ok, final_source, final_method_text, syntax_iters, last_error_detail).
        """
        source = patched_source
        method_text = current_method_text
        detail = ""

        for s_iter in range(self.max_syntax_rounds + 1):
            self._write(work_file, source)
            ok, error_lines = self.resolver.resolve(work_file)
            detail = "\n".join(error_lines[:5])
            if ok:
                return True, source, method_text, s_iter, ""
            if s_iter == self.max_syntax_rounds:
                break

            fix_prompt = self._build_syntax_fix_prompt(method_text, error_lines)
            try:
                fix_response = self.llm.complete(fix_prompt)
            except Exception as e:
                return False, source, method_text, s_iter + 1, f"LLM error: {e}"

            fixed_raw = _extract_code_block(fix_response)
            if not fixed_raw.strip():
                return False, source, method_text, s_iter + 1, "LLM returned empty fix"

            self._write(os.path.join(round_dir, f"syntax_fix_{s_iter+1}_raw.dfy"), fixed_raw)

            # Re-apply merge against base_method — syntax fix cannot bypass diff-check.
            re_merged = merge_annotations(base_method, fixed_raw, self.allow_vcs_split)

            # Validate signature — syntax fix cannot change name/kind/requires/ensures.
            sig_ok, sig_reason = validate_signature(base_method, re_merged)
            if not sig_ok:
                return (
                    False, source, method_text, s_iter + 1,
                    f"syntax-fix sig rejected: {sig_reason}",
                )

            self._write(os.path.join(round_dir, f"syntax_fix_{s_iter+1}_merged.dfy"), re_merged)

            span = self.locator.find_span(source, method_name, line_hint)
            if span is None:
                return False, source, method_text, s_iter + 1, "lost span after syntax fix"

            source = self.locator.replace_method(source, span, re_merged)
            method_text = re_merged

        return False, source, method_text, self.max_syntax_rounds, detail

    @staticmethod
    def _build_syntax_fix_prompt(method_source: str, error_lines: List[str]) -> str:
        errors = "\n".join(error_lines[:12])
        return f"""The following Dafny method has syntax/type errors.

```dafny
{method_source}
```

Errors:
```
{errors}
```

Fix ONLY syntax/type issues. Do NOT change executable code, requires, or ensures.
Do NOT introduce assume statements.
Return a single ```dafny``` block with the corrected complete method.
"""

    @staticmethod
    def _build_prompt(
        method_name: str,
        base_method: str,
        error_text: str,
        hints: List[str],
        attempt: int,
        history: List[str],
    ) -> str:
        hint_section = ""
        if hints:
            hint_lines = "\n".join(f"- {h}" for h in hints)
            hint_section = f"\n\n## Problem-independent tactics\n{hint_lines}"

        hist_section = ""
        if history:
            hist_section = "\n\n## Previous attempts (summary)\n" + "\n".join(
                f"- {h}" for h in history
            )

        retry = "" if attempt == 1 else f"\n\nThis is attempt {attempt}. Please try a different proof idea."

        return f"""You are a Dafny 4.x verification expert.
The following Dafny method times out or fails verification. Your job is to add annotations so it verifies.

Important constraints:
- Do NOT change executable code (assignments/control-flow/calls). Only add verification annotations.
- Do NOT change the method signature, `requires`, or `ensures`.
- Do NOT introduce `assume` statements.
- Prefer simple, single-line invariants and `assert` statements; avoid `calc` blocks.

## Method: {method_name}
```dafny
{base_method}
```

## Verifier output
```
{error_text or "(no output; likely timeout)"}
```
{hist_section}{hint_section}{retry}

## Output format
Return a single ```dafny``` block containing the complete method (with added annotations only).
"""

    @staticmethod
    def _write(path: str, content: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
