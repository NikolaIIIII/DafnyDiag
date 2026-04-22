"""
dafnydiag/llm_patcher.py — LLM-based patch applicator (experimental, non-destructive)

Three structural fixes over the existing llm_direct.py baseline:

  Fix 1 — dafny resolve pre-check
    After applying any patch, run `dafny resolve` (syntax + type check only,
    ~1-2 s) before committing to a full Z3 verification run.  This separates:
      • syntax_failed  : parse/type error in LLM output → enter syntax-fix loop
      • proof_pending  : code is valid Dafny → proceed to verify

  Fix 2 — line-hint anchored method locator
    Use MethodVerificationResult.line (filled from verifier stdout) as a line
    hint when locating the method declaration in source.  Regex still does the
    heavy lifting, but the hint disambiguates methods with the same short name
    and catches cases where the brace-counter in llm_direct.py would overshoot.

  Fix 3 — file-isolation verification (no --filter-symbol)
    Verify the full modified file without --filter-symbol, then check only the
    target method's row in file_result.methods by exact name match.
    If the row is absent even after full verify, report filter_mismatch
    (a locator/naming problem, not a proof failure).

Interfaces:
  • Reuses DafnyVerifier from verifier.py unchanged.
  • Does NOT modify validator.py.  Can be used alongside it.
  • LLM client must implement .complete(prompt: str) -> str.

Usage:
  from dafnydiag.verifier import DafnyVerifier
  from dafnydiag.llm_patcher import LLMPatcher

  verifier = DafnyVerifier(timeout_seconds=10)
  file_result = verifier.verify_and_collect(dfy_file, work_dir)
  failing = [m for m in file_result.timeout_methods if m.method_name == target]

  patcher = LLMPatcher(llm_client, verifier)
  result = patcher.repair(dfy_file, target, failing[0], work_dir)
  print(result.final_status)   # "resolved" | "unresolved"
"""

import os
import re
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

from .verifier import DafnyVerifier, FileVerificationResult, MethodVerificationResult


# ── Data classes ──────────────────────────────────────────────────────

@dataclass
class MethodSpan:
    """Character offsets of a method declaration+body in source text."""
    start: int          # first char of declaration (keyword or preceding attribute)
    end: int            # char AFTER closing '}'
    start_line: int     # 1-based line number of declaration start


@dataclass
class LLMPatchRound:
    round_num: int
    patch_type: str     # "annotation" | "rewrite"
    syntax_rounds: int  # inner syntax-fix iterations consumed
    result: str         # see _ROUND_RESULTS below
    detail: str = ""    # extra diagnostic text
    elapsed_s: float = 0.0

# Valid result strings for LLMPatchRound.result:
#   "verified"        — target method now passes
#   "still_failed"    — proof still fails after a valid patch
#   "syntax_failed"   — syntax-fix loop exhausted without producing valid Dafny
#   "filter_mismatch" — Dafny ran OK but produced no row for the target method
#   "apply_failed"    — could not locate or replace the method in source
#   "llm_error"       — LLM call raised an exception


@dataclass
class LLMPatchResult:
    method_name: str
    dfy_file: str
    final_status: str               # "resolved" | "unresolved"
    rounds: List[LLMPatchRound] = field(default_factory=list)
    total_rounds: int = 0
    best_file: Optional[str] = None # path to last successfully-patched file

    def to_dict(self):
        return asdict(self)


# ── Fix 1 — DafnyResolver ────────────────────────────────────────────

class DafnyResolver:
    """
    Thin wrapper around `dafny resolve` for fast syntax/type pre-check.

    `dafny resolve` was added in Dafny 4.x and runs the front-end pipeline
    (parse → type-check → name resolution) without invoking Boogie or Z3.
    It typically completes in 1-3 seconds.

    Exit codes (Dafny 4.x):
      0  — no errors
      1  — argument error (treat as unknown)
      2  — compilation error
      3  — parse / type error   ← syntax_failed
      4  — verification error   ← should not happen for `resolve`, but treated as ok
    """

    SYNTAX_EXIT_CODES = {2, 3}

    def __init__(self, dafny_path: str = "dafny"):
        self.dafny_path = dafny_path

    def resolve(self, dfy_file: str, extra_args: Optional[List[str]] = None
                ) -> Tuple[bool, List[str]]:
        """
        Run `dafny resolve` on dfy_file.

        Returns:
          (ok, error_lines)
            ok          — True if exit code is 0 or 4 (syntax is valid)
            error_lines — list of diagnostic lines from stdout+stderr
        """
        cmd = [self.dafny_path, "resolve", "--allow-warnings"]
        if extra_args:
            cmd.extend(extra_args)
        cmd.append(dfy_file)

        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
        except subprocess.TimeoutExpired:
            return False, ["dafny resolve timed out"]
        except FileNotFoundError:
            return False, [f"dafny binary not found: {self.dafny_path}"]

        combined = (proc.stdout or "") + (proc.stderr or "")
        error_lines = [
            ln for ln in combined.splitlines()
            if any(tok in ln for tok in ("Error:", "error:", "Warning:"))
        ]

        ok = proc.returncode not in self.SYNTAX_EXIT_CODES
        return ok, error_lines


# ── Fix 2 — MethodLocator ────────────────────────────────────────────

# Dafny keyword that can start a declaration
_DECL_KEYWORDS = (
    "method", "function", "lemma", "predicate",
    "iterator", "twostate", "least", "greatest",
)
_KW_PAT = "|".join(_DECL_KEYWORDS)

# Modifiers that may precede the keyword
_MOD_PAT = r"(?:ghost\s+|static\s+|opaque\s+|twostate\s+)*"

# Attribute block (may appear before or after keyword)
_ATTR_PAT = r"(?:\{:[^}]*\}\s*)*"

_DECL_RE = re.compile(
    rf"(?:^|(?<=\n))[ \t]*"              # line start
    rf"{_ATTR_PAT}"                      # optional attrs before modifiers
    rf"{_MOD_PAT}"                       # optional modifiers
    rf"(?:{_KW_PAT})\s+"                 # keyword + space
    rf"{_ATTR_PAT}",                     # optional attrs after keyword
    re.MULTILINE,
)


class MethodLocator:
    """
    Locates a named method/lemma/function in Dafny source text and returns
    its character span (declaration start → closing brace, inclusive).

    Strategy
    --------
    1. Collect all declaration offsets in source (all method/lemma/... keywords).
    2. For each, check whether the immediately following token matches method_name.
    3. If line_hint > 0, prefer the match whose start_line is closest to line_hint.
    4. Walk forward from declaration start to find body opening '{' (skip
       requires/ensures/decreases/reads/modifies spec lines and attributes).
    5. Brace-count from body '{' to matching '}'.
    """

    def find_span(
        self,
        source: str,
        method_name: str,
        line_hint: int = 0,
    ) -> Optional[MethodSpan]:
        """
        Find the span of `method_name` in `source`.

        Parameters
        ----------
        source      : full .dfy file text
        method_name : short or qualified name (exact suffix match used)
        line_hint   : 1-based line number from verifier output; 0 = no hint

        Returns None if method cannot be located.
        """
        name_re = re.compile(
            rf"(?<![A-Za-z0-9_'.])({re.escape(method_name)})(?![A-Za-z0-9_'])"
        )
        lines = source.splitlines(keepends=True)
        line_starts = self._build_line_starts(lines)

        candidates: List[Tuple[int, int, int]] = []  # (abs_distance, char_start, start_line)

        for decl_m in _DECL_RE.finditer(source):
            decl_end = decl_m.end()
            # Next non-space token must be the method name
            rest = source[decl_end:]
            name_m = name_re.match(rest.lstrip())
            if not name_m:
                continue

            char_start = decl_m.start()
            # Adjust: if match starts with newline, skip it
            if source[char_start] == "\n":
                char_start += 1

            sline = self._char_to_line(char_start, line_starts)
            dist = abs(sline - line_hint) if line_hint > 0 else 0
            candidates.append((dist, char_start, sline))

        if not candidates:
            return None

        # Pick closest to line_hint (or first if no hint)
        candidates.sort(key=lambda t: t[0])
        _, char_start, sline = candidates[0]

        body_open = self._find_body_open(source, char_start)
        if body_open < 0:
            return None

        body_close = self._find_body_close(source, body_open)
        if body_close < 0:
            return None

        return MethodSpan(start=char_start, end=body_close + 1, start_line=sline)

    def replace_method(
        self, source: str, span: MethodSpan, new_method_text: str
    ) -> str:
        """
        Replace source[span.start:span.end] with new_method_text.

        Preserves a trailing newline if the original ended with one.
        """
        before = source[: span.start]
        after  = source[span.end :]

        # Normalise: new_method_text should end with exactly one newline
        text = new_method_text.rstrip("\n") + "\n"

        # Preserve blank line separation after the method if original had one
        if after.startswith("\n"):
            text += "\n"

        return before + text + after

    # -- private helpers --------------------------------------------------

    @staticmethod
    def _build_line_starts(lines: List[str]) -> List[int]:
        """Return list of char offsets where each line (1-based) starts."""
        starts = [0]
        pos = 0
        for ln in lines:
            pos += len(ln)
            starts.append(pos)
        return starts

    @staticmethod
    def _char_to_line(char: int, line_starts: List[int]) -> int:
        """Return 1-based line number for a char offset."""
        lo, hi = 0, len(line_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_starts[mid] <= char:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1  # 1-based

    @staticmethod
    def _find_body_open(source: str, decl_start: int) -> int:
        """
        Scan forward from decl_start to find the '{' that opens the method body.

        Skips:
          • specification clauses (requires/ensures/decreases/reads/modifies/invariant)
          • attribute blocks  {:...}
          • single-line and multi-line comments
          • string literals

        Returns char offset of the '{', or -1.
        """
        SPEC_WORDS = {
            "requires", "ensures", "decreases",
            "reads", "modifies", "invariant",
        }
        i = decl_start
        n = len(source)
        in_sl = in_ml = in_str = False

        while i < n:
            c = source[i]
            nxt = source[i + 1] if i + 1 < n else ""

            # -- comment / string state transitions --
            if in_sl:
                if c == "\n":
                    in_sl = False
                i += 1
                continue
            if in_ml:
                if c == "*" and nxt == "/":
                    in_ml = False
                    i += 2
                else:
                    i += 1
                continue
            if in_str:
                if c == "\\":
                    i += 2
                    continue
                if c == '"':
                    in_str = False
                i += 1
                continue

            if c == "/" and nxt == "/":
                in_sl = True;  i += 2;  continue
            if c == "/" and nxt == "*":
                in_ml = True;  i += 2;  continue
            if c == '"':
                in_str = True;  i += 1;  continue

            # -- skip spec clauses (they may contain their own {}) --
            if c.isalpha():
                word_m = re.match(r"[A-Za-z_]\w*", source[i:])
                if word_m:
                    word = word_m.group(0)
                    if word in SPEC_WORDS:
                        # skip to end of this spec line only.
                        # Multi-line spec continuations (e.g. `&& ...`) are
                        # handled naturally: they contain no `{` so the outer
                        # loop will pass over them without triggering body-open.
                        j = source.find("\n", i)
                        i = j + 1 if j != -1 else n
                        continue

            # -- attribute block {:...} — skip entirely --
            if c == "{" and nxt == ":":
                end = source.find("}", i + 2)
                i = (end + 1) if end != -1 else (i + 1)
                continue

            # -- found a real '{' — this is the body open --
            if c == "{":
                return i

            i += 1
        return -1

    @staticmethod
    def _find_body_close(source: str, body_open: int) -> int:
        """
        Brace-count from body_open (which points at the opening '{') to
        the matching closing '}'.  Handles strings and comments.

        Returns char offset of the matching '}', or -1.
        """
        depth = 0
        i = body_open
        n = len(source)
        in_sl = in_ml = in_str = False

        while i < n:
            c = source[i]
            nxt = source[i + 1] if i + 1 < n else ""

            if in_sl:
                if c == "\n":
                    in_sl = False
                i += 1
                continue
            if in_ml:
                if c == "*" and nxt == "/":
                    in_ml = False;  i += 2
                else:
                    i += 1
                continue
            if in_str:
                if c == "\\":
                    i += 2;  continue
                if c == '"':
                    in_str = False
                i += 1
                continue

            if c == "/" and nxt == "/":
                in_sl = True;  i += 2;  continue
            if c == "/" and nxt == "*":
                in_ml = True;  i += 2;  continue
            if c == '"':
                in_str = True;  i += 1;  continue

            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
            i += 1
        return -1


# ── Fix 3 + orchestration — LLMPatcher ───────────────────────────────

class LLMPatcher:
    """
    LLM-based iterative patch applicator.

    Unlike LLMDirectBaseline (which uses --filter-symbol for re-verification),
    this class:
      • runs dafny resolve before each expensive Z3 call  (Fix 1)
      • uses MethodLocator with line_hint for span detection  (Fix 2)
      • verifies the full modified file and finds the target by name  (Fix 3)

    This class does NOT modify validator.py or any existing module.
    """

    def __init__(
        self,
        llm_client,
        verifier: DafnyVerifier,
        dafny_path: str = "dafny",
        max_proof_rounds: int = 3,
        max_syntax_rounds: int = 2,
        verbose: bool = True,
    ):
        if llm_client is None:
            raise ValueError("LLMPatcher requires an llm_client with .complete(prompt) -> str")
        self.llm = llm_client
        self.verifier = verifier
        self.resolver = DafnyResolver(dafny_path=dafny_path)
        self.locator = MethodLocator()
        self.max_proof_rounds = max_proof_rounds
        self.max_syntax_rounds = max_syntax_rounds
        self.verbose = verbose

    # -- public API -------------------------------------------------------

    def repair(
        self,
        dfy_file: str,
        method_name: str,
        method_result: MethodVerificationResult,
        output_dir: str,
        diagnosis_hint: str = "",
        method_qual: str = "",
    ) -> LLMPatchResult:
        """
        Attempt to repair `method_name` in `dfy_file` using the LLM.

        Parameters
        ----------
        dfy_file        : path to the original .dfy file (never modified)
        method_name     : short (suffix) name of the failing method
        method_result   : MethodVerificationResult from the initial verify run;
                          used for error_text and line_hint
        output_dir      : working directory for all intermediate files
        diagnosis_hint  : optional string from diagnoser (e.g. "missing_trigger")
        method_qual     : fully-qualified name (e.g. "DivMod.LemmaFoo"); when
                          provided, used for --filter-symbol to avoid verifying
                          the entire file (important for large files with many
                          methods).  Falls back to method_name if empty.

        Returns
        -------
        LLMPatchResult with final_status "resolved" or "unresolved".
        """
        os.makedirs(output_dir, exist_ok=True)
        result = LLMPatchResult(method_name=method_name, dfy_file=dfy_file,
                                final_status="unresolved")

        try:
            with open(dfy_file, encoding="utf-8") as f:
                original_source = f.read()
        except OSError as e:
            self._log(f"  Cannot read {dfy_file}: {e}")
            return result

        # Determine the filter symbol for verification:
        # prefer the qualified name (avoids verifying entire large files),
        # fall back to short name.
        filter_sym = method_qual or method_name

        # Locate the method span in the original file
        line_hint = method_result.line or 0
        span = self.locator.find_span(original_source, method_name, line_hint)
        if span is None:
            self._log(f"  Cannot locate '{method_name}' in source — aborting")
            result.rounds.append(LLMPatchRound(
                round_num=0, patch_type="none", syntax_rounds=0,
                result="apply_failed",
                detail="method not found in source",
            ))
            result.total_rounds = 0
            return result

        method_source = original_source[span.start: span.end]
        self._log(f"  Located '{method_name}' at line {span.start_line}, "
                  f"{span.end - span.start} chars")

        error_text = self._collect_error_text(method_result)
        current_source = original_source   # evolves across proof rounds

        for proof_round in range(1, self.max_proof_rounds + 1):
            t0 = time.time()
            self._log(f"\n  [proof round {proof_round}/{self.max_proof_rounds}]")

            # -- Ask LLM for a patch --
            prompt = self._build_proof_prompt(
                method_name, method_source, error_text, diagnosis_hint, proof_round
            )
            try:
                llm_response = self.llm.complete(prompt)
            except Exception as e:
                self._log(f"  LLM error: {e}")
                result.rounds.append(LLMPatchRound(
                    round_num=proof_round, patch_type="annotation",
                    syntax_rounds=0, result="llm_error", detail=str(e),
                    elapsed_s=round(time.time() - t0, 2),
                ))
                break

            new_method_text = self._extract_code(llm_response)
            if not new_method_text.strip():
                self._log("  LLM returned empty code block")
                result.rounds.append(LLMPatchRound(
                    round_num=proof_round, patch_type="annotation",
                    syntax_rounds=0, result="apply_failed",
                    detail="LLM returned empty code",
                    elapsed_s=round(time.time() - t0, 2),
                ))
                continue

            patch_type = self._classify_patch(new_method_text, method_source)

            # Re-locate span in current_source (may have shifted from prev round)
            span = self.locator.find_span(current_source, method_name, line_hint)
            if span is None:
                self._log("  Lost method location after previous round")
                result.rounds.append(LLMPatchRound(
                    round_num=proof_round, patch_type=patch_type,
                    syntax_rounds=0, result="apply_failed",
                    detail="lost method location",
                    elapsed_s=round(time.time() - t0, 2),
                ))
                break

            # -- Fix 1: resolve loop (syntax pre-check) --
            round_dir = os.path.join(output_dir, f"proof_round_{proof_round}")
            os.makedirs(round_dir, exist_ok=True)
            # Save LLM response for inspection even if syntax fails
            self._write_file(os.path.join(round_dir, "llm_response.txt"), llm_response)
            self._write_file(os.path.join(round_dir, "llm_patch.dfy"), new_method_text)
            # Write patched file NEXT TO the original so that relative
            # `include` directives (e.g. dafny-libraries) resolve correctly.
            base, ext = os.path.splitext(os.path.basename(dfy_file))
            work_file = os.path.join(
                os.path.dirname(dfy_file),
                f"_llmpatch_{base}_r{proof_round}{ext}",
            )
            # Safety: work_file must never be the original source file
            assert os.path.abspath(work_file) != os.path.abspath(dfy_file), \
                f"BUG: work_file would overwrite original: {dfy_file}"

            patched_source = self.locator.replace_method(
                current_source, span, new_method_text
            )

            # work_file is cleaned up in the finally block below regardless
            # of whether syntax check passes or fails.
            try:
                resolve_ok, method_source_cur, syntax_iters, resolve_detail = \
                    self._syntax_fix_loop(
                        patched_source, work_file, method_name, new_method_text,
                        round_dir, proof_round,
                    )

                if not resolve_ok:
                    self._log(f"  Syntax-fix loop exhausted ({syntax_iters} iter)")
                    result.rounds.append(LLMPatchRound(
                        round_num=proof_round, patch_type=patch_type,
                        syntax_rounds=syntax_iters, result="syntax_failed",
                        detail=resolve_detail,
                        elapsed_s=round(time.time() - t0, 2),
                    ))
                    continue   # try next proof round with fresh LLM call

                self._log(f"  Syntax OK after {syntax_iters} syntax round(s)")

                # -- Fix 3: verify with qualified --filter-symbol --
                # Using method_qual (e.g. "DivMod.LemmaFoo") avoids verifying
                # the entire file; _check_method_outcome uses suffix match so
                # short-name aliases are still found.
                verify_dir = os.path.join(round_dir, "verify")
                file_result = self.verifier.verify_and_collect(
                    work_file, verify_dir, try_export_boogie=False,
                    extra_args=[f"--filter-symbol:{filter_sym}"],
                )
            finally:
                # Always remove the temp patch file from the project directory
                # (regardless of syntax_failed / verified / still_failed outcome)
                # to leave the original project tree clean.
                try:
                    os.remove(work_file)
                except OSError:
                    pass

            outcome, detail = self._check_method_outcome(file_result, method_name)
            elapsed = round(time.time() - t0, 2)

            # Save patched source in round_dir for later inspection
            saved_patch = os.path.join(round_dir, os.path.basename(dfy_file))
            self._write_file(saved_patch, patched_source)

            self._log(f"  Verify outcome: {outcome} ({detail})")
            result.rounds.append(LLMPatchRound(
                round_num=proof_round, patch_type=patch_type,
                syntax_rounds=syntax_iters, result=outcome,
                detail=detail, elapsed_s=elapsed,
            ))

            if outcome == "verified":
                result.final_status = "resolved"
                result.best_file = saved_patch
                self._log(f"  RESOLVED in proof round {proof_round}")
                break

            # Prepare for next round: use the patched file as base,
            # update error_text from the new verification run
            if outcome == "still_failed":
                # Evolve current_source so next round patches the already-patched file
                current_source = patched_source  # post-syntax-fix source
                method_source = method_source_cur
                # Collect new error text for the next LLM prompt
                new_mv = self._find_method_result(file_result, method_name)
                if new_mv:
                    error_text = self._collect_error_text(new_mv)

        result.total_rounds = len(result.rounds)
        self._save_result(result, output_dir)
        return result

    # -- Fix 1 detail: syntax-fix inner loop ------------------------------

    def _syntax_fix_loop(
        self,
        patched_source: str,
        work_file: str,
        method_name: str,
        current_method_text: str,
        round_dir: str,
        proof_round: int,
    ) -> Tuple[bool, str, int, str]:
        """
        Write patched_source to work_file, run dafny resolve.
        If syntax errors, ask LLM to fix them (up to max_syntax_rounds times).

        Returns (resolve_ok, final_method_text, syntax_iters, last_error_detail).
        """
        source = patched_source
        method_text = current_method_text
        detail = ""

        for s_iter in range(self.max_syntax_rounds + 1):   # iter 0 = initial check
            self._write_file(work_file, source)
            ok, error_lines = self.resolver.resolve(work_file)
            detail = "\n".join(error_lines[:5])

            if ok:
                return True, method_text, s_iter, ""

            if s_iter == self.max_syntax_rounds:
                break   # exhausted

            self._log(f"    syntax error (iter {s_iter + 1}): "
                      f"{error_lines[0][:80] if error_lines else '?'}")

            # Ask LLM to fix the syntax errors
            fix_prompt = self._build_syntax_fix_prompt(method_text, error_lines)
            try:
                fix_response = self.llm.complete(fix_prompt)
            except Exception as e:
                return False, method_text, s_iter + 1, f"LLM error: {e}"

            fixed_text = self._extract_code(fix_response)
            if not fixed_text.strip():
                return False, method_text, s_iter + 1, "LLM returned empty fix"

            # Re-locate span in current source and replace
            span = self.locator.find_span(source, method_name)
            if span is None:
                return False, method_text, s_iter + 1, "lost span after syntax fix"

            source = self.locator.replace_method(source, span, fixed_text)
            method_text = fixed_text

        return False, method_text, self.max_syntax_rounds, detail

    # -- Fix 3 detail: outcome classification -----------------------------

    @staticmethod
    def _check_method_outcome(
        file_result: FileVerificationResult,
        method_name: str,
    ) -> Tuple[str, str]:
        """
        Inspect file_result for the target method and classify the outcome.

        Returns (result_str, detail_str) where result_str is one of:
          "verified"        — method now passes
          "still_failed"    — method row present, still failing
          "filter_mismatch" — Dafny produced results but no row for this method
                              (naming/module mismatch — not a proof failure)
          "still_failed"    — catch-all for other unexpected outcomes
        """
        # Name matching: accept exact match or suffix match (qualified names)
        target_rows = [
            m for m in file_result.methods
            if m.method_name == method_name
            or m.method_name.endswith("." + method_name)
        ]

        if not target_rows:
            if file_result.methods:
                # Dafny ran and produced rows, just not for our target
                all_names = [m.method_name for m in file_result.methods[:5]]
                return "filter_mismatch", f"no row for '{method_name}'; saw: {all_names}"
            else:
                # No rows at all — likely parse error slipped through resolver
                return "syntax_failed", "no methods in results (possible parse error)"

        method_failed = any(m.outcome != "Passed" for m in target_rows)
        if not method_failed:
            return "verified", f"all {len(target_rows)} VC(s) passed"

        outcomes = {m.outcome for m in target_rows}
        return "still_failed", f"outcomes={outcomes}"

    @staticmethod
    def _find_method_result(
        file_result: FileVerificationResult,
        method_name: str,
    ) -> Optional[MethodVerificationResult]:
        for m in file_result.methods:
            if m.method_name == method_name or m.method_name.endswith("." + method_name):
                return m
        return None

    # -- Prompt builders --------------------------------------------------

    @staticmethod
    def _build_proof_prompt(
        method_name: str,
        method_source: str,
        error_text: str,
        diagnosis_hint: str,
        round_num: int,
    ) -> str:
        retry_note = (
            "" if round_num == 1
            else f"\n\nThis is attempt {round_num}. A previous patch did not resolve "
                 "the verification failure; please try a different approach."
        )
        hint_note = (
            f"\n\nDiagnosis hint: the root cause appears to be **{diagnosis_hint}**. "
            "Focus your fix on this category."
            if diagnosis_hint else ""
        )
        return f"""You are a Dafny 4.x formal verification expert.
The following Dafny method fails to verify (timeout or proof failure).{retry_note}{hint_note}

## Method: {method_name}
```dafny
{method_source}
```

## Verification output
```
{error_text or "(no specific error — verification timed out)"}
```

## Instructions
Add or adjust annotations (loop invariants, assert statements, lemma calls,
trigger annotations {{:trigger ...}}, {{:vcs_split_on_every_assert}},
{{:timeLimitMultiplier N}}) to make the method verify in Dafny 4.x.
- Do NOT change the method signature, requires, or ensures clauses.
- Do NOT introduce new helper methods in this block.
- Return ONLY valid Dafny 4.x syntax.

## Dafny 4.x syntax reference (critical — avoid these common mistakes)
- Loop invariant: `invariant <expr>` (NOT `loop invariant`, NOT `assert`)
- Assert: `assert <expr>;` — must end with semicolon
- Lemma call: `LemmaName(args);` — no `call` keyword in Dafny 4
- Forall statement: `forall x | P(x) {{ ... }}` (curly braces, not ensures)
- Calc block: `calc {{ a; == {{ LemmaX(); }} b; }}`  (double braces)
- Attribute on method: `{{:timeLimitMultiplier 4}}` before `method`
- Trigger on quantifier: `forall x :: {{:trigger f(x)}} P(x)` — triggers ONLY go inside `forall`/`exists`, NEVER as standalone statements
- `decreases` clause goes after `modifies`, before body
- Map/seq/set comprehensions: `map x | P(x) :: f(x)`, `set x | P(x) :: f(x)`
- Ghost variables inside method: `ghost var v := ...;`
- No semicolon after `}}` closing a block
- `calc` block syntax (Dafny 4.x — calc is especially tricky):
  ```
  calc {{
    expr1;
    == {{ LemmaA(); }}   // each "hint" is {{ stmt; }}
    expr2;
    == {{ LemmaB(); }}
    expr3;
  }}
  ```
  Every opening `{{` inside a `calc` MUST have a matching `}}`. Count braces carefully.
- When in doubt, REMOVE complex `calc` blocks and replace with individual `assert` + lemma calls

## Output format
Return a single ```dafny ... ``` code block containing the complete fixed method.
After the block, briefly explain what you changed and why.
"""

    @staticmethod
    def _build_syntax_fix_prompt(
        method_source: str,
        error_lines: List[str],
    ) -> str:
        errors = "\n".join(error_lines[:10])
        return f"""The following Dafny method has syntax or type errors that prevent it from parsing.

## Method (with errors)
```dafny
{method_source}
```

## Dafny resolve errors
```
{errors}
```

## Instructions
Fix the syntax/type errors listed above. You MAY:
- Remove invalid annotations (e.g. standalone `{{:trigger ...}}` — triggers are ONLY valid inside `forall`/`exists` quantifiers, NOT as standalone statements)
- Fix mismatched braces in `calc` blocks
- Correct any malformed Dafny 4.x syntax

Do NOT change the proof intent or remove working `assert`/`lemma` calls.
Return a single ```dafny ... ``` block containing the corrected method.
"""

    # -- Utilities --------------------------------------------------------

    @staticmethod
    def _extract_code(response: str) -> str:
        """Extract the first ```dafny ... ``` block from an LLM response."""
        m = re.search(r"```dafny\s*(.*?)```", response, re.DOTALL)
        if m:
            return m.group(1).strip()
        # Fallback: try plain ``` block
        m = re.search(r"```\s*(.*?)```", response, re.DOTALL)
        if m:
            return m.group(1).strip()
        return ""

    @staticmethod
    def _classify_patch(new_text: str, original_text: str) -> str:
        """Heuristically decide if LLM did an annotation-only patch or full rewrite."""
        new_lines = set(new_text.splitlines())
        orig_lines = set(original_text.splitlines())
        changed = len(new_lines.symmetric_difference(orig_lines))
        total = max(len(orig_lines), 1)
        return "annotation" if changed / total < 0.3 else "rewrite"

    @staticmethod
    def _collect_error_text(method_result: MethodVerificationResult) -> str:
        parts = []
        parts.extend(method_result.error_messages[:5])
        if method_result.text_log_section:
            parts.append(method_result.text_log_section[:600])
        return "\n".join(parts)

    @staticmethod
    def _write_file(path: str, content: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    def _save_result(self, result: LLMPatchResult, output_dir: str) -> None:
        path = os.path.join(output_dir, "llm_patcher_result.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        self._log(f"  Result saved: {path}")

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)


# ── Convenience runner (mirrors llm_direct.py structure) ─────────────

def run_llm_patcher_on_sample(
    dfy_file: str,
    method_name: str,
    output_dir: str,
    llm_client,
    dafny_path: str = "dafny",
    timeout_seconds: int = 15,
    max_proof_rounds: int = 3,
    max_syntax_rounds: int = 2,
    diagnosis_hint: str = "",
    verbose: bool = True,
) -> LLMPatchResult:
    """
    One-shot convenience wrapper.  Re-verifies the original file first to get
    the MethodVerificationResult, then runs LLMPatcher.repair().

    Intended for use from scripts (analogous to run_z3_tuning / run_rule_repair
    in run_real_eval.py).
    """
    verifier = DafnyVerifier(
        dafny_path=dafny_path,
        timeout_seconds=timeout_seconds,
        cores=2,
    )

    # Phase 1: get baseline verification result
    p1_dir = os.path.join(output_dir, "p1_baseline")
    file_result = verifier.verify_and_collect(dfy_file, p1_dir, try_export_boogie=False)

    # Find the failing method
    failing = [
        m for m in file_result.timeout_methods
        if m.method_name == method_name
        or m.method_name.endswith("." + method_name)
    ]

    dummy_result = LLMPatchResult(
        method_name=method_name, dfy_file=dfy_file, final_status="unresolved"
    )

    if not failing:
        if verbose:
            print(f"  '{method_name}' not in failing list — already passes or not found")
        dummy_result.rounds.append(LLMPatchRound(
            round_num=0, patch_type="none", syntax_rounds=0,
            result="apply_failed",
            detail="method not in initial failing list",
        ))
        dummy_result.total_rounds = 0
        return dummy_result

    patcher = LLMPatcher(
        llm_client=llm_client,
        verifier=verifier,
        dafny_path=dafny_path,
        max_proof_rounds=max_proof_rounds,
        max_syntax_rounds=max_syntax_rounds,
        verbose=verbose,
    )

    patch_dir = os.path.join(output_dir, "llm_patch")
    return patcher.repair(
        dfy_file=dfy_file,
        method_name=method_name,
        method_result=failing[0],
        output_dir=patch_dir,
        diagnosis_hint=diagnosis_hint,
    )
