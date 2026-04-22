"""
Phase 5: Suggestion Validation and Iterative Feedback Loop.

Applies annotation suggestions to Dafny source, re-runs verification,
and reports whether the issue was fixed, still failing, or introduced new errors.

Supports multi-round iterative repair.
"""

import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from .verifier import DafnyVerifier, FileVerificationResult, MethodVerificationResult
from .suggester import AnnotationSuggestion, SuggestionResult


@dataclass
class ValidationOutcome:
    round_num: int
    suggestion: AnnotationSuggestion
    applied: bool
    result: str               # "verified" | "still_failed" | "new_errors" | "apply_failed"
    new_errors: List[str] = field(default_factory=list)
    verified_count: int = 0
    failed_count: int = 0
    elapsed_ms: float = 0.0
    modified_file: str = ""   # path to the modified .dfy file


@dataclass
class RepairHistory:
    original_file: str
    method_name: str
    rounds: List[ValidationOutcome] = field(default_factory=list)
    final_status: str = "unresolved"   # "resolved" | "unresolved" | "partial"
    total_rounds: int = 0
    best_file: Optional[str] = None    # path to best found file

    @property
    def success(self) -> bool:
        return self.final_status == "resolved"

    @property
    def fix_round(self) -> Optional[int]:
        for r in self.rounds:
            if r.result == "verified":
                return r.round_num
        return None


class SuggestionValidator:
    """
    Validates annotation suggestions by applying them and re-running Dafny.

    Key behaviors:
    - Creates file copies (never modifies originals)
    - Supports multi-round iterative repair
    - Tracks which suggestions introduced new errors
    - Records best intermediate state
    """

    def __init__(self, verifier: DafnyVerifier):
        self.verifier = verifier

    def validate_suggestion(
        self,
        dfy_file: str,
        method_name: str,
        suggestion: AnnotationSuggestion,
        output_dir: str,
        round_num: int = 1,
    ) -> ValidationOutcome:
        """
        Apply a single suggestion and check if the method now verifies.

        Returns ValidationOutcome describing what happened.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Apply suggestion to source (creates a new temp file)
        modified_file = self._apply_suggestion(dfy_file, method_name, suggestion, output_dir)
        if modified_file is None:
            return ValidationOutcome(
                round_num=round_num,
                suggestion=suggestion,
                applied=False,
                result="apply_failed",
                modified_file=dfy_file,
            )

        # Re-verify
        verify_out_dir = os.path.join(output_dir, f"round_{round_num}_verify")
        t0 = time.time()
        file_result = self.verifier.verify_and_collect(
            modified_file, verify_out_dir,
            extra_args=[f"--filter-symbol:{method_name}"],
            try_export_boogie=False,  # skip boogie for speed in validation
        )
        elapsed_ms = (time.time() - t0) * 1000

        # If Dafny produced no results row for the target symbol (often due to
        # parse/type errors or filter mismatch), do not treat this as verified.
        target_rows = [
            m for m in file_result.methods
            if m.method_name == method_name
        ]
        if not target_rows:
            return ValidationOutcome(
                round_num=round_num,
                suggestion=suggestion,
                applied=True,
                result="apply_failed",
                modified_file=modified_file,
            )

        # Check method-specific outcome
        method_failed = any(m.outcome != "Passed" for m in target_rows)
        # Check if new errors appeared (in other methods)
        original_failures = {method_name}
        new_failures = {
            m.method_name for m in file_result.methods
            if m.outcome != "Passed" and m.method_name not in original_failures
        }

        if not method_failed and not new_failures:
            result_str = "verified"
        elif not method_failed and new_failures:
            result_str = "new_errors"
        else:
            result_str = "still_failed"

        return ValidationOutcome(
            round_num=round_num,
            suggestion=suggestion,
            applied=True,
            result=result_str,
            new_errors=list(new_failures),
            verified_count=file_result.total_verified,
            failed_count=file_result.total_errors,
            elapsed_ms=elapsed_ms,
            modified_file=modified_file,
        )

    def iterative_repair(
        self,
        dfy_file: str,
        method_name: str,
        suggestion_results: List[SuggestionResult],
        output_dir: str,
        max_rounds: int = 3,
    ) -> RepairHistory:
        """
        Multi-round iterative repair.

        Each round tries the top suggestion from the list.
        If it fails, moves to the next suggestion.
        Tracks history and returns best result.
        """
        history = RepairHistory(
            original_file=dfy_file,
            method_name=method_name,
        )

        current_file = dfy_file
        round_num = 0

        # Flatten all suggestions across all diagnoses
        all_suggestions = []
        for sr in suggestion_results:
            all_suggestions.extend(sr.suggestions)

        for suggestion in all_suggestions[:max_rounds]:
            round_num += 1
            round_dir = os.path.join(output_dir, f"round_{round_num}")

            outcome = self.validate_suggestion(
                current_file, method_name, suggestion, round_dir, round_num
            )
            history.rounds.append(outcome)

            if outcome.result == "verified":
                history.final_status = "resolved"
                history.best_file = outcome.modified_file
                break

            if outcome.result == "apply_failed":
                continue

            # Use the modified file as base for next round (progressive refinement)
            if outcome.result == "still_failed" and outcome.applied:
                current_file = outcome.modified_file

            if outcome.result == "new_errors":
                # Don't cascade new-error files
                pass

        history.total_rounds = round_num

        if history.final_status != "resolved":
            # Check if we made partial progress
            best_failed = sum(1 for r in history.rounds if r.result != "verified")
            if best_failed < len(all_suggestions):
                history.final_status = "partial"

        return history

    # ----------------------------------------------------------------
    # Source modification helpers
    # ----------------------------------------------------------------

    def _apply_suggestion(
        self,
        dfy_file: str,
        method_name: str,
        suggestion: AnnotationSuggestion,
        output_dir: str,
    ) -> Optional[str]:
        """
        Apply a suggestion to the source file, return path to modified copy.
        Returns None if application fails.
        """
        try:
            with open(dfy_file, encoding='utf-8') as f:
                source = f.read()
        except Exception:
            return None

        modified = self._insert_annotation(source, method_name, suggestion)
        if modified is None:
            return None

        # Write to new file
        base_name = os.path.basename(dfy_file).replace('.dfy', '')
        out_file = os.path.join(output_dir, f"{base_name}_modified.dfy")
        os.makedirs(output_dir, exist_ok=True)
        try:
            with open(out_file, 'w', encoding='utf-8') as f:
                f.write(modified)
            return out_file
        except Exception:
            return None

    def _insert_annotation(
        self,
        source: str,
        method_name: str,
        suggestion: AnnotationSuggestion,
    ) -> Optional[str]:
        """
        Insert annotation code into source at the appropriate location.

        Handles:
        - add_method_attribute: insert/adjust Dafny method attributes (e.g., {:vcs_split_on_every_assert})
        - add_invariant: insert after 'while' or 'for' line
        - add_trigger: modify quantifier expressions
        - add_assert: insert before the relevant expression
        - add_lemma: insert before the method definition
        - rewrite: add as comment (requires human review)
        """
        stype = suggestion.suggestion_type
        code = suggestion.code.strip()

        if stype == "add_method_attribute":
            return self._insert_method_attributes(source, method_name, code)
        elif stype == "add_invariant":
            return self._insert_invariant(source, method_name, code)
        elif stype == "add_trigger":
            return self._insert_trigger_comment(source, method_name, code)
        elif stype == "add_assert":
            return self._insert_assert(source, method_name, code)
        elif stype == "add_assert_decompose":
            return self._insert_assert_decompose(source, method_name, code)
        elif stype == "add_lemma":
            return self._insert_lemma_before_method(source, method_name, code)
        elif stype == "add_lemma_call":
            return self._insert_lemma_call_in_body(source, method_name, code)
        elif stype == "rewrite":
            return self._insert_comment_before_method(source, method_name, code)
        else:
            # Fallback: add as comment
            return self._insert_comment_before_method(source, method_name, code)

    def _insert_method_attributes(self, source: str, method_name: str, code: str) -> Optional[str]:
        """
        Insert (or update) one or more Dafny attributes on the target symbol.

        The suggestion `code` may contain:
          - a single attribute, e.g. `{:vcs_split_on_every_assert}`
          - multiple attributes, e.g. `{:vcs_split_on_every_assert} {:timeLimitMultiplier 4}`

        For numeric attributes like `timeLimitMultiplier` and `rlimit`, this
        method never decreases an existing value.
        """
        if not code:
            return None

        attrs = re.findall(r'\{\:[^}]*\}', code)
        if not attrs:
            # Accept bare attribute content as a convenience (best-effort).
            stripped = code.strip()
            if not stripped:
                return None
            if stripped.startswith("{:") and stripped.endswith("}"):
                attrs = [stripped]
            else:
                attrs = [f"{{:{stripped.strip('{} ').strip()}}}"]

        changed = False
        modified = source
        for attr in attrs:
            updated = self._insert_or_update_method_attribute(modified, method_name, attr)
            if updated is None or updated == modified:
                continue
            modified = updated
            changed = True

        return modified if changed else None

    def _insert_or_update_method_attribute(
        self, source: str, method_name: str, attr_text: str
    ) -> Optional[str]:
        """
        Insert one attribute `{:name ...}` into the declaration of `method_name`,
        or update it if already present.
        """
        attr_text = (attr_text or "").strip()
        m = re.match(r'^\{\:\s*([A-Za-z_]\w*)\s*([^}]*)\}$', attr_text)
        if not m:
            return None
        attr_name = m.group(1)
        attr_args = (m.group(2) or "").strip()

        method_start = self._find_method_start(source, method_name)
        if method_start < 0:
            return None

        header_region = source[method_start: min(method_start + 4000, len(source))]
        name_m = re.search(
            rf'(?<![A-Za-z0-9_\']){re.escape(method_name)}(?![A-Za-z0-9_\'])',
            header_region,
        )
        if not name_m:
            return None
        name_pos = method_start + name_m.start()
        prefix = source[method_start:name_pos]

        # Detect an existing attribute in the declaration prefix (before the name).
        existing_attr_re = re.compile(
            rf'\{{\:\s*{re.escape(attr_name)}\b[^}}]*\}}',
            re.DOTALL,
        )
        existing = existing_attr_re.search(prefix)
        if existing:
            # If the attr takes a numeric argument, only increase it.
            if attr_name in {"timeLimitMultiplier", "rlimit", "resource_limit"}:
                new_n = None
                m_new = re.search(r'\b(\d+)\b', attr_args)
                if m_new:
                    new_n = int(m_new.group(1))
                m_old = re.search(rf'\{{\:\s*{re.escape(attr_name)}\s+(\d+)\s*\}}', existing.group(0))
                old_n = int(m_old.group(1)) if m_old else None
                if new_n is not None and old_n is not None and new_n <= old_n:
                    return None

            if not attr_args:
                return None  # already present; nothing to update

            # Update existing attribute arguments (first occurrence only).
            updated_attr = f"{{:{attr_name} {attr_args}}}"
            new_prefix = (prefix[:existing.start()] + updated_attr + prefix[existing.end():])
            if new_prefix == prefix:
                return None
            return source[:method_start] + new_prefix + source[name_pos:]

        # Insert the attribute before the method name, after any existing attrs/modifiers.
        insertion = attr_text + " "
        return source[:name_pos] + insertion + source[name_pos:]

    def _insert_lemma_call_in_body(self, source: str, method_name: str, call_code: str) -> Optional[str]:
        """
        Insert a lemma call statement at the very start of the target method's body
        (right after the opening '{').

        Example: inserts `LemmaNatAdd(a, b);` as the first line of the method body.
        If the code looks like a comment (starts with '//'), returns None to avoid
        wasting a round on a no-op.
        """
        if not call_code or call_code.startswith("//"):
            return None

        method_start = self._find_method_start(source, method_name)
        body_start = self._find_method_body_start(source, method_name)
        if method_start < 0 or body_start < 0:
            return None

        # Prefer matching the indentation of the first statement in the body.
        rest = source[body_start:]
        first_line_match = re.search(r'\n( +|\t+)\S', rest)
        if first_line_match:
            body_indent = first_line_match.group(1)
        else:
            line_start = source.rfind('\n', 0, method_start) + 1
            decl_indent = source[line_start:method_start]
            body_indent = decl_indent + '  '

        formatted = '\n'.join(body_indent + line for line in call_code.strip().split('\n'))
        formatted = '\n' + formatted + '\n'
        return source[:body_start] + formatted + source[body_start:]

    def _insert_invariant(self, source: str, method_name: str, invariant_code: str) -> Optional[str]:
        """Insert invariant(s) after the first 'while' or 'for' loop in the method."""
        method_start = self._find_method_start(source, method_name)
        if method_start < 0:
            return None

        method_text = source[method_start:]

        # Find first 'while' or 'for' loop in the method
        loop_match = re.search(r'\b(while|for)\b[^\n]*\n', method_text)
        if not loop_match:
            # No loop found; add as comment before method
            return self._insert_comment_before_method(source, method_name, invariant_code)

        loop_end = method_start + loop_match.end()

        # Find the indentation of the while line
        line_start = source.rfind('\n', 0, method_start + loop_match.start()) + 1
        indent = ''
        for c in source[line_start:]:
            if c in (' ', '\t'):
                indent += c
            else:
                break
        indent += '  '  # add one more level of indentation

        # Format invariant code with proper indentation
        formatted = '\n'.join(indent + line for line in invariant_code.split('\n'))
        formatted = formatted + '\n'

        return source[:loop_end] + formatted + source[loop_end:]

    def _insert_trigger_comment(self, source: str, method_name: str, code: str) -> Optional[str]:
        """
        Inject {:trigger expr} annotations into forall/exists expressions.

        Strategy:
          1. Locate the method in source.
          2. Find all bare `forall/exists vars [| guard] ::` patterns (no trigger yet).
          3. For each, pick a trigger from the body: prefer fn-call f(var, ...) over
             subscript s[var].  Bare variable is NEVER used as trigger.
          4. If no quantifier was injectable, return None (caller falls through to next
             suggestion type — do not insert a useless comment).
        """
        method_start = self._find_method_start(source, method_name)
        if method_start < 0:
            return None

        # Match bare quantifiers without an existing {:trigger ...}
        # Handles: forall i ::   forall i, j ::   forall i | guard ::
        # Groups: (1)=keyword  (2)=bound_vars  (3)=optional_guard (with | prefix)
        quant_re = re.compile(
            r'\b(forall|exists)\s+'          # keyword
            r'([\w,\s:]+?)'                  # bound vars (non-greedy)
            r'(\s*\|[^:{]+?)?'              # optional guard | ... | (captured)
            r'\s*'
            r'(?!\{:trigger)'               # not already annotated
            r'::'                           # separator
        )

        method_region = source[method_start:]

        def _make_trigger(vars_part: str, body: str) -> Optional[str]:
            """
            Pick best trigger from quantifier body.
            Returns None if no suitable trigger found (bare var is rejected).
            """
            # Strip type annotations to get bare variable names
            vars_clean = re.sub(r':\s*[\w.\[\]]+', '', vars_part)
            bound_vars = [v.strip() for v in re.split(r'[,\s]+', vars_clean)
                          if v.strip() and re.match(r'^\w+$', v.strip())]
            if not bound_vars:
                return None

            # 1. Function/predicate call containing any bound var (best for E-matching)
            for var in bound_vars:
                fn_call = re.search(
                    rf'\b(\w+)\s*\(\s*[^)]*\b{re.escape(var)}\b[^)]*\)',
                    body[:300]
                )
                if fn_call:
                    return fn_call.group(0)

            # 2. Subscript expression s[var]
            for var in bound_vars:
                subscript = re.search(rf'\b(\w+)\[{re.escape(var)}\]', body)
                if subscript:
                    return subscript.group(0)

            return None   # bare variable is never a good trigger

        injected = 0
        result_parts = []
        pos = 0
        for m in quant_re.finditer(method_region):
            quant_kw = m.group(1)
            vars_part = m.group(2).strip()
            guard     = m.group(3) or ""   # e.g. " | 0 <= i < n" or ""
            body_start_off = m.end()
            body_snippet = method_region[body_start_off:body_start_off + 300]

            trigger = _make_trigger(vars_part, body_snippet)
            if trigger is None:
                continue    # no good trigger — skip this quantifier

            # Trigger annotation goes between bound vars and guard (before ::)
            replacement = f"{quant_kw} {vars_part} {{:trigger {trigger}}}{guard} ::"
            result_parts.append(method_region[pos:m.start()])
            result_parts.append(replacement)
            pos = m.end()
            injected += 1

        if injected == 0:
            # No quantifier could be annotated — signal failure so caller
            # can try the next suggestion (assert decompose, lemma, etc.)
            return None

        result_parts.append(method_region[pos:])
        return source[:method_start] + ''.join(result_parts)

    def _insert_assert(self, source: str, method_name: str, code: str) -> Optional[str]:
        """Insert assert statement(s) at the start of the method body."""
        body_start = self._find_method_body_start(source, method_name)
        if body_start < 0:
            return None

        # Determine indentation from first statement in body
        rest = source[body_start:]
        first_line_match = re.search(r'\n( +|\t+)\S', rest)
        indent = first_line_match.group(1) if first_line_match else '  '

        formatted = '\n'.join(indent + line for line in code.split('\n'))
        formatted = '\n' + formatted + '\n'

        return source[:body_start] + formatted + source[body_start:]

    # ----------------------------------------------------------------
    # assert decompose helpers
    # ----------------------------------------------------------------

    @staticmethod
    def _split_conjunction(expr: str) -> List[str]:
        """
        Split 'A && B && C' on top-level '&&' (ignoring && inside parentheses/brackets).
        Returns the original single-element list when there is nothing to split.
        """
        parts: List[str] = []
        depth = 0
        current: List[str] = []
        i = 0
        while i < len(expr):
            ch = expr[i]
            if ch in '([':
                depth += 1
                current.append(ch)
            elif ch in ')]':
                depth -= 1
                current.append(ch)
            elif expr[i:i+2] == '&&' and depth == 0:
                part = ''.join(current).strip()
                if part:
                    parts.append(part)
                current = []
                i += 2
                continue
            else:
                current.append(ch)
            i += 1
        tail = ''.join(current).strip()
        if tail:
            parts.append(tail)
        return parts if parts else [expr]

    def _insert_assert_decompose(
        self, source: str, method_name: str, code: str
    ) -> Optional[str]:
        """
        Source-level --isolate-assertions:

        Pass A — split existing 'assert A && B && C;' conjunctions into
                  separate 'assert A; assert B; assert C;' statements.
        Pass B — if `code` contains explicit 'assert ...' lines (from ensures
                  analysis in suggester), insert them near the end of the method
                  body so each ensures clause is checked independently.
        """
        method_start = self._find_method_start(source, method_name)
        body_start = self._find_method_body_start(source, method_name)
        if method_start < 0 or body_start < 0:
            return None

        # Locate matching closing brace of method body
        depth = 1
        body_end = body_start
        for i in range(body_start, min(body_start + 100_000, len(source))):
            if source[i] == '{':
                depth += 1
            elif source[i] == '}':
                depth -= 1
                if depth == 0:
                    body_end = i
                    break
        if body_end == body_start:
            return None

        body = source[body_start:body_end]

        # ── Pass A: split complex assert conjunctions ──
        complex_assert_re = re.compile(
            r'\bassert\s+'
            r'((?:[^;{}]|&&)+&&(?:[^;{}]|&&)+)'   # expr with at least one &&
            r'\s*;'
        )

        def do_split(m: re.Match) -> str:
            expr = m.group(1).strip()
            parts = self._split_conjunction(expr)
            if len(parts) <= 1:
                return m.group(0)
            # Detect indentation of the assert line in the FULL source
            abs_start = body_start + m.start()
            line_begin = source.rfind('\n', 0, abs_start) + 1
            indent = ''
            for ch in source[line_begin:]:
                if ch in ' \t':
                    indent += ch
                else:
                    break
            return '\n'.join(f'{indent}assert {p.strip()};' for p in parts)

        new_body = complex_assert_re.sub(do_split, body)

        # ── Pass B: insert explicit asserts from code (ensures analysis) ──
        if code.strip() and code.strip() != '__split_conjunctions__':
            explicit = [ln.strip() for ln in code.splitlines()
                        if ln.strip().startswith('assert ')]
            if explicit:
                # Find indentation of the last non-empty line in body
                last_line = re.search(r'\n([ \t]+)\S[^\n]*(?:\n[ \t]*)*$', new_body)
                indent = last_line.group(1) if last_line else '  '
                insertion = '\n' + '\n'.join(indent + ln for ln in explicit) + '\n'
                new_body = new_body.rstrip('\n') + insertion

        if new_body == body:
            return None   # nothing changed — signal apply_failed to caller

        return source[:body_start] + new_body + source[body_end:]

    def _insert_lemma_before_method(self, source: str, method_name: str, code: str) -> Optional[str]:
        """Insert a lemma definition before the method."""
        method_start = self._find_method_start(source, method_name)
        if method_start < 0:
            return None

        # Find the line start
        line_start = source.rfind('\n', 0, method_start) + 1

        formatted = '\n' + code + '\n\n'
        return source[:line_start] + formatted + source[line_start:]

    def _insert_comment_before_method(self, source: str, method_name: str, code: str) -> Optional[str]:
        """Insert code/comment before method as a DafnyDiag suggestion."""
        method_start = self._find_method_start(source, method_name)
        if method_start < 0:
            return None

        line_start = source.rfind('\n', 0, method_start) + 1
        comment = '// DafnyDiag suggestion:\n'
        comment += '\n'.join(f'// {line}' for line in code.split('\n'))
        comment += '\n'

        return source[:line_start] + comment + source[line_start:]

    def _find_method_start(self, source: str, method_name: str) -> int:
        """Find the character offset of the method declaration."""
        # Support attributes between keyword and name, e.g.:
        #   method {:timeLimitMultiplier 2} Foo(...)
        # Also support common Dafny modifiers (ghost/static/opaque/twostate/least/greatest).
        pattern = (
            rf'(?:^|\n)[ \t]*'
            rf'(?:\{{\:[^}}]*\}}\s*)*'
            rf'(?:ghost\s+|static\s+|opaque\s+|twostate\s+|least\s+|greatest\s+)*'
            rf'(?:method|function|lemma|predicate|iterator)\b'
            rf'(?:\s+\{{\:[^}}]*\}})*'
            # Dafny identifiers may include a trailing apostrophe (e.g., Foo'), so avoid \b.
            rf'\s+{re.escape(method_name)}(?![A-Za-z0-9_\'])'
        )
        match = re.search(pattern, source, re.MULTILINE)
        if not match:
            return -1
        start = match.start()
        if source[start] == '\n':
            start += 1
        return start

    def _find_method_body_start(self, source: str, method_name: str) -> int:
        """Find the character offset of the '{' that starts the method body."""
        method_start = self._find_method_start(source, method_name)
        if method_start < 0:
            return -1

        # Prefer the body-opening brace on its own line at the same indentation
        # as the declaration (attributes use "{:...}" and must be ignored).
        line_start = source.rfind('\n', 0, method_start) + 1
        indent = source[line_start:method_start]
        search_start = method_start
        search_end = min(len(source), method_start + 20_000)

        body_line_re = re.compile(r'\n' + re.escape(indent) + r'[ \t]*\{(?!:)')
        m = body_line_re.search(source, search_start, search_end)
        if m:
            return m.end()  # position after the '{'

        # Fallback: scan forward for the first non-attribute '{' shortly after the header.
        in_sl_comment = False
        in_ml_comment = False
        in_str = False
        i = search_start
        while i < search_end:
            c = source[i]
            nxt = source[i + 1] if i + 1 < search_end else ''
            if in_sl_comment:
                if c == '\n':
                    in_sl_comment = False
                i += 1
                continue
            if in_ml_comment:
                if c == '*' and nxt == '/':
                    in_ml_comment = False
                    i += 2
                else:
                    i += 1
                continue
            if in_str:
                if c == '\\':
                    i += 2
                    continue
                if c == '"':
                    in_str = False
                i += 1
                continue

            if c == '/' and nxt == '/':
                in_sl_comment = True
                i += 2
                continue
            if c == '/' and nxt == '*':
                in_ml_comment = True
                i += 2
                continue
            if c == '"':
                in_str = True
                i += 1
                continue

            if c == '{':
                if nxt == ':':
                    end = source.find('}', i + 2, search_end)
                    i = (end + 1) if end != -1 else (i + 1)
                    continue
                return i + 1
            i += 1

        return -1
