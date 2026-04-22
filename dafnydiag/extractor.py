"""
Phase 2: Multi-Layer Feature Extraction.

Extracts features from:
  - Dafny source (text/AST level analysis)
  - Verification text log (per-assertion breakdown, resource counts)
  - SMT2 files (if exported via --boogie /proverLog:)
  - Boogie IR (if exported via --boogie /print:)

Dafny 4.x compatible: gracefully handles missing Boogie/SMT2 exports.
"""

import os
import re
from typing import Dict, Any, List, Optional

from .verifier import MethodVerificationResult, FileVerificationResult


class MultiLayerFeatureExtractor:
    """
    Extracts and fuses features from Dafny, verification log, Boogie, and SMT2 layers.

    Returns a unified feature dict for use by TimeoutDiagnoser.
    """

    def extract_all(
        self,
        dfy_file: str,
        method: MethodVerificationResult,
        file_result: FileVerificationResult,
        layers: Optional[Dict[str, bool]] = None,
    ) -> Dict[str, Any]:
        """
        Main entry: fuse all layers and return feature dict.
        """
        layer_mask = layers or {
            "dafny": True,
            "log": True,
            "boogie": True,
            "smt2": True,
        }
        source = self._read_file(dfy_file)
        method_source = self._extract_method_source(source, method.method_name)

        dafny_feats = (
            self._extract_dafny_features(method_source, method.method_name)
            if layer_mask.get("dafny", True) else {}
        )
        log_feats = (
            self._extract_log_features(method)
            if layer_mask.get("log", True) else {}
        )
        boogie_feats = (
            self._extract_boogie_features(file_result.output_dir)
            if layer_mask.get("boogie", True) else {"boogie_available": False}
        )
        smt2_feats = (
            self._extract_smt2_features(file_result.output_dir)
            if layer_mask.get("smt2", True) else {"smt2_available": False}
        )

        return {
            **dafny_feats,
            **log_feats,
            **boogie_feats,
            **smt2_feats,
            # raw text for LLM / rule scanning
            "_method_source": method_source,
            "_full_source": source,
            "_method_name": method.method_name,
            "_dfy_file": dfy_file,
            "_output_dir": file_result.output_dir,   # for bpl_slicer
            "_vc_type": method.vc_type,
            "_outcome": method.outcome,
            "_duration_ms": method.duration_ms,
            "_resource_count": method.resource_count,
        }

    # ----------------------------------------------------------------
    # Dafny source layer
    # ----------------------------------------------------------------

    def _extract_dafny_features(
        self, method_source: str, method_name: str
    ) -> Dict[str, Any]:
        """Text-level feature extraction from Dafny source."""
        src = method_source
        # Strip single-line comments before counting keywords so that
        # "// MISSING: invariant ..." does not inflate counts.
        src_no_comments = re.sub(r'//[^\n]*', '', src)

        # Loop structure
        while_count = len(re.findall(r'\bwhile\b', src_no_comments))
        for_count = len(re.findall(r'\bfor\b\s+\w+', src_no_comments))
        # Count only real invariant/decreases/modifies keywords (not in comments)
        invariant_count = len(re.findall(r'^\s*invariant\b', src_no_comments, re.MULTILINE))
        decreases_count = len(re.findall(r'^\s*decreases\b', src_no_comments, re.MULTILINE))
        modifies_count  = len(re.findall(r'^\s*modifies\b',  src_no_comments, re.MULTILINE))

        # Quantifiers (search in no-comment source, but ensure spec quantifiers are caught)
        forall_count = len(re.findall(r'\bforall\b', src_no_comments))
        exists_count = len(re.findall(r'\bexists\b', src_no_comments))
        trigger_count = src_no_comments.count("{:trigger")
        auto_trigger_count = (src_no_comments.count("{:autoTrigger")
                              + src_no_comments.count("{:autotrigger"))

        # Specification counts (from no-comment source)
        requires_count = len(re.findall(r'^\s*requires\b', src_no_comments, re.MULTILINE))
        ensures_count  = len(re.findall(r'^\s*ensures\b',  src_no_comments, re.MULTILINE))
        assert_count = len(re.findall(r'\bassert\b', src_no_comments))
        assume_count = len(re.findall(r'\bassume\b', src_no_comments))
        calc_count   = len(re.findall(r'\bcalc\b',   src_no_comments))

        # Data structures
        uses_array = bool(re.search(r'\barray\b|\.Length\b', src))
        uses_seq = bool(re.search(r'\bseq\s*<|\|[a-zA-Z]|s\s*\[', src))
        uses_map = bool(re.search(r'\bmap\s*<', src))
        uses_set = bool(re.search(r'\bset\s*<', src))
        uses_multiset = bool(re.search(r'\bmultiset\s*<', src))

        # Bit operations (crypto / network protocol scenarios)
        bitwise_ops = ["<<", ">>", " & ", " | ", " ^ ", "bv32", "bv64",
                       "bv8", "bv16", "bv128", " as bv"]
        has_bitwise = any(op in src for op in bitwise_ops)
        bv_op_density = sum(src.count(op) for op in bitwise_ops) / max(len(src.split()), 1)
        # BV types in method/function signature (: bv8, : bv16, : bv32, etc.)
        # This is a strong signal — BV-typed parameters imply BV-heavy verification
        has_bv_type_params = bool(re.search(r':\s*bv\d+', src))

        # Lemma / ghost (use comment-stripped source to avoid "// MISSING: lemma ...")
        calls_lemma = bool(re.search(r'\bLemma\b|\blemma\b', src_no_comments))
        has_ghost = bool(re.search(r'\bghost\b', src))
        has_label = bool(re.search(r'\blabel\b', src))

        # Recursive functions
        is_recursive = bool(re.search(
            rf'\b{re.escape(method_name)}\b.*?\(.*?\b{re.escape(method_name)}\b',
            src, re.DOTALL
        ))

        # Nonlinear arithmetic (mul, div, mod with variables)
        has_mul = bool(re.search(r'\b\w+\s*\*\s*[\w(]', src))
        has_div = bool(re.search(r'\b\w+\s*/\s*\w+', src))
        has_mod = bool(re.search(r'\b\w+\s*%\s*\w+', src))
        has_nonlinear = has_mul or has_div or has_mod

        # NL in specific high-value locations
        # Check *, / and % (not just * as before) — division/modulo in postconditions
        # are equally strong NIA signals (e.g., `x / d < x`, `a % m == b % m`).
        ensures_lines = re.findall(r'^\s*ensures\b[^\n]+', src_no_comments, re.MULTILINE)
        ensures_text = ' '.join(ensures_lines)
        nl_in_ensures = bool(re.search(
            r'\b\w+\s*[*/%]\s*[\w(]|\b\w+\s*/\s*\w+', ensures_text
        ))

        # Function call inside loop invariants (suggests recursive spec needing a lemma)
        invariant_lines = re.findall(r'^\s*invariant\b[^\n]+', src_no_comments, re.MULTILINE)
        invariant_text = ' '.join(invariant_lines)
        uses_fn_in_invariant = bool(re.search(r'\b[A-Za-z]\w+\s*\(', invariant_text))

        while_conditions = re.findall(r'\bwhile\b[^\n{]+', src_no_comments)
        loop_cond_text = ' '.join(while_conditions)
        nl_in_loop_condition = bool(re.search(r'\b\w+\s*\*\s*[\w(]', loop_cond_text))

        # Method type
        is_lemma = bool(re.match(r'\s*lemma\s', src))
        is_function = bool(re.match(r'\s*(ghost\s+)?function\s', src))
        is_method = not is_lemma and not is_function

        # Body length
        body_lines = src.count('\n')

        # Invariant coverage ratio
        loop_count = while_count + for_count
        inv_ratio = invariant_count / max(loop_count, 1)

        # Heuristic: loop modifies array/seq without enough invariants
        loop_modifies_array = (loop_count > 0 and (uses_array or uses_seq) and
                               modifies_count > 0)

        return {
            # Loop
            "dafny_while_count": while_count,
            "dafny_for_count": for_count,
            "dafny_loop_count": loop_count,
            "dafny_invariant_count": invariant_count,
            "dafny_decreases_count": decreases_count,
            "dafny_modifies_count": modifies_count,
            "dafny_invariant_ratio": inv_ratio,
            "dafny_loop_modifies_array": loop_modifies_array,
            # Quantifier
            "dafny_forall_count": forall_count,
            "dafny_exists_count": exists_count,
            "dafny_quantifier_count": forall_count + exists_count,
            "dafny_trigger_count": trigger_count,
            "dafny_auto_trigger_count": auto_trigger_count,
            "dafny_trigger_ratio": trigger_count / max(forall_count + exists_count, 1),
            # Spec
            "dafny_requires_count": requires_count,
            "dafny_ensures_count": ensures_count,
            "dafny_assert_count": assert_count,
            "dafny_assume_count": assume_count,
            "dafny_calc_count": calc_count,
            # Data structures
            "dafny_uses_array": uses_array,
            "dafny_uses_seq": uses_seq,
            "dafny_uses_map": uses_map,
            "dafny_uses_set": uses_set,
            "dafny_uses_multiset": uses_multiset,
            # Bitwise
            "dafny_has_bitwise": has_bitwise,
            "dafny_bv_op_density": bv_op_density,
            "dafny_has_bv_type_params": has_bv_type_params,
            # Arithmetic
            "dafny_has_mul": has_mul,
            "dafny_has_div": has_div,
            "dafny_has_mod": has_mod,
            "dafny_has_nonlinear": has_nonlinear,
            "dafny_nl_in_ensures": nl_in_ensures,
            "dafny_nl_in_loop_condition": nl_in_loop_condition,
            "dafny_uses_fn_in_invariant": uses_fn_in_invariant,
            # Structure
            "dafny_calls_lemma": calls_lemma,
            "dafny_has_ghost": has_ghost,
            "dafny_is_recursive": is_recursive,
            "dafny_is_lemma": is_lemma,
            "dafny_is_function": is_function,
            "dafny_is_method": is_method,
            "dafny_body_lines": body_lines,
        }

    # ----------------------------------------------------------------
    # Verification log layer (text log from --log-format text)
    # ----------------------------------------------------------------

    def _extract_log_features(
        self, method: MethodVerificationResult
    ) -> Dict[str, Any]:
        """Extract features from the per-method verification log."""
        section = method.text_log_section

        # Assertion batch statistics
        batches = method.assertion_batches
        n_batches = len(batches)
        invalid_batches = sum(1 for b in batches if b.outcome in ("Invalid", "OutOfResource", "TimedOut"))
        max_resource = max((b.resource_count for b in batches), default=0)
        max_duration = max((b.duration_ms for b in batches), default=0.0)
        total_assertions = sum(len(b.assertions) for b in batches)

        # Check specific assertion types from log
        loop_inv_assertions = sum(
            1 for b in batches
            for a in b.assertions
            if "loop invariant" in a.lower() or "invariant" in a.lower()
        )
        postcond_assertions = sum(
            1 for b in batches
            for a in b.assertions
            if "postcondition" in a.lower() or "ensures" in a.lower()
        )
        termination_assertions = sum(
            1 for b in batches
            for a in b.assertions
            if "terminates" in a.lower() or "decreases" in a.lower()
        )
        index_range_assertions = sum(
            1 for b in batches
            for a in b.assertions
            if "index" in a.lower() or "range" in a.lower()
        )

        # Overall outcome
        is_failed = method.outcome in ("Failed", "TimedOut", "OutOfResource")
        is_timed_out = method.outcome == "TimedOut"
        is_out_of_resource = method.outcome == "OutOfResource"

        return {
            "log_n_batches": n_batches,
            "log_invalid_batches": invalid_batches,
            "log_max_resource": max_resource,
            "log_max_duration_ms": max_duration,
            "log_total_assertions": total_assertions,
            "log_loop_inv_assertions": loop_inv_assertions,
            "log_postcond_assertions": postcond_assertions,
            "log_termination_assertions": termination_assertions,
            "log_index_range_assertions": index_range_assertions,
            "log_is_failed": is_failed,
            "log_is_timed_out": is_timed_out,
            "log_is_out_of_resource": is_out_of_resource,
            "log_resource_count": method.resource_count,
            "log_duration_ms": method.duration_ms,
        }

    # ----------------------------------------------------------------
    # Boogie layer (optional: from /print: export)
    # ----------------------------------------------------------------

    def _extract_boogie_features(self, output_dir: str) -> Dict[str, Any]:
        """Extract features from Boogie IR if available."""
        boogie_file = os.path.join(output_dir, "boogie.bpl")
        if not os.path.exists(boogie_file):
            return {"boogie_available": False}

        try:
            with open(boogie_file, encoding='utf-8') as f:
                src = f.read()
        except Exception:
            return {"boogie_available": False}

        return {
            "boogie_available": True,
            "boogie_file_size": len(src),
            "boogie_procedure_count": src.count("procedure "),
            "boogie_has_loop_head": "LoopHead" in src,
            "boogie_assert_count": len(re.findall(r'\bassert\b', src)),
            "boogie_assume_count": len(re.findall(r'\bassume\b', src)),
            "boogie_havoc_count": len(re.findall(r'\bhavoc\b', src)),
            "boogie_forall_count": len(re.findall(r'\bforall\b', src)),
            "boogie_exists_count": len(re.findall(r'\bexists\b', src)),
            "boogie_select_count": len(re.findall(r'\bselect\b', src)),
            "boogie_store_count": len(re.findall(r'\bstore\b', src)),
            "boogie_impl_count": src.count("implementation "),
        }

    # ----------------------------------------------------------------
    # SMT2 layer (optional: from /proverLog: export)
    # ----------------------------------------------------------------

    def _extract_smt2_features(self, output_dir: str) -> Dict[str, Any]:
        """Extract features from SMT2 files if available."""
        smt2_files = [
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.endswith('.smt2') or '.smt2.' in f
        ] if os.path.isdir(output_dir) else []

        if not smt2_files:
            return {"smt2_available": False}

        bv_ops = [
            "bvadd", "bvsub", "bvmul", "bvand", "bvor", "bvxor",
            "bvshl", "bvlshr", "bvashr", "bvnot", "bvneg",
            "bvult", "bvslt", "bvugt", "bvsgt", "bvuge", "bvsge",
            "bvudiv", "bvsdiv", "bvurem", "bvsrem",
        ]
        array_ops = ["select", "store"]

        totals: Dict[str, int] = {
            "smt2_total_size": 0,
            "smt2_assert_count": 0,
            "smt2_forall_count": 0,
            "smt2_exists_count": 0,
            "smt2_declare_fun_count": 0,
            "smt2_bv_op_count": 0,
            "smt2_array_op_count": 0,
            "smt2_nonlinear_count": 0,
            "smt2_ite_count": 0,
            "smt2_let_count": 0,
            "smt2_pattern_count": 0,
            "smt2_max_depth": 0,
            "smt2_file_count": len(smt2_files),
        }

        for smt2_file in smt2_files:
            try:
                with open(smt2_file, encoding='utf-8') as f:
                    content = f.read()
            except Exception:
                continue

            totals["smt2_total_size"] += len(content)
            totals["smt2_assert_count"] += content.count("(assert")
            totals["smt2_forall_count"] += content.count("(forall")
            totals["smt2_exists_count"] += content.count("(exists")
            totals["smt2_declare_fun_count"] += content.count("(declare-fun")
            totals["smt2_ite_count"] += content.count("(ite ")
            totals["smt2_let_count"] += content.count("(let ")
            totals["smt2_pattern_count"] += content.count(":pattern")

            for op in bv_ops:
                totals["smt2_bv_op_count"] += content.count(f"({op} ")

            for op in array_ops:
                totals["smt2_array_op_count"] += content.count(f"({op} ")

            # Non-linear: (* var var) pattern
            totals["smt2_nonlinear_count"] += len(
                re.findall(r'\(\*\s+\w+\s+\w+', content)
            )

            # Max nesting depth
            depth = max_depth = 0
            for c in content:
                if c == '(':
                    depth += 1
                    if depth > max_depth:
                        max_depth = depth
                elif c == ')':
                    depth -= 1
            totals["smt2_max_depth"] = max(totals["smt2_max_depth"], max_depth)

        # Derived features
        total_ops = max(totals["smt2_assert_count"], 1)
        totals["smt2_available"] = True
        totals["smt2_bv_density"] = totals["smt2_bv_op_count"] / total_ops
        totals["smt2_quantifier_density"] = (
            (totals["smt2_forall_count"] + totals["smt2_exists_count"]) / total_ops
        )
        totals["smt2_array_density"] = totals["smt2_array_op_count"] / total_ops

        return totals

    # ----------------------------------------------------------------
    # Utility
    # ----------------------------------------------------------------

    @staticmethod
    def _read_file(path: str) -> str:
        try:
            with open(path, encoding='utf-8') as f:
                return f.read()
        except Exception:
            return ""

    @staticmethod
    def _extract_method_source(full_source: str, method_name: str) -> str:
        """
        Extract source of a specific method/function/lemma from Dafny source.

        Uses brace-matching to find the complete body.
        Falls back to a window of lines around the declaration if brace matching fails.
        """
        # Match method/function/lemma/predicate/iterator declaration.
        # Support attributes both before the keyword and between keyword and name, e.g.:
        #   {:axiom} lemma Foo(...)
        #   lemma {:vcs_split_on_every_assert} Foo(...)
        #
        # Note: Dafny identifiers may include a trailing apostrophe (e.g., Foo'), so avoid \b.
        pattern = (
            rf'(?:^|\n)(?P<indent>[ \t]*)'
            rf'(?:\{{\:[^}}]*\}}\s*)*'
            rf'(?:ghost\s+|static\s+|opaque\s+|twostate\s+|least\s+|greatest\s+)*'
            rf'(?:method|function|lemma|predicate|iterator)\b'
            rf'(?:\s+\{{\:[^}}]*\}})*'
            rf'\s+{re.escape(method_name)}(?![A-Za-z0-9_\'])'
        )
        match = re.search(pattern, full_source, re.MULTILINE)
        if not match:
            # Try case-insensitive
            match = re.search(pattern, full_source, re.MULTILINE | re.IGNORECASE)
        if not match:
            return ""

        start = match.start()
        if full_source[start] == '\n':
            start += 1

        # Find the opening '{' of the body. Avoid attributes '{:...}'.
        indent = match.group("indent") or ""
        search_start = match.end()
        search_end = min(len(full_source), search_start + 20000)
        body_line_re = re.compile(r"\n" + re.escape(indent) + r"[ \t]*\{(?!:)")
        m2 = body_line_re.search(full_source, search_start, search_end)
        if m2:
            open_pos = m2.end() - 1
        else:
            # Fallback: first non-attribute '{' shortly after header.
            open_pos = -1
            in_sl_comment = False
            in_ml_comment = False
            in_str = False
            i = search_start
            while i < search_end:
                c = full_source[i]
                nxt = full_source[i + 1] if i + 1 < search_end else ""
                if in_sl_comment:
                    if c == "\n":
                        in_sl_comment = False
                    i += 1
                    continue
                if in_ml_comment:
                    if c == "*" and nxt == "/":
                        in_ml_comment = False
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
                    in_sl_comment = True
                    i += 2
                    continue
                if c == "/" and nxt == "*":
                    in_ml_comment = True
                    i += 2
                    continue
                if c == '"':
                    in_str = True
                    i += 1
                    continue

                if c == "{":
                    if nxt == ":":
                        end = full_source.find("}", i + 2, search_end)
                        i = (end + 1) if end != -1 else (i + 1)
                        continue
                    open_pos = i
                    break
                i += 1

        if open_pos < 0:
            lines = full_source[start:].split('\n')
            return '\n'.join(lines[:100])

        # Brace-matching from the body open brace to find the end of this declaration.
        depth = 1
        in_sl_comment = False
        in_ml_comment = False
        in_str = False
        i = open_pos + 1
        while i < len(full_source):
            c = full_source[i]
            nxt = full_source[i + 1] if i + 1 < len(full_source) else ""
            if in_sl_comment:
                if c == "\n":
                    in_sl_comment = False
                i += 1
                continue
            if in_ml_comment:
                if c == "*" and nxt == "/":
                    in_ml_comment = False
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
                in_sl_comment = True
                i += 2
                continue
            if c == "/" and nxt == "*":
                in_ml_comment = True
                i += 2
                continue
            if c == '"':
                in_str = True
                i += 1
                continue

            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return full_source[start:i + 1]
            i += 1

        # Fallback: return 100 lines from declaration
        lines = full_source[start:].split('\n')
        return '\n'.join(lines[:100])
