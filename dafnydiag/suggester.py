"""
Phase 4: Annotation Suggestion Generation.

Hybrid approach: rule templates + optional LLM enhancement.
LLM is called only for categories requiring semantic understanding (cat1, cat4).
For cats 2, 3, 5: rule templates are usually sufficient.

Dafny 4.x compatible: suggested annotations use Dafny 4.x syntax.
"""

import re
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

from .diagnoser import Diagnosis


@dataclass
class AnnotationSuggestion:
    suggestion_type: str       # "add_method_attribute" | "add_invariant" | "add_trigger" | "add_assert" | "add_lemma" | "rewrite"
    location_hint: str         # human-readable where to insert
    code: str                  # Dafny code to insert
    explanation: str           # why this helps
    confidence: str            # "high" | "medium" | "low"
    source: str = "rule"       # "rule" | "llm" | "template"


@dataclass
class SuggestionResult:
    category: str
    diagnosis: Diagnosis
    suggestions: List[AnnotationSuggestion] = field(default_factory=list)
    general_advice: str = ""
    llm_used: bool = False


class AnnotationSuggester:
    """
    Generates Dafny annotation suggestions based on diagnosis.

    LLM is optional: if llm_client is None, falls back to rule templates.
    LLM interface: any object with a .complete(prompt: str) -> str method.
    Supports OpenAI, Anthropic, or local model via adapter.
    """

    def __init__(
        self,
        llm_client=None,
        model_name: str = "claude-sonnet-4-6",
        safe_timeout_structuring: bool = False,
    ):
        self.llm = llm_client
        self.model_name = model_name
        self.safe_timeout_structuring = safe_timeout_structuring

    def suggest(
        self,
        diagnosis: Diagnosis,
        features: Dict[str, Any],
    ) -> SuggestionResult:
        """
        Generate suggestions for the top diagnosis.

        Returns SuggestionResult with list of concrete annotations.
        """
        category = diagnosis.category
        method_src = features.get("_method_source", "")

        dispatch = {
            "missing_loop_invariant": self._suggest_cat1_loop_invariant,
            "missing_trigger": self._suggest_cat2_trigger,
            "complex_bitvector": self._suggest_cat3_bitvector,
            "missing_lemma": self._suggest_cat4_lemma,
            "nonlinear_arithmetic": self._suggest_cat5_nonlinear,
        }

        handler = dispatch.get(category, self._suggest_unknown)
        result = handler(diagnosis, features, method_src)

        # Semantics-preserving timeout repairs: add verification-only attributes
        # (more structure/budget) before attempting more invasive edits.
        if self.safe_timeout_structuring:
            safe = self._safe_timeout_structuring(method_src)
            if safe:
                result.suggestions = safe + result.suggestions

        return result

    @staticmethod
    def _safe_timeout_structuring(method_src: str) -> List[AnnotationSuggestion]:
        """
        Suggest semantics-preserving verification attributes that often resolve timeouts:
          - {:vcs_split_on_every_assert}
          - {:timeLimitMultiplier k} where k escalates (2/4/8)
          - {:rlimit N} (optional, last resort)
        """
        src = method_src or ""

        has_vcs_split = bool(re.search(r'\{\:\s*vcs_split_on_every_assert\s*\}', src))

        existing_tlm = 1
        m_tlm = re.search(r'\{\:\s*timeLimitMultiplier\s+(\d+)\s*\}', src)
        if m_tlm:
            try:
                existing_tlm = int(m_tlm.group(1))
            except ValueError:
                existing_tlm = 1

        existing_rlimit = None
        m_rl = re.search(r'\{\:\s*rlimit\s+(\d+)\s*\}', src)
        if m_rl:
            try:
                existing_rlimit = int(m_rl.group(1))
            except ValueError:
                existing_rlimit = None

        targets = [v for v in (2, 4, 8) if v > existing_tlm]

        suggestions: List[AnnotationSuggestion] = []

        # Round 1: add vcs split + the smallest timeLimitMultiplier bump (if any).
        if targets:
            first = targets[0]
            parts = []
            if not has_vcs_split:
                parts.append("{:vcs_split_on_every_assert}")
            parts.append(f"{{:timeLimitMultiplier {first}}}")
            suggestions.append(AnnotationSuggestion(
                suggestion_type="add_method_attribute",
                location_hint="On the target method/lemma declaration (after keyword, before name)",
                code=" ".join(parts),
                explanation=(
                    "Split verification conditions at each assert and increase the per-batch time limit "
                    f"via `{{:timeLimitMultiplier {first}}}`. This often turns a global timeout into "
                    "several smaller, easier proof obligations."
                ),
                confidence="high",
                source="rule",
            ))

            for v in targets[1:]:
                suggestions.append(AnnotationSuggestion(
                    suggestion_type="add_method_attribute",
                    location_hint="On the target method/lemma declaration",
                    code=f"{{:timeLimitMultiplier {v}}}",
                    explanation=f"Escalate the verification budget for this symbol to k={v}.",
                    confidence="high",
                    source="rule",
                ))
        elif not has_vcs_split:
            suggestions.append(AnnotationSuggestion(
                suggestion_type="add_method_attribute",
                location_hint="On the target method/lemma declaration",
                code="{:vcs_split_on_every_assert}",
                explanation=(
                    "Split verification conditions at each assert. This is a source-level way to give "
                    "the prover more structure without changing program semantics."
                ),
                confidence="high",
                source="rule",
            ))

        # Optional: rlimit bump (last). Use a conservative floor and never decrease.
        rlimit_targets = [5_000_000, 20_000_000]
        for r in rlimit_targets:
            if existing_rlimit is not None and r <= existing_rlimit:
                continue
            suggestions.append(AnnotationSuggestion(
                suggestion_type="add_method_attribute",
                location_hint="On the target method/lemma declaration",
                code=f"{{:rlimit {r}}}",
                explanation=(
                    "Increase Z3's resource limit for this symbol. This is a deterministic alternative "
                    "to wall-clock time and can help on quantifier-heavy obligations."
                ),
                confidence="medium",
                source="rule",
            ))

        return suggestions

    # ----------------------------------------------------------------
    # Category 1: Missing Loop Invariant
    # ----------------------------------------------------------------

    def _suggest_cat1_loop_invariant(
        self, diag: Diagnosis, f: Dict[str, Any], src: str
    ) -> SuggestionResult:
        suggestions = []
        llm_used = False

        if self.llm:
            llm_suggestions = self._llm_loop_invariant(src, diag, f)
            if llm_suggestions:
                suggestions.extend(llm_suggestions)
                llm_used = True

        # Always add rule-based templates as fallback / complement
        suggestions.extend(self._rule_loop_invariant(src, f))

        return SuggestionResult(
            category="missing_loop_invariant",
            diagnosis=diag,
            suggestions=suggestions,
            general_advice=(
                "For loop invariants, ensure: "
                "(1) Loop variable bounds: `invariant 0 <= i <= n` "
                "(2) Frame condition: `invariant forall j :: 0 <= j < i ==> unchanged_condition` "
                "(3) Progress condition: what has been accomplished so far "
                "(4) Data structure invariants: lengths, sortedness, etc."
            ),
            llm_used=llm_used,
        )

    @staticmethod
    def _extract_loop_var(src: str) -> str:
        """Extract the loop variable name from the first while/for loop."""
        m = re.search(r'\bwhile\s+(\w+)\s*[<>!=]', src)
        if m:
            return m.group(1)
        m = re.search(r'\bfor\s+(\w+)\s*', src)
        if m:
            return m.group(1)
        return ""

    @staticmethod
    def _extract_loop_upper(src: str, loop_var: str) -> str:
        """Extract the upper bound of the loop variable."""
        if not loop_var:
            return "n"
        m = re.search(rf'\bwhile\s+{re.escape(loop_var)}\s*<\s*([^\s{{]+)', src)
        if m:
            return m.group(1).rstrip(';').rstrip(')')
        return "n"

    @staticmethod
    def _extract_array_name(src: str) -> str:
        """Extract the first array/sequence variable name used."""
        m = re.search(r'\b(\w+)\s*\[\s*\w+\s*\]\s*:=', src)
        if m:
            return m.group(1)
        m = re.search(r'\b(\w+)\s*\.\s*Length\b', src)
        if m:
            return m.group(1)
        return "a"

    def _rule_loop_invariant(self, src: str, f: Dict[str, Any]) -> List[AnnotationSuggestion]:
        suggestions = []

        # Extract loop variable name from while loop
        loop_var = self._extract_loop_var(src)
        upper = self._extract_loop_upper(src, loop_var)

        if loop_var:
            suggestions.append(AnnotationSuggestion(
                suggestion_type="add_invariant",
                location_hint=f"Inside while/for loop (after 'while {loop_var} < ...')",
                code=f"invariant 0 <= {loop_var} <= {upper}",
                explanation="Bound the loop variable to help Z3 establish array index safety and termination.",
                confidence="high",
                source="rule",
            ))

        # Frame invariant for arrays
        if f.get("dafny_uses_array") or f.get("dafny_uses_seq"):
            arr_name = self._extract_array_name(src)
            if loop_var and arr_name:
                suggestions.append(AnnotationSuggestion(
                    suggestion_type="add_invariant",
                    location_hint="Inside loop that modifies array/sequence",
                    code=(
                        f"invariant forall j :: 0 <= j < {loop_var} ==>\n"
                        f"  {arr_name}[j] == old({arr_name}[j])  // frame: unmodified prefix"
                    ),
                    explanation="Frame invariant: elements not yet visited remain unchanged. Required for modifies-clause correctness.",
                    confidence="high",
                    source="rule",
                ))

        # Accumulator invariant
        if re.search(r'\b(sum|total|count|acc|result)\s*:=', src, re.IGNORECASE):
            acc_var = re.search(r'\b(sum|total|count|acc|result)\b', src, re.IGNORECASE)
            if acc_var:
                suggestions.append(AnnotationSuggestion(
                    # Progress invariants are semantic; emitting a placeholder invariant often
                    # breaks compilation. Provide a comment-only hint instead.
                    suggestion_type="rewrite",
                    location_hint="Loop with accumulator variable",
                    code=(
                        f"Possible progress invariant for accumulator `{acc_var.group()}`:\n"
                        f"invariant {acc_var.group()} == <characterize processed elements so far>"
                    ),
                    explanation=(
                        "Progress invariants are highly semantic; this is a safe hint for the user "
                        "rather than an auto-applied invariant that could fail to compile."
                    ),
                    confidence="medium",
                    source="rule",
                ))

        if not suggestions:
            suggestions.append(AnnotationSuggestion(
                # Avoid auto-inserting placeholder identifiers (loop_var/upper_bound) that
                # are not guaranteed to exist in the method.
                suggestion_type="rewrite",
                location_hint="Each while/for loop",
                code=(
                    "Add loop invariants near the loop header, for example:\n"
                    "invariant 0 <= i <= n\n"
                    "invariant <frame property>\n"
                    "invariant <progress property>"
                ),
                explanation=(
                    "Add loop invariants: (1) index bounds, (2) frame conditions, (3) progress properties."
                ),
                confidence="medium",
                source="rule",
            ))

        return suggestions

    def _llm_loop_invariant(
        self, src: str, diag: Diagnosis, f: Dict[str, Any]
    ) -> List[AnnotationSuggestion]:
        prompt = f"""You are a Dafny 4.x formal verification expert. The following method fails to verify due to missing loop invariants.

## Diagnosis
- Category: Missing/Weak Loop Invariant
- Evidence: {diag.evidence}
- Loop count: {f.get('dafny_loop_count', 0)}
- Current invariant count: {f.get('dafny_invariant_count', 0)}
- Uses array/seq: {f.get('dafny_uses_array') or f.get('dafny_uses_seq')}

## Method Source
```dafny
{src}
```

## Task
Generate precise Dafny 4.x loop invariants that will help Z3 verify this method.

## Required invariant types to consider:
1. **Range**: `invariant 0 <= i <= n`
2. **Frame**: `invariant forall j :: 0 <= j < i ==> a[j] == old(a[j])`
3. **Progress**: `invariant s == sum of a[0..i]`
4. **Structural**: data structure properties (length, sortedness, etc.)

## Output (JSON only, no other text):
```json
[
  {{
    "invariant": "invariant ...",
    "location": "which loop (by line or description)",
    "explanation": "why this invariant is needed",
    "type": "range|frame|progress|structural"
  }}
]
```"""
        return self._call_llm_for_annotations(prompt, "add_invariant")

    # ----------------------------------------------------------------
    # Category 2: Missing Quantifier Trigger
    # ----------------------------------------------------------------

    def _suggest_cat2_trigger(
        self, diag: Diagnosis, f: Dict[str, Any], src: str
    ) -> SuggestionResult:
        suggestions = self._rule_triggers(src, f)
        # Also suggest decomposing complex assertions (helps when triggers alone aren't enough)
        suggestions.extend(self._rule_assert_decompose(src))

        return SuggestionResult(
            category="missing_trigger",
            diagnosis=diag,
            suggestions=suggestions,
            general_advice=(
                "Dafny 4.x trigger syntax: `forall x :: {:trigger f(x)} P(x) ==> Q(x)`. "
                "Good triggers: (1) contain the bound variable, "
                "(2) appear in the quantifier body, "
                "(3) are specific enough to avoid matching loops. "
                "Prefer function applications over bare variables."
            ),
        )

    def _rule_triggers(self, src: str, f: Dict[str, Any]) -> List[AnnotationSuggestion]:
        suggestions = []

        # Match: forall/exists <vars> [| guard] :: <body>
        # Handles: forall i ::  /  forall i | 0 <= i < n ::
        quant_re = re.compile(
            r'\b(forall|exists)\s+'          # keyword
            r'([\w,\s:]+?)'                  # bound vars (non-greedy)
            r'(?:\s*\|[^:{]+?)?'            # optional guard | ... | (non-captured)
            r'\s*::\s*'                      # :: separator
            r'(.{1,250})',                   # body (we analyze this)
            re.DOTALL
        )
        for match in quant_re.finditer(src):
            quant_type = match.group(1)
            vars_part = match.group(2).strip()
            body_fragment = match.group(3)[:150].strip()

            trigger = self._pick_trigger_from_body(vars_part, body_fragment)
            if trigger is None:
                # Cannot find a meaningful trigger — skip rather than emit a placeholder
                continue

            suggestions.append(AnnotationSuggestion(
                suggestion_type="add_trigger",
                location_hint=f"`{quant_type} {vars_part} :: ...` expression",
                code=f"{trigger}",          # just the trigger expr — validator does the injection
                explanation=(
                    f"Add {{:trigger {trigger}}} to guide Z3's E-matching. "
                    f"Trigger `{trigger}` contains the bound variable and appears in the body, "
                    f"so Z3 instantiates the {quant_type} exactly when this term is encountered."
                ),
                confidence="high",
                source="rule",
            ))

        if not suggestions:
            # No quantifiers found / no good triggers: fallback advice only
            suggestions.append(AnnotationSuggestion(
                suggestion_type="add_trigger",
                location_hint="All forall/exists expressions",
                code="",    # empty — validator will attempt body analysis at injection time
                explanation=(
                    "Add {:trigger expr} to each quantifier. "
                    "Choose a trigger that (1) contains the bound variable, "
                    "(2) appears in the quantifier body, "
                    "(3) is a function/predicate application, not a bare variable."
                ),
                confidence="medium",
                source="rule",
            ))

        return suggestions

    @staticmethod
    def _pick_trigger_from_body(vars_part: str, body: str) -> Optional[str]:
        """
        Pick the best trigger expression from the quantifier body.

        Priority (highest first):
          1. Function/predicate call f(..., var, ...) containing any bound var
          2. Subscript expression s[var]
          3. None — bare variable is NEVER a useful trigger (would match everywhere)
        """
        # Extract bound variable names, strip type annotations
        vars_clean = re.sub(r':\s*[\w.\[\]]+', '', vars_part)
        bound_vars = [v.strip() for v in re.split(r'[,\s]+', vars_clean)
                      if v.strip() and re.match(r'^\w+$', v.strip())]
        if not bound_vars:
            return None

        # 1. Function/predicate call containing any bound var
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

        return None  # No good trigger found

    # ----------------------------------------------------------------
    # Category 3: Complex Bitvector
    # ----------------------------------------------------------------

    def _suggest_cat3_bitvector(
        self, diag: Diagnosis, f: Dict[str, Any], src: str
    ) -> SuggestionResult:
        suggestions = []
        llm_used = False

        if self.llm:
            llm_suggestions = self._llm_bitvector(src, diag, f)
            if llm_suggestions:
                suggestions.extend(llm_suggestions)
                llm_used = True

        # Safe, generally applicable strategy: source-level isolate-assertions.
        suggestions.extend(self._rule_assert_decompose(src))
        suggestions.extend(self._rule_bitvector(src, f))

        return SuggestionResult(
            category="complex_bitvector",
            diagnosis=diag,
            suggestions=suggestions,
            general_advice=(
                "For complex bit-vector verification: "
                "(1) Use `assert` to fix intermediate computation results step-by-step. "
                "(2) Use `calc` blocks to show bit-level derivations. "
                "(3) Wrap complex BV operations in helper functions with full specs. "
                "(4) Use `{:bitwise}` attribute on lemmas when applicable."
            ),
            llm_used=llm_used,
        )

    def _rule_bitvector(self, src: str, f: Dict[str, Any]) -> List[AnnotationSuggestion]:
        suggestions = [
            AnnotationSuggestion(
                # BV templates with invented variable names often fail to compile on real code.
                # Keep them as comment-only guidance unless an LLM generated concrete asserts.
                suggestion_type="rewrite",
                location_hint="Before/around complex bitwise expression",
                code=(
                    "// Step 1: assert intermediate BV result\n"
                    "assert mask_result == (x & mask);\n"
                    "// Step 2: assert shift result\n"
                    "assert shifted == (mask_result >> shift_amount);\n"
                    "// Step 3: now verify the final result\n"
                    "assert final == shifted | carry;"
                ),
                explanation="Break complex BV chains into small assert steps. Z3 handles each step independently, reducing proof complexity.",
                confidence="high",
                source="rule",
            ),
            AnnotationSuggestion(
                # New lemma templates risk name clashes or missing context; provide as guidance.
                suggestion_type="rewrite",
                location_hint="Before the method",
                code=(
                    "lemma BvDecompose(x: bv32, mask: bv32)\n"
                    "  ensures (x & mask) | (x & !mask) == x\n"
                    "{\n"
                    "  // Dafny can usually prove BV tautologies directly\n"
                    "}"
                ),
                explanation="Extract BV identities into separate lemmas with clean pre/post conditions.",
                confidence="medium",
                source="rule",
            ),
        ]
        return suggestions

    def _llm_bitvector(
        self, src: str, diag: Diagnosis, f: Dict[str, Any]
    ) -> List[AnnotationSuggestion]:
        prompt = f"""You are a Dafny 4.x verification expert. The following method has complex bit-vector operations causing Z3 timeouts.

## Diagnosis
- BV op density: {f.get('smt2_bv_density', 0):.2f}
- SMT2 nesting depth: {f.get('smt2_max_depth', 0)}
- Evidence: {diag.evidence}

## Method Source
```dafny
{src}
```

## Task
Suggest intermediate `assert` statements to decompose complex BV computations.
Each assert should be a small, independently verifiable step.

## Output (JSON only):
```json
[
  {{
    "assert": "assert <bv_expression>;",
    "location": "after line N or before <expression>",
    "explanation": "why this intermediate step helps Z3"
  }}
]
```"""
        return self._call_llm_for_annotations(prompt, "add_assert")

    # ----------------------------------------------------------------
    # Category 4: Missing Auxiliary Lemma
    # ----------------------------------------------------------------

    def _suggest_cat4_lemma(
        self, diag: Diagnosis, f: Dict[str, Any], src: str
    ) -> SuggestionResult:
        suggestions = []
        llm_used = False

        if self.llm:
            llm_suggestions = self._llm_lemma(src, diag, f)
            if llm_suggestions:
                suggestions.extend(llm_suggestions)
                llm_used = True

        # assert decompose first: it directly mimics --isolate-assertions at source level
        suggestions.extend(self._rule_assert_decompose(src))
        suggestions.extend(self._rule_lemma(src, f))

        return SuggestionResult(
            category="missing_lemma",
            diagnosis=diag,
            suggestions=suggestions,
            general_advice=(
                "When ensures verification times out but requires/invariants are OK: "
                "(1) Identify which ensures clause is the bottleneck (use --isolate-assertions). "
                "(2) Extract the hard property as a separate lemma with requires/ensures. "
                "(3) For recursive functions, add an inductive lemma. "
                "(4) Call the lemma explicitly in the method body."
            ),
            llm_used=llm_used,
        )

    def _rule_assert_decompose(self, src: str) -> List[AnnotationSuggestion]:
        """
        Source-level equivalent of --isolate-assertions.

        Strategy A: find ensures clauses and emit 'assert ensures_expr;' to be
          inserted at the end of the method body so Dafny checks each one separately.
        Strategy B: marker for the validator to split existing 'assert A && B;'
          conjunctions into individual asserts.
        """
        suggestions = []

        # Strategy A: ensures → assert at end of body
        # Regex: 'ensures <expr>' terminated by next clause keyword or '{'
        ensures_re = re.compile(
            r'\bensures\s+'
            r'((?:(?!\bensures\b|\brequires\b|\bmodifies\b|\bdecreases\b|\breads\b|\{).)+)',
            re.DOTALL,
        )
        clauses = [m.group(1).strip().rstrip(';') for m in ensures_re.finditer(src)
                   if len(m.group(1).strip()) > 4]
        if clauses:
            # Keep the full expression but normalize whitespace so the validator can
            # safely re-insert it as a single-line `assert ...;` statement.
            normalized = [re.sub(r'\s+', ' ', c).strip() for c in clauses[:4]]
            assert_lines = '\n'.join(f'assert {c};' for c in normalized)
            suggestions.append(AnnotationSuggestion(
                suggestion_type="add_assert_decompose",
                location_hint="End of method body (before implicit return)",
                code=assert_lines,
                explanation=(
                    "Insert explicit `assert` for each ensures clause at the end of the method body. "
                    "Dafny verifies each independently (source-level --isolate-assertions), "
                    "reducing the quantifier scope Z3 must handle per check."
                ),
                confidence="high",
                source="rule",
            ))

        # Strategy B: split complex conjunctions in existing asserts
        suggestions.append(AnnotationSuggestion(
            suggestion_type="add_assert_decompose",
            location_hint="Complex assert A && B && C statements in body",
            code="__split_conjunctions__",   # sentinel for validator
            explanation=(
                "Split each `assert A && B && C;` into separate `assert A; assert B; assert C;` "
                "so Z3 proves each conjunct with a focused, independent proof obligation."
            ),
            confidence="medium",
            source="rule",
        ))

        return suggestions

    def _rule_lemma(self, src: str, f: Dict[str, Any]) -> List[AnnotationSuggestion]:
        """
        Scan existing lemma definitions in the file and generate concrete call lines.

        Strategy:
          1. Parse all `lemma Name(params)` declarations from the full file source
             (stored in features as '_full_source').
          2. For each lemma, extract parameter names (stripped of types).
          3. Try to match parameters to variables visible in the target method.
          4. Emit an `add_lemma_call` suggestion with an actual callable statement.

        This avoids the skeleton-lemma problem (inserting a new lemma definition with
        placeholder comments that fail to compile).
        """
        full_source = f.get("_full_source", src)

        # Extract candidate lemmas from file
        lemma_calls = self._scan_existing_lemma_calls(full_source, src)

        suggestions = []
        for call_line, lemma_name, explanation in lemma_calls[:4]:
            suggestions.append(AnnotationSuggestion(
                suggestion_type="add_lemma_call",
                location_hint="Start of method body",
                code=call_line,
                explanation=explanation,
                confidence="medium",
                source="rule",
            ))

        # Fallback: if no existing lemmas found, suggest a generic calc block
        if not suggestions:
            suggestions.append(AnnotationSuggestion(
                suggestion_type="rewrite",
                location_hint="Start of method body",
                code="// No existing lemma found; consider adding a calc {} or assert step here",
                explanation="No lemma candidates found in file. A calc block or intermediate assert may help Z3.",
                confidence="low",
                source="rule",
            ))

        return suggestions

    @staticmethod
    def _scan_existing_lemma_calls(full_source: str, method_src: str) -> List[tuple]:
        """
        Parse lemma declarations from full_source, extract parameter names,
        try to match against variables visible in method_src, and return
        (call_line, lemma_name, explanation) triples.
        """
        # Match: lemma/ghost lemma + name + parenthesised params (possibly multiline)
        lemma_decl_re = re.compile(
            r'(?:ghost\s+)?lemma\s+(\w+)\s*(<[^>]*>)?\s*\(([^)]*)\)',
            re.MULTILINE,
        )

        # Collect variables visible in the target method (rough: all identifiers after
        # 'var', parameter names, and the method's own parameter list)
        var_re = re.compile(r'\bvar\s+(\w+)\b')
        param_re = re.compile(
            r'(?:method|lemma|function|predicate)\s+\w+\s*(?:<[^>]*>)?\s*\(([^)]*)\)',
            re.DOTALL,
        )
        visible_vars: List[str] = []
        for m in var_re.finditer(method_src):
            visible_vars.append(m.group(1))
        pm = param_re.search(method_src)
        if pm:
            for part in pm.group(1).split(','):
                part = part.strip()
                name = part.split(':')[0].strip().lstrip('ghost').strip()
                if name and re.match(r'^\w+$', name):
                    visible_vars.append(name)

        results = []
        seen_names: set = set()
        for m in lemma_decl_re.finditer(full_source):
            name = m.group(1)
            raw_params = m.group(3).strip()

            if name in seen_names:
                continue
            seen_names.add(name)

            # Skip if this looks like a constructor or internal name
            if name.startswith('_') or name[0].islower() and len(name) < 3:
                continue

            if not raw_params:
                # Zero-param lemma: trivially callable
                call = f"{name}();"
                results.append((call, name,
                                 f"Call zero-argument lemma `{name}` to expose its postcondition to Z3."))
                continue

            # Parse individual params: "x: T, y: U, z: seq<int>" etc.
            param_names = []
            for part in raw_params.split(','):
                part = part.strip()
                if not part:
                    continue
                pname = part.split(':')[0].strip().lstrip('ghost').lstrip('linear').strip()
                if pname and re.match(r'^\w+$', pname):
                    param_names.append(pname)

            if not param_names:
                continue

            # Try to map lemma param names to visible method variables
            args = []
            for pname in param_names:
                if pname in visible_vars:
                    args.append(pname)         # exact name match
                else:
                    args = None                # avoid inserting an uncompilable call
                    break

            if args is None:
                continue

            call = f"{name}({', '.join(args)});"
            explanation = (
                f"Call existing lemma `{name}` — its postcondition may supply the "
                f"missing proof fact Z3 needs to discharge the ensures clause."
            )
            results.append((call, name, explanation))

        return results

    def _llm_lemma(
        self, src: str, diag: Diagnosis, f: Dict[str, Any]
    ) -> List[AnnotationSuggestion]:
        prompt = f"""You are a Dafny 4.x verification expert. The following method needs an auxiliary lemma to verify its postconditions.

## Diagnosis
- Evidence: {diag.evidence}
- Is recursive: {f.get('dafny_is_recursive')}
- Ensures count: {f.get('dafny_ensures_count')}

## Method Source
```dafny
{src}
```

## Task
1. Identify which ensures clause requires an inductive or non-trivial proof.
2. Write the skeleton of an auxiliary lemma with:
   - Correct Dafny 4.x lemma syntax
   - Precise requires/ensures
   - Brief indication of the proof strategy (induction, case split, etc.)

## Output (JSON only):
```json
[
  {{
    "lemma_code": "lemma Name(...) ...\\n{{\\n  // proof hint\\n}}",
    "call_site": "where to call this lemma in the method body",
    "explanation": "why this lemma bridges the verification gap"
  }}
]
```"""
        return self._call_llm_for_annotations(prompt, "add_lemma")

    # ----------------------------------------------------------------
    # Category 5: Nonlinear Arithmetic
    # ----------------------------------------------------------------

    def _suggest_cat5_nonlinear(
        self, diag: Diagnosis, f: Dict[str, Any], src: str
    ) -> SuggestionResult:
        suggestions = [
            AnnotationSuggestion(
                suggestion_type="rewrite",
                location_hint="Multiplication/division/modulo expressions",
                code=(
                    "// Option 1: Replace n*2 with n+n or n<<1 (if power of 2)\n"
                    "assert n * 2 == n + n;  // or: var shifted := n << 1;\n\n"
                    "// Option 2: Use {:axiom} for facts Z3 cannot prove\n"
                    "lemma MulComm(a: int, b: int)\n"
                    "  ensures a * b == b * a\n"
                    "{ assume {:axiom} true; }  // mark as axiom, verify externally\n\n"
                    "// Option 3: Bounded quantification over small domains\n"
                    "// instead of: ensures n * k == result\n"
                    "// use: assume result == n * k;  // and verify by testing"
                ),
                explanation="Nonlinear integer arithmetic (NIA) is undecidable in general. Strategies: rewrite to linear, use {:axiom} lemmas, or add calc blocks.",
                confidence="medium",
                source="rule",
            ),
            AnnotationSuggestion(
                # calc templates require concrete variable names and steps; provide as guidance.
                suggestion_type="rewrite",
                location_hint="Before nonlinear expression",
                code=(
                    "// Use calc to guide Z3 through nonlinear steps\n"
                    "calc {\n"
                    "  a * (b + c);\n"
                    "  == { /* distributivity */ }\n"
                    "  a * b + a * c;\n"
                    "}"
                ),
                explanation="calc blocks provide step-by-step proof hints for nonlinear arithmetic that Z3 struggles with globally.",
                confidence="medium",
                source="rule",
            ),
        ]

        return SuggestionResult(
            category="nonlinear_arithmetic",
            diagnosis=diag,
            suggestions=suggestions,
            general_advice=(
                "Nonlinear arithmetic (NIA) is a known hard problem for SMT solvers. "
                "Best strategies: (1) Rewrite to linear if possible. "
                "(2) Use calc blocks for step-by-step guidance. "
                "(3) Isolate NIA facts in {:verify false} lemmas and verify externally. "
                "(4) Consider using `{:resource-limit}` attribute on specific methods."
            ),
        )

    def _suggest_unknown(
        self, diag: Diagnosis, f: Dict[str, Any], src: str
    ) -> SuggestionResult:
        return SuggestionResult(
            category="unknown",
            diagnosis=diag,
            suggestions=[
                AnnotationSuggestion(
                    suggestion_type="rewrite",
                    location_hint="Entire method",
                    code="// Use --isolate-assertions to identify which specific assertion times out",
                    explanation="Run `dafny verify --isolate-assertions` to pinpoint the expensive assertion, then analyze it manually.",
                    confidence="low",
                    source="rule",
                )
            ],
            general_advice="No dominant pattern detected. Try --isolate-assertions to narrow down the issue.",
        )

    # ----------------------------------------------------------------
    # LLM helpers
    # ----------------------------------------------------------------

    def _call_llm_for_annotations(
        self, prompt: str, expected_type: str
    ) -> List[AnnotationSuggestion]:
        """Call LLM and parse structured annotation suggestions."""
        if not self.llm:
            return []
        try:
            response = self.llm.complete(prompt)
            return self._parse_llm_response(response, expected_type)
        except Exception as e:
            return []

    def _parse_llm_response(
        self, response: str, expected_type: str
    ) -> List[AnnotationSuggestion]:
        """Extract JSON list from LLM response and convert to AnnotationSuggestion objects."""
        try:
            json_match = re.search(r'\[[\s\S]*\]', response)
            if not json_match:
                raise ValueError("No JSON array found")
            items = json.loads(json_match.group())
        except (json.JSONDecodeError, ValueError):
            # Return raw response as a single suggestion
            return [AnnotationSuggestion(
                suggestion_type=expected_type,
                location_hint="See LLM suggestion",
                code=response[:500],
                explanation="LLM suggestion (could not parse as structured JSON)",
                confidence="medium",
                source="llm",
            )]

        suggestions = []
        for item in items:
            # Normalize different LLM response formats
            code = (item.get("invariant") or item.get("assert") or
                    item.get("lemma_code") or item.get("code") or "")
            suggestions.append(AnnotationSuggestion(
                suggestion_type=expected_type,
                location_hint=item.get("location", item.get("call_site", "")),
                code=code,
                explanation=item.get("explanation", ""),
                confidence="medium",
                source="llm",
            ))

        return suggestions


# ----------------------------------------------------------------
# LLM client adapters
# ----------------------------------------------------------------

class AnthropicLLMClient:
    """Adapter for Anthropic API (Claude models)."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-6"):
        try:
            import anthropic
            self.client = anthropic.Anthropic(
                api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
            )
            self.model = model
        except ImportError:
            raise ImportError("pip install anthropic")

    def complete(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text


class OpenAILLMClient:
    """Adapter for OpenAI API."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o"):
        try:
            import openai
            self.client = openai.OpenAI(
                api_key=api_key or os.environ.get("OPENAI_API_KEY")
            )
            self.model = model
        except ImportError:
            raise ImportError("pip install openai")

    def complete(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2000,
        )
        return response.choices[0].message.content


def make_llm_client(provider: str = "anthropic", **kwargs):
    """Factory function for LLM clients."""
    if provider == "anthropic":
        return AnthropicLLMClient(**kwargs)
    elif provider == "openai":
        return OpenAILLMClient(**kwargs)
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'anthropic' or 'openai'.")
