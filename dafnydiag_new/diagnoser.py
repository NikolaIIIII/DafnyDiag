"""
Phase 3: Timeout Reason Classification.

Hybrid engine: rule-based scoring + optional LLM verification.

Categories:
  1. missing_loop_invariant   - Missing/weak loop invariants
  2. missing_trigger          - Missing quantifier trigger patterns
  3. complex_bitvector        - Complex bit-vector constraints
  4. missing_lemma            - Missing auxiliary lemma
  5. nonlinear_arithmetic     - Nonlinear / undecidable arithmetic

In hybrid mode (llm_client provided):
  - Rule engine runs first.
  - If rule result is 'unknown' OR confidence < 0.45, LLM classification
    is invoked as a fallback/override.
  - If rule confidence >= 0.45, LLM is used to confirm; on agreement,
    confidence is boosted; on disagreement, rule result is kept but
    the LLM alternative is recorded in sub_signals for transparency.

Design: rule engine for interpretability; LLM fills the 'unknown' gap.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional


CATEGORIES = {
    "missing_loop_invariant": "Missing/Weak Loop Invariant",
    "missing_trigger": "Missing Quantifier Trigger",
    "complex_bitvector": "Complex Bit-Vector Constraints",
    "missing_lemma": "Missing Auxiliary Lemma",
    "nonlinear_arithmetic": "Nonlinear/Undecidable Arithmetic",
    "unknown": "Unknown",
}


@dataclass
class Diagnosis:
    category: str
    category_label: str
    confidence: float          # 0.0 – 1.0
    severity: str              # "high" | "medium" | "low" | "unknown"
    evidence: List[str] = field(default_factory=list)
    sub_signals: Dict[str, Any] = field(default_factory=dict)


class TimeoutDiagnoser:
    """
    Hybrid classifier for Dafny verification timeout reasons.

    Rule-based scoring is always performed. An optional LLM client can be
    provided to handle cases where the rule engine returns 'unknown' or
    low-confidence results.

    Parameters
    ----------
    llm_client : object with .complete(prompt) -> str, optional
        If provided, activates hybrid mode. The LLM is queried when:
          (a) all rule scores are below min_confidence  → rule returns 'unknown'
          (b) top rule confidence < llm_fallback_threshold
    llm_fallback_threshold : float
        Rule confidence below this triggers LLM lookup (default 0.45).
    """

    def __init__(self, llm_client=None, llm_fallback_threshold: float = 0.45):
        self._llm_client = llm_client
        self._llm_threshold = llm_fallback_threshold

    # Tunable thresholds (centralized for easy ablation)
    THRESHOLDS = {
        "min_confidence": 0.3,

        # Cat 1: loop invariant
        "inv_loop_base": 0.30,         # loop exists → base score
        "inv_no_inv_bonus": 0.40,      # has loop but zero invariants
        "inv_low_inv_bonus": 0.20,     # invariant count < loop count
        "inv_array_mod_bonus": 0.15,   # modifies array in loop
        "inv_smt_array_threshold": 10, # smt2_array_op_count > threshold
        "inv_smt_array_bonus": 0.10,

        # Cat 2: quantifier trigger
        "trig_quant_base": 0.30,
        "trig_no_trigger_bonus": 0.40,
        "trig_partial_trigger_bonus": 0.20,
        "trig_smt_quant_threshold": 5,
        "trig_smt_quant_bonus": 0.10,
        "trig_no_smt_pattern_bonus": 0.10,

        # Cat 3: bitvector
        "bv_has_bitwise_base": 0.20,
        "bv_type_params_bonus": 0.40,  # bv-typed params in signature = very strong signal
        "bv_density_high": 0.5,        # density > 0.5 → strong signal
        "bv_density_high_bonus": 0.35,
        "bv_density_med": 0.3,
        "bv_density_med_bonus": 0.20,
        "bv_depth_threshold": 30,
        "bv_depth_bonus": 0.15,
        "bv_op_threshold": 30,
        "bv_op_bonus": 0.15,

        # Cat 4: missing lemma
        "lemma_ensures_base": 0.25,
        "lemma_no_calls_bonus": 0.20,
        "lemma_no_calc_bonus": 0.10,
        "lemma_recursive_bonus": 0.20,
        "lemma_fn_in_invariant_bonus": 0.20,  # fn call in invariant = recursive spec needs lemma
        "lemma_quant_density_threshold": 0.3,
        "lemma_quant_density_bonus": 0.15,
        "lemma_long_body_threshold": 40,
        "lemma_long_body_bonus": 0.10,

        # Cat 5: nonlinear
        "nl_has_nonlinear_base": 0.40,
        "nl_ensures_mul_bonus": 0.20,  # NL multiplication in ensures clauses
        "nl_loop_cond_bonus": 0.35,    # NL in loop condition (e.g., d*d <= n)
        "nl_smt_threshold": 3,
        "nl_smt_bonus": 0.30,
        "nl_smt_logic_bonus": 0.10,    # if smt2 logic contains NIA
    }

    def diagnose(self, features: Dict[str, Any]) -> List[Diagnosis]:
        """
        Classify features into timeout reason categories.

        In hybrid mode (llm_client provided), invokes the LLM when the
        rule engine is uncertain (unknown or low confidence).

        Returns sorted list of Diagnosis objects (highest confidence first).
        """
        results: List[Diagnosis] = self._rule_diagnose(features)
        top = results[0]

        # Hybrid: call LLM if rule result is weak or unknown
        if self._llm_client is not None:
            need_llm = (
                top.category == "unknown"
                or top.confidence < self._llm_threshold
            )
            if need_llm:
                results = self._llm_override(features, results)

        return results

    def _rule_diagnose(self, features: Dict[str, Any]) -> List[Diagnosis]:
        """Pure rule-based classification (original logic)."""
        results: List[Diagnosis] = []

        rules = [
            ("missing_loop_invariant", self._score_missing_invariant),
            ("missing_trigger", self._score_missing_trigger),
            ("complex_bitvector", self._score_complex_bitvector),
            ("missing_lemma", self._score_missing_lemma),
            ("nonlinear_arithmetic", self._score_nonlinear),
        ]

        for category, scorer in rules:
            confidence, evidence, signals = scorer(features)
            if confidence >= self.THRESHOLDS["min_confidence"]:
                results.append(Diagnosis(
                    category=category,
                    category_label=CATEGORIES[category],
                    confidence=min(confidence, 1.0),
                    severity=self._severity(category, confidence),
                    evidence=evidence,
                    sub_signals=signals,
                ))

        results.sort(key=lambda d: d.confidence, reverse=True)

        if not results:
            results.append(Diagnosis(
                category="unknown",
                category_label=CATEGORIES["unknown"],
                confidence=0.0,
                severity="unknown",
                evidence=["No diagnostic signal exceeded threshold; manual analysis recommended."],
            ))

        return results

    def _llm_override(self, features: Dict[str, Any],
                      rule_results: List[Diagnosis]) -> List[Diagnosis]:
        """
        Query the LLM and merge its result with the rule-based results.

        Strategy:
          - LLM wins if rule top is 'unknown'.
          - If LLM agrees with rule top, boost rule confidence by +0.15.
          - If LLM disagrees, prepend LLM diagnosis but keep rule results
            (they appear lower in the ranked list).
        """
        try:
            from dafnydiag_new.llm_diagnoser import LLMDiagnoser
        except ImportError:
            try:
                # Allow running from DafnyDiag root with sys.path adjustments
                import importlib, sys
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                from llm_diagnoser import LLMDiagnoser
            except ImportError:
                return rule_results

        method_src = features.get("_full_source", features.get("source", ""))
        error_msg = features.get("_error_message", "verification timeout")

        llm_diag = LLMDiagnoser(client=self._llm_client)
        llm_result = llm_diag.classify(method_src, error_msg)

        llm_cat = llm_result.get("category", "unknown")
        llm_conf = float(llm_result.get("confidence", 0.5))
        llm_reason = llm_result.get("reason", "")

        rule_top = rule_results[0]

        if rule_top.category == "unknown":
            # Rule has no opinion → LLM leads
            llm_diagnosis = Diagnosis(
                category=llm_cat,
                category_label=CATEGORIES.get(llm_cat, llm_cat),
                confidence=llm_conf,
                severity=self._severity(llm_cat, llm_conf),
                evidence=[f"[LLM] {llm_reason}"],
                sub_signals={"llm_source": "llm_override", "llm_raw": llm_result},
            )
            return [llm_diagnosis] + [r for r in rule_results if r.category != "unknown"]

        elif rule_top.category == llm_cat:
            # Agreement: boost confidence
            boosted = min(rule_top.confidence + 0.15, 1.0)
            rule_top.confidence = boosted
            rule_top.evidence.append(f"[LLM confirms] {llm_reason}")
            rule_top.sub_signals["llm_source"] = "llm_confirm"
            return rule_results

        else:
            # Disagreement: surface both, LLM as second opinion
            rule_top.sub_signals["llm_alternative"] = llm_cat
            rule_top.sub_signals["llm_confidence"] = llm_conf
            rule_top.sub_signals["llm_reason"] = llm_reason
            rule_top.sub_signals["llm_source"] = "llm_disagree"
            return rule_results

    # ----------------------------------------------------------------
    # Rule implementations
    # ----------------------------------------------------------------

    def _score_missing_invariant(
        self, f: Dict[str, Any]
    ) -> tuple:
        score = 0.0
        evidence = []
        signals = {}
        T = self.THRESHOLDS

        has_loop = f.get("dafny_loop_count", 0) > 0
        if not has_loop:
            return 0.0, [], {}

        score += T["inv_loop_base"]
        evidence.append(f"Method has {f.get('dafny_loop_count')} loop(s)")

        inv_count = f.get("dafny_invariant_count", 0)
        loop_count = f.get("dafny_loop_count", 1)

        if inv_count == 0:
            score += T["inv_no_inv_bonus"]
            evidence.append("No invariant clauses found (strong signal)")
        elif inv_count < loop_count:
            score += T["inv_low_inv_bonus"]
            evidence.append(f"Invariant count ({inv_count}) < loop count ({loop_count})")
        else:
            evidence.append(f"Invariant count: {inv_count}")

        if f.get("dafny_loop_modifies_array"):
            score += T["inv_array_mod_bonus"]
            evidence.append("Loop modifies array/sequence (frame invariant likely missing)")

        # SMT signal: many array ops
        smt_array = f.get("smt2_array_op_count", 0)
        if smt_array > T["inv_smt_array_threshold"]:
            score += T["inv_smt_array_bonus"]
            evidence.append(f"SMT2 array ops: {smt_array} (suggests unconstrained array updates)")

        # Log signal: failed loop invariant assertions
        if f.get("log_loop_inv_assertions", 0) > 0 and f.get("log_is_failed"):
            score += 0.10
            evidence.append("Log shows failed loop invariant assertions")

        signals = {
            "loop_count": loop_count,
            "invariant_count": inv_count,
            "smt2_array_op_count": smt_array,
        }
        return score, evidence, signals

    def _score_missing_trigger(
        self, f: Dict[str, Any]
    ) -> tuple:
        score = 0.0
        evidence = []
        T = self.THRESHOLDS

        quant_count = f.get("dafny_quantifier_count", 0)
        if quant_count == 0:
            return 0.0, [], {}

        # If the dominant issue is nonlinear arithmetic, triggers are usually a symptom.
        nl_score = self._score_nonlinear(f)[0]
        if nl_score >= 0.6 and not f.get("dafny_uses_fn_in_invariant") and not f.get("dafny_is_recursive"):
            return 0.0, [], {}

        # If the dominant issue is a missing loop invariant (strong signal),
        # reduce trigger score so loop-inv diagnosis wins.
        loop_score = self._score_missing_invariant(f)[0]
        if loop_score >= 0.55:
            # Loop invariant is the more likely root cause;
            # forall in ensures is a symptom, not the trigger problem.
            return 0.0, [], {}

        score += T["trig_quant_base"]
        evidence.append(f"Method has {quant_count} quantifier(s)")

        trigger_count = f.get("dafny_trigger_count", 0)
        if trigger_count == 0:
            score += T["trig_no_trigger_bonus"]
            evidence.append("No explicit {{:trigger}} annotations found (Z3 may do blind E-matching)")
        elif trigger_count < quant_count:
            score += T["trig_partial_trigger_bonus"]
            evidence.append(
                f"Partial trigger coverage: {trigger_count} triggers for {quant_count} quantifiers"
            )

        smt_quant = f.get("smt2_forall_count", 0) + f.get("smt2_exists_count", 0)
        if smt_quant > T["trig_smt_quant_threshold"]:
            score += T["trig_smt_quant_bonus"]
            evidence.append(f"SMT2 quantifier count: {smt_quant}")

        if f.get("smt2_available") and f.get("smt2_pattern_count", 0) == 0:
            score += T["trig_no_smt_pattern_bonus"]
            evidence.append("No :pattern annotations in SMT2 (Z3 lacks trigger guidance)")

        signals = {
            "quantifier_count": quant_count,
            "trigger_count": trigger_count,
            "smt2_quantifier_count": smt_quant,
        }
        return score, evidence, signals

    def _score_complex_bitvector(
        self, f: Dict[str, Any]
    ) -> tuple:
        score = 0.0
        evidence = []
        T = self.THRESHOLDS

        if not f.get("dafny_has_bitwise") and not f.get("dafny_has_bv_type_params"):
            # Also check SMT2 BV density as a fallback
            if f.get("smt2_bv_density", 0) < 0.1:
                return 0.0, [], {}

        if f.get("dafny_has_bitwise"):
            score += T["bv_has_bitwise_base"]
            evidence.append("Method uses bitwise operations (<<, >>, &, |, ^, bvN)")

        if f.get("dafny_has_bv_type_params"):
            score += T["bv_type_params_bonus"]
            evidence.append("Method has bv-typed parameters (: bv8/bv16/bv32/bv64) — BV-heavy verification")

        bv_density = f.get("smt2_bv_density", 0)
        if bv_density > T["bv_density_high"]:
            score += T["bv_density_high_bonus"]
            evidence.append(f"High BV op density in SMT2: {bv_density:.2f}")
        elif bv_density > T["bv_density_med"]:
            score += T["bv_density_med_bonus"]
            evidence.append(f"Moderate BV op density in SMT2: {bv_density:.2f}")

        depth = f.get("smt2_max_depth", 0)
        if depth > T["bv_depth_threshold"]:
            score += T["bv_depth_bonus"]
            evidence.append(f"Deep SMT2 nesting: depth {depth}")

        bv_ops = f.get("smt2_bv_op_count", 0)
        if bv_ops > T["bv_op_threshold"]:
            score += T["bv_op_bonus"]
            evidence.append(f"Many SMT2 BV ops: {bv_ops}")

        # Dafny density as fallback
        if f.get("dafny_bv_op_density", 0) > 0.1:
            score += 0.10
            evidence.append(f"High BV op density in source: {f['dafny_bv_op_density']:.2f}")

        signals = {
            "dafny_bv_density": f.get("dafny_bv_op_density", 0),
            "smt2_bv_density": bv_density,
            "smt2_max_depth": depth,
            "smt2_bv_op_count": bv_ops,
        }
        return score, evidence, signals

    def _score_missing_lemma(
        self, f: Dict[str, Any]
    ) -> tuple:
        score = 0.0
        evidence = []
        T = self.THRESHOLDS

        ensures_count = f.get("dafny_ensures_count", 0)
        if ensures_count == 0:
            return 0.0, [], {}

        # Cross-category suppression:
        # - If loop invariants are strongly indicated, prioritize cat1 first.
        # - If nonlinear arithmetic is strongly indicated, prioritize cat5.
        inv_score = self._score_missing_invariant(f)[0]
        if inv_score >= 0.55:
            return 0.0, [], {}
        nl_score = self._score_nonlinear(f)[0]
        if nl_score >= 0.6 and not f.get("dafny_uses_fn_in_invariant") and not f.get("dafny_is_recursive"):
            return 0.0, [], {}

        score += T["lemma_ensures_base"]
        evidence.append(f"Method has {ensures_count} ensures clause(s)")

        if not f.get("dafny_calls_lemma"):
            score += T["lemma_no_calls_bonus"]
            evidence.append("Method does not call any lemma (may need auxiliary lemma)")

        if f.get("dafny_calc_count", 0) == 0:
            score += T["lemma_no_calc_bonus"]
            evidence.append("No calc block (no manual proof guidance)")

        if f.get("dafny_is_recursive"):
            score += T["lemma_recursive_bonus"]
            evidence.append("Recursive function – inductive lemma likely needed")

        if f.get("dafny_uses_fn_in_invariant"):
            score += T["lemma_fn_in_invariant_bonus"]
            evidence.append("Loop invariant references a function call – auxiliary lemma likely needed")

        quant_density = f.get("smt2_quantifier_density", 0)
        # Avoid over-attributing loop-heavy code to "missing_lemma" just because
        # its SMT2 VCs contain many quantifiers.
        if quant_density > T["lemma_quant_density_threshold"] and f.get("dafny_loop_count", 0) == 0:
            score += T["lemma_quant_density_bonus"]
            evidence.append(f"High SMT2 quantifier density ({quant_density:.2f}) – inductive proof likely")

        body_lines = f.get("dafny_body_lines", 0)
        if body_lines > T["lemma_long_body_threshold"]:
            score += T["lemma_long_body_bonus"]
            evidence.append(f"Long method body ({body_lines} lines) – consider splitting into lemmas")

        # If it's already a lemma with no proof body
        if f.get("dafny_is_lemma"):
            score += 0.15
            evidence.append("This is a lemma with no proof body (trivially needs proof)")

        signals = {
            "ensures_count": ensures_count,
            "calls_lemma": f.get("dafny_calls_lemma"),
            "is_recursive": f.get("dafny_is_recursive"),
            "body_lines": body_lines,
        }
        return score, evidence, signals

    def _score_nonlinear(
        self, f: Dict[str, Any]
    ) -> tuple:
        score = 0.0
        evidence = []
        T = self.THRESHOLDS

        has_nl = f.get("dafny_has_nonlinear")
        smt_nl = f.get("smt2_nonlinear_count", 0)

        if not has_nl and smt_nl == 0:
            return 0.0, [], {}

        if has_nl:
            score += T["nl_has_nonlinear_base"]
            ops = []
            if f.get("dafny_has_mul"):
                ops.append("*")
            if f.get("dafny_has_div"):
                ops.append("/")
            if f.get("dafny_has_mod"):
                ops.append("%")
            evidence.append(f"Nonlinear arithmetic ops in source: {', '.join(ops)}")

        if f.get("dafny_nl_in_ensures"):
            score += T["nl_ensures_mul_bonus"]
            evidence.append("Nonlinear multiplication appears in ensures clause (Z3 NIA likely)")

        if f.get("dafny_nl_in_loop_condition"):
            score += T["nl_loop_cond_bonus"]
            evidence.append("Nonlinear arithmetic in loop condition (e.g., d*d <= n) — NIA solver needed")

        if smt_nl > T["nl_smt_threshold"]:
            score += T["nl_smt_bonus"]
            evidence.append(f"SMT2 nonlinear mul count: {smt_nl} (Z3 NIA solver may struggle)")

        signals = {
            "has_mul": f.get("dafny_has_mul"),
            "has_div": f.get("dafny_has_div"),
            "has_mod": f.get("dafny_has_mod"),
            "smt2_nonlinear_count": smt_nl,
        }
        return score, evidence, signals

    @staticmethod
    def _severity(category: str, confidence: float) -> str:
        if confidence >= 0.7:
            return "high"
        if confidence >= 0.4:
            return "medium"
        return "low"
