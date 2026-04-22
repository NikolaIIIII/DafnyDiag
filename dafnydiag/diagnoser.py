"""
Phase 3: Timeout Reason Classification.

Rule-based engine classifying verification failures into 5 categories:
  1. missing_loop_invariant   - Missing/weak loop invariants
  2. missing_trigger          - Missing quantifier trigger patterns
  3. complex_bitvector        - Complex bit-vector constraints
  4. missing_lemma            - Missing auxiliary lemma
  5. nonlinear_arithmetic     - Nonlinear / undecidable arithmetic

Returns ranked list of diagnoses with confidence scores and human-readable evidence.

Design rationale: rule engine (not neural) for interpretability + reproducibility.
Can be enhanced with ML (decision tree / XGBoost) once labeled dataset is large enough.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

try:
    from .bpl_slicer import analyze_nia_via_induction as _slice_nia
    _SLICER_AVAILABLE = True
except ImportError:
    _SLICER_AVAILABLE = False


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
    Rule-based classifier for Dafny verification timeout reasons.

    Each rule scores a feature dict and returns a confidence ∈ [0, 1].
    Rules are independently evaluated; multiple categories can fire.
    """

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
        "nl_ensures_mul_bonus": 0.20,  # NL operator (*,/,%) in ensures clauses
        "nl_loop_cond_bonus": 0.35,    # NL in loop condition (e.g., d*d <= n)
        "nl_smt_threshold": 3,
        "nl_smt_bonus": 0.30,
        "nl_smt_logic_bonus": 0.10,    # if smt2 logic contains NIA
        "nl_path_signal_bonus": 0.30,  # file is inside a NonlinearArithmetic directory

        # NIA-via-induction revision (bpl_slicer)
        # Minimum slicer confidence required to revise missing_lemma → nonlinear_arithmetic
        # Lowered from 0.50 → 0.45 per Layer 3 distillation (NIA→missing_lemma error rate 55%)
        "nia_slice_min_confidence": 0.45,
    }

    def diagnose(self, features: Dict[str, Any]) -> List[Diagnosis]:
        """
        Classify features into timeout reason categories.

        Returns sorted list of Diagnosis objects (highest confidence first).
        """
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

        # ------------------------------------------------------------------
        # NIA-via-induction revision pass (Phase 3.5)
        #
        # If the top-ranked diagnosis is missing_lemma, run the Boogie slicer
        # to detect whether the real root cause is nonlinear_arithmetic hidden
        # behind an induction-framework callee (e.g., LemmaDivInductionAuto).
        # If detected with sufficient confidence, revise the top diagnosis and
        # re-sort. This corrects the systematic misclassification identified in
        # the Path B blind-annotation study (dafny-libraries NonlinearArithmetic/).
        # ------------------------------------------------------------------
        if (
            _SLICER_AVAILABLE
            and results
            and results[0].category == "missing_lemma"
        ):
            results = self._revise_with_nia_slice(features, results)

        if not results:
            results.append(Diagnosis(
                category="unknown",
                category_label=CATEGORIES["unknown"],
                confidence=0.0,
                severity="unknown",
                evidence=["No diagnostic signal exceeded threshold; manual analysis recommended."],
            ))

        return results

    # ----------------------------------------------------------------
    # NIA-via-induction revision (Phase 3.5)
    # ----------------------------------------------------------------

    def _revise_with_nia_slice(
        self,
        features: Dict[str, Any],
        results: List["Diagnosis"],
    ) -> List["Diagnosis"]:
        """
        Run the Boogie slicer and, if NIA-via-induction is detected with
        sufficient confidence, revise the top `missing_lemma` diagnosis to
        `nonlinear_arithmetic`.

        The existing `nonlinear_arithmetic` entry (if any) is replaced by the
        revised diagnosis so the list stays duplicate-free.  Evidence from both
        the original rule scorer and the slicer is merged for transparency.
        """
        min_conf = self.THRESHOLDS.get("nia_slice_min_confidence", 0.50)

        method_source = features.get("_method_source", "")
        method_name   = features.get("_method_name", "")
        output_dir    = features.get("_output_dir", "")

        slice_result = _slice_nia(method_source, method_name, output_dir)

        if not slice_result["nia_via_induction"]:
            return results
        if slice_result["confidence"] < min_conf:
            return results

        # Build revised nonlinear_arithmetic diagnosis
        slice_conf   = slice_result["confidence"]
        slice_evid   = slice_result["evidence"]
        layer_used   = slice_result["layer_used"]

        # Merged evidence: slicer findings first, then original missing_lemma signals
        orig_top_evid = results[0].evidence
        merged_evid = (
            slice_evid
            + [f"[original missing_lemma signal] {e}" for e in orig_top_evid]
        )

        revised = Diagnosis(
            category="nonlinear_arithmetic",
            category_label=CATEGORIES["nonlinear_arithmetic"],
            confidence=min(slice_conf, 1.0),
            severity=self._severity("nonlinear_arithmetic", slice_conf),
            evidence=merged_evid,
            sub_signals={
                "nia_via_induction": True,
                "slicer_layer": layer_used,
                "slicer_confidence": slice_conf,
                "original_top": results[0].category,
            },
        )

        # Remove any existing nonlinear_arithmetic entry and the old missing_lemma top
        filtered = [
            d for d in results[1:]
            if d.category != "nonlinear_arithmetic"
        ]
        updated = [revised] + filtered
        updated.sort(key=lambda d: d.confidence, reverse=True)
        return updated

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

        # Path-based NIA prior: files inside NonlinearArithmetic/, DivMod.dfy,
        # ModInternals.dfy, or LittleEndianNat.dfy are NIA by construction even
        # when the method body delegates arithmetic to opaque helper calls and
        # the ensures clause contains no raw operator tokens.
        dfy_path = f.get("_dfy_file", "")
        _NIA_PATH_TOKENS = (
            "NonlinearArithmetic", "DivMod", "ModInternals", "LittleEndianNat",
        )
        nia_path_signal = any(tok in dfy_path for tok in _NIA_PATH_TOKENS)

        if not has_nl and smt_nl == 0 and not nia_path_signal:
            return 0.0, [], {}

        if nia_path_signal:
            score += T["nl_path_signal_bonus"]
            evidence.append(
                f"NIA directory/file path signal: {dfy_path.split('/')[-1]}"
            )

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
