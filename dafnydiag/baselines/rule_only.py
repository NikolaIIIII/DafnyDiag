"""
Baseline 2: Rule-Template Only (no LLM).

Approach:
  - Full multi-layer feature extraction + rule-based diagnosis (same as DafnyDiag)
  - Annotation suggestion via rule templates ONLY (LLM disabled)
  - Auto-apply + re-verify (same Phase 5 pipeline)

This isolates the contribution of LLM vs. pure rule templates.
Ablation: DafnyDiag_full - LLM = RuleOnlyBaseline.
"""

import os
import json
from dataclasses import asdict
from typing import List, Optional

from ..verifier import DafnyVerifier, FileVerificationResult
from ..extractor import MultiLayerFeatureExtractor
from ..diagnoser import TimeoutDiagnoser
from ..suggester import AnnotationSuggester, SuggestionResult
from ..validator import SuggestionValidator, RepairHistory


class RuleOnlyBaseline:
    """
    Baseline: diagnose with rules, suggest with rule templates only (no LLM).

    Equivalent to DafnyDiag with llm_client=None. Exists as an explicit
    baseline class to make evaluation code cleaner.
    """

    def __init__(
        self,
        dafny_path: str = "dafny",
        timeout_seconds: int = 30,
        max_repair_rounds: int = 3,
        cores: int = 4,
        verbose: bool = True,
    ):
        self.verifier = DafnyVerifier(
            dafny_path=dafny_path,
            timeout_seconds=timeout_seconds,
            cores=cores,
        )
        self.extractor = MultiLayerFeatureExtractor()
        self.diagnoser = TimeoutDiagnoser()
        # No LLM client
        self.suggester = AnnotationSuggester(llm_client=None)
        self.validator = SuggestionValidator(self.verifier)
        self.max_repair_rounds = max_repair_rounds
        self.verbose = verbose

    def repair(
        self,
        dfy_file: str,
        method_name: str,
        output_dir: str,
        file_result: Optional[FileVerificationResult] = None,
    ) -> RepairHistory:
        """
        Run full rule-only pipeline for a single failing method.

        If file_result is provided (from Phase 1 already done), reuse it.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Phase 1 (if not already done)
        if file_result is None:
            p1_dir = os.path.join(output_dir, "verify")
            file_result = self.verifier.verify_and_collect(dfy_file, p1_dir)

        # Find the failing method
        method = None
        for m in file_result.timeout_methods:
            if m.method_name == method_name:
                method = m
                break

        if method is None:
            self._log(f"  Method '{method_name}' not in timeout list — already passes?")
            return RepairHistory(
                original_file=dfy_file,
                method_name=method_name,
                final_status="resolved",
            )

        # Phase 2: features
        features = self.extractor.extract_all(dfy_file, method, file_result)

        # Phase 3: diagnose
        diagnoses = self.diagnoser.diagnose(features)

        # Phase 4: rule-only suggestions (llm=None)
        suggestion_results: List[SuggestionResult] = []
        for diag in diagnoses[:2]:
            sr = self.suggester.suggest(diag, features)
            suggestion_results.append(sr)
            self._log(
                f"  Rule suggestion: [{diag.category}] "
                f"{len(sr.suggestions)} items (source=rule)"
            )

        # Phase 5: validate
        p5_dir = os.path.join(output_dir, "repair")
        history = self.validator.iterative_repair(
            dfy_file, method_name, suggestion_results, p5_dir, self.max_repair_rounds
        )

        # Save result
        result_data = {
            "method_name": method_name,
            "final_status": history.final_status,
            "total_rounds": history.total_rounds,
            "diagnoses": [
                {"category": d.category, "confidence": round(d.confidence, 3)}
                for d in diagnoses[:2]
            ],
            "rounds": [
                {"round": r.round_num, "result": r.result, "elapsed_ms": round(r.elapsed_ms)}
                for r in history.rounds
            ],
        }
        with open(os.path.join(output_dir, "rule_only_result.json"), "w") as f:
            json.dump(result_data, f, indent=2)

        self._log(f"  → Rule-only baseline: {history.final_status} in {history.total_rounds} rounds")
        return history

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)
