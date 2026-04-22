#!/usr/bin/env python3
"""
DafnyDiag Ablation Study Runner.

Runs 4 ablation configurations on the benchmark dataset:
  A1: DafnyDiag_full      (all components)
  A2: DafnyDiag_no_llm    (rule_only baseline)
  A3: DafnyDiag_no_diag   (llm_direct baseline)
  A4: Z3_tuning_only      (z3 tuning baseline)
  A5: DafnyDiag_src_only  (DafnyDiag but only source-layer features, no Boogie/SMT2)

For each configuration × failing sample, records:
  - Top-1 diagnosis category
  - Fix result (resolved/unresolved)
  - Rounds to fix
  - New errors introduced
  - Wall time

Usage:
  python scripts/run_ablation.py --dataset dataset/full_dataset.json \
                                 --output  evaluation/ablation_results.json \
                                 [--llm anthropic] [--max-samples 20]
"""

import os
import sys
import json
import time
import argparse
from typing import Dict, List, Any, Optional

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier
from dafnydiag.extractor import MultiLayerFeatureExtractor
from dafnydiag.diagnoser import TimeoutDiagnoser
from dafnydiag.suggester import AnnotationSuggester, make_llm_client
from dafnydiag.validator import SuggestionValidator
from dafnydiag.baselines import Z3TuningBaseline, RuleOnlyBaseline, LLMDirectBaseline


class AblationRunner:

    def __init__(
        self,
        dafny_path: str = "dafny",
        timeout: int = 20,
        llm_provider: Optional[str] = None,
        max_repair_rounds: int = 3,
        cores: int = 4,
    ):
        self.dafny_path = dafny_path
        self.timeout = timeout
        self.max_rounds = max_repair_rounds
        self.cores = cores

        # Build LLM client if requested
        self.llm = None
        if llm_provider and llm_provider != "none":
            try:
                self.llm = make_llm_client(llm_provider)
                print(f"LLM enabled: {llm_provider}")
            except Exception as e:
                print(f"Warning: LLM unavailable ({e}), running without LLM")

        # Shared components
        self.verifier  = DafnyVerifier(dafny_path, timeout, cores=cores)
        self.extractor = MultiLayerFeatureExtractor()
        self.diagnoser = TimeoutDiagnoser()
        self.validator = SuggestionValidator(self.verifier)

    def run_all(
        self,
        dataset: List[Dict],
        output_dir: str,
        max_samples: Optional[int] = None,
    ) -> Dict[str, Dict]:
        """
        Run all ablation configurations on the dataset.
        Returns {config_name → {sample_key → outcome}}.
        """
        os.makedirs(output_dir, exist_ok=True)
        failing = [s for s in dataset if s.get("has_failure")]
        if max_samples:
            failing = failing[:max_samples]

        print(f"\nAblation on {len(failing)} failing samples, {self.max_rounds} max rounds")

        configs = {
            "A1_dafnydiag_full":     self._run_dafnydiag_full,
            "A2_rule_only":          self._run_rule_only,
            "A4_z3_tuning_only":     self._run_z3_tuning,
        }
        if self.llm:
            configs["A3_llm_direct"] = self._run_llm_direct

        all_results: Dict[str, Dict] = {name: {} for name in configs}

        for i, sample in enumerate(failing, 1):
            key   = sample["relative_path"]
            fpath = sample["dfy_file"]
            true_cat = sample.get("manual_diagnosis", "unknown")
            print(f"\n[{i}/{len(failing)}] {key}  (true={true_cat})")

            # Phase 1 once (shared across configurations)
            p1_dir = os.path.join(output_dir, f"p1_{i}")
            os.makedirs(p1_dir, exist_ok=True)
            t0 = time.time()
            file_result = self.verifier.verify_and_collect(fpath, p1_dir, try_export_boogie=False)
            p1_time = time.time() - t0

            # Check still failing
            failing_methods = file_result.timeout_methods
            if not failing_methods:
                print(f"  Skipping: no longer fails in current run")
                for config in configs:
                    all_results[config][key] = {
                        "final_status": "already_passes", "total_rounds": 0,
                        "introduced_new_errors": False, "diagnosis": "none",
                    }
                continue

            method = failing_methods[0]
            method_name = method.method_name

            # Run each config
            for config_name, runner in configs.items():
                config_dir = os.path.join(output_dir, config_name, f"sample_{i}")
                os.makedirs(config_dir, exist_ok=True)
                t0 = time.time()
                try:
                    outcome = runner(fpath, method_name, file_result, config_dir)
                except Exception as e:
                    print(f"    [{config_name}] ERROR: {e}")
                    outcome = {"final_status": "error", "total_rounds": 0,
                               "introduced_new_errors": False, "diagnosis": "error"}
                outcome["elapsed_s"] = round(time.time() - t0, 2)
                outcome["true_category"] = true_cat
                all_results[config_name][key] = outcome
                status = "✓" if outcome["final_status"] == "resolved" else "✗"
                print(f"    [{config_name:25s}] {status} {outcome['final_status']} "
                      f"(diag={outcome.get('diagnosis','?')[:25]})")

        # Save
        results_path = os.path.join(output_dir, "ablation_results.json")
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nAblation results saved: {results_path}")

        # Print summary table
        self._print_summary(all_results)
        return all_results

    # ── Config runners ─────────────────────────────────────────────

    def _run_dafnydiag_full(self, fpath, method_name, file_result, out_dir):
        """A1: Full DafnyDiag (features + diagnosis + LLM suggestions + repair)."""
        method = next((m for m in file_result.timeout_methods if m.method_name == method_name), None)
        if not method:
            return {"final_status": "method_not_found", "total_rounds": 0,
                    "introduced_new_errors": False, "diagnosis": "unknown"}

        features  = self.extractor.extract_all(fpath, method, file_result)
        diagnoses = self.diagnoser.diagnose(features)
        suggester = AnnotationSuggester(llm_client=self.llm)

        suggestion_results = []
        for diag in diagnoses[:2]:
            sr = suggester.suggest(diag, features)
            suggestion_results.append(sr)

        history = self.validator.iterative_repair(
            fpath, method_name, suggestion_results, out_dir, self.max_rounds
        )

        # Check new errors across rounds
        new_errors = any(r.new_errors for r in history.rounds)

        return {
            "final_status": history.final_status,
            "total_rounds": history.total_rounds,
            "introduced_new_errors": bool(new_errors),
            "diagnosis": diagnoses[0].category if diagnoses else "unknown",
            "diagnosis_confidence": round(diagnoses[0].confidence, 3) if diagnoses else 0,
        }

    def _run_rule_only(self, fpath, method_name, file_result, out_dir):
        """A2: Rule-only (full diagnosis, no LLM)."""
        method = next((m for m in file_result.timeout_methods if m.method_name == method_name), None)
        if not method:
            return {"final_status": "method_not_found", "total_rounds": 0,
                    "introduced_new_errors": False, "diagnosis": "unknown"}

        features  = self.extractor.extract_all(fpath, method, file_result)
        diagnoses = self.diagnoser.diagnose(features)
        suggester = AnnotationSuggester(llm_client=None)  # no LLM

        suggestion_results = []
        for diag in diagnoses[:2]:
            sr = suggester.suggest(diag, features)
            suggestion_results.append(sr)

        history = self.validator.iterative_repair(
            fpath, method_name, suggestion_results, out_dir, self.max_rounds
        )
        new_errors = any(r.new_errors for r in history.rounds)

        return {
            "final_status": history.final_status,
            "total_rounds": history.total_rounds,
            "introduced_new_errors": bool(new_errors),
            "diagnosis": diagnoses[0].category if diagnoses else "unknown",
        }

    def _run_llm_direct(self, fpath, method_name, file_result, out_dir):
        """A3: LLM direct (no structured diagnosis)."""
        if not self.llm:
            return {"final_status": "llm_unavailable", "total_rounds": 0,
                    "introduced_new_errors": False, "diagnosis": "none"}
        baseline = LLMDirectBaseline(
            self.llm, self.dafny_path, self.timeout, self.max_rounds, self.cores, verbose=False
        )
        r = baseline.repair(fpath, method_name, out_dir, file_result)
        return {
            "final_status": r.final_status,
            "total_rounds": r.repair_history.total_rounds if r.repair_history else 0,
            "introduced_new_errors": False,
            "diagnosis": "none (llm_direct)",
        }

    def _run_z3_tuning(self, fpath, method_name, file_result, out_dir):
        """A4: Z3 tuning only."""
        baseline = Z3TuningBaseline(self.dafny_path, self.timeout, self.cores, verbose=False)
        r = baseline.repair(fpath, method_name, out_dir)
        return {
            "final_status": r.final_status,
            "total_rounds": len(r.attempts),
            "introduced_new_errors": False,
            "diagnosis": "none (z3_tuning)",
            "successful_strategy": r.successful_strategy,
        }

    # ── Summary ────────────────────────────────────────────────────

    def _print_summary(self, all_results: Dict[str, Dict]) -> None:
        print("\n" + "="*70)
        print(f"{'Configuration':<30} {'Fix Rate':>10} {'Avg Rounds':>12} {'New Errors':>12}")
        print("-"*70)

        for config, outcomes in all_results.items():
            total     = len(outcomes)
            resolved  = sum(1 for o in outcomes.values() if o.get("final_status") == "resolved")
            new_errs  = sum(1 for o in outcomes.values() if o.get("introduced_new_errors"))
            rounds    = [o.get("total_rounds", 1) for o in outcomes.values()
                         if o.get("final_status") == "resolved"]
            avg_rounds = sum(rounds) / len(rounds) if rounds else float("nan")

            print(f"  {config:<28} {resolved/total:>9.1%}  {avg_rounds:>11.1f}  "
                  f"{new_errs/total:>11.1%}")

        print("="*70)


# ── CLI ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DafnyDiag Ablation Study Runner")
    parser.add_argument("--dataset",     default="dataset/full_dataset.json")
    parser.add_argument("--output-dir",  default="evaluation/ablation")
    parser.add_argument("--llm",         default="none", choices=["anthropic","openai","none"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--timeout",     type=int, default=20)
    parser.add_argument("--max-rounds",  type=int, default=3)
    parser.add_argument("--dafny",       default="dafny")
    parser.add_argument("--cores",       type=int, default=4)
    args = parser.parse_args()

    # Change to project root
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(proj_root)

    with open(args.dataset) as f:
        dataset = json.load(f)

    runner = AblationRunner(
        dafny_path=args.dafny,
        timeout=args.timeout,
        llm_provider=args.llm if args.llm != "none" else None,
        max_repair_rounds=args.max_rounds,
        cores=args.cores,
    )
    runner.run_all(dataset, args.output_dir, args.max_samples)


if __name__ == "__main__":
    main()
