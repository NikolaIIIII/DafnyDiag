"""
Baseline 1: Z3/SMT Parameter Tuning Only.

Approach:
  - No diagnosis of root cause
  - No annotation suggestions
  - Pure Z3/Boogie tuning: resource limits, strategy flags, quantifier instantiation limits
  - Mirrors what an expert would try first: "just give Z3 more resources or tweak its strategy"

Tuning strategies tried (in order):
  1. Increase resource limit (rlimit)
  2. Limit quantifier instantiation (qi.max_instances)
  3. Use different Z3 tactics (smt.arith.solver=2 for NIA, smt.bv.enable_int2bv for BV)
  4. Split assertions (--isolate-assertions)
  5. Increase timeout
  6. Enable/disable E-matching (smt.ematching)

This is the "just configure Z3" baseline — no understanding of why it fails.
"""

import os
import json
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

from ..verifier import DafnyVerifier, FileVerificationResult


@dataclass
class TuningAttempt:
    strategy_name: str
    boogie_args: List[str]
    dafny_args: List[str]
    result: str = "unknown"     # "verified" | "still_failed" | "timeout"
    verified_count: int = 0
    failed_count: int = 0
    elapsed_ms: float = 0.0
    notes: str = ""


@dataclass
class Z3TuningResult:
    method_name: str
    dfy_file: str
    attempts: List[TuningAttempt] = field(default_factory=list)
    final_status: str = "unresolved"
    successful_strategy: Optional[str] = None
    total_time_ms: float = 0.0

    @property
    def success(self) -> bool:
        return self.final_status == "resolved"


# Z3 strategy configurations to try in order
TUNING_STRATEGIES: List[Tuple[str, List[str], List[str], str]] = [
    # (name, boogie_args, dafny_extra_args, description)
    (
        "higher_rlimit",
        [],
        ["--resource-limit:200000"],
        "Increase resource limit to 200k (default ~50k)",
    ),
    (
        "unlimited_rlimit",
        [],
        ["--resource-limit:0"],
        "Disable resource limit entirely",
    ),
    (
        "isolate_assertions",
        [],
        ["--isolate-assertions"],
        "Verify each assertion in isolation (reduces VC size)",
    ),
    (
        "z3_qi_limit",
        ["/z3opt:smt.qi.max_instances=1000"],
        [],
        "Limit quantifier instantiation to 1000 per quantifier",
    ),
    (
        "z3_no_ematching",
        ["/z3opt:smt.ematching=false"],
        [],
        "Disable E-matching (use mbqi instead)",
    ),
    (
        "z3_mbqi",
        ["/z3opt:smt.mbqi=true", "/z3opt:smt.ematching=false"],
        [],
        "Use model-based quantifier instantiation (MBQI)",
    ),
    (
        "z3_arith_solver2",
        ["/z3opt:smt.arith.solver=2"],
        [],
        "Use Z3 arithmetic solver 2 (better for NIA)",
    ),
    (
        "z3_bv_reflect",
        ["/z3opt:smt.bv.reflect=true"],
        [],
        "Enable BV reflection (can help with bit-vector heavy proofs)",
    ),
    (
        "z3_timeout_higher",
        ["/timeLimit:120"],
        [],
        "Give Z3 120 seconds per VC (Boogie-level timeout)",
    ),
    (
        "z3_combined_nl",
        [
            "/z3opt:smt.arith.solver=2",
            "/z3opt:smt.arith.nl=true",
            "/z3opt:smt.arith.nl.rounds=100",
        ],
        [],
        "Nonlinear arithmetic: enable NL reasoning with more rounds",
    ),
    (
        "z3_combined_quant",
        [
            "/z3opt:smt.qi.max_instances=500",
            "/z3opt:smt.qi.lazy_threshold=20",
        ],
        [],
        "Quantifier: lower instantiation threshold + cap instances",
    ),
]


class Z3TuningBaseline:
    """
    Baseline: try Z3/Boogie parameter configurations until one works.

    No understanding of *why* it fails — just systematic parameter sweep.
    This represents the 'expert SMT tuning' approach without diagnosis.
    """

    def __init__(
        self,
        dafny_path: str = "dafny",
        base_timeout: int = 30,
        cores: int = 4,
        verbose: bool = True,
    ):
        self.dafny_path = dafny_path
        self.base_timeout = base_timeout
        self.cores = cores
        self.verbose = verbose

    def repair(
        self,
        dfy_file: str,
        method_name: str,
        output_dir: str,
    ) -> Z3TuningResult:
        """
        Try all Z3 tuning strategies in order until the method verifies.
        """
        os.makedirs(output_dir, exist_ok=True)
        result = Z3TuningResult(method_name=method_name, dfy_file=dfy_file)
        total_start = time.time()

        for name, boogie_args, dafny_args, desc in TUNING_STRATEGIES:
            self._log(f"  Trying strategy: {name} – {desc}")

            attempt = TuningAttempt(
                strategy_name=name,
                boogie_args=boogie_args,
                dafny_args=dafny_args,
                notes=desc,
            )

            attempt_dir = os.path.join(output_dir, name)
            t0 = time.time()
            file_result = self._run_with_strategy(
                dfy_file, boogie_args, dafny_args, attempt_dir
            )
            elapsed = (time.time() - t0) * 1000

            attempt.elapsed_ms = elapsed
            attempt.verified_count = file_result.total_verified
            attempt.failed_count = file_result.total_errors

            # Check if target method now passes
            method_passed = self._check_method_passed(file_result, method_name)

            if method_passed:
                attempt.result = "verified"
                result.attempts.append(attempt)
                result.final_status = "resolved"
                result.successful_strategy = name
                self._log(f"    ✓ VERIFIED with strategy: {name}")
                break
            else:
                attempt.result = "still_failed"
                result.attempts.append(attempt)
                self._log(f"    ✗ Still failed ({elapsed:.0f} ms)")

        result.total_time_ms = (time.time() - total_start) * 1000

        # Save result
        out_path = os.path.join(output_dir, "z3_tuning_result.json")
        with open(out_path, "w") as f:
            json.dump(
                {
                    "method_name": result.method_name,
                    "final_status": result.final_status,
                    "successful_strategy": result.successful_strategy,
                    "total_time_ms": round(result.total_time_ms),
                    "attempts": [
                        {
                            "strategy": a.strategy_name,
                            "result": a.result,
                            "elapsed_ms": round(a.elapsed_ms),
                            "notes": a.notes,
                        }
                        for a in result.attempts
                    ],
                },
                f,
                indent=2,
            )
        self._log(f"  → Z3 tuning baseline: {result.final_status}")
        return result

    def _run_with_strategy(
        self,
        dfy_file: str,
        boogie_args: List[str],
        dafny_args: List[str],
        output_dir: str,
    ) -> FileVerificationResult:
        """Run verification with specific Z3/Boogie options."""
        extra = list(dafny_args)
        for barg in boogie_args:
            extra += ["--boogie", barg]

        verifier = DafnyVerifier(
            dafny_path=self.dafny_path,
            timeout_seconds=self.base_timeout * 2,  # give extra time for tuning
            cores=self.cores,
        )
        return verifier.verify_and_collect(
            dfy_file, output_dir, extra_args=extra, try_export_boogie=False
        )

    @staticmethod
    def _check_method_passed(file_result: FileVerificationResult, method_name: str) -> bool:
        """Check if the target method now passes verification."""
        for m in file_result.methods:
            if m.method_name == method_name and m.vc_type == "correctness":
                return m.outcome == "Passed"
        # If no methods in result (could mean file had parse errors), check summary
        return file_result.total_errors == 0 and file_result.total_out_of_resource == 0

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)
