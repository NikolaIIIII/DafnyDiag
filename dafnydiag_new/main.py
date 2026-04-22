"""
DafnyDiag main entry point.

Orchestrates the 5-phase pipeline:
  Phase 1 → verify_and_collect
  Phase 2 → extract features (multi-layer)
  Phase 3 → diagnose timeout reason
  Phase 4 → generate annotation suggestions
  Phase 5 → validate and iterate

CLI usage:
  python -m dafnydiag analyze <file.dfy> [--output-dir DIR] [--llm anthropic]
  python -m dafnydiag batch   <dir/>     [--output-dir DIR]
"""

import os
import sys
import json
import time
import argparse
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any

from .verifier import DafnyVerifier, MethodVerificationResult
from .extractor import MultiLayerFeatureExtractor
from .diagnoser import TimeoutDiagnoser, Diagnosis
from .suggester import AnnotationSuggester, SuggestionResult, make_llm_client
from .validator import SuggestionValidator, RepairHistory


@dataclass
class MethodReport:
    method_name: str
    dfy_file: str
    vc_type: str
    outcome: str
    duration_ms: float
    resource_count: int
    diagnoses: List[Dict] = field(default_factory=list)
    suggestions: List[Dict] = field(default_factory=list)
    repair_history: Optional[Dict] = None
    features: Optional[Dict] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FileReport:
    dfy_file: str
    dafny_version: str
    total_verified: int
    total_failed: int
    elapsed_ms: float
    method_reports: List[MethodReport] = field(default_factory=list)
    output_dir: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


class DafnyDiag:
    """
    DafnyDiag: Automated timeout diagnosis and annotation suggestion for Dafny 4.x.

    Pipeline:
      1. Run dafny verify → collect timeout methods
      2. Extract multi-layer features (source + log + Boogie + SMT2)
      3. Rule-based diagnosis → timeout category + confidence
      4. Hybrid suggestion generation (rule templates + optional LLM)
      5. Auto-apply suggestions + re-verify (iterative)
    """

    def __init__(
        self,
        dafny_path: str = "dafny",
        timeout_seconds: int = 30,
        llm_client=None,
        max_repair_rounds: int = 3,
        auto_repair: bool = False,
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
        self.suggester = AnnotationSuggester(llm_client=llm_client)
        self.validator = SuggestionValidator(self.verifier)
        self.max_repair_rounds = max_repair_rounds
        self.auto_repair = auto_repair
        self.verbose = verbose

    def analyze(
        self,
        dfy_file: str,
        output_dir: str = "./dafnydiag_output",
        top_k_diagnoses: int = 2,
    ) -> FileReport:
        """
        Full analysis pipeline for a single .dfy file.

        Returns FileReport with per-method diagnoses and suggestions.
        """
        dfy_file = os.path.abspath(dfy_file)
        os.makedirs(output_dir, exist_ok=True)

        self._log(f"\n{'='*60}")
        self._log(f"DafnyDiag: analyzing {os.path.basename(dfy_file)}")
        self._log(f"{'='*60}")

        # ── Phase 1: Verify ──────────────────────────────────────────
        self._log("\n[Phase 1] Running Dafny verification...")
        p1_dir = os.path.join(output_dir, "phase1_verify")
        file_result = self.verifier.verify_and_collect(dfy_file, p1_dir)

        self._log(
            f"  Verified: {file_result.total_verified}  "
            f"Failed: {file_result.total_errors}  "
            f"OOR: {file_result.total_out_of_resource}  "
            f"({file_result.elapsed_ms:.0f} ms)"
        )

        failed_methods = file_result.timeout_methods
        if not failed_methods:
            self._log("\n[DafnyDiag] All methods verified. Nothing to diagnose.")
            report = FileReport(
                dfy_file=dfy_file,
                dafny_version=file_result.dafny_version,
                total_verified=file_result.total_verified,
                total_failed=0,
                elapsed_ms=file_result.elapsed_ms,
                output_dir=output_dir,
            )
            self._save_report(report, output_dir)
            return report

        self._log(f"  → {len(failed_methods)} method(s) need diagnosis")

        method_reports = []

        for method in failed_methods:
            mname = method.method_name
            self._log(f"\n── {mname} ({method.vc_type}) ──")

            # ── Phase 2: Feature Extraction ───────────────────────────
            self._log("  [Phase 2] Extracting features...")
            features = self.extractor.extract_all(dfy_file, method, file_result)

            # ── Phase 3: Diagnosis ────────────────────────────────────
            self._log("  [Phase 3] Diagnosing timeout reason...")
            diagnoses = self.diagnoser.diagnose(features)

            top_diag = diagnoses[0]
            self._log(
                f"  → Top diagnosis: {top_diag.category_label} "
                f"(confidence={top_diag.confidence:.2f}, severity={top_diag.severity})"
            )
            for ev in top_diag.evidence[:3]:
                self._log(f"    • {ev}")

            # ── Phase 4: Suggestions ──────────────────────────────────
            self._log("  [Phase 4] Generating annotation suggestions...")
            suggestion_results: List[SuggestionResult] = []
            for diag in diagnoses[:top_k_diagnoses]:
                sr = self.suggester.suggest(diag, features)
                suggestion_results.append(sr)
                self._log(
                    f"    [{diag.category}] {len(sr.suggestions)} suggestion(s)"
                    + (" (LLM)" if sr.llm_used else " (rule)")
                )

            # ── Phase 5: Validation (optional) ───────────────────────
            repair_history: Optional[RepairHistory] = None
            if self.auto_repair:
                self._log("  [Phase 5] Auto-applying suggestions...")
                p5_dir = os.path.join(output_dir, f"phase5_{mname}")
                repair_history = self.validator.iterative_repair(
                    dfy_file, mname, suggestion_results,
                    p5_dir, self.max_repair_rounds,
                )
                self._log(
                    f"  → Repair result: {repair_history.final_status} "
                    f"in {repair_history.total_rounds} round(s)"
                )

            # Build method report
            method_report = MethodReport(
                method_name=mname,
                dfy_file=dfy_file,
                vc_type=method.vc_type,
                outcome=method.outcome,
                duration_ms=method.duration_ms,
                resource_count=method.resource_count,
                diagnoses=[
                    {
                        "category": d.category,
                        "label": d.category_label,
                        "confidence": round(d.confidence, 3),
                        "severity": d.severity,
                        "evidence": d.evidence,
                    }
                    for d in diagnoses[:top_k_diagnoses]
                ],
                suggestions=[
                    {
                        "category": sr.category,
                        "general_advice": sr.general_advice,
                        "llm_used": sr.llm_used,
                        "items": [
                            {
                                "type": s.suggestion_type,
                                "location": s.location_hint,
                                "code": s.code,
                                "explanation": s.explanation,
                                "confidence": s.confidence,
                                "source": s.source,
                            }
                            for s in sr.suggestions
                        ],
                    }
                    for sr in suggestion_results
                ],
                repair_history=(
                    {
                        "final_status": repair_history.final_status,
                        "total_rounds": repair_history.total_rounds,
                        "rounds": [
                            {
                                "round": r.round_num,
                                "result": r.result,
                                "elapsed_ms": round(r.elapsed_ms),
                                "verified": r.verified_count,
                                "failed": r.failed_count,
                                "new_errors": r.new_errors,
                            }
                            for r in repair_history.rounds
                        ],
                    }
                    if repair_history else None
                ),
                features={k: v for k, v in features.items()
                           if not k.startswith("_")},
            )
            method_reports.append(method_report)

        # Compile file report
        report = FileReport(
            dfy_file=dfy_file,
            dafny_version=file_result.dafny_version,
            total_verified=file_result.total_verified,
            total_failed=len(failed_methods),
            elapsed_ms=file_result.elapsed_ms,
            method_reports=method_reports,
            output_dir=output_dir,
        )

        self._save_report(report, output_dir)
        self._print_summary(report)
        return report

    def batch_analyze(
        self,
        dfy_dir: str,
        output_dir: str = "./dafnydiag_batch_output",
        pattern: str = "*.dfy",
    ) -> List[FileReport]:
        """Analyze all .dfy files in a directory."""
        import glob
        dfy_files = sorted(glob.glob(os.path.join(dfy_dir, "**", pattern), recursive=True))
        self._log(f"\nBatch analysis: {len(dfy_files)} files in {dfy_dir}")

        reports = []
        for i, dfy_file in enumerate(dfy_files, 1):
            self._log(f"\n[{i}/{len(dfy_files)}] {os.path.basename(dfy_file)}")
            rel = os.path.relpath(dfy_file, dfy_dir).replace(os.sep, "_").replace(".dfy", "")
            file_out_dir = os.path.join(output_dir, rel)
            try:
                report = self.analyze(dfy_file, file_out_dir)
                reports.append(report)
            except Exception as e:
                self._log(f"  ERROR: {e}")

        # Save batch summary
        summary = {
            "total_files": len(dfy_files),
            "total_failed_methods": sum(r.total_failed for r in reports),
            "total_verified_methods": sum(r.total_verified for r in reports),
            "files": [r.to_dict() for r in reports],
        }
        summary_path = os.path.join(output_dir, "batch_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        self._log(f"\nBatch summary saved: {summary_path}")
        return reports

    # ── Utilities ────────────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _save_report(self, report: FileReport, output_dir: str) -> None:
        report_path = os.path.join(output_dir, "diagnosis_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False, default=str)
        self._log(f"\n[DafnyDiag] Report saved: {report_path}")

    def _print_summary(self, report: FileReport) -> None:
        self._log(f"\n{'='*60}")
        self._log(f"SUMMARY: {os.path.basename(report.dfy_file)}")
        self._log(f"{'='*60}")
        self._log(f"  Dafny version: {report.dafny_version}")
        self._log(f"  Verified:      {report.total_verified}")
        self._log(f"  Failed:        {report.total_failed}")
        for mr in report.method_reports:
            top = mr.diagnoses[0] if mr.diagnoses else {}
            self._log(
                f"\n  Method: {mr.method_name} ({mr.vc_type})\n"
                f"    Top diagnosis: {top.get('label','?')} "
                f"(conf={top.get('confidence',0):.2f})\n"
                f"    Suggestions:   {sum(len(s['items']) for s in mr.suggestions)}"
            )
            if mr.repair_history:
                self._log(
                    f"    Auto-repair:   {mr.repair_history['final_status']} "
                    f"({mr.repair_history['total_rounds']} rounds)"
                )


# ── CLI ──────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dafnydiag",
        description="DafnyDiag: Automated Dafny verification timeout diagnosis.",
    )
    sub = parser.add_subparsers(dest="command")

    # analyze
    ana = sub.add_parser("analyze", help="Analyze a single .dfy file")
    ana.add_argument("dfy_file", help="Path to .dfy file")
    ana.add_argument("--output-dir", default="./dafnydiag_output")
    ana.add_argument("--timeout", type=int, default=30, help="Seconds per VC (default: 30)")
    ana.add_argument("--llm", choices=["anthropic", "openai", "none"], default="none")
    ana.add_argument("--llm-model", default=None)
    ana.add_argument("--auto-repair", action="store_true")
    ana.add_argument("--max-rounds", type=int, default=3)
    ana.add_argument("--cores", type=int, default=4)
    ana.add_argument("--dafny", default="dafny", help="Path to dafny binary")

    # batch
    bat = sub.add_parser("batch", help="Analyze all .dfy files in a directory")
    bat.add_argument("dfy_dir", help="Directory containing .dfy files")
    bat.add_argument("--output-dir", default="./dafnydiag_batch_output")
    bat.add_argument("--timeout", type=int, default=30)
    bat.add_argument("--llm", choices=["anthropic", "openai", "none"], default="none")
    bat.add_argument("--dafny", default="dafny")
    bat.add_argument("--cores", type=int, default=4)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Build LLM client
    llm = None
    if args.llm != "none":
        try:
            kwargs = {}
            if getattr(args, "llm_model", None):
                kwargs["model"] = args.llm_model
            llm = make_llm_client(args.llm, **kwargs)
            print(f"[DafnyDiag] LLM enabled: {args.llm}")
        except Exception as e:
            print(f"[DafnyDiag] Warning: Could not initialize LLM ({e}). Running without LLM.")

    diag = DafnyDiag(
        dafny_path=args.dafny,
        timeout_seconds=args.timeout,
        llm_client=llm,
        max_repair_rounds=getattr(args, "max_rounds", 3),
        auto_repair=getattr(args, "auto_repair", False),
        cores=args.cores,
    )

    if args.command == "analyze":
        report = diag.analyze(args.dfy_file, args.output_dir)
        sys.exit(0 if report.total_failed == 0 else 1)

    elif args.command == "batch":
        diag.batch_analyze(args.dfy_dir, args.output_dir)
        sys.exit(0)


if __name__ == "__main__":
    main()
