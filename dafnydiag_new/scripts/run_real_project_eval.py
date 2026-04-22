#!/usr/bin/env python3
"""
scripts/run_real_project_eval.py

RQ2 evaluation on REAL PROJECT samples (results/real_failures.csv, 53 samples).

Pipeline per sample:
  1. Resolve actual .dfy file path in benchmarks/real_projects/
  2. Z3-tuning baseline: try 7 parameter strategies on original file using
     --filter-symbol:<method> to isolate the target method
  3. Rule-only repair: copy full project to temp dir, run Phase 2-5
     (extract → diagnose → suggest → patch file → re-verify), up to 3 rounds

"Resolved" criterion:
  After repair, `dafny verify --filter-symbol:<method>` shows 0 timeouts AND
  0 errors attributed to <method> in stdout.

"Unresolvable / spec-error" detection:
  If after repair the method produces a *proof failure* (exit≠0, no timeout
  message) within 2 s, it is classified as 'spec_error' rather than 'unresolved'.
  This indicates the annotation fix changed the failure mode from timeout to an
  immediate counterexample — the postcondition is likely wrong.

Outputs (all in results/):
  rq2_real_projects_system_comparison.csv
  rq2_real_projects_per_category.csv
  rq2_real_projects_per_sample_audit.csv
  rq2_real_projects_run.log

Usage:
  cd /path/to/DafnyDiag-artifact
  python3 scripts/run_real_project_eval.py [--timeout N] [--max-samples N] [--resume]
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime


def _parse_time_limit_multiplier(code: str) -> int | None:
    """Best-effort parse for `{:timeLimitMultiplier k}` from an inserted snippet."""
    nums = []
    for m in re.finditer(r"\btimeLimitMultiplier\s+(\d+)\b", code or ""):
        try:
            nums.append(int(m.group(1)))
        except Exception:
            pass
    return max(nums) if nums else None


def _extract_verification_time_limit(extra_args: list[str], default: int) -> int:
    """Extract --verification-time-limit from CLI args (supports : / = / space forms)."""
    for i, a in enumerate(extra_args or []):
        if a.startswith("--verification-time-limit:"):
            try:
                return int(a.split(":", 1)[1])
            except Exception:
                return default
        if a.startswith("--verification-time-limit="):
            try:
                return int(a.split("=", 1)[1])
            except Exception:
                return default
        if a == "--verification-time-limit" and i + 1 < len(extra_args):
            try:
                return int(extra_args[i + 1])
            except Exception:
                return default
    return default


def _wall_timeout_s(
    *,
    verification_time_limit_s: int,
    method_time_limit_multiplier_hint: int,
    vc_factor: int,
    add_s: int,
    min_s: int,
) -> int:
    """
    Wall-clock cap for one `dafny verify` invocation.

    Dafny's `--verification-time-limit` is per-assertion-batch. When we apply
    `{:vcs_split_on_every_assert}` and/or `{:timeLimitMultiplier k}`, total wall
    time can exceed the per-batch limit. This cap prevents accidental "wall-clock
    timeout" kills during evaluation.
    """
    vtl = max(0, int(verification_time_limit_s))
    mul = max(1, int(method_time_limit_multiplier_hint))
    return max(int(min_s), int(vtl * vc_factor * mul + add_s))

# ── Path resolution ─────────────────────────────────────────────────────────

# Project roots (relative to DafnyDiag/)
PROJECT_ROOTS = {
    "daisy-nfsd":      "benchmarks/real_projects/daisy-nfsd",
    "dafny-vmc":       "benchmarks/real_projects/dafny-vmc",
    "dafny-libraries": "benchmarks/real_projects/dafny-libraries",
    "dafny-examples":  "benchmarks/real_projects/dafny-examples/Source/IntegrationTests/TestFiles/LitTests/LitTest",
    "dafny-tutorial":  "benchmarks/real_projects/dafny-tutorial/v4.11.0",
    "adt-dafny":       "benchmarks/real_projects/adt-dafny",
}

# For daisy-nfsd: relative_path is relative to src/
# For dafny-vmc: paths in real_failures.csv use old module layout;
#                map to actual file in updated repo
VMC_PATH_MAP = {
    "src/Uniform/Interface/Trait32.dfy":        "src/Distributions/Uniform/Interface.dfy",
    "src/FisherYates/Correctness.dfy":          "src/Util/FisherYates/Correctness.dfy",
    "src/FisherYates/Implementation/Trait.dfy": "src/Util/FisherYates/Implementation.dfy",
    "src/FisherYates/Model.dfy":                "src/Util/FisherYates/Model.dfy",
    "src/Uniform/Correctness.dfy":              "src/Distributions/Uniform/Correctness.dfy",
    "src/Uniform/Interface/Trait.dfy":          "src/Distributions/Uniform/Interface.dfy",
    "src/Monad.dfy":                            "src/ProbabilisticProgramming/Monad.dfy",
    "src/Rand.dfy":                             "src/ProbabilisticProgramming/RandomSource.dfy",
}

# For dafny-vmc: verify via dfyconfig.toml (standalone .dfy files fail module resolution)
# For daisy-nfsd: verify the specific .dfy file directly (imports resolve via relative paths)
def resolve_verify_target(project: str, actual_file_abs: str) -> str:
    """Return the path to pass to `dafny verify`."""
    if project == "dafny-vmc":
        return os.path.join(PROJECT_ROOTS["dafny-vmc"], "dfyconfig.toml")
    return actual_file_abs  # all other projects: verify .dfy directly


def resolve_actual_file(project: str, relative_path: str) -> str | None:
    """Return absolute path to the .dfy file, or None if not found."""
    root = PROJECT_ROOTS.get(project)
    if root is None:
        return None

    if project == "daisy-nfsd":
        candidate = os.path.join(root, "src", relative_path)
        if os.path.exists(candidate):
            return candidate
        candidate2 = os.path.join(root, relative_path)
        if os.path.exists(candidate2):
            return candidate2
        return None

    if project == "dafny-vmc":
        # Try path mapping first
        mapped = VMC_PATH_MAP.get(relative_path, relative_path)
        candidate = os.path.join(root, mapped)
        if os.path.exists(candidate):
            return candidate
        candidate2 = os.path.join(root, relative_path)
        if os.path.exists(candidate2):
            return candidate2
        return None

    # dafny-libraries, dafny-examples, dafny-tutorial: try relative path directly
    candidate = os.path.join(root, relative_path)
    if os.path.exists(candidate):
        return candidate
    # Also try stripping leading directory components in case path differs
    for depth in range(1, 4):
        parts = relative_path.split("/")
        if len(parts) > depth:
            shorter = os.path.join(root, *parts[depth:])
            if os.path.exists(shorter):
                return shorter
    return None

# ── Z3 strategies (same as synthetic eval) ────────────────────────────────

Z3_STRATEGIES = [
    # NOTE: Built at runtime from the CLI --timeout to keep evaluation
    # consistent with collection (results/real_failures.csv.timeout_setting).
    {"name": "baseline", "args": []},
]

def build_z3_strategies(base_timeout: int) -> list:
    """
    Build Z3-tuning strategies relative to the base timeout.

    This avoids silently changing evaluation difficulty (e.g., collecting at 3s
    but evaluating at 5s by default).
    """
    longer = max(base_timeout + 2, int(base_timeout * 2))
    return [
        {"name": f"baseline_{base_timeout}s",
         "args": [f"--verification-time-limit:{base_timeout}"]},
        {"name": "higher_rlimit",
         "args": [f"--verification-time-limit:{base_timeout}", "--resource-limit:20000000"]},
        {"name": "isolate_asserts",
         "args": [f"--verification-time-limit:{base_timeout}", "--isolate-assertions"]},
        {"name": "no_qi_limit",
         "args": [f"--verification-time-limit:{longer}",
                  "--solver-option:smt.qi.max_multi_patterns=1000"]},
        {"name": "mbqi",
         "args": [f"--verification-time-limit:{base_timeout}", "--solver-option:smt.mbqi=true"]},
        {"name": "arith_solver2",
         "args": [f"--verification-time-limit:{base_timeout}", "--solver-option:smt.arith.solver=2"]},
        {"name": "no_ematching",
         "args": [f"--verification-time-limit:{base_timeout}", "--solver-option:smt.ematching=false"]},
        # Strategy 3: additional Z3 parameter combinations
        {"name": "isolate_rlimit",
         "args": [f"--verification-time-limit:{base_timeout}", "--isolate-assertions",
                  "--resource-limit:30000000"]},
        {"name": "isolate_longer",
         "args": [f"--verification-time-limit:{longer}", "--isolate-assertions"]},
        {"name": "nl_sat",
         "args": [f"--verification-time-limit:{base_timeout}", "--solver-option:smt.arith.solver=6"]},
        {"name": "qi_eager",
         "args": [f"--verification-time-limit:{base_timeout}",
                  "--solver-option:smt.qi.eager_threshold=5"]},
    ]


def parse_method_name(raw: str) -> str:
    """Extract clean method/lemma name from Dafny CSV display name."""
    raw = raw.strip()
    raw = re.sub(r"\s*\(.*?\)\s*$", "", raw)  # strip trailing (correctness)
    parts = raw.rsplit(".", 1)
    return parts[-1].strip() if parts else raw


def run_dafny_filter(
    verify_target: str,
    method_name: str,
    extra_args: list,
    wall_timeout: int = 30,
    log_dir: str | None = None,
) -> dict:
    """
    Run `dafny verify --filter-symbol:<method> <target>` with extra_args.
    Returns results derived from executed CSV test rows (not stdout heuristics).
    """
    csv_log = os.path.join(log_dir or ".", "results.csv") if log_dir else None

    # Dafny's `--filter-symbol` matches by substring. A trailing "." is not
    # reliable across projects, so filter by the method name directly.
    filter_sym = method_name
    cmd = [
        "dafny", "verify", "--allow-warnings",
        f"--filter-symbol:{filter_sym}",
    ] + extra_args + [verify_target]

    if csv_log:
        os.makedirs(log_dir or ".", exist_ok=True)
        cmd = cmd[:-1] + [f"--log-format:csv;LogFileName={csv_log}", cmd[-1]]

    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=wall_timeout)
        stdout = proc.stdout + "\n" + proc.stderr
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        stdout = "wall-clock timeout"
        exit_code = -1
    elapsed = time.time() - t0

    rows = []
    if csv_log and os.path.exists(csv_log):
        try:
            with open(csv_log, newline="") as f:
                rows = list(csv.DictReader(f))
        except Exception:
            rows = []

    matched_rows = []
    for row in rows:
        disp = (row.get("TestResult.DisplayName") or "").strip()
        if not disp:
            continue
        if parse_method_name(disp) == method_name or method_name in disp:
            matched_rows.append(row)

    executed_any = len(rows) > 0
    matched_any = len(matched_rows) > 0

    passed = sum(1 for r in matched_rows if (r.get("TestResult.Outcome") or "").strip() == "Passed")
    failed = sum(1 for r in matched_rows if (r.get("TestResult.Outcome") or "").strip() == "Failed")
    timed_out = sum(1 for r in matched_rows if (r.get("TestResult.Outcome") or "").strip() in ("TimedOut", "OutOfResource"))

    # Dafny 4.x frequently records timeouts as Failed in CSV.
    # Use stdout/stderr as authoritative for timeout/OOR classification.
    stdout_timeout = set(m.group(1).strip() for m in re.finditer(
        r"Verification of '([^']+)' timed out", stdout, re.IGNORECASE
    ))
    stdout_oor = set(m.group(1).strip() for m in re.finditer(
        r"Verification of '([^']+)'[^'\n]*out of resource", stdout, re.IGNORECASE
    ))
    timed_out_from_stdout = any(parse_method_name(n) == method_name for n in stdout_timeout)
    oor_from_stdout = any(parse_method_name(n) == method_name for n in stdout_oor)
    if timed_out == 0 and (timed_out_from_stdout or oor_from_stdout):
        timed_out = 1
        # CSV likely marked the correctness row as Failed; avoid misclassifying as spec_error.
        failed = 0
    # If method appeared in stdout timeout/OOR but not in CSV rows, still mark as matched.
    if not matched_any and (timed_out_from_stdout or oor_from_stdout):
        matched_any = True

    # Quick failure heuristic: finished quickly with proof failures (not a timeout).
    spec_error = (matched_any and timed_out == 0 and failed > 0 and elapsed < 2.5)

    return {
        "exit_code": exit_code,
        "elapsed_s": round(elapsed, 2),
        "stdout": stdout,
        "executed_any": executed_any,
        "matched_any": matched_any,
        "passed_count": passed,
        "failed_count": failed,
        "timed_out_count": timed_out,
        "timed_out_method": timed_out > 0,
        "error_count": failed,
        "verified_count": passed,
        "spec_error": spec_error,
    }


def method_still_failing(result: dict) -> bool:
    """True if the target method is still failing (timeout or error)."""
    if not result.get("matched_any", True):
        return True
    return (result.get("timed_out_count", 0) > 0) or (result.get("failed_count", 0) > 0)


def method_resolved(result: dict, method_name: str) -> bool:
    """
    True if the target method now passes:
    there is at least one matched test row for the method, and none are Failed/TimedOut.
    """
    if not result.get("matched_any", False):
        return False
    return (result.get("failed_count", 0) == 0) and (result.get("timed_out_count", 0) == 0)

# ── Z3 tuning baseline ────────────────────────────────────────────────────

def run_z3_tuning(
    verify_target: str,
    method_name: str,
    log_lines: list,
    *,
    base_timeout: int,
    wall_vc_factor: int,
    wall_add_s: int,
    wall_min_s: int,
) -> dict:
    """Try all 7 Z3 strategies. Return outcome dict."""
    for strat in Z3_STRATEGIES:
        vtl = _extract_verification_time_limit(strat["args"], base_timeout)
        with tempfile.TemporaryDirectory(prefix="ddiag_z3_") as tdir:
            r = run_dafny_filter(
                verify_target,
                method_name,
                strat["args"],
                wall_timeout=_wall_timeout_s(
                    verification_time_limit_s=vtl,
                    method_time_limit_multiplier_hint=1,
                    vc_factor=wall_vc_factor,
                    add_s=wall_add_s,
                    min_s=wall_min_s,
                ),
                log_dir=tdir,
            )
        resolved = method_resolved(r, method_name)
        log_lines.append(
            f"  z3/{strat['name']}: exit={r['exit_code']} "
            f"passed={r.get('passed_count',0)} failed={r.get('failed_count',0)} "
            f"to={r['timed_out_method']} elapsed={r['elapsed_s']}s "
            f"-> {'RESOLVED' if resolved else 'FAIL'}"
        )
        if resolved:
            return {
                "final_status": "resolved",
                "strategy": strat["name"],
                "total_rounds": Z3_STRATEGIES.index(strat) + 1,
                "introduced_new_errors": False,
                "details": r,
            }
    return {
        "final_status": "unresolved",
        "strategy": "none",
        "total_rounds": len(Z3_STRATEGIES),
        "introduced_new_errors": False,
    }

# ── Rule repair ───────────────────────────────────────────────────────────

def run_rule_repair(project: str, actual_file_abs: str, method_name: str,
                    log_lines: list, max_rounds: int = 3,
                    verification_timeout: int = 3,
                    orig_outcome: str = "TimedOut",
                    wall_vc_factor: int = 15,
                    wall_add_s: int = 30,
                    wall_min_s: int = 60) -> dict:
    """
    Rule-based repair on a real project sample.

    Fast path: extracts source-level features ONLY (no full-file Phase 1 verify,
    which would timeout on all methods in the file).  Uses --filter-symbol for
    repair validation rounds instead.

    Copies the full project to a temp dir so patches to the target file don't
    affect the original.
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from dafnydiag.verifier import DafnyVerifier, MethodVerificationResult, FileVerificationResult
    from dafnydiag.extractor import MultiLayerFeatureExtractor
    from dafnydiag.diagnoser import TimeoutDiagnoser
    from dafnydiag.suggester import AnnotationSuggester
    from dafnydiag.validator import SuggestionValidator

    # ── Setup temp project copy ──
    project_root = os.path.abspath(PROJECT_ROOTS[project])
    tmpdir = tempfile.mkdtemp(prefix=f"ddiag_{project}_")
    try:
        tmp_project = os.path.join(tmpdir, project)
        # Speed: hardlink the project tree when possible, then "break" the
        # target file's hardlink before editing so we never modify originals.
        try:
            shutil.copytree(project_root, tmp_project, copy_function=os.link)
        except Exception:
            shutil.copytree(project_root, tmp_project)

        file_rel_to_root = os.path.relpath(actual_file_abs, project_root)
        tmp_file = os.path.join(tmp_project, file_rel_to_root)

        # Break hardlink for the file we will edit (if copytree used hardlinks)
        try:
            st = os.stat(tmp_file)
            if st.st_nlink > 1:
                tmp_copy = tmp_file + ".ddiag_copy"
                shutil.copy2(tmp_file, tmp_copy)
                os.replace(tmp_copy, tmp_file)
        except FileNotFoundError:
            pass

        if project == "dafny-vmc":
            tmp_verify_target = os.path.join(tmp_project, "dfyconfig.toml")
        else:
            tmp_verify_target = tmp_file

        # ── Fast Phase 2: source-only feature extraction ──
        # Avoids running full-file `dafny verify` (which would time out on every method).
        # Creates a stub MethodVerificationResult from the known CSV outcome.
        extractor = MultiLayerFeatureExtractor()
        diagnoser = TimeoutDiagnoser()
        suggester = AnnotationSuggester(llm_client=None, safe_timeout_structuring=True)
        verifier  = DafnyVerifier(timeout_seconds=verification_timeout)
        validator = SuggestionValidator(verifier)

        # Stub Phase 1 result (source-level features are all we need for diagnosis)
        stub_method = MethodVerificationResult(
            method_name=method_name,
            dfy_file=tmp_file,
            line=0,
            vc_type="correctness",
            outcome=orig_outcome,
            duration_ms=0,
            resource_count=0,
        )
        stub_file_result = FileVerificationResult(
            dfy_file=tmp_file,
            total_verified=0,
            total_errors=1,
            total_out_of_resource=0,
            elapsed_ms=0,
            exit_code=4,
            dafny_version="4.11.0",
            methods=[stub_method],
            output_dir=tmpdir,
        )

        # Phase 2: extract features (source-layer primary; log/boogie/smt2 will be empty)
        feats = extractor.extract_all(tmp_file, stub_method, stub_file_result)

        # ── Phase 3: diagnose ──
        diags = diagnoser.diagnose(feats)
        if not diags:
            log_lines.append(f"  [warn] no diagnosis produced; skipping repair")
            return {
                "final_status": "skipped",
                "strategy": "no_diagnosis",
                "total_rounds": 0,
                "introduced_new_errors": False,
                "per_round": [],
                "diagnosis": "unknown",
                "confidence": 0.0,
                "evidence": [],
            }

        top_diag = diags[0]
        log_lines.append(
            f"  diagnosis: {top_diag.category} (conf={top_diag.confidence:.2f}) "
            f"evidence={top_diag.evidence[:2]}"
        )

        # ── Phase 4: suggest ──
        suggestion_results = [suggester.suggest(d, feats) for d in diags[:2]]
        all_suggestions = []
        for sr in suggestion_results:
            all_suggestions.extend(sr.suggestions)

        # Strategy 4: reorder suggestions by category-appropriate priority
        _STRATEGY_MAP = {
            "missing_loop_invariant": ["add_method_attribute", "add_invariant", "add_assert_decompose", "add_assert"],
            "missing_trigger":        ["add_method_attribute", "add_trigger", "add_assert"],
            "complex_bitvector":      ["add_method_attribute", "add_assert_decompose", "add_lemma_call", "add_assert"],
            "missing_lemma":          ["add_method_attribute", "add_lemma_call", "add_assert_decompose", "add_lemma"],
            "nonlinear_arithmetic":   ["add_method_attribute", "add_assert_decompose", "add_assert", "add_lemma_call"],
        }
        _order = _STRATEGY_MAP.get(top_diag.category, [])
        if _order:
            def _key(s):
                try:
                    return _order.index(s.suggestion_type)
                except ValueError:
                    return len(_order)
            all_suggestions = sorted(all_suggestions, key=_key)

        if not all_suggestions:
            log_lines.append(f"  [warn] no suggestions generated")
            return {
                "final_status": "skipped",
                "strategy": "no_suggestions",
                "total_rounds": 0,
                "introduced_new_errors": False,
                "per_round": [],
                "diagnosis": top_diag.category,
                "confidence": top_diag.confidence,
                "evidence": top_diag.evidence,
            }

        # ── Phase 5: iterative repair ──
        per_round = []
        current_file = tmp_file
        final_status = "unresolved"
        introduced_new_errors = False
        method_multiplier_hint = 1

        for round_num in range(1, max_rounds + 1):
            # Apply suggestion to current file
            with open(current_file, encoding="utf-8") as f:
                src_before = f.read()

            suggestion = all_suggestions[min(round_num - 1, len(all_suggestions) - 1)]
            modified_src = validator._insert_annotation(src_before, method_name, suggestion)

            if modified_src is None or modified_src == src_before:
                log_lines.append(f"  round {round_num}: annotation insertion failed/no-op")
                per_round.append({
                    "round": round_num,
                    "suggestion_type": suggestion.suggestion_type,
                    "applied": False,
                    "result": "apply_failed",
                    "exit_code": None,
                    "timed_out": None,
                    "elapsed_s": 0,
                    "inserted_snippet": "",
                })
                break

            with open(current_file, "w", encoding="utf-8") as f:
                f.write(modified_src)

            parsed_mul = _parse_time_limit_multiplier(suggestion.code or "")
            if parsed_mul is not None and parsed_mul > method_multiplier_hint:
                method_multiplier_hint = parsed_mul

            # Verify with filter-symbol
            with tempfile.TemporaryDirectory(prefix="ddiag_rule_") as tdir:
                r = run_dafny_filter(
                    tmp_verify_target,
                    method_name,
                    [f"--verification-time-limit:{verification_timeout}"],
                    wall_timeout=_wall_timeout_s(
                        verification_time_limit_s=verification_timeout,
                        method_time_limit_multiplier_hint=method_multiplier_hint,
                        vc_factor=wall_vc_factor,
                        add_s=wall_add_s,
                        min_s=wall_min_s,
                    ),
                    log_dir=tdir,
                )

            resolved = method_resolved(r, method_name)
            spec_err = r.get("spec_error", False)

            # Extract what was inserted (diff snippet)
            added_lines = []
            for old, new in zip(src_before.splitlines(), modified_src.splitlines()):
                if old != new:
                    added_lines.append(f"  -{old.strip()}")
                    added_lines.append(f"  +{new.strip()}")
            new_lines = modified_src.splitlines()
            old_lines = src_before.splitlines()
            extra = new_lines[len(old_lines):]
            if extra:
                added_lines.extend([f"  +{l.strip()}" for l in extra[:3]])
            snippet = "; ".join(added_lines[:4]) or f"[{suggestion.suggestion_type}]"

            per_round.append({
                "round": round_num,
                "suggestion_type": suggestion.suggestion_type,
                "applied": True,
                "result": "resolved" if resolved else ("spec_error" if spec_err else "still_failed"),
                "exit_code": r["exit_code"],
                "timed_out": r["timed_out_method"],
                "elapsed_s": r["elapsed_s"],
                "inserted_snippet": snippet[:200],
            })

            log_lines.append(
                f"  round {round_num} [{suggestion.suggestion_type}]: "
                f"exit={r['exit_code']} to={r['timed_out_method']} "
                f"elapsed={r['elapsed_s']}s -> "
                f"{'RESOLVED' if resolved else ('SPEC_ERROR' if spec_err else 'FAIL')}"
            )

            if resolved:
                final_status = "resolved"
                break

            if spec_err and round_num == 1:
                # Quick failure after annotation: likely spec error
                final_status = "spec_error"
                break

            # Check if new errors were introduced (methods that previously passed now fail)
            if r["error_count"] > 0 and not r["timed_out_method"]:
                # Might have broken something else — flag but continue
                introduced_new_errors = True

        return {
            "final_status": final_status,
            "strategy": "rule_suggestions",
            "total_rounds": len(per_round),
            "introduced_new_errors": introduced_new_errors,
            "per_round": per_round,
            "diagnosis": top_diag.category,
            "confidence": top_diag.confidence,
            "evidence": top_diag.evidence[:3],
        }

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RQ2 evaluation on real project samples")
    parser.add_argument("--samples",     default="results/real_failures.csv")
    parser.add_argument("--annotations", default="dataset/real_annotations.csv",
                        help="CSV with manual_diagnosis per sample")
    parser.add_argument("--output-dir",  default="results")
    parser.add_argument("--timeout",     type=int, default=3,
                        help="Verification timeout per round (seconds)")
    parser.add_argument("--wall-vc-factor", type=int, default=15,
                        help="Wall-time cap heuristic: allow ~N assertion batches at full time limit.")
    parser.add_argument("--wall-add-s", type=int, default=30,
                        help="Wall-time cap additive seconds.")
    parser.add_argument("--wall-min-s", type=int, default=60,
                        help="Wall-time cap minimum seconds.")
    parser.add_argument("--max-rounds",  type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit number of samples (for testing)")
    parser.add_argument("--resume",      action="store_true",
                        help="Skip samples already in per-sample audit CSV")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_path    = os.path.join(args.output_dir, "rq2_real_projects_run.log")
    audit_path  = os.path.join(args.output_dir, "rq2_real_projects_per_sample_audit.csv")
    sys_path    = os.path.join(args.output_dir, "rq2_real_projects_system_comparison.csv")
    cat_path    = os.path.join(args.output_dir, "rq2_real_projects_per_category.csv")

    # Load samples
    with open(args.samples, newline="") as f:
        samples = list(csv.DictReader(f))

    # Load annotations (manual_diagnosis)
    ann_map = {}  # (project, relative_path, method_name) -> manual_diagnosis
    if os.path.exists(args.annotations):
        with open(args.annotations, newline="") as f:
            for row in csv.DictReader(f):
                key = (row["project"], row["relative_path"], row["method_name"])
                ann_map[key] = row.get("manual_diagnosis", "N/A")

    # Resume: load already-processed sample IDs
    # Do NOT mark filter_no_match skips as done — they should be retried with the fix.
    done_ids = set()
    if args.resume and os.path.exists(audit_path):
        with open(audit_path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("z3_status") == "skipped" and row.get("z3_strategy") == "filter_no_match":
                    continue  # retry these
                done_ids.add(row["id"])

    if args.max_samples:
        samples = samples[:args.max_samples]

    log_lines_global = []
    timestamp = datetime.now().isoformat()
    log_lines_global.append(f"# RQ2 Real Projects Eval — {timestamp}")
    log_lines_global.append(f"# Samples: {len(samples)} | timeout: {args.timeout}s | max_rounds: {args.max_rounds}")
    log_lines_global.append(f"# wall_cap: vc_factor={args.wall_vc_factor} add_s={args.wall_add_s} min_s={args.wall_min_s}")
    log_lines_global.append("")

    # Build Z3-tuning strategies relative to the evaluation timeout.
    # This avoids evaluating at a different default than collection.
    global Z3_STRATEGIES
    Z3_STRATEGIES = build_z3_strategies(args.timeout)

    # Preload existing audit rows when resuming (preserve previously done results).
    # Exclude filter_no_match skips — those will be re-run with the fix.
    audit_rows = []
    if args.resume and os.path.exists(audit_path):
        with open(audit_path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("z3_status") == "skipped" and row.get("z3_strategy") == "filter_no_match":
                    continue
                audit_rows.append(row)
    z3_results = {}   # sample_id -> outcome dict
    rule_results = {} # sample_id -> outcome dict

    total = len(samples)
    for idx, s in enumerate(samples):
        sid   = s["id"]
        proj  = s["project"]
        rel   = s["relative_path"]
        meth  = s["method_name"]
        orig_outcome = s["outcome"]

        if args.resume and sid in done_ids:
            print(f"[{idx+1:2d}/{total}] {rel}/{meth} — SKIP (already done)")
            continue

        # Resolve file path
        actual_file = resolve_actual_file(proj, rel)
        verify_target = resolve_verify_target(proj, actual_file) if actual_file else None
        manual_diag = ann_map.get((proj, rel, meth), "N/A")

        log_lines = []
        log_lines.append(f"\n[{idx+1}/{total}] {proj}/{rel} / {meth}  orig={orig_outcome}  manual_diag={manual_diag}")

        if actual_file is None:
            print(f"[{idx+1:2d}/{total}] SKIP (file not found): {proj}/{rel}")
            log_lines.append(f"  ERROR: file not resolved — skipping")
            log_lines_global.extend(log_lines)

            row = _make_audit_row(
                sid, proj, rel, meth, orig_outcome, manual_diag,
                z3={"final_status": "skipped", "strategy": "file_not_found", "total_rounds": 0, "introduced_new_errors": False},
                rule={"final_status": "skipped", "strategy": "file_not_found", "total_rounds": 0, "introduced_new_errors": False,
                      "per_round": [], "diagnosis": "N/A", "confidence": 0, "evidence": []},
                note="file path could not be resolved"
            )
            audit_rows.append(row)
            z3_results[sid]   = row
            rule_results[sid] = row
            continue

        print(f"[{idx+1:2d}/{total}] {proj}/{rel} / {meth}")

        # ── Pre-check: is the target symbol reproduced as failing? ──
        # We evaluate at args.timeout seconds. If the symbol does not match any
        # test rows, we skip to avoid false "passes" due to filter mismatch.
        with tempfile.TemporaryDirectory(prefix="ddiag_base_") as tdir:
            pre_r = run_dafny_filter(
                verify_target,
                meth,
                [f"--verification-time-limit:{args.timeout}"],
                wall_timeout=_wall_timeout_s(
                    verification_time_limit_s=args.timeout,
                    method_time_limit_multiplier_hint=1,
                    vc_factor=args.wall_vc_factor,
                    add_s=args.wall_add_s,
                    min_s=args.wall_min_s,
                ),
                log_dir=tdir,
            )

        if not pre_r.get("matched_any", False):
            print(f"         SKIP (filter_no_match) at {args.timeout}s")
            log_lines.append(
                f"  pre-check: filter_no_match (no CSV rows for method '{meth}')"
            )
            row = _make_audit_row(
                sid, proj, rel, meth, orig_outcome, manual_diag,
                z3={"final_status": "skipped", "strategy": "filter_no_match", "total_rounds": 0, "introduced_new_errors": False},
                rule={"final_status": "skipped", "strategy": "filter_no_match", "total_rounds": 0, "introduced_new_errors": False,
                      "per_round": [], "diagnosis": "N/A", "confidence": 0, "evidence": []},
                note="filter-symbol did not match any test rows"
            )
            audit_rows.append(row)
            log_lines_global.extend(log_lines)
            _write_audit(audit_path, audit_rows)
            continue

        pre_passing = method_resolved(pre_r, meth)
        log_lines.append(
            f"  pre-check (baseline {args.timeout}s): exit={pre_r['exit_code']} "
            f"to={pre_r['timed_out_method']} failed={pre_r.get('failed_count',0)} → "
            f"{'ALREADY_PASSING' if pre_passing else 'still_failing'}"
        )

        if pre_passing:
            # Method already passes at eval timeout — not a genuine repair case
            print(f"         ALREADY_PASSING at {args.timeout}s")
            already_pass_outcome = {
                "final_status": "already_passing",
                "strategy": f"baseline_{args.timeout}s",
                "total_rounds": 0,
                "introduced_new_errors": False,
            }
            row = _make_audit_row(
                sid, proj, rel, meth, orig_outcome, manual_diag,
                z3=already_pass_outcome,
                rule=dict(already_pass_outcome, per_round=[], diagnosis="N/A",
                          confidence=0, evidence=[]),
                note=f"method already passes at {args.timeout}s evaluation timeout"
            )
            audit_rows.append(row)
            log_lines_global.extend(log_lines)
            _write_audit(audit_path, audit_rows)
            continue

        # ── Z3 tuning ──
        log_lines.append(f"  Z3-tuning ({len(Z3_STRATEGIES)} strategies)...")
        z3_out = run_z3_tuning(
            verify_target, meth, log_lines,
            base_timeout=args.timeout,
            wall_vc_factor=args.wall_vc_factor,
            wall_add_s=args.wall_add_s,
            wall_min_s=args.wall_min_s,
        )
        print(f"         z3  -> {z3_out['final_status']}"
              + (f" [{z3_out['strategy']}]" if z3_out['final_status']=='resolved' else ""))

        # ── Rule repair ──
        # Skip rule repair for 'Failed' samples: those have assertion errors
        # (not timeouts), so syntactic annotation patches cannot fix them and
        # frequently introduce new errors (25% new_error_rate observed).
        if orig_outcome == "Failed":
            log_lines.append("  Rule-repair: skipped (orig_outcome=Failed — assertion error, not timeout)")
            rule_out = {
                "final_status": "skipped_failed",
                "strategy": "none",
                "total_rounds": 0,
                "introduced_new_errors": False,
                "per_round": [],
                "diagnosis": "N/A",
                "confidence": 0,
                "evidence": [],
            }
            print("         rule -> skipped (Failed sample)")
        else:
            log_lines.append(f"  Rule-repair (max {args.max_rounds} rounds)...")
            rule_out = run_rule_repair(
                proj, actual_file, meth, log_lines,
                max_rounds=args.max_rounds,
                verification_timeout=args.timeout,
                orig_outcome=orig_outcome,
                wall_vc_factor=args.wall_vc_factor,
                wall_add_s=args.wall_add_s,
                wall_min_s=args.wall_min_s,
            )
            print(f"         rule -> {rule_out['final_status']} "
                  f"({rule_out['total_rounds']}rnd) diag={rule_out.get('diagnosis','?')}")

        log_lines_global.extend(log_lines)

        row = _make_audit_row(
            sid, proj, rel, meth, orig_outcome, manual_diag,
            z3=z3_out, rule=rule_out, note=""
        )
        audit_rows.append(row)
        z3_results[sid]   = z3_out
        rule_results[sid] = rule_out

        # Write audit incrementally
        _write_audit(audit_path, audit_rows)

    # ── Write log ──
    with open(log_path, "w") as f:
        f.write("\n".join(log_lines_global))
    print(f"\nLog written: {log_path}")

    # ── Compute aggregate metrics ──
    # Only include non-skipped rows
    valid = [r for r in audit_rows if r["z3_status"] != "skipped"]

    # System comparison
    sys_rows = _compute_system_comparison(valid)
    with open(sys_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sys_rows[0].keys()))
        w.writeheader(); w.writerows(sys_rows)
    print(f"System comparison: {sys_path}")

    # Per-category
    cat_rows = _compute_per_category(valid)
    with open(cat_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cat_rows[0].keys()))
        w.writeheader(); w.writerows(cat_rows)
    print(f"Per-category: {cat_path}")

    # ── Print summary ──
    print("\n" + "="*65)
    print("=== SUMMARY (REAL PROJECTS — all numbers from dafny verify) ===")
    print("="*65)
    for row in sys_rows:
        print(f"\n  {row['system']}:")
        print(f"    Fix rate:           {row['fix_rate']}  ({row['n_resolved']}/{row['n_samples']})")
        print(f"    Already passing:    {row['n_already_passing']}")
        print(f"    Spec-error rate:    {row['spec_error_rate']}")
        print(f"    New-error rate:     {row['new_error_rate']}")
        print(f"    Skipped:            {row['n_skipped']}")
        if row['system'] == 'rule_only':
            print(f"    Avg rounds (fixed): {row['avg_rounds_fixed']}")
    print(f"\nOutputs:")
    print(f"  {sys_path}")
    print(f"  {cat_path}")
    print(f"  {audit_path}")
    print(f"  {log_path}")


def _make_audit_row(sid, proj, rel, meth, orig_outcome, manual_diag,
                    z3, rule, note):
    per_round = rule.get("per_round", [])
    round_summaries = " | ".join(
        f"r{r['round']}:{r['suggestion_type']}→{r['result']}"
        for r in per_round
    ) or "—"

    return {
        "id":               sid,
        "project":          proj,
        "relative_path":    rel,
        "method_name":      meth,
        "original_outcome": orig_outcome,
        "manual_diagnosis": manual_diag,
        "auto_diagnosis":   rule.get("diagnosis", "N/A"),
        "auto_confidence":  round(rule.get("confidence", 0.0), 3),
        "z3_status":        z3["final_status"],
        "z3_strategy":      z3.get("strategy", ""),
        "rule_status":      rule["final_status"],
        "rule_rounds":      rule["total_rounds"],
        "rule_new_errors":  rule.get("introduced_new_errors", False),
        "rule_round_detail": round_summaries,
        "note":             note,
    }


def _write_audit(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _compute_system_comparison(valid_rows):
    systems = {"z3_tuning": "z3_status", "rule_only": "rule_status"}
    result = []
    for sys_name, status_col in systems.items():
        n = len(valid_rows)
        n_already    = sum(1 for r in valid_rows if r[status_col] == "already_passing")
        n_resolved   = sum(1 for r in valid_rows if r[status_col] == "resolved")
        n_spec_err   = sum(1 for r in valid_rows if r[status_col] == "spec_error")
        # 'skipped' covers both filter-symbol misses and rule skips for Failed samples
        n_skipped    = sum(1 for r in valid_rows
                          if r[status_col] in ("skipped", "skipped_failed"))
        n_new_err    = sum(
            1 for r in valid_rows
            if sys_name == "rule_only"
            and r["rule_status"] not in ("skipped", "skipped_failed", "already_passing")
            and bool(r.get("rule_new_errors"))
        )
        # Denominator: exclude already_passing and skipped (not repair candidates)
        fix_denom_raw = n - n_skipped - n_already
        fix_denom    = fix_denom_raw if fix_denom_raw > 0 else 0

        rounds_fixed = [int(r["rule_rounds"]) for r in valid_rows
                        if sys_name == "rule_only" and r["rule_status"] == "resolved"]
        avg_rounds   = round(sum(rounds_fixed)/len(rounds_fixed), 2) if rounds_fixed else 0.0

        result.append({
            "system":              sys_name,
            "n_samples":           n,
            "n_already_passing":   n_already,
            "n_resolved":          n_resolved,
            "n_spec_error":        n_spec_err,
            "n_skipped":           n_skipped,
            "n_repair_candidates": fix_denom,
            "fix_rate":            f"{(n_resolved/fix_denom):.1%}" if fix_denom else "N/A",
            "spec_error_rate":     f"{(n_spec_err/fix_denom):.1%}" if fix_denom else "N/A",
            "new_error_rate":      f"{(n_new_err/fix_denom):.1%}" if fix_denom else "N/A",
            "avg_rounds_fixed": avg_rounds,
        })
    return result


def _compute_per_category(valid_rows):
    from collections import defaultdict
    cats = defaultdict(lambda: {
        "z3_resolved": 0, "rule_resolved": 0,
        "rule_spec_error": 0,
        "n_samples": 0,
        "n_candidates": 0,
    })
    for r in valid_rows:
        cat = r["manual_diagnosis"] or "N/A"
        cats[cat]["n_samples"] += 1
        if r["z3_status"] not in ("skipped", "already_passing"):
            cats[cat]["n_candidates"] += 1
        if r["z3_status"] == "resolved":
            cats[cat]["z3_resolved"] += 1
        if r["rule_status"] == "resolved":
            cats[cat]["rule_resolved"] += 1
        if r["rule_status"] == "spec_error":
            cats[cat]["rule_spec_error"] += 1

    rows = []
    for cat in sorted(cats):
        m = cats[cat]
        denom = m["n_candidates"]
        rows.append({
            "category":         cat,
            "n_samples":        m["n_samples"],
            "n_candidates":     m["n_candidates"],
            "z3_resolved":      m["z3_resolved"],
            "z3_fix_rate":      f"{(m['z3_resolved']/denom):.1%}" if denom else "N/A",
            "rule_resolved":    m["rule_resolved"],
            "rule_fix_rate":    f"{(m['rule_resolved']/denom):.1%}" if denom else "N/A",
            "rule_spec_error":  m["rule_spec_error"],
        })
    return rows


if __name__ == "__main__":
    main()
