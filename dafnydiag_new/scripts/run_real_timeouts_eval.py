#!/usr/bin/env python3
"""
scripts/run_real_timeouts_eval.py

RQ2 evaluation on REAL TimedOut/OutOfResource samples.

Input dataset (TimedOut/OOR only):
  results/real_timeouts_merged.csv

Systems (same evaluation timeout per sample):
  1) z3_tuning
  2) rule_only
  3) llm_direct      (placeholder when --llm=none; implemented in Step B)
  4) dafnydiag_full  (placeholder when --llm=none; implemented in Step B)

Primary metric (paper wording):
  TimedOut/OutOfResource -> Passed  (resolved)

All numbers must come from on-disk Dafny runs:
  per-sample logs saved under results/rq2_timeouts_cases/

This script is intentionally conservative and traceable:
  - "resolved" requires matched CSV test rows for the *target method*
    (prefer method_qual exact match), and no Failed/TimedOut/OutOfResource rows.
  - For *.toml projects, use: --filter-position <relative_path> + --filter-symbol:<suffix>.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional


_TIMEOUT_STDOUT_RE = re.compile(r"Verification of '([^']+)' timed out", re.IGNORECASE)
_OOR_STDOUT_RE = re.compile(r"Verification of '([^']+)'[^'\n]*out of resource", re.IGNORECASE)

def _parse_time_limit_multiplier(code: str) -> Optional[int]:
    """
    Best-effort parse for `{:timeLimitMultiplier k}` from a suggestion/code snippet.
    Returns the maximum k found, or None.
    """
    nums = []
    for m in re.finditer(r"\btimeLimitMultiplier\s+(\d+)\b", code or ""):
        try:
            nums.append(int(m.group(1)))
        except Exception:
            pass
    return max(nums) if nums else None


def _extract_verification_time_limit(extra_args: list[str], default: int) -> int:
    """
    Extract --verification-time-limit from CLI args (supports : / = / space forms).
    Returns default if not found or unparsable.
    """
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

    Note: Dafny's `--verification-time-limit` is PER assertion batch, so total
    verification wall time can exceed the per-batch limit. When we add
    `{:vcs_split_on_every_assert}` and `{:timeLimitMultiplier k}`, this grows
    further. This cap should be large enough that it doesn't accidentally become
    the limiting factor for "timeout" outcomes.
    """
    vtl = max(0, int(verification_time_limit_s))
    mul = max(1, int(method_time_limit_multiplier_hint))
    # Heuristic: allow ~vc_factor batches at full time limit (+ fixed overhead).
    return max(int(min_s), int(vtl * vc_factor * mul + add_s))


def _read_csv_rows(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _append_audit(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            w.writeheader()
        w.writerows(rows)


def _method_suffix(qual: str) -> str:
    qual = (qual or "").strip()
    qual = qual.rsplit(".", 1)[-1]
    return qual.strip()


def _display_to_method_qual(display: str) -> str:
    """
    Normalize Dafny CSV display name into a qualified method name.

    Examples:
      "Bank.Bank.Transfer (correctness)" -> "Bank.Bank.Transfer"
      "LittleEndianNat.LemmaSeqAdd (correctness) (assertion batch 15)" -> "LittleEndianNat.LemmaSeqAdd"
    """
    raw = (display or "").strip()
    if not raw:
        return ""
    # Strip known VC suffix and isolate-assertions suffix.
    raw = re.sub(r"\(\s*(correctness|well-formedness)\s*\)", " ", raw)
    raw = re.sub(r"\(\s*assertion\s+batch\s+\d+\s*\)", " ", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def _normalize_outcome(raw: str) -> str:
    o = (raw or "").strip()
    if o in ("Passed", "Valid"):
        return "Passed"
    if o in ("TimedOut", "Timeout"):
        return "TimedOut"
    if o in ("OutOfResource", "OutOfResources"):
        return "OutOfResource"
    return "Failed"


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """
    Wilson score 95% CI for a binomial proportion.
    Returns (low, high) in [0,1]. When n=0, returns (0,0).
    """
    if n <= 0:
        return 0.0, 0.0
    z = 1.96
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2 * n)) / denom
    half = (z / denom) * ((phat * (1 - phat) / n) + (z * z) / (4 * n * n)) ** 0.5
    return max(0.0, center - half), min(1.0, center + half)


def build_z3_strategies(base_timeout: int) -> list[dict]:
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


def _infer_project_root(project: str, dfy_file: str, verify_target: str) -> Optional[str]:
    """
    Infer project root directory under benchmarks/real_projects/<project>.
    Used to build a temp copy for rule-only repairs.
    """
    candidates = [verify_target, dfy_file]
    for c in candidates:
        if not c:
            continue
        p = Path(os.path.abspath(c))
        for parent in [p] + list(p.parents):
            if parent.name == project:
                return str(parent)
    # Fallback: search by substring
    marker = os.path.join("benchmarks", "real_projects", project)
    for c in candidates:
        if not c:
            continue
        ap = os.path.abspath(c)
        idx = ap.find(marker)
        if idx >= 0:
            return ap[: idx + len(marker)]
    return None


class DafnyRunResult:
    def __init__(self, d: dict):
        self.d = d

    def get(self, k: str, default=None):
        return self.d.get(k, default)


def run_dafny_filtered(
    *,
    target: str,
    filter_position: str,
    method_name: str,
    method_qual: str,
    extra_args: list[str],
    out_dir: str,
    cores: int,
    wall_timeout: int,
) -> DafnyRunResult:
    """
    Run dafny verify with --filter-symbol + optional --filter-position and save logs.
    Matching is done against CSV logs, preferring exact method_qual match.
    """
    os.makedirs(out_dir, exist_ok=True)
    target = os.path.abspath(target)
    csv_path = os.path.join(out_dir, "results.csv")
    txt_path = os.path.join(out_dir, "results.txt")
    stdout_path = os.path.join(out_dir, "stdout.txt")
    stderr_path = os.path.join(out_dir, "stderr.txt")
    cmd_path = os.path.join(out_dir, "cmd.txt")
    meta_path = os.path.join(out_dir, "meta.json")

    method_suffix = _method_suffix(method_name)
    # Dafny's `--filter-symbol` matches by substring. A trailing "." is not
    # reliable across projects (can lead to filter_no_match), so we filter by
    # the method suffix only and rely on CSV matching to pick the right row.
    filter_sym = method_suffix

    cmd = ["dafny", "verify", "--allow-warnings", f"--cores:{cores}"]
    if filter_position:
        cmd += ["--filter-position", filter_position]
    cmd += [f"--filter-symbol:{filter_sym}"]
    cmd += ["--log-format", f"csv;LogFileName={csv_path}",
            "--log-format", f"text;LogFileName={txt_path}"]
    cmd += extra_args
    cmd += [target]

    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=wall_timeout)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        stdout = ""
        stderr = "wall-clock timeout"
        exit_code = -1
    elapsed_s = round(time.time() - t0, 2)

    Path(stdout_path).write_text(stdout, encoding="utf-8", errors="ignore")
    Path(stderr_path).write_text(stderr, encoding="utf-8", errors="ignore")
    Path(cmd_path).write_text(" ".join(cmd) + "\n", encoding="utf-8")

    # Parse CSV rows
    rows = []
    if os.path.exists(csv_path):
        try:
            rows = _read_csv_rows(csv_path)
        except Exception:
            rows = []

    matched_rows = []
    matched_any = False
    if rows:
        if method_qual:
            for r in rows:
                disp = (r.get("TestResult.DisplayName") or "").strip()
                if not disp:
                    continue
                if _display_to_method_qual(disp) == method_qual:
                    matched_rows.append(r)
        # Fallback: suffix-based match (less reliable)
        if not matched_rows:
            for r in rows:
                disp = (r.get("TestResult.DisplayName") or "").strip()
                if not disp:
                    continue
                if _method_suffix(_display_to_method_qual(disp)) == method_suffix:
                    matched_rows.append(r)

        matched_any = len(matched_rows) > 0

    passed = sum(1 for r in matched_rows if _normalize_outcome(r.get("TestResult.Outcome")) == "Passed")
    failed = sum(1 for r in matched_rows if _normalize_outcome(r.get("TestResult.Outcome")) == "Failed")
    timed = sum(1 for r in matched_rows if _normalize_outcome(r.get("TestResult.Outcome")) in ("TimedOut", "OutOfResource"))

    combined = stdout + "\n" + stderr
    stdout_to = {m.group(1).strip() for m in _TIMEOUT_STDOUT_RE.finditer(combined)}
    stdout_oor = {m.group(1).strip() for m in _OOR_STDOUT_RE.finditer(combined)}

    timed_from_stdout = False
    oor_from_stdout = False
    if method_qual:
        timed_from_stdout = method_qual in stdout_to
        oor_from_stdout = method_qual in stdout_oor
    else:
        timed_from_stdout = any(_method_suffix(n) == method_suffix for n in stdout_to)
        oor_from_stdout = any(_method_suffix(n) == method_suffix for n in stdout_oor)

    # Dafny 4.x often records timeout/OOR as Failed in CSV. Override to avoid spec-error misclassification.
    # Also: when method times out but CSV is empty (parse error or early exit), stdout match counts as matched.
    if timed_from_stdout or oor_from_stdout:
        matched_any = True
        if timed == 0:
            timed = 1
            failed = 0

    resolved = matched_any and (failed == 0) and (timed == 0) and (passed > 0)

    # Quick failure heuristic: matched, no timeout, has failure, finished quickly.
    spec_error = (matched_any and timed == 0 and failed > 0 and elapsed_s < 2.5)

    meta = {
        "timestamp": datetime.now().isoformat(),
        "target": target,
        "filter_position": filter_position,
        "method_name": method_name,
        "method_qual": method_qual,
        "cmd": cmd,
        "exit_code": exit_code,
        "elapsed_s": elapsed_s,
        "matched_rows": len(matched_rows),
        "passed": passed,
        "failed": failed,
        "timed_out": timed,
        "timed_out_from_stdout": bool(timed_from_stdout),
        "oor_from_stdout": bool(oor_from_stdout),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return DafnyRunResult({
        "exit_code": exit_code,
        "elapsed_s": elapsed_s,
        "matched_any": matched_any,
        "matched_rows": len(matched_rows),
        "passed_count": passed,
        "failed_count": failed,
        "timed_out_count": timed,
        "resolved": resolved,
        "spec_error": spec_error,
        "out_dir": os.path.abspath(out_dir),
        "stdout_path": os.path.abspath(stdout_path),
        "stderr_path": os.path.abspath(stderr_path),
        "results_csv_path": os.path.abspath(csv_path),
        "results_txt_path": os.path.abspath(txt_path),
        "meta_path": os.path.abspath(meta_path),
        "cmd_path": os.path.abspath(cmd_path),
    })


def run_z3_tuning_for_sample(
    *,
    base_timeout: int,
    target: str,
    filter_position: str,
    method_name: str,
    method_qual: str,
    out_dir: str,
    cores: int,
    wall_vc_factor: int,
    wall_add_s: int,
    wall_min_s: int,
    log_lines: list[str],
) -> dict:
    strategies = build_z3_strategies(base_timeout)
    attempts = []
    for strat in strategies:
        strat_dir = os.path.join(out_dir, strat["name"])
        vtl = _extract_verification_time_limit(strat["args"], base_timeout)
        r = run_dafny_filtered(
            target=target,
            filter_position=filter_position,
            method_name=method_name,
            method_qual=method_qual,
            extra_args=strat["args"],
            out_dir=strat_dir,
            cores=cores,
            wall_timeout=_wall_timeout_s(
                verification_time_limit_s=vtl,
                method_time_limit_multiplier_hint=1,
                vc_factor=wall_vc_factor,
                add_s=wall_add_s,
                min_s=wall_min_s,
            ),
        )
        attempts.append({
            "strategy": strat["name"],
            "resolved": bool(r.get("resolved")),
            "matched_rows": int(r.get("matched_rows", 0)),
            "passed": int(r.get("passed_count", 0)),
            "failed": int(r.get("failed_count", 0)),
            "timed": int(r.get("timed_out_count", 0)),
            "elapsed_s": float(r.get("elapsed_s", 0.0)),
            "out_dir": r.get("out_dir", ""),
        })
        log_lines.append(
            f"  z3/{strat['name']}: matched={r.get('matched_rows',0)} "
            f"passed={r.get('passed_count',0)} failed={r.get('failed_count',0)} "
            f"to={r.get('timed_out_count',0)} elapsed={r.get('elapsed_s',0)}s "
            f"-> {'RESOLVED' if r.get('resolved') else 'FAIL'}"
        )
        if r.get("resolved"):
            return {
                "final_status": "resolved",
                "strategy": strat["name"],
                "total_rounds": len(attempts),
                "attempts": attempts,
                "introduced_new_errors": False,
            }
        if not r.get("matched_any", True):
            # Treat this as filter mismatch (skip the whole system for this sample).
            return {
                "final_status": "skipped",
                "strategy": "filter_no_match",
                "total_rounds": len(attempts),
                "attempts": attempts,
                "introduced_new_errors": False,
            }
    return {
        "final_status": "unresolved",
        "strategy": "none",
        "total_rounds": len(attempts),
        "attempts": attempts,
        "introduced_new_errors": False,
    }


def _compute_auto_diagnosis(dfy_file: str, method_name: str, orig_outcome: str) -> dict:
    """
    Source-only auto diagnosis (no Dafny run). Used for per-category breakdown.
    """
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from dafnydiag.verifier import MethodVerificationResult, FileVerificationResult
        from dafnydiag.extractor import MultiLayerFeatureExtractor
        from dafnydiag.diagnoser import TimeoutDiagnoser

        extractor = MultiLayerFeatureExtractor()
        diagnoser = TimeoutDiagnoser()

        stub_method = MethodVerificationResult(
            method_name=method_name,
            dfy_file=dfy_file,
            line=0,
            vc_type="correctness",
            outcome=orig_outcome,
            duration_ms=0.0,
            resource_count=0,
        )
        stub_file = FileVerificationResult(
            dfy_file=dfy_file,
            total_verified=0,
            total_errors=1,
            total_out_of_resource=0,
            elapsed_ms=0.0,
            exit_code=4,
            dafny_version="4.11.0",
            methods=[stub_method],
            output_dir="",
        )
        feats = extractor.extract_all(dfy_file, stub_method, stub_file)
        diags = diagnoser.diagnose(feats)
        if not diags:
            return {"auto_diagnosis": "unknown", "auto_confidence": 0.0, "auto_evidence": ""}
        top = diags[0]
        return {
            "auto_diagnosis": top.category,
            "auto_confidence": round(top.confidence, 3),
            "auto_evidence": " | ".join((top.evidence or [])[:3]),
        }
    except Exception:
        return {"auto_diagnosis": "unknown", "auto_confidence": 0.0, "auto_evidence": ""}


def run_rule_only_for_sample(
    *,
    project: str,
    base_timeout: int,
    dfy_file: str,
    verify_target: str,
    relative_path: str,
    method_name: str,
    method_qual: str,
    orig_outcome: str,
    out_dir: str,
    cores: int,
    max_rounds: int,
    wall_vc_factor: int,
    wall_add_s: int,
    wall_min_s: int,
    log_lines: list[str],
) -> dict:
    """
    Rule-only repair loop: diagnosis+templates, no LLM.
    Applies at most max_rounds suggestions, verifying after each.

    Writes per-round verify logs under out_dir/round_<n>/verify.
    """
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from dafnydiag.verifier import DafnyVerifier, MethodVerificationResult, FileVerificationResult
        from dafnydiag.extractor import MultiLayerFeatureExtractor
        from dafnydiag.diagnoser import TimeoutDiagnoser
        from dafnydiag.suggester import AnnotationSuggester
        from dafnydiag.validator import SuggestionValidator

        verifier = DafnyVerifier(timeout_seconds=base_timeout, cores=cores)
        extractor = MultiLayerFeatureExtractor()
        diagnoser = TimeoutDiagnoser()
        suggester = AnnotationSuggester(llm_client=None, safe_timeout_structuring=True)
        validator = SuggestionValidator(verifier)

        # Build temp project copy for safe edits
        project_root = _infer_project_root(project, dfy_file, verify_target)
        if not project_root or not os.path.exists(project_root):
            log_lines.append("  rule_only: ERROR project_root not found")
            return {
                "final_status": "error",
                "strategy": "project_root_not_found",
                "total_rounds": 0,
                "introduced_new_errors": False,
                "per_round": [],
                "diagnosis": "unknown",
                "confidence": 0.0,
                "evidence": [],
            }

        tmpdir = tempfile.mkdtemp(prefix=f"ddiag_rule_{project}_")
        try:
            tmp_project = os.path.join(tmpdir, project)
            try:
                shutil.copytree(project_root, tmp_project, copy_function=os.link)
            except Exception:
                shutil.copytree(project_root, tmp_project)

            dfy_rel_to_root = os.path.relpath(os.path.abspath(dfy_file), os.path.abspath(project_root))
            tmp_file = os.path.join(tmp_project, dfy_rel_to_root)

            # Break hardlink for the file we will edit (if copytree used hardlinks)
            try:
                st = os.stat(tmp_file)
                if st.st_nlink > 1:
                    tmp_copy = tmp_file + ".ddiag_copy"
                    shutil.copy2(tmp_file, tmp_copy)
                    os.replace(tmp_copy, tmp_file)
            except FileNotFoundError:
                pass

            if verify_target and verify_target.endswith(".toml"):
                vt_rel = os.path.relpath(os.path.abspath(verify_target), os.path.abspath(project_root))
                tmp_verify_target = os.path.join(tmp_project, vt_rel)
                filter_position = relative_path
            else:
                tmp_verify_target = tmp_file
                filter_position = ""

            # Diagnosis is source-only (logs/boogie/smt2 empty)
            stub_method = MethodVerificationResult(
                method_name=method_name,
                dfy_file=tmp_file,
                line=0,
                vc_type="correctness",
                outcome=orig_outcome,
                duration_ms=0.0,
                resource_count=0,
            )
            stub_file = FileVerificationResult(
                dfy_file=tmp_file,
                total_verified=0,
                total_errors=1,
                total_out_of_resource=0,
                elapsed_ms=0.0,
                exit_code=4,
                dafny_version="4.11.0",
                methods=[stub_method],
                output_dir="",
            )

            feats = extractor.extract_all(tmp_file, stub_method, stub_file)
            diags = diagnoser.diagnose(feats)
            if not diags:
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

            # Strategy 4: diagnosis→patch priority map.
            # Ensures the most appropriate patch type is tried first per category.
            _STRATEGY_MAP: dict[str, list[str]] = {
                "missing_loop_invariant": ["add_method_attribute", "add_invariant", "add_assert_decompose", "add_assert"],
                "missing_trigger":        ["add_method_attribute", "add_trigger", "add_assert"],
                "complex_bitvector":      ["add_method_attribute", "add_assert_decompose", "add_lemma", "add_assert"],
                # missing_lemma: call an existing lemma first (add_lemma_call),
                # fall back to assert decomposition. add_lemma (skeleton) is last resort.
                "missing_lemma":          ["add_method_attribute", "add_lemma_call", "add_assert_decompose", "add_lemma"],
                "nonlinear_arithmetic":   ["add_method_attribute", "add_assert_decompose", "add_assert", "add_lemma"],
            }

            def _prioritised(suggestions, category):
                order = _STRATEGY_MAP.get(category, [])
                if not order:
                    return list(suggestions)
                def _key(s):
                    try:
                        return order.index(s.suggestion_type)
                    except ValueError:
                        return len(order)
                return sorted(suggestions, key=_key)

            top = diags[0]
            suggestion_results = [suggester.suggest(d, feats) for d in diags[:2]]
            all_suggestions = []
            for sr in suggestion_results:
                all_suggestions.extend(sr.suggestions)
            if not all_suggestions:
                return {
                    "final_status": "skipped",
                    "strategy": "no_suggestions",
                    "total_rounds": 0,
                    "introduced_new_errors": False,
                    "per_round": [],
                    "diagnosis": top.category,
                    "confidence": top.confidence,
                    "evidence": top.evidence[:3],
                }

            # Reorder by category-appropriate priority
            all_suggestions = _prioritised(all_suggestions, top.category)

            per_round = []
            final_status = "unresolved"
            introduced_new_errors = False
            method_multiplier_hint = 1

            for round_num in range(1, max_rounds + 1):
                suggestion = all_suggestions[min(round_num - 1, len(all_suggestions) - 1)]
                round_dir = os.path.join(out_dir, f"round_{round_num}")
                os.makedirs(round_dir, exist_ok=True)

                try:
                    src_before = Path(tmp_file).read_text(encoding="utf-8")
                except Exception:
                    return {
                        "final_status": "error",
                        "strategy": "read_failed",
                        "total_rounds": round_num - 1,
                        "introduced_new_errors": introduced_new_errors,
                        "per_round": per_round,
                        "diagnosis": top.category,
                        "confidence": top.confidence,
                        "evidence": top.evidence[:3],
                    }

                modified_src = validator._insert_annotation(src_before, method_name, suggestion)
                if modified_src is None or modified_src == src_before:
                    per_round.append({
                        "round": round_num,
                        "suggestion_type": suggestion.suggestion_type,
                        "applied": False,
                        "result": "apply_failed",
                        "verify_dir": "",
                        "inserted_snippet": "",
                    })
                    final_status = "apply_failed"
                    break

                # Write patched temp file (used for verification) and also archive it to results/.
                Path(tmp_file).write_text(modified_src, encoding="utf-8")
                Path(os.path.join(round_dir, "patched.dfy")).write_text(modified_src, encoding="utf-8")

                # Update wall-time multiplier hint (only ever increases).
                parsed_mul = _parse_time_limit_multiplier(suggestion.code or "")
                if parsed_mul is not None and parsed_mul > method_multiplier_hint:
                    method_multiplier_hint = parsed_mul

                verify_dir = os.path.join(round_dir, "verify")
                r = run_dafny_filtered(
                    target=tmp_verify_target,
                    filter_position=filter_position,
                    method_name=method_name,
                    method_qual=method_qual,
                    extra_args=[f"--verification-time-limit:{base_timeout}"],
                    out_dir=verify_dir,
                    cores=cores,
                    wall_timeout=_wall_timeout_s(
                        verification_time_limit_s=base_timeout,
                        method_time_limit_multiplier_hint=method_multiplier_hint,
                        vc_factor=wall_vc_factor,
                        add_s=wall_add_s,
                        min_s=wall_min_s,
                    ),
                )

                resolved = bool(r.get("resolved"))
                spec_err = bool(r.get("spec_error"))
                # Short patch summary (<=200 chars)
                patch_summary = (suggestion.code or "").strip().replace("\n", " ")
                patch_summary = patch_summary[:200]

                per_round.append({
                    "round": round_num,
                    "suggestion_type": suggestion.suggestion_type,
                    "applied": True,
                    "result": "resolved" if resolved else ("spec_error" if spec_err else "still_failed"),
                    "verify_dir": os.path.abspath(verify_dir),
                    "inserted_snippet": patch_summary,
                })

                log_lines.append(
                    f"  rule/r{round_num}:{suggestion.suggestion_type} "
                    f"matched={r.get('matched_rows',0)} passed={r.get('passed_count',0)} "
                    f"failed={r.get('failed_count',0)} to={r.get('timed_out_count',0)} "
                    f"-> {'RESOLVED' if resolved else ('SPEC_ERROR' if spec_err else 'FAIL')}"
                )

                if resolved:
                    final_status = "resolved"
                    break
                if spec_err and round_num == 1:
                    final_status = "spec_error"
                    break
                if r.get("failed_count", 0) > 0 and r.get("timed_out_count", 0) == 0:
                    introduced_new_errors = True

            return {
                "final_status": final_status,
                "strategy": "rule_suggestions",
                "total_rounds": len(per_round),
                "introduced_new_errors": introduced_new_errors,
                "per_round": per_round,
                "diagnosis": top.category,
                "confidence": top.confidence,
                "evidence": (top.evidence or [])[:3],
            }
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception as e:
        log_lines.append(f"  rule_only ERROR: {e}")
        return {
            "final_status": "error",
            "strategy": "exception",
            "total_rounds": 0,
            "introduced_new_errors": False,
            "per_round": [],
            "diagnosis": "unknown",
            "confidence": 0.0,
            "evidence": [],
        }


def run_blind_baseline_for_sample(
    *,
    project: str,
    base_timeout: int,
    dfy_file: str,
    verify_target: str,
    relative_path: str,
    method_name: str,
    method_qual: str,
    orig_outcome: str,
    out_dir: str,
    cores: int,
    max_rounds: int,
    wall_vc_factor: int,
    wall_add_s: int,
    wall_min_s: int,
    log_lines: list[str],
) -> dict:
    """
    Ablation baseline: blindly insert {:vcs_split_on_every_assert} {:timeLimitMultiplier N}
    without any diagnosis. Each round increases the multiplier (2 → 4 → 8).
    This is the control group for the ablation study.
    """
    MULTIPLIERS = [2, 4, 8]

    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from dafnydiag.verifier import DafnyVerifier
        from dafnydiag.suggester import AnnotationSuggestion
        from dafnydiag.validator import SuggestionValidator

        verifier = DafnyVerifier(timeout_seconds=base_timeout, cores=cores)
        validator = SuggestionValidator(verifier)

        project_root = _infer_project_root(project, dfy_file, verify_target)
        if not project_root or not os.path.exists(project_root):
            log_lines.append("  blind_baseline: ERROR project_root not found")
            return {"final_status": "error", "strategy": "project_root_not_found",
                    "total_rounds": 0, "introduced_new_errors": False, "per_round": []}

        tmpdir = tempfile.mkdtemp(prefix=f"ddiag_blind_{project}_")
        try:
            tmp_project = os.path.join(tmpdir, project)
            try:
                shutil.copytree(project_root, tmp_project, copy_function=os.link)
            except Exception:
                shutil.copytree(project_root, tmp_project)

            dfy_rel = os.path.relpath(os.path.abspath(dfy_file), os.path.abspath(project_root))
            tmp_file = os.path.join(tmp_project, dfy_rel)
            try:
                st = os.stat(tmp_file)
                if st.st_nlink > 1:
                    tmp_copy = tmp_file + ".ddiag_copy"
                    shutil.copy2(tmp_file, tmp_copy)
                    os.replace(tmp_copy, tmp_file)
            except FileNotFoundError:
                pass

            if verify_target and verify_target.endswith(".toml"):
                vt_rel = os.path.relpath(os.path.abspath(verify_target), os.path.abspath(project_root))
                tmp_verify_target = os.path.join(tmp_project, vt_rel)
                filter_position = relative_path
            else:
                tmp_verify_target = tmp_file
                filter_position = ""

            per_round = []
            final_status = "unresolved"

            n_rounds = min(max_rounds, len(MULTIPLIERS))
            for round_num in range(1, n_rounds + 1):
                mul = MULTIPLIERS[round_num - 1]
                attr_code = f"{{:vcs_split_on_every_assert}} {{:timeLimitMultiplier {mul}}}"

                suggestion = AnnotationSuggestion(
                    suggestion_type="add_method_attribute",
                    location_hint="method declaration",
                    code=attr_code,
                    explanation=f"blind baseline: timeLimitMultiplier {mul}",
                )

                round_dir = os.path.join(out_dir, f"round_{round_num}")
                os.makedirs(round_dir, exist_ok=True)

                try:
                    src_before = Path(tmp_file).read_text(encoding="utf-8")
                except Exception as e:
                    return {"final_status": "error", "strategy": "read_failed",
                            "total_rounds": round_num - 1, "introduced_new_errors": False,
                            "per_round": per_round}

                modified_src = validator._insert_annotation(src_before, method_name, suggestion)
                if modified_src is None or modified_src == src_before:
                    per_round.append({"round": round_num, "applied": False, "result": "apply_failed",
                                      "multiplier": mul, "verify_dir": ""})
                    final_status = "apply_failed"
                    break

                Path(tmp_file).write_text(modified_src, encoding="utf-8")
                Path(os.path.join(round_dir, "patched.dfy")).write_text(modified_src, encoding="utf-8")

                verify_dir = os.path.join(round_dir, "verify")
                r = run_dafny_filtered(
                    target=tmp_verify_target,
                    filter_position=filter_position,
                    method_name=method_name,
                    method_qual=method_qual,
                    extra_args=[f"--verification-time-limit:{base_timeout}"],
                    out_dir=verify_dir,
                    cores=cores,
                    wall_timeout=_wall_timeout_s(
                        verification_time_limit_s=base_timeout,
                        method_time_limit_multiplier_hint=mul,
                        vc_factor=wall_vc_factor,
                        add_s=wall_add_s,
                        min_s=wall_min_s,
                    ),
                )

                resolved = bool(r.get("resolved"))
                per_round.append({"round": round_num, "applied": True,
                                  "result": "resolved" if resolved else "still_failed",
                                  "multiplier": mul,
                                  "verify_dir": os.path.abspath(verify_dir)})
                log_lines.append(f"  blind_baseline r{round_num}:mul={mul} -> {'RESOLVED' if resolved else 'FAIL'}")

                if resolved:
                    final_status = "resolved"
                    break

            return {"final_status": final_status, "strategy": "blind_baseline",
                    "total_rounds": len(per_round), "introduced_new_errors": False,
                    "per_round": per_round, "diagnosis": "none", "confidence": 0.0}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception as e:
        log_lines.append(f"  blind_baseline ERROR: {e}")
        return {"final_status": "error", "strategy": "exception", "total_rounds": 0,
                "introduced_new_errors": False, "per_round": []}


# Category → targeted Z3 strategy name(s) to try first (from build_z3_strategies output)
_CATEGORY_Z3_PRIORITY: dict[str, list[str]] = {
    "nonlinear_arithmetic":  ["nl_sat", "isolate_rlimit", "arith_solver2"],
    "missing_trigger":       ["no_qi_limit", "mbqi", "no_ematching"],
    "missing_loop_invariant": ["isolate_asserts", "isolate_longer"],
    "complex_bitvector":     ["isolate_rlimit", "isolate_asserts", "higher_rlimit"],
    "missing_lemma":         ["isolate_asserts", "isolate_longer"],
}

# Category → preferred annotation suggestion type(s)
_CATEGORY_ANNOTATION_PRIORITY: dict[str, list[str]] = {
    "nonlinear_arithmetic":  ["add_assert_decompose", "add_assert", "add_method_attribute"],
    "missing_trigger":       ["add_trigger", "add_assert", "add_method_attribute"],
    "missing_loop_invariant": ["add_invariant", "add_assert", "add_method_attribute"],
    "missing_lemma":         ["add_lemma_call", "add_assert_decompose", "add_method_attribute"],
    "complex_bitvector":     ["add_assert_decompose", "add_method_attribute"],
}


def run_category_specific_for_sample(
    *,
    project: str,
    base_timeout: int,
    dfy_file: str,
    verify_target: str,
    relative_path: str,
    method_name: str,
    method_qual: str,
    orig_outcome: str,
    out_dir: str,
    cores: int,
    max_rounds: int,
    wall_vc_factor: int,
    wall_add_s: int,
    wall_min_s: int,
    log_lines: list[str],
) -> dict:
    """
    DafnyDiag category-specific repair (experimental group for ablation study).

    Steps:
      1. Diagnose root cause category.
      2. Look up the targeted Z3 strategies for that category.
      3. Try the targeted Z3 strategies first (no code modification).
      4. If Z3 strategies fail, try annotation-based repair per category priority.
      5. Fall back to timeLimitMultiplier only as a last resort.

    Returns the same dict shape as run_rule_only_for_sample.
    """
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from dafnydiag.verifier import DafnyVerifier, MethodVerificationResult, FileVerificationResult
        from dafnydiag.extractor import MultiLayerFeatureExtractor
        from dafnydiag.diagnoser import TimeoutDiagnoser
        from dafnydiag.suggester import AnnotationSuggester, AnnotationSuggestion
        from dafnydiag.validator import SuggestionValidator

        verifier = DafnyVerifier(timeout_seconds=base_timeout, cores=cores)
        extractor = MultiLayerFeatureExtractor()
        diagnoser = TimeoutDiagnoser()
        suggester = AnnotationSuggester(llm_client=None, safe_timeout_structuring=True)
        validator = SuggestionValidator(verifier)

        project_root = _infer_project_root(project, dfy_file, verify_target)
        if not project_root or not os.path.exists(project_root):
            log_lines.append("  cat_specific: ERROR project_root not found")
            return {"final_status": "error", "strategy": "project_root_not_found",
                    "total_rounds": 0, "introduced_new_errors": False, "per_round": [],
                    "diagnosis": "unknown", "confidence": 0.0, "evidence": []}

        tmpdir = tempfile.mkdtemp(prefix=f"ddiag_cats_{project}_")
        try:
            tmp_project = os.path.join(tmpdir, project)
            try:
                shutil.copytree(project_root, tmp_project, copy_function=os.link)
            except Exception:
                shutil.copytree(project_root, tmp_project)

            dfy_rel = os.path.relpath(os.path.abspath(dfy_file), os.path.abspath(project_root))
            tmp_file = os.path.join(tmp_project, dfy_rel)
            try:
                st = os.stat(tmp_file)
                if st.st_nlink > 1:
                    tmp_copy = tmp_file + ".ddiag_copy"
                    shutil.copy2(tmp_file, tmp_copy)
                    os.replace(tmp_copy, tmp_file)
            except FileNotFoundError:
                pass

            if verify_target and verify_target.endswith(".toml"):
                vt_rel = os.path.relpath(os.path.abspath(verify_target), os.path.abspath(project_root))
                tmp_verify_target = os.path.join(tmp_project, vt_rel)
                filter_position = relative_path
            else:
                tmp_verify_target = tmp_file
                filter_position = ""

            # ── Phase 1: Diagnose ──
            stub_method = MethodVerificationResult(
                method_name=method_name, dfy_file=tmp_file, line=0,
                vc_type="correctness", outcome=orig_outcome,
                duration_ms=0.0, resource_count=0,
            )
            stub_file = FileVerificationResult(
                dfy_file=tmp_file, total_verified=0, total_errors=1,
                total_out_of_resource=0, elapsed_ms=0.0, exit_code=4,
                dafny_version="4.11.0", methods=[stub_method], output_dir="",
            )
            feats = extractor.extract_all(tmp_file, stub_method, stub_file)
            diags = diagnoser.diagnose(feats)
            top = diags[0]
            category = top.category
            log_lines.append(f"  cat_specific: diagnosis={category} conf={top.confidence:.2f}")

            per_round = []
            final_status = "unresolved"

            # ── Phase 2: Targeted Z3 strategies for this category ──
            z3_priority = _CATEGORY_Z3_PRIORITY.get(category, [])
            all_z3_strats = build_z3_strategies(base_timeout)
            targeted_strats = [s for s in all_z3_strats if s["name"] in z3_priority]
            # Sort by priority order
            targeted_strats.sort(key=lambda s: z3_priority.index(s["name"])
                                 if s["name"] in z3_priority else 99)

            for strat in targeted_strats:
                if len(per_round) >= max_rounds:
                    break
                round_num = len(per_round) + 1
                verify_dir = os.path.join(out_dir, f"round_{round_num}_z3_{strat['name']}")
                r = run_dafny_filtered(
                    target=tmp_verify_target,
                    filter_position=filter_position,
                    method_name=method_name,
                    method_qual=method_qual,
                    extra_args=strat["args"],
                    out_dir=verify_dir,
                    cores=cores,
                    wall_timeout=_wall_timeout_s(
                        verification_time_limit_s=base_timeout,
                        method_time_limit_multiplier_hint=1,
                        vc_factor=wall_vc_factor,
                        add_s=wall_add_s,
                        min_s=wall_min_s,
                    ),
                )
                resolved = bool(r.get("resolved"))
                per_round.append({"round": round_num, "suggestion_type": f"z3:{strat['name']}",
                                  "applied": True,
                                  "result": "resolved" if resolved else "still_failed",
                                  "verify_dir": os.path.abspath(verify_dir),
                                  "inserted_snippet": str(strat["args"])})
                log_lines.append(f"  cat_specific z3/{strat['name']} -> {'RESOLVED' if resolved else 'FAIL'}")
                if resolved:
                    final_status = "resolved"
                    return {"final_status": final_status, "strategy": f"z3:{strat['name']}",
                            "total_rounds": len(per_round), "introduced_new_errors": False,
                            "per_round": per_round, "diagnosis": category,
                            "confidence": top.confidence, "evidence": top.evidence[:3]}

            # ── Phase 3: Annotation-based repair (category-specific priority) ──
            ann_priority = _CATEGORY_ANNOTATION_PRIORITY.get(category,
                           ["add_method_attribute", "add_assert_decompose"])

            suggestion_results = [suggester.suggest(d, feats) for d in diags[:2]]
            all_suggestions = []
            for sr in suggestion_results:
                all_suggestions.extend(sr.suggestions)

            # Sort by category-specific annotation priority
            def _ann_key(s):
                try:
                    return ann_priority.index(s.suggestion_type)
                except ValueError:
                    return len(ann_priority)
            all_suggestions.sort(key=_ann_key)

            method_multiplier_hint = 1
            for suggestion in all_suggestions:
                if len(per_round) >= max_rounds:
                    break
                round_num = len(per_round) + 1
                round_dir = os.path.join(out_dir, f"round_{round_num}_ann_{suggestion.suggestion_type}")
                os.makedirs(round_dir, exist_ok=True)

                try:
                    src_before = Path(tmp_file).read_text(encoding="utf-8")
                except Exception:
                    break

                modified_src = validator._insert_annotation(src_before, method_name, suggestion)
                if modified_src is None or modified_src == src_before:
                    per_round.append({"round": round_num,
                                      "suggestion_type": suggestion.suggestion_type,
                                      "applied": False, "result": "apply_failed",
                                      "verify_dir": "", "inserted_snippet": ""})
                    continue

                Path(tmp_file).write_text(modified_src, encoding="utf-8")
                Path(os.path.join(round_dir, "patched.dfy")).write_text(modified_src, encoding="utf-8")

                parsed_mul = _parse_time_limit_multiplier(suggestion.code or "")
                if parsed_mul is not None and parsed_mul > method_multiplier_hint:
                    method_multiplier_hint = parsed_mul

                verify_dir = os.path.join(round_dir, "verify")
                r = run_dafny_filtered(
                    target=tmp_verify_target,
                    filter_position=filter_position,
                    method_name=method_name,
                    method_qual=method_qual,
                    extra_args=[f"--verification-time-limit:{base_timeout}"],
                    out_dir=verify_dir,
                    cores=cores,
                    wall_timeout=_wall_timeout_s(
                        verification_time_limit_s=base_timeout,
                        method_time_limit_multiplier_hint=method_multiplier_hint,
                        vc_factor=wall_vc_factor,
                        add_s=wall_add_s,
                        min_s=wall_min_s,
                    ),
                )

                resolved = bool(r.get("resolved"))
                spec_err = bool(r.get("spec_error"))
                per_round.append({"round": round_num,
                                  "suggestion_type": suggestion.suggestion_type,
                                  "applied": True,
                                  "result": "resolved" if resolved else ("spec_error" if spec_err else "still_failed"),
                                  "verify_dir": os.path.abspath(verify_dir),
                                  "inserted_snippet": (suggestion.code or "")[:200]})
                log_lines.append(
                    f"  cat_specific ann/{suggestion.suggestion_type} -> "
                    f"{'RESOLVED' if resolved else ('SPEC_ERROR' if spec_err else 'FAIL')}"
                )

                if resolved:
                    final_status = "resolved"
                    break
                if spec_err and round_num == 1:
                    final_status = "spec_error"
                    break

            return {"final_status": final_status, "strategy": "category_specific",
                    "total_rounds": len(per_round), "introduced_new_errors": False,
                    "per_round": per_round, "diagnosis": category,
                    "confidence": top.confidence, "evidence": top.evidence[:3]}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception as e:
        log_lines.append(f"  cat_specific ERROR: {e}")
        return {"final_status": "error", "strategy": "exception", "total_rounds": 0,
                "introduced_new_errors": False, "per_round": [],
                "diagnosis": "unknown", "confidence": 0.0, "evidence": []}


def _find_symbol_decl_match(full_source: str, symbol_name: str) -> Optional[re.Match]:
    """
    Find the declaration header for a symbol (method/lemma/function/predicate/iterator),
    returning a match anchored at the start of the declaration line.

    Supports attributes both before the keyword and between the keyword and name, e.g.:
      {:axiom} lemma Foo(...)
      lemma {:vcs_split_on_every_assert} Foo(...)
    """
    pattern = (
        rf'(?:^|\n)(?P<indent>[ \t]*)'
        rf'(?:\{{\:[^}}]*\}}\s*)*'
        rf'(?:(?:ghost|static|opaque|twostate|least|greatest)\s+)*'
        rf'(?P<kind>method|function|lemma|predicate|iterator)\b'
        rf'(?:\s+\{{\:[^}}]*\}})*'
        # Dafny identifiers may include a trailing apostrophe (e.g., Foo'), so avoid \b.
        rf'\s+{re.escape(symbol_name)}(?![A-Za-z0-9_\'])'
    )
    return re.search(pattern, full_source, re.MULTILINE)


def _find_body_open_brace_pos(full_source: str, decl_match: re.Match) -> Optional[int]:
    """
    Return the index of the '{' that opens the symbol body.

    Important: attributes use '{:...}', so naïvely taking the first '{' after the
    declaration will often be wrong. We first prefer a body brace that starts a new
    line at the same base indentation as the declaration.
    """
    indent = (decl_match.group("indent") or "")
    search_start = decl_match.end()
    search_end = min(len(full_source), search_start + 20000)

    # Preferred: a '{' on its own line (or with just whitespace) at the same indentation,
    # and NOT an attribute '{:'.
    body_line_re = re.compile(r"\n" + re.escape(indent) + r"[ \t]*\{(?!:)")
    m = body_line_re.search(full_source, search_start, search_end)
    if m:
        return m.end() - 1

    # Fallback: first non-attribute '{' shortly after the header.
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
                # Skip an attribute block { : ... }
                end = full_source.find("}", i + 2, search_end)
                i = (end + 1) if end != -1 else (i + 1)
                continue
            return i
        i += 1

    return None


def _find_matching_close_brace_pos(full_source: str, open_brace_pos: int) -> Optional[int]:
    """Given the index of an opening '{', return the index of its matching '}'."""
    if open_brace_pos < 0 or open_brace_pos >= len(full_source) or full_source[open_brace_pos] != "{":
        return None

    depth = 1
    in_sl_comment = False
    in_ml_comment = False
    in_str = False
    i = open_brace_pos + 1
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
                return i
        i += 1
    return None


def _extract_method_source(full_source: str, method_name: str) -> str:
    """Extract the full text of a named method/lemma/function from source."""
    match = _find_symbol_decl_match(full_source, method_name)
    if not match:
        return full_source[:3000]

    start = match.start()
    if full_source[start] == "\n":
        start += 1

    open_pos = _find_body_open_brace_pos(full_source, match)
    if open_pos is None:
        return full_source[start:start + 3000]

    close_pos = _find_matching_close_brace_pos(full_source, open_pos)
    if close_pos is None:
        return full_source[start:start + 3000]

    return full_source[start:close_pos + 1]


def _llm_rewrite_method(full_source: str, method_name: str, new_method_text: str) -> Optional[str]:
    """Replace the method body in full_source with new_method_text. Returns None if not found."""
    match = _find_symbol_decl_match(full_source, method_name)
    if not match:
        return None

    start = match.start()
    if full_source[start] == "\n":
        start += 1

    open_pos = _find_body_open_brace_pos(full_source, match)
    if open_pos is None:
        return None
    close_pos = _find_matching_close_brace_pos(full_source, open_pos)
    if close_pos is None:
        return None

    end = close_pos + 1
    return full_source[:start] + new_method_text.strip() + "\n" + full_source[end:]


def run_llm_direct_for_sample(
    *,
    project: str,
    base_timeout: int,
    dfy_file: str,
    verify_target: str,
    relative_path: str,
    method_name: str,
    method_qual: str,
    orig_outcome: str,
    out_dir: str,
    cores: int,
    max_rounds: int,
    llm_client,
    log_lines: list[str],
) -> dict:
    """
    LLM-Direct baseline: send raw source + error to LLM, no diagnosis.
    """
    try:
        project_root = _infer_project_root(project, dfy_file, verify_target)
        if not project_root or not os.path.exists(project_root):
            log_lines.append("  llm_direct: ERROR project_root not found")
            return {"final_status": "error", "strategy": "project_root_not_found",
                    "total_rounds": 0, "per_round": []}

        tmpdir = tempfile.mkdtemp(prefix=f"ddiag_llmd_{project}_")
        try:
            tmp_project = os.path.join(tmpdir, project)
            try:
                shutil.copytree(project_root, tmp_project, copy_function=os.link)
            except Exception:
                shutil.copytree(project_root, tmp_project)

            dfy_rel_to_root = os.path.relpath(os.path.abspath(dfy_file), os.path.abspath(project_root))
            tmp_file = os.path.join(tmp_project, dfy_rel_to_root)

            # Break hardlink for the file we will edit (if copytree used hardlinks)
            try:
                st = os.stat(tmp_file)
                if st.st_nlink > 1:
                    tmp_copy = tmp_file + ".ddiag_copy"
                    shutil.copy2(tmp_file, tmp_copy)
                    os.replace(tmp_copy, tmp_file)
            except FileNotFoundError:
                pass

            if verify_target and verify_target.endswith(".toml"):
                vt_rel = os.path.relpath(os.path.abspath(verify_target), os.path.abspath(project_root))
                tmp_verify_target = os.path.join(tmp_project, vt_rel)
                filter_position = relative_path
            else:
                tmp_verify_target = tmp_file
                filter_position = ""

            per_round = []
            final_status = "unresolved"

            for round_num in range(1, max_rounds + 1):
                round_dir = os.path.join(out_dir, f"round_{round_num}")
                os.makedirs(round_dir, exist_ok=True)

                try:
                    full_source = Path(tmp_file).read_text(encoding="utf-8")
                except Exception as e:
                    log_lines.append(f"  llm_direct r{round_num}: read failed {e}")
                    break

                method_src = _extract_method_source(full_source, method_name)
                error_note = "(verification timed out — add annotations to help Z3 verify faster)"

                retry_note = f" This is attempt {round_num} — previous attempt did not fix it." if round_num > 1 else ""
                prompt = (
                    f"You are a Dafny 4.x verification expert. This method failed to verify (timeout).{retry_note}\n\n"
                    f"## Method: {method_name}\n"
                    "```dafny\n"
                    f"{method_src}\n"
                    "```\n\n"
                    f"## Issue\n{error_note}\n\n"
                    "## Task\n"
                    "Add annotations (loop invariants, assert statements, lemma calls, {:trigger} hints) "
                    "to help Z3 verify this method within the time limit.\n"
                    "- Do NOT change the method signature, requires, or ensures clauses.\n"
                    "- Only add annotations inside or just before the method body.\n"
                    "- Do NOT remove any existing code.\n\n"
                    "## Output\n"
                    "Return ONLY the complete fixed method surrounded by ```dafny ... ```.\n"
                )
                try:
                    response = llm_client.complete(prompt)
                except Exception as e:
                    log_lines.append(f"  llm_direct r{round_num}: LLM error {e}")
                    per_round.append({"round": round_num, "suggestion_type": "llm_direct",
                                      "applied": False, "result": "llm_error", "verify_dir": ""})
                    break

                # Extract code block
                code_match = re.search(r'```dafny\s*(.*?)```', response, re.DOTALL)
                if not code_match:
                    log_lines.append(f"  llm_direct r{round_num}: no code block in response")
                    per_round.append({"round": round_num, "suggestion_type": "llm_direct",
                                      "applied": False, "result": "apply_failed", "verify_dir": ""})
                    continue

                new_method = code_match.group(1).strip()
                # Save LLM response
                Path(os.path.join(round_dir, "llm_response.txt")).write_text(response, encoding="utf-8")
                Path(os.path.join(round_dir, "new_method.dfy")).write_text(new_method, encoding="utf-8")

                modified_src = _llm_rewrite_method(full_source, method_name, new_method)
                if modified_src is None or modified_src == full_source:
                    log_lines.append(f"  llm_direct r{round_num}: apply_failed (method not found or unchanged)")
                    per_round.append({"round": round_num, "suggestion_type": "llm_direct",
                                      "applied": False, "result": "apply_failed", "verify_dir": ""})
                    continue

                Path(tmp_file).write_text(modified_src, encoding="utf-8")
                Path(os.path.join(round_dir, "patched.dfy")).write_text(modified_src, encoding="utf-8")

                verify_dir = os.path.join(round_dir, "verify")
                r = run_dafny_filtered(
                    target=tmp_verify_target,
                    filter_position=filter_position,
                    method_name=method_name,
                    method_qual=method_qual,
                    extra_args=[f"--verification-time-limit:{base_timeout}"],
                    out_dir=verify_dir,
                    cores=cores,
                    wall_timeout=base_timeout + 25,
                )

                resolved = bool(r.get("resolved"))
                result_str = "resolved" if resolved else "still_failed"
                per_round.append({"round": round_num, "suggestion_type": "llm_direct",
                                   "applied": True, "result": result_str,
                                   "verify_dir": os.path.abspath(verify_dir)})
                log_lines.append(
                    f"  llm_direct/r{round_num}: matched={r.get('matched_rows',0)} "
                    f"passed={r.get('passed_count',0)} failed={r.get('failed_count',0)} "
                    f"to={r.get('timed_out_count',0)} -> {'RESOLVED' if resolved else 'FAIL'}"
                )

                if resolved:
                    final_status = "resolved"
                    break

            return {"final_status": final_status, "strategy": "llm_direct",
                    "total_rounds": len(per_round), "per_round": per_round}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception as e:
        log_lines.append(f"  llm_direct ERROR: {e}")
        import traceback
        log_lines.append(traceback.format_exc())
        return {"final_status": "error", "strategy": "exception",
                "total_rounds": 0, "per_round": []}


def run_dafnydiag_full_for_sample(
    *,
    project: str,
    base_timeout: int,
    dfy_file: str,
    verify_target: str,
    relative_path: str,
    method_name: str,
    method_qual: str,
    orig_outcome: str,
    out_dir: str,
    cores: int,
    max_rounds: int,
    llm_client,
    log_lines: list[str],
) -> dict:
    """
    DafnyDiag full pipeline: diagnosis + LLM-augmented suggestions.
    Same as rule_only but AnnotationSuggester gets the LLM client.
    """
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from dafnydiag.verifier import DafnyVerifier, MethodVerificationResult, FileVerificationResult
        from dafnydiag.extractor import MultiLayerFeatureExtractor
        from dafnydiag.diagnoser import TimeoutDiagnoser
        from dafnydiag.suggester import AnnotationSuggester
        from dafnydiag.validator import SuggestionValidator

        verifier = DafnyVerifier(timeout_seconds=base_timeout, cores=cores)
        extractor = MultiLayerFeatureExtractor()
        diagnoser = TimeoutDiagnoser()
        suggester = AnnotationSuggester(llm_client=llm_client, safe_timeout_structuring=True)  # LLM enabled
        validator = SuggestionValidator(verifier)

        project_root = _infer_project_root(project, dfy_file, verify_target)
        if not project_root or not os.path.exists(project_root):
            log_lines.append("  dafnydiag_full: ERROR project_root not found")
            return {"final_status": "error", "strategy": "project_root_not_found",
                    "total_rounds": 0, "introduced_new_errors": False, "per_round": [],
                    "diagnosis": "unknown", "confidence": 0.0, "evidence": []}

        tmpdir = tempfile.mkdtemp(prefix=f"ddiag_full_{project}_")
        try:
            tmp_project = os.path.join(tmpdir, project)
            try:
                shutil.copytree(project_root, tmp_project, copy_function=os.link)
            except Exception:
                shutil.copytree(project_root, tmp_project)

            dfy_rel_to_root = os.path.relpath(os.path.abspath(dfy_file), os.path.abspath(project_root))
            tmp_file = os.path.join(tmp_project, dfy_rel_to_root)

            # Break hardlink for the file we will edit (if copytree used hardlinks)
            try:
                st = os.stat(tmp_file)
                if st.st_nlink > 1:
                    tmp_copy = tmp_file + ".ddiag_copy"
                    shutil.copy2(tmp_file, tmp_copy)
                    os.replace(tmp_copy, tmp_file)
            except FileNotFoundError:
                pass

            if verify_target and verify_target.endswith(".toml"):
                vt_rel = os.path.relpath(os.path.abspath(verify_target), os.path.abspath(project_root))
                tmp_verify_target = os.path.join(tmp_project, vt_rel)
                filter_position = relative_path
            else:
                tmp_verify_target = tmp_file
                filter_position = ""

            stub_method = MethodVerificationResult(
                method_name=method_name, dfy_file=tmp_file, line=0,
                vc_type="correctness", outcome=orig_outcome,
                duration_ms=0.0, resource_count=0,
            )
            stub_file = FileVerificationResult(
                dfy_file=tmp_file, total_verified=0, total_errors=1,
                total_out_of_resource=0, elapsed_ms=0.0, exit_code=4,
                dafny_version="4.11.0", methods=[stub_method], output_dir="",
            )

            feats = extractor.extract_all(tmp_file, stub_method, stub_file)
            diags = diagnoser.diagnose(feats)
            if not diags:
                return {"final_status": "skipped", "strategy": "no_diagnosis",
                        "total_rounds": 0, "introduced_new_errors": False, "per_round": [],
                        "diagnosis": "unknown", "confidence": 0.0, "evidence": []}

            top = diags[0]
            suggestion_results = [suggester.suggest(d, feats) for d in diags[:2]]
            all_suggestions = []
            for sr in suggestion_results:
                all_suggestions.extend(sr.suggestions)
            if not all_suggestions:
                return {"final_status": "skipped", "strategy": "no_suggestions",
                        "total_rounds": 0, "introduced_new_errors": False, "per_round": [],
                        "diagnosis": top.category, "confidence": top.confidence,
                        "evidence": (top.evidence or [])[:3]}

            per_round = []
            final_status = "unresolved"
            introduced_new_errors = False

            for round_num in range(1, max_rounds + 1):
                suggestion = all_suggestions[min(round_num - 1, len(all_suggestions) - 1)]
                round_dir = os.path.join(out_dir, f"round_{round_num}")
                os.makedirs(round_dir, exist_ok=True)

                try:
                    src_before = Path(tmp_file).read_text(encoding="utf-8")
                except Exception:
                    return {"final_status": "error", "strategy": "read_failed",
                            "total_rounds": round_num - 1, "introduced_new_errors": introduced_new_errors,
                            "per_round": per_round, "diagnosis": top.category,
                            "confidence": top.confidence, "evidence": (top.evidence or [])[:3]}

                modified_src = validator._insert_annotation(src_before, method_name, suggestion)
                if modified_src is None or modified_src == src_before:
                    per_round.append({"round": round_num, "suggestion_type": suggestion.suggestion_type,
                                      "applied": False, "result": "apply_failed", "verify_dir": "",
                                      "inserted_snippet": ""})
                    if round_num >= max_rounds:
                        final_status = "apply_failed"
                    break

                Path(tmp_file).write_text(modified_src, encoding="utf-8")
                Path(os.path.join(round_dir, "patched.dfy")).write_text(modified_src, encoding="utf-8")

                verify_dir = os.path.join(round_dir, "verify")
                r = run_dafny_filtered(
                    target=tmp_verify_target, filter_position=filter_position,
                    method_name=method_name, method_qual=method_qual,
                    extra_args=[f"--verification-time-limit:{base_timeout}"],
                    out_dir=verify_dir, cores=cores, wall_timeout=base_timeout + 25,
                )

                resolved = bool(r.get("resolved"))
                spec_err = bool(r.get("spec_error"))
                patch_summary = (suggestion.code or "").strip().replace("\n", " ")[:200]

                per_round.append({"round": round_num, "suggestion_type": suggestion.suggestion_type,
                                   "applied": True,
                                   "result": "resolved" if resolved else ("spec_error" if spec_err else "still_failed"),
                                   "verify_dir": os.path.abspath(verify_dir),
                                   "inserted_snippet": patch_summary})
                log_lines.append(
                    f"  dafnydiag_full/r{round_num}:{suggestion.suggestion_type} "
                    f"matched={r.get('matched_rows',0)} passed={r.get('passed_count',0)} "
                    f"failed={r.get('failed_count',0)} to={r.get('timed_out_count',0)} "
                    f"-> {'RESOLVED' if resolved else ('SPEC_ERROR' if spec_err else 'FAIL')}"
                )

                if resolved:
                    final_status = "resolved"
                    break
                if spec_err and round_num == 1:
                    final_status = "spec_error"
                    break
                if r.get("failed_count", 0) > 0 and r.get("timed_out_count", 0) == 0:
                    introduced_new_errors = True

            return {"final_status": final_status, "strategy": "dafnydiag_llm_suggestions",
                    "total_rounds": len(per_round), "introduced_new_errors": introduced_new_errors,
                    "per_round": per_round, "diagnosis": top.category,
                    "confidence": top.confidence, "evidence": (top.evidence or [])[:3]}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception as e:
        log_lines.append(f"  dafnydiag_full ERROR: {e}")
        import traceback
        log_lines.append(traceback.format_exc())
        return {"final_status": "error", "strategy": "exception",
                "total_rounds": 0, "introduced_new_errors": False, "per_round": [],
                "diagnosis": "unknown", "confidence": 0.0, "evidence": []}


def _insert_line_after_open_brace(full_source: str, method_name: str, line_to_insert: str) -> Optional[str]:
    """Insert a single line at the start of a named method/lemma/function body (after opening '{')."""
    match = _find_symbol_decl_match(full_source, method_name)
    if not match:
        return None

    kind = (match.group("kind") or "").strip()
    # This helper inserts a statement; avoid producing invalid Dafny for expression bodies.
    if kind in ("function", "predicate"):
        return None

    open_pos = _find_body_open_brace_pos(full_source, match)
    if open_pos is None:
        return None

    insert_pos = open_pos + 1
    header_indent = match.group("indent") or ""
    body_indent = header_indent + "  "
    return (full_source[:insert_pos]
            + "\n" + body_indent + line_to_insert.strip()
            + full_source[insert_pos:])


def run_llm_lemma_predict_for_sample(
    *,
    project: str,
    base_timeout: int,
    dfy_file: str,
    verify_target: str,
    relative_path: str,
    method_name: str,
    method_qual: str,
    orig_outcome: str,
    out_dir: str,
    cores: int,
    max_rounds: int,
    wall_vc_factor: int,
    wall_add_s: int,
    wall_min_s: int,
    llm_client,
    auto_diagnosis: str,
    log_lines: list[str],
) -> dict:
    """
    Strategy 2: Lemma-call insertion search (optionally LLM-assisted).

    Instead of asking the LLM to rewrite the entire method, this sends a
    narrow prompt: 'Which existing lemma call should I insert in the body?'
    The LLM replies with a single line like 'LemmaFoo(x, y);'.
    We insert that line at the start of the method body and re-verify.

    This avoids the apply_failed failure mode (complex method rewrites that
    cannot be matched back into source) by only inserting one line.

    When llm_client is None, falls back to a deterministic search over existing
    lemma declarations in the same file (and its includes), generating concrete
    call lines by matching parameter types/names against variables visible in the
    target method.

    Skipped automatically when auto_diagnosis not in {missing_lemma, unknown}.
    """
    if auto_diagnosis not in ("missing_lemma", "unknown"):
        return {"final_status": "skipped", "strategy": "not_lemma_search_target",
                "total_rounds": 0, "per_round": []}

    try:
        project_root = _infer_project_root(project, dfy_file, verify_target)
        if not project_root or not os.path.exists(project_root):
            log_lines.append("  llm_lemma_predict: ERROR project_root not found")
            return {"final_status": "error", "strategy": "project_root_not_found",
                    "total_rounds": 0, "per_round": []}

        tmpdir = tempfile.mkdtemp(prefix=f"ddiag_llmlp_{project}_")
        try:
            tmp_project = os.path.join(tmpdir, project)
            try:
                shutil.copytree(project_root, tmp_project, copy_function=os.link)
            except Exception:
                shutil.copytree(project_root, tmp_project)

            dfy_rel_to_root = os.path.relpath(os.path.abspath(dfy_file), os.path.abspath(project_root))
            tmp_file = os.path.join(tmp_project, dfy_rel_to_root)

            # Break hardlink for the file we will edit (if copytree used hardlinks)
            try:
                st = os.stat(tmp_file)
                if st.st_nlink > 1:
                    tmp_copy = tmp_file + ".ddiag_copy"
                    shutil.copy2(tmp_file, tmp_copy)
                    os.replace(tmp_copy, tmp_file)
            except FileNotFoundError:
                pass

            if verify_target and verify_target.endswith(".toml"):
                vt_rel = os.path.relpath(os.path.abspath(verify_target), os.path.abspath(project_root))
                tmp_verify_target = os.path.join(tmp_project, vt_rel)
                filter_position = relative_path
            else:
                tmp_verify_target = tmp_file
                filter_position = ""

            # We reuse the same source patching logic as rule-only repairs.
            from dafnydiag.verifier import DafnyVerifier
            from dafnydiag.suggester import AnnotationSuggestion
            from dafnydiag.validator import SuggestionValidator

            verifier = DafnyVerifier(timeout_seconds=base_timeout, cores=cores)
            validator = SuggestionValidator(verifier)

            def _infer_tlm(src: str) -> int:
                m = re.search(r'\{\:\s*timeLimitMultiplier\s+(\d+)\s*\}', src or "")
                if not m:
                    return 1
                try:
                    return int(m.group(1))
                except Exception:
                    return 1

            def _split_top_level_commas(s: str) -> list[str]:
                parts = []
                cur = []
                depth_angle = depth_paren = depth_brack = 0
                for ch in s:
                    if ch == '<':
                        depth_angle += 1
                    elif ch == '>' and depth_angle > 0:
                        depth_angle -= 1
                    elif ch == '(':
                        depth_paren += 1
                    elif ch == ')' and depth_paren > 0:
                        depth_paren -= 1
                    elif ch == '[':
                        depth_brack += 1
                    elif ch == ']' and depth_brack > 0:
                        depth_brack -= 1
                    if ch == ',' and depth_angle == 0 and depth_paren == 0 and depth_brack == 0:
                        part = ''.join(cur).strip()
                        if part:
                            parts.append(part)
                        cur = []
                    else:
                        cur.append(ch)
                tail = ''.join(cur).strip()
                if tail:
                    parts.append(tail)
                return parts

            def _norm_type(t: str) -> str:
                return re.sub(r'\s+', '', (t or "").strip())

            def _type_compatible(var_t: str, param_t: str) -> bool:
                vt = _norm_type(var_t)
                pt = _norm_type(param_t)
                if not vt or not pt:
                    return False
                if vt == pt:
                    return True
                # nat <: int
                if pt == "int" and vt == "nat":
                    return True
                return False

            def _extract_visible_vars(method_src: str) -> dict[str, str]:
                """
                Best-effort extraction of visible variables (name -> declared type, "" if unknown).
                """
                visible: dict[str, str] = {}

                # Parameters: find first (...) in the header
                i = method_src.find('(')
                if i >= 0:
                    depth = 0
                    start = -1
                    for j in range(i, len(method_src)):
                        c = method_src[j]
                        if c == '(':
                            depth += 1
                            if depth == 1:
                                start = j + 1
                        elif c == ')':
                            depth -= 1
                            if depth == 0 and start >= 0:
                                raw = method_src[start:j]
                                for part in _split_top_level_commas(raw):
                                    p = part.strip()
                                    if not p:
                                        continue
                                    p = re.sub(r'^(ghost|linear|nonlinear)\s+', '', p).strip()
                                    if ':' in p:
                                        name, typ = p.split(':', 1)
                                        name = name.strip()
                                        typ = typ.strip()
                                    else:
                                        name, typ = p.strip(), ""
                                    if re.match(r'^[A-Za-z_]\w*$', name):
                                        visible.setdefault(name, typ)
                                break

                # Local vars: capture `var x: T`, `ghost var y: U`, etc.
                for m in re.finditer(r'\b(?:ghost\s+)?var\s+([A-Za-z_]\w*)\s*(?::\s*([^;:=\n]+))?', method_src):
                    name = m.group(1)
                    typ = (m.group(2) or "").strip()
                    visible.setdefault(name, typ)

                return visible

            def _collect_sources(entry_path: str, max_files: int = 25) -> str:
                include_re = re.compile(r'^\s*include\s+(?:"([^"]+)"|\'([^\']+)\')', re.MULTILINE)
                seen = set()
                queue = [os.path.abspath(entry_path)]
                chunks = []
                while queue and len(seen) < max_files:
                    p = os.path.abspath(queue.pop(0))
                    if p in seen or not os.path.exists(p):
                        continue
                    seen.add(p)
                    try:
                        txt = Path(p).read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        continue
                    chunks.append(f"\n// --- SOURCE: {p} ---\n")
                    chunks.append(txt)
                    for a, b in include_re.findall(txt):
                        inc = a or b
                        if not inc:
                            continue
                        inc_path = os.path.normpath(os.path.join(os.path.dirname(p), inc))
                        queue.append(inc_path)
                return "\n".join(chunks)

            def _wrap_ghost(stmt: str) -> str:
                s = (stmt or "").strip()
                if not s:
                    return s
                if s.startswith("ghost"):
                    return s
                if not s.endswith(";"):
                    s += ";"
                return f"ghost {{ {s} }}"

            def _lemma_call_candidates(entry_path: str, method_src: str) -> list[str]:
                """
                Generate lemma-call statements `ghost { Lemma(...); }` by scanning the current file
                (and its includes) for lemma declarations and matching params to visible vars.
                """
                visible = _extract_visible_vars(method_src)
                visible_names = set(visible.keys())

                # Precompute typed buckets
                by_type: dict[str, list[str]] = {}
                for n, t in visible.items():
                    tt = _norm_type(t)
                    if tt:
                        by_type.setdefault(tt, []).append(n)

                def _tokenize(name: str) -> set[str]:
                    return {t.lower() for t in re.findall(r"[A-Za-z]+|\d+", name or "") if t}

                method_tokens = _tokenize(method_name) | _tokenize(method_src[:400])

                universe = _collect_sources(entry_path)
                lemma_decl_re = re.compile(
                    r'(?:^|\n)[ \t]*(?:ghost\s+)?lemma\s+(\w+)\s*(<[^>]*>)?\s*\(([^)]*)\)',
                    re.MULTILINE,
                )

                seen_lemmas: set[str] = set()
                scored: list[tuple[int, str]] = []
                for m in lemma_decl_re.finditer(universe):
                    lname = m.group(1)
                    type_params = (m.group(2) or "").strip()
                    raw_params = (m.group(3) or "").strip()

                    if not lname or lname == method_name:
                        continue
                    if lname in seen_lemmas:
                        continue
                    seen_lemmas.add(lname)
                    if type_params:
                        # Skip polymorphic lemmas (harder to call safely without a resolver).
                        continue

                    params = []
                    if raw_params:
                        for part in _split_top_level_commas(raw_params):
                            p = part.strip()
                            if not p:
                                continue
                            p = re.sub(r'^(ghost|linear|nonlinear)\s+', '', p).strip()
                            if ':' in p:
                                pn, pt = p.split(':', 1)
                                pn = pn.strip()
                                pt = pt.strip()
                            else:
                                pn, pt = p.strip(), ""
                            if re.match(r'^[A-Za-z_]\w*$', pn):
                                params.append((pn, pt))

                    if len(params) > 6:
                        continue

                    # Choose arguments
                    args = []
                    ok = True
                    for pn, pt in params:
                        if pn in visible_names:
                            args.append(pn)
                            continue
                        if not pt:
                            ok = False
                            break
                        pt_n = _norm_type(pt)
                        # Exact type match first
                        chosen = None
                        for cand in by_type.get(pt_n, []):
                            chosen = cand
                            break
                        # nat <: int
                        if chosen is None and pt_n == "int":
                            for cand in by_type.get("nat", []):
                                chosen = cand
                                break
                        if chosen is None:
                            # Last resort: any visible var with explicitly compatible type
                            for cand, ct in visible.items():
                                if _type_compatible(ct, pt):
                                    chosen = cand
                                    break
                        if chosen is None:
                            ok = False
                            break
                        args.append(chosen)

                    call = f"{lname}({', '.join(args)});" if params else f"{lname}();"
                    stmt = _wrap_ghost(call)

                    score = 0
                    ltoks = _tokenize(lname)
                    score += 2 * len(ltoks & method_tokens)
                    if lname in method_src:
                        score += 10
                    if "auto" in lname.lower():
                        score += 3
                    if lname.lower().startswith("lemma"):
                        score += 1
                    scored.append((score, stmt))

                scored.sort(key=lambda x: (-x[0], x[1]))
                # Return unique call statements (some lemmas may map to identical args)
                out = []
                seen_stmt = set()
                for _, stmt in scored:
                    if stmt in seen_stmt:
                        continue
                    seen_stmt.add(stmt)
                    out.append(stmt)
                    if len(out) >= max(10, max_rounds * 5):
                        break
                return out

            # Read original source
            try:
                full_source = Path(tmp_file).read_text(encoding="utf-8")
            except Exception as e:
                log_lines.append(f"  lemma_search: read failed {e}")
                return {"final_status": "error", "strategy": "read_failed",
                        "total_rounds": 0, "per_round": []}

            # Apply a conservative safe timeout structuring baseline before searching lemma calls.
            # (This matches the "give the prover more structure/budget" idea but keeps semantics.)
            # Cost-aware baseline for search: keep multiplier modest (2) so each failed
            # lemma candidate doesn't consume the full round-3 budget from rule_only.
            safe_attr = "{:vcs_split_on_every_assert} {:timeLimitMultiplier 2} {:resource_limit 20000000}"
            safe_s = AnnotationSuggestion(
                suggestion_type="add_method_attribute",
                location_hint="On the target method/lemma declaration",
                code=safe_attr,
                explanation="Semantics-preserving: split VCs and increase per-batch time budget for this symbol.",
                confidence="high",
                source="rule",
            )
            safe_src = validator._insert_annotation(full_source, method_name, safe_s) or full_source
            if safe_src != full_source:
                Path(tmp_file).write_text(safe_src, encoding="utf-8")

            tlm = _infer_tlm(safe_src)
            base_wall = _wall_timeout_s(
                verification_time_limit_s=base_timeout,
                method_time_limit_multiplier_hint=tlm,
                vc_factor=wall_vc_factor,
                add_s=wall_add_s,
                min_s=wall_min_s,
            )

            per_round = []
            final_status = "unresolved"

            # First: check if safe structuring alone resolves (some samples are borderline).
            safe_dir = os.path.join(out_dir, "round_0_safe")
            os.makedirs(safe_dir, exist_ok=True)
            Path(os.path.join(safe_dir, "patched.dfy")).write_text(safe_src, encoding="utf-8")

            safe_verify_dir = os.path.join(safe_dir, "verify")
            r0 = run_dafny_filtered(
                target=tmp_verify_target,
                filter_position=filter_position,
                method_name=method_name,
                method_qual=method_qual,
                extra_args=[f"--verification-time-limit:{base_timeout}"],
                out_dir=safe_verify_dir,
                cores=cores,
                wall_timeout=base_wall,
            )
            resolved0 = bool(r0.get("resolved"))
            per_round.append({
                "round": 0,
                "suggestion_type": "add_method_attribute",
                "applied": safe_src != full_source,
                "result": "resolved" if resolved0 else "still_failed",
                "verify_dir": os.path.abspath(safe_verify_dir),
                "inserted_snippet": safe_attr,
            })
            log_lines.append(
                f"  lemma_search/safe: matched={r0.get('matched_rows',0)} "
                f"passed={r0.get('passed_count',0)} failed={r0.get('failed_count',0)} "
                f"to={r0.get('timed_out_count',0)} -> {'RESOLVED' if resolved0 else 'FAIL'}"
            )
            if resolved0:
                return {"final_status": "resolved", "strategy": "lemma_search_safe_only",
                        "total_rounds": len(per_round), "per_round": per_round}

            # Second: try lemma-call candidates.
            method_src = _extract_method_source(safe_src, method_name)
            candidates = _lemma_call_candidates(tmp_file, method_src)
            if not candidates:
                return {"final_status": "unresolved", "strategy": "lemma_search_no_candidates",
                        "total_rounds": len(per_round), "per_round": per_round}

            # If LLM is available, let it propose a candidate first.
            if llm_client is not None:
                file_prefix = safe_src[:2000]
                prompt = (
                    "You are a Dafny 4.x verification expert.\n\n"
                    "Reply with EXACTLY ONE LINE of valid Dafny 4.x code: a lemma call statement "
                    "to insert at the start of the method body (e.g. `ghost { LemmaSeqAdd(a, b); }`).\n"
                    "Do NOT include any explanation. Do NOT output a code block.\n\n"
                    f"## Target method: {method_name}\n"
                    "```dafny\n"
                    f"{method_src}\n"
                    "```\n\n"
                    "## File context (first 2000 chars)\n"
                    "```dafny\n"
                    f"{file_prefix}\n"
                    "```\n"
                )
                try:
                    response = llm_client.complete(prompt)
                    Path(os.path.join(out_dir, "llm_seed_response.txt")).write_text(response, encoding="utf-8")
                    first_line = ""
                    for line in response.strip().splitlines():
                        line = line.strip().strip('`').strip()
                        if line and not line.startswith("//") and not line.startswith("#"):
                            first_line = line
                            break
                    if first_line:
                        if not first_line.endswith(";") and not first_line.endswith("}"):
                            first_line += ";"
                        candidates = [_wrap_ghost(first_line)] + candidates
                except Exception as e:
                    log_lines.append(f"  lemma_search: LLM seed error {e}")

            for round_num in range(1, max_rounds + 1):
                if round_num - 1 >= len(candidates):
                    break
                lemma_stmt = candidates[round_num - 1]
                round_dir = os.path.join(out_dir, f"round_{round_num}")
                os.makedirs(round_dir, exist_ok=True)

                modified_src = _insert_line_after_open_brace(safe_src, method_name, lemma_stmt)
                if modified_src is None or modified_src == safe_src:
                    per_round.append({
                        "round": round_num,
                        "suggestion_type": "lemma_search",
                        "applied": False,
                        "result": "apply_failed",
                        "verify_dir": "",
                        "lemma_call": lemma_stmt,
                    })
                    continue

                Path(tmp_file).write_text(modified_src, encoding="utf-8")
                Path(os.path.join(round_dir, "patched.dfy")).write_text(modified_src, encoding="utf-8")

                verify_dir = os.path.join(round_dir, "verify")
                r = run_dafny_filtered(
                    target=tmp_verify_target,
                    filter_position=filter_position,
                    method_name=method_name,
                    method_qual=method_qual,
                    extra_args=[f"--verification-time-limit:{base_timeout}"],
                    out_dir=verify_dir,
                    cores=cores,
                    wall_timeout=base_wall,
                )

                resolved = bool(r.get("resolved"))
                per_round.append({
                    "round": round_num,
                    "suggestion_type": "lemma_search",
                    "applied": True,
                    "result": "resolved" if resolved else "still_failed",
                    "verify_dir": os.path.abspath(verify_dir),
                    "lemma_call": lemma_stmt,
                })
                log_lines.append(
                    f"  lemma_search/r{round_num}: call='{lemma_stmt[:60]}' "
                    f"matched={r.get('matched_rows',0)} passed={r.get('passed_count',0)} "
                    f"to={r.get('timed_out_count',0)} -> {'RESOLVED' if resolved else 'FAIL'}"
                )

                if resolved:
                    final_status = "resolved"
                    break
                else:
                    # Restore safe baseline for next candidate
                    Path(tmp_file).write_text(safe_src, encoding="utf-8")

            return {"final_status": final_status, "strategy": "lemma_search",
                    "total_rounds": len(per_round), "per_round": per_round}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception as e:
        log_lines.append(f"  llm_lemma_predict ERROR: {e}")
        import traceback
        log_lines.append(traceback.format_exc())
        return {"final_status": "error", "strategy": "exception",
                "total_rounds": 0, "per_round": []}


def _make_sample_dir(cases_root: str, sample_key: str, sid: str, project: str, method_name: str, timeout_setting: str) -> str:
    h = hashlib.sha1(sample_key.encode("utf-8", errors="ignore")).hexdigest()[:10]
    safe_proj = re.sub(r"[^A-Za-z0-9_.-]+", "_", project)
    safe_m = re.sub(r"[^A-Za-z0-9_.-]+", "_", method_name)
    name = f"{sid}_{safe_proj}_{safe_m}_t{timeout_setting}_{h}"
    return os.path.join(cases_root, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="RQ2 evaluation on real TimedOut/OutOfResource samples")
    ap.add_argument("--samples", default="results/real_timeouts_merged.csv")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--cases-root", default="results/rq2_timeouts_cases",
                    help="Directory to store per-sample Dafny logs/patches")
    ap.add_argument("--max-samples", type=int, default=0, help="0=all")
    ap.add_argument("--resume", action="store_true",
                    help="Skip samples already in rq2_timeouts_per_sample_audit.csv (by sample_key)")
    ap.add_argument("--timeout-override", type=int, default=0,
                    help="If set (>0), use this timeout for ALL samples instead of row.timeout_setting")
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--wall-vc-factor", type=int, default=15,
                    help="Wall-time cap heuristic: allow ~N assertion batches at full time limit.")
    ap.add_argument("--wall-add-s", type=int, default=30,
                    help="Wall-time cap additive seconds.")
    ap.add_argument("--wall-min-s", type=int, default=60,
                    help="Wall-time cap minimum seconds.")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--lemma-search", action="store_true",
                    help="Run a deterministic lemma-call search on samples still unresolved after rule_only (LLM optional).")
    ap.add_argument("--lemma-search-rounds", type=int, default=12,
                    help="Max lemma-call candidates to try per sample (only used when --lemma-search is set).")
    ap.add_argument("--skip-z3", action="store_true",
                    help="Skip z3_tuning baseline (saves time; keeps rule-only results).")
    ap.add_argument(
        "--llm",
        choices=["none", "anthropic", "openai", "claude_cli", "glm", "zhipu", "qwen"],
        default="none",
        help=(
            "LLM provider (default: none). "
            "glm/zhipu=Zhipu GLM, qwen=Qwen/通义千问 (DashScope or local)"
        ),
    )
    ap.add_argument(
        "--llm-model", default=None,
        help=(
            "Model name. Defaults per provider: "
            "claude_cli→claude-sonnet-4-6, glm→glm-4-flash, "
            "qwen→qwen-turbo (cloud) or Qwen2.5-7B-Instruct (local)"
        ),
    )
    ap.add_argument("--llm-api-key", default=None,
                    help="API key (overrides env var DASHSCOPE_API_KEY / ZHIPU_API_KEY etc.)")
    ap.add_argument(
        "--llm-base-url", default=None,
        help=(
            "Custom base URL for local LLM deployment (qwen only). "
            "e.g. http://localhost:8000/v1 for vLLM, "
            "http://localhost:11434/v1 for Ollama. "
            "Also respects QWEN_BASE_URL env var."
        ),
    )
    args = ap.parse_args()

    # Build LLM client if requested
    llm_client = None
    if args.llm != "none":
        import sys as _sys
        _sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from dafnydiag_new.llm_diagnoser import make_client as _make_llm_client
        llm_client = _make_llm_client(
            provider=args.llm,
            model=args.llm_model,
            api_key=getattr(args, "llm_api_key", None),
            base_url=getattr(args, "llm_base_url", None),
        )
        print(f"[LLM] Initialized {args.llm} client, model={args.llm_model or '(default)'}")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.cases_root, exist_ok=True)

    sys_out_path = os.path.join(args.output_dir, "rq2_timeouts_system_comparison.csv")
    proj_out_path = os.path.join(args.output_dir, "rq2_timeouts_per_project.csv")
    cat_out_path = os.path.join(args.output_dir, "rq2_timeouts_per_category.csv")
    audit_path = os.path.join(args.output_dir, "rq2_timeouts_per_sample_audit.csv")
    log_path = os.path.join(args.output_dir, "rq2_timeouts_run.log")

    samples = _read_csv_rows(args.samples)
    if args.max_samples and args.max_samples > 0:
        samples = samples[:args.max_samples]

    done_keys = set()
    if args.resume and os.path.exists(audit_path):
        for r in _read_csv_rows(audit_path):
            if r.get("sample_key"):
                done_keys.add(r["sample_key"])

    log_lines = []
    log_lines.append(f"# rq2_timeouts_eval started: {datetime.now().isoformat()}")
    log_lines.append(f"# samples_csv={os.path.abspath(args.samples)}")
    log_lines.append(f"# n_samples={len(samples)} max_rounds={args.max_rounds} cores={args.cores}")
    log_lines.append(f"# llm={args.llm} llm_model={args.llm_model or ''}")
    log_lines.append(f"# lemma_search={bool(args.lemma_search)} lemma_search_rounds={args.lemma_search_rounds}")
    log_lines.append(f"# wall_cap: vc_factor={args.wall_vc_factor} add_s={args.wall_add_s} min_s={args.wall_min_s}")
    if args.timeout_override:
        log_lines.append(f"# timeout_override={args.timeout_override}")
    log_lines.append("")

    # We write audit incrementally (append). For a clean rerun, delete the audit file manually.
    audit_rows_batch = []
    processed = 0

    for idx, s in enumerate(samples, 1):
        sample_key = (s.get("sample_key") or "").strip()
        if args.resume and sample_key in done_keys:
            continue

        sid = (s.get("id") or str(idx)).strip()
        project = (s.get("project") or "").strip()
        commit = (s.get("commit") or "").strip()
        rel = (s.get("relative_path") or "").strip().replace("\\", "/")
        method_qual = (s.get("method_qual") or "").strip()
        method_name = (s.get("method_name") or "").strip() or _method_suffix(method_qual)
        orig_outcome = (s.get("outcome") or "").strip()
        timeout_setting = str(s.get("timeout_setting") or "").strip()

        dfy_file = os.path.abspath((s.get("dfy_file") or "").strip())
        verify_target = os.path.abspath((s.get("verify_target") or "").strip()) if (s.get("verify_target") or "").strip() else ""

        base_timeout = int(args.timeout_override) if args.timeout_override else int(timeout_setting or "0" or 0)
        if base_timeout <= 0:
            base_timeout = 2

        log_lines.append(f"[{idx}/{len(samples)}] {project}/{rel} method={method_qual or method_name} base_timeout={base_timeout}s")

        sample_dir = _make_sample_dir(args.cases_root, sample_key or f"{project}:{rel}:{method_name}:{timeout_setting}", sid, project, method_name, str(base_timeout))
        os.makedirs(sample_dir, exist_ok=True)
        with open(os.path.join(sample_dir, "sample_meta.json"), "w") as f:
            json.dump({"sample": s, "base_timeout": base_timeout}, f, indent=2)

        # Decide target + filter-position strategy
        if verify_target.endswith(".toml"):
            target = verify_target
            filter_position = rel
        else:
            target = dfy_file
            filter_position = ""

        if not os.path.exists(target):
            row = {
                "id": sid,
                "sample_key": sample_key,
                "project": project,
                "commit": commit,
                "relative_path": rel,
                "dfy_file": dfy_file,
                "verify_target": verify_target,
                "method_qual": method_qual,
                "method_name": method_name,
                "original_outcome": orig_outcome,
                "timeout_setting": str(base_timeout),
                "auto_diagnosis": "unknown",
                "auto_confidence": 0.0,
                "z3_status": "skipped",
                "z3_strategy": "target_not_found",
                "z3_round_detail": "—",
                "rule_status": "skipped",
                "rule_rounds": 0,
                "rule_round_detail": "—",
                "llm_direct_status": "skipped",
                "dafnydiag_full_status": "skipped",
                "llm_lemma_predict_status": "skipped",
                "note": "target path missing",
                "case_dir": os.path.abspath(sample_dir),
            }
            audit_rows_batch.append(row)
            _append_audit(audit_path, [row])
            processed += 1
            continue

        # Auto diagnosis for per-category stats (source-only)
        auto = _compute_auto_diagnosis(dfy_file, method_name, orig_outcome)

        # Precheck (baseline at base_timeout): must match the target method in CSV
        pre_dir = os.path.join(sample_dir, "precheck")
        pre = run_dafny_filtered(
            target=target,
            filter_position=filter_position,
            method_name=method_name,
            method_qual=method_qual,
            extra_args=[f"--verification-time-limit:{base_timeout}"],
            out_dir=pre_dir,
            cores=args.cores,
            wall_timeout=_wall_timeout_s(
                verification_time_limit_s=base_timeout,
                method_time_limit_multiplier_hint=1,
                vc_factor=args.wall_vc_factor,
                add_s=args.wall_add_s,
                min_s=args.wall_min_s,
            ),
        )

        if not pre.get("matched_any", False):
            row = {
                "id": sid,
                "sample_key": sample_key,
                "project": project,
                "commit": commit,
                "relative_path": rel,
                "dfy_file": dfy_file,
                "verify_target": verify_target,
                "method_qual": method_qual,
                "method_name": method_name,
                "original_outcome": orig_outcome,
                "timeout_setting": str(base_timeout),
                "auto_diagnosis": auto["auto_diagnosis"],
                "auto_confidence": auto["auto_confidence"],
                "z3_status": "skipped",
                "z3_strategy": "filter_no_match",
                "z3_round_detail": "—",
                "rule_status": "skipped",
                "rule_rounds": 0,
                "rule_round_detail": "—",
                "blind_baseline_status": "skipped",
                "category_specific_status": "skipped",
                "category_specific_diagnosis": "",
                "llm_direct_status": "skipped",
                "dafnydiag_full_status": "skipped",
                "llm_lemma_predict_status": "skipped",
                "note": f"filter_no_match (precheck_dir={os.path.abspath(pre_dir)})",
                "case_dir": os.path.abspath(sample_dir),
            }
            audit_rows_batch.append(row)
            _append_audit(audit_path, [row])
            processed += 1
            continue

        if pre.get("resolved"):
            row = {
                "id": sid,
                "sample_key": sample_key,
                "project": project,
                "commit": commit,
                "relative_path": rel,
                "dfy_file": dfy_file,
                "verify_target": verify_target,
                "method_qual": method_qual,
                "method_name": method_name,
                "original_outcome": orig_outcome,
                "timeout_setting": str(base_timeout),
                "auto_diagnosis": auto["auto_diagnosis"],
                "auto_confidence": auto["auto_confidence"],
                "z3_status": "already_passing",
                "z3_strategy": f"baseline_{base_timeout}s",
                "z3_round_detail": f"precheck_pass (dir={os.path.abspath(pre_dir)})",
                "rule_status": "already_passing",
                "rule_rounds": 0,
                "rule_round_detail": f"precheck_pass (dir={os.path.abspath(pre_dir)})",
                "blind_baseline_status": "already_passing",
                "category_specific_status": "already_passing",
                "category_specific_diagnosis": "",
                "llm_direct_status": "already_passing",
                "dafnydiag_full_status": "already_passing",
                "llm_lemma_predict_status": "already_passing",
                "note": "already_passing at evaluation timeout (excluded from repair candidates)",
                "case_dir": os.path.abspath(sample_dir),
            }
            audit_rows_batch.append(row)
            _append_audit(audit_path, [row])
            processed += 1
            continue

        # ── z3_tuning ──
        if args.skip_z3:
            z3 = {"final_status": "skipped", "strategy": "skipped", "attempts": []}
            z3_round_detail = "—"
        else:
            z3_dir = os.path.join(sample_dir, "z3")
            z3 = run_z3_tuning_for_sample(
                base_timeout=base_timeout,
                target=target,
                filter_position=filter_position,
                method_name=method_name,
                method_qual=method_qual,
                out_dir=z3_dir,
                cores=args.cores,
                wall_vc_factor=args.wall_vc_factor,
                wall_add_s=args.wall_add_s,
                wall_min_s=args.wall_min_s,
                log_lines=log_lines,
            )
            z3_round_detail = " | ".join(
                f"{a['strategy']}→{'PASS' if a['resolved'] else 'FAIL'}"
                for a in z3.get("attempts", [])
            ) or "—"

        # ── rule_only ──
        rule_dir = os.path.join(sample_dir, "rule_only")
        rule = run_rule_only_for_sample(
            project=project,
            base_timeout=base_timeout,
            dfy_file=dfy_file,
            verify_target=verify_target,
            relative_path=rel,
            method_name=method_name,
            method_qual=method_qual,
            orig_outcome=orig_outcome,
            out_dir=rule_dir,
            cores=args.cores,
            max_rounds=args.max_rounds,
            wall_vc_factor=args.wall_vc_factor,
            wall_add_s=args.wall_add_s,
            wall_min_s=args.wall_min_s,
            log_lines=log_lines,
        )
        rule_round_detail = " | ".join(
            f"r{r['round']}:{r['suggestion_type']}→{r['result']}"
            for r in rule.get("per_round", [])
        ) or "—"

        # ── blind_baseline (ablation control: no diagnosis, timeLimitMultiplier only) ──
        blind_dir = os.path.join(sample_dir, "blind_baseline")
        blind = run_blind_baseline_for_sample(
            project=project,
            base_timeout=base_timeout,
            dfy_file=dfy_file,
            verify_target=verify_target,
            relative_path=rel,
            method_name=method_name,
            method_qual=method_qual,
            orig_outcome=orig_outcome,
            out_dir=blind_dir,
            cores=args.cores,
            max_rounds=args.max_rounds,
            wall_vc_factor=args.wall_vc_factor,
            wall_add_s=args.wall_add_s,
            wall_min_s=args.wall_min_s,
            log_lines=log_lines,
        )

        # ── category_specific (ablation experiment: diagnosis-driven targeted repair) ──
        cats_dir = os.path.join(sample_dir, "category_specific")
        cats = run_category_specific_for_sample(
            project=project,
            base_timeout=base_timeout,
            dfy_file=dfy_file,
            verify_target=verify_target,
            relative_path=rel,
            method_name=method_name,
            method_qual=method_qual,
            orig_outcome=orig_outcome,
            out_dir=cats_dir,
            cores=args.cores,
            max_rounds=args.max_rounds,
            wall_vc_factor=args.wall_vc_factor,
            wall_add_s=args.wall_add_s,
            wall_min_s=args.wall_min_s,
            log_lines=log_lines,
        )

        # ── llm_direct ──
        if llm_client is not None:
            llmd_dir = os.path.join(sample_dir, "llm_direct")
            llmd = run_llm_direct_for_sample(
                project=project,
                base_timeout=base_timeout,
                dfy_file=dfy_file,
                verify_target=verify_target,
                relative_path=rel,
                method_name=method_name,
                method_qual=method_qual,
                orig_outcome=orig_outcome,
                out_dir=llmd_dir,
                cores=args.cores,
                max_rounds=args.max_rounds,
                llm_client=llm_client,
                log_lines=log_lines,
            )
            llm_direct_status = llmd["final_status"]
        else:
            llm_direct_status = "skipped"

        # ── dafnydiag_full ──
        if llm_client is not None:
            full_dir = os.path.join(sample_dir, "dafnydiag_full")
            ddfull = run_dafnydiag_full_for_sample(
                project=project,
                base_timeout=base_timeout,
                dfy_file=dfy_file,
                verify_target=verify_target,
                relative_path=rel,
                method_name=method_name,
                method_qual=method_qual,
                orig_outcome=orig_outcome,
                out_dir=full_dir,
                cores=args.cores,
                max_rounds=args.max_rounds,
                llm_client=llm_client,
                log_lines=log_lines,
            )
            dafnydiag_full_status = ddfull["final_status"]
        else:
            dafnydiag_full_status = "skipped"

        # ── lemma_search (Strategy 2: lemma-call insertion on unresolved leftovers) ──
        should_search = (
            bool(args.lemma_search)
            and (rule.get("final_status") not in ("resolved", "already_passing", "skipped", "spec_error"))
        )
        if should_search:
            llmlp_dir = os.path.join(sample_dir, "llm_lemma_predict")
            llmlp = run_llm_lemma_predict_for_sample(
                project=project,
                base_timeout=base_timeout,
                dfy_file=dfy_file,
                verify_target=verify_target,
                relative_path=rel,
                method_name=method_name,
                method_qual=method_qual,
                orig_outcome=orig_outcome,
                out_dir=llmlp_dir,
                cores=args.cores,
                max_rounds=args.lemma_search_rounds,
                wall_vc_factor=args.wall_vc_factor,
                wall_add_s=args.wall_add_s,
                wall_min_s=args.wall_min_s,
                llm_client=llm_client,
                auto_diagnosis=auto["auto_diagnosis"],
                log_lines=log_lines,
            )
            llm_lemma_predict_status = llmlp["final_status"]
        else:
            llm_lemma_predict_status = "skipped"

        row = {
            "id": sid,
            "sample_key": sample_key,
            "project": project,
            "commit": commit,
            "relative_path": rel,
            "dfy_file": dfy_file,
            "verify_target": verify_target,
            "method_qual": method_qual,
            "method_name": method_name,
            "original_outcome": orig_outcome,
            "timeout_setting": str(base_timeout),
            "auto_diagnosis": auto["auto_diagnosis"],
            "auto_confidence": auto["auto_confidence"],
            "z3_status": z3["final_status"],
            "z3_strategy": z3.get("strategy", ""),
            "z3_round_detail": z3_round_detail[:5000],
            "rule_status": rule["final_status"],
            "rule_rounds": rule.get("total_rounds", 0),
            "rule_round_detail": rule_round_detail[:5000],
            "blind_baseline_status": blind["final_status"],
            "category_specific_status": cats["final_status"],
            "category_specific_diagnosis": cats.get("diagnosis", ""),
            "llm_direct_status": llm_direct_status,
            "dafnydiag_full_status": dafnydiag_full_status,
            "llm_lemma_predict_status": llm_lemma_predict_status,
            "note": "",
            "case_dir": os.path.abspath(sample_dir),
        }

        audit_rows_batch.append(row)
        _append_audit(audit_path, [row])
        processed += 1

    # Write run log
    with open(log_path, "w") as f:
        f.write("\n".join(log_lines) + "\n")

    # Compute aggregates from audit CSV (so resume runs still compute over all rows)
    audit_rows = _read_csv_rows(audit_path) if os.path.exists(audit_path) else audit_rows_batch

    def is_candidate(r: dict, status_col: str) -> bool:
        st = (r.get(status_col) or "").strip()
        return st not in ("skipped", "already_passing", "")

    systems = [
        ("z3_tuning", "z3_status"),
        ("rule_only", "rule_status"),
        ("blind_baseline", "blind_baseline_status"),
        ("category_specific", "category_specific_status"),
        ("llm_direct", "llm_direct_status"),
        ("dafnydiag_full", "dafnydiag_full_status"),
        ("llm_lemma_predict", "llm_lemma_predict_status"),
    ]

    sys_rows = []
    for sys_name, col in systems:
        n = len(audit_rows)
        n_skipped = sum(1 for r in audit_rows if (r.get(col) or "") == "skipped")
        n_already = sum(1 for r in audit_rows if (r.get(col) or "") == "already_passing")
        candidates = [r for r in audit_rows if is_candidate(r, col)]
        n_cand = len(candidates)
        n_resolved = sum(1 for r in candidates if (r.get(col) or "") == "resolved")
        lo, hi = wilson_ci_95(n_resolved, n_cand)
        sys_rows.append({
            "system": sys_name,
            "n_samples": n,
            "n_skipped": n_skipped,
            "n_already_passing": n_already,
            "n_repair_candidates": n_cand,
            "n_resolved": n_resolved,
            "fix_rate": f"{(n_resolved / n_cand):.1%}" if n_cand else "N/A",
            "fix_rate_ci95_low": f"{lo:.3f}" if n_cand else "N/A",
            "fix_rate_ci95_high": f"{hi:.3f}" if n_cand else "N/A",
        })
    _write_csv(sys_out_path, sys_rows)

    # Per-project breakdown
    proj_rows = []
    by_proj = defaultdict(list)
    for r in audit_rows:
        by_proj[(r.get("project") or "N/A")].append(r)
    for proj, rows in sorted(by_proj.items()):
        for sys_name, col in systems:
            candidates = [r for r in rows if is_candidate(r, col)]
            n_cand = len(candidates)
            n_resolved = sum(1 for r in candidates if (r.get(col) or "") == "resolved")
            lo, hi = wilson_ci_95(n_resolved, n_cand)
            proj_rows.append({
                "project": proj,
                "system": sys_name,
                "n_samples": len(rows),
                "n_repair_candidates": n_cand,
                "n_resolved": n_resolved,
                "fix_rate": f"{(n_resolved / n_cand):.1%}" if n_cand else "N/A",
                "fix_rate_ci95_low": f"{lo:.3f}" if n_cand else "N/A",
                "fix_rate_ci95_high": f"{hi:.3f}" if n_cand else "N/A",
            })
    _write_csv(proj_out_path, proj_rows)

    # Per-category breakdown (auto_diagnosis)
    cat_rows = []
    by_cat = defaultdict(list)
    for r in audit_rows:
        by_cat[(r.get("auto_diagnosis") or "unknown")].append(r)
    for cat, rows in sorted(by_cat.items()):
        for sys_name, col in systems:
            candidates = [r for r in rows if is_candidate(r, col)]
            n_cand = len(candidates)
            n_resolved = sum(1 for r in candidates if (r.get(col) or "") == "resolved")
            lo, hi = wilson_ci_95(n_resolved, n_cand)
            cat_rows.append({
                "category": cat,
                "system": sys_name,
                "n_samples": len(rows),
                "n_repair_candidates": n_cand,
                "n_resolved": n_resolved,
                "fix_rate": f"{(n_resolved / n_cand):.1%}" if n_cand else "N/A",
                "fix_rate_ci95_low": f"{lo:.3f}" if n_cand else "N/A",
                "fix_rate_ci95_high": f"{hi:.3f}" if n_cand else "N/A",
            })
    _write_csv(cat_out_path, cat_rows)

    print(f"Wrote: {sys_out_path}")
    print(f"Wrote: {proj_out_path}")
    print(f"Wrote: {cat_out_path}")
    print(f"Wrote: {audit_path}")
    print(f"Wrote: {log_path}")
    print(f"Processed in this run: {processed} sample(s)")


if __name__ == "__main__":
    main()
