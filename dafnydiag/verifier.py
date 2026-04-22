"""
Phase 1: Verification Execution and Timeout Capture.

Runs Dafny 4.x verification, parses output, exports CSV/text logs.
Handles Dafny 4.x output format differences from 3.x.
"""

import subprocess
import json
import os
import re
import csv
import time
import shutil
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any


@dataclass
class AssertionBatch:
    batch_id: int
    outcome: str          # Valid / Invalid / OutOfResource / TimedOut
    duration_ms: float
    resource_count: int
    assertions: List[str] = field(default_factory=list)


@dataclass
class MethodVerificationResult:
    method_name: str
    dfy_file: str
    line: int
    vc_type: str           # "correctness" | "well-formedness"
    outcome: str           # "Passed" | "Failed" | "TimedOut" | "OutOfResource"
    duration_ms: float
    resource_count: int
    error_messages: List[str] = field(default_factory=list)
    assertion_batches: List[AssertionBatch] = field(default_factory=list)
    # Filled by collect step:
    text_log_section: str = ""


@dataclass
class FileVerificationResult:
    dfy_file: str
    total_verified: int
    total_errors: int
    total_out_of_resource: int
    elapsed_ms: float
    exit_code: int
    dafny_version: str
    methods: List[MethodVerificationResult] = field(default_factory=list)
    output_dir: str = ""

    @property
    def timeout_methods(self) -> List[MethodVerificationResult]:
        """Methods that failed to verify (includes genuine timeouts and proof failures)."""
        return [m for m in self.methods
                if m.outcome in ("Failed", "TimedOut", "OutOfResource")]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


# Dafny 4.x output patterns
_DAFNY_VERSION_RE = re.compile(r'(\d+\.\d+\.\d+)')
_VERIFIED_RE = re.compile(
    r'Dafny program verifier finished with (\d+) verified, (\d+) errors?'
    r'(?:, (\d+) out of resource)?'
)
_ERROR_RE = re.compile(
    r'^(.+\.dfy)\((\d+),\d+\): Error: (.+)$', re.MULTILINE
)
# NOTE: Dafny 4.x often marks timeouts as Outcome=Failed in --log-format:csv,
# while stdout/stderr still contains the authoritative "timed out" line.
_TIMEOUT_STDOUT_RE = re.compile(
    r"Verification of '([^']+)' timed out",
    re.IGNORECASE,
)
_OOR_STDOUT_RE = re.compile(
    r"Verification of '([^']+)'[^'\n]*out of resource",
    re.IGNORECASE,
)
_OOR_STDOUT_PAREN_RE = re.compile(
    r"Verification\s+out\s+of\s+resource\s*\(([^)]+)\)",
    re.IGNORECASE,
)

# CSV log columns: TestResult.DisplayName,TestResult.Outcome,TestResult.Duration,...
_CSV_NAME_RE = re.compile(r'^(.+?) \((correctness|well-formedness)\)$')


class DafnyVerifier:
    """
    Dafny 4.x verifier wrapper.

    Key flags used:
      --verification-time-limit:N   wall-clock timeout per assertion batch
      --resource-limit:N            deterministic resource limit (alternative)
      --log-format csv;...          machine-readable results
      --log-format text;...         per-assertion breakdown
      --isolate-assertions          verify each assertion separately
      --boogie "..."                pass flags to Boogie (proverLog, etc.)
    """

    def __init__(
        self,
        dafny_path: str = "dafny",
        timeout_seconds: int = 30,
        cores: int = 4,
        use_resource_limit: bool = False,
        resource_limit: int = 50_000,
    ):
        self.dafny_path = dafny_path
        self.timeout_seconds = timeout_seconds
        self.cores = cores
        self.use_resource_limit = use_resource_limit
        self.resource_limit = resource_limit
        self._version: Optional[str] = None

    @property
    def version(self) -> str:
        if self._version is None:
            try:
                result = subprocess.run(
                    [self.dafny_path, "--version"],
                    capture_output=True, text=True, timeout=10
                )
                m = _DAFNY_VERSION_RE.search(result.stdout + result.stderr)
                self._version = m.group(1) if m else "unknown"
            except Exception:
                self._version = "unknown"
        return self._version

    def verify_and_collect(
        self,
        dfy_file: str,
        output_dir: str,
        extra_args: Optional[List[str]] = None,
        try_export_boogie: bool = True,
    ) -> FileVerificationResult:
        """
        Run Dafny verification on dfy_file, collect all results.

        Returns FileVerificationResult with per-method outcomes.
        """
        os.makedirs(output_dir, exist_ok=True)
        dfy_file = os.path.abspath(dfy_file)

        csv_path = os.path.join(output_dir, "results.csv")
        text_path = os.path.join(output_dir, "results.txt")
        boogie_path = os.path.join(output_dir, "boogie.bpl")

        cmd = [self.dafny_path, "verify"]

        # Dafny 4.x time/resource limit flags
        if self.use_resource_limit:
            cmd += [f"--resource-limit:{self.resource_limit}"]
        else:
            cmd += [f"--verification-time-limit:{self.timeout_seconds}"]

        cmd += [f"--cores:{self.cores}"]

        # Dual log: CSV (machine) + text (human/assertion detail)
        cmd += [
            "--log-format", f"csv;LogFileName={csv_path}",
            "--log-format", f"text;LogFileName={text_path}",
        ]

        # Boogie IR + SMT2 export using internal Dafny 4.x flags
        # --bprint:    Print Boogie program translated from Dafny (confirmed working 4.11)
        # --solver-log: Log SMT-Lib queries sent to Z3 (confirmed working 4.11)
        # These are hidden --help-internal flags; --boogie /print: silently fails.
        smt2_path = os.path.join(output_dir, "solver.smt2")
        if try_export_boogie:
            cmd += [f"--bprint", boogie_path, "--solver-log", smt2_path]

        if extra_args:
            cmd.extend(extra_args)

        cmd.append(dfy_file)

        start_ms = time.time() * 1000
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds * 20 + 60,
            )
        except subprocess.TimeoutExpired:
            proc = type('obj', (object,), {
                'stdout': '', 'stderr': 'Process timed out', 'returncode': -1
            })()

        elapsed_ms = time.time() * 1000 - start_ms

        # Save raw output
        with open(os.path.join(output_dir, "stdout.txt"), 'w') as f:
            f.write(proc.stdout)
        with open(os.path.join(output_dir, "stderr.txt"), 'w') as f:
            f.write(proc.stderr)

        # Parse results
        methods = self._parse_csv_log(csv_path, dfy_file)
        text_sections = self._parse_text_log(text_path)
        self._attach_text_sections(methods, text_sections)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        self._apply_stdout_outcomes(methods, combined, dfy_file)
        self._attach_error_messages(methods, combined)

        # Parse summary line
        total_v, total_e, total_oor = 0, 0, 0
        m = _VERIFIED_RE.search(combined)
        if m:
            total_v = int(m.group(1))
            total_e = int(m.group(2))
            total_oor = int(m.group(3)) if m.group(3) else 0

        result = FileVerificationResult(
            dfy_file=dfy_file,
            total_verified=total_v,
            total_errors=total_e,
            total_out_of_resource=total_oor,
            elapsed_ms=elapsed_ms,
            exit_code=proc.returncode,
            dafny_version=self.version,
            methods=methods,
            output_dir=output_dir,
        )

        # Save structured result
        with open(os.path.join(output_dir, "result.json"), 'w') as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

        return result

    def load_from_output_dir(self, dfy_file: str, output_dir: str) -> FileVerificationResult:
        """
        Load a previously-produced Dafny verification run from output_dir.

        This does not invoke Dafny. It parses:
          - results.csv / results.txt
          - stdout.txt / stderr.txt (for error message attachment)

        Intended for resumable experiment pipelines.
        """
        dfy_file = os.path.abspath(dfy_file)
        csv_path = os.path.join(output_dir, "results.csv")
        text_path = os.path.join(output_dir, "results.txt")
        stdout_path = os.path.join(output_dir, "stdout.txt")
        stderr_path = os.path.join(output_dir, "stderr.txt")

        methods = self._parse_csv_log(csv_path, dfy_file)
        text_sections = self._parse_text_log(text_path)
        self._attach_text_sections(methods, text_sections)

        combined = ""
        try:
            with open(stdout_path, encoding="utf-8") as f:
                combined += f.read()
        except Exception:
            pass
        try:
            with open(stderr_path, encoding="utf-8") as f:
                combined += f.read()
        except Exception:
            pass
        self._apply_stdout_outcomes(methods, combined, dfy_file)
        self._attach_error_messages(methods, combined)

        total_v, total_e, total_oor = 0, 0, 0
        m = _VERIFIED_RE.search(combined)
        if m:
            total_v = int(m.group(1))
            total_e = int(m.group(2))
            total_oor = int(m.group(3)) if m.group(3) else 0

        return FileVerificationResult(
            dfy_file=dfy_file,
            total_verified=total_v,
            total_errors=total_e,
            total_out_of_resource=total_oor,
            elapsed_ms=0.0,
            exit_code=0 if total_e == 0 else 4,
            dafny_version=self.version,
            methods=methods,
            output_dir=output_dir,
        )

    def _apply_stdout_outcomes(
        self,
        methods: List[MethodVerificationResult],
        output: str,
        dfy_file: str,
    ) -> None:
        """
        Correct per-method outcomes using stdout/stderr.

        Dafny 4.x CSV logs frequently record timed-out methods as Failed (or
        omit them). For dataset/evaluation correctness, we treat stdout/stderr
        timeout/OOR lines as authoritative.
        """
        if not output:
            return

        timed_out = {m.group(1).strip() for m in _TIMEOUT_STDOUT_RE.finditer(output)}
        out_of_res = {m.group(1).strip() for m in _OOR_STDOUT_RE.finditer(output)}
        out_of_res |= {m.group(1).strip() for m in _OOR_STDOUT_PAREN_RE.finditer(output)}
        if not timed_out and not out_of_res:
            return

        by_name: Dict[str, List[MethodVerificationResult]] = {}
        for m in methods:
            by_name.setdefault(m.method_name, []).append(m)

        for name in timed_out:
            if name in by_name:
                for mm in by_name[name]:
                    mm.outcome = "TimedOut"
            else:
                methods.append(MethodVerificationResult(
                    method_name=name,
                    dfy_file=dfy_file,
                    line=0,
                    vc_type="correctness",
                    outcome="TimedOut",
                    duration_ms=0.0,
                    resource_count=0,
                ))

        for name in out_of_res:
            if name in by_name:
                for mm in by_name[name]:
                    if mm.outcome != "TimedOut":
                        mm.outcome = "OutOfResource"
            else:
                methods.append(MethodVerificationResult(
                    method_name=name,
                    dfy_file=dfy_file,
                    line=0,
                    vc_type="correctness",
                    outcome="OutOfResource",
                    duration_ms=0.0,
                    resource_count=0,
                ))

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _parse_csv_log(
        self, csv_path: str, dfy_file: str
    ) -> List[MethodVerificationResult]:
        """Parse the CSV log produced by --log-format csv."""
        methods = []
        if not os.path.exists(csv_path):
            return methods

        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                display = row.get("TestResult.DisplayName", "")
                outcome_raw = row.get("TestResult.Outcome", "Failed")
                duration_str = row.get("TestResult.Duration", "00:00:00")
                resource_str = row.get("TestResult.ResourceCount", "0")

                m = _CSV_NAME_RE.match(display)
                if m:
                    name = m.group(1)
                    vc_type = m.group(2)
                else:
                    name = display
                    vc_type = "unknown"

                # Normalize outcome
                outcome = self._normalize_outcome(outcome_raw)
                duration_ms = self._parse_duration_ms(duration_str)
                resource = int(resource_str) if resource_str.isdigit() else 0

                methods.append(MethodVerificationResult(
                    method_name=name,
                    dfy_file=dfy_file,
                    line=0,  # filled from text log
                    vc_type=vc_type,
                    outcome=outcome,
                    duration_ms=duration_ms,
                    resource_count=resource,
                ))

        return methods

    def _parse_text_log(self, text_path: str) -> Dict[str, str]:
        """Parse text log, return mapping: 'MethodName (vc_type)' → section text."""
        sections: Dict[str, str] = {}
        if not os.path.exists(text_path):
            return sections

        with open(text_path, encoding='utf-8') as f:
            content = f.read()

        # Split by "Results for ..." headers
        parts = re.split(r'(?=^Results for .+$)', content, flags=re.MULTILINE)
        for part in parts:
            m = re.match(r'^Results for (.+?) \((correctness|well-formedness)\)', part)
            if m:
                key = f"{m.group(1)} ({m.group(2)})"
                sections[key] = part

        return sections

    def _attach_text_sections(
        self,
        methods: List[MethodVerificationResult],
        sections: Dict[str, str],
    ) -> None:
        for method in methods:
            key = f"{method.method_name} ({method.vc_type})"
            if key in sections:
                method.text_log_section = sections[key]
                # Extract assertion batches
                method.assertion_batches = self._parse_assertion_batches(
                    sections[key]
                )

    def _parse_assertion_batches(self, section: str) -> List[AssertionBatch]:
        batches = []
        batch_re = re.compile(
            r'Assertion batch (\d+):\s*\n'
            r'\s*Outcome: (\w+)\s*\n'
            r'\s*Duration: ([\d:\.]+)\s*\n'
            r'\s*Resource count: (\d+)(.*?)(?=\n\s*Assertion batch |\Z)',
            re.DOTALL
        )
        for m in batch_re.finditer(section):
            assertions_text = m.group(5)
            assertions = re.findall(
                r'(\S+\.dfy\(\d+,\d+\): .+)', assertions_text
            )
            batches.append(AssertionBatch(
                batch_id=int(m.group(1)),
                outcome=m.group(2),
                duration_ms=self._parse_duration_ms(m.group(3)),
                resource_count=int(m.group(4)),
                assertions=assertions,
            ))
        return batches

    def _attach_error_messages(
        self,
        methods: List[MethodVerificationResult],
        output: str,
    ) -> None:
        """Attach error messages from Dafny output to methods."""
        # Match errors to methods by checking method name in context
        errors_by_method: Dict[str, List[str]] = {}

        # Pattern: file(line,col): Error: message
        for m in _ERROR_RE.finditer(output):
            err_msg = f"{m.group(1)}({m.group(2)}): {m.group(3)}"
            # Try to match to a method (heuristic)
            for method in methods:
                if method.method_name.lower() in m.group(3).lower():
                    method.error_messages.append(err_msg)
                    break

        # Extract line numbers from error context
        for method in methods:
            if method.line == 0:
                # Try to find line from errors or text log
                line_m = re.search(
                    rf"method\s+{re.escape(method.method_name)}\b.*?\((\d+),",
                    output
                )
                if line_m:
                    method.line = int(line_m.group(1))

    @staticmethod
    def _normalize_outcome(raw: str) -> str:
        raw = raw.strip()
        if raw in ("Passed", "Valid", "Correct"):
            return "Passed"
        if raw in ("TimedOut", "Timeout"):
            return "TimedOut"
        if raw in ("OutOfResource",):
            return "OutOfResource"
        return "Failed"

    @staticmethod
    def _parse_duration_ms(duration_str: str) -> float:
        """Parse HH:MM:SS.ffffff to milliseconds."""
        try:
            parts = duration_str.split(':')
            if len(parts) == 3:
                h, m, s = parts
                total = (int(h) * 3600 + int(m) * 60 + float(s)) * 1000
                return total
        except (ValueError, IndexError):
            pass
        return 0.0

    def verify_single_method(
        self,
        dfy_file: str,
        method_name: str,
        output_dir: str,
    ) -> Optional[MethodVerificationResult]:
        """Verify a single method using --filter-position."""
        result = self.verify_and_collect(
            dfy_file, output_dir,
            extra_args=["--filter-symbol", method_name],
        )
        for m in result.methods:
            if m.method_name == method_name:
                return m
        return None
