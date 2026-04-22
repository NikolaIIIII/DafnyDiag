"""
Baseline 3: Pure LLM Direct Annotation (no diagnosis, no multi-layer features).

Approach:
  - Feed raw Dafny source + error message directly to LLM
  - No feature extraction, no rule-based diagnosis, no Boogie/SMT2 analysis
  - LLM generates fixes based solely on source text + error output
  - Auto-apply + re-verify

This simulates "just ask the LLM to fix the code" without DafnyDiag's structured pipeline.
Ablation: DafnyDiag_full - (features + diagnosis) = LLMDirectBaseline.

Key difference from DafnyDiag:
  DafnyDiag: source + Boogie + SMT2 features → structured diagnosis → guided LLM prompt
  This:       source + error text → unguided LLM prompt
"""

import os
import re
import json
from dataclasses import dataclass, field
from typing import List, Optional

from ..verifier import DafnyVerifier, FileVerificationResult
from ..validator import SuggestionValidator, RepairHistory
from ..suggester import AnnotationSuggestion, SuggestionResult
from ..diagnoser import Diagnosis


@dataclass
class LLMDirectResult:
    method_name: str
    dfy_file: str
    repair_history: Optional[RepairHistory] = None
    prompts_used: List[str] = field(default_factory=list)
    llm_responses: List[str] = field(default_factory=list)
    final_status: str = "unresolved"

    @property
    def success(self) -> bool:
        return self.final_status == "resolved"


class LLMDirectBaseline:
    """
    Baseline: give raw source + Dafny error output to LLM, ask it to fix directly.

    No structured diagnosis. No feature extraction.
    Prompt: "Here is the Dafny code and the error. Fix it."
    """

    def __init__(
        self,
        llm_client,
        dafny_path: str = "dafny",
        timeout_seconds: int = 30,
        max_repair_rounds: int = 3,
        cores: int = 4,
        verbose: bool = True,
    ):
        if llm_client is None:
            raise ValueError("LLMDirectBaseline requires an LLM client")
        self.llm = llm_client
        self.verifier = DafnyVerifier(
            dafny_path=dafny_path,
            timeout_seconds=timeout_seconds,
            cores=cores,
        )
        self.validator = SuggestionValidator(self.verifier)
        self.max_repair_rounds = max_repair_rounds
        self.verbose = verbose

    def repair(
        self,
        dfy_file: str,
        method_name: str,
        output_dir: str,
        file_result: Optional[FileVerificationResult] = None,
        error_text: str = "",
    ) -> LLMDirectResult:
        """
        Direct LLM repair: no diagnosis, no features.
        Iteratively ask LLM to fix the method until it verifies.
        """
        os.makedirs(output_dir, exist_ok=True)

        result = LLMDirectResult(method_name=method_name, dfy_file=dfy_file)

        try:
            with open(dfy_file, encoding="utf-8") as f:
                full_source = f.read()
        except Exception as e:
            self._log(f"  Cannot read {dfy_file}: {e}")
            return result

        method_source = self._extract_method_source(full_source, method_name)

        # Get error text if not provided
        if not error_text and file_result:
            error_text = self._collect_error_text(file_result, method_name)

        current_file = dfy_file
        current_source = full_source
        all_suggestions: List[AnnotationSuggestion] = []

        for round_num in range(1, self.max_repair_rounds + 1):
            self._log(f"  LLM-direct round {round_num}...")

            prompt = self._build_prompt(method_name, method_source, error_text, round_num)
            result.prompts_used.append(prompt)

            try:
                response = self.llm.complete(prompt)
            except Exception as e:
                self._log(f"  LLM error: {e}")
                break

            result.llm_responses.append(response)

            # Parse LLM response: expect either full method or annotations
            suggestion = self._parse_llm_response(response, method_name)
            all_suggestions.append(suggestion)

            # Validate this round
            round_dir = os.path.join(output_dir, f"round_{round_num}")

            # Use a synthetic SuggestionResult
            dummy_diag = Diagnosis(
                category="unknown", category_label="LLM Direct",
                confidence=1.0, severity="high"
            )
            sr = SuggestionResult(
                category="llm_direct",
                diagnosis=dummy_diag,
                suggestions=[suggestion],
                llm_used=True,
            )

            outcome = self.validator.validate_suggestion(
                current_file, method_name, suggestion, round_dir, round_num
            )

            if outcome.result == "verified":
                result.final_status = "resolved"
                self._log(f"  → VERIFIED in round {round_num}")
                break
            elif outcome.result == "still_failed":
                # Update error text from new run for next round
                if outcome.modified_file:
                    current_file = outcome.modified_file
                    try:
                        with open(current_file) as f:
                            current_source = f.read()
                        method_source = self._extract_method_source(current_source, method_name)
                    except Exception:
                        pass

                # Re-run to get new error text
                new_result = self.verifier.verify_and_collect(
                    current_file,
                    os.path.join(round_dir, "verify"),
                    try_export_boogie=False,
                )
                error_text = self._collect_error_text(new_result, method_name)
                self._log(f"  Still failed. Error: {error_text[:80]}...")
            else:
                self._log(f"  Apply failed, retrying with original file...")

        # Build a RepairHistory from rounds
        result.repair_history = RepairHistory(
            original_file=dfy_file,
            method_name=method_name,
            final_status=result.final_status,
            total_rounds=min(self.max_repair_rounds, len(result.llm_responses)),
        )

        # Save result
        out = {
            "method_name": method_name,
            "final_status": result.final_status,
            "total_rounds": len(result.llm_responses),
            "prompts": [p[:300] + "..." for p in result.prompts_used],
        }
        with open(os.path.join(output_dir, "llm_direct_result.json"), "w") as f:
            json.dump(out, f, indent=2)

        self._log(f"  → LLM-direct baseline: {result.final_status}")
        return result

    def _build_prompt(
        self,
        method_name: str,
        method_source: str,
        error_text: str,
        round_num: int,
    ) -> str:
        """Build the direct LLM prompt WITHOUT any diagnosis information."""
        round_note = "" if round_num == 1 else f"\n\nThis is attempt {round_num}. Previous attempt did not fully fix the issue."

        return f"""You are a Dafny 4.x formal verification expert. The following Dafny method fails to verify.{round_note}

## Method: {method_name}
```dafny
{method_source}
```

## Verification Error
```
{error_text or "(no specific error message — verification timed out or could not prove postcondition)"}
```

## Task
Add annotations (invariants, asserts, lemma calls, triggers) to make this method verify successfully in Dafny 4.x.
Do NOT change the method signature, requires, or ensures clauses.
Only add annotations inside the method body or just before the method.

## Output format
Return ONLY valid Dafny 4.x code. Surround the fixed method with ```dafny ... ```.
After the code block, add a brief explanation of what you changed and why.
"""

    def _parse_llm_response(self, response: str, method_name: str) -> AnnotationSuggestion:
        """
        Parse LLM response, extracting the suggested code changes.
        Returns an AnnotationSuggestion (type=rewrite for full method replacement,
        or add_invariant/add_assert for partial modifications).
        """
        # Look for code block
        code_match = re.search(r'```dafny\s*(.*?)```', response, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()
            # Determine type from content
            if "invariant" in code and "while" in code:
                stype = "add_invariant"
            elif code.count("\n") > 20:
                stype = "rewrite"
            else:
                stype = "add_assert"
        else:
            # No code block: use raw response as comment
            code = "// LLM suggestion:\n" + "\n".join(
                f"// {line}" for line in response[:400].split("\n")
            )
            stype = "rewrite"

        # Extract explanation
        explanation = response[response.rfind("```") + 3:].strip()[:200] if "```" in response else response[:200]

        return AnnotationSuggestion(
            suggestion_type=stype,
            location_hint=f"Method: {method_name}",
            code=code,
            explanation=explanation,
            confidence="medium",
            source="llm",
        )

    @staticmethod
    def _extract_method_source(full_source: str, method_name: str) -> str:
        pattern = rf'(?:^|\n)[ \t]*(?:ghost\s+|static\s+|opaque\s+)*(?:method|function|lemma|predicate)\s+{re.escape(method_name)}\b'
        match = re.search(pattern, full_source, re.MULTILINE)
        if not match:
            return full_source[:2000]  # fallback: first 2000 chars

        start = match.start()
        if full_source[start] == '\n':
            start += 1

        brace_depth = 0
        in_body = False
        for i in range(start, len(full_source)):
            c = full_source[i]
            if c == '{':
                brace_depth += 1
                in_body = True
            elif c == '}':
                brace_depth -= 1
                if in_body and brace_depth == 0:
                    return full_source[start:i + 1]
        return full_source[start:start + 2000]

    @staticmethod
    def _collect_error_text(file_result: FileVerificationResult, method_name: str) -> str:
        """Collect verification error text for the target method."""
        errors = []
        for m in file_result.methods:
            if m.method_name == method_name:
                errors.extend(m.error_messages)
                if m.text_log_section:
                    errors.append(m.text_log_section[:400])
        return "\n".join(errors[:5])

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)
