"""
MisuAdapted/misu_baseline.py — Misu-adapted two-phase repair engine.

Three modes:
  contextless_repair        Phase 2 only, no plan, no exemplars.
  signature_repair          Phase 1 (plan) → Phase 2 (plan-guided, no exemplars).
  dynamic_few_shot_repair   Phase 1 (plan) → Phase 2 (plan + top-k CoT exemplars).

Soundness constraints (same as DafnyPro baseline):
  - merge_annotations:    Only annotation lines from LLM output; executable lines
                          always taken from base method.
  - validate_signature:   Reject if name/kind/requires/ensures differ from base.
  - assume ban:           assume lines are stripped by merge_annotations.
  - vcs_split gated:      allow_vcs_split controls {:vcs_split_on_every_assert}.
"""

from __future__ import annotations

import dataclasses
import os
import re
import sys
from typing import List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dafnydiag.verifier import DafnyVerifier, MethodVerificationResult as MethodVerifyResult
from DafnyPro.dafnypro_baseline import merge_annotations, validate_signature

from MisuAdapted.prompt_templates import (
    build_repair_plan_prompt,
    build_contextless_prompt,
    build_signature_prompt,
    build_dynamic_few_shot_prompt,
)
from MisuAdapted.retrieval import TFIDFRetriever


_CODE_FENCE_RE = re.compile(r"```(?:dafny)?\s*(.*?)```", re.DOTALL)


def _extract_code_block(text: str) -> Optional[str]:
    m = _CODE_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return None


@dataclasses.dataclass
class MisuRound:
    round_num: int
    result: str          # "resolved" | "unresolved" | "sig_rejected" | "merge_failed" | "parse_failed" | "error"
    detail: str = ""


@dataclasses.dataclass
class MisuRepairResult:
    final_status: str    # "resolved" | "unresolved"
    rounds: List[MisuRound] = dataclasses.field(default_factory=list)
    plan: str = ""


class MisuBaselinePatcher:
    MODES = ("contextless_repair", "signature_repair", "dynamic_few_shot_repair")

    def __init__(
        self,
        llm_client,
        verifier: DafnyVerifier,
        retriever: Optional[TFIDFRetriever],
        mode: str = "dynamic_few_shot_repair",
        max_attempts: int = 3,
        k_exemplars: int = 5,
        allow_vcs_split: bool = True,
        verbose: bool = False,
    ):
        assert mode in self.MODES, f"Unknown mode: {mode}"
        self.llm = llm_client
        self.verifier = verifier
        self.retriever = retriever
        self.mode = mode
        self.max_attempts = max_attempts
        self.k_exemplars = k_exemplars
        self.allow_vcs_split = allow_vcs_split
        self.verbose = verbose

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"  [misu/{self.mode}] {msg}", flush=True)

    def _read_method(self, dfy_file: str, method_name: str) -> Optional[str]:
        """Extract the target method text from source file."""
        from dafnydiag.llm_patcher import MethodLocator
        try:
            with open(dfy_file, encoding="utf-8", errors="replace") as f:
                src = f.read()
            locator = MethodLocator()
            span = locator.find_span(src, method_name)
            if span:
                return src[span.start: span.end]
        except Exception:
            pass
        return None

    def _verify(
        self,
        dfy_file: str,
        method_name: str,
        method_qual: str,
        round_dir: str,
    ) -> Optional[MethodVerifyResult]:
        filter_sym = method_qual or method_name
        try:
            result = self.verifier.verify_and_collect(
                dfy_file, round_dir, try_export_boogie=False,
                extra_args=[f"--filter-symbol:{filter_sym}"],
            )
            for m in result.methods:
                if (m.method_name == method_qual
                        or m.method_name == method_name
                        or m.method_name.endswith("." + method_name)):
                    return m
        except Exception:
            pass
        return None

    def _get_error_output(self, method_result: MethodVerifyResult) -> str:
        lines = list(getattr(method_result, "error_messages", []))
        if not lines:
            lines.append(f"timeout: {method_result.method_name} did not verify within the time limit")
        return "\n".join(lines)

    def repair(
        self,
        dfy_file: str,
        method_name: str,
        method_result: MethodVerifyResult,
        output_dir: str,
        method_qual: str = "",
    ) -> MisuRepairResult:
        os.makedirs(output_dir, exist_ok=True)
        if not method_qual:
            method_qual = method_name

        base_method = self._read_method(dfy_file, method_name)
        if not base_method:
            return MisuRepairResult(
                final_status="unresolved",
                rounds=[MisuRound(0, "error", "could not extract base method")],
            )

        error_text = self._get_error_output(method_result)

        # Phase 1: generate repair plan (skipped for contextless mode)
        plan = ""
        if self.mode in ("signature_repair", "dynamic_few_shot_repair"):
            plan_prompt = build_repair_plan_prompt(base_method, error_text)
            try:
                plan = self.llm.complete(plan_prompt)
                self._log(f"Plan generated ({len(plan)} chars)")
            except Exception as e:
                plan = f"(plan generation failed: {e})"

        # Retrieve exemplars for DFS mode
        exemplars: List[dict] = []
        if self.mode == "dynamic_few_shot_repair" and self.retriever:
            hits = self.retriever.retrieve_mixed(
                query_text=base_method + "\n" + error_text,
                k=self.k_exemplars,
            )
            exemplars = [entry for entry, _ in hits]
            self._log(f"Retrieved {len(exemplars)} exemplars")

        # Read source once for patching
        with open(dfy_file, encoding="utf-8", errors="replace") as f:
            current_source = f.read()

        rounds: List[MisuRound] = []

        for attempt in range(1, self.max_attempts + 1):
            round_dir = os.path.join(output_dir, f"round_{attempt:02d}")
            os.makedirs(round_dir, exist_ok=True)

            # Build Phase 2 prompt
            if self.mode == "contextless_repair":
                prompt = build_contextless_prompt(base_method, error_text)
            elif self.mode == "signature_repair":
                prompt = build_signature_prompt(base_method, error_text, plan)
            else:
                prompt = build_dynamic_few_shot_prompt(base_method, error_text, plan, exemplars)

            # Save prompt
            with open(os.path.join(round_dir, "prompt.txt"), "w", encoding="utf-8") as f:
                f.write(prompt)

            # Call LLM
            try:
                raw_response = self.llm.complete(prompt)
            except Exception as e:
                self._log(f"Round {attempt}: LLM error: {e}")
                rounds.append(MisuRound(attempt, "error", str(e)))
                continue

            with open(os.path.join(round_dir, "llm_response.txt"), "w", encoding="utf-8") as f:
                f.write(raw_response)

            # Extract code block
            candidate_method = _extract_code_block(raw_response)
            if not candidate_method:
                self._log(f"Round {attempt}: no code block found")
                rounds.append(MisuRound(attempt, "parse_failed", "no dafny block in response"))
                continue

            # Merge annotations (soundness: only annotation lines from candidate)
            try:
                merged = merge_annotations(base_method, candidate_method, self.allow_vcs_split)
            except Exception as e:
                self._log(f"Round {attempt}: merge failed: {e}")
                rounds.append(MisuRound(attempt, "merge_failed", str(e)))
                continue

            # Signature validation
            sig_ok, sig_reason = validate_signature(base_method, merged)
            if not sig_ok:
                self._log(f"Round {attempt}: sig rejected: {sig_reason}")
                rounds.append(MisuRound(attempt, "sig_rejected", sig_reason))
                continue

            # Save merged method
            with open(os.path.join(round_dir, "merged_method.dfy"), "w", encoding="utf-8") as f:
                f.write(merged)

            # Patch source file
            from dafnydiag.llm_patcher import MethodLocator
            locator = MethodLocator()
            span = locator.find_span(current_source, method_name)
            if not span:
                rounds.append(MisuRound(attempt, "error", "span not found after merge"))
                continue

            patched_source = current_source[: span.start] + merged + current_source[span.end :]

            # Write alongside original so relative include paths resolve correctly
            base_name, ext = os.path.splitext(os.path.basename(dfy_file))
            work_file = os.path.join(
                os.path.dirname(os.path.abspath(dfy_file)),
                f"_misu_{base_name}_a{attempt}{ext}",
            )
            with open(work_file, "w", encoding="utf-8") as f:
                f.write(patched_source)

            # Also save a copy in round_dir for archival
            with open(os.path.join(round_dir, "patched.dfy"), "w", encoding="utf-8") as f:
                f.write(patched_source)

            # Verify
            m_result = self._verify(work_file, method_name, method_qual, round_dir)
            try:
                os.remove(work_file)
            except OSError:
                pass
            if m_result is None:
                rounds.append(MisuRound(attempt, "error", "verification call failed"))
                continue

            if m_result.method_name and m_result.outcome == "Passed":
                self._log(f"Round {attempt}: RESOLVED")
                rounds.append(MisuRound(attempt, "resolved"))
                # Write final patch
                with open(os.path.join(output_dir, "final_patch.dfy"), "w", encoding="utf-8") as f:
                    f.write(merged)
                return MisuRepairResult(final_status="resolved", rounds=rounds, plan=plan)

            # Update error for next round
            error_text = self._get_error_output(m_result)
            self._log(f"Round {attempt}: unresolved")
            rounds.append(MisuRound(attempt, "unresolved"))

            # For multi-round: update base for next iteration (like DafnyPro adapted mode)
            # Only when merged differs from base (annotations were added)
            if merged.strip() != base_method.strip():
                base_method = merged
                current_source = patched_source

        return MisuRepairResult(final_status="unresolved", rounds=rounds, plan=plan)
