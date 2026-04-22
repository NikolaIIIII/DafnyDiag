"""
LLM-based Dafny timeout root-cause classifier.

Sends the timed-out method source + Dafny error message to an LLM
and asks it to classify the root cause into one of 5 categories.

Designed to:
  1. Replace or complement the rule-based TimeoutDiagnoser for 'unknown' cases.
  2. Provide a measurable LLM accuracy metric (vs manual ground truth).

Usage (standalone evaluation):
    python llm_diagnoser.py --annotations dataset/real_annotations.csv \
                            --samples-root <benchmarks root> \
                            --output results/llm_diag_eval.csv

Usage (programmatic):
    from dafnydiag_new.llm_diagnoser import LLMDiagnoser
    diag = LLMDiagnoser(client=llm_client)
    result = diag.classify(method_source, error_message)
    # result: {"category": "missing_trigger", "confidence": 0.85, "reason": "..."}
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from typing import Optional

VALID_CATEGORIES = [
    "missing_loop_invariant",
    "missing_trigger",
    "complex_bitvector",
    "missing_lemma",
    "nonlinear_arithmetic",
    "unknown",
]

CLASSIFICATION_PROMPT_TEMPLATE = """\
You are an expert in Dafny formal verification. A Dafny method has failed \
verification (timeout or assertion failure). Your task is to classify the \
ROOT CAUSE into exactly ONE of these five categories:

1. missing_loop_invariant  — The method has a loop, but the loop invariant \
is absent or too weak to let Z3 prove the postcondition.
2. missing_trigger         — The method has forall/exists quantifiers with \
no {:trigger} annotation, causing Z3 to do unbounded E-matching.
3. complex_bitvector       — The method involves bit-vector types (bvN) or \
bitwise operations (<<, >>, &, |, ^) that are hard for Z3's BV solver.
4. missing_lemma           — The method needs an auxiliary lemma (a helper \
proof fact) that is not called, making the goal unprovable without it.
5. nonlinear_arithmetic    — The method contains nonlinear arithmetic \
(multiplication, division, or modulo of symbolic variables) that Z3's NIA \
solver cannot decide.

If none of the above clearly applies, output: unknown

=== METHOD SOURCE ===
{method_source}

=== DAFNY ERROR / TIMEOUT MESSAGE ===
{error_message}

=== YOUR ANSWER (JSON only, no explanation outside JSON) ===
Respond with ONLY a JSON object on a single line, in this exact format:
{"category": "<one of the 5 categories or unknown>", "confidence": <0.0-1.0>, \
"reason": "<one sentence explanation>"}
"""


class LLMDiagnoser:
    """
    Wraps an LLM client to classify Dafny timeout root causes.

    Accepts any object with a `.complete(prompt: str) -> str` method,
    or None to use the built-in claude_cli subprocess wrapper.
    """

    def __init__(self, client=None, model: str = "claude-sonnet-4-6",
                 max_retries: int = 2, retry_delay: float = 2.0):
        self._client = client or _make_cli_client(model)
        self._max_retries = max_retries
        self._retry_delay = retry_delay

    def classify(self, method_source: str, error_message: str) -> dict:
        """
        Classify the timeout root cause.

        Returns:
            {
                "category":   str,   # one of VALID_CATEGORIES
                "confidence": float, # 0.0–1.0
                "reason":     str,   # one-sentence explanation
                "raw":        str,   # raw LLM response (for debugging)
                "error":      str | None  # error message if LLM failed
            }
        """
        # Use replace() to avoid .format() choking on { } in Dafny source
        prompt = (CLASSIFICATION_PROMPT_TEMPLATE
                  .replace("{method_source}", method_source[:3000])
                  .replace("{error_message}", error_message[:800]))

        last_error = None
        for attempt in range(self._max_retries + 1):
            try:
                raw = self._client.complete(prompt)
                parsed = _parse_response(raw)
                parsed["raw"] = raw
                parsed["error"] = None
                return parsed
            except Exception as e:
                last_error = str(e)
                if attempt < self._max_retries:
                    time.sleep(self._retry_delay)

        return {
            "category": "unknown",
            "confidence": 0.0,
            "reason": f"LLM call failed: {last_error}",
            "raw": "",
            "error": last_error,
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_response(raw: str) -> dict:
    """Extract JSON from LLM response, tolerating markdown fences."""
    text = raw.strip()

    # Strip markdown code fence if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    text = text.strip()

    # Try to find first {...} block
    match = re.search(r"\{[^{}]+\}", text, re.DOTALL)
    if match:
        text = match.group(0)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: extract fields with regex
        cat_match = re.search(r'"category"\s*:\s*"([^"]+)"', text)
        conf_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
        reason_match = re.search(r'"reason"\s*:\s*"([^"]+)"', text)

        category = cat_match.group(1) if cat_match else "unknown"
        confidence = float(conf_match.group(1)) if conf_match else 0.0
        reason = reason_match.group(1) if reason_match else "parse error"

        data = {"category": category, "confidence": confidence, "reason": reason}

    # Validate category
    category = data.get("category", "unknown")
    if category not in VALID_CATEGORIES:
        # Try to find closest match
        for valid in VALID_CATEGORIES:
            if valid in category or category in valid:
                category = valid
                break
        else:
            category = "unknown"

    confidence = float(data.get("confidence", 0.5))
    confidence = max(0.0, min(1.0, confidence))

    return {
        "category": category,
        "confidence": confidence,
        "reason": str(data.get("reason", "")),
    }


def _make_cli_client(model: str):
    """Create a claude CLI subprocess client."""
    claude_bin = os.environ.get("CLAUDE_CODE_EXECPATH", "claude")

    class _CliClient:
        def __init__(self, binary: str, model: str):
            self.binary = binary
            self.model = model

        def complete(self, prompt: str) -> str:
            result = subprocess.run(
                [self.binary, "-p", f"--model={self.model}",
                 "--allowedTools="],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=60,
                env={**os.environ, "ANTHROPIC_API_KEY": ""},
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"claude CLI error (rc={result.returncode}): "
                    f"{result.stderr[:300]}"
                )
            return result.stdout.strip()

    return _CliClient(binary=claude_bin, model=model)


def _make_glm_client(model: str, api_key: Optional[str] = None):
    """
    Create a Zhipu GLM client (OpenAI-compatible endpoint).

    Supports GLM-4 / GLM-4-Flash / GLM-4-Plus / GLM-4-Air and future GLM-5.
    API docs: https://open.bigmodel.cn/dev/api

    API key priority:
      1. api_key argument
      2. ZHIPU_API_KEY env var
      3. GLM_API_KEY env var
    """
    resolved_key = (
        api_key
        or os.environ.get("ZHIPU_API_KEY")
        or os.environ.get("GLM_API_KEY")
        or ""
    )

    class _GLMClient:
        GLM_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"

        def __init__(self, model: str, api_key: str):
            self.model = model
            self.api_key = api_key

        def complete(self, prompt: str) -> str:
            # Try openai SDK first (OpenAI-compatible); fall back to requests
            try:
                import openai
                client = openai.OpenAI(
                    api_key=self.api_key,
                    base_url=self.GLM_BASE_URL,
                )
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=256,
                )
                return resp.choices[0].message.content.strip()
            except ImportError:
                pass

            # Fallback: raw HTTP via urllib (no extra deps)
            import json as _json
            import urllib.request
            payload = _json.dumps({
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 256,
            }).encode()
            req = urllib.request.Request(
                f"{self.GLM_BASE_URL}/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = _json.loads(resp.read())
            return data["choices"][0]["message"]["content"].strip()

    return _GLMClient(model=model, api_key=resolved_key)


def _make_qwen_client(model: str, api_key: Optional[str] = None,
                      base_url: Optional[str] = None):
    """
    Create a Qwen (通义千问) client.

    Supports two modes:
      1. DashScope cloud API (default):
           base_url = https://dashscope.aliyuncs.com/compatible-mode/v1
           api_key  = DASHSCOPE_API_KEY / QWEN_API_KEY env var

      2. Local / fine-tuned deployment (vLLM / Ollama):
           base_url = http://localhost:8000/v1  (or custom)
           api_key  = "EMPTY" or any non-empty string (vLLM ignores it)

    Both modes use the OpenAI-compatible chat completions endpoint.

    Recommended models (cloud):   qwen-turbo / qwen-plus / qwen-max
    Recommended models (local):   Qwen2.5-7B-Instruct / Qwen2.5-14B-Instruct
                                  (fine-tuned checkpoint path for vLLM)
    """
    DASHSCOPE_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    resolved_key = (
        api_key
        or os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("QWEN_API_KEY")
        or "EMPTY"   # vLLM local mode accepts any non-empty value
    )
    resolved_base = (
        base_url
        or os.environ.get("QWEN_BASE_URL")
        or DASHSCOPE_BASE
    )

    class _QwenClient:
        def __init__(self, model: str, api_key: str, base_url: str):
            self.model = model
            self.api_key = api_key
            self.base_url = base_url

        def complete(self, prompt: str) -> str:
            # Try openai SDK (works for both DashScope and local vLLM)
            try:
                import openai
                client = openai.OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                )
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=256,
                )
                return resp.choices[0].message.content.strip()
            except ImportError:
                pass

            # Fallback: raw HTTP (urllib, no extra deps)
            import json as _json
            import urllib.request
            payload = _json.dumps({
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 256,
            }).encode()
            req = urllib.request.Request(
                f"{self.base_url.rstrip('/')}/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                data = _json.loads(r.read())
            return data["choices"][0]["message"]["content"].strip()

    return _QwenClient(model=model, api_key=resolved_key, base_url=resolved_base)


def make_client(provider: str, model: Optional[str] = None,
                api_key: Optional[str] = None, base_url: Optional[str] = None):
    """
    Factory: create an LLM client by provider name.

    provider  : "claude_cli" | "anthropic" | "glm" | "zhipu" | "qwen"
    model     : provider-specific model name (uses sensible defaults if None)
    api_key   : overrides env-var lookup
    base_url  : for qwen local deployment (vLLM / Ollama); ignored by other providers

    Default models:
      claude_cli  → claude-sonnet-4-6
      anthropic   → claude-sonnet-4-6
      glm / zhipu → glm-4-flash
      qwen        → qwen-turbo  (cloud) / Qwen2.5-7B-Instruct (local if base_url set)
    """
    provider = provider.lower()

    if provider == "claude_cli":
        return _make_cli_client(model or "claude-sonnet-4-6")

    if provider in ("glm", "zhipu"):
        return _make_glm_client(model or "glm-4-flash", api_key=api_key)

    if provider == "qwen":
        default_model = (
            "Qwen2.5-7B-Instruct" if base_url and "localhost" in base_url
            else "qwen-turbo"
        )
        return _make_qwen_client(model or default_model,
                                 api_key=api_key, base_url=base_url)

    if provider == "anthropic":
        import anthropic
        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        m = model or "claude-sonnet-4-6"

        class _AnthropicClient:
            def __init__(self, key, model):
                self._client = anthropic.Anthropic(api_key=key)
                self.model = model

            def complete(self, prompt: str) -> str:
                msg = self._client.messages.create(
                    model=self.model,
                    max_tokens=256,
                    messages=[{"role": "user", "content": prompt}],
                )
                return msg.content[0].text.strip()

        return _AnthropicClient(key=resolved_key, model=m)

    raise ValueError(f"Unknown provider: {provider!r}. "
                     f"Choose from: claude_cli, anthropic, glm, zhipu, qwen")


# ---------------------------------------------------------------------------
# Standalone evaluation: compare LLM vs rule-based on annotated samples
# ---------------------------------------------------------------------------

def _run_eval(annotations_csv: str, samples_root: str, output_csv: str,
              provider: str, model: Optional[str], api_key: Optional[str],
              base_url: Optional[str], max_samples: int):
    import csv
    from pathlib import Path

    client = make_client(provider=provider, model=model,
                         api_key=api_key, base_url=base_url)
    diag = LLMDiagnoser(client=client)

    with open(annotations_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if max_samples > 0:
        rows = rows[:max_samples]

    results = []
    for i, row in enumerate(rows):
        sample_id = row.get("id", i)
        project = row.get("project", "")
        rel_path = row.get("relative_path", "")
        method_name = row.get("method_name", "")
        manual_label = row.get("manual_diagnosis", "unknown")
        auto_label = row.get("auto_diagnosis", "unknown")

        # Try to read method source
        source = ""
        for root in [samples_root, "benchmarks", "."]:
            candidate = Path(root) / project / rel_path
            if candidate.exists():
                source = candidate.read_text(encoding="utf-8", errors="replace")
                break

        error_msg = row.get("manual_evidence", "verification timeout")

        print(f"[{i+1}/{len(rows)}] {project}/{method_name} (manual={manual_label})", flush=True)
        result = diag.classify(source or f"// source not found for {method_name}", error_msg)

        llm_label = result["category"]
        correct = (llm_label == manual_label and manual_label != "unknown")

        results.append({
            "id": sample_id,
            "project": project,
            "method_name": method_name,
            "manual_diagnosis": manual_label,
            "auto_diagnosis": auto_label,
            "llm_diagnosis": llm_label,
            "llm_confidence": result["confidence"],
            "llm_reason": result["reason"],
            "llm_correct": correct,
            "auto_correct": (auto_label == manual_label and manual_label != "unknown"),
            "llm_error": result.get("error") or "",
        })

        if result.get("error"):
            print(f"  ERROR: {result['error']}", flush=True)
        else:
            marker = "✓" if correct else "✗"
            print(f"  LLM={llm_label} (conf={result['confidence']:.2f}) {marker}", flush=True)

    # Write CSV
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Summary
    total = len(results)
    llm_correct = sum(1 for r in results if r["llm_correct"])
    auto_correct = sum(1 for r in results if r["auto_correct"])
    # Exclude unknowns from manual ground truth (can't evaluate)
    evaluable = [r for r in results if r["manual_diagnosis"] != "unknown"]
    n_eval = len(evaluable)
    llm_acc = sum(1 for r in evaluable if r["llm_correct"]) / n_eval if n_eval else 0
    auto_acc = sum(1 for r in evaluable if r["auto_correct"]) / n_eval if n_eval else 0

    print(f"\n=== RESULTS ({total} samples, {n_eval} evaluable) ===")
    print(f"  Rule-based accuracy: {auto_acc:.1%} ({sum(1 for r in evaluable if r['auto_correct'])}/{n_eval})")
    print(f"  LLM accuracy:        {llm_acc:.1%} ({sum(1 for r in evaluable if r['llm_correct'])}/{n_eval})")
    print(f"  Output: {output_csv}")

    # Per-category breakdown
    from collections import defaultdict
    per_cat: dict = defaultdict(lambda: {"llm_ok": 0, "total": 0})
    for r in evaluable:
        cat = r["manual_diagnosis"]
        per_cat[cat]["total"] += 1
        if r["llm_correct"]:
            per_cat[cat]["llm_ok"] += 1
    print("\n  Per-category LLM accuracy:")
    for cat, counts in sorted(per_cat.items()):
        n = counts["total"]
        ok = counts["llm_ok"]
        print(f"    {cat:30s}: {ok}/{n} = {ok/n:.1%}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="LLM diagnosis accuracy evaluator")
    ap.add_argument("--annotations", required=True, help="CSV with manual_diagnosis ground truth")
    ap.add_argument("--samples-root", default="benchmarks", help="Root dir for .dfy source files")
    ap.add_argument("--output", required=True, help="Output CSV path")
    ap.add_argument(
        "--provider",
        default="claude_cli",
        choices=["claude_cli", "anthropic", "glm", "zhipu", "qwen"],
        help="LLM provider (default: claude_cli)",
    )
    ap.add_argument(
        "--model",
        default=None,
        help=(
            "Model name. Defaults per provider: "
            "claude_cli/anthropic→claude-sonnet-4-6, "
            "glm/zhipu→glm-4-flash, "
            "qwen→qwen-turbo (cloud) or Qwen2.5-7B-Instruct (local)"
        ),
    )
    ap.add_argument("--api-key", default=None,
                    help="API key (overrides env var DASHSCOPE_API_KEY / ZHIPU_API_KEY etc.)")
    ap.add_argument(
        "--base-url", default=None,
        help=(
            "Custom API base URL for local deployment. "
            "e.g. http://localhost:8000/v1 for vLLM, "
            "http://localhost:11434/v1 for Ollama. "
            "Only used by --provider qwen (also respects QWEN_BASE_URL env var)."
        ),
    )
    ap.add_argument("--max-samples", type=int, default=0, help="Limit samples (0=all)")
    args = ap.parse_args()

    _run_eval(
        annotations_csv=args.annotations,
        samples_root=args.samples_root,
        output_csv=args.output,
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        base_url=getattr(args, "base_url", None),
        max_samples=args.max_samples,
    )
