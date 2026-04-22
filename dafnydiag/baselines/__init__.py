"""
Baseline implementations for DafnyDiag evaluation.

Three baselines for ablation study and paper comparison:
  1. Z3TuningBaseline    – Z3/SMT parameter tuning only (no diagnosis, no LLM)
  2. RuleOnlyBaseline    – Rule templates only (no LLM, full diagnosis)
  3. LLMDirectBaseline   – Direct LLM annotation (no diagnosis, no multi-layer features)
"""
from .z3_tuning import Z3TuningBaseline
from .rule_only import RuleOnlyBaseline
from .llm_direct import LLMDirectBaseline

__all__ = ["Z3TuningBaseline", "RuleOnlyBaseline", "LLMDirectBaseline"]
