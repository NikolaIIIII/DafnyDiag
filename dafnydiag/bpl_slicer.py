"""
Boogie IR Interprocedural Slicer for NIA-via-Induction Detection.

Problem: The rule scorer diagnoses `missing_lemma` when a called induction-framework
lemma (LemmaDivInductionAuto, LemmaMulInductionAuto, …) fails, because it sees only
the proximate cause (unresolved callee call).  The ultimate root cause is nonlinear
arithmetic (NIA) inside the induction predicate – invisible at the caller's Dafny
source level but detectable by following the call one hop.

Solution: Three-layer analysis triggered when top diagnosis is `missing_lemma`:
  Layer 1 – Lambda-arg scan (Dafny source): extracts lambda body passed to InductionAuto
             calls and checks for NIA operators. Covers the majority of real cases.
  Layer 2 – Boogie one-hop slice: finds the failing callee's Boogie procedure in the
             same .bpl file and checks its body for NIA operators.
  Layer 3 – Name heuristic: if the method calls any known *Auto / *InductionAuto lemma,
             assign moderate confidence (catches opaque predicates like DivAuto(n)).

References: Path B blind-annotation study (n=49 dafny-libraries samples);
            Section IV-A of the DafnyDiag paper (ISSRE 2026 submission).
"""

import os
import re
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Known induction / automation lemma name patterns (Layer 1 & 3)
# ---------------------------------------------------------------------------

INDUCTION_LEMMA_PATTERNS: List[str] = [
    r"LemmaDivInductionAuto(?:Forall)?",
    r"LemmaMulInductionAuto(?:Forall)?",
    r"LemmaModInductionAuto(?:Forall)?",
    r"LemmaDivAuto",
    r"LemmaModAuto",
    r"LemmaMulAuto",
    r"DivInductionAuto",
    r"MulInductionAuto",
    r"ModInductionAuto",
    r"LemmaInductionAuto",
]

# Combined alternation regex (pre-compiled once)
_INDUCTION_CALL_RE = re.compile(
    r"\b(" + "|".join(INDUCTION_LEMMA_PATTERNS) + r")\s*\("
)

# NIA operator patterns checked inside lambda bodies (Dafny source)
_NIA_IN_LAMBDA = [
    (re.compile(r"\b\w+\s*/\s*\w+"), "/"),   # a / b
    (re.compile(r"\b\w+\s*\*\s*\w+"), "*"),   # a * b
    (re.compile(r"\b\w+\s*%\s*\w+"),  "%"),   # a % b
]

# NIA in Boogie IR bodies (mul *, div keyword, mod keyword)
_NIA_IN_BOOGIE = [
    re.compile(r"\b\w+\s*\*\s*\w+"),          # a * b
    re.compile(r"\bdiv\b"),                    # integer division keyword
    re.compile(r"\bmod\b"),                    # modulo keyword
    re.compile(r"\(\*\s+\w+\s+\w+"),          # SMT2-style (* a b) embedded in BPL
]


# ---------------------------------------------------------------------------
# Boogie BPL index
# ---------------------------------------------------------------------------

class BPLIndex:
    """
    Parses a Dafny-generated Boogie .bpl file and indexes all procedure and
    implementation bodies by (mangled) name.

    Dafny mangles Dafny names:  LemmaDivDecreases  →  DivMod.LemmaDivDecreases
    We support suffix matching so callers can look up by short name.
    """

    def __init__(self, bpl_path: str) -> None:
        self._path = bpl_path
        self._procs: Optional[Dict[str, str]] = None   # name → body text

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self._procs is not None:
            return
        self._procs = {}
        try:
            with open(self._path, encoding="utf-8", errors="replace") as fh:
                content = fh.read()
        except OSError:
            return

        # Match `procedure` or `implementation` declarations and brace-delimit bodies.
        header_re = re.compile(
            r"\b(procedure|implementation)\s+"
            r"([A-Za-z_$#][A-Za-z0-9_.$#']*)"   # mangled name
        )
        for m in header_re.finditer(content):
            name = m.group(2)
            # Find opening brace of the body (skip signature up to first '{')
            pos = m.end()
            brace_start = content.find("{", pos)
            if brace_start == -1:
                continue
            # Balance braces
            depth = 1
            i = brace_start + 1
            while i < len(content) and depth > 0:
                ch = content[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                i += 1
            body = content[brace_start:i]
            # Keep the longer body if we see both `procedure` and `implementation`
            if name not in self._procs or len(body) > len(self._procs[name]):
                self._procs[name] = body

    # ------------------------------------------------------------------
    def get_body(self, short_name: str) -> Optional[str]:
        """
        Return the body of a Boogie procedure whose mangled name ends with
        `.short_name` or `#short_name` or equals `short_name`.
        Returns None if not found.
        """
        self._load()
        if self._procs is None:
            return None
        # Exact match first
        if short_name in self._procs:
            return self._procs[short_name]
        # Suffix match (Dafny module-qualified names)
        suffix_dot  = "." + short_name
        suffix_hash = "#" + short_name
        for k, v in self._procs.items():
            if k.endswith(suffix_dot) or k.endswith(suffix_hash):
                return v
        return None

    def callee_names(self, body: str) -> List[str]:
        """Extract short names of all `call ProcName(` targets in a Boogie body."""
        raw = re.findall(r"\bcall\s+([A-Za-z_$#][A-Za-z0-9_.$#']*)\s*\(", body)
        # Return both the full mangled name and the short suffix
        result = []
        for r in raw:
            result.append(r)
            if "." in r:
                result.append(r.rsplit(".", 1)[-1])
        return list(dict.fromkeys(result))   # deduplicate, preserve order

    @classmethod
    def from_output_dir(cls, output_dir: str) -> Optional["BPLIndex"]:
        """Convenience constructor; returns None if no .bpl found."""
        bpl_path = os.path.join(output_dir, "boogie.bpl")
        if not os.path.isfile(bpl_path):
            return None
        return cls(bpl_path)


# ---------------------------------------------------------------------------
# Per-layer detectors
# ---------------------------------------------------------------------------

def _layer1_lambda_scan(method_source: str) -> Tuple[bool, float, List[str]]:
    """
    Layer 1: find calls to InductionAuto-family lemmas and scan the lambda
    argument body for NIA operators.

    Returns (found, confidence, evidence_list).
    """
    if not method_source:
        return False, 0.0, []

    src = re.sub(r"//[^\n]*", "", method_source)   # strip single-line comments
    evidence: List[str] = []
    max_conf = 0.0

    for m in _INDUCTION_CALL_RE.finditer(src):
        callee = m.group(1)
        call_start = m.end() - 1   # position of opening '('

        # Extract argument list by brace-balancing
        depth = 1
        i = call_start + 1
        while i < len(src) and depth > 0:
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
            i += 1
        arg_text = src[call_start:i]

        # Look for lambda expressions: `u => expr` or `(u, v) => expr`
        # We extract the body after `=>`
        lambda_re = re.compile(
            r"(?:\([^)]*\)|\w+)\s*=>\s*(.{1,300}?)(?=,\s*\w+\s*=>|$)",
            re.DOTALL,
        )
        for lm in lambda_re.finditer(arg_text):
            body_snippet = lm.group(1)[:150]
            for pat, op in _NIA_IN_LAMBDA:
                if pat.search(body_snippet):
                    evidence.append(
                        f"Lambda passed to {callee}(…) contains NIA operator '{op}': "
                        f"'…{body_snippet[:60].strip()}…'"
                    )
                    max_conf = max(max_conf, 0.85)
                    break   # one op per lambda is enough

    return max_conf > 0, max_conf, evidence


def _layer2_boogie_slice(
    method_name: str,
    bpl_index: BPLIndex,
) -> Tuple[bool, float, List[str]]:
    """
    Layer 2: one-hop Boogie callee analysis.

    Finds the method's Boogie procedure, enumerates its callee calls, and
    checks each callee's body for NIA operators.

    Returns (found, confidence, evidence_list).
    """
    evidence: List[str] = []
    max_conf = 0.0

    method_body = bpl_index.get_body(method_name)
    if not method_body:
        return False, 0.0, []

    for callee in bpl_index.callee_names(method_body):
        callee_body = bpl_index.get_body(callee)
        if not callee_body:
            continue

        nia_found = any(pat.search(callee_body) for pat in _NIA_IN_BOOGIE)
        if not nia_found:
            continue

        # Higher confidence if it's a known induction/Auto lemma
        is_known_induction = bool(_INDUCTION_CALL_RE.search(callee + "("))
        conf = 0.75 if is_known_induction else 0.60

        # Classify operator found
        ops_found = []
        if re.search(r"\b\w+\s*\*\s*\w+", callee_body):
            ops_found.append("*")
        if re.search(r"\bdiv\b", callee_body):
            ops_found.append("div")
        if re.search(r"\bmod\b", callee_body):
            ops_found.append("mod")

        label = " [induction-framework]" if is_known_induction else ""
        evidence.append(
            f"Callee '{callee}'{label} Boogie body contains NIA ops: "
            f"{', '.join(ops_found) or '(detected)'}"
        )
        max_conf = max(max_conf, conf)

    return max_conf > 0, max_conf, evidence


def _layer3_name_heuristic(method_source: str) -> Tuple[bool, float, List[str]]:
    """
    Layer 3: name-based heuristic.

    If the method calls any known *Auto / *InductionAuto lemma, assign
    moderate confidence (catches opaque Auto predicates like DivAuto(n)
    that hide NIA behind a function symbol).

    Returns (found, confidence, evidence_list).
    """
    if not method_source:
        return False, 0.0, []

    src = re.sub(r"//[^\n]*", "", method_source)
    names_found = list(dict.fromkeys(_INDUCTION_CALL_RE.findall(src)))
    if not names_found:
        return False, 0.0, []

    evidence = [
        f"Method calls induction/Auto lemma(s): {', '.join(names_found)} "
        f"(likely NIA delegation behind opaque Auto predicate)"
    ]
    return True, 0.55, evidence


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_nia_via_induction(
    method_source: str,
    method_name: str,
    output_dir: str,
) -> Dict:
    """
    Run three-layer NIA-via-induction analysis.

    Call this when the rule scorer has provisionally diagnosed `missing_lemma`
    and `unresolved_function_count` (or equivalent) is elevated.

    Returns::

        {
          "nia_via_induction": bool,   # revise diagnosis to nonlinear_arithmetic?
          "confidence":        float,  # revised confidence (0 if not detected)
          "evidence":          list,   # human-readable evidence strings
          "layer_used":        str,    # which layer fired first
        }
    """
    result: Dict = {
        "nia_via_induction": False,
        "confidence": 0.0,
        "evidence": [],
        "layer_used": "none",
    }

    # --- Layer 1: lambda argument scan (fastest, most reliable) ---
    found, conf, evid = _layer1_lambda_scan(method_source)
    if found:
        result.update(
            nia_via_induction=True,
            confidence=conf,
            evidence=evid,
            layer_used="lambda_arg",
        )
        return result

    # --- Layer 2: Boogie one-hop callee analysis ---
    bpl_index = BPLIndex.from_output_dir(output_dir) if output_dir else None
    if bpl_index:
        found, conf, evid = _layer2_boogie_slice(method_name, bpl_index)
        if found:
            result.update(
                nia_via_induction=True,
                confidence=conf,
                evidence=evid,
                layer_used="boogie_1hop",
            )
            return result

    # --- Layer 3: name heuristic (lowest confidence, broadest catch) ---
    found, conf, evid = _layer3_name_heuristic(method_source)
    if found:
        result.update(
            nia_via_induction=True,
            confidence=conf,
            evidence=evid,
            layer_used="name_heuristic",
        )

    return result
