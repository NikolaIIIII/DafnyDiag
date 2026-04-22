## DafnyPro Baseline (Algorithm 1) for Timeout Repair

This folder contains a reproduction of DafnyPro's Algorithm 1 evaluated on
DafnyDiag's *timeout repair* pool.  Two modes are provided with distinct
soundness and comparability guarantees:

---

### Modes

#### `adapted` (default)
- **Purpose:** Direct comparison against DafnyDiag Setting D (diagnostic-driven repair).
- **Defaults:** N=3 attempts, timeout=10s per method, `{:vcs_split_on_every_assert}` **allowed**.
- **Use when:** reporting "DafnyPro-style baseline vs. Setting D" in the same paper table.

#### `faithful`
- **Purpose:** Closer reproduction of the DafnyPro paper setup (Algorithm 1, §4.1).
- **Defaults:** N=10 attempts, timeout=10s per method, `{:vcs_split_on_every_assert}` **forbidden**.
- **Use when:** evaluating DafnyPro's core mechanisms independently of DafnyDiag's budget.

**These two modes must not be mixed in the same table row.**  The `adapted` mode
is calibrated to DafnyDiag's residual pool and budget; `faithful` is a standalone
reproduction of the DafnyPro pipeline.

---

### Components

| Component | What it does |
|-----------|-------------|
| diff-checker + merge | Accept only annotation-line insertions from LLM output; executable/spec lines always taken from base |
| `assume` ban | `assume` is **always** stripped from merged output, regardless of mode |
| signature validation | Reject any candidate where name / kind / `requires` / `ensures` differs from base |
| syntax-fix re-merge | After each syntax-fix sub-round, LLM output is re-merged against the original base method and re-validated before being accepted |
| non-inductive invariant pruning | Greedily remove invariant lines cited in verifier errors; re-verify pruned candidate |
| hint augmentation | 8 problem-independent tactics retrieved by pattern matching (Appendix A.3) |
| multi-round verifier feedback | Up to N attempts; verifier output fed into next-round prompt |

---

### Soundness guarantees

1. **No `assume`:** `merge_annotations` explicitly filters `assume` lines. The merged
   output cannot contain `assume` regardless of what the LLM returns.
2. **No code edits:** Non-annotation (executable/spec) lines are always taken from
   the base method.  The diff-check uses a skeleton comparison that ignores attributes
   and comments; any skeleton mismatch falls back to a conservative SequenceMatcher
   that still never changes non-annotation lines.
3. **Syntax-fix cannot bypass diff-check:** After each syntax-fix LLM call, the
   result is re-merged against the original base method (`merge_annotations`) and
   then re-validated with `validate_signature`.  A syntax fix that drifts the method
   name, kind, `requires`, or `ensures` is rejected (`sig_rejected`).
4. **`{:vcs_split_on_every_assert}` gated by mode:** Allowed only in `adapted`.
5. **Budget attrs always forbidden:** `timeLimitMultiplier`, `resourceLimit` are
   stripped regardless of mode.

---

### Known limitations (not yet addressed)

- **Multi-line requires/ensures:** `validate_signature` extracts clause starters
  line-by-line.  Continuations using `&&` on the next line (common in dafny-libraries)
  are not joined, so a LLM that reformats multi-line clauses onto one line may pass
  validation even if the content is subtly different.  The name+kind check is always
  exact; requires/ensures is best-effort.
- **Parameter / return type changes:** Not validated by `validate_signature`.  The
  diff-check catches most cases (params are in anchor lines), but complex generic
  types might not be normalized identically.
- **current_source evolution:** In `adapted` mode, `current_source` evolves across
  rounds (later rounds patch the previous round's output).  The diff-check always
  compares against the current round's `base_method`, not the original file.  This
  is consistent with Algorithm 1's iterative intent but means annotations accumulate.

---

### Run

From `.`:

```bash
# adapted mode — comparison with DafnyDiag Setting D (N=3, 10s, vcs-split allowed)
python3 DafnyPro/run_dafnypro_baseline_timeout_eval.py \
  --api-key "$ZHIPU_API_KEY" \
  --mode adapted \
  --output-dir results/dafnypro_baseline_adapted_v1

# faithful mode — closer to DafnyPro paper (N=10, 10s, no vcs-split)
python3 DafnyPro/run_dafnypro_baseline_timeout_eval.py \
  --api-key "$ZHIPU_API_KEY" \
  --mode faithful \
  --output-dir results/dafnypro_baseline_faithful_v1

# Smoke test (3 samples, adapted)
python3 DafnyPro/run_dafnypro_baseline_timeout_eval.py \
  --api-key "$ZHIPU_API_KEY" \
  --mode adapted \
  --max-samples 3 \
  --output-dir results/dafnypro_baseline_smoke
```

All CLI flags (`--max-attempts`, `--timeout`, `--allow-vcs-split` / `--no-vcs-split`)
override the mode defaults when explicitly provided.
