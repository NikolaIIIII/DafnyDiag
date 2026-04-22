## Misu-Adapted Repair Baseline

Adapted from Misu et al., FSE '24 "Towards AI-Assisted Synthesis of Verified Dafny Methods."
This baseline reproduces the core DFS (dynamic few-shot) pipeline from that paper and adapts
it to the *timeout repair* task (rather than spec-from-scratch synthesis).

---

### Paper Adaptation Notes

| Misu original | Adapted here |
|---|---|
| Phase 1: generate spec from NL description | Phase 1: generate repair plan from verifier error |
| Phase 2: DFS with MBPP-DFY-50 exemplars | Phase 2: DFS with MBPP-DFY-50 + resolved repair pairs |
| Metric: # verified out of 50 MBPP tasks | Metric: resolved/total on 119-method timeout pool |
| Exemplar selection: TF-IDF cosine similarity | Same |
| k=5 exemplars | k=5 default; boosted for repair-pair entries |

**Three modes** corresponding to Misu §3.2 RQ1/RQ2/RQ3:

| Mode | Phase 1 | Phase 2 | Misu analogue |
|------|---------|---------|---------------|
| `contextless_repair` | — | Failing method + error only | RQ1 (no context) |
| `signature_repair` | Repair plan (LLM) | Plan-guided repair | RQ2 (specification context) |
| `dynamic_few_shot_repair` | Repair plan (LLM) | Plan + top-k CoT exemplars | RQ3/DFS |

---

### Corpus

Two tiers (mirroring Misu §3.2 / §3.4.3):

**Faithful** — MBPP-DFY-50 (50 verified methods from dafny-synthesis benchmark).
Annotation pattern exemplars only; no paired failing version.

**Augmented** — DafnyDiag Setting C + DafnyPro resolved repair cases.
Actual (failing, fixed) pairs with diff-ed annotations.
Results using augmented exemplars **must be labelled "augmented-corpus"** in reports.

Build/inspect corpus:
```bash
python3 MisuAdapted/corpus.py --project-root . --rebuild
```

---

### Soundness

Same constraints as DafnyPro baseline:
1. `merge_annotations`: only annotation lines from LLM; executable lines always from base.
2. `validate_signature`: rejects if name/kind/requires/ensures differ.
3. `assume` ban: stripped unconditionally.
4. `{:vcs_split_on_every_assert}`: allowed only when `--allow-vcs-split` (default: True).
5. Budget attrs (`timeLimitMultiplier`, `resourceLimit`): always forbidden.

---

### Run

From `.`:

```bash
# Dynamic few-shot (default, best mode)
python3 MisuAdapted/run_misu_eval.py \
  --api-key "$ZHIPU_API_KEY" \
  --mode dynamic_few_shot_repair \
  --output-dir results/misu_dfs_v1

# Signature repair (ablation: plan, no exemplars)
python3 MisuAdapted/run_misu_eval.py \
  --api-key "$ZHIPU_API_KEY" \
  --mode signature_repair \
  --output-dir results/misu_sig_v1

# Contextless (ablation: no plan, no exemplars)
python3 MisuAdapted/run_misu_eval.py \
  --api-key "$ZHIPU_API_KEY" \
  --mode contextless_repair \
  --output-dir results/misu_ctx_v1

# Smoke test (5 samples, DFS)
python3 MisuAdapted/run_misu_eval.py \
  --api-key "$ZHIPU_API_KEY" \
  --mode dynamic_few_shot_repair \
  --max-samples 5 \
  --output-dir results/misu_smoke
```

---

### Output Schema

Same format as DafnyPro / Setting C:
- `per_sample.json` — one row per method with `misu_status`, `misu_mode`, `round_results`
- `per_sample.csv` — CSV version
- `summary.json` — aggregated fix rate, Wilson CI, by-project, by-category
- `run.log` — timestamped per-sample log

---

### Known Limitations

- Multi-round base evolution: in round N>1, the base method evolves (annotations accumulate). Same as DafnyPro `adapted` mode.
- Phase 1 plan quality: depends entirely on the LLM; errors in the plan can misdirect Phase 2.
- Corpus size: augmented corpus is small (~few dozen entries); retrieval quality depends heavily on MBPP-DFY-50 for most queries.
- `validate_signature` multi-line requires: same limitation as DafnyPro baseline (see DafnyPro/README.md).
