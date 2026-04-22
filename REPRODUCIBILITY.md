# Reproducibility Notes

This artifact supports two levels of checking.

## 1. Environment and Smoke Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run.sh check
bash run.sh demo --timeout 30
```

The smoke demo writes new outputs under `evaluation/demo/`, which is ignored by
Git.

## 2. Main Paper Result Checks

The paper's compact result files are already included under `results/`. They
can be inspected directly:

```bash
cat results/post_revision_holdout/post_revision_holdout_summary.json
cat results/holdout_second_review/holdout_second_review_summary.json
cat results/naive_baseline_v1/baseline_summary.csv
cat results/setting_c_v3_nia_retry/summary.json
```

To regenerate the post-revision diagnosis holdout:

```bash
python3 scripts/run_post_revision_holdout_eval.py
```

To regenerate the blind second-review audit for the holdout:

```bash
python3 scripts/run_holdout_second_review.py
```

To recompute paper table summaries from included result files:

```bash
python3 scripts/make_paper_tables.py
```

Some repair and baseline evaluations call external LLM APIs. They require an
API key and may produce non-identical text patches across reruns. The included
CSV/JSON summaries are the result snapshots used by the paper.

## Expected Main Numbers

- RQ1 post-revision holdout: `71/78`.
- Annotation audit: see `results/holdout_second_review/`.
- Setting A same-pool comparison: see `results/naive_baseline_v1/` and
  `results/re_eval_20260414_timeouts_safe_rule_parallel_v2/merged/`.
- Setting C residual repair comparison: see `results/setting_c_v3_nia_retry/`,
  `results/dafnypro_baseline_eval_v3/`, and `results/misu_dfs_v1/`.

## Local Path Policy

Published CSV/JSON files use repository-relative paths such as
`benchmarks/real_projects/...` and `results/...`. They should not contain
machine-specific paths.
