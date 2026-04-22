# DafnyDiag Artifact

DafnyDiag diagnoses Dafny verification timeouts by combining Dafny source
signals, Boogie/SMT evidence, rule-based scoring, optional LLM corroboration,
and validation by rerunning Dafny on candidate repairs.

This directory is a cleaned artifact export. It keeps the code, annotations,
benchmark snapshots, paper sources, and result summaries needed to inspect and
reproduce the paper's main claims. Large solver logs, debug runs, LaTeX build
files, nested Git histories, and local machine paths were excluded.

## Repository Layout

- `dafnydiag/`: main diagnosis and repair code.
- `dafnydiag_new/`: experimental/newer pipeline components kept for scripts
  that still import them.
- `scripts/`: data collection, evaluation, table generation, and audit scripts.
- `DafnyPro/`, `MisuAdapted/`: adapted baselines.
- `dataset/`: annotated samples and dataset metadata.
- `benchmarks/synthetic/`: small synthetic Dafny benchmarks.
- `benchmarks/real_projects/`: selected real-project snapshots used by the
  paper.
- `results/`: compact result summaries for paper tables and audits.
- `QRS2026/`: paper source, final PDF, class file, and referenced figures.

## Setup

The artifact expects Python 3.10+ and Dafny 4.11.0. Dafny normally bundles Z3.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run.sh check
```

If `dafny` is not on `PATH`, set:

```bash
export DAFNY_PATH=/path/to/dafny
```

LLM-based runs are optional. They require provider keys through environment
variables such as `ZHIPU_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`.
No API key is included in this artifact.

## Quick Commands

```bash
bash run.sh check
bash run.sh demo --timeout 30
bash run.sh analyze benchmarks/synthetic/cat1_loop_invariant/array_copy.dfy
```

For paper-level commands and expected outputs, see `REPRODUCIBILITY.md`.

## License Status

A project-level open-source license has not been selected in this export. See
`LICENSE_PENDING.md` before publishing to GitHub. Third-party benchmark and
template notices are listed in `THIRD_PARTY_NOTICES.md`.
