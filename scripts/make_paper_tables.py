#!/usr/bin/env python3
"""
Generate paper-ready CSV tables from DafnyDiag experiment outputs.

This script is intentionally "thin": it does not recompute metrics; it only
transforms already-produced result files into stable, citation-friendly tables.

Inputs (default locations):
  - results/eval_metrics.json                    (RQ1/RQ2 synthetic)
  - results/rq1_real_projects.json               (RQ1 real)
  - results/rq2_system_comparison.csv            (RQ2 synthetic)
  - results/rq2_real_projects_system_comparison.csv (RQ2 real)
  - results/ablation_layers_synth.csv            (Layer ablation on synthetic)

Outputs (default):
  - results/paper_tables/table_rq1.csv
  - results/paper_tables/table_rq2_synth.csv
  - results/paper_tables/table_rq2_real.csv
  - results/paper_tables/table_ablation_layers.csv
"""

import argparse
import csv
import json
import os


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        with open(path, "w", newline="") as f:
            f.write("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def make_rq1_table(eval_metrics_json: str, rq1_real_json: str) -> list[dict]:
    synth = read_json(eval_metrics_json).get("RQ1_diagnosis_accuracy", {})
    real = read_json(rq1_real_json).get("summary", {})

    rows = [
        {
            "dataset": "synthetic (26 failing)",
            "coverage": "100.0%",
            "top1_accuracy": f"{float(synth.get('top1_accuracy', 0.0))*100:.1f}%",
            "top2_accuracy": f"{float(synth.get('top2_accuracy', 0.0))*100:.1f}%",
            "macro_f1": synth.get("macro_f1", ""),
        },
        {
            "dataset": "real (53 failing)",
            "coverage": f"{float(real.get('coverage', 0.0))*100:.1f}%",
            "top1_accuracy": f"{float(real.get('top1_accuracy_overall', 0.0))*100:.1f}%",
            "top2_accuracy": "N/A",
            "macro_f1": real.get("macro_f1", ""),
        },
        {
            "dataset": "real covered-only",
            "coverage": "N/A",
            "top1_accuracy": f"{float(real.get('top1_accuracy_covered', 0.0))*100:.1f}%",
            "top2_accuracy": "N/A",
            "macro_f1": "N/A",
        },
    ]
    return rows


def make_rq2_table(system_csv: str) -> list[dict]:
    rows_in = read_csv(system_csv)
    rows = []
    for r in rows_in:
        rows.append({
            "system": r.get("system", ""),
            "n_samples": r.get("n_samples", ""),
            "n_candidates": r.get("n_repair_candidates", ""),
            "fix_rate": r.get("fix_rate", ""),
            "new_error_rate": r.get("new_error_rate", ""),
            "avg_rounds_fixed": r.get("avg_rounds_fixed", ""),
        })
    return rows


def make_ablation_layers_table(ablation_csv: str) -> list[dict]:
    rows_in = read_csv(ablation_csv)
    rows = []
    for r in rows_in:
        rows.append({
            "config": r.get("config", ""),
            "n_samples": r.get("n_samples", ""),
            "coverage": r.get("coverage", ""),
            "top1_accuracy": r.get("top1_accuracy", ""),
            "macro_f1": r.get("macro_f1", ""),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/paper_tables")
    ap.add_argument("--eval-metrics", default="results/eval_metrics.json")
    ap.add_argument("--rq1-real", default="results/rq1_real_projects.json")
    ap.add_argument("--rq2-synth", default="results/rq2_system_comparison.csv")
    ap.add_argument("--rq2-real", default="results/rq2_real_projects_system_comparison.csv")
    ap.add_argument("--ablation-layers", default="results/ablation_layers_synth.csv")
    args = ap.parse_args()

    rq1_rows = make_rq1_table(args.eval_metrics, args.rq1_real)
    rq2_synth_rows = make_rq2_table(args.rq2_synth)
    rq2_real_rows = make_rq2_table(args.rq2_real)
    ablation_rows = make_ablation_layers_table(args.ablation_layers)

    write_csv(os.path.join(args.out_dir, "table_rq1.csv"), rq1_rows)
    write_csv(os.path.join(args.out_dir, "table_rq2_synth.csv"), rq2_synth_rows)
    write_csv(os.path.join(args.out_dir, "table_rq2_real.csv"), rq2_real_rows)
    write_csv(os.path.join(args.out_dir, "table_ablation_layers.csv"), ablation_rows)

    print("Wrote paper tables to:", args.out_dir)


if __name__ == "__main__":
    main()

