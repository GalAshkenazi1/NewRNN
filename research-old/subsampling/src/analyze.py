"""
analyze.py — Aggregate subsampling JSONs + meta JSONs into a single results CSV.

One row per (alpha, g_ratio, seed, M):
  - mean/std across the n_groups random subsets for that seed
  - also includes full-N metrics from the meta JSON for comparison

Usage:
    python3 research/subsampling/src/analyze.py \\
        --input-dir  data/sweep_july2/subsampling/ \\
        --meta-dir   data/sweep_july2/trajectories/ \\
        --output     data/sweep_july2/results.csv
"""

import argparse
import json
import os
import re
import numpy as np
import pandas as pd


METRICS = ["pr", "pr_n", "explained_var", "log_log_slope", "log_log_r2", "log_log_n_points"]


def load_json(path):
    with open(path) as f:
        return json.load(f)


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate subsampling results to CSV.")
    p.add_argument("--input-dir",  required=True, help="Directory of *_subsampling.json files")
    p.add_argument("--meta-dir",   required=True, help="Directory of *_meta.json files")
    p.add_argument("--output",     required=True, help="Output CSV path")
    return p.parse_args()


def aggregate_subsampling_file(path):
    """
    Parse one *_subsampling.json and return a list of dicts,
    one per (seed, M): mean/std of each metric across groups.
    """
    data = load_json(path)
    N       = data["N_source"]
    alpha   = data["alpha"]
    g_ratio = data["g_ratio"]
    seed    = data["seed"]
    rows = []
    for M_str, groups in data["subsampling"].items():
        M = int(M_str)
        row = {"N": N, "alpha": alpha, "g_ratio": g_ratio, "seed": seed, "M": M}
        for metric in METRICS:
            vals = [g[metric] for g in groups
                    if g[metric] is not None and g[metric] == g[metric]]  # drop None and NaN
            row[f"{metric}_mean"] = float(np.mean(vals)) if vals else float("nan")
            row[f"{metric}_std"]  = float(np.std(vals))  if vals else float("nan")
        rows.append(row)
    return rows


def load_full_n_metrics(meta_dir, N, alpha, g_ratio, seed):
    """Return full_metrics dict from the meta JSON for this (N, alpha, g_ratio, seed)."""
    stem = f"N{N}_alpha{alpha:.2f}_gratio{g_ratio:.2f}_seed{seed}"
    path = os.path.join(meta_dir, stem + "_meta.json")
    if not os.path.isfile(path):
        return {}
    meta = load_json(path)
    return meta.get("full_metrics", {})


def main():
    args = parse_args()

    sub_files = sorted(
        f for f in os.listdir(args.input_dir)
        if f.endswith("_subsampling.json")
    )
    if not sub_files:
        print(f"No subsampling files found in {args.input_dir}")
        return

    all_rows = []
    for fname in sub_files:
        path = os.path.join(args.input_dir, fname)
        rows = aggregate_subsampling_file(path)

        if rows:
            r0 = rows[0]
            full = load_full_n_metrics(
                args.meta_dir, r0["N"], r0["alpha"], r0["g_ratio"], r0["seed"]
            )
            for row in rows:
                for metric in METRICS:
                    row[f"full_{metric}"] = full.get(metric, float("nan"))

        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df = df.sort_values(["alpha", "g_ratio", "seed", "M"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} rows → {args.output}")
    print(f"  Conditions: alpha={sorted(df.alpha.unique())}, g_ratio={sorted(df.g_ratio.unique())}")
    print(f"  M range: {df.M.min()}–{df.M.max()}  |  seeds: {df.seed.nunique()}")


if __name__ == "__main__":
    main()
