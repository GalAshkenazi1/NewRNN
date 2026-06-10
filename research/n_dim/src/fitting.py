"""
Power-law fitting for n_dim dimensionality-scaling results.

Computes fits of the form  log10(y) = beta*log10(N) + c  per (alpha, g_ratio)
group, mirroring the least-squares pattern used for Two-NN in
src/analysis.jl. Orchestrates plotting by calling into plotting.py:
fits are computed once, then handed to plot_powerlaw_by_gratio and
plot_powerlaw_by_alpha.

See plotting.md for documentation and CLI examples.

CLI usage (from repo root):
    python research/n_dim/src/fitting.py --metric pr
    python research/n_dim/src/fitting.py --metric d_ky -i path/to/results -o path/to/plots
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import plotting


def fit_power_law(N: np.ndarray, y: np.ndarray) -> dict:
    """
    Fit log10(y) = beta*log10(N) + c via least squares.

    Drops non-positive y values (and corresponding N) before fitting, since
    log10 is undefined for them. Returns {"beta", "intercept", "r2"}, with
    NaNs if fewer than 2 valid points remain.
    """
    N = np.asarray(N, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = (y > 0) & np.isfinite(N) & np.isfinite(y)
    N, y = N[mask], y[mask]

    if len(N) < 2:
        return {"beta": np.nan, "intercept": np.nan, "r2": np.nan}

    log_N, log_y = np.log10(N), np.log10(y)
    beta, intercept = np.polyfit(log_N, log_y, 1)

    pred = beta * log_N + intercept
    ss_res = np.sum((log_y - pred) ** 2)
    ss_tot = np.sum((log_y - log_y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {"beta": beta, "intercept": intercept, "r2": r2}


def fit_power_law_by_group(df: pd.DataFrame, metric: str, group_cols: list) -> pd.DataFrame:
    """
    Apply fit_power_law per group (e.g. group_cols=["alpha", "g_ratio"]),
    fitting `metric` vs N within each group. Returns a tidy DataFrame with
    the group columns plus beta, intercept, r2.
    """
    rows = []
    for keys, sub in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        fit = fit_power_law(sub["N"].values, sub[metric].values)
        row = dict(zip(group_cols, keys))
        row.update(fit)
        rows.append(row)
    return pd.DataFrame(rows)


def run_powerlaw_analysis(df: pd.DataFrame, metric: str, output_dir: str, *,
                            max_N: int | None = None,
                            only_alphas: list | None = None) -> pd.DataFrame:
    """
    Compute power-law fits of `metric` vs N once (per alpha, g_ratio group),
    then produce both the by-gratio and by-alpha log-log plots via
    plotting.py. Returns the fits DataFrame.
    """
    df_filtered = plotting._filter_df(df, max_N, only_alphas)
    fits = fit_power_law_by_group(df_filtered, metric, group_cols=["alpha", "g_ratio"])

    plotting.plot_powerlaw_by_gratio(df_filtered, fits, metric, output_dir,
                                       max_N=max_N, only_alphas=only_alphas)
    plotting.plot_powerlaw_by_alpha(df_filtered, fits, metric, output_dir,
                                      max_N=max_N, only_alphas=only_alphas)

    return fits


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results_dir, plots_dir = plotting._default_dirs()

    parser = argparse.ArgumentParser(description="Fit and plot power-laws for n_dim sweep results.")
    parser.add_argument("--input-dir", "-i", nargs="+", default=[results_dir],
                         help="One or more input directories (default: results/)")
    parser.add_argument("--output-dir", "-o", default=plots_dir,
                         help="Output directory for plots")
    parser.add_argument("--metric", default="pr", choices=plotting.METRICS,
                         help="Metric to fit as a power law of N (default: pr)")
    parser.add_argument("--max-n", type=int, default=None,
                         help="Drop conditions with N > max-n")
    parser.add_argument("--only-alphas", nargs="+", type=float, default=None,
                         help="Keep only these alpha values")

    args = parser.parse_args()

    df = plotting.load_results(args.input_dir)
    if df.empty:
        print("No results found — nothing to fit.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(df)} conditions from {', '.join(args.input_dir)}")

    fits = run_powerlaw_analysis(df, args.metric, args.output_dir,
                                   max_N=args.max_n, only_alphas=args.only_alphas)

    print(fits.to_string(index=False))
