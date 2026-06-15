"""
Per-seed (realization-level) plotting for n_dim dimensionality-scaling
results. Unlike plotting.py (which plots aggregated mean +/- SE, optionally
overlaying seed scatter via --per-realization), this module works directly
from results_by_seed.csv and visualizes the full seed-to-seed distribution
as a scatter of individual seed values vs N (no mean/SE lines) — useful for
spotting conditions with high realization variance or bimodal seed outcomes
that get washed out by averaging.

Plot families:
  - by-gratio : one figure per g_ratio, 2x3 grid of metrics, scatter of
                 seed values vs N, one color per alpha
  - by-alpha  : one figure per alpha, 2x3 grid of metrics, scatter of
                 seed values vs N, one color per g_ratio

Reuses constants/helpers (METRICS, METRIC_LABELS, _alpha_color, _float_str,
_apply_axis_style, load_results_by_seed, etc.) from plotting.py.

CLI usage (from repo root):
    python research/n_dim/src/plotting_by_seed.py by-gratio
    python research/n_dim/src/plotting_by_seed.py by-alpha -i path/to/results -o path/to/plots
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting import (
    METRICS,
    METRIC_LABELS,
    _add_alpha_legend,
    _add_g_ratio_legend,
    _alpha_color,
    _apply_axis_style,
    _default_dirs,
    _float_str,
    _g_ratio_color,
    load_results_by_seed,
)


# ---------------------------------------------------------------------------
# Shared grouped-scatter helper
# ---------------------------------------------------------------------------


def _grouped_scatter(
    ax, df_panel: pd.DataFrame, metric: str, all_Ns: list, groups: list, color_fn, jitter: float = 0.05
) -> None:
    """
    Draw one metric panel: scatter every individual seed value vs N (log-x),
    one color per group (alpha or g_ratio). Groups are spread apart with a
    fixed log-x offset, plus a small random jitter within each group, so
    overlapping groups/points remain distinguishable.
    """
    n_groups = len(groups)

    for gi, group_val in enumerate(groups):
        color = color_fn(group_val)
        offset = (gi - (n_groups - 1) / 2) * jitter * 2.5

        for N in all_Ns:
            vals = df_panel[(df_panel["_group"] == group_val) & (df_panel["N"] == N)][metric].dropna().values
            if len(vals) == 0:
                continue
            x = N * np.exp(offset + np.random.uniform(-jitter * 0.4, jitter * 0.4, size=len(vals)))
            ax.scatter(x, vals, color=color, alpha=0.6, s=20, edgecolors="none", zorder=3)

    _apply_axis_style(ax, all_Ns)
    ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
    ax.set_title(METRIC_LABELS[metric], fontsize=10)


def _filter_by_seed_df(df: pd.DataFrame, max_N, only_vals, col: str) -> pd.DataFrame:
    df = df if max_N is None else df[df["N"] <= max_N].copy()
    if only_vals is not None:
        df = df[df[col].isin(only_vals)].copy()
    return df


# ---------------------------------------------------------------------------
# Plot family: by-gratio (seed scatter grouped by alpha)
# ---------------------------------------------------------------------------


def plot_by_gratio_seeds(
    df_by_seed: pd.DataFrame,
    output_dir: str,
    *,
    max_N: int | None = None,
    only_alphas: list | None = None,
) -> None:
    """
    One figure per g_ratio: 2x3 grid of metric panels, scatter of individual
    seed values vs N (log-x), one color per alpha. Saved as
    `seeds_by_gratio_<g_ratio>.png`.
    """
    df = _filter_by_seed_df(df_by_seed, max_N, only_alphas, "alpha")
    if df.empty:
        print("No results to plot (by-gratio-seeds).", file=sys.stderr)
        return

    os.makedirs(output_dir, exist_ok=True)
    all_alphas = sorted(df["alpha"].unique())
    all_Ns = sorted(df["N"].unique())

    for g_ratio in sorted(df["g_ratio"].unique()):
        df_g = df[df["g_ratio"] == g_ratio].copy()
        df_g["_group"] = df_g["alpha"]

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        fig.suptitle(f"Per-seed dimensionality vs N   (g/g* = {g_ratio})", fontsize=14, y=0.99)

        for ax, metric in zip(axes.flatten(), METRICS):
            _grouped_scatter(ax, df_g, metric, all_Ns, all_alphas, lambda a: _alpha_color(a, all_alphas))

        _add_alpha_legend(fig, all_alphas, y=0.93)
        fig.tight_layout(rect=(0, 0, 1, 0.90))

        fname = os.path.join(output_dir, f"seeds_by_gratio_{_float_str(g_ratio)}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# Plot family: by-alpha (seed scatter grouped by g_ratio)
# ---------------------------------------------------------------------------


def plot_by_alpha_seeds(
    df_by_seed: pd.DataFrame,
    output_dir: str,
    *,
    max_N: int | None = None,
    only_g_ratios: list | None = None,
) -> None:
    """
    One figure per alpha: 2x3 grid of metric panels, scatter of individual
    seed values vs N (log-x), one color per g_ratio. Saved as
    `seeds_by_alpha_<alpha>.png`.
    """
    df = _filter_by_seed_df(df_by_seed, max_N, only_g_ratios, "g_ratio")
    if df.empty:
        print("No results to plot (by-alpha-seeds).", file=sys.stderr)
        return

    os.makedirs(output_dir, exist_ok=True)
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns = sorted(df["N"].unique())

    for alpha in sorted(df["alpha"].unique()):
        df_a = df[df["alpha"] == alpha].copy()
        df_a["_group"] = df_a["g_ratio"]

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        fig.suptitle(f"Per-seed dimensionality vs N   (α = {alpha})", fontsize=14, y=0.99)

        for ax, metric in zip(axes.flatten(), METRICS):
            _grouped_scatter(ax, df_a, metric, all_Ns, all_g_ratios, lambda g: _g_ratio_color(g, all_g_ratios))

        _add_g_ratio_legend(fig, all_g_ratios, y=0.93)
        fig.tight_layout(rect=(0, 0, 1, 0.90))

        fname = os.path.join(output_dir, f"seeds_by_alpha_{_float_str(alpha)}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot per-seed n_dim sweep results.")
    sub = parser.add_subparsers(dest="command", required=True)
    _def_results, _def_plots = _default_dirs()

    p_gratio = sub.add_parser("by-gratio", help="One figure per g_ratio, seed scatter x alpha")
    p_gratio.add_argument("--input-dir", "-i", nargs="+", default=[_def_results])
    p_gratio.add_argument("--output-dir", "-o", default=_def_plots)
    p_gratio.add_argument("--max-n", type=int, default=None)
    p_gratio.add_argument("--only-alphas", nargs="+", type=float, default=None)

    p_alpha = sub.add_parser("by-alpha", help="One figure per alpha, seed scatter x g_ratio")
    p_alpha.add_argument("--input-dir", "-i", nargs="+", default=[_def_results])
    p_alpha.add_argument("--output-dir", "-o", default=_def_plots)
    p_alpha.add_argument("--max-n", type=int, default=None)
    p_alpha.add_argument("--only-g-ratios", nargs="+", type=float, default=None)

    args = parser.parse_args()

    df_by_seed = load_results_by_seed(args.input_dir)
    if df_by_seed.empty:
        print("No results found — nothing to plot.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(df_by_seed)} seed rows from {', '.join(args.input_dir)}")

    if args.command == "by-gratio":
        plot_by_gratio_seeds(df_by_seed, args.output_dir, max_N=args.max_n, only_alphas=args.only_alphas)
    elif args.command == "by-alpha":
        plot_by_alpha_seeds(df_by_seed, args.output_dir, max_N=args.max_n, only_g_ratios=args.only_g_ratios)
