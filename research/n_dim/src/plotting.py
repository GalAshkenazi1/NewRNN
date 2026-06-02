"""
Plotting script for n_dim dimensionality-scaling results.

Usage (from repo root):
    python research/n_dim/src/plotting.py
    python research/n_dim/src/plotting.py --results path/to/results --plots path/to/plots
"""

import argparse
import json
import os
import re
import sys
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALPHA_COLORS = {
    1.0: "#E74C3C",  # red   — Cauchy (heaviest tails)
    1.5: "#3498DB",  # blue
    2.0: "#2ECC71",  # green — Gaussian
}
ALPHA_LABELS = {
    1.0: "α = 1.0 (Cauchy)",
    1.5: "α = 1.5",
    2.0: "α = 2.0 (Gaussian)",
}
ALPHA_FALLBACK_COLOR = "#AAAAAA"

METRICS = ["d_ky", "pr", "svca", "slow_count", "pr_n", "d_2nn"]
METRIC_LABELS = {
    "d_ky":       "Kaplan-Yorke dim  $D_{KY}$",
    "slow_count": "Slow-mode count",
    "pr":         "Participation ratio  PR",
    "pr_n":       "Normalized PR  (PR/N)",
    "svca":       "SVCA reliable dim",
    "d_2nn":      "Two-NN intrinsic dim",
}

_FOLDER_RE = re.compile(
    r"run_(\d+)_([\d]+(?:-[\d]+)*)_([\d]+(?:-[\d]+)*)_(\d{8}T\d{6})$"
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _parse_float_part(s: str) -> float:
    """Convert folder-name float fragment (e.g. '1-5') back to 1.5."""
    return float(s.replace("-", "."))


def load_run(folder_path: str) -> dict | None:
    """
    Load one run folder and return a flat dict of parameters + metrics.
    Returns None if the folder name doesn't match or JSON is missing/malformed.
    Error bands are standard error (std / sqrt(n_seeds)).
    """
    name = os.path.basename(folder_path.rstrip("/"))
    m = _FOLDER_RE.match(name)
    if not m:
        return None

    N        = int(m.group(1))
    alpha    = _parse_float_part(m.group(2))
    g_ratio  = _parse_float_part(m.group(3))
    datetime = m.group(4)

    json_path = os.path.join(folder_path, "results_aggregated.json")
    if not os.path.exists(json_path):
        return None

    try:
        with open(json_path) as f:
            agg = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    # get n_seeds for SE calculation
    n_seeds = 1
    config_path = os.path.join(folder_path, "run_config.json")
    try:
        with open(config_path) as f:
            cfg = json.load(f)
        n_seeds = max(1, cfg.get("successful_seeds", 1))
    except (json.JSONDecodeError, OSError, KeyError):
        pass

    row = {"N": N, "alpha": alpha, "g_ratio": g_ratio, "_datetime": datetime}
    for metric in METRICS:
        if metric in agg:
            std = agg[metric].get("std", np.nan)
            row[metric]           = agg[metric].get("mean", np.nan)
            row[f"{metric}_se"]   = std / np.sqrt(n_seeds)
        else:
            row[metric]           = np.nan
            row[f"{metric}_se"]   = np.nan

    return row


def load_results(results_dir: str) -> pd.DataFrame:
    """
    Discover all run folders under results_dir, load each, and return a
    DataFrame.  When duplicate (N, alpha, g_ratio) exist, keeps the most
    recent run (latest _datetime suffix).
    """
    folders = sorted(glob(os.path.join(results_dir, "run_*")))
    rows = [r for f in folders if (r := load_run(f)) is not None]

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # keep most recent per condition
    df = (
        df.sort_values("_datetime")
          .drop_duplicates(subset=["N", "alpha", "g_ratio"], keep="last")
          .drop(columns=["_datetime"])
          .reset_index(drop=True)
    )
    return df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _alpha_color(alpha: float) -> str:
    return ALPHA_COLORS.get(alpha, ALPHA_FALLBACK_COLOR)


def _alpha_label(alpha: float) -> str:
    return ALPHA_LABELS.get(alpha, f"α = {alpha}")


def _g_ratio_str(g_ratio: float) -> str:
    """Produce the folder-safe string form, e.g. 1.0 → '1-0'."""
    return f"{round(g_ratio, 2)}".replace(".", "-")


def plot_g_ratio(df_gratio: pd.DataFrame, g_ratio: float, plots_dir: str) -> None:
    """Create and save one figure for a single g_ratio slice."""
    alphas = sorted(df_gratio["alpha"].unique())

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle(f"Dimensionality vs N   (g/g* = {g_ratio})", fontsize=14, y=1.01)
    axes_flat = axes.flatten()

    for ax, metric in zip(axes_flat, METRICS):
        for alpha in alphas:
            sub = df_gratio[df_gratio["alpha"] == alpha].sort_values("N")
            if sub.empty:
                continue

            Ns     = sub["N"].values
            vals   = sub[metric].values
            stds   = sub[f"{metric}_se"].values
            color  = _alpha_color(alpha)
            label  = _alpha_label(alpha)

            ax.plot(Ns, vals, "o-", color=color, label=label, linewidth=1.8,
                    markersize=5, zorder=3)
            ax.fill_between(Ns, vals - stds, vals + stds,
                            color=color, alpha=0.15, zorder=2)

        ax.set_xscale("log")
        ax.set_xlabel("N", fontsize=10)
        ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
        ax.set_title(METRIC_LABELS[metric], fontsize=10)

        # tick at every N that appears in the data
        all_Ns = sorted(df_gratio["N"].unique())
        ax.set_xticks(all_Ns)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)

    # shared legend (one entry per alpha, deduped)
    handles, labels = [], []
    for alpha in alphas:
        color = _alpha_color(alpha)
        handles.append(
            plt.Line2D([0], [0], color=color, marker="o", linewidth=1.8, markersize=5)
        )
        labels.append(_alpha_label(alpha))

    fig.legend(handles, labels, loc="upper center", ncol=len(alphas),
               bbox_to_anchor=(0.5, 1.04), fontsize=10, frameon=False)

    fig.tight_layout()

    os.makedirs(plots_dir, exist_ok=True)
    fname = os.path.join(plots_dir, f"dim_vs_N_gratio_{_g_ratio_str(g_ratio)}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fname}")


def plot_all(results_dir: str, plots_dir: str) -> None:
    """Load all results and produce one figure per g_ratio."""
    df = load_results(results_dir)
    if df.empty:
        print("No results found — nothing to plot.", file=sys.stderr)
        return

    print(f"Loaded {len(df)} conditions from {results_dir}")
    for g_ratio in sorted(df["g_ratio"].unique()):
        print(f"Plotting g/g* = {g_ratio} …")
        plot_g_ratio(df[df["g_ratio"] == g_ratio].copy(), g_ratio, plots_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _default_dirs():
    script_dir = Path(__file__).resolve().parent
    results_dir = str(script_dir.parent / "results")
    plots_dir   = str(script_dir.parent / "plots")
    return results_dir, plots_dir


if __name__ == "__main__":
    _def_results, _def_plots = _default_dirs()

    parser = argparse.ArgumentParser(description="Plot n_dim sweep results.")
    parser.add_argument("--results", default=_def_results,
                        help="Path to results directory")
    parser.add_argument("--plots", default=_def_plots,
                        help="Path to plots output directory")
    args = parser.parse_args()

    plot_all(args.results, args.plots)
