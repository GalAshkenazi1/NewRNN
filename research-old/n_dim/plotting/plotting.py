"""
Plotting library for n_dim dimensionality-scaling results.

Plot families, all built on shared loading/styling helpers:
  - by-gratio : one figure per g_ratio, 2x3 grid of metrics, lines per alpha vs N
  - by-metric : one figure per metric, grid of g_ratio panels, lines per alpha vs N
  - by-alpha  : one figure per alpha, 2x3 grid of metrics, lines per g_ratio vs N
  - surface   : one figure per metric, one 2D (alpha, g_ratio) heatmap panel per N

Power-law fit plots (PR(N) ~ N^beta etc.) live in fitting.py, which calls
back into plot_powerlaw_by_gratio / plot_powerlaw_by_alpha defined here.

See plotting.md for full documentation and usage examples.

CLI usage (from repo root):
    python research/n_dim/src/plotting.py by-gratio
    python research/n_dim/src/plotting.py by-metric -i path/to/results -o path/to/plots
    python research/n_dim/src/plotting.py by-alpha --per-realization
    python research/n_dim/src/plotting.py surface

NOTE: The 'plotting.md' documentation describes the plotting options and conventions. If anything
changes in the code, you should update the documentation there as well to keep them in sync.
"""

import argparse
import json
import os
import re
import sys
from glob import glob
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, TwoSlopeNorm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 - registers 3d projection

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Previous hand-picked alpha color scheme — kept for reference/comparison,
# not used by _alpha_color anymore (see item 6: now sampled from viridis).
ALPHA_COLORS_LEGACY = {
    1.0: "#E74C3C",  # red    — Cauchy (heaviest tails)
    1.25: "#E67E22",  # orange
    1.5: "#3498DB",  # blue
    1.75: "#9B59B6",  # purple
    2.0: "#2ECC71",  # green  — Gaussian
}
ALPHA_LABELS = {
    1.0: "α = 1.0 (Cauchy)",
    1.25: "α = 1.25",
    1.5: "α = 1.5",
    1.75: "α = 1.75",
    2.0: "α = 2.0 (Gaussian)",
}

METRICS = ["d_ky", "pr", "svca", "slow_count", "pr_n", "d_2nn"]
METRIC_LABELS = {
    "d_ky": "Kaplan-Yorke dim  $D_{KY}$",
    "slow_count": "Slow-mode count",
    "pr": "Participation ratio  PR",
    "pr_n": "Normalized PR  (PR/N)",
    "svca": "SVCA reliable dim",
    "d_2nn": "Two-NN intrinsic dim",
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


def _parse_folder_name(folder_path: str):
    """Return (N, alpha, g_ratio, datetime) parsed from a run folder name, or None."""
    name = os.path.basename(folder_path.rstrip("/"))
    m = _FOLDER_RE.match(name)
    if not m:
        return None
    N = int(m.group(1))
    alpha = _parse_float_part(m.group(2))
    g_ratio = _parse_float_part(m.group(3))
    datetime = m.group(4)
    return N, alpha, g_ratio, datetime


def load_run(folder_path: str) -> dict | None:
    """
    Load one run folder and return a flat dict of parameters + aggregated metrics.
    Returns None if the folder name doesn't match or JSON is missing/malformed.
    Error bands are standard error (std / sqrt(n_seeds)).
    """
    parsed = _parse_folder_name(folder_path)
    if parsed is None:
        return None
    N, alpha, g_ratio, datetime = parsed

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
            row[metric] = agg[metric].get("mean", np.nan)
            row[f"{metric}_se"] = std / np.sqrt(n_seeds)
        else:
            row[metric] = np.nan
            row[f"{metric}_se"] = np.nan

    return row


def load_results(input_dirs) -> pd.DataFrame:
    """
    Discover all run folders under one or more input directories, load each,
    and return a DataFrame of aggregated (mean/SE) metrics.

    When duplicate (N, alpha, g_ratio) exist across directories, keeps the
    most recent run (latest _datetime suffix).

    input_dirs: str or list[str]
    """
    if isinstance(input_dirs, str):
        input_dirs = [input_dirs]

    all_folders = []
    for rdir in input_dirs:
        all_folders.extend(sorted(glob(os.path.join(rdir, "run_*"))))

    rows = [r for f in all_folders if (r := load_run(f)) is not None]

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df = (
        df.sort_values("_datetime")
        .drop_duplicates(subset=["N", "alpha", "g_ratio"], keep="last")
        .drop(columns=["_datetime"])
        .reset_index(drop=True)
    )
    return df


def load_run_by_seed(folder_path: str) -> pd.DataFrame | None:
    """
    Load one run folder's results_by_seed.csv, tagging each row with
    (N, alpha, g_ratio) parsed from the folder name. Returns None if the
    folder name doesn't match or the CSV is missing/malformed.
    """
    parsed = _parse_folder_name(folder_path)
    if parsed is None:
        return None
    N, alpha, g_ratio, datetime = parsed

    csv_path = os.path.join(folder_path, "results_by_seed.csv")
    if not os.path.exists(csv_path):
        return None

    try:
        df = pd.read_csv(csv_path)
    except (pd.errors.ParserError, OSError):
        return None

    df = df.copy()
    df["N"] = N
    df["alpha"] = alpha
    df["g_ratio"] = g_ratio
    df["_datetime"] = datetime
    return df


def load_results_by_seed(input_dirs) -> pd.DataFrame:
    """
    Discover all run folders under one or more input directories and
    concatenate their per-seed results (results_by_seed.csv), tagged with
    (N, alpha, g_ratio). Used for per_realization=True plotting.

    When duplicate (N, alpha, g_ratio) exist across directories, keeps rows
    from the most recent run (latest _datetime suffix).

    input_dirs: str or list[str]
    """
    if isinstance(input_dirs, str):
        input_dirs = [input_dirs]

    all_folders = []
    for rdir in input_dirs:
        all_folders.extend(sorted(glob(os.path.join(rdir, "run_*"))))

    frames = [d for f in all_folders if (d := load_run_by_seed(f)) is not None]

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    # keep most recent run per (N, alpha, g_ratio)
    latest = (
        df[["N", "alpha", "g_ratio", "_datetime"]]
        .drop_duplicates()
        .sort_values("_datetime")
        .drop_duplicates(subset=["N", "alpha", "g_ratio"], keep="last")
    )
    df = df.merge(latest, on=["N", "alpha", "g_ratio", "_datetime"], how="inner")
    return df.drop(columns=["_datetime"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Color / styling helpers
# ---------------------------------------------------------------------------


def _alpha_color(alpha: float, all_alphas) -> str:
    """
    Color for a given alpha, sampled from viridis based on alpha's rank
    within the sorted set of all alphas in the current dataset.
    """
    all_alphas = sorted(all_alphas)
    if len(all_alphas) <= 1:
        pos = 0.5
    else:
        pos = all_alphas.index(alpha) / (len(all_alphas) - 1)
    return cm.viridis(pos)


def _alpha_label(alpha: float) -> str:
    return ALPHA_LABELS.get(alpha, f"α = {alpha}")


def _g_ratio_color(g_ratio: float, all_g_ratios) -> tuple:
    """
    Diverging color for a given g_ratio, centered on g_ratio == 1.0
    (neutral). Subcritical (g_ratio < 1) -> cold/blue end; supercritical
    (g_ratio > 1) -> hot/red end. Uses coolwarm with a TwoSlopeNorm centered
    at 1.0.
    """
    vals = list(all_g_ratios)
    vmin, vmax = min(vals + [1.0]), max(vals + [1.0])
    if vmin == vmax:
        return cm.coolwarm(0.5)
    norm = TwoSlopeNorm(vcenter=1.0, vmin=vmin, vmax=vmax)
    return cm.coolwarm(norm(g_ratio))


def _g_ratio_label(g_ratio: float) -> str:
    return f"$g/g^*$ = {g_ratio}"


def _apply_axis_style(ax, all_Ns, xlabel: str = "N") -> None:
    """Shared log-x / ticks / grid styling for a metric subplot."""
    ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_xticks(sorted(all_Ns))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)


def _compute_global_ylims(df: pd.DataFrame, metrics) -> dict:
    """
    Returns {metric: (ymin, ymax)} computed across the full df (with SE bands
    included), with ~5% padding. NaN-only metrics are omitted.

    Used by plot_by_metric when fixate_y=True (see plotting.md — fixate_y is
    a no-op for plot_by_gratio / plot_by_alpha).
    """
    ylims = {}
    for metric in metrics:
        if metric not in df.columns:
            continue
        se_col = f"{metric}_se"
        lo = df[metric] - df.get(se_col, 0)
        hi = df[metric] + df.get(se_col, 0)
        lo, hi = lo.dropna(), hi.dropna()
        if lo.empty or hi.empty:
            continue
        ymin, ymax = float(lo.min()), float(hi.max())
        pad = 0.05 * (ymax - ymin) if ymax > ymin else 0.5
        ylims[metric] = (ymin - pad, ymax + pad)
    return ylims


def _scatter_realizations(
    ax, sub_by_seed: pd.DataFrame, metric: str, color, jitter: float = 0.03
):
    """Scatter individual seed values for one (group, N) series with log-x jitter."""
    for N, grp in sub_by_seed.groupby("N"):
        vals = grp[metric].dropna().values
        if len(vals) == 0:
            continue
        jittered_x = N * np.exp(np.random.uniform(-jitter, jitter, size=len(vals)))
        ax.scatter(
            jittered_x, vals, color=color, alpha=0.35, s=14, zorder=2, edgecolors="none"
        )


# ---------------------------------------------------------------------------
# Plot family: by-gratio
# ---------------------------------------------------------------------------


def plot_by_gratio(
    df: pd.DataFrame,
    output_dir: str,
    *,
    df_by_seed: pd.DataFrame | None = None,
    fixate_y: bool = False,
    per_realization: bool = False,
    max_N: int | None = None,
    only_alphas: list | None = None,
) -> None:
    """
    One figure per g_ratio: 2x3 grid of metric panels, one line per alpha
    (vs N, log-x). fixate_y is accepted for interface consistency but is a
    no-op here (see plotting.md).
    """
    df = _filter_df(df, max_N, only_alphas)
    if df.empty:
        print("No results to plot (by-gratio).", file=sys.stderr)
        return

    if per_realization and df_by_seed is None:
        raise ValueError("per_realization=True requires df_by_seed")
    if df_by_seed is not None:
        df_by_seed = _filter_df(df_by_seed, max_N, only_alphas)

    os.makedirs(output_dir, exist_ok=True)
    all_alphas = sorted(df["alpha"].unique())
    all_Ns = sorted(df["N"].unique())

    for g_ratio in sorted(df["g_ratio"].unique()):
        df_g = df[df["g_ratio"] == g_ratio]

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        fig.suptitle(f"Dimensionality vs N   (g/g* = {g_ratio})", fontsize=14, y=0.99)
        axes_flat = axes.flatten()

        for ax, metric in zip(axes_flat, METRICS):
            for alpha in all_alphas:
                sub = df_g[df_g["alpha"] == alpha].sort_values("N")
                if sub.empty:
                    continue
                color = _alpha_color(alpha, all_alphas)
                label = _alpha_label(alpha)

                ax.plot(
                    sub["N"],
                    sub[metric],
                    "o-",
                    color=color,
                    label=label,
                    linewidth=1.8,
                    markersize=5,
                    zorder=3,
                )
                ax.fill_between(
                    sub["N"],
                    sub[metric] - sub[f"{metric}_se"],
                    sub[metric] + sub[f"{metric}_se"],
                    color=color,
                    alpha=0.15,
                    zorder=2,
                )

                if per_realization:
                    sub_seed = df_by_seed[
                        (df_by_seed["alpha"] == alpha)
                        & (df_by_seed["g_ratio"] == g_ratio)
                    ]
                    _scatter_realizations(ax, sub_seed, metric, color)

            _apply_axis_style(ax, all_Ns)
            ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
            ax.set_title(METRIC_LABELS[metric], fontsize=10)

        _add_alpha_legend(fig, all_alphas, y=0.93)
        fig.tight_layout(rect=(0, 0, 1, 0.90))

        fname = os.path.join(output_dir, f"dim_vs_N_gratio_{_float_str(g_ratio)}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# Plot family: by-metric
# ---------------------------------------------------------------------------


def plot_by_metric(
    df: pd.DataFrame,
    output_dir: str,
    *,
    df_by_seed: pd.DataFrame | None = None,
    fixate_y: bool = False,
    per_realization: bool = False,
    max_N: int | None = None,
    only_alphas: list | None = None,
) -> None:
    """
    One figure per metric: grid of g_ratio panels (5 per row), one line per
    alpha (vs N, log-x). If fixate_y=True, y-axis limits for each metric are
    computed once across the whole dataset and applied to every panel of
    that metric's figure.
    """
    df = _filter_df(df, max_N, only_alphas)
    if df.empty:
        print("No results to plot (by-metric).", file=sys.stderr)
        return

    if per_realization and df_by_seed is None:
        raise ValueError("per_realization=True requires df_by_seed")
    if df_by_seed is not None:
        df_by_seed = _filter_df(df_by_seed, max_N, only_alphas)

    os.makedirs(output_dir, exist_ok=True)
    all_alphas = sorted(df["alpha"].unique())
    all_Ns = sorted(df["N"].unique())
    g_ratios = sorted(df["g_ratio"].unique())

    ylims = _compute_global_ylims(df, METRICS) if fixate_y else {}

    ncols = 5
    nrows = int(np.ceil(len(g_ratios) / ncols)) if g_ratios else 1

    for metric in METRICS:
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(4.5 * ncols, 4 * nrows), squeeze=False
        )
        fig.suptitle(f"Metric: {METRIC_LABELS[metric]} vs N", fontsize=14, y=0.99)
        axes_flat = axes.flatten()

        for idx, g_ratio in enumerate(g_ratios):
            ax = axes_flat[idx]
            df_g = df[df["g_ratio"] == g_ratio]

            for alpha in all_alphas:
                sub = df_g[df_g["alpha"] == alpha].sort_values("N")
                if sub.empty:
                    continue
                color = _alpha_color(alpha, all_alphas)
                label = _alpha_label(alpha)

                ax.plot(
                    sub["N"],
                    sub[metric],
                    "o-",
                    color=color,
                    label=label,
                    linewidth=1.8,
                    markersize=5,
                    zorder=3,
                )
                ax.fill_between(
                    sub["N"],
                    sub[metric] - sub[f"{metric}_se"],
                    sub[metric] + sub[f"{metric}_se"],
                    color=color,
                    alpha=0.15,
                    zorder=2,
                )

                if per_realization:
                    sub_seed = df_by_seed[
                        (df_by_seed["alpha"] == alpha)
                        & (df_by_seed["g_ratio"] == g_ratio)
                    ]
                    _scatter_realizations(ax, sub_seed, metric, color)

            _apply_axis_style(ax, all_Ns)
            ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
            ax.set_title(f"$g/g^*$ = {g_ratio}", fontsize=11)
            if metric in ylims:
                ax.set_ylim(*ylims[metric])

        for idx in range(len(g_ratios), len(axes_flat)):
            fig.delaxes(axes_flat[idx])

        _add_alpha_legend(fig, all_alphas, y=0.95)
        fig.tight_layout(rect=(0, 0, 1, 0.92))

        fname = os.path.join(output_dir, f"dim_vs_N_metric_{metric}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# Plot family: by-alpha
# ---------------------------------------------------------------------------


def plot_by_alpha(
    df: pd.DataFrame,
    output_dir: str,
    *,
    df_by_seed: pd.DataFrame | None = None,
    fixate_y: bool = False,
    per_realization: bool = False,
    max_N: int | None = None,
    only_g_ratios: list | None = None,
) -> None:
    """
    One figure per alpha: 2x3 grid of metric panels, one line per g_ratio
    (vs N, log-x), colored with a diverging colormap centered at g/g* = 1
    (cold = subcritical, hot = supercritical). fixate_y is accepted for
    interface consistency but is a no-op here (see plotting.md).
    """
    df = df if max_N is None else df[df["N"] <= max_N].copy()
    if only_g_ratios is not None:
        df = df[df["g_ratio"].isin(only_g_ratios)].copy()
    if df.empty:
        print("No results to plot (by-alpha).", file=sys.stderr)
        return

    if per_realization and df_by_seed is None:
        raise ValueError("per_realization=True requires df_by_seed")
    if df_by_seed is not None:
        df_by_seed = (
            df_by_seed if max_N is None else df_by_seed[df_by_seed["N"] <= max_N].copy()
        )
        if only_g_ratios is not None:
            df_by_seed = df_by_seed[df_by_seed["g_ratio"].isin(only_g_ratios)].copy()

    os.makedirs(output_dir, exist_ok=True)
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns = sorted(df["N"].unique())

    for alpha in sorted(df["alpha"].unique()):
        df_a = df[df["alpha"] == alpha]

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        fig.suptitle(
            f"Dimensionality vs N   ({_alpha_label(alpha)})", fontsize=14, y=0.99
        )
        axes_flat = axes.flatten()

        for ax, metric in zip(axes_flat, METRICS):
            for g_ratio in all_g_ratios:
                sub = df_a[df_a["g_ratio"] == g_ratio].sort_values("N")
                if sub.empty:
                    continue
                color = _g_ratio_color(g_ratio, all_g_ratios)
                label = _g_ratio_label(g_ratio)

                ax.plot(
                    sub["N"],
                    sub[metric],
                    "o-",
                    color=color,
                    label=label,
                    linewidth=1.8,
                    markersize=5,
                    zorder=3,
                )
                ax.fill_between(
                    sub["N"],
                    sub[metric] - sub[f"{metric}_se"],
                    sub[metric] + sub[f"{metric}_se"],
                    color=color,
                    alpha=0.15,
                    zorder=2,
                )

                if per_realization:
                    sub_seed = df_by_seed[
                        (df_by_seed["alpha"] == alpha)
                        & (df_by_seed["g_ratio"] == g_ratio)
                    ]
                    _scatter_realizations(ax, sub_seed, metric, color)

            _apply_axis_style(ax, all_Ns)
            ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
            ax.set_title(METRIC_LABELS[metric], fontsize=10)

        _add_g_ratio_legend(fig, all_g_ratios, y=0.93)
        fig.tight_layout(rect=(0, 0, 1, 0.90))

        fname = os.path.join(output_dir, f"dim_vs_N_alpha_{_float_str(alpha)}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# Plot family: surface (2D heatmap, alpha-g_ratio grid)
# ---------------------------------------------------------------------------


def plot_surface_by_metric(
    df: pd.DataFrame,
    output_dir: str,
    *,
    only_Ns: list | None = None,
    log_scale: bool = False,
) -> None:
    """
    One figure per metric: a grid of 2D heatmap panels (one per N), with
    alpha and g_ratio as the x/y axes and the metric value as color.
    Requires at least 2 distinct alpha values and 2 distinct g_ratio values
    in df. Saved as `surface_<metric>.png`.
    """
    df = df if only_Ns is None else df[df["N"].isin(only_Ns)].copy()
    if df.empty:
        print("No results to plot (surface).", file=sys.stderr)
        return

    all_Ns = sorted(df["N"].unique())
    all_alphas = sorted(df["alpha"].unique())
    all_g_ratios = sorted(df["g_ratio"].unique())
    if len(all_alphas) < 2 or len(all_g_ratios) < 2:
        print(
            "Need >= 2 alpha values and >= 2 g_ratio values for a surface plot.",
            file=sys.stderr,
        )
        return

    os.makedirs(output_dir, exist_ok=True)

    ncols = min(len(all_Ns), 3)
    nrows = int(np.ceil(len(all_Ns) / ncols))

    for metric in METRICS:
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows), squeeze=False)
        fig.suptitle(f"{METRIC_LABELS[metric]} over (α, g/g*)", fontsize=14, y=0.99)

        for idx, N in enumerate(all_Ns):
            ax = axes[idx // ncols][idx % ncols]
            df_n = df[df["N"] == N]

            Z = np.full((len(all_g_ratios), len(all_alphas)), np.nan)
            for i, g_ratio in enumerate(all_g_ratios):
                for j, alpha in enumerate(all_alphas):
                    cell = df_n[(df_n["alpha"] == alpha) & (df_n["g_ratio"] == g_ratio)]
                    if not cell.empty:
                        Z[i, j] = cell[metric].iloc[0]

            if log_scale:
                z_pos = Z[np.isfinite(Z) & (Z > 0)]
                if z_pos.size > 0:
                    norm = LogNorm(vmin=z_pos.min(), vmax=z_pos.max())
                    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis", norm=norm)
                else:
                    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis")
            else:
                im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(all_alphas)))
            ax.set_xticklabels([f"{a:g}" for a in all_alphas], fontsize=8)
            ax.set_yticks(range(len(all_g_ratios)))
            ax.set_yticklabels([f"{g:g}" for g in all_g_ratios], fontsize=8)
            ax.set_xlabel("α", fontsize=9)
            ax.set_ylabel("g/g*", fontsize=9)
            ax.set_title(f"N = {N}", fontsize=11)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Hide unused panels
        for idx in range(len(all_Ns), nrows * ncols):
            axes[idx // ncols][idx % ncols].axis("off")

        fig.tight_layout(rect=(0, 0, 1, 0.95))

        suffix = "_log" if log_scale else ""
        fname = os.path.join(output_dir, f"surface_{metric}{suffix}.png")
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# Power-law fit plots (driven by fitting.py — see that module for the
# orchestrator run_powerlaw_analysis, which computes `fits` once and calls
# both functions below).
# ---------------------------------------------------------------------------


def plot_powerlaw_by_gratio(
    df: pd.DataFrame,
    fits: pd.DataFrame,
    metric: str,
    output_dir: str,
    *,
    max_N: int | None = None,
    only_alphas: list | None = None,
) -> None:
    """
    One figure per g_ratio: log-log scatter+line of `metric` vs N, one series
    per alpha, with the fitted power-law exponent beta (from `fits`)
    annotated in the legend (e.g. "alpha=1.5 (beta=0.42)").
    """
    df = _filter_df(df, max_N, only_alphas)
    if df.empty:
        print(
            f"No results to plot (powerlaw by-gratio, metric={metric}).",
            file=sys.stderr,
        )
        return

    os.makedirs(output_dir, exist_ok=True)
    all_alphas = sorted(df["alpha"].unique())

    for g_ratio in sorted(df["g_ratio"].unique()):
        df_g = df[df["g_ratio"] == g_ratio]

        fig, ax = plt.subplots(figsize=(6, 5))
        for alpha in all_alphas:
            sub = df_g[df_g["alpha"] == alpha].sort_values("N")
            sub = sub[sub[metric] > 0]
            if sub.empty:
                continue
            color = _alpha_color(alpha, all_alphas)

            fit_row = fits[(fits["alpha"] == alpha) & (fits["g_ratio"] == g_ratio)]
            beta = fit_row["beta"].iloc[0] if not fit_row.empty else np.nan
            label = (
                f"{_alpha_label(alpha)}  (β={beta:.2f})"
                if not np.isnan(beta)
                else _alpha_label(alpha)
            )

            ax.plot(
                sub["N"],
                sub[metric],
                "o-",
                color=color,
                label=label,
                linewidth=1.8,
                markersize=5,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("N", fontsize=10)
        ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=10)
        ax.set_title(
            f"{METRIC_LABELS.get(metric, metric)} vs N (log-log)   g/g* = {g_ratio}",
            fontsize=11,
        )
        ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)
        ax.legend(fontsize=8)
        fig.tight_layout()

        fname = os.path.join(
            output_dir, f"{metric}_loglog_gratio_{_float_str(g_ratio)}.png"
        )
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}")


def plot_powerlaw_by_alpha(
    df: pd.DataFrame,
    fits: pd.DataFrame,
    metric: str,
    output_dir: str,
    *,
    max_N: int | None = None,
    only_alphas: list | None = None,
) -> None:
    """
    One figure per alpha: log-log scatter+line of `metric` vs N, one series
    per g_ratio (diverging colormap centered at g/g*=1), with the fitted
    power-law exponent beta (from `fits`) annotated in the legend.
    """
    df = _filter_df(df, max_N, only_alphas)
    if df.empty:
        print(
            f"No results to plot (powerlaw by-alpha, metric={metric}).", file=sys.stderr
        )
        return

    os.makedirs(output_dir, exist_ok=True)
    all_g_ratios = sorted(df["g_ratio"].unique())

    for alpha in sorted(df["alpha"].unique()):
        df_a = df[df["alpha"] == alpha]

        fig, ax = plt.subplots(figsize=(6, 5))
        for g_ratio in all_g_ratios:
            sub = df_a[df_a["g_ratio"] == g_ratio].sort_values("N")
            sub = sub[sub[metric] > 0]
            if sub.empty:
                continue
            color = _g_ratio_color(g_ratio, all_g_ratios)

            fit_row = fits[(fits["alpha"] == alpha) & (fits["g_ratio"] == g_ratio)]
            beta = fit_row["beta"].iloc[0] if not fit_row.empty else np.nan
            label = (
                f"{_g_ratio_label(g_ratio)}  (β={beta:.2f})"
                if not np.isnan(beta)
                else _g_ratio_label(g_ratio)
            )

            ax.plot(
                sub["N"],
                sub[metric],
                "o-",
                color=color,
                label=label,
                linewidth=1.8,
                markersize=5,
            )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("N", fontsize=10)
        ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=10)
        ax.set_title(
            f"{METRIC_LABELS.get(metric, metric)} vs N (log-log)   {_alpha_label(alpha)}",
            fontsize=11,
        )
        ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)
        ax.legend(fontsize=8)
        fig.tight_layout()

        fname = os.path.join(
            output_dir, f"{metric}_loglog_alpha_{_float_str(alpha)}.png"
        )
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {fname}")


# ---------------------------------------------------------------------------
# Small shared utilities
# ---------------------------------------------------------------------------


def _filter_df(df: pd.DataFrame, max_N, only_alphas) -> pd.DataFrame:
    df = df if max_N is None else df[df["N"] <= max_N].copy()
    if only_alphas is not None:
        df = df[df["alpha"].isin(only_alphas)].copy()
    return df


def _float_str(x: float) -> str:
    """Folder-safe string form, e.g. 1.0 -> '1-0', 1.025 -> '1-025'."""
    s = f"{x:.10f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return s.replace(".", "-")


def _add_alpha_legend(fig, all_alphas, y: float = 0.93) -> None:
    handles, labels = [], []
    for alpha in all_alphas:
        color = _alpha_color(alpha, all_alphas)
        handles.append(
            plt.Line2D([0], [0], color=color, marker="o", linewidth=1.8, markersize=5)
        )
        labels.append(_alpha_label(alpha))
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(all_alphas),
        bbox_to_anchor=(0.5, y),
        fontsize=10,
        frameon=False,
    )


def _add_g_ratio_legend(fig, all_g_ratios, y: float = 0.93) -> None:
    handles, labels = [], []
    for g_ratio in all_g_ratios:
        color = _g_ratio_color(g_ratio, all_g_ratios)
        handles.append(
            plt.Line2D([0], [0], color=color, marker="o", linewidth=1.8, markersize=5)
        )
        labels.append(_g_ratio_label(g_ratio))
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(len(all_g_ratios), 6),
        bbox_to_anchor=(0.5, y),
        fontsize=9,
        frameon=False,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _default_dirs():
    script_dir = Path(__file__).resolve().parent
    results_dir = str(script_dir.parent / "results")
    plots_dir = str(script_dir.parent / "plots")
    return results_dir, plots_dir


def _add_common_args(p):
    _def_results, _def_plots = _default_dirs()
    p.add_argument(
        "--input-dir",
        "-i",
        nargs="+",
        default=[_def_results],
        help="One or more input directories (default: results/)",
    )
    p.add_argument(
        "--output-dir", "-o", default=_def_plots, help="Output directory for plots"
    )
    p.add_argument(
        "--fixate-y",
        action="store_true",
        help="Fix y-axis limits per metric across figures (only affects by-metric)",
    )
    p.add_argument(
        "--per-realization",
        action="store_true",
        help="Scatter individual seed values in addition to mean +/- SE",
    )
    p.add_argument(
        "--max-n", type=int, default=None, help="Drop conditions with N > max-n"
    )
    p.add_argument(
        "--only-alphas",
        nargs="+",
        type=float,
        default=None,
        help="Keep only these alpha values",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot n_dim sweep results.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gratio = sub.add_parser(
        "by-gratio", help="One figure per g_ratio, metrics x alpha"
    )
    _add_common_args(p_gratio)

    p_metric = sub.add_parser(
        "by-metric", help="One figure per metric, g_ratio panels x alpha"
    )
    _add_common_args(p_metric)

    p_alpha = sub.add_parser("by-alpha", help="One figure per alpha, metrics x g_ratio")
    _add_common_args(p_alpha)

    p_surface = sub.add_parser(
        "surface", help="One figure per metric, 2D (alpha, g_ratio) heatmap per N"
    )
    _def_results, _def_plots = _default_dirs()
    p_surface.add_argument(
        "--input-dir",
        "-i",
        nargs="+",
        default=[_def_results],
        help="One or more input directories (default: results/)",
    )
    p_surface.add_argument(
        "--output-dir", "-o", default=_def_plots, help="Output directory for plots"
    )
    p_surface.add_argument(
        "--only-ns",
        nargs="+",
        type=int,
        default=None,
        help="Keep only these N values",
    )

    args = parser.parse_args()

    df = load_results(args.input_dir)
    df_by_seed = (
        load_results_by_seed(args.input_dir)
        if getattr(args, "per_realization", False)
        else None
    )

    if df.empty:
        print("No results found — nothing to plot.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(df)} conditions from {', '.join(args.input_dir)}")

    if args.command == "surface":
        plot_surface_by_metric(df, args.output_dir, only_Ns=args.only_ns)
    elif args.command == "by-gratio":
        plot_by_gratio(
            df,
            args.output_dir,
            df_by_seed=df_by_seed,
            fixate_y=args.fixate_y,
            per_realization=args.per_realization,
            max_N=args.max_n,
            only_alphas=args.only_alphas,
        )
    elif args.command == "by-metric":
        plot_by_metric(
            df,
            args.output_dir,
            df_by_seed=df_by_seed,
            fixate_y=args.fixate_y,
            per_realization=args.per_realization,
            max_N=args.max_n,
            only_alphas=args.only_alphas,
        )
    elif args.command == "by-alpha":
        plot_by_alpha(
            df,
            args.output_dir,
            df_by_seed=df_by_seed,
            fixate_y=args.fixate_y,
            per_realization=args.per_realization,
            max_N=args.max_n,
        )
