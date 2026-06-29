"""
Alpha-range comparison plots for the near-Gaussian transition study [α = 1.75–2.0].

Reads conditions from two result directories:
  - OLDER_RESULTS/demo_11_6_26/results/  (α = 1.75, 2.0)
  - OLDER_RESULTS/fine_alpha/            (α = 1.8, 1.85, ..., 1.975)

Note: folder names use round(alpha, digits=2), so α=1.925 → "1-92" → loaded as 1.92,
and α=1.975 → "1-98" → loaded as 1.98. Labels reflect these parsed values consistently
with the rest of the plotting pipeline.

Four plot types, each saved under research/n_dim/plots/<type>/:

  type1_metric_by_gratio/  metric(N) per g_ratio panel, lines = alphas
  type2_metric_by_alpha/   metric(N) per alpha panel,   lines = g_ratios (criticality colors)
  type3_heatmap_by_N/      heatmap(alpha × g_ratio),    one panel per N
  type4_heatmap_by_alpha/  heatmap(N     × g_ratio),    one panel per alpha

Usage (from repo root):
    python research/n_dim/src/plotting_alpha_range.py
    python research/n_dim/src/plotting_alpha_range.py -o path/to/plots
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).parent))
from plotting import (
    METRICS,
    METRIC_LABELS,
    _alpha_color,
    _apply_axis_style,
    _g_ratio_color,
    load_results,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_N_DIM_DIR = Path(__file__).parent.parent

DEMO_RESULTS_DIR  = _N_DIM_DIR / "archive" / "demo_11_6_26" / "results"
FINE_RESULTS_DIR  = _N_DIM_DIR / "archive" / "fine_alpha"
DEFAULT_PLOTS_DIR = _N_DIM_DIR / "plots"

ALPHA_MIN, ALPHA_MAX = 1.74, 2.01   # loose bounds to capture parsed 1.75 and 2.0

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_data(demo_dir: Path, fine_dir: Path, extra_dirs: list = None):
    dirs = [str(d) for d in [demo_dir, fine_dir] if d.exists()]
    if extra_dirs:
        dirs += [str(d) for d in extra_dirs if d.exists()]
    df = load_results(dirs)
    if df.empty:
        return df
    df = df[(df["alpha"] >= ALPHA_MIN) & (df["alpha"] <= ALPHA_MAX)].copy()
    return df


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _save(fig, path: Path, dpi: int = 150) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"    {path.name}")


def _alpha_label(alpha: float) -> str:
    if np.isclose(alpha, 1.75):
        return "α=1.75"
    if np.isclose(alpha, 2.0):
        return "α=2.0 (Gauss)"
    return f"α={alpha}"


def _g_ratio_label(g: float) -> str:
    return f"g/g*={g:.3g}"


def _close_mask(series, val):
    return np.isclose(series.values, val)


# ---------------------------------------------------------------------------
# Type 1 — metric(N), panels = g_ratios, lines = alphas
# ---------------------------------------------------------------------------


def plot_type1(df, out_root: Path) -> None:
    out_dir = out_root / "type1_metric_by_gratio"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_alphas   = sorted(df["alpha"].unique())
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns       = sorted(df["N"].unique())
    n_panels     = len(all_g_ratios)

    for metric in METRICS:
        if metric not in df.columns:
            continue

        fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 3.0, 4.0), sharey=True)
        if n_panels == 1:
            axes = [axes]
        fig.suptitle(f"{METRIC_LABELS[metric]}  —  per g/g* panel, lines = α",
                     fontsize=11, y=1.01)

        for ax, g in zip(axes, all_g_ratios):
            sub = df[_close_mask(df["g_ratio"], g)]
            for alpha in all_alphas:
                s = sub[_close_mask(sub["alpha"], alpha)].sort_values("N")
                if s.empty:
                    continue
                color = _alpha_color(alpha, all_alphas)
                ax.plot(s["N"], s[metric], color=color, marker="o", ms=3.5,
                        lw=1.5, label=_alpha_label(alpha))
                se_col = f"{metric}_se"
                if se_col in s.columns:
                    ax.fill_between(s["N"],
                                    s[metric] - s[se_col],
                                    s[metric] + s[se_col],
                                    color=color, alpha=0.15)
            _apply_axis_style(ax, all_Ns)
            ax.set_title(f"g/g*={g:.3g}", fontsize=8)
            ax.set_ylabel(METRIC_LABELS[metric] if ax is axes[0] else "", fontsize=8)
            ax.tick_params(labelsize=7)

        # shared legend from first panel
        handles, labels = axes[0].get_legend_handles_labels()
        seen = dict(zip(labels, handles))
        fig.legend(seen.values(), seen.keys(), loc="upper right",
                   bbox_to_anchor=(1.01, 1.0), fontsize=7, framealpha=0.85,
                   title="α", title_fontsize=8, handlelength=1.5)
        fig.tight_layout()
        _save(fig, out_dir / f"{metric}.png")


# ---------------------------------------------------------------------------
# Type 2 — metric(N), panels = alphas, lines = g_ratios (criticality colors)
# ---------------------------------------------------------------------------


def plot_type2(df, out_root: Path) -> None:
    out_dir = out_root / "type2_metric_by_alpha"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_alphas   = sorted(df["alpha"].unique())
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns       = sorted(df["N"].unique())
    n_panels     = len(all_alphas)

    for metric in METRICS:
        if metric not in df.columns:
            continue

        fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 3.0, 4.0), sharey=True)
        if n_panels == 1:
            axes = [axes]
        fig.suptitle(f"{METRIC_LABELS[metric]}  —  per α panel, lines = g/g*",
                     fontsize=11, y=1.01)

        for ax, alpha in zip(axes, all_alphas):
            sub = df[_close_mask(df["alpha"], alpha)]
            for g in all_g_ratios:
                s = sub[_close_mask(sub["g_ratio"], g)].sort_values("N")
                if s.empty:
                    continue
                color = _g_ratio_color(g, all_g_ratios)
                ax.plot(s["N"], s[metric], color=color, marker="o", ms=3.5,
                        lw=1.5, label=_g_ratio_label(g))
                se_col = f"{metric}_se"
                if se_col in s.columns:
                    ax.fill_between(s["N"],
                                    s[metric] - s[se_col],
                                    s[metric] + s[se_col],
                                    color=color, alpha=0.15)
            _apply_axis_style(ax, all_Ns)
            ax.set_title(_alpha_label(alpha), fontsize=8)
            ax.set_ylabel(METRIC_LABELS[metric] if ax is axes[0] else "", fontsize=8)
            ax.tick_params(labelsize=7)

        handles, labels = axes[0].get_legend_handles_labels()
        seen = dict(zip(labels, handles))
        fig.legend(seen.values(), seen.keys(), loc="upper right",
                   bbox_to_anchor=(1.01, 1.0), fontsize=6.5, framealpha=0.85,
                   title="g/g*", title_fontsize=8, handlelength=1.5, ncol=2)
        fig.tight_layout()
        _save(fig, out_dir / f"{metric}.png")


# ---------------------------------------------------------------------------
# Type 3 — heatmap(alpha × g_ratio), one panel per N
# ---------------------------------------------------------------------------


def plot_type3(df, out_root: Path, *, log_scale: bool = False) -> None:
    out_dir = out_root / "type3_heatmap_by_N"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_alphas   = sorted(df["alpha"].unique())
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns       = sorted(df["N"].unique())
    n_panels     = len(all_Ns)

    for metric in METRICS:
        if metric not in df.columns:
            continue

        vals = df[metric].dropna()
        if vals.empty:
            continue
        vmin, vmax = float(vals.min()), float(vals.max())
        if log_scale and vmax > 0:
            norm = LogNorm(vmin=max(vmin, vmax * 1e-4), vmax=vmax)
        else:
            norm = None

        fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 3.2, 4.0))
        if n_panels == 1:
            axes = [axes]
        fig.suptitle(f"{METRIC_LABELS[metric]}  —  α × g/g* heatmap per N",
                     fontsize=11, y=1.01)

        im = None
        for ax, N in zip(axes, all_Ns):
            sub = df[df["N"] == N]
            mat = np.full((len(all_alphas), len(all_g_ratios)), np.nan)
            for i, alpha in enumerate(all_alphas):
                for j, g in enumerate(all_g_ratios):
                    match = sub[_close_mask(sub["alpha"], alpha) & _close_mask(sub["g_ratio"], g)]
                    if not match.empty:
                        mat[i, j] = float(match[metric].iloc[0])

            if norm is not None:
                im = ax.imshow(
                    np.ma.masked_invalid(mat),
                    aspect="auto", origin="lower",
                    cmap="viridis", norm=norm,
                    extent=[-0.5, len(all_g_ratios) - 0.5,
                            -0.5, len(all_alphas) - 0.5],
                )
            else:
                im = ax.imshow(
                    np.ma.masked_invalid(mat),
                    aspect="auto", origin="lower",
                    cmap="viridis", vmin=vmin, vmax=vmax,
                    extent=[-0.5, len(all_g_ratios) - 0.5,
                            -0.5, len(all_alphas) - 0.5],
                )
            ax.set_title(f"N={N}", fontsize=9)
            ax.set_xticks(range(len(all_g_ratios)))
            ax.set_xticklabels([f"{g:.3g}" for g in all_g_ratios],
                               rotation=90, fontsize=6.5)
            ax.set_yticks(range(len(all_alphas)))
            ax.set_yticklabels([f"{a}" for a in all_alphas], fontsize=7)
            ax.set_xlabel("g/g*", fontsize=8)
            if ax is axes[0]:
                ax.set_ylabel("α", fontsize=9)

        if im is not None:
            fig.colorbar(im, ax=axes[-1], shrink=0.85, label=METRIC_LABELS[metric],
                         pad=0.02)
        fig.tight_layout()
        suffix = "_log" if log_scale else ""
        _save(fig, out_dir / f"{metric}{suffix}.png")


# ---------------------------------------------------------------------------
# Type 4 — heatmap(N × g_ratio), one panel per alpha
# ---------------------------------------------------------------------------


def plot_type4(df, out_root: Path, *, log_scale: bool = False) -> None:
    out_dir = out_root / "type4_heatmap_by_alpha"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_alphas   = sorted(df["alpha"].unique())
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns       = sorted(df["N"].unique())
    n_panels     = len(all_alphas)

    for metric in METRICS:
        if metric not in df.columns:
            continue

        vals = df[metric].dropna()
        if vals.empty:
            continue
        vmin, vmax = float(vals.min()), float(vals.max())
        if log_scale and vmax > 0:
            norm = LogNorm(vmin=max(vmin, vmax * 1e-4), vmax=vmax)
        else:
            norm = None

        fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 3.2, 4.0))
        if n_panels == 1:
            axes = [axes]
        fig.suptitle(f"{METRIC_LABELS[metric]}  —  N × g/g* heatmap per α",
                     fontsize=11, y=1.01)

        im = None
        for ax, alpha in zip(axes, all_alphas):
            sub = df[_close_mask(df["alpha"], alpha)]
            mat = np.full((len(all_Ns), len(all_g_ratios)), np.nan)
            for i, N in enumerate(all_Ns):
                for j, g in enumerate(all_g_ratios):
                    match = sub[(sub["N"] == N) & _close_mask(sub["g_ratio"], g)]
                    if not match.empty:
                        mat[i, j] = float(match[metric].iloc[0])

            if norm is not None:
                im = ax.imshow(
                    np.ma.masked_invalid(mat),
                    aspect="auto", origin="lower",
                    cmap="viridis", norm=norm,
                    extent=[-0.5, len(all_g_ratios) - 0.5,
                            -0.5, len(all_Ns) - 0.5],
                )
            else:
                im = ax.imshow(
                    np.ma.masked_invalid(mat),
                    aspect="auto", origin="lower",
                    cmap="viridis", vmin=vmin, vmax=vmax,
                    extent=[-0.5, len(all_g_ratios) - 0.5,
                            -0.5, len(all_Ns) - 0.5],
                )
            ax.set_title(_alpha_label(alpha), fontsize=8)
            ax.set_xticks(range(len(all_g_ratios)))
            ax.set_xticklabels([f"{g:.3g}" for g in all_g_ratios],
                               rotation=90, fontsize=6.5)
            ax.set_yticks(range(len(all_Ns)))
            ax.set_yticklabels([str(N) for N in all_Ns], fontsize=7)
            ax.set_xlabel("g/g*", fontsize=8)
            if ax is axes[0]:
                ax.set_ylabel("N", fontsize=9)

        if im is not None:
            fig.colorbar(im, ax=axes[-1], shrink=0.85, label=METRIC_LABELS[metric],
                         pad=0.02)
        fig.tight_layout()
        suffix = "_log" if log_scale else ""
        _save(fig, out_dir / f"{metric}{suffix}.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpha-range comparison plots [1.75–2.0]")
    parser.add_argument("--output-dir", "-o", default=str(DEFAULT_PLOTS_DIR),
                        help="Root directory for all plots (default: n_dim/plots/)")
    parser.add_argument("--demo-results", default=str(DEMO_RESULTS_DIR),
                        help="Directory containing demo run results (α=1.75, 2.0)")
    parser.add_argument("--fine-results", default=str(FINE_RESULTS_DIR),
                        help="Directory containing fine-sweep results (α=1.8–1.975)")
    parser.add_argument("--extra-results", action="append", default=[],
                        metavar="DIR",
                        help="Additional results directory to merge in (repeatable)")
    parser.add_argument("--log-scale", action="store_true", default=False,
                        help="Use log-scale colormap for heatmaps (type3, type4)")
    args = parser.parse_args()

    demo_dir   = Path(args.demo_results)
    fine_dir   = Path(args.fine_results)
    extra_dirs = [Path(d) for d in args.extra_results]
    plots_dir  = Path(args.output_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data from:")
    print(f"  {demo_dir}")
    print(f"  {fine_dir}")
    for d in extra_dirs:
        print(f"  {d}  [extra]")

    df = load_data(demo_dir, fine_dir, extra_dirs)
    if df.empty:
        print("ERROR: No data loaded. Check result directories.")
        sys.exit(1)

    print(f"Loaded {len(df)} conditions")
    print(f"  α:     {sorted(df['alpha'].unique())}")
    print(f"  N:     {sorted(df['N'].unique())}")
    print(f"  g/g*:  {sorted(df['g_ratio'].unique())}")
    print()

    print("Type 1 — metric(N) by g_ratio, colored by α:")
    plot_type1(df, plots_dir)

    print("\nType 2 — metric(N) by α, colored by g_ratio:")
    plot_type2(df, plots_dir)

    print("\nType 3 — heatmap(α × g/g*) per N:")
    plot_type3(df, plots_dir, log_scale=args.log_scale)

    print("\nType 4 — heatmap(N × g/g*) per α:")
    plot_type4(df, plots_dir, log_scale=args.log_scale)

    print(f"\nDone. All plots under: {plots_dir}")


if __name__ == "__main__":
    main()
