"""
Compute near-zero mass metrics for all fine-alpha + N=1258 conditions
and save figures to near_zero_mass/plots/.

Data sources (same grid as plotting_alpha_range.py):
  OLDER_RESULTS/demo_11_6_26/results/   (α=1.75, 2.0, N=250–1000)
  OLDER_RESULTS/fine_alpha/             (α=1.8–1.975, N=250–1000)
  results/                              (N=1258, all α)

Output:
  near_zero_mass/results.csv                    one row per (N, α, g/g*)
  near_zero_mass/plots/type1_by_gratio/         metric(N) per g_ratio panel, lines=α
  near_zero_mass/plots/type2_by_alpha/          metric(N) per α panel, lines=g/g*
  near_zero_mass/plots/type3_heatmap_by_N/      heatmap α×g/g* per N
  near_zero_mass/plots/type4_heatmap_by_alpha/  heatmap N×g/g* per α

Usage (from repo root):
    python research/n_dim/near_zero_mass/run.py
"""

import argparse
import sys
import re
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_THIS_DIR    = Path(__file__).parent          # near_zero_mass/
_METRICS_DIR = _THIS_DIR.parent               # metrics/
_N_DIM_DIR   = _METRICS_DIR.parent            # n_dim/
_PLOT_DIR    = _N_DIM_DIR / "plotting"

sys.path.insert(0, str(_PLOT_DIR))
from plotting import _alpha_color, _g_ratio_color, _apply_axis_style

from metric import compute_from_folder, TH_DEFAULT, BW_DEFAULT

RESULT_DIRS = [
    _N_DIM_DIR / "archive" / "demo_11_6_26" / "results",
    _N_DIM_DIR / "archive" / "fine_alpha",
    _N_DIM_DIR / "results",
]

PLOTS_DIR   = _THIS_DIR / "plots"
RESULTS_CSV = _THIS_DIR / "results.csv"

ALPHA_MIN, ALPHA_MAX = 1.74, 2.01

METRICS = ["slow_conv_mass", "slow_div_mass", "slow_mode_mass", "slow_mode_ratio", "th_mass_50"]
METRIC_LABELS = {
    "slow_conv_mass":  "slow_conv_mass  ∫₋ₜₕ⁰ ρ(λ) dλ",
    "slow_div_mass":   "slow_div_mass   ∫₀ᵗʰ ρ(λ) dλ",
    "slow_mode_mass":  "slow_mode_mass  ∫₋ₜₕᵗʰ ρ(λ) dλ",
    "slow_mode_ratio": "slow_mode_ratio  right / left",
    "th_mass_50":      "th_mass_50  TH capturing 50% of spectral mass",
}

# ---------------------------------------------------------------------------
# Folder discovery and parsing
# ---------------------------------------------------------------------------

_FOLDER_RE = re.compile(r"^run_(\d+)_([\d\-]+)_([\d\-]+)_\d{8}T\d{6}$")


def _parse_folder(name: str):
    m = _FOLDER_RE.match(name)
    if not m:
        return None
    try:
        return int(m.group(1)), float(m.group(2).replace("-", ".")), float(m.group(3).replace("-", "."))
    except ValueError:
        return None


def discover_folders(result_dirs):
    """Return dict (N, alpha, g_ratio) -> Path, keeping newest folder per key."""
    seen = {}
    for rd in result_dirs:
        rd = Path(rd)
        if not rd.exists():
            continue
        for entry in rd.iterdir():
            if not entry.is_dir():
                continue
            parsed = _parse_folder(entry.name)
            if parsed is None:
                continue
            N, alpha, g_ratio = parsed
            if not (ALPHA_MIN <= alpha <= ALPHA_MAX):
                continue
            key = (N, alpha, g_ratio)
            mtime = entry.stat().st_mtime
            if key not in seen or mtime > seen[key][0]:
                seen[key] = (mtime, entry)
    return {k: v[1] for k, v in seen.items()}

# ---------------------------------------------------------------------------
# Compute metrics
# ---------------------------------------------------------------------------

def build_dataframe(folders: dict, th=TH_DEFAULT, bw=BW_DEFAULT) -> pd.DataFrame:
    rows = []
    n = len(folders)
    for i, ((N, alpha, g_ratio), folder) in enumerate(sorted(folders.items())):
        print(f"  [{i+1:3d}/{n}]  N={N:4d}  α={alpha:.3f}  g={g_ratio:.4f}  {folder.name}")
        result = compute_from_folder(folder, th=th, bw=bw)
        if not result:
            print("           -> no spectra found, skipping")
            continue
        rows.append({
            "N":       N,
            "alpha":   alpha,
            "g_ratio": g_ratio,
            "n_seeds": result["n_seeds"],
            **{f"{m}":     result[f"{m}_mean"] for m in METRICS},
            **{f"{m}_std": result[f"{m}_std"]  for m in METRICS},
            **{f"{m}_se":  result[f"{m}_se"]   for m in METRICS},
        })
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Shared plot helpers
# ---------------------------------------------------------------------------

def _save(fig, path: Path, dpi: int = 150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    try:
        label = path.relative_to(_THIS_DIR)
    except ValueError:
        label = path
    print(f"    {label}")


def _close_mask(series, val):
    return np.isclose(series.values, val)


def _alpha_label(a):
    if np.isclose(a, 1.75): return "α=1.75"
    if np.isclose(a, 2.0):  return "α=2.0 (Gauss)"
    return f"α={a}"


def _g_label(g):
    return f"g/g*={g:.3g}"

# ---------------------------------------------------------------------------
# Type 1 — metric(N), panels = g_ratio, lines = alpha
# ---------------------------------------------------------------------------

def plot_type1(df, out_root):
    all_alphas   = sorted(df["alpha"].unique())
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns       = sorted(df["N"].unique())
    n_panels     = len(all_g_ratios)

    for metric in METRICS:
        fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 3.0, 4.0), sharey=True)
        if n_panels == 1:
            axes = [axes]
        fig.suptitle(f"{METRIC_LABELS[metric]}  —  per g/g* panel, lines = α",
                     fontsize=10, y=1.01)
        for ax, g in zip(axes, all_g_ratios):
            sub = df[_close_mask(df["g_ratio"], g)]
            for alpha in all_alphas:
                s = sub[_close_mask(sub["alpha"], alpha)].sort_values("N")
                if s.empty:
                    continue
                color = _alpha_color(alpha, all_alphas)
                ax.plot(s["N"], s[metric], color=color, marker="o", ms=3.5,
                        lw=1.5, label=_alpha_label(alpha))
                ax.fill_between(s["N"],
                                s[metric] - s[f"{metric}_se"],
                                s[metric] + s[f"{metric}_se"],
                                color=color, alpha=0.15)
            _apply_axis_style(ax, all_Ns)
            ax.set_title(f"g/g*={g:.3g}", fontsize=8)
            ax.set_ylabel(METRIC_LABELS[metric] if ax is axes[0] else "", fontsize=7)
            ax.tick_params(labelsize=7)
        handles, labels = axes[0].get_legend_handles_labels()
        seen = dict(zip(labels, handles))
        fig.legend(seen.values(), seen.keys(), loc="upper right",
                   bbox_to_anchor=(1.01, 1.0), fontsize=7, framealpha=0.85,
                   title="α", title_fontsize=8, handlelength=1.5)
        fig.tight_layout()
        _save(fig, out_root / "type1_by_gratio" / f"{metric}.png")

# ---------------------------------------------------------------------------
# Type 2 — metric(N), panels = alpha, lines = g_ratio
# ---------------------------------------------------------------------------

def plot_type2(df, out_root):
    all_alphas   = sorted(df["alpha"].unique())
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns       = sorted(df["N"].unique())
    n_panels     = len(all_alphas)

    for metric in METRICS:
        fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 3.0, 4.0), sharey=True)
        if n_panels == 1:
            axes = [axes]
        fig.suptitle(f"{METRIC_LABELS[metric]}  —  per α panel, lines = g/g*",
                     fontsize=10, y=1.01)
        for ax, alpha in zip(axes, all_alphas):
            sub = df[_close_mask(df["alpha"], alpha)]
            for g in all_g_ratios:
                s = sub[_close_mask(sub["g_ratio"], g)].sort_values("N")
                if s.empty:
                    continue
                color = _g_ratio_color(g, all_g_ratios)
                ax.plot(s["N"], s[metric], color=color, marker="o", ms=3.5,
                        lw=1.5, label=_g_label(g))
                ax.fill_between(s["N"],
                                s[metric] - s[f"{metric}_se"],
                                s[metric] + s[f"{metric}_se"],
                                color=color, alpha=0.15)
            _apply_axis_style(ax, all_Ns)
            ax.set_title(_alpha_label(alpha), fontsize=8)
            ax.set_ylabel(METRIC_LABELS[metric] if ax is axes[0] else "", fontsize=7)
            ax.tick_params(labelsize=7)
        handles, labels = axes[0].get_legend_handles_labels()
        seen = dict(zip(labels, handles))
        fig.legend(seen.values(), seen.keys(), loc="upper right",
                   bbox_to_anchor=(1.01, 1.0), fontsize=6.5, framealpha=0.85,
                   title="g/g*", title_fontsize=8, handlelength=1.5, ncol=2)
        fig.tight_layout()
        _save(fig, out_root / "type2_by_alpha" / f"{metric}.png")

# ---------------------------------------------------------------------------
# Type 3 — heatmap(alpha × g_ratio) per N
# ---------------------------------------------------------------------------

def plot_type3(df, out_root, *, log_scale: bool = False):
    all_alphas   = sorted(df["alpha"].unique())
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns       = sorted(df["N"].unique())
    n_panels     = len(all_Ns)

    for metric in METRICS:
        vals = df[metric].dropna()
        vmin, vmax = float(vals.min()), float(vals.max())
        if log_scale and vmax > 0:
            norm = LogNorm(vmin=max(vmin, vmax * 1e-4), vmax=vmax)
        else:
            norm = None
        fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 3.2, 4.0))
        if n_panels == 1:
            axes = [axes]
        fig.suptitle(f"{METRIC_LABELS[metric]}  —  α × g/g* heatmap per N",
                     fontsize=10, y=1.01)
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
                im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", origin="lower",
                               cmap="viridis", norm=norm,
                               extent=[-0.5, len(all_g_ratios)-0.5, -0.5, len(all_alphas)-0.5])
            else:
                im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", origin="lower",
                               cmap="viridis", vmin=vmin, vmax=vmax,
                               extent=[-0.5, len(all_g_ratios)-0.5, -0.5, len(all_alphas)-0.5])
            ax.set_title(f"N={N}", fontsize=9)
            ax.set_xticks(range(len(all_g_ratios)))
            ax.set_xticklabels([f"{g:.3g}" for g in all_g_ratios], rotation=90, fontsize=6.5)
            ax.set_yticks(range(len(all_alphas)))
            ax.set_yticklabels([f"{a}" for a in all_alphas], fontsize=7)
            ax.set_xlabel("g/g*", fontsize=8)
            if ax is axes[0]:
                ax.set_ylabel("α", fontsize=9)
        if im is not None:
            fig.colorbar(im, ax=axes[-1], shrink=0.85, label=metric, pad=0.02)
        fig.tight_layout()
        suffix = "_log" if log_scale else ""
        _save(fig, out_root / "type3_heatmap_by_N" / f"{metric}{suffix}.png")

# ---------------------------------------------------------------------------
# Type 4 — heatmap(N × g_ratio) per alpha
# ---------------------------------------------------------------------------

def plot_type4(df, out_root, *, log_scale: bool = False):
    all_alphas   = sorted(df["alpha"].unique())
    all_g_ratios = sorted(df["g_ratio"].unique())
    all_Ns       = sorted(df["N"].unique())
    n_panels     = len(all_alphas)

    for metric in METRICS:
        vals = df[metric].dropna()
        vmin, vmax = float(vals.min()), float(vals.max())
        if log_scale and vmax > 0:
            norm = LogNorm(vmin=max(vmin, vmax * 1e-4), vmax=vmax)
        else:
            norm = None
        fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 3.2, 4.0))
        if n_panels == 1:
            axes = [axes]
        fig.suptitle(f"{METRIC_LABELS[metric]}  —  N × g/g* heatmap per α",
                     fontsize=10, y=1.01)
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
                im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", origin="lower",
                               cmap="viridis", norm=norm,
                               extent=[-0.5, len(all_g_ratios)-0.5, -0.5, len(all_Ns)-0.5])
            else:
                im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", origin="lower",
                               cmap="viridis", vmin=vmin, vmax=vmax,
                               extent=[-0.5, len(all_g_ratios)-0.5, -0.5, len(all_Ns)-0.5])
            ax.set_title(_alpha_label(alpha), fontsize=8)
            ax.set_xticks(range(len(all_g_ratios)))
            ax.set_xticklabels([f"{g:.3g}" for g in all_g_ratios], rotation=90, fontsize=6.5)
            ax.set_yticks(range(len(all_Ns)))
            ax.set_yticklabels([str(N) for N in all_Ns], fontsize=7)
            ax.set_xlabel("g/g*", fontsize=8)
            if ax is axes[0]:
                ax.set_ylabel("N", fontsize=9)
        if im is not None:
            fig.colorbar(im, ax=axes[-1], shrink=0.85, label=metric, pad=0.02)
        fig.tight_layout()
        suffix = "_log" if log_scale else ""
        _save(fig, out_root / "type4_heatmap_by_alpha" / f"{metric}{suffix}.png")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Near-zero mass metrics and plots")
    parser.add_argument("--log-scale", action="store_true", default=False,
                        help="Use log-scale colormap for heatmaps (type3, type4)")
    parser.add_argument("--results-dir", action="append", dest="results_dirs",
                        type=Path, default=None, metavar="DIR",
                        help="Results directory (repeatable; overrides built-in RESULT_DIRS)")
    parser.add_argument("--plot-dir", type=Path, default=None, metavar="DIR",
                        help="Output directory for plots (default: near_zero_mass/plots/)")
    args = parser.parse_args()

    result_dirs = args.results_dirs if args.results_dirs else RESULT_DIRS
    plots_dir   = args.plot_dir    if args.plot_dir    else PLOTS_DIR

    print(f"Parameters: th={TH_DEFAULT}, bw={BW_DEFAULT}")
    print("Scanning result directories:")
    for d in result_dirs:
        print(f"  {d}  {'[exists]' if d.exists() else '[missing]'}")

    folders = discover_folders(result_dirs)
    print(f"\nFound {len(folders)} unique conditions.")

    print("\nComputing metrics ...")
    df = build_dataframe(folders)
    print(f"\nLoaded {len(df)} conditions.")
    print(f"  α:    {sorted(df['alpha'].unique())}")
    print(f"  N:    {sorted(df['N'].unique())}")
    print(f"  g/g*: {sorted(df['g_ratio'].unique())}")

    col_order = ["N", "alpha", "g_ratio", "n_seeds"]
    for m in METRICS:
        col_order += [m, f"{m}_std", f"{m}_se"]
    df[col_order].to_csv(RESULTS_CSV, index=False)
    print(f"\nSaved: {RESULTS_CSV.relative_to(_THIS_DIR.parent.parent.parent)}")

    print("\nGenerating figures ...")
    plot_type1(df, plots_dir)
    plot_type2(df, plots_dir)
    plot_type3(df, plots_dir, log_scale=args.log_scale)
    plot_type4(df, plots_dir, log_scale=args.log_scale)
    print(f"\nDone. Figures under: {plots_dir}")


if __name__ == "__main__":
    main()
