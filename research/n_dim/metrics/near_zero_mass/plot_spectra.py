"""
Spectrum histogram visualization — raw Lyapunov exponents, no smoothing.

For each N in the dataset, generates one figure with a grid of histograms:
  rows = alpha (8 values)
  cols = 5 representative g/g* values: [0.9, 0.975, 1.0, 1.025, 1.1]

Each panel shows the concatenated spectra of all seeds as a density histogram.
No KDE, no interpolation — pure ax.hist().

Output: metrics/near_zero_mass/plots/spectra/spectrum_N{N}.png

Usage (from repo root):
    python3 research/n_dim/metrics/near_zero_mass/plot_spectra.py
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR    = Path(__file__).parent
_METRICS_DIR = _THIS_DIR.parent
_N_DIM_DIR   = _METRICS_DIR.parent
_PLOT_DIR    = _N_DIM_DIR / "plotting"

sys.path.insert(0, str(_PLOT_DIR))
from plotting import _alpha_color

RESULT_DIRS = [
    _N_DIM_DIR / "archive" / "demo_11_6_26" / "results",
    _N_DIM_DIR / "archive" / "fine_alpha",
    _N_DIM_DIR / "results",
]

OUT_DIR    = _THIS_DIR / "plots" / "spectra"
ALPHA_MIN  = 1.74
ALPHA_MAX  = 2.01

# Columns to show — 5 representative g/g* values
G_COLS = [0.9, 0.975, 1.0, 1.025, 1.1]
G_TOL  = 0.013   # tolerance for matching

_FOLDER_RE = re.compile(r"^run_(\d+)_([\d\-]+)_([\d\-]+)_\d{8}T\d{6}$")


def _parse_folder(name):
    m = _FOLDER_RE.match(name)
    if not m:
        return None
    try:
        return int(m.group(1)), float(m.group(2).replace("-", ".")), float(m.group(3).replace("-", "."))
    except ValueError:
        return None


def discover_folders(result_dirs):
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


def load_spectra(run_folder):
    """Return concatenated spectra from all seeds in run_folder, or None."""
    parts = []
    for npz in sorted(Path(run_folder).glob("intermediate/seed_*/spectrum.npz")):
        parts.append(np.load(npz)["value"])
    if not parts:
        return None
    return np.concatenate(parts)


def _closest_g(g_ratio, g_list, tol):
    dists = np.abs(np.array(g_list) - g_ratio)
    idx = np.argmin(dists)
    return g_list[idx] if dists[idx] <= tol else None


def plot_for_N(N, folders_for_N, all_alphas, out_dir):
    n_rows = len(all_alphas)
    n_cols = len(G_COLS)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 2.8, n_rows * 1.8),
        sharex=False, sharey=False,
        squeeze=False,
    )
    fig.suptitle(f"Lyapunov spectrum histograms — N={N}", fontsize=11, y=1.01)

    # Column headers
    for j, g in enumerate(G_COLS):
        axes[0, j].set_title(f"g/g*={g:.3g}", fontsize=8)

    for i, alpha in enumerate(all_alphas):
        color = _alpha_color(alpha, all_alphas)
        # Row label
        axes[i, 0].set_ylabel(f"α={alpha}", fontsize=7, rotation=0,
                               labelpad=40, va="center")
        for j, g_target in enumerate(G_COLS):
            ax = axes[i, j]
            # Find matching folder
            match = None
            for (fN, fa, fg), folder in folders_for_N.items():
                if abs(fa - alpha) < 1e-4 and abs(fg - g_target) < G_TOL:
                    match = folder
                    break
            if match is None:
                ax.text(0.5, 0.5, "—", ha="center", va="center",
                        transform=ax.transAxes, fontsize=10, color="gray")
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            spec = load_spectra(match)
            if spec is None:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=7, color="gray")
                continue
            ax.hist(spec, bins=60, density=True, color=color, alpha=0.8,
                    linewidth=0.3, edgecolor="white")
            ax.axvline(0, color="black", lw=0.8, ls="--", alpha=0.6)
            ax.tick_params(labelsize=6)
            ax.set_yticks([])

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"spectrum_N{N}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_path.relative_to(_THIS_DIR)}")


def main():
    parser = argparse.ArgumentParser(description="Spectrum histogram plots per N")
    parser.add_argument("--results-dir", action="append", dest="results_dirs",
                        type=Path, default=None, metavar="DIR",
                        help="Results directory (repeatable; overrides built-in RESULT_DIRS)")
    parser.add_argument("--plot-dir", type=Path, default=None, metavar="DIR",
                        help="Output directory (default: near_zero_mass/plots/spectra/)")
    args = parser.parse_args()

    result_dirs = args.results_dirs if args.results_dirs else RESULT_DIRS
    out_dir     = args.plot_dir    if args.plot_dir    else OUT_DIR

    print("Scanning result directories:")
    for d in result_dirs:
        print(f"  {d}  {'[exists]' if d.exists() else '[missing]'}")

    folders = discover_folders(result_dirs)
    print(f"Found {len(folders)} conditions total.\n")

    all_Ns     = sorted({k[0] for k in folders})
    all_alphas = sorted({k[1] for k in folders})

    print(f"N values : {all_Ns}")
    print(f"α values : {all_alphas}")
    print(f"g cols   : {G_COLS}\n")

    print("Generating spectrum histograms ...")
    for N in all_Ns:
        folders_for_N = {k: v for k, v in folders.items() if k[0] == N}
        plot_for_N(N, folders_for_N, all_alphas, out_dir)

    print(f"\nDone. Figures under: {out_dir}")


if __name__ == "__main__":
    main()
