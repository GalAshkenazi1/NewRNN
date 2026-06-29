"""
Complex-plane eigenvalue plots for the weights_eigen side project.

Loads all .npz files from data/ and generates two plot families:

  Plot A — alpha_comparison/alpha_comp_N{N}_gr{g_ratio}.png
    One panel per figure: all α values overlaid with distinct colors.
    Shows how heavier tails (lower α) produce outliers escaping the unit disk.

  Plot B — g_evolution/g_evo_a{alpha}_N{N}.png
    5 panels per figure (one per g_ratio): subcritical → supercritical.
    Shows the phase transition as coupling crosses g*.

Usage (from repo root):
    python3 research/weights_eigen/plot_eigenvalues.py
"""

import re
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_THIS_DIR  = Path(__file__).parent
_N_DIM_DIR = _THIS_DIR.parent / "n_dim"
_PLOT_DIR  = _N_DIM_DIR / "plotting"

sys.path.insert(0, str(_PLOT_DIR))
from plotting import _alpha_color

DATA_DIR  = _THIS_DIR / "data"
PLOTS_DIR = _THIS_DIR / "plots"

_FILE_RE = re.compile(
    r"^eigen_a([\d\-]+)_N(\d+)_gr([\d\-]+)_t(\d+)\.npz$"
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _parse_fname(name):
    m = _FILE_RE.match(name)
    if not m:
        return None
    alpha   = float(m.group(1).replace("-", "."))
    N       = int(m.group(2))
    g_ratio = float(m.group(3).replace("-", "."))
    trial   = int(m.group(4))
    return alpha, N, g_ratio, trial


def load_data(data_dir):
    """Return dict keyed by (alpha, N, g_ratio, trial) → {'re', 'im', 'g_star'}."""
    data = {}
    for f in sorted(Path(data_dir).glob("*.npz")):
        parsed = _parse_fname(f.name)
        if parsed is None:
            continue
        alpha, N, g_ratio, trial = parsed
        d = np.load(f)
        data[(alpha, N, g_ratio, trial)] = {
            "re":     d["re"],
            "im":     d["im"],
            "g_star": float(d["g_star"][0]),
        }
    return data


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _unit_circle(ax, lw=0.9, ls="--", color="black", label="|λ|=1"):
    circle = mpatches.Circle((0, 0), 1.0, fill=False,
                              linestyle=ls, linewidth=lw, color=color)
    ax.add_patch(circle)
    ax.plot([], [], ls=ls, lw=lw, color=color, label=label)


def _style_complex_ax(ax, lim):
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", lw=0.4, alpha=0.5)
    ax.axvline(0, color="gray", lw=0.4, alpha=0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Re(λ)", fontsize=8)
    ax.set_ylabel("Im(λ)", fontsize=8)
    ax.tick_params(labelsize=7)


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path.relative_to(_THIS_DIR)}")


# ---------------------------------------------------------------------------
# Plot A — alpha comparison (all α on one panel)
# ---------------------------------------------------------------------------

def plot_alpha_comparison(data, all_alphas, all_Ns, all_g_ratios, n_trials, out_dir):
    for N in all_Ns:
        for g_ratio in all_g_ratios:
            fig, ax = plt.subplots(1, 1, figsize=(5, 5))
            title = f"Eigenvalues in ℂ — N={N}, g/g*={g_ratio:.2g}"
            ax.set_title(title, fontsize=10)

            # Collect axis limits across all alphas first
            all_re, all_im = [], []
            for alpha in all_alphas:
                for t in range(1, n_trials + 1):
                    d = data.get((alpha, N, g_ratio, t))
                    if d:
                        all_re.extend(d["re"])
                        all_im.extend(d["im"])
            if not all_re:
                plt.close(fig)
                continue
            lim = max(np.percentile(np.abs(all_re + all_im), 99.5), 1.2)

            _unit_circle(ax)

            for alpha in all_alphas:
                color = _alpha_color(alpha, all_alphas)
                re_all, im_all = [], []
                for t in range(1, n_trials + 1):
                    d = data.get((alpha, N, g_ratio, t))
                    if d:
                        re_all.extend(d["re"])
                        im_all.extend(d["im"])
                if not re_all:
                    continue
                ax.scatter(re_all, im_all, s=1.5, color=color, alpha=0.4,
                           linewidths=0, label=f"α={alpha}")

            _style_complex_ax(ax, lim)
            ax.legend(loc="upper right", fontsize=7, markerscale=4,
                      framealpha=0.85, title="α", title_fontsize=8)
            fig.tight_layout()

            g_str = str(round(g_ratio, 2)).replace(".", "-")
            _save(fig, out_dir / f"alpha_comp_N{N}_gr{g_str}.png")


# ---------------------------------------------------------------------------
# Plot B — g_ratio evolution for one (alpha, N)
# ---------------------------------------------------------------------------

def plot_g_evolution(data, all_alphas, all_Ns, all_g_ratios, n_trials, out_dir):
    n_panels = len(all_g_ratios)
    trial_colors = plt.cm.cool(np.linspace(0.2, 0.9, n_trials))

    for N in all_Ns:
        for alpha in all_alphas:
            fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * 3.2, 3.5),
                                     sharex=True, sharey=True)
            a_str = str(round(alpha, 2)).replace(".", "-")
            fig.suptitle(f"Eigenvalue evolution — α={alpha}, N={N}", fontsize=10, y=1.01)

            # Global axis limit across all g_ratios for this (alpha, N)
            all_vals = []
            for g_ratio in all_g_ratios:
                for t in range(1, n_trials + 1):
                    d = data.get((alpha, N, g_ratio, t))
                    if d:
                        all_vals.extend(list(d["re"]) + list(d["im"]))
            if not all_vals:
                plt.close(fig)
                continue
            lim = max(np.percentile(np.abs(all_vals), 99.5), 1.2)

            for j, g_ratio in enumerate(all_g_ratios):
                ax = axes[j]
                ax.set_title(f"g/g*={g_ratio:.2g}", fontsize=8)
                _unit_circle(ax, label="_nolegend_")

                for t_idx, t in enumerate(range(1, n_trials + 1)):
                    d = data.get((alpha, N, g_ratio, t))
                    if d is None:
                        continue
                    ax.scatter(d["re"], d["im"], s=1.2,
                               color=trial_colors[t_idx], alpha=0.5,
                               linewidths=0)

                _style_complex_ax(ax, lim)
                if j > 0:
                    ax.set_ylabel("")

            fig.tight_layout()
            _save(fig, out_dir / f"g_evo_a{a_str}_N{N}.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Loading data from {DATA_DIR} ...")
    data = load_data(DATA_DIR)
    if not data:
        print("No data files found. Run generate_eigenvalues.jl first.")
        return

    keys       = list(data.keys())
    all_alphas = sorted({k[0] for k in keys})
    all_Ns     = sorted({k[1] for k in keys})
    all_g_ratios = sorted({k[2] for k in keys})
    n_trials   = max(k[3] for k in keys)

    print(f"  {len(data)} files loaded.")
    print(f"  α:    {all_alphas}")
    print(f"  N:    {all_Ns}")
    print(f"  g/g*: {all_g_ratios}")
    print(f"  trials: {n_trials}")

    print("\nPlot A — alpha comparison ...")
    plot_alpha_comparison(data, all_alphas, all_Ns, all_g_ratios, n_trials,
                          PLOTS_DIR / "alpha_comparison")

    print("\nPlot B — g_ratio evolution ...")
    plot_g_evolution(data, all_alphas, all_Ns, all_g_ratios, n_trials,
                     PLOTS_DIR / "g_evolution")

    n_a = len(all_Ns) * len(all_g_ratios)
    n_b = len(all_Ns) * len(all_alphas)
    print(f"\nDone. {n_a} alpha-comparison + {n_b} g-evolution PNGs under plots/")


if __name__ == "__main__":
    main()
