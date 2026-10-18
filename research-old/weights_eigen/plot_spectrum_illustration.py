"""
Lyapunov spectrum illustration — slow_mode_mass metric.

For each condition (alpha, g_ratio, N), loads all seeds' Lyapunov spectra,
plots the smoothed density, and colors the [-TH, TH] region to show
how slow_mode_mass is computed.

Output: plots/spectrum_illustration.png

Usage (from repo root):
    python3 research/weights_eigen/plot_spectrum_illustration.py
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import gaussian_kde

_THIS_DIR    = Path(__file__).parent
_N_DIM_DIR   = _THIS_DIR.parent / "n_dim"
_RESULTS_DIR = _N_DIM_DIR / "archive" / "MAIN" / "results"
PLOTS_DIR    = _THIS_DIR / "plots"

TH = 0.1   # TH_DEFAULT from near_zero_mass/metric.py

# Three representative conditions at the same g_ratio so α effect is clear
CONDITIONS = [
    {"alpha": 1.75, "g_ratio": 1.05, "N": 2000},
    {"alpha": 1.9,  "g_ratio": 1.05, "N": 2000},
    {"alpha": 2.0,  "g_ratio": 1.05, "N": 2000},
]

X_LO, X_HI = -1.3, 0.25     # display range; bulk tail beyond -1.3 clipped
BW_ABS      = 0.015          # KDE bandwidth (same order as BW_DEFAULT=0.02 in metric.py)
N_EVAL      = 1500           # KDE evaluation points


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _find_run(alpha: float, g_ratio: float, N: int) -> "Path | None":
    alpha_str   = str(alpha).replace(".", "-")
    g_ratio_str = str(g_ratio).replace(".", "-")
    prefix      = f"run_{N}_{alpha_str}_{g_ratio_str}_"
    for d in sorted(_RESULTS_DIR.iterdir()):
        if d.name.startswith(prefix):
            return d
    return None


def _load_spectra(run_dir: Path) -> np.ndarray:
    """Pool Lyapunov spectra across all available seeds."""
    arrays = []
    for seed_dir in sorted((run_dir / "intermediate").iterdir()):
        npz = seed_dir / "spectrum.npz"
        if npz.exists():
            arrays.append(np.load(npz)["value"])
    return np.concatenate(arrays) if arrays else np.array([])


def _spectrum_density(spectrum: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Evaluate smoothed KDE at xs. Absolute bandwidth = BW_ABS."""
    bw = BW_ABS / np.std(spectrum)
    kde = gaussian_kde(spectrum, bw_method=bw)
    return kde(xs)


# ---------------------------------------------------------------------------
# Metric computation (mirrors near_zero_mass/metric.py)
# ---------------------------------------------------------------------------

def _slow_mode_mass(spectrum: np.ndarray) -> dict:
    conv = float(np.mean((-TH < spectrum) & (spectrum <= 0)))
    div  = float(np.mean(( 0 < spectrum) & (spectrum <  TH)))
    return {"conv": conv, "div": div, "total": conv + div}


# ---------------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------------

def main():
    fig, axes = plt.subplots(1, len(CONDITIONS),
                             figsize=(14, 4.8), sharey=True,
                             gridspec_kw={"wspace": 0.06})

    xs = np.linspace(X_LO, X_HI, N_EVAL)

    # Region colors
    C_BULK = "#d0d0d0"
    C_CONV = "#3b8fd4"   # blue  — converging slow modes
    C_DIV  = "#e05c3a"   # red   — diverging slow modes

    for ax, cond in zip(axes, CONDITIONS):
        alpha   = cond["alpha"]
        g_ratio = cond["g_ratio"]
        N       = cond["N"]

        run_dir  = _find_run(alpha, g_ratio, N)
        spectrum = _load_spectra(run_dir) if run_dir else np.array([])

        if spectrum.size == 0:
            ax.text(0.5, 0.5, "data not found",
                    transform=ax.transAxes, ha="center", va="center")
            continue

        metrics = _slow_mode_mass(spectrum)
        n_seeds = spectrum.size // N

        # Only pass exponents in a slightly wider range to the KDE to avoid
        # tail distortion from very negative outliers
        spec_kde = spectrum[spectrum > X_LO - 0.3]
        ys = _spectrum_density(spec_kde, xs)

        # --- Fill regions ---
        mask_bulk = xs <  -TH
        mask_conv = (-TH <= xs) & (xs <=  0)
        mask_div  = ( 0  <  xs) & (xs <= TH)
        mask_right = xs > TH

        ax.fill_between(xs, ys, where=mask_bulk,  color=C_BULK, alpha=0.55, zorder=1)
        ax.fill_between(xs, ys, where=mask_conv,  color=C_CONV, alpha=0.85, zorder=2,
                        label=f"slow conv  {metrics['conv']*100:.1f}%")
        ax.fill_between(xs, ys, where=mask_div,   color=C_DIV,  alpha=0.85, zorder=2,
                        label=f"slow div   {metrics['div']*100:.1f}%")
        ax.fill_between(xs, ys, where=mask_right, color=C_BULK, alpha=0.55, zorder=1)

        # KDE outline on top
        ax.plot(xs, ys, color="black", lw=1.1, zorder=4)

        # Threshold lines
        ax.axvline(-TH, color="black", lw=0.9, ls="--", alpha=0.7, zorder=3)
        ax.axvline( 0,  color="black", lw=0.7, ls="-",  alpha=0.5, zorder=3)
        ax.axvline( TH, color="black", lw=0.9, ls="--", alpha=0.7, zorder=3)

        # Bracket annotation for the ±TH region
        ymax_at_th = _spectrum_density(spec_kde, np.array([-TH, TH])).min()
        y_arrow = -0.06 * ys.max()
        ax.annotate("", xy=(-TH, y_arrow), xytext=(TH, y_arrow),
                    xycoords="data", textcoords="data",
                    arrowprops=dict(arrowstyle="<->", color="black", lw=1.0),
                    annotation_clip=False)
        t = ax.text(0, y_arrow - 0.03 * ys.max(), "±TH = ±0.1",
                    ha="center", va="top", fontsize=8)
        t.set_clip_on(False)

        # Metric box
        total_pct = metrics["total"] * 100
        ax.text(0.97, 0.96,
                f"slow_mode_mass\n= {total_pct:.1f}%",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9.5, color="black", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="gray", alpha=0.9))

        ax.set_title(f"α = {alpha},  g/g* = {g_ratio},  N = {N}  ({n_seeds} seeds)",
                     fontsize=10, pad=5)
        ax.set_xlabel("Lyapunov exponent λ", fontsize=10)
        ax.set_xlim(X_LO, X_HI)
        ax.set_ylim(bottom=y_arrow - 0.12 * ys.max())
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.1))

        # Legend (only meaningful labels)
        leg = ax.legend(fontsize=8.5, loc="upper left",
                        framealpha=0.85, handlelength=1.2)

    axes[0].set_ylabel("density", fontsize=10)

    # Common bulk patch for legend on first axes
    bulk_patch = plt.Rectangle((0, 0), 1, 1, fc=C_BULK, alpha=0.55)
    axes[0].legend(
        handles=[
            plt.Rectangle((0,0), 1, 1, fc=C_CONV, alpha=0.85),
            plt.Rectangle((0,0), 1, 1, fc=C_DIV,  alpha=0.85),
            plt.Rectangle((0,0), 1, 1, fc=C_BULK,  alpha=0.55),
        ],
        labels=["slow conv (−TH<λ≤0)", "slow div (0<λ<TH)", "bulk"],
        fontsize=8, loc="upper left", framealpha=0.9,
    )

    fig.suptitle(
        "Lyapunov spectrum density — computing  slow_mode_mass = #{|λ| < TH} / N\n"
        "colored region = slow modes near zero",
        fontsize=11, y=1.01,
    )

    out = PLOTS_DIR / "spectrum_illustration.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out.relative_to(_THIS_DIR)}")


if __name__ == "__main__":
    main()
