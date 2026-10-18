"""
Near-zero mass metrics for the Lyapunov spectrum.

The full spectrum is treated as a probability density via Gaussian KDE.
Metrics are computed from that density by integrating over signed windows
or by inverting the cumulative integral:

  slow_conv_mass  = ∫_{-th}^{0}  ρ(λ) dλ   — stable near-zero modes (left of zero)
  slow_div_mass   = ∫_{0}^{th}   ρ(λ) dλ   — unstable near-zero modes (right of zero)
  slow_mode_mass  = ∫_{-th}^{th} ρ(λ) dλ   — total near-zero mass (both sides)
  slow_mode_ratio = right / left             — fraction of near-zero mass that is
                                               positive (unstable); 0 for stable
                                               networks, approaches 1 at criticality
  th_mass_50      = smallest TH≥0 s.t. ∫_{-TH}^{TH} ρ(λ)dλ ≥ 0.5 × total_mass
                    — inverse metric: how wide a symmetric window is needed to
                      capture 50% of the full spectral mass?  Smaller TH = more
                      mass concentrated near zero = closer to criticality.

Design: KDE is computed once over the full spectrum range.  Any integration
window can then be applied with integrate_kde() without recomputation.

Public API
----------
compute_kde(spectrum, bw, n_pts)             -> (xs, dens)
integrate_kde(xs, dens, a, b)                -> float
th_for_mass_fraction(xs, dens, fraction)     -> float
compute_metrics(spectrum, th, bw)            -> dict
compute_from_folder(run_folder, th, bw)      -> dict
"""

from pathlib import Path

import numpy as np

TH_DEFAULT  = 0.1
BW_DEFAULT  = 0.02
N_PTS_KDE   = 2000


def compute_kde(
    spectrum: np.ndarray,
    bw: float = BW_DEFAULT,
    n_pts: int = N_PTS_KDE,
) -> tuple:
    """
    Gaussian KDE of ``spectrum`` evaluated over its full range.

    The grid covers [spectrum.min() - 3*bw, spectrum.max() + 3*bw] so
    that the kernel tails at the edges are fully captured.

    Parameters
    ----------
    spectrum : 1-D array of Lyapunov exponents
    bw       : Gaussian kernel bandwidth (default 0.02)
    n_pts    : number of evaluation points (default 2000)

    Returns
    -------
    xs   : 1-D array of shape (n_pts,) — evaluation grid
    dens : 1-D array of shape (n_pts,) — KDE density at each xs
    """
    margin = 3.0 * bw
    xs = np.linspace(spectrum.min() - margin, spectrum.max() + margin, n_pts)
    diffs = xs[:, None] - spectrum[None, :]         # (n_pts, N_spectrum)
    dens = np.mean(
        np.exp(-0.5 * (diffs / bw) ** 2) / (bw * np.sqrt(2.0 * np.pi)),
        axis=1,
    )
    return xs, dens


def integrate_kde(
    xs: np.ndarray,
    dens: np.ndarray,
    a: float,
    b: float,
) -> float:
    """
    Numerically integrate a pre-computed KDE over [a, b].

    Selects the subset of xs in [a, b] and applies the trapezoid rule.
    Returns 0.0 if no grid points fall in [a, b].
    """
    mask = (xs >= a) & (xs <= b)
    if mask.sum() < 2:
        return 0.0
    return float(np.trapezoid(dens[mask], xs[mask]))


def th_for_mass_fraction(
    xs: np.ndarray,
    dens: np.ndarray,
    fraction: float = 0.5,
) -> float:
    """
    Smallest TH≥0 such that ∫_{-TH}^{TH} ρ(λ) dλ ≥ fraction × total_mass.

    Uses the pre-computed KDE grid (xs, dens).  Returns nan if the grid has
    no non-negative xs values (spectrum entirely below zero with the KDE tail
    never reaching zero — very deep sub-critical conditions).

    Parameters
    ----------
    xs       : evaluation grid from compute_kde
    dens     : KDE density from compute_kde
    fraction : target mass fraction in (0, 1)  (default 0.5 = 50%)

    Returns
    -------
    TH : float — the threshold value; nan if unresolvable
    """
    # cumulative integral from left: cum[i] = ∫_{xs[0]}^{xs[i]} ρ dx
    cum = np.concatenate(
        [[0.0], np.cumsum((dens[:-1] + dens[1:]) / 2.0 * np.diff(xs))]
    )
    total = float(cum[-1])
    if total < 1e-12:
        return float("nan")
    target = fraction * total

    pos_mask = xs >= 0
    if not pos_mask.any():
        return float("nan")

    th_cands = xs[pos_mask]
    F_pos = np.interp(th_cands,  xs, cum)   # F(+TH)
    F_neg = np.interp(-th_cands, xs, cum)   # F(-TH)
    masses = F_pos - F_neg

    idx = np.searchsorted(masses, target)
    if idx >= len(th_cands):
        return float(th_cands[-1])
    if idx == 0:
        return float(th_cands[0])
    # linear interpolation between bracketing points
    th0, th1 = th_cands[idx - 1], th_cands[idx]
    m0, m1   = masses[idx - 1],   masses[idx]
    frac = (target - m0) / (m1 - m0) if m1 > m0 else 0.0
    return float(th0 + frac * (th1 - th0))


def compute_metrics(
    spectrum: np.ndarray,
    th: float = TH_DEFAULT,
    bw: float = BW_DEFAULT,
    n_pts: int = N_PTS_KDE,
) -> dict:
    """
    Compute all three near-zero mass metrics from a single KDE pass.

    Parameters
    ----------
    spectrum : 1-D array of Lyapunov exponents
    th       : integration half-width  (default 0.1)
    bw       : KDE bandwidth           (default 0.02)
    n_pts    : KDE grid resolution     (default 2000)

    Returns
    -------
    dict with keys:
        slow_conv_mass  : ∫_{-th}^{0}  ρ(λ) dλ
        slow_mode_mass  : ∫_{-th}^{th} ρ(λ) dλ
        slow_mode_ratio : right_mass / left_mass  (nan if left_mass < 1e-12)
    """
    xs, dens = compute_kde(spectrum, bw=bw, n_pts=n_pts)
    left_mass  = integrate_kde(xs, dens, -th,  0.0)
    right_mass = integrate_kde(xs, dens,  0.0,  th)
    ratio  = right_mass / left_mass if left_mass > 1e-12 else float("nan")
    th_50  = th_for_mass_fraction(xs, dens, fraction=0.5)
    return {
        "slow_conv_mass":  left_mass,
        "slow_div_mass":   right_mass,
        "slow_mode_mass":  left_mass + right_mass,
        "slow_mode_ratio": ratio,
        "th_mass_50":      th_50,
    }


def compute_from_folder(
    run_folder: Path,
    th: float = TH_DEFAULT,
    bw: float = BW_DEFAULT,
) -> dict:
    """
    Compute all three metrics for every seed spectrum in ``run_folder``
    and return per-metric summary statistics.

    Reads every  intermediate/seed_*/spectrum.npz  file.

    Returns
    -------
    dict with keys:
        slow_conv_mass_mean/std/se
        slow_mode_mass_mean/std/se
        slow_mode_ratio_mean/std/se  (NaN seeds excluded from stats)
        n_seeds
    Empty dict if no spectrum files are found.
    """
    run_folder = Path(run_folder)
    per_seed = {
        "slow_conv_mass":  [],
        "slow_div_mass":   [],
        "slow_mode_mass":  [],
        "slow_mode_ratio": [],
        "th_mass_50":      [],
    }

    for npz in sorted(run_folder.glob("intermediate/seed_*/spectrum.npz")):
        spectrum = np.load(npz)["value"]
        m = compute_metrics(spectrum, th=th, bw=bw)
        for k in per_seed:
            per_seed[k].append(m[k])

    if not per_seed["slow_conv_mass"]:
        return {}

    result = {"n_seeds": len(per_seed["slow_conv_mass"])}
    for metric, values in per_seed.items():
        vals = np.array(values)
        if metric in ("slow_mode_ratio", "th_mass_50"):
            vals = vals[~np.isnan(vals)]   # exclude NaN seeds
        n = len(vals)
        result[f"{metric}_mean"] = float(vals.mean()) if n > 0 else float("nan")
        result[f"{metric}_std"]  = float(vals.std(ddof=1)) if n > 1 else 0.0
        result[f"{metric}_se"]   = float(vals.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0

    return result
