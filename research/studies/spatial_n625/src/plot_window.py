#!/usr/bin/env python3
"""The transition window, 0 <= u <= 1, every realization drawn separately.

    python3 research/studies/spatial_n625/src/plot_window.py

One figure per network type; rows are dimensionality metrics, columns are the two drives.
Figures go to results/spatial_n625/plots/metrics/.

WHY EVERY REALIZATION AND NO MEDIAN. Inside the window these networks are BIMODAL: some sit
at D ~ 2 from g*_eig onward, others stay two orders of magnitude higher and collapse only
near the onset. A median over six then crosses between the two branches and draws a rise
followed by a fall that no individual network does. The branches are the finding; the
median is an artifact of mixing them.

LINE STYLE CARRIES THE MECHANISM. Which branch a network takes is set by the nature of the
first eigenvalue of W0 to cross the unit circle:

  - a COMPLEX PAIR crossing is a Hopf bifurcation -> a limit cycle, a 2-D object, so the
    driven response rides it and PR ~ 2  (drawn dashed);
  - a REAL eigenvalue crossing is a pitchfork -> a fixed point, and the driven response is
    linear filtering around it, spread over however many modes sit near critical, which can
    be hundreds  (drawn solid).

The spatial families have a symmetric kernel, which contributes a real spectrum and so
produces real leading eigenvalues; that is why the effect appears here and not in an
unstructured Gaussian.
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
def _repo_root():
    """Walk up to the Project.toml marker. Counting `..` broke on the 2026-12-13 reorg,
    which moved this file one level deeper; a marker search cannot drift that way."""
    p = HERE
    while p != os.path.dirname(p):
        if os.path.isfile(os.path.join(p, "Project.toml")):
            return p
        p = os.path.dirname(p)
    raise RuntimeError("no Project.toml above %s" % HERE)


REPO = _repo_root()
OUT = os.path.join(REPO, "results", "spatial_n625", "plots", "metrics")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdcd8"
DUST = 1e-2          # below this a "dimension" is floating-point noise, not a measurement
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8,
                     "text.color": INK, "figure.facecolor": "white",
                     "axes.edgecolor": INK2, "axes.linewidth": 0.7})

# (key, title, data root, metric root, family, param, M_full, M_scale, eigen dir)
TARGETS = [
    ("n3025_gauss_plus_spatial", "N = 3025   Gaussian + spatial,  c = 0.05",
     "results/families_n3025/data", "results/families_n3025/metrics", "gauss_plus_spatial", 0.05, 3000, 1024,
     "results/families_n3025/landmarks/eigenvalues"),
    ("n3025_lognormal_plus_spatial", "N = 3025   log-normal + spatial,  c = 0.05",
     "results/families_n3025/data", "results/families_n3025/metrics", "lognormal_plus_spatial", 0.05, 3000, 1024,
     "results/families_n3025/landmarks/eigenvalues"),
    ("n625_gauss_plus_spatial", "N = 625   Gaussian + spatial,  c = 0.032",
     "results/spatial_n625/data", "results/spatial_n625/metrics", "gauss_plus_spatial",
     0.032, 625, 625, "results/spatial_n625/landmarks/eigenvalues"),
]

# (metric set, metric, quantity, which M, y label, log y)
METRICS = [
    ("basic|fullN",    "pr_cov",   "pr",           "full",  "D  (covariance PR)",  True),
    ("basic|fullN",    "pr_pear",  "pr",           "full",  "D  (correlation PR)", True),
    ("svca|fullN",     "svca",     "n_reliable",   "full",  "reliable SVCA comp.", True),
    ("scaleDep",       "corr_dim", "d_corr_slope", "scale", "$D_{corr}$ (r→0)",    True),
    ("scaleDep",       "sdpr",     "d_pr_limit",   "scale", "$D_{PR}$(r→0)",       True),
]


def read_index(root):
    with open(os.path.join(REPO, root, "index.csv")) as fh:
        return {r["rec_id"]: r for r in csv.DictReader(fh)}


def leading_is_real(eigdir, family, param, realization):
    """True when the first eigenvalue to cross is real -> pitchfork rather than Hopf.

    Computed from the stored spectrum, not from a column: the N = 3025 index records
    `max_im` over ALL eigenvalues, which says nothing about the LEADING one -- its value is
    ~0.73*rho for every spatial realization, real-led or not.
    """
    base = os.path.join(REPO, eigdir)
    tag = "%s_%s_r%02d" % (family, ("%.2f" % param).replace(".", "p"), realization)
    cands = [os.path.join(base, "spectra", tag + ".npz"),
             os.path.join(base, tag + ".npz"),
             os.path.join(base, "%s_%s_r%02d.npz"
                          % (family, ("%g" % param).replace(".", "p"), realization))]
    f = next((c for c in cands if os.path.isfile(c)), None)
    if f is None:
        return None
    z = np.load(f)
    re, im = (z["re"], z["im"]) if "re" in z else (z["ev"][:, 0], z["ev"][:, 1])
    mod = np.hypot(re, im)
    top = int(np.argmax(mod))
    return bool(abs(im[top]) / mod[top] < 1e-6)


def series(metric_root, idx, sets, metric, qty, M, family, param, drive):
    """{realization: [(u, value), ...]} over 0 <= u <= 1, in u order."""
    for sname in sets:
        path = os.path.join(REPO, metric_root, sname, "values.csv")
        if not os.path.isfile(path):
            continue
        out = {}
        with open(path) as fh:
            for r in csv.DictReader(fh):
                if r["metric"] != metric or r["quantity"] != qty:
                    continue
                if int(float(r["M"])) != M:
                    continue
                ix = idx.get(r["rec_id"])
                if ix is None or ix["drive"] != drive or ix["family"] != family:
                    continue
                if abs(float(ix["family_param"]) - param) > 1e-9:
                    continue
                u, v = float(ix["u"]), float(r["value"])
                if not (-1e-9 <= u <= 1 + 1e-9) or not np.isfinite(v):
                    continue
                # A decayed autonomous recording is denormal dust, and the estimators
                # happily return a "dimension" of 1e-25 for it. Nothing below DUST is a
                # dimension; dropping it keeps a log axis from spanning 25 decades of noise.
                if v < DUST:
                    continue
                out.setdefault(int(ix["realization"]), []).append((u, v))
        if out:
            return {k: sorted(v) for k, v in out.items()}
    return {}


def main():
    os.makedirs(OUT, exist_ok=True)
    for key, title, droot, mroot, family, param, M_full, M_scale, eigdir in TARGETS:
        idx = read_index(droot)
        fig, axes = plt.subplots(len(METRICS), 2, figsize=(10.4, 2.3 * len(METRICS)),
                                 squeeze=False, sharex=True)
        reals_seen, kinds = set(), {}
        for i, (sets, metric, qty, which, ylab, logy) in enumerate(METRICS):
            M = M_full if which == "full" else M_scale
            for j, drive in enumerate(("autonomous", "driven")):
                ax = axes[i][j]
                data = series(mroot, idx, sets.split("|"), metric, qty, M, family,
                              param, drive)
                cmap = plt.get_cmap("turbo")
                allr = sorted(data)
                for n, real in enumerate(allr):
                    pts = data[real]
                    if len(pts) < 2:
                        continue
                    reals_seen.add(real)
                    isreal = leading_is_real(eigdir, family, param, real)
                    kinds[real] = isreal
                    col = cmap(0.08 + 0.84 * (n / max(len(allr) - 1, 1)))
                    ax.plot([p[0] for p in pts], [p[1] for p in pts],
                            "-" if isreal else "--", color=col, lw=1.5 if isreal else 1.1,
                            marker="o", ms=3, alpha=0.9,
                            label="r%d %s" % (real, "real" if isreal else
                                              ("cplx" if isreal is False else "?"))
                            if i == 0 and j == 1 else None)
                if logy:
                    ax.set_yscale("log")
                ax.set_xlim(-0.03, 1.03)
                ax.grid(True, color=GRID, lw=0.5, alpha=0.6); ax.set_axisbelow(True)
                ax.tick_params(labelsize=7, colors=INK2)
                ax.axvline(0.0, color="#2d7dd2", lw=1.0, ls=":", alpha=0.9)
                ax.axvline(1.0, color="#c1121f", lw=1.0, ls=":", alpha=0.9)
                if j == 0:
                    ax.set_ylabel(ylab, fontsize=8)
                if i == 0:
                    ax.set_title(drive, fontsize=10,
                                 color="#0f4a96" if j == 0 else "#f47230")
        for j in range(2):
            axes[-1][j].set_xlabel("u = (g − g*_eig) / (g*_MLE − g*_eig)"
                                   "        0 = linear instability, 1 = chaos onset",
                                   fontsize=8)
        if reals_seen:
            axes[0][1].legend(frameon=False, fontsize=6.5, loc="upper right", ncol=2)
        nreal = sum(1 for v in kinds.values() if v)
        fig.suptitle("%s — inside the transition window, every realization\n"
                     "solid = leading eigenvalue REAL (pitchfork → fixed point);  "
                     "dashed = COMPLEX pair (Hopf → limit cycle, D ≈ 2).   "
                     "%d of %d realizations real."
                     % (title, nreal, len(kinds)), fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.945))
        p = os.path.join(OUT, "window_%s.png" % key)
        fig.savefig(p, dpi=160)
        print("wrote", os.path.normpath(p))


if __name__ == "__main__":
    main()
