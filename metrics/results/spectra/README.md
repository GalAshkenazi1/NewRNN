# The spectrum of W₀ in the complex plane, for all eight weight families

Eigenvalues of the **unit-gain** weight matrix — W₀, before `set_gain!` touches it — for the
five α-stable tail widths and the three new families. 48 networks: 8 series × 6 realizations.

| file | what it shows |
|---|---|
| `spectra_raw.png` | eigenvalues as they are, one panel per family, **own axes per panel** |
| `spectra_normalized.png` | every spectrum ÷ its own ρ, shared axes, both landmarks as circles |
| `spectra_realizations.png` | all six draws per family overlaid, in ρ units |
| `spectra_summary.csv` | ρ, the landmark ratio, the spectral gap, and the seed, per network |

Rebuild:

    julia --project=. -t 10 studies/weight_families/src/eigenvalues.jl   # ~2.5 min
    python3 studies/weight_families/report/plot_spectra.py

## How the matrices were obtained

W₀ is **never recorded** — it is 73 MB at N = 3025, and 648 of them would be 47 GB against
trajectories that are the actual measurement. The *seed* is recorded, and
`build_family_rnn` (src/weight_families.jl) is the single definition both the landmark
sweep and the recording sweep draw from, so re-seeding reproduces the matrix.

This is **checked, not trusted**: `data/index.csv` stores `rho_W0` for every recording, and
the script errors out unless the rebuilt ρ matches it to better than 1e-8. All 48 matched
to **0.0e+00** — bit-for-bit. A mismatch would have meant the figure was of networks nobody
measured.

## Reading the normalized figure

Scale is meaningless across these families (`g/√N` is chosen so ρ stays O(1), not because
the number means anything), so raw radii span 1.0 to 35 and only ratios compare. Dividing
by ρ fixes the axis *and* puts both landmarks in the picture:

- at gain g the spectrum is g × W₀'s, so its radius is `g·ρ`;
- at `g = g*_eig = 1/ρ` the radius is exactly **1** — the solid circle, linear instability;
- at `g = g*_MLE` it is `g*_MLE/g*_eig` — the dashed circle, the chaos onset.

The annulus between them is the landmark ratio, drawn to scale.

**The outer circle is not part of the spectrum.** Nothing is plotted on it. It marks where
*that network's* leading eigenvalue would sit once the gain reaches chaos onset. It is the
drawn realization's own ratio, not the family's — the family median is printed beside it,
and the two can differ a lot (the log-normal + spatial draw shown is 2.00 against a median
of 1.68).

## Which realization is drawn

`spectra_raw.png` and `spectra_normalized.png` show the realization whose **ρ is the median
of its six**. This matters: at α = 1 the six ρ run 4.3 to 35.1, so "the spectrum of α = 1"
is a different picture depending on the draw. `spectra_realizations.png` shows all six.

## What is in them

**Heavy tails hollow out the disc.** At α = 2 the eigenvalues fill a disc uniformly to the
edge — the circular law. As α falls the bulk collapses toward the origin while a sparse
halo carries the radius: the fraction of eigenvalues inside ½ρ runs **26% → 52% → 78% →
95% → 97%** across α = 2 → 1. At α = 1 the spectral radius is set by a handful of outliers
and describes almost none of the spectrum. Since `g*_eig = 1/ρ`, the linear-instability
landmark at heavy tails is a statement about those few modes, not about the network.

**Signed log-normal is a circular-law disc.** ρ = 1.016 against the circular-law prediction
of exactly 1, 26% inside ½ρ — statistically indistinguishable from α = 2 in shape, despite
being the family built to be biologically realistic. Finite variance is what matters, not
how skewed the weights look.

**The spatial families are visibly a different object**: a disc with a teardrop point
pulled out along the **positive real axis**. That is the kernel showing through — a
deterministic function of distance is forced to be symmetric, so it contributes a real
spectrum, while the random part contributes the disc. In all 12 spatial draws the leading
eigenvalue sits within **4.7% of the real axis** (max |Im|/ρ = 0.035 and 0.047); across the
36 unstructured draws it is anywhere, median 0.6.

Note that "leading eigenvalue is real" alone does **not** separate the families — heavy
tails also throw real outliers (4 of 6 at α = 1.5). What separates them is that the spatial
ones are real *every time*, and that the departure from the disc is a smooth bulge rather
than a scatter of isolated points.
