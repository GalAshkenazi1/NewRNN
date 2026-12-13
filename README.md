# RNN Research — chaos transitions in recurrent networks

Three trees, and the boundary between them is the point:

```
packages/HeavyRNN/   the simulation package. Changing it changes what every number means.
research/            the code that drives it.
results/             everything measured. Never hand-edited.
```

## Getting set up

```bash
julia --project=. -e 'using Pkg; Pkg.develop(path="packages/HeavyRNN"); Pkg.instantiate()'
cd packages/HeavyRNN && julia --project=. test/runtests.jl   # 570 tests
```

`HeavyRNN` is developed by path, not pinned to a version, so editing the package takes
effect immediately — which is what you want while the dynamics are still being chosen.

## Where things are

| | |
|---|---|
| `packages/HeavyRNN/src/` | dynamics, weight families, recording, and `analysis/` (Lyapunov, PR, sdPR, entropy, SVCA) |
| `research/common/` | `paths.jl` / `paths.py` — the one place that resolves roots |
| `research/pipeline/` | `landmarks → recordings → metrics → plots`. A README per stage. |
| `research/studies/` | one directory per question, each with a `STUDY.md`. `closed/` holds the finished ones. |
| `results/` | one directory per corpus, each with `data/ landmarks/ metrics/ pcs/ plots/`; plus `studies/` and `log.json` |
| `notes/` | papers and prose |

Never count `..` to the root — import the resolver:

```python
from paths import RESULTS, data, landmarks, metrics, plots   # research/common/paths.py
```
```julia
include(".../research/common/paths.jl")   # corpus_data, landmarks_dir, metrics_dir, ...
```

It finds the root by walking up to `Project.toml`. Counting directory levels has broken on
both reorganizations this repo has had.

## The corpora

`results/` is **corpus-first**: everything about one corpus is in one directory.

```
results/<corpus>/
  data/         index.csv + per-recording config.json; trajectory .npz ignored
  landmarks/    units.csv — the g*_eig / g*_MLE tables, per family and run
  metrics/      <set>/values.csv + manifest.json
  pcs/          pcs_index.csv + scores/*.npz
  plots/        EVERY figure for this corpus. No exceptions.
results/studies/<name>/     output belonging to a QUESTION, not a corpus
results/log.json            the run ledger, spanning corpora
```

| corpus | N | recordings | what it is |
|---|---|---|---|
| `levy_n2000` | 2000 | — | the Q1 v1 era; no recordings catalogue, read by closed studies s6, s7 |
| `levy_n3000` | 3000 | 1080 | symmetric α-stable, α = 1 … 2 |
| `families_n3025` | 3025 | 648 | signed log-normal and two exponential-kernel spatial sums |
| `spatial_n625` | 625 | 1080 | sparse Dale, DoG, multiplicative, + two controls |

**Figures live in `plots/` and nowhere else.** Checkable, and checked:
`find results -name '*.png' -not -path '*/plots/*'` returns nothing. A figure produced by a
timestamped run carries that run id as a filename prefix
(`q2v3_20261118T162235__mle_vs_alpha.png`), because two runs produce files of the same
name and the run is what tells them apart.

**Trajectories are not in git.** `results/<corpus>/data/index.csv` and every per-recording
`config.json` are tracked; the `.npz` are not, and most have been deleted. They are
reproducible bit-for-bit from the seed in `index.csv` — verified, rebuilt `rho_W0` matches
the recorded value to `0.0e+00`. Set `$HEAVYRNN_DATA` to keep them on another volume — it names a directory *of corpora*, so `data(c)` becomes `$HEAVYRNN_DATA/<c>`.

What this costs: a **new** metric on an old corpus needs a re-record, which is minutes at
N = 625 and hours at N = 3025. Everything already measured is in `results/metrics/`.

## The run ledger

`results/log.json` has one entry per run that wrote into `results/` — stage, corpus,
timestamp, outputs, what it produced, git sha. It is written by the pipeline, never by
hand. Rebuild or check it:

```bash
python3 research/tools/build_log.py            # backfill from disk
python3 research/tools/build_log.py --check    # verify, write nothing
```

## Conventions worth knowing before reading a figure

- Gains are expressed as `u = (g − g*_eig) / (g*_MLE − g*_eig)`: 0 is linear instability,
  1 is chaos onset. Families' absolute landmarks differ by more than 2×.
- Autonomous and driven are never pooled.
- Below `g*_eig` an autonomous state underflows to zero; its metrics are NaN by design.
- `PR ≈ 2` is the signature of a limit cycle, not of a two-dimensional attractor — PR is a
  second-moment measure and over-reads any curved low-dimensional manifold.
