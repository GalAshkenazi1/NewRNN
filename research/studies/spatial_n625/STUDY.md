---
question: Do the landmark gap and the dimensionality signature survive when structure is spatial rather than heavy-tailed?
status: active
corpus: [spatial_n625]
started: 2026-12-08
---

## Question

The landmark ratio g*_MLE/g*_eig had only ever been measured for symmetric alpha-stable weights, so it was impossible to say which part of the answer was about heavy tails and which about random matrices in general. This adds three spatially structured families on a 25x25 torus — sparse Dale's-law connectivity, an additive centre-surround (DoG) kernel, and distance-modulated variance — plus two controls re-run at the same N so family and N are never confounded.

## Method

N = 625 (25x25 periodic sheet). Five families: `gauss` and `gauss_plus_spatial` (controls), `dog_spatial`, `sparse_dale`, `mult_spatial`. Full pipeline at one representative parameter each; the landmark stage swept all 16 parameter points because it is cheap. T = 15000 held at the N = 3025 value, giving T/N = 24.

## Produced

`results/landmarks/spatial_n625/`, `results/data/spatial_n625/`, `results/metrics/spatial_n625/`, `results/pcs/spatial_n625/`, `results/plots/spatial_n625/`

## Findings

Every structured family sits above the Gaussian control (1.246): DoG 1.32–1.50, sparse Dale 1.59–1.76, multiplicative **3.26** at lambda = 1 falling to 1.21 at lambda = 8, which is the limit it should reach.

**The 3.26 comes with a caveat.** That family is already 7.9% tanh-saturated at its own chaos onset, 88% of its eigenvalues sit inside rho/2, and its PC trajectory is still a closed limit cycle holding 98.4% of variance two octaves past g*_MLE. rho is set by a handful of localized real modes, so the ratio describes those modes and not the network — the same situation as Levy alpha = 1.

**The ratio is N-dependent even for Gaussian** (1.246 here against 1.147 at N = 3025), which is why the controls were necessary.

**Inside the transition window, driven networks are bimodal.** Whether a realization sits at D ~ 2 or two orders of magnitude higher is set by the first eigenvalue to cross: a complex pair gives a Hopf bifurcation and a limit cycle (17/17 realizations at PR 1.7–6.6); a positive real eigenvalue gives a pitchfork and a static fixed point, around which the driven response can be high-dimensional (median PR 35). A **negative** real eigenvalue gives period-doubling — a discrete-map artefact with no continuous-time analogue, and the source of every exception to the rule.

## Rebuild

```bash
julia --project=. -t 10 research/studies/spatial_n625/src/gate_spectra.jl
research/studies/spatial_n625/src/launch_landmarks.sh 8
research/studies/spatial_n625/src/launch_recordings.sh <family> <param>
research/studies/spatial_n625/src/run_metrics.sh
python3 research/studies/spatial_n625/src/plot_metrics.py
```
