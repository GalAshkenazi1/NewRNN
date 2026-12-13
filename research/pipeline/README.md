# The pipeline

Four stages, in this order. Each consumes the previous one's output directory and writes
into `results/`. A new corpus is "run these four".

```
landmarks  ──►  recordings  ──►  metrics  ──►  plots
 units.csv      index.csv +       values.csv     figures
 g*_eig,        trajectory.npz    per metric
 g*_MLE                           set
```

Nothing here is a research question. These stages are the machinery every question runs,
which is why they are not under `studies/` — filed beside `s1_start_rule` they looked
optional, and the `v2`/`v3` suffixes in their old paths read as alternatives rather than as
version history.

| stage | reads | writes |
|---|---|---|
| `landmarks` | nothing (draws W₀ from seeds) | `results/<corpus>/landmarks/<family>/` |
| `recordings` | `results/landmarks/` | `results/<corpus>/data/` |
| `metrics` | `results/data/` | `results/<corpus>/metrics/<set>/`, `results/<corpus>/pcs/` |
| `plots` | `results/metrics/`, `results/pcs/` | `results/<corpus>/plots/<topic>/` |

**The order is not a convention, it is a dependency.** The gain ladder every recording sits
on is built from that network's own `g*_eig` and `g*_MLE`, so a recording whose landmarks
were measured at a different N — or from a different seed — is silently wrong rather than
approximately right. `recordings` checks this and refuses.
