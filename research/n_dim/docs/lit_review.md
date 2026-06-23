# Literature Review — Dimensionality Scaling in RNNs Near the Edge of Chaos

**Project context.** Shriki Lab (BGU). Research question: how does the dimensionality of the chaotic attractor in an RNN depend on network size $N$, and is this dependence stronger near the critical gain $g^*$ (edge of chaos) than away from it? Twist: weights drawn from Lévy α-stable distributions rather than Gaussian, following Xie et al. 2025.

**Working hypothesis.** Near $g^*$, the correlation between $N$ and attractor dimensionality is stronger than in deeply quiescent or deeply chaotic regimes.

**Papers covered.**
1. **Xie, Mihalas, Kuśmierz 2025** — *Slow Transition to Low-Dimensional Chaos in Heavy-Tailed RNNs* (NeurIPS). The methodological backbone.
2. **Manley, Demas, Kim, Martínez Traub, Vaziri 2024** — *Unbounded scaling of dimensionality with neuron number* (bioRxiv). The empirical N-vs-dim benchmark.
3. **Recanatesi, Pereira-Obilinovic, Murakami, Mainen, Mazzucato 2022** — *Metastable attractors explain variable timing* (Neuron). Pattern-conditioned PR and noise-correlation alignment.
4. **Bauer, Bialek, Goddard, Holmes, Krishnamurthy, Palmer, Pang, Schwab, Susman 2025** — *Optimization and variability can coexist* (arXiv). Sloppy-mode framework; parameter-space dim.
5. **Palgi et al. 2025** — *Head-direction cells as a neural compass in bats navigating outdoors* (Science). Ring-attractor manifold geometry; UMAP demonstration.

---

## 1. Paper-by-paper relevance map

| Paper | Direct relevance to N-vs-dim | What it contributes |
|-------|----|----|
| Xie et al. 2025 | **Central** | $g^*(N,\alpha)$ formula; $D_{KY}$ and PR vs $g$ across $\alpha$; the heavy-tailed-RNN setup itself |
| Manley et al. 2024 | **Central (empirical)** | SVCA method; $D \propto N^{0.67}$ scaling law in cortex; cross-validation as ground truth for "reliable" dimensions |
| Recanatesi & Mazzucato 2022 | **Methodological** | State-conditioned PR; CCA-based subspace alignment; useful pipeline for our HMM-segmented RNN states |
| Bauer/Bialek et al. 2025 | **Conceptual / tangential** | Sloppy-mode framework; soft modes accumulate at $g \to 1$ in linear RNN (Box 4); parameter-vs-activity distinction |
| Palgi et al. 2025 | **Calibration / counterpoint** | UMAP recipe; reminder that intrinsic dim can be bounded by *architecture* (ring) regardless of $N$; suggests adding nonlinear dim-reduction to our toolkit |

---

## 2. Catalogue of dimensionality metrics

Organized by category. Each entry: definition → formula → interpretation → source paper(s) → computational notes.

### 2.1 Lyapunov-spectrum-based (intrinsic, dynamical)

Best for **attractor geometry**. Requires Jacobian of the dynamics → expensive for large $N$.

#### (M1) Maximum Lyapunov Exponent (MLE, $\lambda_{\max}$)

Not a dimensionality measure per se, but the standard chaos diagnostic and the operational definition of $g^*$ (where $\lambda_{\max}$ crosses zero).

$$
\lambda_{\max} = \lim_{t \to \infty} \frac{1}{t} \ln \frac{\|\delta x(t)\|}{\|\delta x(0)\|}
$$

For discrete-time RNN $x(t+1) = \phi(Wx(t))$ with Jacobian $J(t) = D\phi(Wx(t)) \cdot W$:

$$
\lambda_{\max} = \lim_{T \to \infty} \frac{1}{T} \sum_{t=1}^{T} \ln \|J(t) \cdots J(1) \, v_0\|
$$

Computed via QR-based algorithm (Vogt et al. 2022, Appendix C of Xie). **Source:** Xie et al. 2025.

#### (M2) Full Lyapunov spectrum $\{\lambda_1 \geq \lambda_2 \geq \dots \geq \lambda_N\}$

Iteratively QR-decompose the cumulative Jacobian to track all $N$ tangent-space directions:

```
For t = 1..T:
    J ← Jacobian at state x(t)
    Q ← J · Q
    Q, R ← qr(Q)            # re-orthogonalize
    if t > warmup:
        γ_i ← γ_i + log|R_ii|
λ_i = γ_i / (T - warmup)
```

The **density of $\lambda_i$ near zero** indicates the size of the slow manifold (marginally stable directions). **Source:** Xie et al. 2025, Fig 3A.

Computational note: full spectrum requires $O(N^3)$ per step (QR). For our $N = 10000$ this is feasible only for short trajectories. For our largest $N$ consider top-$k$ truncated spectrum.

#### (M3) Lyapunov / Kaplan–Yorke dimension $D_{KY}$

Estimates the **information (fractal) dimension** of the attractor.

$$
D_{KY} = k + \frac{\sum_{i=1}^{k} \lambda_i}{|\lambda_{k+1}|}, \quad k = \max\left\{ j : \sum_{i=1}^{j} \lambda_i \geq 0 \right\}
$$

Counts the effective number of locally-expanding directions plus a fractional correction. **Source:** Frederickson et al. 1983; Farmer et al. 1983; used in Xie et al. 2025 (Eq. 4, Fig 3B).

**Key finding from Xie:** at fixed $g$ in chaos, $D_{KY}$ falls sharply with $\alpha \to 1$ (heavy tails). At $N=1000$, peak $D_{KY}$ ≈ 250 for $\alpha=2$, ≈ 25 for $\alpha=1$ (Fig 3B). Ablation (Appendix I) shows peak $D_{KY}$ ≈ 800 at $N=3000$ for $\alpha=2$ — so $D_{KY}/N$ is around 0.25 for Gaussian RNNs in our regime.

#### (M4) Slow-manifold density

Histogram of Lyapunov exponents near zero. **Heuristic** but visually informative. **Source:** Xie et al. 2025, Fig 3A. A quantitative version is the count of $|\lambda_i| < \epsilon$ for some small $\epsilon$.

---

### 2.2 Linear / covariance-based (population activity)

Best for **how variance is distributed across modes**. Cheap to compute. Linear approximation → may overestimate true manifold dim for nonlinear attractors.

#### (M5) Participation Ratio (PR)

The workhorse dim measure in systems neuroscience.

$$
\text{PR} = \frac{\left(\sum_i \tilde\lambda_i\right)^2}{\sum_i \tilde\lambda_i^2} = \frac{(\mathrm{Tr}\, S)^2}{\mathrm{Tr}\, S^2}
$$

where $\tilde\lambda_i$ are eigenvalues of the empirical covariance $S = \frac{1}{T-1}\sum_t (x_t - \bar x)(x_t - \bar x)^T$. PR ranges from 1 (all variance in one mode) to $N$ (uniform).

**Sources:** Kramer & MacKinnon 1993; Gao et al. 2017; Recanatesi et al. 2022; Xie et al. 2025 (Eq. 5).

**Important caveat:** PR is a *second-order* statistic. It systematically *overestimates* the dimensionality of curved/nonlinear manifolds — it fits an ellipsoid to whatever shape the data have (Xie et al. 2025 explicitly say this in §3.4: "PR is a linear method that approximates the manifold by an ellipsoid, and as such it may significantly overestimate the dimensionality of a highly nonlinear manifold").

**Computational note:** requires $T > N$ samples for $S$ to be full-rank. With $N = 10000$ this means $T \geq 10001$.

#### (M6) Fractional / normalized PR

$$
\text{PR}_{\text{frac}} = \text{PR} / N
$$

Used by Recanatesi & Mazzucato 2022 (Fig 6A) to compare across different ensemble sizes — essential for our N-sweep where raw PR is not comparable across $N$.

#### (M7) State-conditioned PR

Instead of computing $S$ from the full trajectory, condition on a network state/pattern $m$:

$$
S(m)_{ij} = \frac{1}{N_T}\sum_{a=1}^{N_T} \left( r^a_i(m) - \bar r_i(m) \right)\left( r^a_j(m) - \bar r_j(m) \right)
$$

then

$$
d(m) = \frac{(\mathrm{Tr}\, S(m))^2}{\mathrm{Tr}\, S(m)^2}
$$

This measures **noise dimensionality within a single attractor/state**, not the global attractor dim. **Source:** Recanatesi & Mazzucato 2022, Eq. 5; STAR Methods.

For our chaotic-RNN project this requires segmenting the trajectory into "states" — could be HMM, k-means in PC space, or threshold-based.

#### (M8) PCA-variance-threshold dimensionality

Number of PCs needed to explain $X\%$ (e.g., 80%, 90%) of the total variance.

**Source:** widely used; explicitly compared against SVCA in Manley et al. 2024 (Fig S2G).

**Important warning from Manley:** this measure is BOUNDED — saturates with $N$ because the variance threshold is arbitrary. It misses the real high-dim signal. Manley shows PCA-90% saturates while SVCA grows unboundedly with $N$. Use this for comparison but **don't take it as the truth**.

#### (M9) Effective rank / participation-ratio variants

A family including:
- **Effective rank**: $\exp(H)$ where $H = -\sum_i p_i \ln p_i$, $p_i = \tilde\lambda_i / \sum_j \tilde\lambda_j$ (entropy of normalized spectrum)
- **Trace ratio**: $\mathrm{Tr}\, S / \lambda_{\max}(S)$

Not directly used in the 5 papers but standard companions to PR. Worth computing in parallel as a cross-check.

---

### 2.3 Cross-validated reliability-based

The **most rigorous** linear approach. Distinguishes signal dimensions from noise dimensions.

#### (M10) Shared Variance Component Analysis (SVCA)

The Manley/Stringer method. Procedure:

1. **Split neurons** into two sets $A$ and $B$ (Manley uses a checkerboard spatial split; in a model we can split randomly).
2. **Split time** into training and testing chunks.
3. On training timepoints, compute the cross-covariance $C_{AB}^{\text{train}} = X_A^{\text{train}} {X_B^{\text{train}}}^T / (T-1)$.
4. SVD: $C_{AB}^{\text{train}} = \sum_k s_k \hat u_k \hat v_k^T$.
5. **Reliable variance** of the $k$-th SVC:
$$
R_k = \mathrm{Cov}\left[\hat u_k^T X_A^{\text{test}}, \, \hat v_k^T X_B^{\text{test}} \right]
$$
6. Normalize by mean total variance of the two sets to get fraction of reliable variance.
7. **Reliable dimensionality** = number of SVCs with $R_k$ exceeding (say) $4\sigma$ above shuffled-time baseline.

**Source:** Manley et al. 2024 (replicated from Stringer et al. 2019).

**Key result:** in mouse cortex, reliable dim $\propto N^{0.67}$, unbounded up to $N \sim 10^6$.

**Why this matters for us:** SVCA gives a principled way to ask "how many dimensions are *actually* signal" — separating true low-D structure from noise-induced variance. For our chaotic RNN, "noise" = numerical-precision fluctuations and external inputs; "signal" = the deterministic chaotic attractor structure.

#### (M11) Cross-validated PCA (cvPCA)

Mentioned in Manley's context (Stringer et al. 2019a). Holds out timepoints to evaluate explained variance on test data. Similar logic to SVCA but uses a single neural subset. Less commonly used now that SVCA exists.

---

### 2.4 Nonlinear / topological / intrinsic-dimension

For **manifolds with curvature** — where PR overestimates.

#### (M12) UMAP / Isomap / t-SNE

Nonlinear embedding to visualize low-D manifold structure. **Not a number** unless followed by a dim estimate, but indispensable for seeing whether the attractor is ring-like, torus-like, branched, etc.

**Source:** Palgi et al. 2025, Fig 2K — uses UMAP on $n=7$ HD cells (200 ms bins) to reveal the ring manifold. Also cited extensively in Chaudhuri et al. 2019 (HD attractor), Rubin et al. 2019.

**Note for us:** UMAP is sensitive to hyperparameters (`n_neighbors`, `min_dist`). Use sparingly and never as the sole evidence for low-D structure.

#### (M13) Two-NN intrinsic dimension (Facco et al. 2017)

For each point, look at the ratio of distances to its two nearest neighbors: $\mu_i = r_2 / r_1$. The distribution of $\mu_i$ follows a Pareto with shape $d$ = intrinsic dim. Fit by linear regression on $\log\mu$ vs empirical CDF.

Not used in any of the 5 papers but well-suited to chaotic-RNN trajectories. Cheap, robust, scale-free.

#### (M14) Correlation dimension (Grassberger–Procaccia, $D_2$)

$$
D_2 = \lim_{\epsilon \to 0} \frac{\log C(\epsilon)}{\log \epsilon}, \quad C(\epsilon) = \frac{1}{T^2}\sum_{i \neq j} \Theta(\epsilon - \|x_i - x_j\|)
$$

Classic from nonlinear dynamics, measures the fractal dim of an attractor by counting point-pairs within distance $\epsilon$. **Not used in any of the 5 papers**, but a natural complement to $D_{KY}$ — and the Pesin identity ($D_2 \leq D_{KY}$ generically) gives a consistency check.

#### (M15) Box-counting / Hausdorff dimension

$D_0 = \lim_{\epsilon \to 0} \log N(\epsilon) / \log(1/\epsilon)$. Even more classical; rarely tractable above $N \sim 10$ ambient dimensions. **Skip** for our system but worth knowing the relationship $D_0 \geq D_1 \geq D_2$ (info, correlation).

#### (M16) Persistent homology

Topological summary of point clouds via Betti numbers (number of holes of each dimension). For a ring: $\beta_0 = 1, \beta_1 = 1$. For a 2-torus: $\beta_0 = 1, \beta_1 = 2, \beta_2 = 1$. **Source:** cited in Palgi et al. via Chaudhuri et al. 2019 and Rubin et al. 2019.

Useful as a sanity-check: if our heavy-tailed RNN collapses to a low-D shape near $g^*$, persistent homology will tell us *what shape*.

---

### 2.5 Parameter-space dimensionality (sloppy modes)

A different notion of dim — about the **landscape**, not the trajectory.

#### (M17) Hessian eigenvalue spectrum of a performance/cost function

$$
H_{ij} = -\frac{\partial^2 \mathcal{F}(\theta)}{\partial \theta_i \partial \theta_j}\bigg|_{\theta = \theta^*}
$$

Eigenvectors = independent directions in parameter space; small eigenvalues = "sloppy" directions where parameters can vary without affecting performance.

**Source:** Bauer/Bialek et al. 2025 (Eq. 2). Their Fig 4B/C shows that for a linear RNN with $J_{ij} \sim \mathcal{N}(0, g^2/N)$, the Hessian spectrum **becomes uniform across $\sim 10$ orders of magnitude as $g \to 1$**.

**Why this matters:** their result is in *parameter* space; ours is in *activity* space. But the two are linked — at $g^*$ both show "many slow / marginal modes." This is the conceptual bridge I flagged.

#### (M18) Sloppy-spectrum exponential decay

Empirical fit to $\lambda_\mu = \lambda_{\max} \exp(-\alpha \mu)$. The decay rate $\alpha$ quantifies how sloppy the system is.

**Source:** Bauer/Bialek et al. 2025, Eq. 29.

---

### 2.6 Subspace-comparison metrics (not dim per se, but related)

#### (M19) Canonical Correlation Analysis (CCA) alignment

Quantifies how aligned two subspaces are. For two states $m_1, m_2$:

1. Take top-$K$ PCs of $S(m_1)$ and $S(m_2)$.
2. Compute canonical correlations between the two PC bases.
3. Average correlation = alignment $A(m_1, m_2)$.

**Source:** Recanatesi & Mazzucato 2022, Fig 6B-C.

**Useful for us:** if we segment our chaotic trajectory into "states" (e.g., by HMM), we can ask whether consecutive states have aligned noise subspaces. This is the kind of structure that would suggest organized rather than fully random chaos.

#### (M20) Cluster separation (within vs between)

For HMM-segmented trajectories: compute mean distance between points in the same state vs in different states.

**Source:** Recanatesi & Mazzucato 2022, Fig 3A inset.

Crude but useful as a sanity check that states are real.

---

### Compact summary table

| ID | Name | Formula sketch | Type | Cost | Source | Importance (1–5) |
|---|---|---|---|---|---|---|
| M1 | MLE | $\lim_T \frac{1}{T}\sum \ln \|J\cdot v\|$ | dynamical | low | Xie | X |
| M2 | Lyap. spectrum | top-$k$ via QR | dynamical | $O(Nk^2 T)$ | Xie | 5 (pre-step) |
| M3 | $D_{KY}$ | $k + \sum\lambda_i / \lambda_{k+1}$ | dynamical | $O(N^3 T)$ | Xie | 5 |
| M4 | Slow-mode density | not-quantitive | dynamical | from M2 | Xie | 5 |
| M5 | PR | $(\sum\lambda)^2 / \sum\lambda^2$ | linear | $O(N^3)$ | Xie, Rec/Mazz | 4 |
| M6 | $\text{PR}/N$ | normalized PR | linear | from M5 | Rec/Mazz | 5 |
| M7 | State-cond. PR | PR on $S(m)$ | linear | needs HMM | Rec/Mazz | 1 |
| M8 | PCA-90% | $\min k: \sum_1^k \lambda / \sum\lambda \geq 0.9$ | linear | $O(N^3)$ | (Manley as counter-example) | 2 |
| M9 | Effective rank | $\exp(H_{\text{spectrum}})$ | linear | $O(N^3)$ | standard | 3 (PR comparison) |
| M10 | SVCA | reliable cross-cov SVCs | cross-validated | $O(N^2 T)$ | Manley | 4 |
| M11 | cvPCA | held-out variance | cross-validated | $O(N^3)$ | Stringer/Manley | 2 (with M10) |
| M12 | UMAP/Isomap | embedding | nonlinear | $O(T \log T)$ | Palgi | 1 |
| M13 | Two-NN | NN ratio fit | nonlinear | $O(T^2)$ or $O(T\log T)$ with kd-tree | not in papers | 3 |
| M14 | Correlation dim ($D_2$) | $\log C(\epsilon)/\log\epsilon$ | nonlinear | $O(T^2)$ | not in papers | |
| M15 | Box-counting ($D_0$) | $\log N(\epsilon)/\log(1/\epsilon)$ | nonlinear | infeasible for $N > 10$ | not in papers | 1 |
| M16 | Persistent homology | Betti numbers | topological | expensive | Palgi (cited) | 2 (shape only) |
| M17 | Hessian spectrum | $-\partial^2 \mathcal{F}/\partial\theta_i\partial\theta_j$ | parameter | $O(K^2)$ | Bauer/Bialek | 1 |
| M18 | Sloppy decay $\alpha$ | fit $\lambda_\mu = \lambda_{\max}e^{-\alpha\mu}$ | parameter | from M17 | Bauer/Bialek | 1 |
| M19 | CCA alignment | canonical corr. of PC bases | subspace | $O(N^3)$ | Rec/Mazz | 2 (maybe later)|
| M20 | Within/between dist | inter- vs intra-cluster | clustering | $O(T^2)$ | Rec/Mazz | 1 (sainity check) |

---

## 3. Results bearing on the N-vs-dimensionality question

### 3.1 The Xie scaling: $D_{KY}$ across $g$ at fixed $N$

From Xie Fig 3B and Appendix I (Fig 13):

| $\alpha$ | $N$ | Peak $D_{KY}$ | $D_{KY}/N$ at peak | Where the peak lives |
|---|---|---|---|---|
| 2.0 | 1000 | ~250 | 0.25 | $g \approx 2{-}3$ (deep chaos) |
| 2.0 | 3000 | ~800 | 0.27 | $g \approx 2{-}3$ |
| 1.5 | 1000 | ~150 | 0.15 | $g \approx 2{-}3$ |
| 1.5 | 3000 | ~200 | 0.07 | $g \approx 2{-}3$ |
| 1.0 | 1000 | ~25 | 0.025 | broader, flatter peak |
| 1.0 | 3000 | ~30 | 0.01 | broader, flatter peak |

So for Gaussian RNNs, $D_{KY}$ scales roughly **linearly with N** in the chaotic regime ($D_{KY}/N$ ≈ constant ≈ 0.25). For $\alpha = 1$, the scaling is much weaker — heavy tails *strongly* suppress attractor dim, more so at larger $N$.

**At $g^*$ specifically (where MLE just crosses zero):**

Xie report Lyapunov-spectrum histograms at $\langle g^* \rangle$ (Fig 3A). The Gaussian case shows a dense band of $\lambda_i \approx 0$ (many marginal modes). Heavy-tailed cases show fewer near-zero exponents. This means: **right at $g^*$, the slow manifold of a Gaussian RNN is "wide," while that of a heavy-tailed RNN is "narrow."**

If the user's hypothesis is correct (stronger N-dim correlation at $g^*$), the most likely *form* of that correlation is: the slow-manifold dimension (count of $\lambda_i \approx 0$) grows with $N$ more steeply at $g^*$ than away from it, with the slope depending on $\alpha$.

### 3.2 The Manley scaling: $D \propto N^{0.67}$ in cortex

In mouse cortex during spontaneous behavior, SVCA reliable dimensionality scales as:

$$
D_{\text{reliable}}(N) \propto N^{\beta}, \quad \beta = 0.67 \pm 0.04 \text{ (random sampling)}, \quad 0.71 \pm 0.06 \text{ (expanding FOV)}
$$

Sublinear (so $D/N \to 0$ as $N \to \infty$) but unbounded. Manley do this for $N$ from $\sim 100$ to $\sim 10^6$ neurons — a range that completely brackets our planned $N = 10, 100, 1000, 10000$ sweep.

**Crucial contrast with Xie:**
- Xie's heavy-tailed RNN: $D_{KY}/N \to 0$ rapidly (super-fast collapse).
- Manley's cortex: $D/N \to 0$ slowly (power-law, $D \sim N^{0.67}$).
- Xie's Gaussian RNN: $D_{KY}/N \approx 0.25$, essentially constant (i.e. $D \sim N^{1.0}$).

So cortex sits *between* Gaussian-RNN linear scaling and heavy-tailed-RNN sublinear scaling. **One concrete prediction for our project:** when we measure $D(N)$ across $\alpha$, we should find a value of $\alpha$ that reproduces Manley's $\beta \approx 0.67$. That value of $\alpha$ would be the empirically-best heavy-tail index matching cortex.

### 3.3 Bauer/Bialek: sloppiness peaks at $g \to 1$ in linear RNNs

Bauer/Bialek's linear-RNN example (their Box 4, Fig 4B/C):

- Synaptic weights $J_{ij} \sim \mathcal{N}(0, g^2/N)$.
- Hessian eigenvalues of a filter-matching cost.
- **Result:** as $g \to 1$, the spectrum becomes "almost perfectly uniform" across more than 10 orders of magnitude.

In their language: at the edge of stability (= $g=1$ for the linear case = our $g^*$ for the nonlinear case), parameter sensitivity becomes maximally heterogeneous — many soft modes coexist with a few stiff ones.

**Why this is suggestive for our project:** if the parameter-space landscape becomes sloppiest at $g^*$, it's plausible (though not proven) that the activity-space attractor also has its richest structure there. Bauer/Bialek don't measure attractor dim, so this is just a hint — but it's the closest formal precedent for "something special happens to dimensionality structure at $g^*$."

### 3.4 The Recanatesi/Mazzucato pattern: low-D noise correlations between attractors

In their 2-area model (N=10,000 M2 neurons + smaller subcortical area), pattern-conditioned PR is $\ll N$ (Fig 6A) and noise-correlation directions are aligned between consecutive attractors (Fig 6B-C). This is in a *deliberately* metastable regime, not at edge of chaos.

**For us:** their pipeline (HMM-segment → per-state PR → CCA alignment between states) is directly portable. We could ask: does the chaotic trajectory of a heavy-tailed RNN have HMM-discoverable states, and if so, are their noise subspaces aligned?

### 3.5 Palgi: $N$-independent dim when architecture dictates geometry

Palgi shows that no matter how many HD cells you record, the intrinsic manifold is a 1D ring. The dim is set by the **continuous-attractor architecture**, not by $N$.

**For us:** this is the null case — if our heavy-tailed RNNs in some regime act like continuous attractors, we'd expect $D$ saturated at some small value independent of $N$. This would *invalidate* the hypothesis of stronger N-dim correlation at $g^*$ — but only in that regime. Worth checking explicitly.

### 3.6 Synthesis — what's known about the user's hypothesis

| Claim | Status in the literature |
|---|---|
| $D(N)$ scales with $N$ in chaotic RNNs | Quantitatively known for Gaussian (Xie); roughly $D \sim N$ |
| $D(N)$ scales differently in heavy-tailed RNNs | Known qualitatively (Xie, Fig 3); not as a power law |
| $D(N)$ scaling is *stronger* at $g^*$ specifically | **Not directly tested in any of the 5 papers** |
| Empirical cortex scales as $D \propto N^{0.67}$ | Manley, robust |
| Parameter-space sloppiness peaks near $g \to 1$ | Bauer/Bialek (linear case only) |

The user's hypothesis is therefore **a genuinely novel prediction**, not just a replication. The closest precedent (Bauer/Bialek) is in parameter space, not activity space. This is good news for novelty; it also means we should hedge — the hypothesis might fail.

---

## 4. The edge-of-chaos / avalanche-criticality bridge

(From earlier discussion, captured here for the record.)

Two notions of criticality:

1. **Edge of chaos** (Sompolinsky, Sussillo, Schoenholz, Xie et al.): $\lambda_{\max} \approx 0$.
2. **Self-organized / avalanche criticality** (Beggs–Plenz, Muñoz, Shriki): scale-free spike avalanches; branching ratio $\sigma \approx 1$.

In **heavy-tailed RNNs** these collapse into the same regime. Kuśmierz et al. 2020 (the predecessor paper that Xie et al. build on) showed: Cauchy ($\alpha = 1$) RNNs with binary activations generate **scale-free avalanches** at the same gain values where they sit at edge of chaos. So in our setup, MLE-based $g^*$ and avalanche-distribution-based criticality are operationally the same point.

**Implication for our project:** we can anchor our experiments on $g^*$ via MLE (cheaper, more robust) but optionally cross-check with avalanche statistics — that gives a direct link to the Shriki-lab framework if the PI asks for it.

---

## 5. Measurement plan

Concrete pipeline. Assumes existing modular RNN simulator in Julia (you specified this).

### 5.1 Variables to sweep

| Variable | Values | Notes |
|---|---|---|
| $N$ | 10, 100, 1000, 10000 | Per the user's plan |
| $\alpha$ | 2.0, 1.5, 1.0 | Matches Xie; possibly 1.75 for finer resolution |
| $g/g^*(N,\alpha)$ | 0.5, 0.9, 1.0, 1.1, 1.5, 3.0 | Ratios relative to critical gain — *not absolute g* |
| seeds | $\geq$ 20 per (N, α, g) | Heavy tails → high variance; Xie used 10 |

### 5.2 Pipeline steps

**Step 1 — Find $g^*(N, \alpha)$ for each $(N, \alpha)$.**

Use Xie's annealed prediction (Eq. 7) as initial guess:
$$
g^* \approx \exp\left( -\left\langle \frac{1}{\alpha} \ln\left( \frac{1}{N}\sum_j |z_j|^\alpha \right) \right\rangle \right), \quad z_j \sim L_\alpha(1)
$$

Then refine in simulation: for a coarse grid of $g$ values, compute MLE; find the zero-crossing. Use binary search to nail it to 3 significant figures. **Save $g^*(N,\alpha)$ table.**

Quenched (single-realization) $g^*$ has substantial variance (Xie Appendix J: $\text{CV}(g^*) \approx 0.3{-}0.5$). For each $(N,\alpha)$ we therefore need to either (a) average $g^*$ across seeds, or (b) compute $g^*$ per seed and use ratios $g/g^*_{\text{seed}}$ — option (b) is cleaner.

**Step 2 — At each $(N, \alpha, g/g^*)$, run the RNN to steady state and record the trajectory.**

Settings (per Xie, validated in their Appendices G–I):
- Warmup: 3000 steps minimum
- Recording: $T \geq \max(100, N+50)$ for PR; $T \geq 100$ for Lyapunov accumulation
- Initial condition: small random perturbation around zero

**Step 3 — Compute dimensionality measures.**

Priority tier (compute for every run):
- **M1** MLE
- **M3** $D_{KY}$ (requires full or near-full Lyapunov spectrum)
- **M5** PR
- **M6** PR/N (normalized)

Secondary tier (compute for a subset, e.g., 5 seeds per condition):
- **M10** SVCA reliable dim (split neurons in half, split timepoints in half)
- **M14** Correlation dim $D_2$
- **M13** Two-NN intrinsic dim

Diagnostic / sanity (compute once per $(N, \alpha)$ to characterize the attractor shape):
- **M12** UMAP projection (visual)
- **M19** CCA alignment between segmented states (if segmentation is meaningful)

**Step 4 — Aggregate and fit scaling laws.**

For each metric $D \in \{D_{KY}, \text{PR}, \text{SVCA-dim}, D_2\}$:

(a) **Cross-N fit at fixed $g/g^*$:**
$$
\log D = \beta(g/g^*, \alpha) \log N + c
$$

Get the scaling exponent $\beta$ as a function of $g/g^*$ and $\alpha$.

(b) **Test the hypothesis:** is $\beta(g/g^* = 1, \alpha) > \beta(g/g^* \neq 1, \alpha)$? Equivalently, is the regression $R^2$ maximized at $g/g^* = 1$?

Plot $\beta(g/g^*)$ as a curve for each $\alpha$. The hypothesis predicts a peak at $g/g^* = 1$.

(c) **Compare to Manley:** does any $\alpha$ value yield $\beta \approx 0.67$ for SVCA-reliable-dim at $g/g^* = 1$?

**Step 5 — Statistical reporting.**

Per Xie: report mean ± SD across seeds; show individual realizations in supplements; CI via bootstrap.

For the hypothesis test specifically: compute $\beta(g/g^*)$ for each seed-grid, then test "$\beta$ at $g^*$ > $\beta$ elsewhere" with a paired/blocked test.

### 5.3 Computational notes

| Item | Note |
|---|---|
| Lévy sampling | Use `Distributions.jl` (`AlphaStable`) or implement Chambers-Mallows-Stuck (CMS) algorithm. Symmetric case: $X = (\sin\alpha U) / (\cos U)^{1/\alpha} \cdot (\cos((1-\alpha)U) / W)^{(1-\alpha)/\alpha}$, $U \sim \mathrm{Unif}(-\pi/2,\pi/2)$, $W \sim \mathrm{Exp}(1)$ |
| Lyapunov computation | `DynamicalSystems.jl` has `lyapunovspectrum` |
| QR at scale | At $N=10000$ the per-step QR is the bottleneck. Consider top-$k$ spectrum with $k \approx 200$ rather than full |
| Tangent-space integration | `DynamicalSystems.jl` supports this natively |
| SVCA | No off-the-shelf Julia implementation that I know of — but it's just SVD of cross-covariance plus held-out evaluation. ~50 lines |
| Persistence diagrams | `Ripserer.jl` if we want persistent homology |
| UMAP | `UMAP.jl` |
| Storage | At $N=10000$, $T=10000$, trajectory is $\sim 800$ MB per seed (Float64). Save only the post-warmup tail; use Float32 if precision allows |

### 5.4 Estimated cost (rough)

For one $(N, \alpha, g)$ run:

| $N$ | Time per seed | Memory |
|---|---|---|
| 10 | <1 s | trivial |
| 100 | a few seconds | <1 MB |
| 1000 | ~minutes | ~100 MB |
| 10000 | ~hours | ~1 GB |

The bottleneck is the QR step for Lyapunov spectrum at $N=10000$. If we use top-$k=200$ rather than top-$N$, this drops by $\sim N/k = 50\times$.

Total for full sweep with 20 seeds: a few days of CPU on a moderate workstation. Parallelize across seeds.

---

## 6. Open questions / predictions / risks

### Predictions if the hypothesis holds

1. **$\beta(g/g^* = 1) > \beta(g/g^* \neq 1)$** for $D_{KY}$ and PR — peak in the scaling exponent at criticality.
2. **Heavy-tailed networks show this peak more sharply** than Gaussian, because their slow manifold is more compressed off-critical (Xie Fig 3A).
3. **The peak is broadest at intermediate $\alpha$** — somewhere between the rapid Gaussian transition and the singular Cauchy case.

### Predictions if it fails

1. $\beta$ might be roughly constant across $g/g^*$ for $\alpha = 2$ (the Gaussian baseline) — that would mean the "stronger N-dim correlation at $g^*$" is a heavy-tailed-only phenomenon.
2. $\beta$ might be *higher* deep in chaos, because that's where the attractor truly fills phase space — meaning the hypothesis would just be wrong as stated.

### Risks and confounds

| Risk | Mitigation |
|---|---|
| $g^*$ in single realizations has high variance (Xie Appendix J), so $g/g^* = 1$ is fuzzy | Use per-seed $g^*$ and ratios, not absolute $g$ |
| At $N=10$ everything is dominated by noise — may not show any of the predicted structure | Treat $N=10$ as a "should we even see anything" sanity check, not a data point in the fit |
| PR overestimates dim for nonlinear attractors → if we only use PR we may miss real geometry (Xie explicitly warn about this in §3.4) | Always report PR alongside $D_{KY}$ or $D_2$ |
| Heavy-tailed sampling at small $N$ may produce networks whose spectral radius is dominated by 1-2 outlier weights (Xie Appendix K, "mega-synapses") → may look like a few isolated attractors rather than continuous chaos | Report per-seed results; flag outlier-dominated samples |
| If $g$ is far enough above $g^*$ for $\alpha < 1$ networks, they're not actually chaotic at all (Xie Appendix D); so $g/g^* > 1$ doesn't mean "more chaotic" universally | Stay focused on $\alpha \in \{1, 1.5, 2\}$ where the picture is monotonic |
| Computational cost of full Lyapunov spectrum at $N = 10000$ | Use truncated top-$k$ spectrum; Kaplan–Yorke can still be approximated if the cutoff $k$ is past where $\sum\lambda$ flips sign |

### Open questions for clarification with the PI

- **Avalanche statistics:** should we measure them in parallel as a Shriki-lab-style cross-check?
- **Stimulus-driven case:** Xie report results both for autonomous and noise-driven networks (Appendix E). Do we want both, or only autonomous?
- **Mixed populations:** Xie's last paragraph (§5) suggests extending to mixed $\alpha$ across neurons / subpopulations — interesting future direction but probably out of scope for the first paper.

---

## 7. References (compact list)

- **Xie, Mihalas, Kuśmierz 2025** — NeurIPS 2025. Code: github.com/AllenInstitute/HeavyRNN_public
- **Manley, Demas, Kim, Martínez Traub, Vaziri 2024** — bioRxiv 2024.01.15.575721
- **Recanatesi, Pereira-Obilinovic, Murakami, Mainen, Mazzucato 2022** — Neuron 110:139-153. Code: github.com/ulisespereira/sequences-attractors-M2
- **Bauer, Bialek, Goddard, Holmes, Krishnamurthy, Palmer, Pang, Schwab, Susman 2025** — arXiv:2505.23398
- **Palgi et al. 2025** — Science 390:eadw6202. Data: Zenodo 15646845

**Background / classical references cited within these papers and used here:**
- Kaplan & Yorke dimension: Frederickson et al. 1983; Farmer et al. 1983; Ott 2002.
- Participation ratio: Kramer & MacKinnon 1993; Gao et al. 2017.
- Edge of chaos in RNNs: Sompolinsky, Crisanti, Sommers 1988; Bertschinger & Natschläger 2004.
- Heavy-tailed RNNs (predecessor): Kuśmierz, Ogawa, Toyoizumi 2020, PRL 125:028101.
- Two-NN intrinsic dim: Facco, d'Errico, Rodriguez, Laio 2017, Sci. Rep. 7:12140.
- Cross-validated PCA / SVCA antecedent: Stringer et al. 2019, Nature 571:361.
- Avalanche criticality: Beggs & Plenz 2003; Muñoz 2018.

---

*End of literature review. Next steps depend on PI feedback on §6.*
