# Topological complexity for SαS couplings

Can Wainrib & Touboul, *Topological and Dynamical Complexity of Random Neural Networks*,
PRL 110, 118101 (2013) (`notes/topological_comx.pdf`) be redone for α-stable weights?

**Verdict.** Yes for the counting machinery, no for their headline formula. One step of their
derivation survives intact and is the only one you actually need (§2.iv). Two steps are genuine
casualties and one of them — the first-moment method, which is *the whole paper* — is provably
unavailable at α ≤ 1 (§2.v). What you get in exchange is a complexity curve that is computable
from spectra you already store, and that turns out to be a better-behaved critical gain than
either `1/ρ(W0)` or Xie Eq. 7 (§5).

Everything numerical below was measured, not asserted; scripts are listed in §7.

---

## 1. The post-activation / continuous-time difference does not matter

W&T count equilibria of `ẋ = −x + J·S(x)`. You run `x_{t+1} = φ(W x_t)`. These are the same
counting problem, not an analogue of it.

Put `h = W x`. If `x = φ(Wx)` then `h = Wφ(h)`; conversely if `h = Wφ(h)` then `x := φ(h)`
satisfies `Wx = Wφ(h) = h`, so `φ(Wx) = φ(h) = x`. The map `x ↦ Wx` is a bijection whenever `W`
is invertible (a.s. here), so the two solution sets are in bijection **realization by
realization**, and `h = Wφ(h)` is exactly the equilibrium condition of the ODE in
pre-activation coordinates.

The Jacobians agree too. At a fixed point of the map, `∇ = D·W` with `D = diag φ'(Wx*)`; for the
ODE, `∇ = −I + W·D`. Since `W` is invertible, `W(DW)W⁻¹ = WD`, so `DW` and `WD` are similar and

    |det(DW − I)| = |det(WD − I)|

identically. The Kac–Rice integrands are therefore *equal*, and `E[A_N]` is literally the same
number for both models. Nothing is lost in translation.

Two things do change, and they are the only things:

- **Stability classification.** The map is stable when `spec(DW) ⊂ unit disk`; the ODE when
  `Re spec(WD) < 1`. Same points, different sorting into sinks/saddles. W&T's "most are saddles"
  needs re-deriving for the disk; their count does not.
- **The map has period-2 orbits** the ODE cannot have. Counting those is its own Kac–Rice problem
  on `φ(Wφ(W·))` and is a natural extension, not a complication of this one.

Note this also means your `make_leaky_pre_activation` and `make_discrete_post_activation`
bundles share one topological-complexity theory.

---

## 2. W&T step by step under SαS

Convention throughout matches `src/weights.jl`: `W_ij = g·ξ_ij / N^{1/α}` with `ξ` i.i.d. SαS of
unit scale (c.f. `exp(−|t|^α)`), so α=2 is `N(0, 2g²/N)` and `ρ → g√2`.

| # | Step in W&T | Under SαS | Verdict |
|---|---|---|---|
| i | Kac–Rice applies to the zero set | applies, and is *more* explicit | **survives** |
| ii | `σ<1` ⇒ global contraction ⇒ unique equilibrium | `‖W‖ → ∞` at any fixed `g` | **breaks** |
| iii | near criticality all equilibria lie in a shrinking ball | confinement is polynomial, not Gaussian | **breaks** |
| iv | circular law ⇒ `c(σ) = ∫log|z−1| dμ` | rotational invariance is all that is used | **survives** |
| v | `(1/N) log E|det| = E (1/N) log|det|` | annealed ≠ quenched; `E|det| = ∞` for α≤1 | **breaks** |

### (i) Kac–Rice survives, and the stable case is as explicit as the Gaussian one

Kac–Rice does not require a Gaussian field — it requires `C¹` paths and a continuous density for
`F(h)` (Azaïs & Wschebor Thm 6.2). SαS densities are smooth and bounded, so the formula holds.

Better: the stability property makes the field's law *closed-form*. With `G_i(h) = Σ_j W_ij φ(h_j) − h_i`,
the rows of `W` are independent, and `Σ_j c_j ξ_j ~ (Σ_j |c_j|^α)^{1/α} · ξ`. Hence each `G_i(h)` is
SαS with the same scale

    s(h) = g · q_α(h)^{1/α},        q_α(h) = (1/N) Σ_j |φ(h_j)|^α

(the Gaussian case is the α=2 instance, `s² = g²·(1/N)Σφ(h_j)²`). So

    E[A_N] = ∫ E[ |det(W D(h) − I)| | G(h)=0 ] · s(h)^{−N} Π_i f_α(h_i/s(h)) dh,
    D(h) = diag φ'(h),   f_α = standard SαS density.

The conditioning on `G(h)=0` constrains one linear functional per row. Since `(1/N)log|det|` is a
linear spectral statistic, a rank-one constraint shifts it by `O(1/N)` — so at exponential order
the conditioning can be dropped. That is the clean way to justify W&T's own hand-wave, and it
exports to heavy tails unchanged.

### (ii)–(iii) The confinement argument is the real structural loss

W&T's proof that "below threshold there is exactly one equilibrium" and that "near criticality all
equilibria lie in a ball of radius δ(ε)→0" both rest on `‖J·diag S'‖` being bounded by the circular-law
radius. For α<2, `‖W‖_op ≳ g·N^{1/α}` (the largest of `N²` entries is `~N^{2/α}` before the `N^{−1/α}`
normalization), so there is no contraction regime at fixed `g` and no shrinking ball.

Mechanistically the reason is visible in the Kac–Rice density. In the Gaussian case the factor
`Π f₂(h_i/s) = exp(−N|h|²/4s²)·…` confines equilibria to a thin shell. For α<2, `f_α(u) ~ αC_α|u|^{−(1+α)}`,
so the confinement is only polynomial per coordinate: equilibria spread out over the saturated
region of `tanh` instead of hugging the origin.

**Consequence:** you cannot set `D(h) ≈ I` and reduce to the spectrum of `W` itself. This is the
single largest open technical item (§6.1). Everything numerical in §4–5 is the `D ≈ I` version,
which is defensible *at onset* (where §3a shows the equilibrium scale is exponentially small) and
degrades as `g` grows.

### (iv) What survives is the only formula you need

W&T use the circular law exactly once, to evaluate `(1/N)Σ log|λ−1|`. The only property they use
is **rotational invariance** of the limiting spectral measure, via Newton's theorem
(`∮ log|a − b e^{iθ}| dθ/2π = log max(a,b)`). Bordenave–Caputo–Chafaï (*Spectrum of non-Hermitian
heavy tailed random matrices*, CMP 307 (2011) 513–560) prove that the ESD of `N^{−1/α}ξ` converges
to a rotationally invariant `μ_α`. So the identity survives verbatim:

    Σ_α(g) := lim (1/N) log|det(I − g W₁)|
            = ∫ log|1 − g z| dμ_α(z)
            = ∫ log⁺(g|z|) dμ_α(z)
            = E_μ[ log⁺(g|λ|) ]                               (★)

`W₁` = unit-gain matrix. **This is the generalization you asked for.** It is distribution-free
given rotational invariance, so it covers α-stable, and it also covers your log-normal family.

Two checks, both passed (§4A, §4B):
- α=2: (★) gives `log σ + ½(σ⁻²−1)` at `σ=√2` = **0.09657**; measured **0.0968**.
- α=1, 1.5, 1.8: the two middle expressions in (★) agree to 3 decimals at every gain tested.
  That is a direct numerical confirmation that `μ_α` is rotationally invariant.

Note (★) needs **no** eigenvalue density — just the eigenvalues. One `eigvals` call per network
gives the entire `Σ(g)` curve for free, and you already compute and store exactly that in
`studies/weight_families/src/eigenvalues.jl`.

### (v) The first-moment method is unavailable at α ≤ 1 — a proof

W&T compute `E[A_N]`, and bridge `(1/N)log E|det| → E[(1/N)log|det|]` by arguing the finite-size
error `R(n)` vanishes (their Eq. 3). For heavy tails that bridge is not just loose, it is gone:

> **Lemma.** For α ≤ 1, `E|det(I − W)| = ∞`.
>
> *Proof.* Condition on rows 2…N. Expanding along row 1, `det(I−W) = a + Σ_j b_j W_{1j}` with `a, b_j`
> (cofactors) independent of row 1 and `b_j ≠ 0` a.s. A fixed linear combination of i.i.d. SαS is
> SαS, and an SαS variable has infinite absolute mean iff α ≤ 1. So the conditional expectation is
> infinite, hence so is the unconditional one. ∎

The same argument applied to the Kac–Rice integrand (the conditioning removes one of `N` directions
per row, leaving `N−1` free) gives `E[A_N] = ∞` for α ≤ 1. For 1 < α < 2 the mean is finite but
heavy-tailed, so it is dominated by rare realizations and is not the typical count.

**So the object to compute is the quenched complexity** `Σ = lim (1/N) E log A_N`, not W&T's
`(1/N) log E[A_N]`. This is a feature, not a defeat: `log|det|` is a self-averaging linear spectral
statistic, which is precisely why (★) is the right vehicle. It is also the same annealed-vs-quenched
distinction you already flagged for Xie's `g*` (research_status, 2026-11-30) — the two issues are
the same issue.

---

## 3. What replaces `C(σ) ≈ (σ−1)²`

### 3a. The mean-field self-consistency is exactly solvable, and it reproduces Xie Eq. 7

At an equilibrium, `h_i` are i.i.d. SαS of scale `s`, with `s^α = g^α · (1/N) Σ_j |φ(h_j)|^α`.
Writing `h_j = s Z_j`, `Z_j ~ SαS(1)`:

    s^α = g^α · (1/N) Σ_j |tanh(s Z_j)|^α.                   (†)

`s=0` always solves it. Linearizing (`tanh(sZ) ≈ sZ`) the nontrivial branch is born at

    g_mf = [ (1/N) Σ_j |Z_j|^α ]^{−1/α}

which is **exactly Xie et al. Eq. 7 per realization** (their `exp(−⟨Ξ_{N,α}⟩)` is its geometric-mean
version — `predict_critical_gain` in `src/weights.jl`). So their annealed scalar-Kesten threshold
has a second, static reading: it is the gain at which the α-stable *equilibrium* mean-field
bifurcates off zero. Same number, different mechanism, and the static one is the one W&T need.

Now the asymptotics, which give the prefactor Xie leave open. `|Z|^α` has tail index 1
(`P(|Z|^α > t) ~ C_α/t`), hence **infinite mean**, hence the sum of `N` of them grows like `N ln N`:

    (1/N) Σ_j |Z_j|^α  ≈  C_α (ln N + c_α),

    **g*(N, α) ≈ [ C_α (ln N + c_α) ]^{−1/α},
      C_α = (1−α) / (Γ(2−α) cos(πα/2)),   C_1 = 2/π.**        (‡)

This is the closed form behind Xie's `g* ∝ (ln N)^{−1/α}`, with the constant supplied. Measured
against the 100k-sample Monte Carlo (§4D): ratio → 1 slowly from below, consistent with
`c_α ≈ 2.4–3.3`; i.e. (‡) is asymptotically right and the Monte Carlo is still worth keeping at
your `N`.

**The one-sentence reason W&T has no α<2 analogue:** at α=2 the self-consistency involves
`E[Z²] < ∞` and the threshold is `N`-independent (`g*=1/√2`); for α<2 it involves `E|Z|^α = ∞`,
and the threshold drifts to zero like `(ln N)^{−1/α}`. Their "exactly one equilibrium below
threshold, `e^{N(σ−1)²}` above" is a statement about a fixed threshold. There isn't one.

### 3b. The complexity curve

`Σ_α(g) = E_μ[log⁺(g|λ|)]` is the answer, and it has no closed form, because `μ_α` is only
characterized implicitly (BCC 2011 give it via a fixed point on a Poisson-weighted tree, not as a
density). I looked for a small-`g` power law `Σ ~ K g^α` on the hypothesis that `μ_α` has an
index-α tail. **It does not** — see §4C. The tail of `μ_α` is far steeper than `r^{−α}`
(empirically ~`r^{−2.5…3}` at α=1, ~`r^{−5}` at α=1.5 over the resolvable range). So:

- there is no clean `g^α` law to quote;
- but the measured curve is `N`-stable and cheap, so the honest deliverable is `Σ_α(g)` as a
  measured object with (★) as its theoretical justification.

---

## 4. Measurements

All with `W₁ = ξ/N^{1/α}`, i.e. `src/weights.jl` at `g=1`.

**(A) Rotational invariance (★), `(1/N)Σlog|1−gλ|` vs `(1/N)Σlog⁺(g|λ|)`, N=1500.**
Agree to ≤3e-3 at every α ∈ {1, 1.5, 1.8, 2} and every `g` ∈ [0.02, 2]. At α=2, `g=1`:
0.0979 / 0.0967 vs analytic 0.09657.

**(B) `Σ(g)` is N-stable.** Across N = 375 → 3000 (8×), e.g. α=1: `Σ(1) = 0.269, 0.272, 0.258, 0.274`;
α=1.5: `0.130, 0.154, 0.141, 0.144`. And `Σ_α(1)` rises sharply as α falls: **0.097 (α=2), 0.117
(α=1.8), 0.144 (α=1.5), 0.274 (α=1)** — heavy tails put far more mass outside the unit circle at
equal gain.

**(C) The outlier fraction is bulk, not finite-size.** Fraction of `|λ| > r`, mean over seeds:

| α | r | N=250 | N=500 | N=1000 | N=2000 |
|---|---|---|---|---|---|
| 1.0 | 1.5 | 0.2798 | 0.2791 | 0.2780 | 0.2779 |
| 1.0 | 2.0 | 0.1658 | 0.1530 | 0.1641 | 0.1609 |
| 1.0 | 3.0 | 0.0603 | 0.0425 | 0.0538 | 0.0485 |
| 1.5 | 1.5 | 0.1648 | 0.1524 | 0.1579 | 0.1540 |
| 1.5 | 2.0 | 0.0277 | 0.0265 | 0.0323 | 0.0320 |
| 1.8 | 1.5 | 0.0533 | 0.0556 | 0.0464 | 0.0473 |

Flat in `N` ⇒ a genuine property of `μ_α`, not a few extreme entries. Beyond those radii the counts
fall to O(1) per matrix and the fraction decays — that is the sampling limit, not necessarily the
support edge. **Whether `supp μ_α` is bounded is the open question** (§6.2); it decides whether
`Σ_α(g) > 0` for *all* `g>0` or only above a finite `g_c(α)`.

**(D) `g*` closed form (‡) vs Monte Carlo** (ratio MC/formula):

| α | N=10² | 10³ | 10⁴ | 10⁵ | 10⁷ |
|---|---|---|---|---|---|
| 1.0 | 0.661 | 0.719 | 0.742 | 0.815 | 0.829 |
| 1.5 | 0.665 | 0.730 | 0.776 | 0.796 | 0.849 |
| 1.8 | 0.538 | 0.618 | 0.663 | 0.700 | 0.753 |

Converging to 1 like `(ln N / (ln N + c))^{1/α}` with `c ≈ 3`.

---

## 5. The payoff: `Σ` is a third critical gain, and a better-behaved one

Three distinct gains, all computable from one spectrum:

| | meaning | α=2 | α=1.8 | α=1.5 | α=1 |
|---|---|---|---|---|---|
| `g_eig = 1/ρ(W₀)` | **first** equilibrium born (one mode leaves the unit disk) | 0.692 | 0.553 | 0.356 | 0.138 |
| `g*` (Xie Eq. 7) | mean-field bifurcation (§3a) | 0.707 | 0.541 | 0.373 | 0.164 |
| `g_Σ(0.01)` | complexity becomes **extensive** (`Σ ≥ 0.01`) | 0.784 | 0.727 | 0.573 | 0.332 |

(medians, N=1000; `g_Σ` is N-stable across N=500–2000.)

Two things fall out.

**(1) A mechanism for your λ≈0 plateau.** At α=2 the three gains are within 13% and W&T's
"topological = dynamical complexity" is unproblematic. As α falls they separate — `g_Σ/g_eig` goes
1.13 → 1.31 → 1.61 → **2.41**. Between `g_eig` and `g_Σ` the phase space has only a *sub-extensive*
number of equilibria: a handful of localized unstable modes, no proliferation of saddles. W&T's
mechanism says that is exactly the regime where you should expect no chaos. That is a candidate
explanation for the Q2 v3 finding that λ hugs zero from `g*_eig` across 10–30% of the gain axis,
and for α=1 still being at −0.029 at `g/g*_eig = 1.5` — `g_Σ/g_eig = 2.41` at α=1 puts the end of the
plateau right where v3 sees λ lift off. **This is testable against data you already have**: overlay
`Σ_N(g)` on the v3 λ(g) ladders at matched `g/g*_eig` and check whether λ departs zero where `Σ`
becomes extensive. It also directly resolves the open `weights_eigen` thread — your note
"`1/ρ(W0)` marks a *localized* mode going unstable, not collective chaos" is right, and `Σ` is the
order parameter that makes the distinction quantitative: localized ⇒ `Σ = O(1/N)`, collective ⇒
`Σ = O(1)`.

**(2) A more reproducible normalization axis.** Seed-to-seed scatter, N=1000, 16 seeds:

| α | `g_eig` CV | `g_Σ(0.01)` CV | `g_eig` range | `g_Σ` range |
|---|---|---|---|---|
| 1.0 | 0.376 | **0.162** | 0.056 – 0.289 (5.2×) | 0.224 – 0.406 (1.8×) |
| 1.5 | 0.199 | **0.057** | 0.191 – 0.493 | 0.536 – 0.648 |
| 2.0 | 0.011 | **0.004** | 0.674 – 0.706 | 0.784 – 0.791 |

`g_eig`'s CV of 0.376 at α=1 reproduces Xie App. J's 0.30–0.50. `Σ` cuts it by 2.3× at α=1 and
3.5× at α=1.5, because it averages over the whole spectrum instead of keying on one extreme
eigenvalue. Every α<2 sweep you normalize by `g*_eig` is currently carrying that 5× per-seed
spread; `g_Σ` is a drop-in replacement computable from the spectra in
`studies/weight_families/results/eigenvalues/`.

---

## 6. Open technical items, ranked by what they block

1. **`D(h) ≠ I`.** Everything above is the `D ≈ I` reduction. The full object needs the ESD of
   `W·diag(φ'(h))` with `h` drawn from (†). The natural conjecture, by the stability property, is
   that a column profile `d_j` enters only through `⟨|d|^α⟩ = (1/N)Σ|φ'(h_j)|^α` — the α-stable
   analogue of W&T's "radius² = (σ²/n)ΣS'(x_i)²". Cheap to test numerically before trying to prove.
   At α=2 the exact tool already exists: `X·D` with `X` Ginibre is R-diagonal, so **Haagerup–Larsen**
   gives the radial CDF in closed form via the S-transform of `D²` — that alone would extend W&T
   beyond their near-critical regime for the Gaussian case, which is a self-contained result.
2. **Is `supp μ_α` bounded?** Decides whether `Σ_α(g) > 0` for all `g > 0` (no threshold at all,
   transition smeared to zero) or only above `g_c(α) = 1/R_α`. BCC 2011 is the place to look; the
   numerics in §4C cannot settle it. Note either way `g_Σ(θ)` for fixed `θ > 0` is well defined and
   N-stable — it is the `θ → 0` limit that is at stake.
3. **Quenched rigour.** `(1/N)log|det|` self-averaging for heavy-tailed non-Hermitian matrices needs
   control of the least singular value — the standard hard step in circular-law proofs, harder here.
4. **Index statistics for the map.** "Most equilibria are saddles" must be redone for the unit disk
   rather than the left half-plane (§1).

---

## 7. Next steps, cheapest first

1. **Free, today.** Add `Σ_N(g) = (1/N)Σ log⁺(g|λ_i|)` to `studies/weight_families/src/eigenvalues.jl`
   alongside `rho_W0`. You already have the eigenvalues; this is one line and gives the whole curve.
2. **Free.** Overlay `Σ_N(g)` on the Q2 v3 λ(g) ladders at matched `g/g*_eig`. Does λ lift off zero
   where `Σ` becomes extensive? This is the direct test of W&T's "topological = dynamical" claim at
   α<2, and the strongest single result available here.
3. **Cheap.** Re-normalize one existing α<2 sweep by `g_Σ` instead of `g*_eig` and see whether the
   seed scatter in the metrics drops the way the threshold scatter does.
4. **Moderate.** Test item 6.1's conjecture: sample `h` from (†), form `W·diag φ'(h)`, and check
   whether its ESD matches `μ_α` rescaled by `⟨|φ'(h)|^α⟩^{1/α}`.
5. **Moderate.** Count fixed points directly at small `N` (50–200) by multistart root-finding on
   `h = Wφ(h)`, and compare `log A_N / N` against `Σ_N(g)`. This is the end-to-end validation of
   the whole chain and nobody has done it even for α=2.
6. **Hard.** Haagerup–Larsen for the α=2, non-near-critical case (6.1). Publishable on its own.

Scripts used, in `studies/topological_complexity/src/` (plain numpy, re-runnable, ~1 min each):
`gstar.py` (§4D), `spec.py` (§4A/B), `frac.py` (§4C), `thresh.py` + `cv.py` (§5).
They re-implement the `src/weights.jl` CMS sampler verbatim so the conventions match.
