# Clark (2026), "Lyapunov spectrum of random neural networks": walkthrough, Gaussian-only steps, and the heavy-tailed (SαS) extension

Source: `research-new/deliberates/clark 2026.pdf` (arXiv:2610.12426). Equation numbers like (22) refer to
the paper. Equation numbers like [L7] refer to this note.

**Status of the claims below.**
- **Section 1** restates Clark's argument.
- **Section 2** sorts every step of that argument into "works for any coupling distribution" or "needs Gaussian couplings".
- **Section 3** is new. It is a derivation at the physicist's level of rigor. Its one closed-form prediction, the upper edge of the
  Lyapunov spectrum for your δ = 1 model [L14], is checked against simulations in `README.md`. Everything
  else in Section 3 is the structure of the theory, not yet solved numerically.
- **Simulation verdict (README).**
  - The activity part [L3] matches the simulations.
  - [L14] matches the Gaussian case exactly.
  - For α < 2, [L14] lies 25–45% **above** the simulated top exponent at every N tried (1k–32k). The simulated
    value keeps rising with N, by about 0.005–0.02 per doubling.
  - Redrawing W at every step changes nothing. So the gap is not caused by the network reusing the same couplings
    over time.
  - The working explanation is §3.6, caveat 3: a slow, heavy-tailed finite-N effect. A test recorded in advance at
    N = 32k fit for α = 1. For α = 1.5 the simulated value rose more slowly than this explanation requires. So it is
    **not established** that finite networks converge to [L14] at all. If they do not, the order-of-limits assumption
    (step 8) fails for heavy tails. Do not compare [L14] directly with simulations at N of a few thousand.

---

## 0. Conventions, and how Clark's model relates to yours

**Clark's model** (Euler step δ, his Eqs. 5–7):

$$x(n+1) = (1-\delta)\,x(n) + \delta\,J\,\phi(x(n)),\qquad J_{ij}\sim\mathcal N(0,g^2/N),\qquad \phi=\tanh .$$

The Jacobian is $M(n) = (1-\delta)I + \delta J D(n)$, where $D(n)=\mathrm{diag}(\phi'(x_i(n)))$ holds the **gains**: the slope of
each neuron's nonlinearity at its current input.

**Your model** (`make_discrete_post_activation`, `src/dynamics.jl`): $r(n+1) = \tanh(W r(n))$. Set $x(n) = W r(n-1)$.
Then $r(n) = \tanh(x(n))$ and $x(n+1) = W\tanh(x(n))$, which is Clark's model at **δ = 1** with $J = W$. The two
descriptions are linked by a fixed linear change of coordinates, so the Lyapunov exponents are identical. Everything
Clark says about δ = 1 applies to your simulations as they stand.

**Weight scale.** Your stable sampler (`make_symmetric_stable_sampler`, `src/weights.jl`) draws
$W_{ij} = g\,N^{-1/\alpha} X_{ij}$, where $X$ is a unit symmetric α-stable (SαS) variable with
$\mathbb E\,e^{ikX} = e^{-|k|^\alpha}$. At α = 2 this $X$ has variance 2, not 1. So **at α = 2 your $g$ equals Clark's
$g/\sqrt2$**. This is why your Gaussian transition sits at $g^* = 1/\sqrt2$. All formulas in Section 3 use your
convention.

---

## 1. Clark's argument, step by step

The goal is the **cumulative distribution of exponents** $F(s) = \frac1N\#\{i:\lambda_i<s\}$. Once you have $F$, you
also have the Kaplan–Yorke dimension, $D_{KY}/N = 1-F(s_{KY})$, and the entropy rate, $h_{KS}/N=\int_0^\infty s\,F'(s)\,ds$
(Eqs. 68–69).

### Part 1: counting exponents as a response (exact at any N, any coupling distribution)

1. **Shift the exponents.** Multiply every Jacobian by $e^{-\delta s}$. Every exponent moves down by $s$. Directions
   with $\lambda_i<s$ now shrink forward in time ("stable"), and the rest grow ("unstable"). So $N F(s)$ = the number of
   shrinking directions. Call the shifted Jacobian $M_s(n) = \alpha_s I + \beta_s J D(n)$, where
   $\alpha_s = (1-\delta)e^{-\delta s}$ and $\beta_s = \delta e^{-\delta s}$ (Eqs. 9–12).
2. **Drive the tangent dynamics on the whole time axis.** Take $v(n+1) = M_s(n) v(n) + I^v(n)$ for all $n\in\mathbb Z$,
   written as $K\mathcal V = \mathcal I^v$ (Eqs. 13–17). There is no initial condition. So the solutions form an
   N-dimensional family: one particular solution plus any free tangent trajectory.
3. **Pick the minimum-norm solution.** Apply a source $w$ at a single time $k$. Split $w$ using the Oseledets
   decomposition, which separates directions by their growth rate, at time $k+1$. The piece in the stable subspace is
   pushed **forward** in time, where it decays. The piece in the unstable subspace is pushed **backward** in time,
   where it also decays (Eq. 18). This is the only solution that decays in both time directions. Every other solution
   adds a free trajectory, which blows up one way or the other. So this solution is the unique finite-norm one.
4. **Read off the count.** In that solution $v(k+1) = P(k+1)\,w$, where $P$ is the projector onto the stable
   subspace. It is oblique: it projects *along* the unstable subspace. The trace of a projector equals its rank:
   $$F(s) = \tfrac1N\,\mathrm{tr}\,\partial v(k+1)/\partial I^v(k). \qquad (22)$$

   **What this step assumes:** an ergodic invariant measure for which Oseledets' theorem holds, invertible Jacobians,
   and that $s$ is not exactly an exponent. **No assumption about how $J$ is distributed.**

### Part 2: replace "minimum norm" with a forward–backward system (exact)

5. Define the minimum-norm solution as the $\eta\to0^+$ limit of a ridge-regularized least-squares problem,
   $\min\|K\mathcal V-\mathcal I^v\|^2+\eta^2\|\mathcal V\|^2$ (Eq. 23).
6. Setting the gradient to zero and adding the rescaled residual $u=(\mathcal I^v-K\mathcal V)/\eta$ gives two coupled
   equations. A forward field $v$ runs forward in time and a backward field $u$ runs backward in time (Eqs. 28–34).
   Their block matrix $B=\begin{pmatrix}\eta I&K\\-K^T&\eta I\end{pmatrix}$ is η times the identity plus an
   antisymmetric matrix, so it is always invertible. In random-matrix theory this is called **Hermitization**: a
   non-symmetric problem rewritten as a larger well-behaved one.
7. Readout: $F(s)=\lim_{\eta\to0^+}\frac1N\mathrm{tr}\,R^{vv}(k+1,k)$ (Eq. 25).

   **Again no assumption about the couplings.**

### Part 3: the cavity method (large N; this is where the Gaussian couplings are used)

8. **Order of limits.** Take $N\to\infty$ at fixed η, and only then send $\eta\to0$ (Eq. 36). This is the main
   unproven step. Clark supports it with simulations.
9. **Self-averaging.** $\frac1N\mathrm{tr}R$ equals the response of one typical neuron, $R_{00}$.
10. **Add one neuron (index 0)** to a "reservoir" of N neurons. Its couplings $J_{0i}$ (inputs) and $J_{i0}$
    (outputs) are independent of everything in the reservoir.
11. **The reservoir responds linearly to neuron 0.** Each of neuron 0's couplings is $O(N^{-1/2})$. So its effect on any
    one reservoir neuron is small, and first-order response theory is enough (Eqs. 37–39).
12. **Gain changes in the reservoir are dropped.** Neuron 0 shifts each reservoir neuron's input by
    $O(N^{-1/2})$. That changes its gain by $O(N^{-1/2})$, and summed over N neurons the total feedback is still
    $O(N^{-1/2})$.
13. **Terms that pair one input and one output coupling vanish** ($\Gamma^{xx},\Gamma^{vv},\Gamma^{uu}$). The reason is
    that $J_{0i}$ and $J_{i0}$ are independent (the matrix is not symmetric).
14. **The input to neuron 0 is Gaussian.** $\xi_0(n)=\sum_i J_{0i}\phi(x_i(n))$ is linear in Gaussian
    couplings. So it is a Gaussian process with covariance $g^2\langle\phi\phi\rangle$. This is the standard
    dynamical mean-field theory (DMFT) (Eq. 57).
15. **Sums of two couplings become averages** (Eq. 49):
    $\sum_{ij}J_{0i}J_{0j}Z_{ij}\to\frac{g^2}N\sum_iZ_{ii}$. This makes the two memory kernels $A(n,n')$ and
    $P(n,n')$ **deterministic**. They are the same for every neuron (Eqs. 50–53).
16. **Self-consistency.** Neuron 0 is statistically identical to any reservoir neuron. So the averages that define $A$
    and $P$ are averages over neuron 0's own single-neuron problem (Eqs. 62–66).
17. **Readout** $F(s)=\lim_{\eta\to0}\langle R^{vv}_{00}(k+1,k)\rangle$ (Eq. 67).

**Built-in checks in the paper.** (a) At the silent fixed point all gains equal 1. The theory then reduces to the
circular law, via an argument from two-dimensional electrostatics: $F(s)$ is the charge enclosed by a circle (Gauss's
law), App. A. (b) Above the top of the spectrum both kernels vanish. Expanding to first order in η gives an operator
$\mathcal T_s$. It reproduces the top exponent of Sompolinsky–Crisanti–Sommers (δ→0) and of Molgedey et al. (δ=1):
$\lambda_1=\log\!\big(g\sqrt{\langle\phi'^2\rangle}\big)$ (App. B).

**What the theory describes.** It describes the **bulk** of the spectrum, i.e., fractions of N. A handful of isolated
exponents outside the bulk would not change $F(s)$, $D_{KY}/N$ or $h_{KS}/N$.

---

## 2. Which steps are Gaussian-specific

**There is one root cause.** With Gaussian couplings, every sum over N neurons is a sum of many small terms. The law of
large numbers then turns it into a fixed number. With SαS couplings (α < 2), two things break:

- **Sums of couplings** ($\sum_i J_{0i}a_i$) are themselves α-stable. They are heavy-tailed, not Gaussian.
- **Sums of squared couplings** ($\sum_i J_{0i}^2 a_i$) are dominated by a handful of the largest terms. They never
  settle to a fixed number.

There is a second concrete fact. The largest of neuron 0's N couplings is $O(1)$, not $O(N^{-1/2})$. In your
normalization, $N\,P(|J|>t)\approx \text{const}\cdot g^\alpha t^{-\alpha}$, independent of N.

| Step | Uses Gaussian couplings? | For SαS (α < 2) | What replaces it |
|---|---|---|---|
| 1–4 (Part 1) | no | holds | — |
| 5–7 (Part 2) | no | holds | — |
| 8 order of limits | no | still assumed, and harder: heavy-tailed matrices have localized eigenvectors | same assumption, flagged |
| 9 self-averaging of the trace | no | holds for the *average over neurons*. Single neurons' responses now vary widely | readout = average over the distribution of neurons |
| 10 new neuron's couplings independent | no | holds | — |
| 11 linear response of the reservoir | **yes** (couplings $O(N^{-1/2})$) | **fails.** A few couplings are $O(1)$ | the strong partners are handled exactly, not linearized |
| 12 drop reservoir gain changes | **yes** | **fails for the strong downstream partners.** Neuron 0 drives them hard | downstream partners are computed *given* neuron 0's activity [L9] |
| 13 input–output pair terms vanish | uses independence of $J_{ij}$ and $J_{ji}$ | holds. The sum is $O((\log N/N)^{1/\alpha})\to0$ | — (needs a non-symmetric matrix, see note) |
| 14 Gaussian input to neuron 0 | **yes** | **fails.** The input is an α-stable *process* | self-consistency through the characteristic functional [L4] |
| 15 sums of two couplings → averages | **yes** (law of large numbers for $J^2$) | **fails** for the $i=j$ terms. The $i\neq j$ terms still vanish, but for a different reason [L6] | kernels become **random, neuron-specific** sums over a Poisson cloud [L7–L8] |
| 16 self-consistency of averages | partly | becomes self-consistency of an entire **distribution** | fixed-point equation for a distribution [L10] |
| App. A circular law | **yes** (finite variance) | **fails** | Bordenave–Caputo–Chafaï law (unbounded support) [L11] |
| App. B two-copy calculation (Price's theorem) | **yes** | **fails** | sum over tangent paths, then a branching-random-walk growth rate [L12–L14] |
| App. C participation ratio | **yes** | not treated here | open |
| App. D numerics (sample gain trajectories from a Gaussian process) | **yes** | **fails** | "population dynamics" sampling [L15] |

**Note on "symmetric".** In "symmetric α-stable", *symmetric* means the distribution of each coupling is symmetric
about 0. The matrix is still non-symmetric ($J_{ij}$ and $J_{ji}$ independent), as in Clark and in your code.
Step 13 needs exactly that. If you ever used a symmetric *matrix* ($J_{ij}=J_{ji}$), the terms in step 13 would not
vanish, and the theory would need extra terms.

---

## 3. Extension to symmetric α-stable couplings

### 3.1 Two facts about SαS couplings

**Fact 1 (stability).** For fixed numbers $a_i$, $\sum_i J_{0i}a_i$ has the same distribution as
$g\big(\tfrac1N\sum_i|a_i|^\alpha\big)^{1/\alpha}X$. This is exact at every N. No limit is needed.

**Fact 2 (one row is a Poisson cloud).** As $N\to\infty$, the N values $\{J_{0i}\}$ of one row look like a Poisson
point process on the real line. This means the number of points in any interval is Poisson-distributed, and
non-overlapping intervals are independent. The density of points is

$$\nu(dJ) = g^\alpha C_\alpha\,|J|^{-1-\alpha}\,dJ,\qquad C_\alpha=\frac{\Gamma(1+\alpha)\sin(\pi\alpha/2)}{\pi}. \qquad [L1]$$

There are infinitely many tiny couplings and a few of size $O(1)$. For α < 2, $\sum_k J_k^2$ is finite but **random**.
When α → 2 the cloud becomes infinitely many infinitesimal points, and $\sum_k J_k^2\to 2g^2$, a fixed number. **This
limit is exactly where Clark's theory lives.** Each Poisson sum below collapses to its mean at α = 2.

A useful property follows (Slivnyak–Mecke). Remove one point from a Poisson cloud, and what is left is again a Poisson
cloud with the same density. So a neuron "minus one partner" is statistically the same as a typical neuron.

**Fact 3 (locally tree-like).** Keep only couplings above any fixed size ε. Each neuron then has a finite number
of strong partners. The resulting graph is sparse and random, so its loops have length $O(\log N)$. Two strong partners
of neuron 0 are therefore not connected by a short path except through neuron 0. This is what makes the cavity method
work for Lévy matrices (Cizeau & Bouchaud 1994; Bordenave, Caputo & Chafaï 2011). It replaces step 15's
"many small terms average out".

### 3.2 Activity: heavy-tailed mean-field theory (replaces step 14)

Neuron 0 receives $\xi_0(n)=\sum_k J_{0k}\,\phi(x^{(k)}(n))$. The $J_{0k}$ form the Poisson cloud [L1], and the partner
trajectories $x^{(k)}$ are independent draws from the single-neuron law. By Fact 1 the input is an SαS **process**. It
is described by its characteristic functional:

$$\mathbb E\exp\Big(i\sum_n k_n\xi_0(n)\Big)=\exp\Big(-g^\alpha\Big\langle\Big|\sum_n k_n\phi(x(n))\Big|^\alpha\Big\rangle_x\Big). \qquad [L2]$$

At α = 2 this is a Gaussian process with covariance $2g^2\langle\phi\phi\rangle$, which is Clark's Eq. (57) in your
convention. Here x(n) is driven by $\xi_0$ exactly as in Eq. (54). So [L2] closes the activity problem: the
single-neuron law fixes the input law, and the input law fixes the single-neuron law.

**At δ = 1 (your model)**, one time point is enough. The input is $\sigma X$, with

$$\sigma^\alpha = g^\alpha\,\mathbb E\,|\tanh(\sigma X)|^\alpha . \qquad [L3]$$

Because $\mathbb E|X|^\alpha=\infty$, the right side over $\sigma^\alpha$ grows like $\log(1/\sigma)$ as σ → 0. So [L3]
has a **non-zero solution for every g > 0**. At N = ∞, the silent state is never stable for α < 2. This matches the
mean-field theory of Kuśmierz, Ogawa & Toyoizumi (PRL 2020).

**Link to your finite-N threshold.** For small g, [L3] gives
$g^{-\alpha}\approx 2C_\alpha\log(1/\sigma)$, so σ is exponentially small. The active state is carried by the few
neurons whose input exceeds about 1 in size, and these make up a fraction of roughly $\sigma^\alpha$ of the network. A
network of N neurons can show this state only if $N\sigma^\alpha\gtrsim1$. Setting $N\sigma^\alpha=1$ gives
$$g^*(N)\approx\Big(\tfrac{2C_\alpha}{\alpha}\ln N\Big)^{-1/\alpha}.$$
This is the leading-order behaviour of Xie et al.'s formula in `predict_critical_gain`:
$g^*=\exp(-\langle\Xi\rangle)$ with $\tfrac1N\sum|z|^\alpha\approx\tfrac{2C_\alpha}{\alpha}\ln N$. So their threshold
can be read as "the gain at which the N = ∞ active state has about one saturated neuron". The agreement is only in the
$\ln N$ scaling and its prefactor. The next correction is a constant added to $\ln N$, which is not small when
$\ln N\approx8$. So the numbers differ at practical sizes: for α = 1.5, N = 4000, the estimate above gives 0.45 and
`predict_critical_gain` gives 0.34. In `results/sim_results.jsonl` (α = 1.5, N = 4000) the network is silent at g = 0.3
and active at g = 0.5. That is consistent with both estimates. Its typical input size at g = 0.5, 0.036–0.039,
matches [L3]'s 0.039.

A useful identity: the input of neuron 0 can be written as $\xi_0=\sum_k J_{0k}\phi_k$. *Conditional on the cloud and
the partner trajectories*, everything is deterministic. *Conditional on the cloud only*, it is a sum of independent
terms. So any Gaussian step Clark uses (e.g. Price's theorem) can be applied **conditionally**, given the Poisson
weights, and then averaged over the cloud. This is the general recipe below.

### 3.3 Tangent dynamics: the kernels become random (replaces steps 11, 12, 15, 16)

Repeat Clark's cavity step with Facts 2–3 in place of the $O(N^{-1/2})$ argument. The equations for neuron 0 keep the
form of his Eqs. (54)–(56) and (62). But the two kernels are now **neuron-specific random sums** over that neuron's
partners:

$$\tilde A_0(n,n')=\beta_s^2\sum_k J_{0k}^2\;d^{(k)}(n)\,R^{vu,(k)}(n,n')\,d^{(k)}(n') \qquad\text{(upstream partners)}\qquad [L7]$$

$$\tilde P_0(n,n')=\beta_s^2\sum_m J_{m0}^2\;R^{uv,(m)}(n,n') \qquad\text{(downstream partners)}\qquad [L8]$$

Here $\tilde A_0$ replaces Clark's $A$ and $\tilde P_0$ replaces $\gamma_sP$. The responses of neuron 0 then follow from
his Eqs. (63)–(65) with these substitutions:

$$\begin{pmatrix}\eta I+\tilde A_0 & L\\ -L^T & \eta I+D_0\tilde P_0D_0\end{pmatrix}\begin{pmatrix}\mathcal U_0\\ \mathcal V_0\end{pmatrix}=\begin{pmatrix}\mathcal I^v_0\\ \mathcal I^u_0\end{pmatrix},\qquad F(s)=\lim_{\eta\to0^+}\mathbb E\big[R^{vv}_{00}(k+1,k)\big].$$

Why only the $i=j$ terms survive in [L7–L8] (this replaces Eq. 49): an $i\neq j$ term needs two strong partners of
neuron 0 to be linked by a short path, and Fact 3 rules that out.

**Who are the partners?**

- **Upstream partner k** (sends input to 0 via $J_{0k}$). Its trajectory does not depend on neuron 0, because the graph
  is a tree. By Slivnyak, its downstream cloud minus neuron 0 is still a Poisson cloud. So
  $(x^{(k)},d^{(k)},R^{vu,(k)})$ is **an independent copy of neuron 0's own state**.
- **Downstream partner m** (receives $J_{m0}\phi(x_0)$). This is genuinely new. When $J_{m0}=O(1)$, neuron 0 drives
  m hard. So m's gains, and with them $R^{uv,(m)}$, depend on $x_0$:
  $$R^{uv,(m)}\sim\text{the }R^{uv}\text{ of a copy whose input is }\xi+J_{m0}\,\phi(x_0). \qquad [L9]$$
  In the Gaussian case this dependence is $O(N^{-1/2})$, and step 12 drops it. Here it cannot be dropped, because the
  strong downstream partners are exactly the ones that dominate the sum [L8].

Note also that $\tilde A_0$ and $\xi_0$ are built from **the same** upstream partners, weighted by $J^2$ versus $J$. So
a neuron's input statistics, and therefore its gains $D_0$, are correlated with its own kernel. In the Gaussian case
both are fixed numbers, and this correlation cannot appear.

**Self-consistency** [L10] is now a fixed-point equation for a *distribution*. In probability this is called a
recursive distributional equation. Build neuron 0 from a fresh Poisson cloud and independent partner copies, using
[L2], [L7], [L8], [L9] and the block inverse above. Then require that the joint distribution of (trajectory, gains,
responses) that comes out equals the one that went in. Clark's Eqs. (66) are the special case where that distribution
is a single point.

### 3.4 Check 1: α = 2 gives back Clark exactly

Every Poisson sum $\sum_k J_k^2 f_k$ collapses to $2g^2\langle f\rangle$. The dependence in [L9] is $O(N^{-1/2})$ and
drops out. [L7] becomes $\gamma_s\langle dR^{vu}d\rangle$ and [L8] becomes $\gamma_s\langle R^{uv}\rangle$ (with
$\gamma_s=\beta_s^2\cdot2g^2$ in your convention). These are Eqs. (66a–b).

### 3.5 Check 2: frozen gains give back the heavy-tailed "circular law" (replaces App. A)

If all gains are constant in time, for example at a fixed point, the problem is time-invariant. At each frequency θ the
forward–backward system is the Hermitization of $\beta_s(\mu(\theta)-JD)$, with $\mu(\theta)=c_\delta+r_se^{i\theta}$.
[L7–L8] are then exactly the Poisson-weighted fixed-point equations that Bordenave, Caputo & Chafaï (2011) used for
the eigenvalues of heavy-tailed non-symmetric matrices. Clark's electrostatic argument (App. A.2.1) is Gauss's law. It
does not care what the charge distribution is. So

$$F(s)=\mu_\alpha\big(\{\,\mu:\ |\mu-c_\delta|<r_s\}\big),\qquad\text{at }\delta=1:\ F(s)=\text{fraction of eigenvalues of }gW\text{ with }|\mu|<e^s, \qquad [L11]$$

with $\mu_\alpha$ the heavy-tailed eigenvalue distribution in place of the uniform disk. That distribution has
**unbounded support**. So there is no sharp edge at a finite g, and for α < 2 the silent state at N = ∞ is never
stable. This agrees with [L3].

This is a direct link to **your Q2**. At δ = 1, $1-F(0)$ at the silent state is exactly "the fraction of eigenvalues
of W outside the unit circle". The full theory says how the chaotic gains $D(n)$ deform that count into the fraction
of positive Lyapunov exponents.

### 3.6 New result: the upper edge of the spectrum at δ = 1, in closed form

This is the heavy-tailed counterpart of Clark's App. B.2 (Molgedey's $\lambda_1=\log(g\sqrt{C^d(0)})$).

**Step 1: linearize around vanishing kernels.** Above the top of the bulk, $F(s)=1$ and both kernels are
$O(\eta)$. Write $\tilde A_0=\eta\,a_0$. At δ = 1, $\alpha_s=0$ and $L$ is a pure one-step shift. A solution that is
diagonal in time is consistent, exactly as in Clark's (B.25). [L7] linearizes to

$$a_0(n)=e^{-2s}\sum_kJ_{0k}^2\,d^{(k)}(n)^2\,\big[1+a^{(k)}(n-1)\big]. \qquad [L12]$$

**Step 2: unroll.** Iterating [L12] gives $a_0=\sum_{\ell\ge1}e^{-2s\ell}\,W_\ell$, where $W_\ell$ is a **sum over all
backward paths of length ℓ** through the coupling graph. Each path contributes the product of $J^2\phi'^2$ along it.
The tangent vector is literally a sum over paths. The downstream kernel [L8] gives the same path sum run forward in
time, with the same growth rate. The kernels stay $O(\eta)$, i.e. $F(s)=1$, exactly when this series converges for
almost every neuron. That happens when $2s$ exceeds the **typical** growth rate of $W_\ell$. Rare neurons with huge
$W_\ell$ are a vanishing fraction, so they do not change $F$.

- Gaussian case: there is one number per step, $2g^2\langle\phi'^2\rangle$, so the edge is
  $\tfrac12\log(2g^2\langle\phi'^2\rangle)$. That is Molgedey's formula.
- Heavy-tailed case: $W_\ell$ is a **branching random walk** on the tree of strong couplings. For such sums the typical
  growth rate is not the log of the mean. It is given by a variational formula (Biggins 1977; Derrida & Spohn 1988,
  "directed polymer on a tree"):
  $$\lim_{\ell\to\infty}\tfrac1\ell\log W_\ell=\min_{0<\theta\le1}\frac{\log\rho(\theta)}{\theta},$$
  where $\rho(\theta)$ is the growth factor of $\mathbb E\sum_{\text{paths}}\prod(J^2\phi'^2)^\theta$.
  - θ = 1 is the plain mean. It is the right answer when many paths share the load. In that case the Lyapunov
    vector is spread over many neurons.
  - θ < 1 wins when a few paths dominate. Then the Lyapunov vector is **localized** on a few chains of strong
    couplings. Physicists call this the "frozen" phase.

**Step 3: the path operator is rank one.** Along a path, node $i$'s input is
$x_i=J_{ij}\tanh(x_j)+\tilde x_i$. Here $j$ is the previous node and $\tilde x_i$ is the rest of $i$'s input. By
Slivnyak and the tree structure, $\tilde x_i$ is an independent copy of $\sigma X$. So the weights of consecutive steps
are correlated through $x_j$, and $\rho(\theta)$ is the top eigenvalue of a transfer operator, not a plain average.

For a power-law cloud [L1], substitute $c=J\tanh(x_j)$. The operator then factorizes:

$$(\mathcal T_\theta f)(x_j)=\underbrace{g^\alpha C_\alpha|\tanh x_j|^{\alpha-2\theta}}_{a(x_j)}\int dy\,\underbrace{\phi'(y)^{2\theta}Q_\theta(y)}_{b(y)}\,f(y),\qquad Q_\theta(y)=\int dc\,|c|^{2\theta-1-\alpha}\,p_\sigma(y-c), \qquad [L13]$$

where $p_\sigma$ is the density of $\sigma X$. A rank-one operator has a single non-zero eigenvalue,
$\int a\,b$. Hence the closed form:

$$\boxed{\;\lambda_{\rm edge}=\min_{\theta}\frac{1}{2\theta}\log\Big[g^\alpha C_\alpha\int dy\,|\tanh y|^{\alpha-2\theta}\,\phi'(y)^{2\theta}\,Q_\theta(y)\Big],\qquad \tfrac\alpha2<\theta\le\min\!\big(1,\tfrac{1+\alpha}2\big)\;} \qquad [L14]$$

with σ from [L3]. The bounds on θ are where the integrals converge. The lower bound comes from the infinitely many tiny
couplings. The upper bound comes from huge couplings leaving a quiet neuron. Both ends send the bracket to +∞, so the
minimum is always inside the interval.

**How to read [L14].**
- $b(y)$: neurons on a dominant path have inputs near 0, i.e. they are unsaturated.
- $a(x)=|\tanh x|^{\alpha-2\theta}$ is largest for neurons with **small output**. A very strong coupling leaving a
  nearly silent neuron passes a perturbation on without saturating the next neuron. Such couplings are the "highways"
  of chaos in a heavy-tailed network. There is no counterpart in the Gaussian case.

**Check: α → 2 gives Molgedey.** The θ-range shrinks to {1}. $C_\alpha\cdot2\Gamma(s)\cos(\pi s/2)\to2$ and
$Q\to p_\sigma\cdot(\ldots)$, so the bracket becomes $2g^2\langle\phi'(x)^2\rangle$ with $x\sim\mathcal N(0,2\sigma^2)$.
This is $\log(\sqrt2 g\sqrt{\langle\phi'^2\rangle})$, Molgedey in your convention. `src/theory.py` uses this limit at
α = 2.

**Numerics for [L14].** One needs $Q_\theta$. Its Fourier transform is known in closed form, so it reduces to a 1-D
integral:
$Q_\theta(y)=\frac{2\Gamma(s)\cos(\pi s/2)}{\pi}\int_0^\infty k^{-s}e^{-(\sigma k)^\alpha}\cos(ky)\,dk$, with
$s=2\theta-\alpha$. `src/theory.py` evaluates everything in well under a minute per (α, g).

**Caveats.**
1. [L14] is the edge of the **bulk**. A finite network can also have a few isolated exponents above it. These come
   from rare structures, for example a pair of strong couplings in both directions between two unsaturated neurons.
   The QR method's $\lambda_1$ would pick them up, but $F(s)$, $D_{KY}/N$ and $h_{KS}/N$ would not.
2. The growth-rate formula is a theorem for branching random walks. Using it for the tangent path sum relies on the
   tree approximation, which holds for $N\to\infty$ first.
3. **Convergence in N is very slow. This is the main practical caveat.** The step-to-step gain in [L14] beyond the
   one-step value comes from a rare event. A neuron's output is near zero, $|t|\ll1$, at the same moment that it has an
   outgoing coupling of size about $1/|t|$. That coupling then passes a perturbation on with amplification $J^2$,
   without saturating its target.

   Estimate how heavy-tailed one neuron's contribution $X$ is:
   $P(X>u)\approx P(|J|>\sqrt u)\cdot P(|t|<1/\sqrt u)\sim u^{-\alpha/2}\cdot u^{-1/2}$. So the tail index is
   $\kappa=(1+\alpha)/2$, barely above 1, which is the point where even the average stops existing. The growth per
   step in a network is an average of $X$ over its N neurons. Such an average approaches its N = ∞ value only like
   $N^{1/\kappa-1}=N^{-(\alpha-1)/(\alpha+1)}$, i.e. $N^{-0.2}$ at α = 1.5. At α = 1 ($\kappa=1$) the approach is
   only logarithmic.

   Redrawing W at every step does not help (README). That fits this picture: the shortfall is in the number of
   neurons available at each step, not in reusing couplings over time.

   It also explains a negative result in the README. A random perturbation's squared size grows by about the
   predicted one-step factor on its first step. But the *extra* growth that [L14] predicts for later steps, which
   comes from the correlation along a path, is only partly realized at N = 16000: about 0.6–0.7 per step, versus
   0.86 predicted.

### 3.7 The full spectrum F(s): what it would take ("population dynamics")

For δ = 1 and s below the edge, the fixed point [L10] has to be found numerically. The standard tool is population
dynamics (Abou-Chacra, Anderson & Thouless 1973; used for Lévy matrices since Cizeau & Bouchaud). It keeps a large pool
of simulated "neurons", each holding a trajectory, its gains and its response matrices on a time window of m steps.
The pool is updated as follows:

1. Pick a fresh neuron. Draw its upstream cloud from [L1] (in practice: the top K couplings exactly, plus the
   remainder as one Gaussian-equivalent or stable lump). Take partners at random from the pool. Build $\xi_0$ and
   $x_0$, and $\tilde A_0$ from [L7].
2. Draw its downstream cloud. For each strong downstream partner, build a child driven by $J_{m0}\phi(x_0)$ plus a
   pool partner's input, then compute its $R^{uv}$ ([L9]). Weak partners can be drawn from the pool without
   conditioning. The conditioning is what makes this step expensive. A first approximation is to ignore it, then check
   how much the answer moves.
3. Compute $R_{00}$ from the block inverse. Replace a random pool member with the new neuron. Repeat until the pool's
   statistics stop changing. Lower η step by step, as Clark does.
4. Readout: average $R^{vv}_{00}(k+1,k)$ over the pool.

Compared with Clark's App. D, the main change is this. "Sample gain trajectories from one Gaussian process" becomes
"sample whole neurons from a pool". The cost per neuron is the same $m\times m$ inverses.

### 3.8 Open problems (in order of usefulness for the thesis)

1. Population-dynamics solution of [L10] at δ = 1. It would give the full $F(s)$, hence $D_{KY}/N$, $h_{KS}/N$, and the
   density of exponents near 0 (your `near_zero_mass` metric).
2. Test whether the "frozen" (θ < 1) side of [L14] coincides with localized Lyapunov vectors in simulation. A natural
   measure is the participation ratio of the top Lyapunov vector.
3. Finite δ and continuous time: [L12] no longer stays diagonal in time, and the rank-one trick needs redoing with
   Clark's operator $\mathcal T_s$.
4. The participation-ratio dimension (Clark's App. C) for SαS couplings. It needs a two-neuron cavity with Poisson
   clouds.
5. **A finite-N theory.** Your simulations sit at N = 1000–4000, and there [L14] is off by 25–45%. A principled fix is
   to run the population dynamics of §3.7 with a pool of exactly N neurons and fresh couplings each step. That is
   essentially the annealed network, which the README shows behaves like the quenched one at the same N. So the useful
   finite-N prediction may simply be "simulate the annealed network". That is cheap, and it removes quenched-disorder
   variability. Deriving the $N^{-(\alpha-1)/(\alpha+1)}$ correction analytically is the cleaner, harder route.

---

## References (pointers. Please check the details before citing)

- D. G. Clark, *Lyapunov spectrum of random neural networks*, arXiv:2610.12426 (2026).
- C. Bordenave, P. Caputo, D. Chafaï, *Spectrum of non-Hermitian heavy tailed random matrices*, Commun. Math. Phys. 307 (2011).
- P. Cizeau, J.-P. Bouchaud, *Theory of Lévy matrices*, Phys. Rev. E 50 (1994).
- Ł. Kuśmierz, S. Ogawa, T. Toyoizumi, *Edge of chaos and avalanches in neural networks with heavy-tailed synaptic weight distribution*, PRL 125 (2020).
- A. Wardak, P. Gong, *Extended Anderson criticality in heavy-tailed neural networks*, PRL 129 (2022).
- J. D. Biggins, *Martingale convergence in the branching random walk*, J. Appl. Probab. 14 (1977).
- B. Derrida, H. Spohn, *Polymers on disordered trees, spin glasses, and traveling waves*, J. Stat. Phys. 51 (1988).
- R. Abou-Chacra, P. W. Anderson, D. J. Thouless, *A selfconsistent theory of localization*, J. Phys. C 6 (1973).
- L. Molgedey, J. Schuchhardt, H. G. Schuster, *Suppressing chaos in neural networks by noise*, PRL 69 (1992).
