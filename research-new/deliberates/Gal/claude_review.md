Part A: Patterns and results in your own work

1. Most of the heavy-tail effects you first saw turned out to be measurement artifacts.
You have now retracted several of them:
- The "double crossing" of zero was 97% an artifact. It fell from 230/1350 networks to 8/1350 once unresolved signs stopped counting as votes.
- The starting state was being redrawn at every gain.
- Driven and autonomous runs were plotted on the same gain axis.
- At N much larger than T, PR(N) understates the true value (s7).

The effects that survive are few, and they are the thesis's solid ground:
- The chaos onset sits above the eigenvalue criterion.
- The offset is about 0.13 in gain at every α.
- The transition is about 700× sharper at α=1 than at α=2.

This is a result in itself: a chapter on which dimensionality-and-criticality measurements can be trusted, and which checks caught the problems.

2. The gap between the eigenvalue criterion and chaos onset is a constant, not a ratio.
- The ratio runs from 1.17 to 1.88, but the gap stays near 0.13 in gain units.
- The ratio only varies because g*_eig shrinks fourfold as α goes from 2 to 1.
- Report the additive form. It is easy to misread otherwise.

3. D(M) from random sampling carries one number, so the original Q1 framing is nearly closed.
- s6 and Q1 v2 agree. Under random sampling, D(M) = 1/(1/M + 1/D∞) with one D∞ per network.
- At α=2, D∞ stays the same across M=8 to 2000 to within 4–16%.
- So "does the form of D(M) change near criticality" is answered no for random sampling. What changes with gain is D∞.
- Your own idea of recovering N from subsets (s7) fails for the same reason: only the pairwise-correlation level c can be identified.

4. D∞ across gain at α=2 has three regimes (Q1 v2).
- Below g*_eig there is no autonomous activity.
- On the plateau (about 15% of the gain axis) D is about 2, flat.
- After onset D climbs from about 4 to about 530, more than two orders of magnitude.
- Dimensionality takes off with chaos, not with the eigenvalue instability. That is a sharper answer to "closeness to criticality" than the old "peaks at g/g*" story. It also fits your earlier note that there is no sharp peak.

5. The driven D has a different shape from the autonomous D.
- Driven D falls from 1557 to 1038 to 501 to 84 to 7.5 as the gain approaches g*_eig. Autonomous D simply does not exist there.
- In-vivo data is driven, so this dip-then-rise shape is the more relevant prediction.
- The result depends on the input strength (σ = 0.01 in v1) and I don't think you have swept it. That is a cheap and important control before Aim 3.

6. The D=2 plateau looks like one complex pair of eigenvalues.
- You flagged this as unconfirmed. Checking it against the slowest eigenpair of W is a short test.
- It makes a falsifiable α prediction. The plateau is wide at α=2 and nearly absent at α=1, matching the Q2 window widths (about 15% vs under 1%).

7. Heavy tails make the cov-PR and corr-PR measures disagree (s6).
- Rare huge-variance neurons decide a subset's covariance-PR. That is why the two-number form misses by 50–60% at α=1.
- The variance-inequality number a is therefore itself a tail signature, and you can measure it in vivo.
- A related fact: PR/N stays at 0.11–0.16 at every N, so dimensionality grows with N rather than saturating.

8. The theory and the simulations disagree for α<2 (s5).
- Your extended Lyapunov formula sits 25–45% above simulated λ1, and the simulations creep upward by about +0.015 per doubling of N.
- N=2000 may be far from the infinite-N limit for α≤1.5.
- Any claim that compares α-values at fixed N=2000 inherits this.

Housekeeping risks
- Q1 v2 is α=2 only, and its "g*_MLE" rung is mislabelled. It uses v2's anchor, but v3 puts onset higher.
- Re-anchoring needs no re-simulation, since u_v3 is saved in units.csv.
- Studies s5–s7, v3 and Q1 v2 are listed as uncommitted. Commit them.

Part B: Literature scan (WHY / HOW / WHAT)

Reading scope for everything below: search results and abstracts only, not full texts. Under the scan's own rules, method weaknesses are therefore "not assessed" for each paper. Please read these in full before citing them. I could not confirm Clark 2026 (arXiv 2610.12426, per your notes) and I did not search for it.

1. Manley et al., Neuron 2024 (bioRxiv, PMC)

- WHY: Whether measured dimensionality saturates, or whether earlier saturation was a limit of how many neurons could be recorded.
- HOW: Light-beads microscopy of up to about 1 million neurons across mouse dorsal cortex.
- WHAT: Dimensionality kept growing with neuron count, with no saturation. Half the variance sits in 16 behaviour-related dimensions, and the growth comes from ensembles without a behavioural correlate.
  - Method weaknesses: not assessed (read scope: abstract_only).

2. Recanatesi et al., scale-dependent dimensionality (bioRxiv, published in Patterns 2022)

- WHY: A single PR number hides how dimensionality changes with scale.
- HOW: A generalised PR that blends the correlation dimension at small scales into the global PR.
- WHAT: PR stays roughly constant across scales because of finite data. This is the base of your hyperbola identity, since your notes cite its supplement. A later paper says PR estimators have substantial finite-sample bias, which matches your s7 recording-length finding.
  - Method weaknesses: not assessed (read scope: abstract_only).

3. Xie, Mihalas and Kuśmierz, NeurIPS 2025 (arXiv)

This is your model's source paper.
- WHY: Most RNN theory assumes Gaussian weights, but synapses look heavy-tailed.
- HOW: Lévy α-stable weights, mean-field theory plus a finite-size analysis, and a predicted critical gain.
- WHAT: Infinite-network theory predicts constant chaos, but finite networks show a sharp quiescent-to-chaotic transition. Heavy tails keep networks near the edge of chaos over a wider gain range, with lower Lyapunov dimension.
  - This conflicts with your Q2 v3 result, so check it first. You found the heavy-tailed transition to be sharper, and the marginal plateau to be wider at α=2. "Wider range" may refer to a different axis, so read the paper before concluding anything.
  - Method weaknesses: not assessed (read scope: abstract_only).

4. Kuśmierz, Ogawa and Toyoizumi, PRL 2020 (arXiv)

- WHY: Gaussian networks have an abrupt transition and cannot produce low, realistic activity levels.
- HOW: Cauchy (α=1) weights with threshold neurons, checked in binary and integrate-and-fire networks.
- WHAT: A continuous transition to chaos, with avalanches at the edge. It is the α=1 anchor for your sharpness result.
  - Method weaknesses: not assessed (read scope: abstract_only).

5. Dahmen et al., localized recurrence and dimensionality (bioRxiv)

- WHY: What sets dimensionality across brain areas.
- HOW: Theory of a single recurrence strength, applied to Neuropixels recordings.
- WHAT: Dimensionality maps one-to-one onto effective recurrent strength, and local motifs shift it. This is a preprint, and its versions differ in title and scope.
  - Method weaknesses: not assessed (read scope: abstract_only).

6. Wilting and Priesemann, Nat Commun 2018 (arXiv)

- WHY: Subsampling biases estimates of how close a system is to instability.
- HOW: A subsampling-invariant branching-parameter estimator.
- WHAT: Spatial subsampling severely underestimates the risk of instability, but the effective gain can still be recovered from a tiny fraction of units. This is the closest existing precedent for your "recover a network property from a subset" idea, and for the in-vivo step.
  - Method weaknesses: not assessed (read scope: abstract_only).

7. Fontenele et al., Sci Adv 2024 (bioRxiv)

- WHY: Reports of criticality in awake spike data disagree.
- HOW: Awake mouse motor cortex, with temporal coarse-graining and dimensionality reduction.
- WHAT: A low-dimensional critical subspace sits inside a high-dimensional desynchronised one. It reads as a possible resolution of your "which gain is critical" problem in vivo.
  - Method weaknesses: not assessed (read scope: abstract_only).

Gaps in the scan

- I found no direct anesthetized-vs-awake PR comparison on spiking data (search results only showed adjacent work).
- I found no paper comparing window-sampled with random-sampled dimensionality in spatial networks. The nearest, Voges and Perrinet 2012, covers only spatial connectivity.
- Your repo already holds a "window sampling" PDF I did not open. Search that and the other repo PDFs first, because my web search is a poor substitute.

Cross-paper synthesis

- Common WHY: Everyone asks whether what we measure from a subset reflects the whole system.
- Divergent HOW: The approaches differ:
  - Manley: scale the recording up.
  - Recanatesi and Wilting: correct the estimator.
  - Xie and Kuśmierz: change the weight statistics.
  - Fontenele: change the time scale.

  Your project is the only one that varies sampling, tail weight and gain together.
- Strongest WHAT: Subsampling-invariant estimators work for the branching parameter (Wilting), and heavy tails create a slow transition with lower dimension (Xie). Both are things you can test directly.
- Unresolved gap: None of them says what happens to dimensionality under spatial window sampling near criticality.

Part C: Ideas for continuation

1. Reframe Q1 around D∞. Plot D∞ against u_v3 (the distance above chaos onset), one curve per α, and test Xie's claim that heavy tails give lower dimension. This needs the Q1 v2 autonomous run extended to α<2. Use several starting states, because Q2 v3 found multistability there.
2. Treat spatial sampling as the core of the thesis. Random sampling gives only D∞ plus a harmonic curve, so a window-vs-random difference is purely spatial information. Natural measures: the window-minus-random gap at matched M, or the correlation length read from how fast c falls with distance. The hyperbola then serves as the null model for Aim 2.
3. Use spectrum shape, not PR, to compare with Manley. PR is built to saturate, so it cannot show unbounded growth. Your SVCA slope, which was flatter for lower α, is the right observable. A power-law spectrum with α-dependent slope would be a concrete bridge to Manley.
4. Add an input-strength sweep to Q1 before in vivo. The driven D dips at the instability (1557 to 7.5) and the dip depends on σ. That gives an in-vivo prediction for awake vs anesthetized without needing λ, which you cannot measure in vivo.
5. Make in-vivo observables the ones that survive subsampling. From s7, only c and the variance inequality are recoverable. Report them with recording length stated, because PR is capped near T. For N, use the known probe geometry.
6. Check the eigenpair explanation for D=2 and the α prediction (item 6 above). It takes about an hour and gives a clean figure.
7. Close the s5 gap before quoting α comparisons. Run N=2000 against N≥8000 for α=1.5 at one fixed u_v3, to see whether D∞ moves with N.
8. Commit the uncommitted work and re-anchor Q1 on u_v3 (zero simulation cost).

I can save this as a Claude Doc or page for your PI if you want it. I can also read the repo PDFs and the Xie paper in full to settle the "wider vs sharper" question.

Sources:
- Manley et al. (bioRxiv)
- Kuśmierz, Ogawa and Toyoizumi (arXiv)
- Xie, Mihalas and Kuśmierz (arXiv)
- Recanatesi et al. (bioRxiv)
- Dahmen et al. (bioRxiv)
- Fontenele et al. (bioRxiv)
- Wilting and Priesemann (arXiv)
- Voges and Perrinet 2012
- Estimating dimensionality from finite samples (arXiv)