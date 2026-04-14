---
paper: Khemakhem et al. AISTATS 2020 (iVAE)
title: Variational Autoencoders and Nonlinear ICA: A Unifying Framework
authors: Khemakhem, Kingma, Monti, Hyvarinen
url: https://arxiv.org/abs/1907.04809
venue: AISTATS 2020 (PMLR vol. 108)
verified: yes
source_pdf: /tmp/ivae_paper/ivae.pdf (arXiv v4, 21 Dec 2020, with corrigendum)
---

# iVAE -- Khemakhem et al. 2020

## Summary in 3 sentences

Vanilla deep latent variable models (including standard VAEs) are fundamentally non-identifiable: with an unconditional factorial prior, any orthogonal (or more generally invertible) transformation of the latent variable produces the same marginal p(x), so the "disentangled" latents recovered by a VAE are essentially arbitrary. Khemakhem et al. fix this by making the latent prior depend on an auxiliary observed variable u (class label, time index, history, another modality), with the conditional prior factorizing as a conditional exponential family whose natural parameters are a function of u; under a "sufficient variability" / diversity condition on u, they prove that the generative model is identifiable up to a simple equivalence class (linear, then point-wise nonlinearity on the sufficient statistics T(z)). They show that a VAE ELBO fit to this conditional generative model (called iVAE) inherits this identifiability via a consistency argument, giving the first principled identifiable VAE and a drop-in generalization of nonlinear ICA to noisy / undercomplete / MLE-based settings.

## The non-identifiability of vanilla VAEs

The paper frames identifiability as the implication (eq. 4):

  for all (theta, theta'):  p_theta(x) = p_theta'(x)  implies  theta = theta' .

For a vanilla deep latent variable model x = f(z) + epsilon with unconditional factorial prior p(z), this fails in a very strong sense. Two independent proofs are given in Supplementary D:

1. **Factorial Gaussian prior case (D.1).** Let z ~ N(0, I). For any orthogonal matrix M, z' = Mz has the same distribution as z. Absorbing M into the first layer of f gives an observationally equivalent model. Formally, p_z'(xi) = p_z(M^T xi) |det M| = p_z(xi) because |det M| = 1. This is the usual "rotation-mixing" problem.

2. **Any factorial / any unconditional prior (D.2, via Hyvarinen & Pajunen 1999, Theorem 5).** For ANY d-dimensional random vector z there exists a transformation g : R^d -> R^d such that z' = g(z) has independent standardized Gaussian components. Composing this with any orthogonal rotation and its inverse shows there are "infinitely many ways of mixing independent components that nonlinearly generate an observation x." The true latent is therefore unrecoverable from p(x) alone whenever the prior is unconditional, no matter how clever the architecture.

Conclusion (paper, Section 2.3): "models with any form of unconditional prior p(z) are unidentifiable." Beta-VAE / factor-VAE / beta-TC-VAE etc. propose disentanglement heuristics but give no identifiability proof; the Locatello et al. 2018 impossibility result is consistent with this.

## Generative model with auxiliary variables

Observation x in R^d, latent z in R^n with n <= d, and an additionally observed variable u in R^m (class label, time index, history, another modality, a second view). Parameters theta = (f, T, lambda). The generative model is (paper eqs. 5-7):

  p_theta(x, z | u) = p_f(x | z) * p_{T, lambda}(z | u)        (eq. 5)

with a noisy / flow-compatible decoder

  p_f(x | z) = p_epsilon(x - f(z))                              (eq. 6)

where f : R^n -> R^d is the injective mixing function (the "decoder"), and epsilon is additive noise with density p_epsilon, independent of z and f. In the noiseless limit one recovers x = f(z), a special case (Dirac delta or flow-based).

The crucial modelling assumption is a **conditional exponential family prior** on z | u:

  p_{T, lambda}(z | u)
     = prod_{i=1}^n  Q_i(z_i) / Z_i(u)  *  exp( sum_{j=1}^k  T_{i,j}(z_i) * lambda_{i,j}(u) )      (eq. 7)

where, component-wise for each latent i in {1, ..., n}:
- Q_i : R -> R>0 is the base measure,
- Z_i(u) is the normalization constant,
- T_i = (T_{i,1}, ..., T_{i,k}) in R^k is the vector of sufficient statistics (k fixed and shared across components, not estimated),
- lambda_i(u) = (lambda_{i,1}(u), ..., lambda_{i,k}(u)) in R^k are the natural parameters, which depend on u through an arbitrary function (lookup table, neural net, etc.).

Stacking gives T(z) = (T_1(z_1), ..., T_n(z_n)) in R^{nk} and lambda(u) = (lambda_1(u), ..., lambda_n(u)) in R^{nk}. So **given u, z has independent components, each a univariate exponential family with u-dependent natural parameters**. Importantly, this factorization is only *conditional* on u -- unconditionally the components can be arbitrarily dependent.

The assumption that k is fixed means exponential families are essentially universal approximators (via Sriperumbudur et al. 2017), so this is not very restrictive.

## Key definitions

### Definition 1 (~-identifiability, paper Def. 1).

> "Let ~ be an equivalence relation on Theta. We say that p_theta(x) is identifiable up to ~ (or ~-identifiable) if
>
>   p_theta(x) = p_{theta'}(x)  ==>  theta ~ theta'.    (eq. 12)
>
> The elements of the quotient space Theta / ~ are called the identifiability classes."

So identifiability is defined as a quotient property: parameters that produce the same marginal p(x) must be equivalent. The equivalence class is the residual ambiguity.

### Definition 2 (~_A equivalence, linear-indeterminacy, paper Def. 2).

Two parameter triples (f, T, lambda) and (f-tilde, T-tilde, lambda-tilde) are ~_A equivalent if and only if

  there exist an (nk x nk) matrix A and a vector c such that, for all x in X,
     T( f^{-1}(x) )  =  A * T-tilde( f-tilde^{-1}(x) )  +  c .        (eq. 13)

If A is invertible, this defines ~_A. If A is additionally a **block permutation** matrix (each (k x k) block linearly transforms one T_i into one T-tilde_{i'}), the relation is written ~_P and called permutation-indeterminacy. Proposition 2 (Supp. B.1) verifies that ~_A and ~_P are indeed equivalence relations on the parameter space Theta.

So: ~_A allows an affine mix across all components of the sufficient statistics, ~_P allows only per-component (up to permutation) affine transformations. ~_P is strictly finer and much more desirable for disentanglement.

## Main theorem (Theorem 1)

### Verbatim statement (paper, Section 4.1)

> **Theorem 1.** Assume that we observe data sampled from a generative model defined according to (5)-(7), with parameters (f, T, lambda). Assume the following holds:
>
> (i) The set { x in X : phi_epsilon(x) = 0 } has measure zero, where phi_epsilon is the characteristic function of the density p_epsilon defined in (6).
>
> (ii) The mixing function f in (6) is injective.
>
> (iii) The sufficient statistics T_{i,j} in (7) are differentiable almost everywhere, and ( T_{i,j} )_{1 <= j <= k} are linearly independent on any subset of X of measure greater than zero.
>
> (iv) There exist nk + 1 distinct points u^0, ..., u^{nk} such that the matrix
>
>   L = ( lambda(u_1) - lambda(u_0) , ... , lambda(u_{nk}) - lambda(u_0) )       (eq. 14)
>
>   of size (nk x nk) is invertible.
>
> then the parameters (f, T, lambda) are ~_A-identifiable.

(Note: a paper footnote says the assumption numbering is asterisked and an alternative formulation with slightly modified (iii) and a differentiability-of-lambda assumption appears as Theorem 6 in Supp. E -- see below.)

**Informal unpacking.** If two parameter sets produce the same conditional marginal p(x | u) for all u, then they must satisfy T(f^{-1}(x)) = A * T-tilde(f-tilde^{-1}(x)) + c for some invertible A. In words: the sufficient statistics of the recovered latents, pulled back through the inverse mixing, match the ground truth up to an invertible linear map plus an offset.

### Assumptions enumerated

1. **(i) Noise non-degeneracy (characteristic function a.e. non-zero).** The noise density p_epsilon has a characteristic function whose zero-set has Lebesgue measure zero. Satisfied by Gaussian, Laplace, most standard noise. (Flow-based noiseless case handled separately -- there x = f(z), and (i) is vacuous; the proof then skips the Fourier step.)

2. **(ii) Injectivity of the mixing f.** f : R^n -> R^d (n <= d) is injective but not necessarily bijective; it can be arbitrarily nonlinear. This is the standard assumption of nonlinear ICA (you cannot hope to recover sources that get collapsed together).

3. **(iii) Rich / linearly independent sufficient statistics.** Each T_i has k components T_{i,1}, ..., T_{i,k} that are differentiable a.e. and linearly independent on any positive-measure subset. This rules out degenerate exponential families; Lemma 1 in Supp. A shows this is equivalent to the usual minimality of the representation.

4. **(iv) Sufficient variability / diversity of the auxiliary variable u (THE critical one).** There must exist *nk + 1 distinct* values u^0, u^1, ..., u^{nk} of the auxiliary variable such that the (nk x nk) matrix L of lambda-differences is invertible. See the dedicated section below.

### What is identified

Theorem 1 yields ~_A-identifiability: the estimated parameters (f-hat, T-hat, lambda-hat) equal the true (f, T, lambda) up to an invertible affine map A of the sufficient statistics, i.e.,

  T( f^{-1}(x) )  =  A * T-hat( f-hat^{-1}(x) )  +  c .

Equivalently (paper, after eq. 9), in the noise-free and minimal case k = 1 (one scalar sufficient statistic per component), this means:

  ( T_1*(z_1*) , ... , T_n*(z_n*) )  =  A * ( T_1(z_1) , ... , T_n(z_n) )     (eq. 9)

We recover each latent up to a component-wise point-wise nonlinearity (the sufficient statistic T_i) followed by an overall invertible linear mixing A. With the stronger assumptions of Theorem 2 / Theorem 3 (see below), A further reduces to a permutation, and we get:

  T_i*(z_i*)  =  T_{i'}(z_{i'})     (eq. 10, for some permuted index i')

i.e. latents are recovered up to permutation + component-wise monotonic / nonlinear warp -- the standard nonlinear ICA guarantee.

### Theorems 2 & 3 (linear-to-permutation reduction)

The remaining linear ambiguity A is often undesirable. The paper tightens ~_A to ~_P (block permutation) under extra smoothness / non-Gaussianity:

> **Theorem 2.** (k >= 2). Assume the hypotheses of Theorem 1 hold, and that k >= 2. Further assume:
>
> (2.i) The sufficient statistics T_{i,j} in (7) are twice differentiable.
>
> (2.ii) The mixing function f has all second order cross derivatives.
>
> Then the parameters (f, T, lambda) are ~_P-identifiable.

> **Theorem 3.** (k = 1). Assume the hypotheses of Theorem 1 hold, and that k = 1. Further assume:
>
> (3.i) The sufficient statistics T_{i,1} are not monotonic.
>
> (3.ii) All partial derivatives of f are continuous.
>
> Then the parameters (f, T, lambda) are ~_P-identifiable.

> **Proposition 1** (exceptions). Assume that k = 1 and that (i) T_{i,1}(z_i) = z_i for all i, and (ii) Q_i(z_i) = 1 or Q_i(z_i) = exp(-z_i^2) for all i. Then A cannot be reduced to a permutation matrix.

So if the conditional prior is Gaussian with only location (mean) varying (k=1, T_{i,1}(z)=z, Q=exp(-z^2)), you are stuck at linear-indeterminacy. Modulating the variance -- or using non-Gaussian families -- breaks the symmetry and gives permutation identifiability.

### Diversity / sufficient-variability condition (THE critical requirement), verbatim

From the statement of Theorem 1:

> "(iv) There exist nk + 1 distinct points u^0, u^1, ..., u^{nk} such that the matrix
>
>    L = ( lambda(u_1) - lambda(u_0) , lambda(u_2) - lambda(u_0) , ... , lambda(u_{nk}) - lambda(u_0) )
>
> of size nk x nk is invertible."

In words: **the map u |-> lambda(u) must trace out nk + 1 points whose pairwise differences span all of R^{nk}.** One point u^0 acts as a "pivot", and the nk remaining points u^1, ..., u^{nk} must supply nk linearly independent "lambda-direction" vectors.

**Supplementary B.2.3 ("Understanding assumption (iv)")** gives the following characterization. Let h(u) := ( lambda_{1,1}(u) - lambda_{1,1}(u^0), ..., lambda_{n,k}(u) - lambda_{n,k}(u^0) ) in R^{nk}. Assumption (iv) is equivalent to saying that there exist nk distinct points u^1, ..., u^{nk} such that { h(u^1), ..., h(u^{nk}) } are linearly independent vectors in R^{nk}. Conversely, assumption (iv) fails iff the image h(U) is contained in some subspace of R^{nk} of dimension at most nk - 1 (i.e., in a measure-zero subset of R^{nk}). The paper notes this is a non-degeneracy condition that "holds almost surely as long as the lambda_{i,j}(u) are generated randomly and independently".

**Simple example (Supp. B.2.3).** n = 2, k = 1, z_i ~ N(0, lambda_i(u)) with lambda_1(u) = u and lambda_2(u) = u^2 (u a positive scalar). Because the functions u |-> u and u |-> u^2 are linearly independent, any pivot u^0 = 1 plus two distinct scalars u^1, u^2 suffices to make L invertible.

**Counting.** n latent dimensions x k sufficient statistics per dim => we need at least nk + 1 distinct values of u. For k = 1 (location-only modulation), this is n + 1 points. For k = 2 (location and scale, typical Gaussian case), 2n + 1 points. Intuitively: each "degree of freedom" in lambda must be exercised at least once.

### Alternative formulation (Theorem 6, Supp. E)

> **Theorem 6.** Assume the generative model (5)-(7) with parameters (f, T, lambda). Assume:
>
> (i) The noise characteristic function is a.e. non-zero.
>
> (ii) f is injective.
>
> (iii) The sufficient statistics T_{i,j} are differentiable a.e. AND T'_{i,j} =/= 0 a.e., for all i and j.
>
> (iv) lambda is differentiable, and there exists u_0 in U such that the Jacobian J_lambda(u_0) is invertible.
>
> Then (f, T, lambda) are ~-identifiable.

This replaces the "nk + 1 distinct points" version with a local / differential version: the Jacobian of u |-> lambda(u) must have full rank at some point u_0. If u is continuous and lambda is smooth, (iv') is often easier to check than (iv). (Note: the Jacobian here is an (nk x m) matrix; for it to be invertible we need m >= nk, i.e., **the auxiliary dimension must be at least as large as the number of sufficient-statistic coordinates**.)

## Proof sketch of Theorem 1 (three steps, Supp. B.2)

**Step I: strip the noise (uses (i)).** Starting from p_{f,T,lambda}(x|u) = p_{f-tilde, T-tilde, lambda-tilde}(x|u), rewrite as a convolution with p_epsilon, take Fourier transforms, divide out the characteristic function phi_epsilon (which is a.e. non-zero by (i)), and conclude the noiseless densities agree:

   p-tilde_{T, lambda, f, u}(x) = p-tilde_{T-tilde, lambda-tilde, f-tilde, u}(x)    (eq. 27)

Here p-tilde bakes the Jacobian volume of f^{-1} into a single function of x (eq. 28). This reduces the noisy problem to a noiseless equality of conditional densities.

**Step II: cancel u-free terms using (iv).** Taking logs and expanding eq. (7) gives (eq. 29) with base-measure, normalization, and inner-product terms. Evaluate at u_1, ..., u_{nk} and subtract the equation at u^0 to eliminate all x-only / u-independent terms. Writing all nk such equations jointly gives the matrix equation

   L^T * T(f^{-1}(x))  =  L-tilde^T * T-tilde(f-tilde^{-1}(x))  +  b       (eq. 31)

where L is the matrix in assumption (iv) and b absorbs partition-function ratios. Multiplying by (L^T)^{-1} (invertible by (iv)) yields the affine relation

   T(f^{-1}(x))  =  A * T-tilde(f-tilde^{-1}(x))  +  c       (eq. 32),

i.e. ~_A-equivalence.

**Step III: promote to invertibility of A (uses (iii)).** One must check that A is actually invertible of size (nk x nk) as claimed. By (iii), T has an (nk x n) Jacobian of rank n a.e.; collecting distinct points via Lemma 3 (Supp. A) builds an (nk x nk) invertible matrix Q from the Jacobian of T evaluated at k distinct points per component, and the same for Q-tilde. The chain rule applied to eq. (32) gives Q = A * Q-tilde, so invertibility of Q forces invertibility of A. Done. QED.

For Theorem 2 and 3 (A -> permutation), Supp. B.3 / B.4 proceed by differentiating eq. (32) to kill off-diagonal dependencies and using Lemmas 4-5 of Supp. A on the rank of mixed partial derivatives.

## The iVAE objective

The paper proposes to estimate the generative model by fitting a standard VAE with an extra conditioning on u. Let q_phi(z | x, u) be the variational posterior (typically a Gaussian with mean/variance produced by a neural net taking (x, u)). The ELBO is (paper, eq. 8):

  L(theta, phi)  =  E_{q_D(x,u)} [  E_{q_phi(z|x,u)} [ log p_theta(x, z | u) - log q_phi(z | x, u) ]  ]
                 <=  E_{q_D(x,u)} [ log p_theta(x | u) ]

with log p_theta(x, z | u) = log p_f(x | z) + log p_{T, lambda}(z | u). The reparameterization trick is used for gradients, exactly as in standard VAEs. Crucially, the prior is now a neural-network-parameterized exponential family (eq. 7) whose natural parameters lambda(u) are themselves a (learnable) function of u -- this is the only structural difference from a conditional VAE.

**How this connects to the theorem (Theorem 4 / Supp. B.6).**

> **Theorem 4.** Assume the following:
>
> (i) The family of distributions q_phi(z|x, u) contains p_{T, lambda, f}(z | x, u).
>
> (ii) We maximize L(theta, phi) with respect to both theta and phi.
>
> Then in the limit of infinite data, the VAE learns the true parameters theta* := (f*, T*, lambda*) up to the equivalence class defined by ~ (eq. 13).

The proof (Supp. B.6) observes that L(theta, phi) = log p_theta(x | u) - KL( q_phi(z|x,u) || p_theta(z|x,u) ). If q_phi is flexible enough to include the true posterior, the KL term vanishes at the optimum, and ELBO = log-likelihood. VAE then reduces to exact MLE, MLE is consistent under identifiability, and Theorem 1 bounds the recoverable parameters to the ~-class. So **VAE inference is not an obstacle**: as long as the variational family is rich enough, the VAE converges to the true latents up to ~.

**Link to total correlation (Supp. F).** The paper further shows that in the noiseless case, maximizing the conditional log-likelihood is equivalent (up to constants) to *minimizing* the conditional total correlation TC(z | u) of the recovered latents plus a Jacobian term (eq. 67). So MLE with a conditionally factorial prior implicitly drives the encoder toward conditionally independent components -- i.e. conditional disentanglement.

## Empirical validation (Section 5)

### 5.1 Synthetic non-stationary sources

Following Hyvarinen & Morioka (2016) / Hyvarinen et al. (2019): L sources are split into M segments, u is the segment label (uniform on {1, ..., M}). Within each segment, sources follow an exponential family distribution with per-segment natural parameters (mean/variance-modulated Gaussian or Laplace). They are mixed by a 4-layer MLP to produce observations x.

- **Metric.** Mean correlation coefficient (MCC) between original sources and latents sampled from the learned posterior, after solving a linear sum-assignment to undo permutation. High MCC = successful recovery up to point-wise transform.
- **Results (Fig. 2).** iVAE achieves MCC > 95% in the canonical setting (n = d = 5, M = 40, L = 1000), while vanilla VAE, beta-VAE, and beta-TC-VAE sit near ~0.6. The gap widens with latent dimensionality.
- **2D visualisation (Fig. 1).** Vanilla VAE produces rotated, mixed latents; iVAE visually recovers the sources up to pointwise warping, even across M = 5 distinct segments.
- **Comparison to TCL (Fig. 3).** TCL matches iVAE on "easy" non-stationary data but fails when the relevant information is in mean-modulation (a case where TCL's surrogate classification task is too easy -- it classifies segments without learning the inverse mixing). iVAE is robust because it optimizes likelihood directly (Fig. 7).

### 5.2 Nonlinear causal discovery on fMRI

Hippocampal resting-state fMRI from a single subject over 84 days (Poldrack et al. 2015), 6 regions. Segment label u = day. iVAE is compared to TCL for causal-direction tests via HSIC independence tests on residuals (following Monti et al. 2019). iVAE recovers a causal graph whose edges are more anatomically consistent with known hippocampal connectivity (Fig. 4).

### Other supp. experiments (Supp. I)

- Dimensionality selection: ELBO as function of the assumed latent dimension shows an elbow at the true dimension (n* = 15 in a d* = 80 mixing experiment), so ELBO can be used as a principled proxy for selecting n.
- Hyperparameter selection: ELBO correlates well with MCC, so one can pick hyperparameters by ELBO without ground-truth labels.
- Discrete observations: Strong empirical identifiability on binary data (d=100, n=10) despite the theorem not formally applying (see corrigendum).

## What the theorem requires (critical for us)

1. **An auxiliary variable u is observed alongside x.** u is not latent -- the entire framework depends on u being measured or derivable (class label, time index, prior frames, another camera, a task label). Fundamentally, "auxiliary" means "observed side information that makes the latents conditionally independent".

2. **Conditional factorization (eq. 7).** Given u, the latents z must be conditionally independent, each in a univariate exponential family with u-dependent natural parameters. This is strong -- it forbids any within-u latent correlations -- but the exponential family is essentially unrestricted in its form.

3. **Injective, smooth (enough) decoder.** n <= d, f differentiable enough for the smoothness version of the theorems.

4. **Sufficient variability / diversity of u (assumption (iv)).** This is the hardest practical requirement:
   - **Finite version (Thm 1).** nk + 1 distinct observed u-values whose lambda-shifts span R^{nk}.
   - **Differential version (Thm 6).** J_lambda(u_0) has full column rank nk at some u_0. This implicitly requires the support of u to have local dimension at least nk, or more precisely that u parameterizes enough variation to move every sufficient-statistic coordinate independently.
   - **Random-lambda argument.** Supp. B.2.3 argues that "as long as the lambda_{i,j}(u) are generated randomly and independently, then almost surely h(U) won't be included in any [nk-1] subspace" -- so diversity is generic in randomly-chosen data, but can fail on structured data.

5. **The condition is NOT directly verifiable from data alone.** In a real dataset, we cannot test (iv) without knowing lambda(u), and lambda is the thing we are trying to learn. What we can do:
   - Count segments / distinct u-values and compare to nk + 1.
   - Check that ELBO plateaus and MCC (if ground truth available) is high -- these are empirical proxies.
   - Construct u so that it *structurally* guarantees variability (e.g., task labels known to affect all latent factors).

6. **Noise is well-behaved (i).** Gaussian / Laplace / etc. are fine. Required so that the Fourier-domain step of the proof goes through.

## What the theorem does NOT do

- **Does not claim uniqueness up to the identity.** You get either ~_A (linear mix of sufficient statistics) or ~_P (permutation + component-wise nonlinearity) -- always with a residual per-component nonlinear warp (the sufficient statistic T_i itself). If T_i is the identity (k=1, Gaussian with variance modulation only), you can resolve the warp; otherwise latents are defined up to a monotonic transformation.
- **Does not work for Gaussian location-only modulation (Prop. 1).** If the auxiliary variable only changes the mean of each latent and the prior is Gaussian, you cannot reduce A to a permutation. Need at least variance modulation or non-Gaussian T.
- **Does not work for unconditional priors (Supp. D).** In particular, beta-VAE, factor-VAE, etc., cannot benefit from this theorem -- they add no conditioning variable.
- **Does not directly cover discrete observations.** The proof uses injectivity of the noiseless decoder, which fails for Bernoulli / categorical x (where two different z can map to the same binary vector). The v4 **corrigendum** explicitly retracts the discrete-observation claim; empirically iVAE still works there (Supp. I), but the formal theorem does not cover it.
- **Does not tell you how diverse u must be on real data.** Assumption (iv) is existential (there exist nk+1 points); it is not a quantitative bound on reconstruction error given finite diversity.
- **Does not handle u-dependent mixing f.** The decoder f is a function of z only, not of u. If the mixing process itself depends on u (e.g., view-dependent camera intrinsics), the framework does not directly apply without modification.
- **Does not address what happens when q_phi is mis-specified.** Theorem 4 requires the variational family to contain the true posterior. If not, ELBO != log p(x|u), and the theorem gives no guarantee.

## Connection to multi-view methods (Daunhawer, Yao)

Multi-view nonlinear ICA frameworks (Gresele et al. 2019 "Incomplete Rosetta Stone"; Daunhawer et al. 2023; Yao et al. ICLR 2024, ICLR 2025) can be viewed as special cases or siblings of iVAE:

- **Multi-view as auxiliary.** Take u to be "the other view", x = view 1, u = view 2. Then the iVAE theorem says: if p(z | view 2) factorizes as a conditional exponential family and view 2 induces enough diversity in the natural parameters, the shared latents are identifiable from view 1 (up to ~). This maps nearly exactly onto "paired data" identifiability results in multi-view CRL.
- **Difference 1: symmetric vs asymmetric.** iVAE treats x and u asymmetrically (only x is noisy-decoded from z); multi-view methods usually assume both views are decoded from overlapping latents. Multi-view therefore needs a separate identifiability argument (often based on content-vs-style decomposition).
- **Difference 2: what is factorized.** iVAE assumes p(z | u) factorizes *component-wise* into a product of univariate exponential families. Multi-view methods relax this to block-wise factorization (shared content block + view-specific style blocks) and focus on identifying the content block.
- **Difference 3: assumption (iv) re-interpreted.** In multi-view, "diversity of u" becomes "the second view induces enough variation across samples that the shared latents are conditionally identifiable given u". Yao et al. ICLR 2024 formalize this as a partial observability / content-invariance condition.
- **Complementary, not subsumed.** iVAE gives component-wise identifiability with a single view + auxiliary label; multi-view gives block-wise identifiability with two views that share content. Both are "auxiliary-variable identifiability" in spirit, differing in what the auxiliary is and what structure is imposed.

## Relevance to our project (robot policy from ego-video)

We want to recover task-relevant latents from ego-video trajectories in order to build a generalist robot policy. iVAE provides a potential theoretical backbone, with the following concrete mappings:

### Mapping variables
- **x** = ego-video frame (or a window of frames, or a latent pre-processed feature). n x d with d large (pixel count or encoder feature dim).
- **z** = task-relevant latent factors (object pose, grasp state, sub-goal, affordance, scene attributes).
- **u** = auxiliary side information, candidates:
  - **Task label / language instruction** -- coarse but often observed.
  - **Scene / environment ID** -- e.g. kitchen #, home #, lab #.
  - **Actor / embodiment ID** -- which robot or human performed the demo.
  - **Time index within episode** -- rich (continuous) conditioning, directly analogous to the segment-label setup in Sec 5.1.
  - **Proprioception (joint angles, gripper state)** -- continuous, always observable from the robot, and arguably the closest thing to a "ground-truth auxiliary".
  - **Combination of the above** -- u could be a tuple (task, scene, time), which drastically increases diversity.

### Does assumption (iv) hold?
- **Case: u = task label.** Suppose we have T tasks. Then u takes T discrete values, so we have at most T distinct lambda-vectors, and we need T >= nk + 1 to possibly satisfy (iv). If we assume ~10 task-relevant latents and k = 2 (location+scale), we need at least 21 distinct tasks. This is plausible in a multi-task dataset like OpenX / DROID / Ego4D, but not in a narrow lab setting.
- **Case: u = time index within episode.** Continuous u, differential version (Thm 6) applies: we need J_lambda(u) to have full column rank nk at some u -- i.e. each latent sufficient-statistic coordinate must respond non-trivially to the passage of time. For goal-directed episodes this is plausible (every latent changes smoothly through the task).
- **Case: u = proprioception.** This is the most attractive option: u is high-dimensional, observed at every frame, and is causally linked to the video content. Assumption (iv) reduces to "the mapping from proprio to latent natural parameters has full column rank nk", which is almost certainly true in practice because proprio directly encodes robot state.
- **Case: u = scene + actor.** Very diverse on large cross-embodiment datasets (several thousand distinct scene-actor pairs), but discrete. The finite Thm 1 version applies and (iv) is easy to satisfy with enough scene/actor pairs.

### Identifiability claim we can make
- **With proprioception (continuous u, smooth lambda).** By Theorem 6: if our video latents are conditionally independent given proprioception, and if the map from proprio to latent natural parameters has full rank, then the latents are identifiable up to ~_A (linear mix of sufficient statistics). Under the extra smoothness of Theorems 2/3, this tightens to ~_P: permutation + per-component monotonic warp.
- **With task + scene labels (discrete u).** Similar claim via Theorem 1 if we have at least nk + 1 distinct (task, scene) combinations.
- **The conditional-independence-given-u assumption is the riskier one.** Ego-video latents are unlikely to be exactly conditionally independent given proprio (they retain correlations from object identity, scene lighting, etc.). We either need to: (a) argue approximate independence, (b) weaken the theorem to allow correlated factors, or (c) augment u to absorb the residual correlations.

### Practical implications
- We should build iVAE-style conditional priors on top of whatever video encoder we use, with u = proprioception (or proprio + task label) as the conditioning.
- We should evaluate MCC-style recovery on held-out simulation data where ground-truth factors are available (e.g. CALVIN, LIBERO, RoboSuite), before claiming recovery on real video.
- We should measure ELBO on held-out episodes to verify the variational posterior is expressive enough (Theorem 4 needs this).
- We should explicitly count the distinct (u-value, natural-parameter) combinations in our dataset to empirically verify diversity, even if we cannot prove (iv) analytically.

## Open questions

1. **How badly does the theorem degrade under mild violations of conditional independence?** Real ego-video latents have residual correlation beyond what proprio explains (e.g., object color persists across time). Is identifiability robust to this?

2. **Is the ~_P identifiability sufficient for downstream policy learning?** Monotonic per-component warps preserve the decision boundary of any policy that is invariant to such warps. Is our policy class (diffusion, transformer) invariant enough?

3. **How does the diversity requirement interact with dataset curation?** We can actively *choose* what u to condition on; designing u to maximize diversity is an optimization problem the paper doesn't address. Can we bound identifiability error as a function of empirical diversity?

4. **Can we replace the discrete "auxiliary label" with a learned embedding?** If u = psi(history), and psi is simultaneously learned, does Theorem 1 still apply? The paper implicitly assumes u is given, not learned.

5. **Can we relax the conditional factorization (eq. 7) to a block-factorization (shared content + per-view style)?** This is what multi-view CRL does; we might be able to combine iVAE + multi-view results.

6. **Does the theorem extend to sequential / temporal generative models?** The paper's time-series example uses u = segment index, treating each segment as i.i.d.; true sequential models with autoregressive priors are not directly covered.

7. **Can we verify (iv) empirically on a held-out set?** Even though lambda(u) is unknown, we could construct a proxy by fitting iVAE on a subset of u-values and checking whether the recovered ELBO continues to increase as we add more u-diversity. If ELBO plateaus early, diversity is saturated; if it keeps climbing, we are under-diverse.

8. **What exponential family should T_i take on video features?** Gaussian with location-modulation (k=1) hits Proposition 1 and gives only linear-indeterminacy; we should use k >= 2 (location + scale) or non-Gaussian T_i. But on real video features, the "correct" family is unknown -- this is an architectural choice we need to justify.
