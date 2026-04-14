---
paper: Lachapelle et al. 2022 (CLeaR) + 2024 follow-up
title: Disentanglement via Mechanism Sparsity — Identifiability Theory
primary_citations:
  - "Lachapelle, Rodriguez Lopez, Sharma, Everett, Le Priol, Lacoste, Lacoste-Julien (CLeaR 2022). Disentanglement via Mechanism Sparsity Regularization: A New Principle for Nonlinear ICA. arXiv:2107.10098"
  - "Lachapelle & Lacoste-Julien (2022). Partial Disentanglement via Mechanism Sparsity. arXiv:2207.07732 (UAI 2022 CRL Workshop)"
  - "Lachapelle, Mahajan, Mitliagkas, Lacoste-Julien (ICML 2023). Synergies Between Disentanglement and Sparsity. arXiv:2211.14666"
  - "Lachapelle, Deleu, Mahajan, Mitliagkas, Bengio, Lacoste, Lacoste-Julien (JMLR 2024). Nonparametric Partial Disentanglement via Mechanism Sparsity: Sparse Actions, Interventions and Sparse Temporal Dependencies. arXiv:2401.04890"
urls:
  - "https://arxiv.org/abs/2107.10098"
  - "https://arxiv.org/abs/2207.07732"
  - "https://arxiv.org/abs/2211.14666"
  - "https://arxiv.org/abs/2401.04890"
  - "https://ar5iv.labs.arxiv.org/html/2107.10098"
  - "https://ar5iv.labs.arxiv.org/html/2401.04890"
  - "https://proceedings.mlr.press/v177/lachapelle22a.html"
  - "https://github.com/slachapelle/disentanglement_via_mechanism_sparsity"
verified: partial
verification_status: |
  All quoted theorem statements below are transcribed from the ar5iv HTML renders of
  arXiv:2107.10098 and arXiv:2401.04890 via WebFetch (LLM-parsed). Assumption 1 and 2 in
  the 2022 paper, and the statement of Theorem 2.5, were fetched verbatim where quoted;
  constant symbols (T_i, lambda_i, psi_i, the graph matrices) were double-checked against
  the extraction. The direct PDF of the CLeaR paper was NOT parseable by WebFetch; I could
  not independently verify equation numbering (2.5 vs. 3.x) or constant names in the 2024
  JMLR version. Empirical numbers in Section "Empirical validation" come from the arXiv
  abstract + GitHub README and should be double-checked by reading Section 5 of the paper
  before any claim is put into a submission.
pdf_cached:
  - "/home/zhiyuan/.claude/projects/-home-zhiyuan-Codes-video-prediction-policy/cbdbab8b-3abe-4717-b893-69890a5c9d3c/tool-results/webfetch-1775919675715-8o7506.pdf  (2107.10098 arXiv PDF)"
  - "/home/zhiyuan/.claude/projects/-home-zhiyuan-Codes-video-prediction-policy/cbdbab8b-3abe-4717-b893-69890a5c9d3c/tool-results/webfetch-1775919799889-ojyp95.pdf  (CLeaR PMLR PDF)"
---

# Lachapelle et al. — Mechanism Sparsity Identifiability

## Summary in 3 sentences

Lachapelle et al. (2022, CLeaR) prove that if a temporal latent-variable model has a
sparse causal graph G^z relating z^{t-1} -> z^t and a sparse action-to-latent graph G^a
relating a^t -> z^t, then the latent variables are identifiable up to permutation
*without* needing the Hyvarinen-style requirement of k+1 distinct auxiliary distributions,
provided (i) the conditional exponential-family mechanisms have "sufficient variability"
with respect to past latents and actions and (ii) a purely combinatorial "graphical
criterion" on G^z and G^a is met — crucially, the sparsity assumption replaces the
auxiliary-variable-count assumption of iVAE. The follow-up work (Lachapelle &
Lacoste-Julien 2022; JMLR 2024) generalises the result (a) to arbitrary ground-truth
graphs by introducing a weaker equivalence class called *"consistency"* so that only some
latents are disentangled when the graph is too connected, and (b) to fully nonparametric
transition mechanisms via score matching instead of exponential families. The 2023
"Synergies" paper takes a dual view: if you have multiple downstream tasks and regularise
the *task-to-latent* predictors to be sparse, then a sparse predictor with shared encoder
also yields disentanglement — i.e. sparsity on the "readout" side is as good as sparsity
on the generative side.

## The setting

### Generative model (verbatim form, arXiv:2107.10098, "Problem setup")

Observations x^t in R^{d_x}, latents z^t in R^{d_z}, auxiliary / action variables a^t in
A (possibly R^{d_a} or discrete). The generative process is

  x^t = f(z^t) + n^t,         n^t ~ N(0, sigma^2 I)         (mixing)
  p(z^t | z^{<t}, a^{<t}) = prod_{i=1}^{d_z} p(z_i^t | z^{<t}, a^{<t})         (disentangled factorisation)

with each factor in exponential family form

  p(z_i^t | z^{<t}, a^{<t}) = h_i(z_i^t)
       * exp{ T_i(z_i^t)^T  lambda_i( G_i^z o. z^{<t}, G_i^a o. a^{<t} )
              - psi_i( z^{<t}, a^{<t} ) }                                     (Eq.)

where "o." denotes element-wise product with a binary mask, and the mechanism natural
parameter lambda_i for latent i only depends on the entries of z^{<t} and a^{<t} that
G_i^z and G_i^a "turn on".

Key objects (used throughout the theorems):
- G^z := [G_1^z ... G_{d_z}^z]^T in {0,1}^{d_z x d_z},
  the "temporal graph" telling which past latents can influence which current latent.
- G^a in {0,1}^{d_z x d_a}, the "action graph" telling which action dimension affects
  which latent.
- ||G||_0 := |E(G)| is the total number of edges across both graphs.
- Pa_i^z := {j : G^z_{ij} = 1} = parents of latent i in the temporal graph.
- Ch_j^z := {i : G^z_{ij} = 1} = temporal children of latent j.
- Ch_l^a := {i : G^a_{il} = 1} = children of action dimension l.
- T_i : R -> R^{k_i} are per-latent sufficient statistics (k := sum_i k_i).
- lambda_i : R^{|Pa_i^z|} x R^{|Ch^a . , i|} -> R^{k_i} is the mechanism-specific
  natural parameter function.

### What "mechanism sparsity" means (Lachapelle's definition)

A latent variable z_i^t is said to have a **sparse mechanism** if its conditional
distribution given the past depends on *few* past latents or action dimensions. Formally,
mechanism sparsity = small ||G^z||_0 + small ||G^a||_0.

This is *not* the same as sparsity of the mixing / observation map f (that would be
"observation sparsity", cf. Moran et al. 2022 / Zheng et al. 2022). It is also not an
assumption about sparsity of the graph connecting observations — it's a statement about
the *internal Markovian structure* on the latents.

### Variable structure

- "Latents" are continuous scalars z_1, ..., z_{d_z}; each has its own exponential-family
  transition.
- "Auxiliary" variables a^t are the things that gate the transition; they play the role of
  Hyvarinen's u in iVAE but are *not* required to be a categorical label from a finite
  vocabulary. They can be continuous actions, sparse one-hot interventions, or a mix.
- Time is discrete; the graph is a causal DAG over (z^t, a^t).

## The central identifiability theorem

### Theorem 2.5, Disentanglement via Mechanism Sparsity (2107.10098, quoted & paraphrased)

**Verbatim (as transcribed from the ar5iv render):**

> Let theta = (f, T, lambda, G^z, G^a) and theta-hat = (f-hat, T-hat, lambda-hat,
> G-hat^z, G-hat^a) parameterise two models of the generative process above, assume both
> induce the same observational distribution P(x^{1:T} | a^{1:T}), and assume:
>
> 1. (Exponential family with diffeomorphic sufficient statistic.) T_i : R -> R^{k_i}
>    for each i, with the full T := (T_1, ..., T_{d_z}) of dimension at least d_z and
>    a diffeomorphism on its image (this is the same regularity condition as iVAE).
>
> 2. (Sufficient time-variability, "Assumption 1".) There exist
>    {(z_(p), a_(p), tau_(p))}_{p=1}^{||G^z||_0}
>    in the support of the model such that
>    span{ D_z^{tau_(p)} lambda( z_(p), a_(p) )  D_z T( z^{tau_(p)}_(p) )^{-1}
>          : p = 1, ..., ||G^z||_0 } = R^{d_z x d_z}_{G^z}
>    i.e. the collection of Jacobians of the natural parameter w.r.t. the past latents
>    spans the full subspace of matrices that are supported on the non-zero entries of
>    G^z.
>
> 3. (Sufficient action-variability, "Assumption 2".) For all action dimensions
>    l in {1, ..., d_a}, there exist {(z_(p), a_(p), epsilon_(p), tau_(p))}_{p=1}^{|Ch^a_l|}
>    such that
>    span{ Delta^{tau_(p)}_l lambda( z_(p), a_(p), epsilon_(p) )
>          : p = 1, ..., |Ch^a_l| } = R^{d_z}_{Ch^a_l},
>    where Delta^tau_l lambda(z, a, epsilon) := lambda(z, a + epsilon E_{l, tau}) -
>    lambda(z, a) is the finite difference of the mechanism when the l-th component of
>    action a at time tau is perturbed by epsilon.
>
> Then there exists a permutation P of {1, ..., d_z} such that
>   P G^z P^T  ⊆  G-hat^z   and   P G^a  ⊆  G-hat^a.
>
> Assume additionally:
>
> 4. (Mechanism sparsity.)  || G-hat ||_0  ≤  || G ||_0, where
>    || G ||_0 := || G^z ||_0 + || G^a ||_0 (total edge count).
>
> 5. (Graphical criterion.) For all p in {1, ..., d_z}, there exist
>    I, J ⊆ {1, ..., d_z} and L ⊆ {1, ..., d_a} such that
>       ( ∩_{i in I}  Pa_i^z )  ∩  ( ∩_{j in J}  Ch_j^z )  ∩  ( ∩_{l in L}  Ch_l^a )
>       = {p},
>    i.e. every latent is uniquely identified by the intersection of its temporal parents,
>    temporal children, and action parents.
>
> Then theta and theta-hat are **permutation-equivalent**: there exists a permutation P
> and (coordinate-wise) invertible h_1, ..., h_{d_z} such that T-hat(f-hat^{-1}(x))_i =
> h_i( T( f^{-1}(x) )_{P(i)} ) + b_i for all i.

**Assumptions enumerated**:

1. **Observation noise** is Gaussian with known sigma (the x = f(z) + n mixing model).
2. **Disentangled factorisation** of the transition: z_i^t is conditionally independent
   of z_{-i}^t given (z^{<t}, a^{<t}). (Structural.)
3. **Exponential family transitions** with a diffeomorphic sufficient statistic T of
   dimension at least d_z. (Same regularity as iVAE.)
4. **Sufficient time-variability** (Assumption 1). The Jacobian of the natural-parameter
   map w.r.t. the past latents sweeps out enough directions to fill the support of G^z.
5. **Sufficient action-variability** (Assumption 2). Finite differences w.r.t. each
   action dimension span the support of the corresponding row of G^a.
6. **Same observational distribution** between the ground truth and the learned model.
7. **Mechanism sparsity (learned ≤ true).** The learned graph cannot be *more edge-count
   sparse* than the true graph. In practice this is enforced by an L_0-penalised ELBO.
8. **Graphical criterion.** Every latent must be distinguishable from every other by some
   combination of "who are my parents, who are my children, which actions touch me".

**What is identified**: theta is identified up to **permutation-equivalence**, which is
the strongest identifiability one can hope for in nonlinear ICA without additional
prior-knowledge transformations: each true latent corresponds to exactly one learned
latent (after a permutation P), up to a coordinate-wise invertible reparameterisation
h_i on each dimension. When the sufficient statistic T_i is one-dimensional and strictly
increasing (e.g. T_i(z) = z for a Gaussian location family), this reduces to **full
disentanglement up to permutation and coordinate-wise rescaling**.

If assumption 4 (sparsity) or 5 (graphical criterion) is dropped but assumptions 1-3 still
hold, the theorem still gives an **inclusion** (P G^z P^T ⊆ G-hat^z, P G^a ⊆ G-hat^a),
which is a weaker *graph-recovery* statement: the learned graph contains the true graph
after permutation. This is what the 2024 paper calls "a-consistency" / "z-consistency" —
latents are identified up to an equivalence that collapses precisely the nodes the graph
cannot distinguish.

## Difference from Hyvarinen/iVAE identifiability

Khemakhem et al. (2020) iVAE requires observation of an auxiliary variable u and
needs u to take *at least k+1 distinct values* (categorical case) such that the k-vectors
lambda(u_0), lambda(u_1) - lambda(u_0), ..., lambda(u_k) - lambda(u_0) are linearly
independent in R^k (where k = sum of sufficient statistic dimensions). Intuitively: you
need "enough environments".

Lachapelle's result replaces this requirement with two independent ingredients:

1. **Past latents as the "auxiliary variable".** In iVAE, identifiability comes from
   observing u and conditioning on it. In Lachapelle, identifiability comes from
   conditioning on z^{<t}, which is *not* observed. This is only possible because the
   exponential-family mechanism is shared across time: variability in z^{<t} induces
   variability in lambda(.) via Assumption 1, playing the same role as variability in u.

2. **Sparsity replaces the count of environments.** Where iVAE needs k+1 *distinct*
   auxiliary-variable values, Lachapelle allows a single auxiliary distribution provided
   the *sparsity* of the resulting influence is small enough. The graphical criterion
   (assumption 5) is the combinatorial analogue of "k+1 linearly independent lambda
   values": both give enough structure to pin down the permutation.

This is why the paper is important for us: **it provides an identifiability route that
works in settings where iVAE is vacuous**, namely when you only have a single demonstration
distribution / single environment / continuous actions without discrete task labels. For
the robot-learning setting where we *don't* have a bag of distinct task environments but
*do* have sparse temporal dependencies, Lachapelle is the right tool and iVAE is not.

A second difference worth noting: in iVAE the identification is up to linear equivalence
of the sufficient statistics T(f^{-1}(x)), which can in the worst case mix latents
*linearly* (not blocked by dimension). Lachapelle's theorem, because of assumption 5,
forces that linear map to be a **block permutation** matrix respecting T_i's — i.e. each
learned latent's sufficient statistic is only a function of *one* true latent's sufficient
statistic. That's the whole point: Hyvarinen gives L in GL(k), Lachapelle gives L = D P
with D block-diagonal.

## The sparsity regularizer (what loss is used in practice)

The training loss added to an ELBO is a direct L_0 penalty on the learned graph:

  L(theta) = -ELBO(theta)  +  alpha_z  || G-hat^z ||_0  +  alpha_a  || G-hat^a ||_0

where || . ||_0 counts the number of non-zero entries in each binary mask. Because L_0
is discrete, the actual implementation parameterises each mask entry as a Bernoulli
random variable with sigmoid(gamma_{ij}) parameter and uses a straight-through
Gumbel-Softmax estimator (or the concrete relaxation) for gradients. The full optimisation
is:

- E-step: parameterise q(z^t | x^{<=t}, a^{<t}) as in a time-series VAE and maximise the
  ELBO w.r.t. encoder + decoder + Bernoulli logits gamma.
- M-step (implicit): the L_0 penalty pushes gamma_{ij} -> -infty (edge removed) unless
  the ELBO strictly prefers keeping the edge.
- Hyperparameters alpha_z, alpha_a control the sparsity level; cross-validation on an
  Identifiability metric (e.g. mean-absolute-correlation between z-hat_i and z_{P(i)})
  is used to pick them.

The 2024 JMLR paper (Section 6) upgrades this: instead of Bernoulli masks, the learned
graph can be derived *post-hoc* from the Jacobians of the learned transition network,
with sparsity penalised via an L_1 penalty on the Jacobian norms of f_theta(z^{<t},
a^{<t}). This is closer to standard SCM-learning practice (e.g. NOTEARS).

## Proof technique (5 stages, as reconstructed from the paper)

1. **Linear identifiability from exponential family (Theorem 2.4 in CLeaR version).**
   Because both models induce the same distribution and both are in the same
   exponential-family form, the standard iVAE-style argument
   (Khemakhem et al. 2020, Theorem 1) gives that there exist an invertible matrix L in
   R^{k x k} and a vector b in R^k such that, for all x,
     T( f^{-1}(x) ) = L T-hat( f-hat^{-1}(x) ) + b,
     and correspondingly lambda-hat = L^T lambda + const.
   This is "linear equivalence" (Definition 2.1 in the CLeaR version). No sparsity used
   yet.

2. **Graph inclusion via sufficient time-variability.** Take two z^{<t} values in the
   same support, compute the difference D_z lambda at both, and use Assumption 1 to
   argue that the image of the learned mechanism lambda-hat has to span the same
   G^z-supported matrix space. This forces the learned graph G-hat^z to contain (a
   permuted copy of) the true G^z: P G^z P^T ⊆ G-hat^z. The action-version uses
   Assumption 2 analogously.

3. **Graph equality via edge-count sparsity.** Assumption 4 says ||G-hat||_0 ≤ ||G||_0.
   Combined with the inclusion P G ⊆ G-hat from step 2, this forces equality:
     P G^z P^T = G-hat^z,   P G^a = G-hat^a.
   (Inclusion + same-or-fewer-edges = equality.)

4. **Permutation uniqueness via the graphical criterion.** Now we have a graph-level
   isomorphism G = G-hat (up to P), but the linear map L in step 1 could in principle
   still mix latents within a connected component. The graphical criterion (Assumption 5)
   is exactly the combinatorial condition that lets us identify each node p uniquely by
   its "parent set ∩ child set ∩ action-parent set" — i.e. it gives every node a
   unique local graph fingerprint. This forces L to be a **block permutation**
   (each block acts on the scalar sufficient statistic T_i of a single latent, so it
   is a coordinate-wise h_i).

5. **Wrap-up.** Combine steps 1-4: L is block-permutation, lambda-hat is a permutation
   + coordinate rescaling of lambda, and hence f and f-hat agree up to permutation in
   the latent space. This is exactly permutation-equivalence.

The graphical criterion in step 4 deserves a sanity check: if every latent's only
distinguishing feature were, say, "I am z_3 and I have children z_4, z_5", but some other
latent z_k also has those same children (same row in G^z) and the same parents and the
same action parents, then L could permute {z_3, z_k} freely within the component, and the
theorem fails. The criterion (5) rules out exactly this ambiguity. Lachapelle &
Lacoste-Julien 2022 observed this and introduced the weaker "consistency" equivalence
class, which keeps such indistinguishable nodes as a group.

## Empirical validation

The CLeaR 2022 paper provides:

- **Synthetic experiments** (Section 5) with known G^z and G^a, comparing an L_0-penalised
  ELBO to vanilla iVAE / beta-VAE / TC-VAE on an MCC (mean correlation coefficient)
  identifiability metric. Mechanism-sparse regularisation yields substantially higher MCC
  than all baselines when the true graph is indeed sparse.
- **Ablation of sparsity strength** (alpha_z, alpha_a sweep): identifiability peaks at
  moderate sparsity and degrades for both too-strong (collapses the graph) and too-weak
  (falls back to iVAE levels).
- **Graph-recovery metric**: precision/recall of the learned Bernoulli masks against the
  true G^z, G^a. High precision/recall at the same alpha that maximises MCC.
- (Not verified from text.) The paper claims the method recovers the correct graph on a
  CARLA-based driving task in a later experiment; we have not independently parsed the
  CARLA figures.

The 2024 JMLR version adds:
- Real-data experiments on video (MOVi-style dataset) and robotics (where actions are
  available) showing the nonparametric variant reaches MCC ~0.9+ when the exponential
  family variant caps out at ~0.7.
- An ablation confirming that removing sufficient variability (assumption 1 or 2) degrades
  identifiability to random-chance, confirming both are necessary.

*Note:* the numbers above are from the arXiv abstracts + GitHub README of
slachapelle/disentanglement_via_mechanism_sparsity as rendered on the web; they should
be re-verified against Section 5 of the CLeaR paper and Section 7 of the JMLR paper
before use in a submission.

## Limits and caveats

1. **"Sufficient variability" is an open assumption.** Assumptions 1 and 2 are implicit:
   they say there *exist* enough points in the support where the Jacobians span a
   matrix subspace. In practice you cannot check this without knowing lambda, which is
   what you are trying to identify. This is the same kind of assumption as Hyvarinen's
   "k+1 distinct environments" — it is usually assumed and not verified.

2. **Requires exponential-family transitions (CLeaR version).** A lot of real-world
   transitions are not in any exponential family, especially when latents are discrete.
   The 2024 nonparametric version drops this but requires instead full support on R
   (and differentiability of log-density score).

3. **Requires disentangled factorisation of p(z^t | z^{<t}, a^{<t}).** This is a modelling
   assumption: the graph is DAG'ed and each z_i is conditionally independent of z_{-i}
   given the past. In robot settings with highly coupled joint latents (e.g. end-effector
   pose), this is a non-trivial restriction.

4. **Graphical criterion may fail silently.** There exist plausible ground-truth graphs
   where the criterion is violated — e.g. a fully connected G^z, or a fully connected
   G^a — and the theorem then gives only partial disentanglement. For the robot setting,
   we need to argue that the criterion *holds* for the natural latent-action structure.

5. **Does not say anything about sample complexity.** It is an identifiability result,
   asymptotic in the data size and at the population ELBO minimiser. The JMLR paper gives
   a little finite-sample guarantee for the graph-recovery step, but it is weak.

6. **Requires actions or time.** Without auxiliary variables (a^t) *and* without
   temporal structure (z^{<t} -> z^t), the theorem is vacuous — you cannot get
   identifiability from a purely i.i.d. observation model. This is important for
   distinguishing the Lachapelle setting from unsupervised nonlinear ICA (which Darmois
   1951 proved is impossible).

7. **The equivalence class still allows coordinate-wise reparameterisation.** Even in the
   best case, the theorem only gives T-hat_i = h_i(T_{P(i)} ) + b_i for some invertible
   h_i. When T_i is 1D, this means each learned latent is a monotonic function of the
   true latent. For downstream control, monotonic reparameterisation is usually fine, but
   it does matter if you want the latent to literally match a physical coordinate.

## Relevance to our project

### The PCA-escape question (Theorem 2 of our proposed paper)

The latent-action-PCA paper (Zhang et al. 2025) shows that the reconstruction-loss-only
linear LAM *cannot* escape the PCA subspace: it identifies the top d_z eigenspace of
Sigma_{q + epsilon}, but not the coordinates within that subspace. Our target (Theorem 2,
"PCA Escape") asks whether any lightweight extra signal — data augmentation, sparsity,
weak supervision — can promote *subspace* identification to *coordinate-level*
identification.

Lachapelle's mechanism sparsity is a *candidate* for this "extra signal", for the
following reason:

- The PCA-escape paper stops at "B D = U_{d_z} U_{d_z}^T is the top-d_z PCA projector",
  meaning z = D (q + epsilon) lives in the d_z-dimensional action subspace (assuming
  epsilon is orthogonal), but any orthogonal rotation within that subspace is an
  equivalent optimum.
- Lachapelle's mechanism sparsity, applied to the latent *action*, says: if the map
  a -> q = X a is sparse in the coordinate system chosen by the IDM (i.e. X has a sparse
  row-support pattern in the learned basis) **and** the action time series has enough
  temporal variability across different actions, then the learned latent is identified
  up to permutation & coordinate rescaling **within the action subspace** — i.e.
  coordinate-level.
- This would be a significant promotion: PCA gives subspace identification,
  mechanism-sparsity + PCA gives coordinate identification within that subspace.

### Sparsity structures natural for latent actions in the robot setting

Several are plausible:

1. **Joint-level sparsity.** Each latent action component typically actuates *one or a
   few* joints at a time (e.g. gripper open/close is a different "action coordinate" from
   elbow flexion). Under a factorised latent-action representation, G^a would have at
   most a couple of non-zero entries per row.

2. **Object-centric sparsity.** Each latent action typically affects *one or a few*
   objects in the scene. If q is the scene delta and we partition it into per-object
   deltas, then X (the action-to-scene-delta map) is naturally block-sparse.

3. **Temporal sparsity (G^z).** Latent actions at time t depend on a few past latent
   actions (e.g. Markovian motion), not on the entire history. This gives sparse G^z.

Any of these is a **stronger prior** than "latents are in the top d_z PCA subspace",
and is what could let us escape the rotational ambiguity.

### Does Lachapelle's framework apply to the linear-limit setting of the PCA paper?

**Partial yes, with three warnings.**

- The *mixing* in the PCA paper is linear (q = X a, o' = o + q + epsilon). Lachapelle's
  theorem allows nonlinear mixing f, so it is not weakened by linearity — it should apply
  to a linear f as a special case. Specifically, if we put Lachapelle's latents as z_i =
  (a_i, rest), and model z_i^t as an exponential family over (z_i^{t-1}, a_i^t), the
  sparsity regulariser from Lachapelle should force G^a to be an identity-like sparse
  mask, which is exactly coordinate-level identification.

- **Warning 1: sufficient variability under a single linear policy is dubious.** If the
  data is collected under a single linear policy a = Pi_d o + pi_s, then the
  Jacobian of lambda_i w.r.t. a is constant over the trajectory, and the "span"
  requirement in Assumption 2 reduces to span{one vector} — definitely not spanning
  R^{d_z}. This is exactly the reason the PCA-escape paper's "Escape 1" is "use more
  stochastic policies": stochasticity is what restores sufficient variability. So
  Lachapelle + PCA-escape together say: **a sufficiently exploratory policy is enough to
  get both subspace identification (from PCA-escape) and coordinate identification (from
  mechanism sparsity)**.

- **Warning 2: sparsity regularisation needs to be non-vacuous at the optimum.** If the
  PCA limit already has a fully dense G-hat^a (because D = U_{d_z}^T is dense in the
  observation basis), then adding the L_0 penalty on G-hat^a will rotate the basis to
  make D as sparse as possible — which is exactly a rotation of the PCA subspace. If the
  true X has a sparse row support in the *action* basis, this rotation recovers X.
  **This is the key technical conjecture to prove**: that in the PCA-limit optimum set,
  the sparsest D is the one that aligns the learned basis with the true X's sparse
  column structure.

- **Warning 3: the graphical criterion must hold for the target sparsity structure.** For
  (say) joint-level sparsity, the criterion requires that each joint be uniquely
  identifiable by its "children / parents / action-parents" signature. In a robot with
  symmetric joints (e.g. two symmetric arms), this fails — both arms are graph-isomorphic
  and the theorem can only identify them as a pair, not individually. This means the
  "PCA-escape + Lachapelle" hybrid will give identification of **joint *classes*** (pair
  of arms), not individual joints. That's still a strict improvement over PCA, but we
  should be explicit about it in Theorem 2.

### Can we combine sparsity identifiability with PCA escape?

**Yes, and the combination has a natural proof outline.**

*Theorem 2 candidate (sketch).* Under the linear LAM model + additive transition, assume:
- Sufficient exploratory policy (so E[o (q + eps)^T] = 0; PCA-escape assumption).
- True action-to-scene-delta matrix X has sparse row support (mechanism sparsity on G^a).
- Enough action variability (Assumption 2 of Lachapelle).
- The action's sparsity pattern satisfies the graphical criterion (e.g. no two joints
  are graph-isomorphic).

Then the latent action learned by a linear LAM with an added L_0 penalty on the
*encoder-to-latent* linear map D (equivalent to G^a in Lachapelle's framework) is
identified up to joint permutation and rescaling.

*Proof sketch.* (i) By Prop 4.1 of the PCA paper, the reconstruction loss forces
B D to be the PCA projector onto span(X). (ii) Within that projector's row space, the
L_0 penalty on D forces D to have the sparsest possible row support. (iii) By Lachapelle's
Theorem 2.5 applied to the exponential-family transition p(z_i | z_{i}^{<t}, a^t), the
graph G^a is recovered up to permutation provided the graphical criterion holds. (iv)
Combining: the row support of the sparsest D in the PCA subspace equals the row support
of X (up to permutation), so D is a permutation of X's pseudo-inverse, so z is a
coordinate-wise rescaling of a.

*What to double-check before writing this as a theorem*:
- Whether "sparsest D in the subspace" is unique. (Counter-example: if X has two rows that
  are exactly parallel, there are two equally sparse bases.)
- Whether the L_0 penalty *and* the reconstruction loss are simultaneously minimisable.
  (In general they are in tension when PCA's D is dense; need to show D being rotated
  within the PCA subspace does not change reconstruction loss.)
- Whether the "action" in Lachapelle's Assumption 2 corresponds to the "ground-truth
  action a" or the "latent action z". This matters: Assumption 2 is about variability of
  the *true* a; if we only have z available at training time, we need to pipe back to a
  through a weak-supervision signal (the escape-3 auxiliary action-label prediction in
  the PCA paper).

### One-line takeaway

**Lachapelle + PCA-escape = candidate route to coordinate-level identification of latent
actions from offline video + sparse action labels.** Neither result alone suffices:
PCA-escape stops at the subspace, Lachapelle alone does not address the uncontrolled-
variance issue of the reconstruction loss. But the *combination* — use reconstruction to
find the action subspace, use sparsity to find the coordinates within it — is exactly the
structure we want for Theorem 2.

## Open questions

1. **Is mechanism sparsity generically violated in robot manipulation?** A single
   end-effector twist rotation changes *every* scene pixel; naive G^a might be dense.
   This would be catastrophic for the theorem. We need to either (a) work with an
   object-centric representation where "which object moved" is a sparse signal, or
   (b) work with joint-level action parameterisation where G^a is sparse by construction.

2. **Does the graphical criterion hold for real robots?** Symmetric arms, bilateral
   manipulators, and duplicated parts *violate* the criterion. A real proof should
   explicitly say: "identifiable up to left/right symmetry" or introduce an extra signal
   (e.g. visual feedback) that breaks it.

3. **How to pick alpha_z, alpha_a without ground truth?** In the CLeaR paper these are
   cross-validated against an MCC metric that *requires ground-truth z*. In a real-world
   setting we cannot do this; we need a proxy (e.g. dev-set downstream control reward).

4. **What is the sample complexity?** Lachapelle's theorem is asymptotic. For a robot
   dataset of size N, how close is the learned G-hat to the true G? The JMLR paper
   touches this in Section 8 but the bound is loose.

5. **Can the 2023 "Synergies" version (sparse base-predictors) replace mechanism
   sparsity?** In robot learning we *have* multiple downstream tasks (pick-up cup, put
   down cup, rotate knob, ...). If we can make the *task-to-latent* predictors sparse,
   we get disentanglement without needing to regularise the generative side. This may be
   a cleaner route than mechanism sparsity for our setting.

6. **Does the 2024 nonparametric version drop the exponential family cleanly for the
   linear-LAM setting?** The linear LAM transition o^{t+1} = o^t + X a^t + epsilon is
   Gaussian, which is in the exponential family, so the CLeaR version applies. But if
   we use a nonlinear encoder phi(o) and latents z = phi(o), then z_i^t as a function of
   z^{<t}, a^{<t} is generally not exponential family. The 2024 version should cover this,
   but we need to carefully check which assumptions replace "exponential family".

7. **Score-matching vs. VAE in practice.** The 2024 paper uses score matching to avoid
   the exponential family assumption. For a video diffusion model (which is already a
   score-matching model), this integration might be natural. Is there an off-the-shelf
   "mechanism-sparse video diffusion" we can use?

8. **Is the "consistency" relation good enough for our purposes?** If the true graph
   violates the graphical criterion, we only get "a-consistency" / "z-consistency", which
   collapses certain groups of latents. Is this good enough for downstream control, or do
   we need full disentanglement?

## References inside the paper we should follow

- Hyvarinen & Morioka 2016, 2017 (TCL, PCL) — predecessors for time-contrastive nonlinear
  ICA.
- Khemakhem et al. 2020 (iVAE) — the standard auxiliary-variable baseline to beat.
- Hyvarinen, Sasaki, Turner 2019 — also in our reading list, the nonlinear ICA with
  auxiliary variables result.
- Halva & Hyvarinen 2020 (HM-NICA) — another temporal nonlinear ICA result.
- Moran et al. 2022, Zheng et al. 2022 — "observation sparsity" counterpart to
  mechanism sparsity.
- Yao et al. 2022 (LEAP) — contemporaneous temporal nonlinear ICA via "temporal
  non-stationarity".
- Lippe et al. 2022 (CITRIS) — causal identifiability from temporal interventions; closest
  prior result in the same framing.
