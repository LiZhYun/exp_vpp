---
paper: "What Do Latent Action Models Actually Learn?"
title: "What Do Latent Action Models Actually Learn?"
authors: "Chuheng Zhang, Tim Pearce, Pushi Zhang, Kaixin Wang, Xiaoyu Chen, Wei Shen, Li Zhao, Jiang Bian"
affiliations: "Microsoft Research; Tsinghua University; Independent Researcher"
year: 2025
venue: "NeurIPS 2025 (39th Conference on Neural Information Processing Systems)"
url: "arXiv:2506.15691v3 [cs.LG] 12 Nov 2025"
arxiv_id: "2506.15691"
verified: yes
pages: 16
pdf_path: "/home/zhiyuan/.claude/projects/-home-zhiyuan-Codes-video-prediction-policy/cbdbab8b-3abe-4717-b893-69890a5c9d3c/tool-results/webfetch-1775918164601-1rgq1c.pdf"
extracted_text_path: "/tmp/latent_action_pca.txt"
---

# What Do Latent Action Models Actually Learn? (2025)

## Summary in 3 sentences

The paper introduces "linear LAM", an analytically tractable linearisation of the
inverse-dynamics / forward-dynamics (IDM/FDM) auto-encoder architecture that underlies
modern latent-action-model (LAM) pretraining methods (LAPO, LAPA, Genie, IGOR, Moto,
AdaWorld, Go-1, GR00T-N1). Under the assumption that controllable changes and exogenous
noise are both uncorrelated with the base observation, the paper proves (Proposition 4.1)
that the linear-LAM reconstruction loss reduces *exactly* to PCA on the mixture q + epsilon
of controllable changes and noise, so the learned latent indiscriminately captures the
top-dz directions of variance regardless of whether that variance comes from real actions
or from distractors. The paper then analyses three prescriptions — higher-entropy data
collection policies, data augmentation (Proposition 4.3), and auxiliary action-label
prediction (Proposition 4.4) — showing each provably removes information about the
observation or the noise from the latent and, in the high-supervision limit, yields a
perfect LAM.

## The latent action pretraining setting

**Why it matters.** Action-labeled robot data is expensive; unlabeled videos are abundant.
LAMs try to *infer* action-relevant latents z from pairs (o, o') of consecutive
observations, then use z as pseudo-action labels to pre-train a policy
pi_latent(z | o). A small labeled set is later used to learn a mapping from z to real
actions (or to fine-tune the policy on real actions). This has been applied in 2D video
games, robotic manipulation, and broadcast tennis footage.

**The generic LAM architecture (Sec. 3.1, Eq. 1).**
The two building blocks are an inverse dynamics model (IDM) and a forward dynamics
model (FDM), connected by a bottlenecked latent z:
- z = psi_IDM(o, o')   — IDM sees (o, o')
- o-hat' = psi_FDM(o, z) — FDM predicts o' from (o, z)
- Training loss: L = min_{psi_IDM, psi_FDM} E_D [ || o-hat' - o' ||_2^2 ]
The bottleneck (smaller dim than o, often vector quantisation) is intended to force z to
carry only "action-relevant" information and not a direct copy of o'.

**Methods explicitly listed as instances of this template (Sec. 1, Sec. 2, Fig. 1):**
- Rybkin et al. 2018 (original LAM)
- Menapace et al. 2021 (playable video generation)
- ILPO (Edwards et al. 2019)
- FICC (Ye et al. 2022)
- LAPO (Schmidt & Jiang 2023) — "forms the template of the modern LAM"
- Genie (Bruce et al. 2024)
- LAPA (Ye et al. 2024)
- Moto (Chen et al. 2024c)
- IGOR (Chen et al. 2024b)
- AdaWorld (Gao et al. 2025)
- Go-1 / AgiBot-World 2025
- GR00T N1 (NVIDIA 2025)
- Video Creation by Demonstration (Sun et al. 2024)
- DynaMo (Cui et al. 2025)

**Caveat on the caller's list.** The caller's prompt mentioned "LAPA, Genie, ConLA,
DreamDojo, LAWM, JALA, Motus, CLAP". The paper explicitly names LAPA, Genie, LAPO, IGOR,
Moto, AdaWorld, Go-1, GR00T-N1, FICC, ILPO, but I find **no mention of** ConLA,
DreamDojo, LAWM, JALA, Motus, or CLAP in the paper text. (Caller should verify whether
those are the same methods under different names; this note records only what the
paper actually discusses.)

**Two downstream use cases identified by the paper (Sec. 3.1):**
1. z as inputs to a world model T-hat(o' | o, z) for frame generation.
2. z as targets in a latent BC / pretraining loss for a policy pi_latent(z | o),
   later mapped or fine-tuned to real actions.

**The Hope stated verbatim from LAPO (quoted by this paper):** "our hypothesis is ...
[this] may allow us to learn a latent action representation with a structure closely
corresponding to the true action space".

**The paper's formal goal for the latent (Eq. 5):**
LAM Objective := max_z [ I(z; a) - I(z; epsilon) - I(z; o) ]
i.e. maximise information about the true action, minimise information about exogenous
noise and about the base observation.

## The linear model of training dynamics (Sec. 3.2)

**Generative process (Controlled Markov Process).**
- Observation o in R^{d_o} (vector observation, possibly a pretrained image embedding).
- Action a in R^{d_a} with d_a << d_o.
- Controllable change: q = X a, where X in R^{d_o x d_a} is the action-effect matrix.
- Exogenous noise: epsilon in R^{d_o} (i.i.d. or from an "other agent" with
  epsilon = Y b).
- Transition: **o' = o + q + epsilon**. This additive form is the critical
  assumption.

**Linear LAM model (Eq. 2–3).**
- IDM: z = psi_IDM^Linear(o, o') := C o + D o'      (C, D in R^{d_z x d_o})
- FDM: o-hat' = psi_FDM^Linear(o, z) := A o + B z = A o + B (C o + D o')
       (A in R^{d_o x d_o}, B in R^{d_o x d_z})
- Bottleneck is implemented as d_z << d_o (continuous dimension bottleneck
  instead of VQ).
- Training loss (Eq. 4): **L(A, B, C, D) = E [ || o-hat'_i - o'_i ||_2^2 ]**.

**Why this is (arguably) the right abstraction.** Appendix A lists the gap between
linear LAM and practical LAM and argues:
- Function approximation: linear layers replace deep nets, but linear LAM is still
  compatible with a *pretrained nonlinear image encoder* upstream of o (matching common
  practice in DynaMo, IGOR).
- Bottleneck: the linear dimension d_z is the information-theoretic analogue of VQ
  with codebook size exp(d_z) in bits.
- Additive dynamics: "the simplest combination" capturing q and epsilon, chosen so that
  controllable and exogenous changes remain separable and identifiable in principle.
- Noise: still permits structured noise (correlated with o, or "other agents").

**LLO (Linear LAM Objective), Eq. 6.** To evaluate how well z captures a, epsilon, and o,
the paper freezes the trained LAM, fits three linear predictors z -> q-hat, z -> eps-hat,
z -> o-hat, and defines

LLO := max_z -( ||q-hat - q||^2 / Var(q) + ||eps-hat - eps||^2 / Var(eps)
               + ||o-hat - o||^2 / Var(o) )

The optimum is 0 + 1 + 1 = 2 (z predicts q perfectly; carries no info about epsilon or o).
LLO is a bounded proxy for the mutual-information LAM Objective (5), motivated by the
Gaussian MI identity I(x; y) = -1/2 log( ||y-hat - y||^2 / Var(y) ).

## The PCA limit theorem

**Proposition 4.1 (Linear LAM is PCA), verbatim:**
> *Under the linear LAM model and setup defined in Section 3.2, and additionally assuming
> E[o (q + epsilon)^T] = 0, the objective of linear LAM is equivalent to performing PCA
> on a mixture of controllable changes q and exogenous noise epsilon,*
>
>   L = E [ || (B D - I)(q + epsilon) ||_2^2 ]    (Eq. 7)
>
> *Note, BD is a low-rank matrix to capture the main components of q + epsilon.*

**Proposition 4.2 (Linear LAM tries to capture q + epsilon), verbatim:**
> *Denote the covariance matrix of q + epsilon as Sigma_{q+eps} = E[(q+eps)(q+eps)^T] and
> its eigenvalue decomposition Sigma_{q+eps} = U Lambda U^T with eigenvalues
> lambda_1 >= lambda_2 >= ... >= lambda_{d_o}. Under the same conditions of
> Proposition 4.1, L is optimized when*
>   1. *B = U_{d_z} spans the subspace of the top d_z principal components of
>      Sigma_{q+eps} where U_{d_z} contains the first d_z columns of U;*
>   2. *D = U_{d_z}^T such that the reconstruction BD(q+eps) = U_{d_z} U_{d_z}^T (q+eps)
>      projects q + eps onto the subspace spanned by U_{d_z}.*
> *The minimum loss is given by the sum of the eigenvalues corresponding to the discarded
> principal components L* = sum_{i=d_z+1}^{d_o} lambda_i.*

This is explicitly flagged as **equivalent to the Eckart-Young-Mirsky theorem** for low-rank
matrix approximation.

**Assumptions enumerated (minimal set for Proposition 4.1):**
1. Linear IDM/FDM architecture as in Eq. 2–3.
2. Additive transition dynamics o' = o + q + epsilon with q = X a.
3. Squared-error reconstruction loss Eq. 4.
4. **E[o (q + epsilon)^T] = 0**: the observation is uncorrelated with the controllable
   change and with the exogenous noise.
5. Global optimum of the reconstruction loss (the paper analyses the minimiser, not
   training dynamics).
6. (Implicit) q and epsilon have finite second moments; Sigma_{q+eps} exists.
7. Action dimension d_a and observation dimension d_o satisfy d_a << d_o, but d_z is a
   free parameter controlled by the designer.

**Why the observation term drops out (Appendix C.1).**
Expanding the loss gives three terms:
- || (A + BC + BD - I) o ||^2
- || (BD - I)(q + eps) ||^2
- cross term: 2 Tr[(A + BC + BD - I) o (q + eps)^T (BD - I)]

Under assumption (4) the cross term's expectation is zero. The first term is zeroed by
choosing A = I - B(C + D) (A has full rank d_o, while B(C+D) has rank at most d_z, so
this is attainable). All that remains is the second term, which is exactly the rank-d_z
approximation problem solved by PCA.

**What is proved.**
- *Every* optimum of the linear-LAM reconstruction loss (under the uncorrelated-observation
  assumption) is characterised by: BD is the rank-d_z projector onto the top-d_z
  eigenvectors of the covariance of (q + epsilon).
- The learned latent subspace **cannot distinguish** variance that comes from
  controllable changes from variance that comes from exogenous noise — it only sees the
  spectrum of q + epsilon.
- Corollary case analyses (Sec. 4.1):
  - **Case 1 (epsilon = 0, d_z >= d_a):** the latent perfectly recovers the action
    subspace (subspace spanned by columns of X), L* = 0, LLO optimal. This is the "ideal"
    case that motivates LAM in the first place.
  - **Case 2 (epsilon is i.i.d. isotropic, E[eps eps^T] = sigma^2 I):** the top
    eigenvectors remain U_0 (from Sigma_q); the latent still recovers the action
    subspace, but the loss floor rises by the sum of discarded eigenvalues. Linear LAM
    is robust up to about sigma_iid ~ 0.5 when q has unit variance (Fig. 3 middle).
  - **Case 3 (epsilon = Y b, structured "other-agent" noise):** when the variance of
    epsilon exceeds that of q (e.g. sigma_exo = 2 vs sigma_q = 1), linear LAM fits the
    noise first; no choice of d_z recovers a. When Y is not orthogonal to X, the FDM
    parameter B is *contaminated* by exogenous directions.

**The over-parameterisation issue (Sec. 4.1, critical sub-result).**
Because A is d_o-dimensional while BD is rank-d_z, there is a one-parameter family of
solutions:
- z = (q + eps) + alpha o,     A = (1 - alpha) I,     for any alpha in R,
all attaining the same reconstruction loss. So in the vanilla setting **even the PCA
limit is not unique**; the latent can leak arbitrary information about o without
affecting training loss. This is fixed by data augmentation (Prop. 4.3).

## Why this is a critique of the field

The paper's own framing (Sec. 1, Sec. 6) is careful: it does NOT say "all LAM work is
a reinvention of PCA" in that provocative form. What it says is:

1. Under the linearisation, **the reconstruction loss alone cannot distinguish q from
   any exogenous noise direction with comparable or larger variance**. The hope that
   the IDM/FDM bottleneck would automatically isolate controllable structure is
   unsubstantiated.
2. The bottleneck does *not* target actions; it targets the top d_z variance directions.
3. In "Case 3" (other-agent / background noise), the LAM's latents will *primarily*
   encode distractors whenever the distractors cause more pixel change than the controllable
   action. This is consistent with the empirical observations of Nikulin et al. (2025).
4. Until extra signal is introduced (via data policy, augmentation, or auxiliary action
   labels), **the LAM objective has no mechanism to prefer action-causal variance over
   noise-causal variance**.

So the critique is: *without extra structure, the modern LAM recipe is exactly PCA on
frame deltas* — and PCA on frame deltas is agnostic to the causal origin of those deltas.

## The escape conditions

The paper gives three prescriptions, each with a proposition:

### Escape 1: High-randomness data collection (Sec. 4.2)

**Setting:** data is generated by a linear policy a = Pi_d o + pi_s (deterministic part +
stochastic part), inducing E[o a^T] != 0 and hence E[o q^T] != 0.

**Key result (Eq. 9).** With observation-action correlation the optimal A becomes
A = I - (BC + BD) - Sigma_o Pi_d^T X^T (BD - I)^T Sigma_o^{-1}.
The extra term says A *absorbs* the deterministic part of the policy o -> q directly,
leaving the latent z free to carry noise. Intuitively: if action a* is always taken at
observation o*, the FDM learns the mapping o* -> o'* and there is no need for z to carry
a at all.

**Prescription:** use data collected under **more stochastic** policies (or inject
randomisation). Expert teleoperation trajectories are *worst-case* for LAM learning.
Fig. 6 (left) shows LLO degrading monotonically as the policy interpolates from random
to deterministic.

**Escape logic:** breaking the o-a correlation restores the assumption
E[o (q + eps)^T] = 0 of Proposition 4.1, and in that regime the controllable directions
are at least identifiable up to an orthogonal rotation (the PCA subspace).

### Escape 2: Data augmentation (Sec. 4.3)

**Augmentation scheme (Eq. 10–11):** define an additive augmentation operator
Aug_i[o] := o + kappa_i. Apply *independent* augmentations to the IDM input pair and
to the FDM/reconstruction target:
- z = C(o + kappa_1) + D(o' + kappa_1)
- o-hat' = A(o + kappa_2) + B z

That is, kappa_1 is shared between the two IDM inputs (so o' - o is preserved inside the
IDM), and kappa_2 is the *different* random vector used by the FDM and reconstruction
target. This is the linearised version of IGOR's "two random crops" scheme and the
"single action-preserving crop" scheme of Sun et al. 2024.

**Proposition 4.3 (Data augmentation addresses over-parameterization), verbatim:**
> *With data augmentation, ... and assuming E[o(q + eps)^T] = 0, optimizing the loss
> defined in (1) results in A = I and C + D = 0.*

**Why this helps.** Expanding the augmented loss (Eq. 25) gives four terms: the original
PCA term || (BD - I)(q + eps) ||^2, the observation term || (A + BC + BD - I) o ||^2,
**plus** two new penalties || B(C + D) kappa_1 ||^2 and || (I - A) kappa_2 ||^2. The
latter two are uniquely minimised at A = I and C + D = 0, which kills the over-
parameterisation of Section 4.1 and forces

   z = -D(o + kappa_1) + D(o + q + eps + kappa_1) = D(q + eps)

so z now depends **only** on (q + eps), never on o (or kappa). This makes the latent's
semantic meaning *consistent across observations* (e.g. "no change" has the same latent
value everywhere). In information-theoretic terms this explicitly minimises I(z; o)
in the original objective (5).

**Limitations.** This does NOT remove the q/eps confusion in Cases 2–3. Data augmentation
addresses I(z; o) only; PCA on q + eps still operates on the top eigenvectors regardless
of whether those come from q or from eps.

### Escape 3: Auxiliary action prediction on labeled subset (Sec. 4.4)

**Setting:** there is a small labeled subset D_a with action labels. Add a linear head
E z -> a-hat on the latent and define the combined loss
**L_a := E_D || o-hat' - o' ||^2  +  lambda E_{D_a} || a-hat - a ||^2**,
where lambda ~ |D_a| / |D| (e.g. 1%).

**Proposition 4.4 (Action prediction can denoise), verbatim:**
> *Following the conditions in Proposition 4.3 and assuming E[q^T epsilon] = 0 and
> d_z >= d_a, optimizing L_a biases the encoder parameter perpendicular to the noise.
> For an artificial case where lambda -> +infinity, we obtain perfect LAM with
> D epsilon = 0 and B z = q.*

**Assumptions needed on top of Prop 4.3:**
- q and eps independent (equivalently, columns of X orthogonal to columns of Y).
- Latent capacity d_z >= d_a.
- Same-distribution labeled and unlabeled data (or at least D_a samples D).

**Sketch from Appendix C.3.** After Prop 4.3 we already have A = I, C = -D. Decompose
X = U Sigma V^T. The construction D = [U^T; 0], B = [U, *], E = [V Sigma^{-1}, *]
zeroes the third and fourth terms of L_a (because eps^T X = 0 implies D eps = U^T eps = 0
and E D X = I_{d_a}) and makes B z = B D q = U U^T q = q. The minimiser satisfies
Bz = q and Dε = 0 — i.e. a "perfect LAM" in the lambda -> infinity limit.

**Why even 1% works.** Any positive lambda biases the spectrum of the combined loss so
that directions aligned with X are preferred over directions aligned with Y (or any
other exogenous direction orthogonal to X). Fig. 6 (right) shows that this is enough to
rescue LAM under high noise (sigma_exo = 2.0) where vanilla LAM failed.

**Limitations.** Requires orthogonality of action effect and noise effect (X⊥Y). If the
"other agent" acts in directions correlated with X, even action-label supervision cannot
perfectly denoise the latent — the theorem does not cover this case.

### Summary table of escapes

| Escape                 | Fixes                         | Prop.  | Assumptions beyond Sec. 3.2                             |
|------------------------|-------------------------------|--------|---------------------------------------------------------|
| Random data policy     | o-(q+eps) correlation         | Eq. 9  | a = Pi_d o + pi_s, Pi_d small                            |
| Data augmentation      | Over-parameterisation / I(z;o)| 4.3    | E[o(q+eps)^T]=0, independent kappa_1, kappa_2            |
| Auxiliary action head  | I(z;eps) (noise leakage)      | 4.4    | + E[q^T eps]=0, X⊥Y, d_z >= d_a, non-trivial lambda > 0  |

## Methods analysed

Because the analysis uses a *single* linearisation of the generic IDM/FDM auto-encoder,
**all methods that fit that template map onto the same linear LAM**, and therefore all
collapse onto PCA on (q + eps) in the linear limit. The paper claims linear LAM captures
the "essence" of each of the following (Fig. 1 makes the correspondence graphically):

| Method                         | What linear LAM predicts it converges to      |
|--------------------------------|-----------------------------------------------|
| LAPO (Schmidt & Jiang 2023)    | PCA on q + eps; template modern LAM           |
| LAPA (Ye et al. 2024)          | PCA on q + eps (VQ bottleneck, but same loss) |
| Genie (Bruce et al. 2024)      | PCA on q + eps (discrete bottleneck)           |
| IGOR (Chen et al. 2024b)       | PCA on q + eps + data-aug -> A=I, C=-D        |
| Moto (Chen et al. 2024c)       | PCA on q + eps                                 |
| AdaWorld (Gao et al. 2025)     | PCA on q + eps                                 |
| Go-1 (AgiBot-World 2025)       | PCA on q + eps                                 |
| GR00T N1 (NVIDIA 2025)         | PCA on q + eps                                 |
| FICC (Ye et al. 2022)          | PCA on q + eps                                 |
| ILPO (Edwards et al. 2019)     | PCA on q + eps (plus policy co-training)      |
| Menapace et al. 2021           | PCA on q + eps (discrete + variability embed.)|
| DynaMo (Cui et al. 2025)       | PCA on q + eps                                 |
| Sun et al. 2024 (VCD)          | PCA on q + eps + IDM-only crop ~ Escape 2     |

Notes: the paper does *not* individually prove a theorem for each of these methods —
it argues that the *architecture* (IDM + FDM + bottleneck + reconstruction loss) of each
is mirrored by linear LAM, and hence the PCA characterisation transfers in the linear
limit.

## Empirical validation

**Section 5: 4x4 grid-world beyond-linear experiment.**
- Input: 4x4 images.
- Top 3x4 rows: a square that moves under 5 controllable actions (up/down/left/right/stay).
- Bottom 1x4 row: Bernoulli(0.5) noise, scaled by intensity in {0, 1.0, 2.0}.
- IDM: small CNN. FDM: UNet. Bottleneck: VQ with codebook size 5.
- Metrics: controllable loss (lower => more action info in latent), stochastic loss
  (higher => less noise info in latent).
- Training: Adam, 16 000 updates, 5 seeds.

**Results (Table 1).**
- **Noise scaling (Sec 4.1 prediction).** As noise goes none -> low -> high, controllable
  loss climbs (0.624 -> 0.781 -> 1.046) and stochastic loss drops (- -> 0.739 -> 0.607).
  The latent's attention shifts from action to noise exactly as the PCA theorem predicts.
- **Policy randomness (Sec 4.2 prediction).** Uniform vs correlated "snaking" policy:
  controllable loss jumps 0.781 -> 1.997; stochastic loss drops 0.739 -> 0.599. A
  deterministic expert policy nearly destroys action recovery.
- **Data augmentation (Sec 4.3 prediction).** Random horizontal shift with periodic
  padding: controllable loss 0.781 -> 0.415; stochastic loss 0.739 -> 0.898. A
  ~2x improvement.
- **Auxiliary action prediction at lambda = 1% (Sec 4.4 prediction).** Controllable loss
  0.781 -> 0.295; stochastic loss 0.739 -> 0.986. 1% of labels essentially saturate the
  metric.

All four predictions of the linear-LAM analysis hold qualitatively (and roughly
quantitatively) in the non-linear VQ setting.

**Section 4 linear simulations.** Figures 3 and 6 also show LLO under the linear model
with controlled noise types and data-collection policies; these are sanity checks that
numerically verify Propositions 4.1–4.4. Details in Appendix B: d_o = 128, d_a = d_b = 8,
Gaussian o, X a random orthogonal matrix, trained with Adam for 4k steps.

## What the theorem does NOT prove

1. **Only linear architectures.** The theorem is exact only for the linear LAM model
   in Sec. 3.2. The non-linear grid-world experiment shows the conclusions "still hold",
   but there is no formal transfer-to-nonlinear result. It remains possible that very
   expressive nonlinearities do something qualitatively different (though the empirical
   evidence suggests otherwise).
2. **Global optima only.** Everything is proved about the minimiser of the reconstruction
   loss. Training dynamics, implicit regularisation from SGD, optimizer choice, learning-
   rate schedule, etc. are not modelled.
3. **Identifiability within the subspace is open.** PCA recovers the top-d_z subspace
   up to an *orthogonal rotation*. Even in the ideal Case 1 (eps = 0), the paper only
   shows that column-space(B) = column-space(X); it does NOT claim coordinate-wise
   identifiability of individual action components a_1, ..., a_{d_a}.
4. **Gaussian MI approximation in LLO.** The metric treats all variables as jointly
   Gaussian for its linear-regression probe. This is fine for Gaussian o, a but does
   not port directly to highly non-Gaussian image latents.
5. **Independence assumptions.** Propositions 4.1 and 4.3 require E[o(q+eps)^T] = 0;
   Prop. 4.4 additionally requires E[q^T eps] = 0 and X⊥Y. Realistic robotic datasets
   violate some of these (e.g. camera motion is both observation and action).
6. **Additive transition.** o' = o + q + eps is restrictive. Nonlinear transitions
   (rigid-body rotations, articulated kinematics) are outside the model.
7. **No embodiment / cross-embodiment transfer.** The paper's linear model has a single
   (X, Y) pair; there is no theory for how the PCA-subspace aligns across *different*
   embodiments or tasks. This is a clean gap for our project (see below).
8. **No sparsity, independence, or multi-view assumptions.** The paper does not connect
   to the nonlinear ICA / identifiability literature; its "escape" theorems are pure
   linear-algebra, not identifiability statements in the Hyvarinen / iVAE sense.
9. **Only reconstruction loss.** Variants that add GAN-style adversarial losses,
   contrastive losses, or denoising-diffusion losses are not covered.

## Implications for the field

The paper's own recommendations (Sec. 4 and Sec. 6 read as a practitioner's checklist):

1. **Stop assuming the IDM/FDM bottleneck does identifiability work.** It does not;
   it only enforces low rank. LAM is PCA in disguise.
2. **Do not train on expert-teleoperated data without randomisation.** Determinism
   poisons the latent. Inject randomness or mix with exploration data.
3. **Reduce exogenous variance at the source.** Stabilise camera, clean backgrounds,
   filter clips where distractors dominate.
4. **Adopt a shared augmentation of IDM inputs (and an independent FDM augmentation).**
   This provably kills the over-parameterisation leak of I(z; o).
5. **Use any labeled actions you have.** Even 1% of labels with a linear action head
   de-noises the latent in realistic settings. The paper positions this as a
   semi-supervised regularisation, not a supervised mode.

The implicit strategic message: **the last 18 months of latent-action pretraining have
been implicitly engineering data and augmentation so that PCA on frame deltas happens
to recover action-relevant subspaces**. When that engineering fails (distractors,
deterministic data, weak augmentation), so does the LAM. The paper does NOT claim the
field is "reinventing PCA pointlessly" — it claims the field is implicitly *relying on
PCA assumptions* and should own that explicitly.

## Connection to identifiability literature

**What the paper cites.** Only classical PCA / matrix-approximation results:
Eckart–Young–Mirsky 1936, Anderson 1963, Johnstone 2001, Golub & Van Loan 2013. And
empirical LAM works (Nikulin 2025, LAPO, LAPA, Genie, IGOR, etc.).

**What the paper does NOT cite.** No references to:
- Hyvarinen nonlinear ICA (2016, 2017, 2019)
- iVAE / Khemakhem et al. (AISTATS 2020)
- Lachapelle et al. "sparse mechanism" identifiability
- Yao et al. multi-view CRL (ICLR 2024, 2025)
- PCL / TCL / GCL identifiability
- Causal representation learning in general
- ICA in RL (Kim et al., Ahuja et al.)

This is a *substantive gap*: the paper's linear analysis says the reconstruction loss
is PCA, and PCA is well known (since ICA was invented) to suffer exactly the
rotation-indeterminacy problem that nonlinear ICA is designed to fix. The paper
explicitly frames the issue as one of "capturing controllable vs noise variance"
(a variance-accounting problem), not as one of "recovering the correct factorisation"
(an identifiability problem). These are distinct; the paper's escapes (augmentation,
action supervision) attack the variance problem, not the rotation-indeterminacy problem.

**This is a clean wedge for follow-up theory.** A Lachapelle / Yao / Khemakhem-style
identifiability theorem would *complete* the story by showing that, beyond the PCA
subspace, the individual action coordinates themselves can be recovered under additional
structure (sparsity, multi-view, conditional independence given an auxiliary variable).

## Relevance to our project

Our planned **Theorem 2 (PCA Escape)** is meant to build directly on this paper.
What Zhang et al. leave open:

1. **Structural assumptions untouched by the paper.** The paper considers only
   second-moment / variance structure. It does not invoke:
   - Sparsity of the action-to-observation mapping (Lachapelle et al. 2022, 2023).
   - Multi-view or multi-environment invariance (Yao et al. 2024, 2025; Gresele 2020;
     Locatello et al. 2020 Ada-GVAE).
   - Conditional independence given an auxiliary variable (Khemakhem et al. 2020 iVAE;
     Hyvarinen et al. 2019 aux ICA).
   - Action-prediction likelihoods beyond the linear head of Prop 4.4 (they do not
     connect this to iVAE-style auxiliary-variable identifiability).
2. **Only the q + eps variance decomposition, no causal factorisation.** The theorem
   recovers the span of (q + eps); it does not decompose this span into
   {controllable axes} x {noise axes} unless given action labels. A structural theorem
   could do this *without* labels.
3. **Coordinate identifiability inside the action subspace.** Even in the ideal case
   eps = 0, Prop 4.2 only recovers the subspace of X, not the individual action
   coordinates. PCA is rotation-invariant on any isotropic a; this is the classical
   PCA-vs-ICA gap.
4. **Cross-embodiment and cross-task transfer.** The paper studies a single (X, Y) pair;
   our project needs a result about *shared structure* across multiple embodiments.
5. **Nonlinear transitions.** o' = o + q + eps rules out most of real robotics. A
   nonlinear-yet-tractable extension (e.g. linearising around a trajectory, or invoking
   a manifold assumption) is an open target.

**Candidate Theorem 2 targets — three clean routes:**

A) **Sparsity-based escape.** Suppose the action-effect matrix X is column-sparse
(each action affects a sparse subset of observation coordinates) and the data-collection
policy hits enough actions to span the full action space. Then adding an L1 (or group-L1)
penalty on D in the IDM breaks PCA's rotation indeterminacy and recovers individual
action coordinates up to permutation and sign. This mirrors Lachapelle et al.'s sparse
mechanism shift identifiability but adapted to LAM. The escape mechanism is *not*
variance-based but *support-based*.

B) **Multi-view / multi-embodiment escape.** Suppose we observe paired (o^1, o^2) =
(o_embodiment_1, o_embodiment_2) of the same action a under different X_1, X_2. Then the
*joint* linear LAM sees a covariance block-structure where action directions lie in
col(X_1) ∩ col(X_2) after a linear rotation, and exogenous noise does not. Proving that
the joint reconstruction loss has a unique minimiser (up to the shared action subspace)
would be a clean Yao-2024-style escape, distinct from Zhang et al.'s three escapes.

C) **Auxiliary-variable escape.** Following iVAE, condition the LAM on an auxiliary
variable u (task id, environment id, or time step). Show that Prop 4.1 becomes PCA
on cov(q+eps | u), and that under sufficient variability of cov(q+eps | u) in u the
individual action components are identifiable. This is iVAE transplanted into LAM.

**Cleanest extension.** Route A (sparsity) has the cleanest proof structure and the
tightest connection to Zhang et al.'s linear model — it requires only replacing
`argmin L` with `argmin L + lambda ||D||_1` and re-deriving Prop 4.1. Route C is the
most theoretically satisfying (identifiability, not just subspace recovery) but
requires a distributional auxiliary-variable assumption. Route B is the most
differentiating for our cross-embodiment story.

Our theorem should be titled something like **"PCA Escape via Sparse IDM"** or
**"LAM Identifiability under Multi-View Supervision"**, and should:
- State Zhang et al.'s Prop 4.1 as a lemma (PCA characterisation).
- Add a structural assumption (sparsity / multi-view / aux-variable).
- Prove a strictly stronger conclusion: not just the span of (q + eps), but
  coordinate-identifiable q.
- Optionally show escape from Prop 4.1's variance-dominance failure (Case 3).

## Open questions

- **Q1.** Does Zhang et al.'s "Case 3" failure (linear LAM fits noise first under
  sigma_exo > sigma_q) also occur for nonlinear LAMs with deep architectures and
  typical amounts of data? Their 4x4 grid world evidence suggests yes, but it's a
  toy. A proper verification on a realistic distractor benchmark is missing.

- **Q2.** Is there a closed-form characterisation of the non-PCA bias introduced by
  nonlinear activations and SGD dynamics? The paper punts on this.

- **Q3.** Prop 4.4 requires X⊥Y (action and noise effect matrices orthogonal). What
  happens if the "other agent" acts in directions correlated with the ego action
  (cluttered co-manipulation)? Is the auxiliary-action escape still valid?

- **Q4.** Can Prop 4.3 (data-aug) and Prop 4.4 (aux action) be combined into a single
  theorem with strictly weaker assumptions than either alone? The paper treats them
  sequentially but does not state a unified result.

- **Q5.** Does the PCA-subspace characterisation survive when the IDM has a deep
  nonlinearity before the bottleneck? The paper's only evidence is empirical.

- **Q6.** For continuous latents, does the "over-parameterisation" leak of Sec. 4.1
  persist under standard weight decay / initialisation biases? SGD might pick the
  alpha = 0 solution implicitly; the paper doesn't analyse this.

- **Q7.** What if d_z > d_a + d_b? Does the latent fail to separate q and eps into
  distinct sub-blocks even when it has enough capacity?

- **Q8.** Is there a "noise-aware" modification of the reconstruction loss (e.g. a
  Mahalanobis reconstruction w.r.t. an estimate of Sigma_eps) that restores the
  PCA-on-q property without needing labels?

- **Q9. (project critical)** Under what structural condition on (X, Y) and on the
  data-collection policy is the action subspace coordinate-identifiable, not just
  subspace-identifiable? This is where Theorem 2 lives.
