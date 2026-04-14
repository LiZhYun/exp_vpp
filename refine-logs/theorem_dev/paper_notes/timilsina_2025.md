---
paper: Shrestha & Fu, ICLR 2025  (NOT Timilsina, Shrestha, Fu — see "Authorship discrepancy" below)
title: Content-Style Learning from Unaligned Domains: Identifiability under Unknown Latent Dimensions
url: https://arxiv.org/abs/2411.03755 (arXiv) | https://openreview.net/forum?id=p60Y6o85Cj (OpenReview, ICLR 2025)
pdf: https://arxiv.org/pdf/2411.03755 | https://proceedings.iclr.cc/paper_files/paper/2025/file/bfe593e151614c691323c08c0079c1f6-Paper-Conference.pdf
arxiv_id: 2411.03755 (v3, March 2025)
verified: yes (title, venue, content) — partial (full PDF read via HTML proxy, not page-by-page)
---

# Shrestha & Fu, ICLR 2025 — "Content-Style Learning from Unaligned Domains"

## Authorship discrepancy (FLAG)

The user's prompt cited the paper as "Timilsina, Shrestha, Fu (ICLR 2025)". This filename
(`timilsina_2025.md`) preserves the user's label, but the actual ICLR 2025 paper has only
**two authors: Sagar Shrestha and Xiao Fu** (Oregon State University EECS). There is no
"Timilsina" on the ICLR 2025 paper.

The user appears to have conflated this with the closely related precursor:
- **Timilsina, Shrestha, Fu (NeurIPS 2024)** — *"Identifiable Shared Component Analysis of Unpaired Multimodal Mixtures"*, arXiv:2409.19422. That paper handles the **linear** mixture case with three authors including Subash Timilsina.
- **Shrestha & Fu (ICLR 2025)** — the present paper, extends to the **nonlinear** case and adds the unknown-dimension result via sparsity.

Given that the user's framing (sparsity replaces known-dimension assumption, removes Daunhawer 2023's a-priori dimension assumption, nonlinear setting) maps onto the ICLR 2025 paper, this notes file extracts the ICLR 2025 paper. The NeurIPS 2024 precursor should likely also be read separately if the linear-mixture analogue matters.

## Summary in 3 sentences

Shrestha & Fu (ICLR 2025) study the identifiability of latent content (shared across domains) and style (domain-specific) variables when the observed multi-domain data are *unaligned* — i.e., no paired samples across domains share the same content. They introduce **cross-domain Latent Distribution Matching (LDM)** as the identification criterion and prove that an encoder that (a) matches content distributions across domains and (b) makes style independent of content recovers content and style up to invertible transformations, **without** assuming component-wise independence of latents and **without** requiring as many domains as in prior work. Their headline contribution is **Theorem 3.4**: the same identifiability holds even when the true content/style dimensions $d_C, d_S$ are unknown, provided one over-estimates them and adds an $\ell_0$ sparsity penalty on the learned style encoder; this is the first such result for nonlinear mixtures.

## Generative model

**Equation (1) (verbatim form):**
$$
\mathbf{c}\sim\mathbb{P}_{\mathbf{c}},\qquad \mathbf{s}^{(n)}\sim\mathbb{P}_{\mathbf{s}^{(n)}},\qquad \mathbf{x}^{(n)} = \mathbf{g}\!\left(\mathbf{c},\mathbf{s}^{(n)}\right),\qquad n\in[N].
$$

- $\mathbf{c}\in\mathbb{R}^{d_C}$ — **content** latent, *shared* across all $N$ domains.
- $\mathbf{s}^{(n)}\in\mathbb{R}^{d_S}$ — **style** latent, *specific* to domain $n$.
- $\mathbf{g}:\mathbb{R}^{d_C+d_S}\to\mathcal{X}$ — a single **shared, differentiable bijective** mixing function (same across domains).
- $\mathbf{x}^{(n)}\in\mathcal{X}$ — observation in domain $n$.

**What "unaligned" means precisely:** Cross-domain samples are not paired by content. Concretely, the learner observes samples $\mathbf{x}^{(n)}_k\sim\mathbb{P}_{\mathbf{x}^{(n)}}$ from each domain $n$, and the content $\mathbf{c}$ of sample $k$ in domain $i$ is **independent** of the content of sample $k$ in domain $j$ (no shared anchor sample-wise). This is fundamentally weaker than the *paired/aligned* multi-view setting of Daunhawer 2023 / Locatello 2020, where a single sample yields multiple views with the *same* underlying content $\mathbf{c}$.

## Key definitions

### Definition: content
$\mathbf{c}\in\mathbb{R}^{d_C}$ — the latent block whose distribution $\mathbb{P}_{\mathbf{c}}$ is the **same across all $N$ domains**. Operationally: the part of $\mathbf{x}^{(n)}$ that does not depend on the domain index $n$ in distribution.

### Definition: style
$\mathbf{s}^{(n)}\in\mathbb{R}^{d_S}$ — the latent block whose distribution $\mathbb{P}_{\mathbf{s}^{(n)}}$ may **vary with $n$**. Style dimension $d_S$ is the same across domains; only the law differs.

### Definition: identifiability (up to what equivalence?)
**Theorem 3.3 form:** A solution $\hat{\mathbf{f}}$ identifies the model when
$$
\hat{\mathbf{f}}_C(\mathbf{x}^{(n)}) = \boldsymbol{\gamma}(\mathbf{c}),\qquad
\hat{\mathbf{f}}_S(\mathbf{x}^{(n)}) = \boldsymbol{\delta}(\mathbf{s}^{(n)}),\qquad \forall n\in[N],
$$
where $\boldsymbol{\gamma}:\mathcal{C}\to\mathbb{R}^{d_C}$ and $\boldsymbol{\delta}:\mathcal{S}\to\mathbb{R}^{d_S}$ are **injective** (but not necessarily affine, orthogonal, or component-wise) functions.

This is *block-wise identifiability up to arbitrary injective transformation per block*. Note: this is **stronger** than the usual nonlinear-ICA conclusion (which often gives ambiguity within blocks too); it is **weaker** than identifying each component of $\mathbf{c}$ separately (no within-block disentanglement).

## What was assumed in Daunhawer 2023 that this paper removes

Daunhawer et al. (ICLR 2023, multi-view contrastive identifiability) assumes:
1. **Aligned multi-view data**: each sample yields paired views $(\mathbf{x}^{(1)},\mathbf{x}^{(2)})$ from the same content $\mathbf{c}$.
2. **Known content dimension $d_C$** (and hence $d_S$) so the encoder output can be split into the right blocks.
3. **Component-wise independence** of the latents (in some variants).
4. A **subset / view-overlap** condition or invariance-style condition.

Shrestha & Fu (ICLR 2025) remove or weaken these as follows:

| Daunhawer 2023 assumption | Shrestha & Fu 2025 status |
|---|---|
| Aligned/paired samples across views | **Removed** — only marginals $\mathbb{P}_{\mathbf{x}^{(n)}}$ are available |
| Known $d_C$, $d_S$ | **Removed** in Theorem 3.4 via $\ell_0$ sparsity penalty on $\hat{\mathbf{f}}_S$ |
| Component-wise independence of latents within a block | **Removed** — only block independence (Assumption 3.1) needed |
| Many auxiliary domains/views | **Weakened**: result holds for $N=2$ domains (vs. Kong 2022 / Xie 2023 which need $\ge 2d_S+1$) |

The mechanism by which the unknown-dimension assumption is replaced: instead of requiring the user to know $d_C, d_S$, the user picks **upper bounds** $\hat{d}_C \ge d_C, \hat{d}_S \ge d_S$ and adds the $\ell_0$ penalty $\sum_n \mathbb{E}\big[\|\hat{\mathbf{f}}_S(\mathbf{x}^{(n)})\|_0\big]$. The penalty squeezes the learned style support down to its true effective dimension $d_S$ and prevents content from leaking into the style block.

## Main theorem

### Theorem 3.3 (Identifiability under known latent dimensions) — verbatim form

**Statement:** *Under the generative model (Eq. 1) and Assumptions 3.1 (block independence) and 3.2 (domain variability), if $\hat{\mathbf{f}}$ is differentiable and solves Problem (2), then*
$$
\hat{\mathbf{f}}_C(\mathbf{x}^{(n)}) = \boldsymbol{\gamma}(\mathbf{c}),\qquad
\hat{\mathbf{f}}_S(\mathbf{x}^{(n)}) = \boldsymbol{\delta}(\mathbf{s}^{(n)}),\qquad \forall n\in[N],
$$
*where $\boldsymbol{\gamma}, \boldsymbol{\delta}$ are injective.*

Where **Problem (2)** is:
$$
\text{find }\hat{\mathbf{f}}:\mathcal{X}\to\mathbb{R}^{d_C+d_S}\text{ injective}
$$
$$
\text{s.t.}\quad [\hat{\mathbf{f}}_C]_\#\mathbb{P}_{\mathbf{x}^{(i)}} = [\hat{\mathbf{f}}_C]_\#\mathbb{P}_{\mathbf{x}^{(j)}},\ \forall i\neq j,\quad [\hat{\mathbf{f}}_S]_\#\mathbb{P}_{\mathbf{x}^{(n)}} \perp\!\!\!\perp [\hat{\mathbf{f}}_C]_\#\mathbb{P}_{\mathbf{x}^{(n)}},\ \forall n.
$$
(The first constraint = content distributions match across domains; the second = learned style is independent of learned content within each domain.)

### Theorem 3.4 (Identifiability without dimension knowledge) — verbatim form, headline result

**Additional conditions:**
- (a) $\hat{d}_C \ge d_C$ and $\hat{d}_S \ge d_S$ (over-estimates allowed).
- (b) $0 < p_{\mathbf{z}^{(n)}}(\mathbf{z}) < \infty$ for all $\mathbf{z}\in\mathcal{Z}=\mathcal{C}\times\mathcal{S}$ and all $n\in[N]$ (positive density on the full latent support).

**Statement:** *Under the conditions of Theorem 3.3 plus (a) and (b), any solution $\hat{\mathbf{f}}$ of Problem (4) satisfies*
$$
\hat{\mathbf{f}}_C(\mathbf{x}^{(n)}) = \boldsymbol{\gamma}(\mathbf{c}),\qquad
\hat{\mathbf{f}}_S(\mathbf{x}^{(n)}) = \boldsymbol{\delta}(\mathbf{s}^{(n)}),\ \forall n\in[N]
$$
*with injective $\boldsymbol{\gamma}, \boldsymbol{\delta}$ (now into $\mathbb{R}^{\hat{d}_C}, \mathbb{R}^{\hat{d}_S}$ respectively).*

**Problem (4)** is the sparsity-augmented LDM:
$$
\min_{\hat{\mathbf{f}}}\ \sum_{n=1}^N \mathbb{E}\big[\|\hat{\mathbf{f}}_S(\mathbf{x}^{(n)})\|_0\big]
$$
$$
\text{s.t. (same content-matching + block-independence constraints as Problem 2).}
$$

**Assumptions enumerated (final list for Theorem 3.4):**
1. **Generative model (Eq. 1):** $\mathbf{x}^{(n)} = \mathbf{g}(\mathbf{c}, \mathbf{s}^{(n)})$ with $\mathbf{g}$ a **shared, differentiable bijection**.
2. **Assumption 3.1 (Block independence):** $\mathbf{c}$ and $\{\mathbf{s}^{(n)}\}_{n=1}^N$ are mutually statistically independent, i.e. $p(\mathbf{c}, \mathbf{s}^{(1)},\dots,\mathbf{s}^{(N)}) = p_{\mathbf{c}}(\mathbf{c}) \prod_n p_{\mathbf{s}^{(n)}}(\mathbf{s}^{(n)})$. (Note: **no within-block component independence** required.)
3. **Assumption 3.2 (Domain variability):** For every measurable $\mathcal{A}\subseteq\mathcal{Z}=\mathcal{C}\times\mathcal{S}$ with $\mathbb{P}_{\mathbf{z}^{(n)}}[\mathcal{A}]>0$ for all $n$ (and $\mathcal{A}$ not of the form $\mathcal{B}\times\mathcal{S}$, i.e. not depending on style only trivially), there exist $i_\mathcal{A}, j_\mathcal{A}\in[N]$ with $\mathbb{P}_{\mathbf{z}^{(i_\mathcal{A})}}[\mathcal{A}] \neq \mathbb{P}_{\mathbf{z}^{(j_\mathcal{A})}}[\mathcal{A}]$. *Intuition:* style distributions across domains are sufficiently distinct.
4. **(a) Dimension upper bounds:** $\hat{d}_C \ge d_C, \hat{d}_S \ge d_S$.
5. **(b) Strict positivity of density:** $0 < p_{\mathbf{z}^{(n)}}(\mathbf{z}) < \infty$ on all of $\mathcal{Z}$ for all $n$.
6. **Encoder $\hat{\mathbf{f}}$ differentiable** and solves Problem (4) (population-level optimum).

**What is identified:** Block-wise content and style, each up to an arbitrary injective transformation. The **true effective dimensions** $d_C, d_S$ are recovered automatically: the $\ell_0$ penalty drives the "extra" coordinates of $\hat{\mathbf{f}}_S$ to zero, and the matching constraint determines $\hat{\mathbf{f}}_C$ to have effective dimension $d_C$.

**Sparsity formulation — precisely what is sparse:** The **learned style encoder output** $\hat{\mathbf{f}}_S(\mathbf{x}^{(n)})$ has its $\ell_0$ norm minimized in expectation, summed over domains. **Not** sparse: the mixing function, the encoder weights, or the latent transitions. The intuition is that the true style has effective dimension $d_S$, so a sparser representation at this dimension is forced, which prevents content from leaking into the style block (because content-leakage would inflate $\|\hat{\mathbf{f}}_S\|_0$).

## Algorithm / loss function (Section 4)

**Theorem 4.2 (informal):** Under the conditions of Theorem 3.3, optimal solutions to a **sparsity-regularized multi-domain GAN** satisfy: the generator $\hat{\mathbf{q}}: \hat{\mathcal{C}}\times\hat{\mathcal{S}}\to\mathcal{X}$ is bijective and $\hat{\mathbf{f}} = \hat{\mathbf{q}}^{-1}$ solves Problem (2)/(4).

**Practical objective (Eq. 6a):**
$$
\min_{\mathbf{q}, \mathbf{e}_C, \mathbf{e}_S}\ \max_{\{d^{(n)}\}}\ \sum_n \mathbb{E}\Big[\log d^{(n)}(\mathbf{x}^{(n)}) + \log\big(1 - d^{(n)}(\mathbf{q}(\mathbf{e}_C(\mathbf{r}_C), \mathbf{e}_S^{(n)}(\mathbf{r}_S^{(n)})))\big)\Big]
$$
$$
\text{s.t. (Eq. 6b)}\quad \mathbf{e}_S^{(n)}(\mathbf{r}_S^{(n)}) \text{ has minimal } \|\mathbf{e}_S^{(n)}(\mathbf{r}_S^{(n)})\|_0,\ \forall \mathbf{r}_S^{(n)}.
$$

Here $\mathbf{r}_C, \mathbf{r}_S^{(n)}$ are random draws from a base prior, $\mathbf{e}_C, \mathbf{e}_S^{(n)}$ are encoders of these latent codes, $\mathbf{q}$ is the generator (intended to invert $\mathbf{f}$), and $d^{(n)}$ is the per-domain discriminator. The $\ell_0$ constraint is implemented in practice via an $\ell_1$ surrogate / soft thresholding.

The reformulation avoids the need to *explicitly* compute push-forward distributions of $\mathbf{f}_C, \mathbf{f}_S$ on the latent side; the GAN handles distribution matching on the observation side instead.

## Finite-sample rates

**None.** The paper is **purely population-level**. There is no:
- finite-sample concentration bound,
- $O(1/\sqrt{n})$ statistical rate,
- sample complexity bound for the LDM constraint or the $\ell_0$ penalty,
- consistency proof for the finite-sample GAN estimator.

This is a significant gap if our project (Theorem 1) needs explicit finite-sample rates.

## Empirical validation

- **Synthetic:** Rotated and Colored MNIST (Appendix H.1). Multi-domain image variants where ground-truth content (digit identity) and style (rotation angle, color) are known.
- **Real:** CelebA-derived multi-domain image translation (referencing Choi et al. 2020 setup).
- **Headline empirical claim:** With over-estimated $\hat{d}_S$, baselines without sparsity collapse or leak content; the proposed sparsity-regularized GAN recovers the true effective $d_S$ and disentangles content from style.

## Comparison to Yao 2024 / Daunhawer 2023 / others

- **vs. Daunhawer 2023 (ICLR):** Daunhawer requires **aligned** multi-view samples (paired views with shared content). Shrestha & Fu need only **unaligned** samples per domain (just the marginals $\mathbb{P}_{\mathbf{x}^{(n)}}$). Daunhawer needs known $d_C$. Shrestha & Fu do not (Thm 3.4).
- **vs. Yao 2024 (temporal/auxiliary nonlinear ICA):** Yao 2024 uses temporal/auxiliary structure to disentangle. Shrestha & Fu use cross-domain distribution shifts of style.
- **vs. Kong et al. 2022 / Xie et al. 2023:** These need $\ge 2d_S + 1$ domains AND component-wise mutual independence of latents. Shrestha & Fu need only $N=2$ domains AND only block independence (no within-block).
- **vs. Hyvärinen et al. 2019 / Khemakhem et al. 2020 (auxiliary-variable nonlinear ICA):** Those need an *observed* auxiliary variable that conditions the latents in a sufficiently rich way. Shrestha & Fu instead use the *domain index* as the auxiliary, but only require $N\ge 2$ and a much weaker "domain variability" condition.

## Relevance to our project (Theorem 1 / Theorem 2)

### Strong relevance

1. **(Ego, exo) views as two domains.** If we treat ego-view and exo-view as $n=1, 2$, the (ego-action, scene) decomposition could be cast as (style, content), with content = scene/object/task and style = embodiment/viewpoint. Theorem 3.3/3.4 would then identify scene-content separately from embodiment-style.

2. **Unknown latent dimension matches our reality.** In real ego-video we genuinely do not know $d_C$ (scene complexity) or $d_S$ (embodiment-specific). Theorem 3.4 lets us over-estimate and recover via sparsity. This is a milder operational assumption than Daunhawer's known-dimension requirement.

3. **Block independence (no within-block independence) matches realistic ego-video.** Within scene-content, pixels/objects are correlated; within embodiment-style, joint angles are correlated. We could not satisfy component-wise independence; we plausibly can satisfy block independence (scene independent of embodiment).

4. **Only $N=2$ domains needed.** This matches our (ego, exo) setting exactly — we don't need a large number of auxiliary "environments."

### Caveats / gaps for our use

1. **No finite-sample rate.** Our Theorem 1 may need $O(n^{-\alpha})$-style guarantees; this paper gives only population identifiability. We would need to add concentration analysis (e.g., empirical-process bounds for the LDM constraint, $\ell_0$ → $\ell_1$ relaxation finite-sample analysis) ourselves. This is non-trivial.

2. **"Unaligned" assumption may be too strong (in the wrong direction) for ego-exo.** Ego-exo videos are often *temporally* aligned — the same action occurs in both views simultaneously. We may have a **stronger** signal than this paper assumes. We can either (i) discard alignment to fit this framework (wasteful), or (ii) extend the framework to handle the aligned case (potentially a contribution).

3. **Shared mixing function $\mathbf{g}$.** Theorem 3.3/3.4 assume the *same* $\mathbf{g}$ across domains — only the style distribution changes. For ego vs. exo, the rendering function (camera projection) is genuinely different across views. We would need to either (a) lift the embodiment/viewpoint into the style $\mathbf{s}^{(n)}$ and keep $\mathbf{g}$ shared (workable but conflates what we want to call "style"), or (b) extend to domain-specific mixing $\mathbf{g}^{(n)}$ (which is a real theoretical extension).

4. **Block independence between scene and embodiment may not strictly hold.** In ego-video, the scene/objects influence the choice of action — there is correlation between content and style via task. We may need a conditional-independence weakening.

5. **The $\ell_0$ → $\ell_1$ surrogate gap.** Theorem 3.4 uses literal $\ell_0$. In practice (Eq. 6b) one uses $\ell_1$ or a learned mask. The identifiability theorem does not cover this gap; if we cite it for a practical algorithm, we should either prove the $\ell_1$ analogue or note the gap.

6. **Paper's "domain variability" (Assumption 3.2) may be hard to verify in ego-exo.** It requires that *every* non-trivial measurable set has different probability under at least two domains. Whether ego and exo style distributions satisfy this generically is not obvious.

### Verdict for Theorem 1

**Usable but requires extension.** The paper is a strong **conceptual** anchor for replacing "known dimension" with "sparsity," exactly the reduction we want for ego-video. But to use it formally in our Theorem 1 we would need to (a) handle aligned (or partially aligned) ego-exo data, (b) likely extend to per-domain mixing functions, and (c) supply finite-sample analysis ourselves. None of (a)–(c) is in this paper. Best treated as a **template / inspiration** rather than a black-box theorem we can cite directly.

## Open questions

1. Does Theorem 3.4 still hold if we replace $\ell_0$ with $\ell_1$? (Standard convex relaxation question; not addressed in the paper.)
2. What is the finite-sample rate of recovering the support of $\hat{\mathbf{f}}_S$?
3. Can the framework be extended to per-domain mixing $\mathbf{g}^{(n)}$ (relevant for genuinely different camera projections)?
4. Can it accommodate *partial* alignment (some samples paired, others not), interpolating between this paper and Daunhawer 2023?
5. Is "domain variability" (Assumption 3.2) generically satisfied for ego vs. exo? Or do the two views have nearly-identical style distributions modulo a viewpoint transform, violating Assumption 3.2?
6. The paper does not analyze **encoder bias / model-class restriction**: if $\hat{\mathbf{f}}$ is constrained to e.g. a transformer or CNN architecture, does identifiability still hold? (Probably yes, given enough capacity, but no formal statement.)
7. The Theorem 3.4 proof argument ("sparsity squeezes out redundant dimensions") is given as a sketch in our extraction — we should read the formal proof in the appendix for the exact mechanism (dimension-counting argument? rank argument? Sard-style measure-zero argument?). Not yet verified at the proof level.
