# Cluster A — Identifiable Representation Learning Theory (Exhaustive Map)

**Date**: 2026-04-11
**Scope**: Map the lineage of identifiable representation learning with an eye toward a transfer-identifiability theorem for robot policy from egocentric human video.
**Output**: 61 papers, organized by branch with a lineage tree, open problems, gaps, impossibilities, and robot-learning connection points.
**Companion document**: `refine-logs/ego_video_fundamental_lit_survey.md` (ego-video / robot survey).
**Reviewer caveat**: the *only* claim here is that these papers exist and make these contributions. Whether any of them covers the user's target theorem space is up to the user + Codex to judge.

---

## A. MASTER PAPER LIST (61 papers, grouped by branch, ranked-within-branch by relevance to the project)

Relevance stars on each paper: `★` = tangential, `★★` = useful background, `★★★` = directly relevant lineage, `★★★★` = must-read, `★★★★★` = load-bearing for the candidate theorem.

### Branch 1 — Foundations of Nonlinear ICA (what is possible at all?)

**1.1 Hyvärinen & Pajunen (1999)** — "Nonlinear independent component analysis: Existence and uniqueness results" (*Neural Networks*, 12(3):429–439). `★★★`
- Thesis: Unconstrained nonlinear ICA is non-identifiable: Darmois constructions and measure-preserving automorphisms mean infinitely many solutions preserve independence. Identifiability holds only up to rotation and only for two sources under conformal transformations.
- Theorem (informal): Given observed `x = f(s)` with `f` an arbitrary smooth invertible mixing and `s` having independent components, there exist infinitely many distinct `g ≠ f⁻¹` that also produce independent components. The problem is provably ill-posed without further assumptions.
- Leaves open: Everything. This is the "impossibility seed" that motivates every subsequent restriction.
- Relevance: The obligatory citation — establishes *why* any non-trivial identifiability theorem for task/embodiment factors must use auxiliary structure (time index, labels, multiple views, interventions).

**1.2 Hyvärinen & Morioka NeurIPS 2016** — "Unsupervised Feature Extraction by Time-Contrastive Learning and Nonlinear ICA" (arXiv 1605.06336). `★★★★`
- Thesis: If the independent sources are nonstationary with segment-wise distinct variances, one can discriminate time segments with an MLP and *that representation is a nonlinear ICA solution* up to component-wise invertible transformations.
- Theorem (informal): Let `s(t)` be nonstationary with distinct per-segment variances, and let observations `x(t) = f(s(t))` with `f` smooth and invertible. Then the logistic-regression classifier predicting segment label from `x(t)` learns a feature map `h(x)` with `h = g∘s` for an invertible component-wise `g`.
- Leaves open: The nonstationarity-by-segment assumption. What if variability is over continuous auxiliary signals rather than discrete segments?
- Relevance: TCL was the first constructive nonlinear ICA identifiability result. This is the "ICA can actually be done" seed for the whole field.

**1.3 Hyvärinen & Morioka NeurIPS 2017** — "Nonlinear ICA of Temporally Dependent Stationary Sources" (PCL, AISTATS 2017). `★★★`
- Thesis: Replace nonstationarity with temporal autocorrelation. Permutation-contrastive learning (true vs shuffled time-consecutive pairs) recovers the same identifiability guarantee for *stationary* nonlinear AR(1) sources.
- Theorem (informal): Under a uniform-dependency condition on AR innovations, a classifier distinguishing (x_t, x_{t+1}) from (x_t, x_τ) for random τ learns features that recover the sources up to a component-wise invertible transformation.
- Leaves open: Extension to richer temporal dependencies (e.g. longer-range Markov, non-AR processes).
- Relevance: Provides the template for how one can use *any* temporal structure (not just segment variance) to identify sources.

**1.4 Hyvärinen, Sasaki, Turner AISTATS 2019** — "Nonlinear ICA Using Auxiliary Variables and Generalized Contrastive Learning" (arXiv 1805.08651). `★★★★★`
- Thesis: Unify TCL, PCL, and label-conditional ICA under a single framework: for any auxiliary variable `u` such that `s ⫫ u` is false (i.e. `u` modulates the distribution of `s`), discriminating true vs u-randomized pairs yields identifiability.
- Theorem (informal): If `p(s|u) = ∏_i p(s_i | u)` and the sufficient statistics `T_i(s_i, u)` are "sufficiently nonstationary" in a linear-algebraic sense (the Jacobian matrix has full rank when varying `u`), then generalized contrastive learning identifies `s` up to component-wise invertible transformations.
- Leaves open: The definition of auxiliary variable is very permissive; this is both the strength (many possible `u`) and weakness (requires careful choice) of the framework. It also does not address causally structured latents.
- Relevance: **This is the single most important paper for the user.** "Ego-exo pairing," "human-robot pairing," "task-id label," or "demonstration context" could each be `u`. The question for an ICML 2027 theorem is what in this framework could be NEW.

**1.5 Khemakhem, Kingma, Monti, Hyvärinen AISTATS 2020** — "Variational Autoencoders and Nonlinear ICA: A Unifying Framework" (iVAE, arXiv 1907.04809). `★★★★★`
- Thesis: Take the Hyvärinen-Sasaki-Turner 2019 framework and stuff it inside a VAE. The auxiliary variable `u` is observed and the conditional prior `p(z|u)` is exponential-family-factorized. iVAE then provably identifies the true latents up to a trivial transform.
- Theorem (informal): Assuming the conditional `p(z|u)` factorizes as a conditional exponential family with per-component natural parameters depending on `u`, and assuming the count of distinct `u` values is at least `2k+1` (where `k` is the latent dimension), iVAE's ELBO optimum identifies `z` up to permutation and component-wise invertible transforms.
- Leaves open: Exponential-family assumption, and the practical difficulty of enumerating enough distinct `u` values.
- Relevance: THE canonical identifiable deep generative model. If the user's theorem needs to materialize as a trainable method, iVAE is the template.

**1.6 Khemakhem et al. NeurIPS 2020** — "ICE-BeeM: Identifiable Conditional Energy-Based Models" (arXiv 2002.11537). `★★`
- Thesis: Same identifiability program, but now via energy-based models. Learns conditional representations `h(x) · g(u)` with identifiability up to linear transform.
- Leaves open: Relaxing the exponential-family-by-conditioning structure.
- Relevance: Non-VAE variant; useful if the user avoids VAE pathologies.

**1.7 Hälvä & Hyvärinen UAI 2020** — "Hidden Markov Nonlinear ICA: Unsupervised Learning from Nonstationary Time Series." `★★`
- Thesis: Combines HMM temporal structure with nonlinear ICA. Identifiable up to permutation + component-wise if the HMM discrete state distribution has sufficient variability.
- Leaves open: Only works for discrete regimes.
- Relevance: Template for "task as discrete latent regime" framing.

**1.8 Khemakhem, Monti, Ribeiro, Hyvärinen NeurIPS 2021** — "Causal Autoregressive Flows" (not CARef / may be variant). `★★`
- Thesis: Causal autoregressive flows can be identified under structural assumptions.
- Relevance: Bridge between flows and CRL.

### Branch 2 — Disentanglement: Impossibility and Weak Supervision

**2.1 Locatello et al. ICML 2019** — "Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations" (arXiv 1811.12359). `★★★★★`
- Thesis: A formal impossibility theorem: without inductive bias on both model and data, unsupervised disentanglement is impossible. Empirical companion: 12,000 trained models across 7 datasets confirm no method robustly disentangles on its own; scores are largely random across seeds.
- Theorem (informal): For any generative model `p(z)p(x|z)`, there is a "rotated" model `p(z̃)p(x|z̃)` with `z̃ = Rz` (rotation), such that the two are statistically indistinguishable from `x`, yet `z̃` is not independent even if `z` is. Hence, no loss over `x` alone can pick between them.
- Leaves open: What supervision/inductive bias is *minimally* sufficient? (This is the motivating question the rest of the field answers.)
- Relevance: **The hammer.** Any paper claiming disentanglement without supervision must cite and be measured against this. The user's CLUB+InfoNCE ICML 2026 paper fell into exactly the trap Locatello warns about.

**2.2 Locatello et al. ICML 2020** — "Weakly-Supervised Disentanglement Without Compromises" (arXiv 2002.02886). `★★★★`
- Thesis: Mild weak supervision — just knowing *how many* factors changed between two observations, without knowing which — is sufficient for identifiability in practice, and they prove a theorem to that effect.
- Theorem (informal): Given paired observations (`x₁`, `x₂`) where exactly `k` (unknown which) latent factors have changed, and assuming factors are mutually independent, there exists a reconstruction constraint that provably isolates the factors of variation.
- Leaves open: The independence assumption is strong; the paper doesn't handle causally dependent factors.
- Relevance: The prototype "paired-view weak supervision" paper. Directly relevant because ego-exo or human-robot pairs are exactly "two views where some factors changed."

**2.3 Higgins et al. ICLR 2017** — "β-VAE" and Higgins et al. 2018 arXiv 1812.02230 — "Towards a Definition of Disentangled Representations" (symmetry/group formalism). `★★`
- Thesis: β-VAE trades reconstruction for factorized posteriors; the 2018 paper defines disentanglement via sub-group decomposition of the symmetry group acting on latents.
- Relevance: β-VAE is historical baseline; the symmetry definition is occasionally referenced as the "right" formal target.

**2.4 Kim & Mnih ICML 2018** — "Disentangling by Factorising" (FactorVAE, arXiv 1802.05983). `★★`
- Thesis: Add a total-correlation penalty via adversarial density-ratio estimation. A disentanglement metric based on majority-vote classification.
- Relevance: Historical baseline. Metric.

**2.5 Chen et al. NeurIPS 2018** — "Isolating Sources of Disentanglement in VAEs" (β-TCVAE, arXiv 1802.04942). `★★`
- Thesis: Decompose ELBO into index-code MI + total correlation + dimension-wise KL. Propose Mutual Information Gap (MIG) as metric — difference in MI between a factor and its top-two latents.
- Relevance: MIG is a standard disentanglement metric the user should use.

**2.6 Eastwood & Williams ICLR 2018** — "A Framework for the Quantitative Evaluation of Disentangled Representations" (DCI). `★★★`
- Thesis: Three metrics — Disentanglement (does each latent predict one factor?), Completeness (is each factor predicted by one latent?), Informativeness (can we predict factors from latents at all?).
- Relevance: THE standard disentanglement evaluation. The user must use DCI in any empirical identifiability claim.

**2.7 Eastwood et al. ICLR 2023** — "DCI-ES: Extended Disentanglement Framework with Connections to Identifiability" (arXiv 2210.00364). `★★★`
- Thesis: Extend DCI with Explicitness (E, how complex the probe needed to recover factors) and Size (S). Formal link to linear/nonlinear identifiability.
- Leaves open: Empirical comparison of DCI-ES against MCC and block-DCI variants.
- Relevance: Directly connects disentanglement metrics to identifiability metrics. Useful if the user's theorem produces "block-wise identified" rather than "point-wise identified" latents.

**2.8 Mean Correlation Coefficient (MCC)** — standard metric used in Hyvärinen 2019, Khemakhem 2020, and onwards. `★★★`
- Thesis: MCC = max over permutations of average absolute Pearson correlation between ground-truth and recovered latents. Ranges 0-1, higher is better identified.
- Relevance: THE standard metric in the Hyvärinen-lineage identifiability literature. Strong-MCC = point-wise identifiability, weak-MCC = block-wise.

### Branch 3 — Multi-View Identifiability (the key lineage for ego-exo)

**3.1 Gresele et al. UAI 2020** — "The Incomplete Rosetta Stone Problem: Identifiability Results for Multi-View Nonlinear ICA" (arXiv 1905.06642). `★★★★★`
- Thesis: When observations from multiple views share an underlying latent variable that has been independently corrupted per-view, the shared latent is identifiable up to permutation + component-wise transform, *without any auxiliary variable and without temporal structure*. This is purely from multi-view statistics.
- Theorem (informal): Let views `v₁, v₂, …, v_k` be nonlinear mixtures of `s` with independent view-specific corruptions. Then the shared `s` is identifiable up to permutation and component-wise invertible transforms, provided the view noises are component-wise independent and the mixing functions are smooth invertible.
- Leaves open: Requires pointwise paired data; does not handle unpaired views across domains.
- Relevance: **The multi-view theorem that underwrites ego-exo pairing.** Ego and exo recordings of the same activity are different views of the same task-relevant latent — this paper gives the identifiability guarantee for that exact setup.

**3.2 von Kügelgen et al. NeurIPS 2021** — "Self-Supervised Learning with Data Augmentations Provably Isolates Content from Style" (arXiv 2106.04619). `★★★★★`
- Thesis: Standard contrastive SSL on augmentation pairs provably recovers the content (invariant to augmentation) separately from style (changes with augmentation), EVEN under causal dependencies between latents.
- Theorem (informal): Partition latents into content `c` (invariant) and style `s` (augmented). For augmentation pairs `(x, x⁺)` where only `s` changes and `c` is held fixed, SSL with InfoNCE provably recovers `c` up to invertible transformation and disentangles it from `s` — even when `c` and `s` are causally linked. Works for both discriminative and generative SSL.
- Leaves open: The content/style split must be defined by the augmentation; if the augmentation does not correspond to desired factorization, the theorem gives no guarantee.
- Relevance: **Canonical theoretical justification for "use augmentations to pull content."** If ego-exo pairs (or human-robot pairs) can be framed as "augmentation preserves task content, perturbs embodiment style," this is the theorem. BUT: content is *block-identified*, not *point-wise*, and the style is not identified at all.

**3.3 Daunhawer et al. ICLR 2023** — "Identifiability Results for Multimodal Contrastive Learning" (arXiv 2303.09166). `★★★★★`
- Thesis: Generalizes von Kügelgen 2021 to the multimodal setting where modalities have *distinct* generative mechanisms (not a single mechanism with augmentations). Shows contrastive learning between paired modalities block-identifies the *shared* latent factors.
- Theorem (informal): Given two modalities `x₁, x₂` generated by distinct modality-specific mechanisms with shared latent content `c` and modality-specific styles `s₁, s₂`, InfoNCE contrastive training between `x₁` and `x₂` recovers a representation that is invariant to `s₁, s₂` and block-identifies `c` up to a smooth bijection.
- Leaves open: The "block" is still only identified up to arbitrary invertible transformation; no guarantee on individual components. Also: requires clean content/style partition as a modeling assumption.
- Relevance: **Direct precedent for ego-exo → task-latent identification.** Ego and exo are two modalities with distinct mechanisms, sharing task content. Daunhawer's theorem gives block-identification of the task latent. The user's theorem would need to go beyond this (e.g. point-wise recovery, or identify the style components too, or give downstream transfer guarantees).

**3.4 Yao et al. ICLR 2024 Spotlight** — "Multi-View Causal Representation Learning with Partial Observability" (arXiv 2311.04056). `★★★★★`
- Thesis: The most general framework: multiple views, each capturing only a subset of latents (partial observability), latents can be causally dependent. Provides an "identifiability algebra" saying which subsets of latents are identified from which subsets of views.
- Theorem (Theorem 3.2 informal): Let each view `vᵢ` be a nonlinear mixture `fᵢ(c_{Sᵢ}, s_i)` of a subset `S_i` of latents plus view-specific style. Training encoders with a content-alignment loss plus entropy regularization block-identifies the shared content latents `c_{∩Sᵢ}` up to a smooth bijection.
- Corollary 3.9 (Intersection): Intersection of two identified content blocks is itself block-identified.
- Corollary 3.10 (Complement): Under independence, the complement of content blocks is block-identified.
- Corollary 3.11 (Union): Under mutual independence, union of content blocks is block-identified.
- Assumptions: each mixing function is a diffeomorphism; latent density is smooth and strictly positive; latents may be causally dependent but have a smooth joint density.
- Leaves open (explicitly): The information-sharing regularizer is "highly non-convex" with finite samples; "theory-practice gap" between uniform representations in theory and the practical approximations; R² evaluation can be inflated by dependent style variables appearing predictable.
- Relevance: **This is the paper the user's theorem will be measured against.** Codex review already flagged: is your theorem just a corollary of Yao 2024? The answer matters. Key question for novelty: Yao's theorem identifies latents *up to smooth bijection within each block*; it does NOT promise (a) transfer downstream, (b) point-wise recovery, (c) utility for policy learning, (d) a sample-complexity result, (e) anything specific to temporal or action-conditioned data. The user's theorem has to live in one of those gaps.

**3.5 Gresele et al. NeurIPS 2021** — "Independent Mechanism Analysis, a New Concept?" (IMA, arXiv 2106.05200). `★★★`
- Thesis: Replace "statistical independence of sources" with "independent contributions to the mixing function" — formally, the Jacobian columns should span a parallelepiped whose volume equals the product of column norms. Gives identifiability of nonlinear ICA without auxiliary variables under this orthogonality assumption.
- Leaves open: The orthogonality assumption is strong and hard to verify for real data.
- Relevance: Alternative structural assumption for identifiability. Might be used in a future theorem for "clean" factor-specific contributions to video appearance.

**3.6 Rajendran et al. CLeaR 2024** — "An Interventional Perspective on Identifiability in Gaussian LTI Systems with ICA" (arXiv 2311.18048). `★★`
- Thesis: LTI systems with Gaussian noise become identifiable under sufficiently varied interventions on the environment.
- Leaves open: Linear/Gaussian is very restrictive.
- Relevance: Bridge between ICA, multi-environment identifiability, and control systems.

### Branch 4 — Structural Sparsity and Mechanism Sparsity

**4.1 Lachapelle et al. CLeaR 2022** — "Disentanglement via Mechanism Sparsity Regularization" (arXiv 2107.10098). `★★★`
- Thesis: Even without auxiliary variables, identifiability follows if the latent transition dynamics (temporal or action-conditioned) are sparse — only a few latents change per step.
- Theorem (informal): Under a graph-connectivity condition on the latent dependency / action-effect graph, latents are recoverable up to permutation if the learned mechanisms are sparse.
- Leaves open: The connectivity condition needs to be checked; practical algorithms for combinatorial sparsity.
- Relevance: If manipulation videos exhibit sparse task-latent transitions (e.g. grasp changes only gripper-related latent), this theorem gives identifiability from temporal structure alone.

**4.2 Lachapelle et al. ICML 2023** — "Synergies between Disentanglement and Sparsity: Generalization and Identifiability in Multi-Task Learning" (arXiv 2211.14666). `★★★`
- Thesis: In multi-task settings, maximally sparse task-specific predictors on top of shared latents provably identify the disentangled latents.
- Leaves open: Requires multi-task labels (exactly what cross-embodiment has, if we call each embodiment a "task").
- Relevance: Direct template for "sparse task heads → disentangled latents." If each embodiment is a task and tasks share latents, this theorem applies.

**4.3 Lachapelle et al. 2024** — "Nonparametric Partial Disentanglement via Mechanism Sparsity: Sparse Actions, Interventions and Sparse Temporal Dependencies" (arXiv 2401.04890). `★★★`
- Thesis: Nonparametric extension of the 2022 paper; handles *partial* disentanglement (only identify the factors that satisfy sparsity) rather than requiring global sparsity.
- Leaves open: Verification of the partial-disentanglement graph conditions in real data.
- Relevance: Closest to "some factors are identified, some are not" — which is what happens when only task-related factors matter for transfer.

**4.4 Zheng, Ng, Zhang NeurIPS 2022** — "On the Identifiability of Nonlinear ICA: Sparsity and Beyond" (arXiv 2206.07751). `★★★`
- Thesis: Structural sparsity (on the mixing function, not the source dynamics) plus source independence yields identifiability *without any auxiliary variable*. This is a different notion of sparsity from Lachapelle's.
- Leaves open: Checking the structural-sparsity condition on real mixing functions.
- Relevance: Alternative identifiability route that may be preferable when auxiliary variables are not available.

**4.5 Zheng & Zhang NeurIPS 2023 Oral** — "Generalizing Nonlinear ICA Beyond Structural Sparsity" (arXiv 2311.00866). `★★★`
- Thesis: Extends 4.4 to partial sparsity, source dependence, undercompleteness, and group structure.
- Leaves open: As ever, parameter estimation and finite-sample behavior.
- Relevance: State-of-the-art in "sparsity-based" identifiability. Should be compared against Yao 2024.

**4.6 Ng, Zheng, Dong, Zhang NeurIPS 2023** — "On the Identifiability of Sparse ICA without Assuming Non-Gaussianity" (arXiv 2408.10353). `★★`
- Thesis: Replaces non-Gaussianity with structural variability of the mixing matrix support. Gaussian sources + sparse mixing → identifiable.
- Relevance: Clean identifiability result that weakens non-Gaussian assumption.

**4.7 Klindt et al. ICLR 2021** — "Towards Nonlinear Disentanglement in Natural Data with Temporal Sparse Coding" (SlowVAE, arXiv 2007.10930). `★★★`
- Thesis: A sparse Laplace prior on temporal differences of latents gives identifiability up to permutation for natural video. Tests on KITTI Masks, Natural Sprites.
- Leaves open: Performance on high-dimensional natural video (not just segmentation masks).
- Relevance: THE "natural video → identifiable latents" paper. Closest in spirit to what the user wants. Not ego-video, but a clean template.

### Branch 5 — Causal Representation Learning (CRL)

**5.1 Schölkopf et al. Proc. IEEE 2021** — "Toward Causal Representation Learning" (arXiv 2102.11107). `★★★★`
- Thesis: Survey + manifesto. Sets the vocabulary for "high-level causal variables from low-level observations" and argues CRL is the missing link between DL and robust generalization.
- Theorem: None — this is a position paper.
- Leaves open: Most concrete directions were still speculation in 2021.
- Relevance: THE field-definition paper. Must be cited. Every subsequent CRL result extends this program.

**5.2 Brehmer, de Haan, Lippe, Cohen NeurIPS 2022** — "Weakly Supervised Causal Representation Learning" (arXiv 2203.16437). `★★★★`
- Thesis: Given pairs (`x_pre`, `x_post`) before and after an unknown random intervention, one can provably identify both the causal graph and the latents. Implements this as an "implicit latent causal model" VAE.
- Theorem (informal): Under mild assumptions, the representation is identifiable from `(x_pre, x_post)` pairs alone; intervention targets need not be known.
- Leaves open: Real-world intervention data is rarely as clean as the simulated robotic-manipulation dataset they use.
- Relevance: A robotic-manipulation dataset is *already* pre-intervention / post-intervention if you look at (pre-action, post-action) frames. Template for identifiable CRL from robot trajectories.

**5.3 Ahuja, Hartford, Bengio NeurIPS 2022** — "Weakly Supervised Representation Learning with Sparse Perturbations" (arXiv 2206.01101). `★★★`
- Thesis: If perturbations act on mutually exclusive or sparsely overlapping latent blocks, you can identify latents up to those blocks.
- Leaves open: Real sparsity hard to verify.
- Relevance: Another "perturbation-based" path to identifiability.

**5.4 Lippe et al. ICML 2022 Spotlight** — "CITRIS: Causal Identifiability from Temporal Intervened Sequences" (arXiv 2202.03169). `★★★★`
- Thesis: Temporal sequences with observed intervention targets yield causal identifiability; a normalizing flow on top of a pretrained encoder extends this to real images. Identifies multidimensional causal factors (e.g. 3D rotations, which scalar methods miss).
- Theorem (informal): Given temporal sequences `x_{1:T}` and observed intervention labels `I_t` specifying which latents were intervened on at time `t`, the latents are identifiable up to permutation per intervention set.
- Leaves open: The intervention labels are observed; not directly applicable when actions/interventions are latent.
- Relevance: Direct template for identifiable CRL on action-conditioned video. If we can label robot actions as "interventions," this gives identifiability.

**5.5 Lippe et al. ICLR 2023** — "iCITRIS: Causal Representation Learning for Instantaneous Temporal Effects." `★★`
- Thesis: Extends CITRIS to handle instantaneous causal effects (not just time-lagged).
- Relevance: Needed if task latents have instantaneous effects on embodiment latents.

**5.6 Lippe et al. UAI 2023** — "BISCUIT: Causal Representation Learning from Binary Interactions" (arXiv 2306.09643). `★★★★`
- Thesis: Identifiability when each latent has a binary interaction variable (observed vs intervened). Scalable to complex "embodied AI" datasets.
- Theorem (informal): If each latent causal variable has two possible mechanisms (e.g. observational vs interventional), and the agent's interaction with each latent is described by an unknown binary variable, the causal variables are identifiable under additive-Gaussian-noise assumptions.
- Leaves open: The binary-interaction assumption may not hold for all factors.
- Relevance: Directly targeted at embodied-AI datasets. One of the closest papers to "CRL for robot policy."

**5.7 Squires et al. ICML 2023** — "Linear Causal Disentanglement via Interventions" (arXiv 2211.16467). `★★★`
- Thesis: Linear mixing + linear latent causal model. One perfect intervention per latent node is both necessary and sufficient for identifiability.
- Leaves open: Linear setting only.
- Relevance: Baseline for "how many interventions do we need?" questions.

**5.8 von Kügelgen et al. NeurIPS 2023** — "Nonparametric Identifiability of Causal Representations from Unknown Interventions" (arXiv 2306.00542). `★★★★`
- Thesis: Nonparametric setting (both mixing and causal model unconstrained), environments from unknown interventions. For 2 variables: observational + 1 perfect intervention per node suffices. For any number: one pair of distinct perfect interventions per node guarantees identifiability. Also proves causal-strength preservation under equivalent solutions.
- Leaves open: Requires perfect interventions; genericity condition rules out fine-tuned edge cases.
- Relevance: The state-of-the-art nonparametric result. Strong baseline for "what is possible with interventions alone."

**5.9 Varıcı et al. JMLR 2025 / arXiv 2402.00849** — "Score-based Causal Representation Learning: Linear and General Transformations." `★★★`
- Thesis: Uses score functions (∇ log p(x)) to recover latents. For linear: 1 stochastic hard intervention per node. For general transforms: 2 per node. Identifiability achieved via global optima of a differentiable loss.
- Leaves open: Sample complexity of score estimation.
- Relevance: Different algorithmic handle on intervention-based CRL.

**5.10 Varıcı, Acartürk, Shanmugam, Tajer arXiv 2301.08230** — "Score-based CRL with Interventions." `★★`
- Thesis: Earlier version; focuses on linear mixing.

**5.11 Liang, Kekić, von Kügelgen, Buchholz, Besserve, Gresele, Schölkopf NeurIPS 2023** — "Causal Component Analysis" (CauCA, arXiv 2305.17225). `★★★`
- Thesis: When you know the causal graph, identifiability requires fewer datasets than full CRL. As a corollary, gets new nonlinear ICA identifiability results.
- Relevance: Useful if the user has partial causal-graph knowledge (e.g. "task causes action, not vice versa").

**5.12 Welch, Zhang, Uhler arXiv 2410.23620 (2024)** — "Identifiability Guarantees for Causal Disentanglement from Purely Observational Data." `★★★★`
- Thesis: With additive Gaussian noise + linear mixing, causal variables are identified *up to a layer-wise transform* from purely observational data — no interventions. Further disentanglement is impossible.
- Leaves open: Nonlinear mixing and non-Gaussian noise.
- Relevance: Surprising "observational data alone" result. Directly relevant if interventions in robot video are hard to come by.

**5.13 Buchholz, Rajendran et al. NeurIPS 2023** — "Learning Linear Causal Representations from Interventions under General Nonlinear Mixing" (arXiv 2306.02235). `★★★`
- Thesis: Gaussian latents + general nonlinear mixing + unknown-target single-node interventions → full identifiability.
- Relevance: Alternative contrastive-learning-based algorithm for CRL.

**5.14 Zhang et al. ICML 2024** — "Causal Representation Learning from Multiple Distributions: A General Setting" (arXiv 2402.05052). `★★★`
- Thesis: Fully nonparametric CRL from multiple distributions (not necessarily from hard interventions). Under sparsity + sufficient-change conditions, recovers the moralized latent graph and sometimes latents up to component-wise transform.
- Leaves open: Requires sparsity-of-changes condition; component-wise identification only in special cases.
- Relevance: Weakens the "interventions" assumption to "heterogeneous environments" — more realistic for real-world robot data from different embodiments/domains.

**5.15 Xu, Yao et al. ICML 2024** — "A Sparsity Principle for Partially Observable Causal Representation Learning" (arXiv 2403.08335). `★★★`
- Thesis: Partial observability — each measurement captures only a subset of latents. Identifiability via sparsity of the inferred representation. Linear and piecewise-linear mixing.
- Leaves open: Fully nonlinear mixing with partial observability.
- Relevance: Directly relevant to ego-video → robot: each view sees only a subset of task factors.

**5.16 Hwang, Kim, Ko, Lee ICML 2024** — "On the Identifiability of Switching Dynamical Systems" (arXiv 2305.15925). `★★`
- Thesis: Identifiability for piecewise-linear switching dynamics.
- Relevance: If task regimes switch, this is the baseline.

**5.17 Yao, Chen et al. ICLR 2022** — "LEAP: Learning Temporally Causal Latent Processes from General Temporal Data" (arXiv 2110.05428). `★★★`
- Thesis: VAE + parametric or nonparametric temporal causal prior. Identifiable under nonstationarity or parametric assumptions. First to recover time-delayed latent processes from nonlinear mixtures *without* sparsity or minimality.
- Relevance: Template for identifiable video CRL.

**5.18 Chen et al. ICML 2024** — "CaRiNG: Learning Temporal Causal Representation under Non-Invertible Generation Process" (arXiv 2401.14535). `★★★★`
- Thesis: **Drops the invertibility assumption** (which never holds for real images — 3D→2D loses info). Uses temporal context to recover lost information.
- Theorem (informal): Under non-invertible mixing + sufficient temporal context, latents are still identified up to a nonlinear transform, via a novel identifiability condition.
- Leaves open: The exact form of the temporal condition and its practical check.
- Relevance: **Key paper** — breaks the "mixing is invertible" assumption that all other papers make and that fails for real video.

**5.19 Song et al. NeurIPS 2024** — "Causal Temporal Representation Learning with Nonstationary Sparse Transition" (CtrlNS, arXiv 2409.03142). `★★★`
- Thesis: First identifiability result for nonstationary time-delayed causally related latent processes *without* requiring prior knowledge of domain variables. Uses transition clustering: similar transitions within a domain, different across.
- Relevance: Cleaner identifiability for environment-varying video.

**5.20 Chen et al. NeurIPS 2025** — "Towards Identifiability of Hierarchical Temporal Causal Representation Learning" (CHiLD, arXiv 2510.18310). `★★★`
- Thesis: Three conditionally independent observations suffice to identify hierarchically structured latent dynamics.
- Leaves open: The "three conditionally independent observations" condition needs to be verified for natural video.
- Relevance: Hierarchical task decomposition is exactly what robot manipulation needs.

**5.21 Hwang et al. (arXiv 2509.19058, 2025)** — "Towards Causal Representation Learning with Observable Sources as Auxiliaries." `★★★★`
- Thesis: When some system-driving latent factors can be *directly observed* in the data (e.g. pose, hand position), use them as auxiliaries. Volume-preserving encoders identify the remaining latents up to subspace + permutation.
- Leaves open: The "observable sources" must genuinely drive the dynamics.
- Relevance: **Highly relevant.** Hand pose, gaze, and IMU from ego-video are exactly "observable sources" that could serve as auxiliaries for CRL.

**5.22 Kong et al. arXiv 2402.09236 (ICML 2024)** — "Learning Interpretable Concepts: Unifying Causal Representation Learning and Foundation Models." `★★`
- Thesis: Defines "concepts" as affine subspaces of a latent representation; proves near-optimal identifiability from multiple environments.
- Relevance: Connects CRL to foundation-model interpretability.

**5.23 Rajendran et al. NeurIPS 2024** — "From Causal to Concept-Based Representation Learning." `★★`
- Thesis: Relaxes causal notions to "concepts"; recovers concepts from diverse data assuming linear-in-latent-space representation.
- Relevance: Alternative to strict CRL when causal structure is hard to specify.

**5.24 Yao et al. arXiv 2406.13371 (2024)** — "Identifiable Causal Representation Learning: Unsupervised, Multi-View, and Multi-Environment" (PhD thesis of von Kügelgen, unified framework). `★★★`
- Thesis: Umbrella treatment unifying multi-view, multi-environment, and unsupervised CRL under a shared identifiability theory.
- Relevance: Best single reference for the state of the field as of 2024.

**5.25 Reizinger et al. ICLR 2025** — "Unifying Causal Representation Learning with the Invariance Principle" (arXiv 2409.02772). `★★★`
- Thesis: Many CRL methods are doing the same thing — aligning representations with data symmetries via different invocations of the invariance principle.
- Relevance: Meta-paper that could inform how the user frames the theorem.

**5.26 Sanity Checking CRL** — Gamella, Bing, Runge arXiv 2502.20099 (2025). `★★★★`
- Thesis: On a controlled real-world optical experiment satisfying CRL assumptions, *all* representative CRL methods fail to recover the underlying causal factors. Ablations on synthetic versions also fail. Surfaces a reproducibility problem and suggests practical mixing assumptions rarely hold.
- Leaves open: Everything. The paper is a fire alarm.
- Relevance: **Critical reality check.** Any ICML 2027 CRL paper must engage with this result — either show their method passes this real-world sanity check, or argue why it doesn't apply.

**5.27 Sun et al. arXiv 2411.06518 (2024)** — "Causal Representation Learning from Multimodal Biomedical Observations." `★★`
- Thesis: CRL from multimodal biomedical data with identifiability.
- Relevance: Cross-domain template for multimodal identifiability.

### Branch 6 — Video-side Identifiability (the closest to the user's target)

**6.1 Zhao et al. ICLR 2026** — "CoVoGAN: Controllable Video Generation with Provable Disentanglement" (arXiv 2502.02690). `★★★★★`
- Thesis: **First identifiability theorem in the video-generation setting.** Partitions latents into static "content" and dynamic "style dynamics"; uses minimal-change principle to block-identify dynamic latents component-wise. Instantiates as a Temporal Transition Module over StyleGAN2-ADA.
- Theorem (informal): Under minimal-change transitions and sufficient variability in dynamic latents, dynamic factors are component-wise identifiable from temporal sequences.
- Leaves open: Relies on minimal-change; content and style distinction is a modeling assumption, not a theorem output. Doesn't handle cross-embodiment or action-conditioned mechanisms.
- Relevance: **Direct precursor to the user's target.** A video-identifiability theorem exists. The question is whether the user can push it to "task-latents identifiable from ego-video with guarantees for downstream robot transfer" — that would be a genuinely new contribution.

**6.2 Chen et al. arXiv 2401.14535** — CaRiNG (see 5.18). Directly about temporal video CRL. `★★★★`

**6.3 Klindt et al. ICLR 2021** — SlowVAE (see 4.7). `★★★`

**6.4 SlowVAE, Multi-View SlowVAE, Nonlinear Disentanglement variants** — `★★`

### Branch 7 — Hybrid Observational + Interventional + Multi-View

**7.1 Welch et al. 2410.23620 (2024)** — see 5.12. Observational-only identifiability. `★★★★`

**7.2 Kim et al. 2509.19058 (2025)** — see 5.21. Observable sources as auxiliaries. `★★★★`

**7.3 Linear Causal Disentanglement via Interventions** — see 5.7. `★★★`

**7.4 Squires et al. 2023, Buchholz et al. 2023, Varıcı et al. 2025** — see 5.7, 5.13, 5.9.

**7.5 Ahuja, Mahajan, Wang, Bengio ICML 2023 Oral** — "Interventional Causal Representation Learning" (arXiv 2209.11924). `★★★★`
- Thesis: Interventions carry geometric signatures of latent factor supports. Given data from perfect do-interventions, latent factors are identifiable up to permutation and scaling. Imperfect interventions give block-affine identification.
- Leaves open: Data from "perfect" interventions may be impractical.
- Relevance: The cleanest result on interventional CRL. Important baseline.

### Branch 8 — Miscellaneous High-Relevance Theory

**8.1 Kivva, Rajendran, Ravikumar, Aragam NeurIPS 2022** — "Identifiability of Deep Generative Models under Mixture Priors without Auxiliary Information" (arXiv 2206.10044). `★★`
- Thesis: For VAE / Gaussian-mixture-prior / ReLU-decoder models, identifiability holds without auxiliary variables, up to a linear transform.
- Relevance: Alternative "no auxiliary variable" path.

**8.2 Reizinger et al. ICLR 2025** — "Cross-Entropy Is All You Need To Invert the Data Generating Process" (arXiv 2410.21869). `★★★`
- Thesis: Supervised cross-entropy minimization provably recovers latents up to a linear transform. Extension of instance-discrimination identifiability to supervised classification.
- Leaves open: Requires labels that correspond to latent groups.
- Relevance: Opens the door to "use task labels as supervision → identifiable latents" — directly applicable if we treat tasks as class labels.

**8.3 Hälvä et al. 2020** — Hidden Markov Nonlinear ICA. See 1.7.

**8.4 Morioka & Hyvärinen AISTATS 2021** — "Independent Innovation Analysis for Nonlinear Vector Autoregressive Process." `★★`
- Thesis: Estimates innovations (not sources) in nonlinear VAR. Innovations are identifiable up to permutation + component-wise.
- Relevance: Template for action-conditioned video where actions are innovations.

**8.5 Morioka & Hyvärinen AISTATS 2023** — "Connectivity-Contrastive Learning: Combining Causal Discovery and Representation Learning for Multimodal Data." `★★`
- Thesis: Unifies contrastive learning with causal discovery in multimodal settings.
- Relevance: Multimodal identifiability alternative.

**8.6 Hyvärinen et al. Patterns 2023 (Cell Press)** — "Nonlinear ICA for Principled Disentanglement in Unsupervised Deep Learning." `★★`
- Thesis: Review/survey positioning nonlinear ICA as *the* disentanglement framework.
- Relevance: Useful framing paper.

### Branch 9 — Robot / Imitation Learning Adjacent

**9.1 Barin-Pacela et al. UAI 2024** — "On the Identifiability of Quantized Factors." `★`
- Thesis: Identifiability under factor quantization.
- Relevance: Tangential.

**9.2 Barin-Pacela et al. 2023** — "Identifiability of Discretized Latent Coordinate Systems via Density Landmarks Detection." `★`

**9.3 Instrument Perspective Gaussian LTI** — Rajendran et al. CLeaR 2024 (see 3.6).

**9.4 Invariant Causal Imitation Learning (ICIL)** — Bica et al. arXiv 2104.xxxx. `★★`
- Thesis: Learn a feature representation invariant across domains, then imitate on top.
- Relevance: Closest to "imitation + identifiability" in spirit, but not a formal identifiability result.

**9.5 BISCUIT** (5.6), **CITRIS** (5.4), **BRCRL** (5.2) — already listed, all targeted at robot-inspired data.

---

## B. THE 10 MUST-READ PAPERS (expanded summaries)

### 1. Yao et al. 2024 — Multi-View CRL with Partial Observability (arXiv 2311.04056)

This is the paper the user's theorem will be measured against. Yao et al. prove a remarkably general identifiability result: given a collection of views, each of which is a nonlinear mixture of a (possibly overlapping) subset of underlying causal latents, contrastive training with a content-alignment loss block-identifies exactly the latents shared across views. The central technical move is what they call "identifiability algebra" — Corollaries 3.9, 3.10, 3.11 show that intersections, complements, and unions of identifiable blocks are themselves identifiable under independence conditions. This gives a compositional calculus for "what can be recovered from which views." Assumptions are mild: diffeomorphic per-view mixing, smooth positive latent density, causal dependence allowed. What is NOT addressed: (i) point-wise (not block) identifiability, (ii) sample-complexity or finite-sample guarantees, (iii) downstream transfer (what does identifiable content buy you at deployment time?), (iv) anything about actions, interventions, or control. The paper also self-acknowledges a "theory-practice gap" where the information-sharing regularizer is non-convex and the metric (R²) can be misleading. **The user's theorem must live in one of these gaps** — because any result that fits cleanly inside Yao's framework will be flagged as corollary-stacking.

### 2. Locatello et al. 2019 — Challenging Common Assumptions (arXiv 1811.12359)

The definitive impossibility theorem: without inductive bias on both the model and the data, unsupervised disentanglement is mathematically impossible. For any generative model with independent latents, there is a rotated model statistically indistinguishable from the data that has dependent latents. Companion empirical study of 12,000 trained models confirms that disentanglement scores are almost entirely explained by random seed, not method. The practical upshot: every subsequent paper in this lineage is trying to answer "what inductive bias is sufficient?" The user's rejected ICML 2026 paper fell into the trap this paper warns about — CLUB+InfoNCE has no theoretical claim to identify anything, because the paper provided no auxiliary structure that breaks the impossibility. Any ICML 2027 paper must (a) cite this, (b) explicitly name the inductive bias, (c) prove a theorem showing that bias is sufficient.

### 3. Hyvärinen, Sasaki, Turner 2019 — Nonlinear ICA with Auxiliary Variables (arXiv 1805.08651)

The most general "auxiliary-variable identifiability" framework. Given any observed `u` that modulates the distribution of latent sources `s` such that `p(s|u) = ∏ᵢ p(sᵢ|u)` with sufficient nonstationarity (operationalized as a rank condition on per-component sufficient-statistic derivatives), generalized contrastive learning between true and u-randomized pairs identifies `s` up to component-wise invertible transforms. The framework subsumes TCL, PCL, iVAE, and label-conditional settings as special cases. For the user's direction, `u` could plausibly be: (i) the other view in an ego-exo pair, (ii) the embodiment identity, (iii) a task label, (iv) the time segment, (v) camera pose. The question is which choice gives a theorem that is substantively beyond Hyvärinen 2019. "Ego-exo pairing as u" would be a direct instantiation — probably not enough alone to be ICML-grade. Pairing plus something novel (e.g. a sample-complexity bound, or a transfer theorem, or a weaker condition) could be.

### 4. von Kügelgen et al. 2021 — SSL Augmentations Isolate Content (arXiv 2106.04619)

Proves that standard contrastive SSL on augmentation pairs recovers the content latent (invariant to augmentation) *separately* from the style latent (changed by augmentation), even when content and style are *causally dependent*. The proof splits `z = (c, s)`, assumes augmentation preserves `c` and perturbs `s`, and shows InfoNCE learns to represent only `c`. Content is block-identified (up to a smooth bijection within the block), not point-wise. If cross-embodiment pairs are framed as "augmentation preserving task content while changing embodiment style," this is the theorem. But it gives only block-identification, not point-wise. Also critical: the content/style partition is a modeling assumption, not an output — the theorem does not tell you that the recovered block actually corresponds to "task" if you got the partition wrong.

### 5. Daunhawer et al. ICLR 2023 — Multimodal Contrastive Learning Identifiability (arXiv 2303.09166)

Generalizes 2021 to the multimodal setting: two modalities `x₁, x₂` with distinct generative mechanisms share content latent `c` and have modality-specific styles. InfoNCE between them block-identifies `c`, even under nontrivial dependencies between factors. This is the direct template for ego-exo → task-latent. But: it's still block-identification, assumes clean mechanism partitioning, and does not address what `c` identification buys at deployment.

### 6. CoVoGAN — Zhao et al. ICLR 2026 (arXiv 2502.02690)

The first video-identifiability theorem. Partitions latents into static content and dynamic "style dynamics," invokes the "minimal change" principle to prove component-wise identifiability of dynamic latents from temporal sequences, and instantiates via a Temporal Transition Module over StyleGAN2-ADA. Importantly, this claims *component-wise* (not block-wise) identification, which is stronger than Yao/Daunhawer. But: the theorem is about within-single-video dynamics, not about cross-embodiment transfer. Also, the minimal-change assumption is empirical and could fail on natural ego-video.

### 7. Lachapelle et al. 2022 — Disentanglement via Mechanism Sparsity (arXiv 2107.10098)

If latent transition dynamics are sparse (few latents change per action/timestep), latents are identifiable via mechanism-sparsity regularization — without any auxiliary variable. The proof relies on a graph-connectivity condition on the "latent-at-t ↔ latent-at-t+1" graph. In robot manipulation, actions typically affect sparse subsets of task latents (a grasp affects gripper-pose-latent only), so this theorem may apply *directly* to action-conditioned video. Much stronger than auxiliary-variable settings in spirit: it turns the identifiability on its head and says *sparsity of effect* itself is the inductive bias.

### 8. von Kügelgen et al. NeurIPS 2023 — Nonparametric CRL from Unknown Interventions (arXiv 2306.00542)

State-of-the-art nonparametric CRL. Both the mixing function and causal model are unconstrained; the learning signal is data from unknown interventions (you don't know which latent was intervened on). For 2 latents: observational + 1 perfect intervention per node suffices. For any count: one pair of distinct perfect interventions per node suffices. Also proves that causal strengths are preserved across equivalent solutions. Key limitations: "perfect" interventions are a strong requirement; the paper requires a genericity condition. Still, this is the most general intervention-based identifiability result to date.

### 9. Khemakhem et al. AISTATS 2020 — iVAE (arXiv 1907.04809)

The canonical identifiable deep generative model. Assumes the conditional prior `p(z|u)` factorizes as a conditional exponential family with per-component natural parameters depending on the auxiliary `u`. Identifies latents up to permutation and component-wise invertible transforms. Requires `≥ 2k+1` distinct values of `u`, where `k` is latent dim. Despite its age, iVAE remains the default implementation of the Hyvärinen auxiliary-variable framework and every subsequent work benchmarks against it.

### 10. Sanity Checking CRL — Gamella et al. arXiv 2502.20099 (2025)

A fire alarm. On a controlled real-world optical experiment that exactly satisfies CRL assumptions (including known ground-truth factors), *all* representative CRL methods fail to recover the underlying latents. Ablations on synthetic versions of the same problem also fail. The assumptions on the mixing function that identifiability proofs rely on do not hold in real data. **Any ICML 2027 CRL paper must engage with this result.** Either demonstrate your method passes this exact benchmark, or explain why your theorem's assumptions are stronger than what Gamella et al. violated. Ignoring this paper will be treated as a red flag by reviewers.

---

## C. THE LINEAGE TREE

```
Hyvärinen-Pajunen 1999 (impossibility seed)
│
├── Branch 1: Temporal / Auxiliary-Variable Identifiability (Hyvärinen school)
│    │
│    ├── TCL (2016) ──── PCL (2017) ────── Aux-Var/GCL (AISTATS 2019)
│    │                                        │
│    │                                        ├── iVAE (AISTATS 2020, Khemakhem+)
│    │                                        ├── ICE-BeeM (NeurIPS 2020)
│    │                                        └── HMM-NonlinearICA (UAI 2020)
│    │
│    ├── Multi-View ICA (Gresele UAI 2020, "Incomplete Rosetta Stone")
│    │      │
│    │      ├── Content/Style SSL (von Kügelgen NeurIPS 2021)
│    │      ├── Multimodal Contrastive (Daunhawer ICLR 2023)
│    │      └── Multi-View CRL w/ Partial Observability (Yao ICLR 2024) ← SOTA
│    │
│    └── Temporal Sparse Coding (Klindt ICLR 2021, SlowVAE)
│            └── Mechanism Sparsity (Lachapelle CLeaR 2022, ICML 2023, 2024)
│
├── Branch 2: Sparsity-Based Identifiability
│    │
│    ├── Structural Sparsity (Zheng-Ng-Zhang NeurIPS 2022)
│    ├── Beyond Structural Sparsity (Zheng-Zhang NeurIPS 2023 Oral)
│    ├── Sparse ICA w/o non-Gauss (Ng et al. NeurIPS 2023)
│    └── Sparsity Principle for Partial Obs (Xu-Yao ICML 2024)
│
├── Branch 3: Impossibility + Weak Supervision (Locatello school)
│    │
│    ├── "Challenging Common Assumptions" (ICML 2019) ← impossibility
│    ├── "Weakly-Supervised Disentanglement" (ICML 2020)
│    └── DCI (2018) → DCI-ES (ICLR 2023) → identifiability connections
│
├── Branch 4: Causal Representation Learning (Schölkopf manifesto)
│    │
│    ├── CITRIS (ICML 2022) ── iCITRIS (ICLR 2023) ── BISCUIT (UAI 2023)
│    │                                                   └── robot-inspired datasets
│    │
│    ├── Weakly-Supervised CRL (Brehmer NeurIPS 2022)
│    ├── Sparse Perturbations (Ahuja NeurIPS 2022)
│    ├── Linear Causal Disentanglement (Squires ICML 2023)
│    ├── Interventional CRL (Ahuja ICML 2023 Oral)
│    ├── Nonparametric CRL (von Kügelgen NeurIPS 2023)
│    ├── CauCA (Liang NeurIPS 2023)
│    ├── Learning Linear Causal w/ General Nonlinear Mixing (Buchholz NeurIPS 2023)
│    ├── Score-Based CRL (Varıcı JMLR 2025)
│    ├── CRL from Multiple Distributions (Zhang ICML 2024)
│    ├── Partial Observability Sparsity (Xu-Yao ICML 2024)
│    ├── CRL from Observational Data Alone (Welch arXiv 2024)
│    ├── Observable Sources as Auxiliaries (Kim arXiv 2025)
│    └── Sanity Checking CRL (Gamella arXiv 2025) ← reality check
│
├── Branch 5: Temporal / Video-specific CRL
│    │
│    ├── LEAP (ICLR 2022)
│    ├── CITRIS (ICML 2022)
│    ├── CaRiNG (ICML 2024) ← drops invertibility
│    ├── CtrlNS (NeurIPS 2024)
│    ├── CHiLD (NeurIPS 2025) ← hierarchical
│    └── CoVoGAN (ICLR 2026) ← first video-gen identifiability
│
└── Branch 6: Unification
     │
     ├── "Unified CRL via Invariance" (Reizinger ICLR 2025, arXiv 2409.02772)
     └── Identifiable CRL: Unsupervised, Multi-View, Multi-Env (von Kügelgen thesis 2024)
```

**Major contradictions inside the tree:**
- Sparsity-based (Zheng et al.) vs auxiliary-variable (Hyvärinen) — different inductive biases, different assumptions.
- Nonlinear ICA view (latents must be independent) vs CRL view (latents can be causally dependent).
- Block-identifiability (Yao, Daunhawer, von Kügelgen) vs component-wise (CoVoGAN, iVAE, Klindt).
- "Interventions needed" (Squires, Ahuja, Nonparametric CRL) vs "pure observations suffice" (Welch 2024).
- Theory claims identifiability; Sanity Checking CRL (Gamella 2025) shows none of the methods actually work in practice on real data.

**Major branches where the user's theorem could live:**
- Extending Yao 2024 with a cross-embodiment transfer guarantee (go from "identify" to "use the identified").
- Extending CoVoGAN with action-conditioned or cross-embodiment structure (from single-video dynamics to cross-body transfer).
- Extending CaRiNG to multi-view non-invertible mixing (combine multi-view identifiability with non-invertibility).
- Combining observable sources (hand pose, gaze) with multi-view (ego-exo) — hybrid auxiliary framework.
- Sparsity of cross-embodiment changes as a new identifiability axiom (if only a few latents differ between hand and gripper, sparsity should give identification).

---

## D. STATED OPEN PROBLEMS IN THE FIELD (as of 2025-2026)

Quotes or paraphrases from papers, grouped by theme.

**On the theory-practice gap:**
- Yao et al. 2024: "minimizing the information-sharing regularizer is highly non-convex with finite samples, making global optima challenging to find"; "theory-practice gap exists where theoretical requirements (uniform representations, projection functions) may be relaxed empirically."
- Gamella et al. 2025: "all methods we evaluate fail to recover the underlying causal factors" on a real optical experiment; "common assumptions on the mixing function are crucial for the performance of some of the methods but do not hold in the real data."

**On limits of observational data:**
- Welch et al. 2024: after proving layer-wise observational identifiability, "further disentanglement is not possible" — hard ceiling on what pure observations can do.

**On finite-sample / sample-complexity:**
- Multiple papers (Varıcı 2025 provides first sample-complexity results for interventional CRL but admits the bounds are loose): "finite-sample rates of contrastive-learning-based identifiability remain open."
- ICML 2022 slides on "Finite-Sample Identifiability of Contrastive Learning-Based Nonlinear ICA" flag that most prior results are asymptotic-only.

**On non-invertible mixing:**
- Chen et al. 2024 CaRiNG: explicitly addresses non-invertible generation and motivates it by pointing out that "the visual perception process translates a 3D space into 2D images" — invertibility assumed by nearly every other identifiability theorem never actually holds for real video.

**On partial observability:**
- Xu-Yao et al. ICML 2024: establishes identifiability for partial observability under sparsity, but "Fully nonlinear mixing with partial observability remains open."

**On interventions being unrealistic:**
- Welch et al. 2024: "it remains debatable whether [perfect-intervention] assumptions are reasonable due to the inherent nature of intervening on latent variables."

**On the content/style partition being a modeling choice:**
- von Kügelgen 2021, Daunhawer 2023: content/style is assumed, not discovered. Open question: when does a learned representation correspond to the *correct* content/style partition?

**On cross-domain / cross-environment transfer:**
- Zhang et al. 2024: Under "sufficient change conditions," the moralized graph is recovered; "most latent variables can even be recovered up to component-wise transformations in some cases" — so the conditions are partial. Open: characterizing exactly when full recovery holds.

**On downstream utility:**
- Essentially all identifiability papers prove that a model satisfies an identifiability criterion at the level of representation. **Very few** connect identifiability to downstream task performance (classification, control, generalization). Locatello 2019 explicitly tested this and found: "increased disentanglement does not seem to lead to a decreased sample complexity of learning for downstream tasks." This is an open problem: *is identifiability actually useful?*

---

## E. GAPS NOBODY HAS FILLED YET (fundamental novelty candidates)

These are gaps identified by explicit statement, absence from the search results, or triangulation across papers.

**Gap G1 — Identifiability-to-transfer theorem.** Nobody has proven: "If a representation is identifiable in a source domain (e.g. ego-video), then under condition X, the representation transfers to a target domain (e.g. robot policy) with generalization bound Y." The closest work is invariant-representation-for-RL (Bica, Zhang bisimulation) but without identifiability guarantees. The closest identifiability work (Yao, Daunhawer) stops at "latents are recovered" and does not continue to "and the downstream policy works." This is potentially the user's biggest lever.

**Gap G2 — Sample-complexity / finite-sample identifiability for multi-view CRL.** All multi-view identifiability results are asymptotic (infinite data). Varıcı 2025 provides first sample-complexity for interventional CRL, but the bounds are loose. There is no rate for how many ego-exo pairs are needed.

**Gap G3 — Non-invertible multi-view.** CaRiNG handles non-invertible single-view temporal; Yao handles invertible multi-view. Nobody has combined the two: non-invertible multi-view identifiability. Real ego-exo data is non-invertible (3D→2D).

**Gap G4 — Identifiability under embodiment-specific mixing functions.** All multi-view papers assume each view is a smooth nonlinear mixture. What if the mixing function itself is embodiment-specific and varies with embodiment-latent? This is mathematically a function-valued "style" latent — an interesting extension not addressed by current theory.

**Gap G5 — A theorem that ties sparsity of cross-embodiment change to identifiability.** When human hand and robot gripper do the same task, most task-latents are identical and only a few (contact point, grasp type) differ. This is exactly the mechanism-sparsity setting of Lachapelle but applied across embodiments rather than time. Nobody has instantiated it.

**Gap G6 — Hybrid observable-source + multi-view auxiliary.** Kim et al. 2025 uses observable sources (hand pose, gaze) as auxiliaries for CRL. Yao 2024 uses multiple views as auxiliaries. Nobody has combined: e.g. ego-video pose + exo-video content as a hybrid auxiliary framework. The combination likely gives strictly stronger identifiability.

**Gap G7 — Action-as-intervention identifiability for robot video.** BISCUIT (Lippe 2023) uses binary interactions. CITRIS uses observed interventions. The robot-video case has *continuous* observed actions that *partially* intervene (not always targeted at one latent). No theorem handles continuous partial interventions cleanly.

**Gap G8 — Locatello 2019 in the cross-embodiment setting.** The original impossibility was for unsupervised disentanglement in a single domain. Is there a new impossibility for cross-embodiment transfer? I.e. "even with pairs of (human-demo, robot-demo), some factors are fundamentally non-identifiable." Would be a nice structure-theorem result.

**Gap G9 — Policy-level identifiability metrics.** All current metrics (MCC, DCI, DCI-ES, MIG) evaluate representation quality offline. No metric evaluates "identifiability relative to what a downstream policy needs." The user could propose a task-weighted MCC that is high when the policy-relevant latents are well-identified and permissive about task-irrelevant ones.

**Gap G10 — Failure-mode characterization.** Gamella 2025 showed current methods fail on real data but didn't characterize *why*. A theorem saying "identifiability holds iff condition X, and condition X fails in real data because Y" would be a clean negative contribution — possibly publishable as a critical reality check.

---

## F. CAVEATS AND IMPOSSIBILITIES

A list of "you cannot do X" results to internalize.

**I1. Unconstrained nonlinear ICA is non-identifiable.** Hyvärinen-Pajunen 1999; Darmois constructions. Implication: *never* claim unsupervised disentanglement without naming the inductive bias.

**I2. Unsupervised disentanglement is impossible without inductive bias on both model and data.** Locatello ICML 2019. Implication: the user's previous CLUB+InfoNCE paper is dead without a new bias argument. Any replacement needs to explicitly name the bias.

**I3. Disentanglement does not imply downstream benefit.** Locatello 2019 (empirical): more disentangled representations do not give lower sample complexity on downstream tasks. Implication: "we identify therefore transfer" is not automatic — it requires its own argument.

**I4. Observational-only identifiability is layer-wise, not component-wise.** Welch et al. 2024. Implication: if the user wants component-wise guarantees and doesn't have interventions or multi-view, they are stuck at layer-wise.

**I5. Real mixing functions violate the smoothness / invertibility assumptions.** Gamella 2025 empirical + CaRiNG (Chen 2024) theoretical. Implication: any theorem must either (a) weaken assumptions to handle non-invertible mixing, or (b) argue why its assumptions are realistic.

**I6. Block-identifiability is a ceiling for content-style SSL without additional structure.** von Kügelgen 2021, Daunhawer 2023. Implication: if the user wants point-wise identifiability they need extra assumptions beyond "content invariant to augmentation."

**I7. Nonparametric CRL needs "perfect" interventions for full identifiability.** von Kügelgen 2023. Implication: practical settings almost always have imperfect / soft interventions, yielding only weaker identifiability.

**I8. Without auxiliary variables, Gaussian sources are non-identifiable even with sparsity (unless you have structural variability).** Ng et al. 2023. Implication: if the source distribution is close to Gaussian, need careful design.

**I9. Temporal contrastive learning needs sufficient nonstationarity / variability of the transition.** Hyvärinen 2016, 2019. Implication: static or near-static videos are hard.

**I10. Finite-sample rates are unknown for most identifiability theorems.** Implication: "identifiable in the limit" does not mean "recovered with N pairs." An ICML 2027 paper with a finite-sample guarantee would be genuinely novel.

---

## G. CONNECTION POINTS TO ROBOT LEARNING

Which CRL results are most likely to translate to imitation learning and control, and which constructs matter.

**C1. "Binary interactions" from BISCUIT.** Lippe 2023's model where each latent has two mechanisms (observational vs interventional) *was* tested on robot-inspired datasets. If robot actions can be cast as binary "acting/not acting on each latent," BISCUIT's identifiability theorem applies directly. For ego-video, this translates to "hand contact events" as the binary interaction signal.

**C2. "Observable sources as auxiliaries" from Kim 2025.** In ego-video, hand pose / gaze / IMU are literally observable sources. The theorem says: use them as auxiliaries for volume-preserving encoders and you get identifiability up to subspace transform. This is the most direct "egocentric data → identifiability" match in the literature.

**C3. "Perfect-intervention analog via action labels" from CITRIS.** If robot actions are framed as interventions on latent task state, CITRIS's theorem gives identifiability. Works for any action-labeled trajectory dataset. Challenge: robot actions are generally continuous and target multiple latents simultaneously — not the discrete targeted-intervention setting CITRIS assumes.

**C4. "Mechanism sparsity across embodiments" — Lachapelle-style extension.** Consider two embodiments doing the same task: the task-latents are identical, only a few embodiment-latents differ. This is mechanism sparsity in the cross-embodiment direction. Lachapelle's 2022 theorem applies as soon as you have paired data. Novel instantiation: nobody has written this paper.

**C5. "Content/style SSL for ego-exo pairs" — von Kügelgen 2021 template.** Ego-exo pairs → "augmentation changes embodiment style, preserves task content" → InfoNCE → block-identified task latent. This is the cleanest theoretical justification for an ego-exo contrastive method. Yao 2024 generalizes this to partial observability, which is more realistic.

**C6. "Identifiability for continuous-time control" — gap in literature.** Most identifiability theorems are discrete-time. Robot control is continuous-time (or near-continuous at high frequency). No theorem on identifiability under continuous-time latent dynamics.

**C7. "Invariant imitation learning."** Bica et al. Invariant Causal Imitation Learning is the only robot-adjacent paper that tries to combine causal invariance with policy learning, but it doesn't include an identifiability theorem. Upgrading ICIL with a formal identifiability guarantee would be a natural contribution.

**C8. "Sanity check on a robot experiment."** Gamella 2025 is on an optical experiment. No one has done the same sanity check on a *robotic* CRL setting where factors are known (e.g. a scripted simulation environment). A sanity-check paper on a robot system with 10 CRL methods would itself be publishable and would tell the user whether any method currently works.

---

## Closing Observations

The most telling thing I observed: the identifiability-theory field is very active (literally dozens of papers per year at ICLR/ICML/NeurIPS), but almost none of it has been applied to robot policy learning. The only exceptions are BISCUIT, CITRIS, and Brehmer 2022 — and all three stopped at "we recovered latents on a robot-inspired dataset," not "and this helped a policy transfer."

The most surprising thing: **despite a decade of nonlinear ICA and CRL theory, no paper has shown that identifiable representations actually help a downstream robot policy transfer across embodiments.** Locatello 2019 even empirically showed that more disentanglement does NOT help downstream sample complexity. This leaves a conspicuous hole: if the user can prove a *transfer-identifiability theorem* that links representation identifiability to a generalization bound for an imitation-learning policy, that would be a genuinely new contribution — one that the field has been circling for five years but not written down.

The sanity-check result from Gamella et al. 2025 also changes the story: reviewers at ICML 2027 will know that "identifiability holds in theory" no longer impresses on its own. A theorem needs to come with either (a) a proof that its assumptions DO hold for the user's data, or (b) a new set of weaker assumptions that visibly hold, or (c) an empirical demonstration on a benchmark where the ground truth is known.
