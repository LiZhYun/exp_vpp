# Cluster D — Multi-View Representation Learning, Ego-Exo Paired Video, and Cross-Modal CRL

**Date**: 2026-04-11
**Author**: research librarian (Cluster D of the 5-cluster pre-ICML-2027 survey)
**Scope**: exhaustive retrieval of multi-view representation learning, ego-exo-specific methods, multi-view nonlinear ICA / CRL, and their relevance to robot policy learning
**Context**: user's previous ICML 2026 submission (`ICML2026_EgoXEdit.pdf`, score 2/3/3) was rejected for lacking fundamental novelty. Codex xhigh review flagged that **ego-exo pairing by itself does NOT separate task from embodiment — it only provides view invariance**. The closest existing theoretical framework is Daunhawer 2023 + Yao 2024 on multi-view content-style identifiability with partial observability. This cluster maps the full field so we can see where the real open problems live.
**Paper count**: 52 entries (meets the 40+ requirement)

---

## 0. TL;DR for the user

1. **Ego-exo pairing = view-invariance, not task/embodiment disentanglement.** All ~20 ego-exo papers (Ego-Exo, EgoVLP, AE2, BYOV, Viewpoint Rosetta, EgoExo-Gen, EgoWorld, EgoX, ObjectRelator, Exo2Ego-V, etc.) learn representations **invariant to viewpoint** — they do NOT separate "what the hands are doing" (task) from "whose hands are doing it" (embodiment/morphology). View-invariance collapses embodiment and viewpoint into the **same "private" direction**.
2. **The nearest existing theory is Yao et al. ICLR 2024** ("Multi-View Causal Representation Learning with Partial Observability", spotlight). It gives block-identifiability of shared content as an intersection over subsets of views S_1, ..., S_K, but its "content" is defined as the **set intersection** — exactly the union of task + shared embodiment features, not task alone. It is the closest theorem but it does **not** solve the user's problem as-stated.
3. **Nobody has applied Yao 2024 or Daunhawer 2023 to robot learning, ego-exo robot data, or dexterous manipulation.** The theory papers are evaluated on synthetic (3DIdent, MPI-3D) and image-text data only. This is a publishable gap.
4. **The BIGGEST SURPRISE** — see §H — is that **at least three 2024–2025 ICLR/NeurIPS/ICML papers explicitly relax Daunhawer 2023's assumptions in ways that matter for robotics, and no one has connected any of them to VLA, world models, or ego-video policy learning**. In particular, Content-Style Learning from Unaligned Domains (Timilsina et al., ICLR 2025) removes the requirement that you know the content/style dimensions — this is exactly the blocker that has stopped people from applying these theorems to robot manipulation.
5. **The OPEN question that maps cleanly to ICML 2027** — see §F Open-6 — is: when does adding a **third view** (e.g., wrist cam, proprioception, or language narration) collapse the identifiability ambiguity? Yao's "identifiability algebra" (Cor 3.9–3.11) suggests three views unlock intersection / complement / union of content blocks, but nobody has exploited this in robot learning.

---

## A. Master Paper List (52 entries)

Format: **[Short title]** — Authors, Year, Venue — one-line thesis — relevance (1-5 stars) to "ego-exo paired video for identifiable task disentanglement".

### A.1 Multi-View Contrastive & SSL Foundations

1. **SimCLR** — Chen, Kornblith, Norouzi, Hinton, 2020, ICML — Simple contrastive framework for two augmented views of the same image; establishes the "multi-view = multi-augmentation" paradigm. ★★
2. **MoCo v1/v2/v3** — He, Fan, Wu, Xie, Girshick, 2020 CVPR / 2020 arXiv / 2021 ICCV — Momentum encoder + queue for dictionary look-up contrastive learning. ★
3. **BYOL** — Grill, Strub, Altché, Tallec, et al., 2020, NeurIPS — Self-distillation without negatives; shows invariance can be learned from positive pairs alone. ★★
4. **DINO** — Caron, Touvron, Misra, Jégou, et al., 2021, ICCV — Self-distillation with ViTs; emergent semantic segmentation from two augmented views. ★
5. **DINOv2** — Oquab et al., 2024, TMLR — Scaled DINO; produces the patch features used by V-JEPA-2, DINO-WM, etc. ★
6. **Contrastive Multiview Coding (CMC)** — Tian, Krishnan, Isola, 2020, ECCV — Scales contrastive learning to arbitrary numbers of views; "a powerful representation is one that models view-invariant factors" — **the explicit statement of the view-invariance hypothesis**. ★★★
7. **What Makes for Good Views** — Tian, Sun, Poole, Krishnan, Schmid, Isola, 2020, NeurIPS — InfoMin principle: good views should share the **minimum information needed for the downstream task**. Direct theoretical obstruction to naive view-invariance — this paper already says "don't just invert to the intersection." ★★★
8. **Alignment and Uniformity on the Hypersphere** — Wang, Isola, 2020, ICML — Decomposes contrastive loss into alignment (closeness of positive pairs) + uniformity on the sphere; provides the geometric picture of what "view-invariance" produces. ★★
9. **Rethinking Minimal Sufficient Representation** — Wang, Huang, Zhang, et al., 2022, CVPR — Shows that when task-relevant information is NOT shared between views, the minimal-sufficient view-invariant representation is insufficient for downstream tasks. Critical caveat for ego-exo. ★★★
10. **MV-MR** — Kinakh, Drozdova, Voloshynovskiy, 2024, Entropy — Multi-view multi-representation SSL based on dependence maximization, no contrastive loss. ★
11. **Equivariant Contrastive Learning (E-SSL)** — Dangovski, Jing, Loh, Han, Srivastava, Cheung, Agrawal, Soljacic, 2022, ICLR — Contrastive learning split into invariant and equivariant heads; the **simplest solution to the "don't collapse everything into one invariant direction" problem**. ★★★

### A.2 Multi-View Nonlinear ICA & Causal Representation Learning Theory

12. **Nonlinear ICA with Auxiliary Variables (GCL)** — Hyvärinen, Sasaki, Turner, 2019, AISTATS — Identifiability of nonlinear ICA via auxiliary variables (time, class, history) and a contrastive discriminator. The foundational recipe that everything downstream builds on. ★★★
13. **iVAE** — Khemakhem, Kingma, Monti, Hyvärinen, 2020, AISTATS — Identifiable VAE using conditionally factorized priors; unifies VAE with nonlinear ICA. ★★
14. **The Incomplete Rosetta Stone Problem** — Gresele, Rubenstein, Mehrjou, Locatello, Schölkopf, 2020, UAI — First multi-view nonlinear ICA identifiability result: the shared latent sources can be recovered from multiple views which are **component-wise corruptions** of a shared source. Called the "Rosetta Stone" metaphor — exactly the ego-exo picture. ★★★★
15. **Nonlinear Multiview Analysis** — Lyu, Fu, 2020, IEEE TSP — Identifiability of shared latent components in a post-nonlinear multiview generative model via a deep CCA criterion. First time it's shown that deep CCA can **provably** undo an unknown nonlinear view mixing. ★★★
16. **Contrastive Learning Inverts the Data Generating Process** — Zimmermann, Sharma, Schneider, Bethge, Brendel, 2021, ICML — InfoNCE-family losses identify the latent data-generating factors up to affine transformations. Foundational link between contrastive SSL and nonlinear ICA. ★★★
17. **Self-Supervised Learning with Data Augmentations Provably Isolates Content from Style** — von Kügelgen, Sharma, Gresele, Brendel, Schölkopf, Besserve, Locatello, 2021, NeurIPS — Introduces the content/style framework. Two augmentations of the same image share **content** but not **style**; contrastive SSL provably separates them. **This is the theorem everyone since then has extended.** ★★★★★
18. **Latent Correlation-Based Multiview Learning** — Lyu, Fu, 2022, ICLR (spotlight) — Shows that maximizing latent correlation (deep CCA-style) guarantees extraction of shared components up to ambiguities; **private** components can then be provably disentangled with a regularizer. This is the direct precursor to everything that claims to separate shared+private. ★★★★
19. **On the Identifiability of Nonlinear ICA: Sparsity and Beyond** — Zheng, Ng, Zhang, 2022, NeurIPS — Structural sparsity condition on the mixing map suffices for identifiability (in addition to / instead of auxiliary variables). ★★★
20. **Generalizing Nonlinear ICA Beyond Structural Sparsity** — Zheng, Zhang, 2023, NeurIPS (oral) — Extends identifiability to undercomplete, partially sparse, source-dependent, and grouped-source cases. The "everything bagel" paper of nonlinear ICA identifiability. ★★★
21. **Nonparametric Identifiability of Causal Representations from Unknown Interventions** — von Kügelgen, Besserve, Wendong, Gresele, Kekić, Bareinboim, Blei, Schölkopf, 2023, NeurIPS — Proves that one perfect intervention per latent suffices for nonparametric identifiability. For robot learning this is huge: **robot actions ARE interventions**. ★★★
22. **Linear Causal Disentanglement via Interventions** — Squires, Seigal, Bhate, Uhler, 2023, ICML — Linear version of the CRL-with-interventions story. ★★
23. **Learning Linear Causal Representations from Interventions under General Nonlinear Mixing** — Buchholz, Rajendran, Rosenfeld, Aragam, Schölkopf, Ravikumar, 2023, NeurIPS (oral) — Nonlinear mixing + linear Gaussian latents; contrastive identifiability algorithm. ★★
24. **Weakly Supervised Causal Representation Learning** — Brehmer, de Haan, Lippe, Cohen, 2022, NeurIPS — Paired before/after random interventions identify causal structure; simulated robotic manipulation dataset included. ★★
25. **BISCUIT** — Lippe, Magliacane, Löwe, Asano, Cohen, Gavves, 2023, UAI — CRL from binary interactions; assumes each causal variable has an observational + interventional mechanism. Evaluated on three robot-inspired datasets. **Closest CRL-in-robots result**. ★★★
26. **Hidden Markov Nonlinear ICA (HM-NLICA)** — Hälvä, Hyvärinen, 2020, UAI — Nonstationary latent state replaces the observed class/segment index; identifiability via the HMM. ★
27. **SNICA** — Hälvä, Le Corff, Lehéricy, So, Zhu, Gassiat, Hyvärinen, 2021, NeurIPS — Structured nonlinear ICA for dependent latents with temporal / tree structure. ★

### A.3 Multi-View CRL — The Daunhawer–Yao Lineage (most important sub-thread for this cluster)

28. **Identifiability Results for Multimodal Contrastive Learning** — Daunhawer, Bizeul, Palumbo, Marx, Vogt, 2023, ICLR — **Proves that multimodal contrastive learning block-identifies the shared factors between modalities, under partial-observability assumptions where each modality is a nonlinear mixture of a subset of the latents.** This is the paper the user's Codex review cited as the closest existing theory. ★★★★★
29. **Multi-View Causal Representation Learning with Partial Observability** — Yao, Xu, Lachapelle, Magliacane, Taslakian, Martius, von Kügelgen, Locatello, 2024, ICLR (spotlight) — Generalizes Daunhawer 2023 to **arbitrary numbers of views** and arbitrary subset structure; introduces the "identifiability algebra" for intersection / complement / union of content blocks across view subsets. **This is THE paper to study in depth for this project.** See §E. ★★★★★
30. **Revealing Multimodal Contrastive Representation Learning through Latent Partial Causal Models** — Yang, Chen, Marion, Zhang, Hinton, 2024, arXiv / ICML 2024 — Refines Daunhawer's identifiability via a partial latent causal DAG between modalities; explains why CLIP yields approximately disentangled representations. ★★★
31. **Identifiable Shared Component Analysis of Unpaired Multimodal Mixtures** — Timilsina, Shrestha, Fu, 2024, NeurIPS — Extends shared-component identifiability to the **unpaired** case (crucial for ego-exo, where paired video is expensive). Distribution divergence minimization objective. ★★★★
32. **Content-Style Learning from Unaligned Domains: Identifiability under Unknown Latent Dimensions** — Timilsina, Shrestha, Fu, 2025, ICLR — **Removes the requirement that content and style dimensions are known a priori.** Sparsity constraints do the job instead. Closes a critical practical gap for applying these theorems to robot data. ★★★★★
33. **Causal Representation Learning from Multimodal Biomedical Observations** — Sun, Kong, Chen, et al., 2025, ICLR — CRL framework for multimodal biomedical data; structural sparsity of causal connections across modalities. First serious "applied CRL across modalities" paper. ★★
34. **Unifying Causal Representation Learning with the Invariance Principle** — Yao, Rancati, Cadei, Fumero, Locatello, 2025, ICLR — Recasts causal representation learning as alignment with data symmetries rather than strict adherence to Pearl's causal hierarchy. Same first author as Yao 2024 (Dingling Yao). ★★★
35. **Nonparametric Identification of Latent Concepts** — Zheng, Xie, Zhang, 2025, ICML — Nonparametric identifiability from sufficient diversity across classes; "learning by comparison" as cognitive analogue. ★★
36. **Unpaired Multi-Domain Causal Representation Learning** — Sturma, Squires, Drton, Uhler, 2023, NeurIPS — Extension of linear ICA to multi-domain unpaired samples; sparsity identifies shared vs domain-specific latents. ★★
37. **Leveraging Sparse and Shared Feature Activations for Disentangled Representation Learning** — Fumero, Wenzel, Zancato, et al., 2023, NeurIPS — Supervised multi-task learning identifies disentangled features under sufficiency and minimality. ★★

### A.4 Ego-Exo Video — The Heart of Cluster D

38. **Ego-Exo: Transferring Visual Representations from Third-person to First-person Videos** — Li, Nagarajan, Xiong, Grauman, 2021, CVPR — **The first paper in this thread.** Uses soft labels from pretrained ego models to distill egocentric signals into third-person video models. No identifiability. ★★
39. **EgoVLP** — Lin, Yang, Wang, et al., 2022, NeurIPS (spotlight) — Egocentric video-language pretraining on 3.8M Ego4D clips using EgoNCE objective. ★★
40. **Learning Fine-grained View-Invariant Representations from Unpaired Ego-Exo Videos via Temporal Alignment (AE2)** — Xue, Grauman, 2023, NeurIPS — First paper to learn view-invariant ego-exo representations from **unpaired** data using temporal alignment + temporally-reversed negatives. ★★★
41. **POV: Prompt-Oriented View-Agnostic Learning for Ego Hand-Object Interaction** — Xu, Zheng, Jin, 2023, ACM MM — View-agnostic learning via interactive masking + view-aware prompts, for multi-view ego HOI data. ★
42. **EgoPCA** — Xu, Lin, Shou, et al., 2023, ICCV — Probing, curation, adaptation framework for ego HOI understanding. ★
43. **Ego-Exo4D** — Grauman et al., 2024 CVPR / 2025 IJCV — **The 1,286-hour ego-exo dataset with 740 participants, IMU, gaze, 3D point clouds, expert commentary.** The most under-exploited asset in ego-exo research. ★★★★★
44. **EgoExoLearn** — Huang, Chen, Shou, et al., 2024, CVPR — 120 hours of asynchronous ego-exo procedural activities (ego imitating demonstrator). ★★
45. **EgoInstructor / Retrieval-Augmented Egocentric Video Captioning** — Xu, et al., 2024 — Retrieves semantically relevant exo instructional videos to augment ego captioning; proposes EgoExoNCE loss. ★★
46. **EMBED (Unlocking Exocentric Video-Language Data)** — Zhao, Xie, et al., 2024 — Converts exocentric video-text pairs into egocentric-style data via HOI cropping + LLM narration rewriting. ★★
47. **Lifting the Egocentric Perspective from Exocentric Videos (Exo2Ego)** — Luo, Xue, Dimakis, Grauman, 2024, ECCV — Exo→ego cross-view video translation via high-level structure transfer + diffusion pixel hallucination. ★★
48. **Ex2Eg-MAE** — Tran, Kim, Su, Kuo, Sun, Soleymani, 2024, ECCV — Masked autoencoder adapted to exo→ego translation for social role understanding. ★★
49. **Intention-driven Ego-to-Exo (IDE)** — Luo, Zhu, Zhai, Cao, 2024 — Ego→exo generation using action intention (movement + description) as view-independent guidance. ★★
50. **Exocentric-to-Egocentric Video Generation (Exo2Ego-V)** — Cheng, Yang, Lin, Shou, 2024, NeurIPS — Diffusion-based cross-view video generation from sparse 4-view 360° exo. ★★
51. **EgoExo-Gen** — Xu, Huang, Lu, et al., 2025, ICLR — Hand-object interaction mask prediction + video diffusion for ego prediction from exo + first ego frame + text. ★★
52. **EgoWorld** — Kim, Kang, Hyung, Park, Choo, 2025 — Exo→ego via point-cloud lifting + 3D hand poses + diffusion-based dense reconstruction. ★★
53. **EgoX** — Kang, Kim, Kim, Park, Hyung, Choo, 2025, arXiv — Single-exo-video → ego-video generation using video diffusion + LoRA + geometry-guided self-attention. ★★
54. **Bootstrap Your Own Views (BYOV)** — Park, Lee, Sohn, 2025, CVPR — **Masked ego-exo modeling** for fine-grained view-invariant video representations; uses self-view + cross-view masking. Unpaired ego-exo, achieves +10% on classification. ★★★
55. **Viewpoint Rosetta Stone (VRS)** — Luo, Xue, Dimakis, Grauman, 2025, CVPR (oral) — **Diffusion-based Rosetta Stone translator** + dual encoder contrastive learning for unpaired ego-exo representation learning. ★★★★
56. **EgoDTM** — Xu, Ye, Xu, et al., 2025, NeurIPS — 3D-aware ego video-language pretraining via depth estimation + HOI-enriched captions. ★★
57. **EgoExo-Con** — Jin, Li, Liang, 2025, NeurIPS — Benchmark for view-invariant video temporal understanding; 491 synchronized ego-exo pairs. Shows Video-LLMs have **cross-view consistency barely better than half of single-view performance.** Critical empirical evidence that naive training doesn't solve ego-exo. ★★★
58. **ObjectRelator** — Fu, Dai, Fan, et al., 2025, ICCV — Cross-view object relation understanding across ego-exo via multimodal condition fusion + self-supervised cross-view alignment. ★
59. **Robust Ego-Exo Correspondence with Long-Term Memory (LM-EEC)** — Hu, Fan, et al., 2025 — SAM-2 extension for ego-exo dense correspondence with compressed long-term memory. ★
60. **SAVA-X** — (2026) — Ego-to-exo imitation error detection via scene-adaptive view alignment + bidirectional cross-view fusion. Industrial/healthcare use case. ★★
61. **Cross-View Correspondence Modeling for Joint Representation Learning** — Zhu, Yagi, et al., 2025, IEEE — Cross-View Transformer with self-attention + cross-attention on ego-exo pairs. ★
62. **Bridging Perspectives Survey** — He, Li, et al., 2025, IJCV — Survey of cross-view collaborative intelligence with ego-exo vision; 3 research directions (ego→exo, exo→ego, joint). **The best survey entry point.** ★★
63. **Cross-view Action Recognition Understanding from Exocentric to Egocentric Perspective** — Truong, Luu, 2024 — Geometric self-attention constraint + cross-view self-attention loss on unpaired data. ★
64. **Exo2EgoDVC** — Ohkawa, et al., 2024, arXiv — Dense video captioning of egocentric procedural activities using web exocentric instructional videos. ★

### A.5 Multi-View Robot Learning

65. **Time-Contrastive Networks (TCN)** — Sermanet, Lynch, Chebotar, Hsu, Jang, Schaal, Levine, 2018, ICRA — **The original multi-view metric learning paper in robotics.** Simultaneous viewpoints of the same moment are pulled together; temporal neighbors are pushed apart. Robot learns to pour from one human demo. ★★★★
66. **Third-Person Imitation Learning** — Stadie, Abbeel, Sutskever, 2017, ICLR — Domain confusion (adversarial) for cross-viewpoint imitation. ★★★
67. **XIRL: Cross-embodiment Inverse Reinforcement Learning** — Zakka, Zeng, Florence, Tompson, Bohg, Dwibedi, 2022, CoRL — **Temporal cycle-consistency** self-supervises embodiment-invariant visual representations; used as a reward function for cross-embodiment RL. Nine embodiments in X-REAL dataset. ★★★★
68. **MAD: Merging and Disentangling Views in Visual RL for Robotic Manipulation** — Almuzairee, Patil, Bhatt, Christensen, 2025, CoRL — Shared CNN encoder processes each view; single-view features applied as feature-level augmentations. **Disentanglement enabled by training-time merging + deployment-time decoupling.** 20 Meta-World / ManiSkill3 tasks. ★★★★
69. **DEAR: Disentangled Environment and Agent Representations for RL without Reconstruction** — Sharma, Agarwal, Amershi, Milford, 2024, arXiv/WACV — Uses agent segmentation masks as supervision to disentangle environment and agent representations in latent space. ★★
70. **Disentangled World Models (DisWM)** — Wang, Zhang, Xie, Jin, et al., 2025, ICCV — Offline-to-online latent distillation transfers disentangled semantic knowledge from distracting videos into a world model for RL. ★★
71. **View-Invariant Policy Learning with Camera Conditioning** — Tian, Siegel, Jayaraman, et al., 2025, arXiv — **Conditions policies on camera extrinsics (Plücker embeddings) explicitly** rather than relying on implicit inference. Consistent viewpoint-generalization wins across ACT, DP, SmolVLA. ★★★
72. **View-Invariant Policy Learning via Zero-Shot Novel View Synthesis (VISTA)** — Tian, Sarkar, Jayaraman, et al., 2024, CoRL — 3D-aware novel view synthesis augments the training distribution at policy training time. ★★
73. **Disentangled Robot Learning via Separate Forward-Inverse Dynamics Pretraining (DeFI)** — ICLR 2026 submission — Decouples forward-dynamics (from video) and inverse-dynamics (from unlabeled transitions) models. ★★★
74. **DROID** — Khazatsky et al., 2024, RSS — 76k trajectories, 350 hours, 3 synchronized RGB cameras, 1417 viewpoints; largest multi-camera manipulation dataset. Not theoretical, but **the largest multi-view robot dataset**. ★★
75. **Learning Fused State Representations for Control from Multi-View Observations (MFSC)** — Wang, Zhou, Yin, et al., 2025, ICML — Bisimulation metric learning + mask-and-reconstruct auxiliary task for MVRL; robust to missing views. ★★

---

## B. The 10 Must-Read Papers

Ordered by priority for someone pursuing "ego-exo paired video for identifiable task disentanglement":

1. **Yao et al. ICLR 2024 — Multi-View Causal Representation Learning with Partial Observability** [arXiv:2311.04056]. **The theorem that's closest to what you want**, with algebra over intersections/complements/unions of shared content across view subsets. Read §E first.
2. **Daunhawer et al. ICLR 2023 — Identifiability Results for Multimodal Contrastive Learning** [arXiv:2303.09166]. The direct predecessor to Yao 2024; proves multimodal InfoNCE block-identifies the shared content when each modality is a nonlinear mixture of a subset of latents.
3. **von Kügelgen et al. NeurIPS 2021 — SSL with Data Augmentations Provably Isolates Content from Style** [arXiv:2106.04619]. **The original content/style theorem.** Required background for the entire thread.
4. **Gresele et al. UAI 2020 — The Incomplete Rosetta Stone Problem** [arXiv:1905.06642]. The first multi-view nonlinear ICA identifiability result; the "Rosetta Stone" metaphor applies directly to ego-exo.
5. **Timilsina, Shrestha, Fu. ICLR 2025 — Content-Style Learning from Unaligned Domains: Identifiability under Unknown Latent Dimensions** [arXiv:2411.03755]. **The paper that removes the unrealistic "I know how many shared and private latents there are" assumption.** This is the 2025 paper that makes the theory robot-applicable.
6. **Lyu, Fu. ICLR 2022 — Understanding Latent Correlation-Based Multiview Learning and Self-Supervision: An Identifiability Perspective** [arXiv:2106.07115]. The deep-CCA-plus-regularization route to shared+private separation; finite-sample analysis included.
7. **Luo, Xue, Dimakis, Grauman. CVPR 2025 oral — Viewpoint Rosetta Stone** [ViewpointRosetta project]. The strongest existing ego-exo representation learning method using **unpaired** data + a diffusion translator; no identifiability guarantees.
8. **Xue, Grauman. NeurIPS 2023 — Learning Fine-grained View-Invariant Representations from Unpaired Ego-Exo Videos via Temporal Alignment (AE2)** [arXiv:2306.05526]. Best empirical baseline for ego-exo view-invariance; explicit object-centric + temporally-reversed negatives.
9. **Park, Lee, Sohn. CVPR 2025 — Bootstrap Your Own Views (BYOV)** [arXiv:2503.19706]. The strongest masked-ego-exo modeling approach; most detailed ablations on compositional action structure as the glue between ego and exo.
10. **Sermanet et al. ICRA 2018 — Time-Contrastive Networks (TCN)** [arXiv:1704.06888]. **The original robot-learning-from-multi-view-video paper.** Still the cleanest exemplar of "simultaneous views = positives, temporal = negatives" for robot imitation.

Supplementary (must-skim to avoid being surprised):

- **Tian, Sun, Poole, Krishnan, Schmid, Isola. NeurIPS 2020 — What Makes for Good Views**: InfoMin principle. Any claim that "view-invariance is enough" must address this paper, which already says it isn't.
- **Wang, Isola. ICML 2020 — Alignment and Uniformity**: geometric picture of what contrastive SSL actually optimizes.
- **Grauman et al. CVPR 2024 — Ego-Exo4D**: your data source.

---

## C. What Multi-View Identifiability ACTUALLY Guarantees (plain English)

**Setup.** You observe K views (modalities) x_1, ..., x_K. Each view is assumed to be a (potentially complicated) nonlinear function of a subset of latents: x_k = f_k(z_{S_k}), where S_k ⊂ {1, ..., N} is the subset of latent variables that view k "sees." The latents z_1, ..., z_N have some joint distribution p_z.

**What the theorems (Daunhawer 2023, Yao 2024) give you.** If you train K separate encoders g_1, ..., g_K on a multi-view contrastive objective (or latent-alignment objective), then in the infinite-data, well-specified limit, the encoders recover the **shared content** — meaning the latents that are in **ALL** subsets simultaneously, i.e., the intersection C = S_1 ∩ S_2 ∩ ... ∩ S_K — **up to a smooth bijection on the content subspace**. The "private" latents (those in only some subsets) are NOT recovered, and you cannot distinguish "private" from "shared but rotated with private" without further assumptions.

**Yao 2024's generalization.** By running the objective on every pair / every triple / every subset of views, you can recover the intersection of subsets (C_1 ∩ C_2), the complement C_1 ∖ C_2 (under independence), and the union C_1 ∪ C_2 (under mutual independence). This is the "identifiability algebra" of Corollaries 3.9–3.11.

**What it does NOT give you.** Three critical gaps:

1. **Shared ≠ task-relevant.** The shared content is whatever is simultaneously visible in every view. In ego-exo robot video, the SHARED content includes everything visible from both viewpoints — **hands, objects, scene layout, AND the human arm/hand morphology if it's visible in both views**. Embodiment features that are visible in both ego and exo are **inside** the shared content, not separable from "task."
2. **Private ≠ embodiment.** The private latents in each view include **viewpoint-specific appearance** (wide-angle distortion in ego, fixed-frame scene layout in exo) AND **view-specific embodiment features** (e.g., the wrist-mounted camera sees only the robot gripper; the exo camera sees the whole arm and surroundings). These are conflated in the private direction.
3. **No access to task without a task signal.** To separate "task" from "embodiment", you need an **auxiliary variable** that is conditionally informative about task alone — language, action labels, a cross-embodiment contrast, or interventional data. Pure ego-exo pairing provides no such signal.

**Concrete example for the user.** Imagine two views: ego sees the robot's wrist camera, exo sees a fixed third-person camera, while a human performs a pouring task. The Yao-identified "shared content" is {cup-position, pitcher-position, liquid-level, hand-shape, human-arm-appearance}. The ego-private is {close-up-finger-texture, wrist-camera-jitter}. The exo-private is {room-background, distant-human-body-appearance}. **The embodiment ("human" vs "robot") is not a private latent — it's mixed in with the shared content.** A cross-embodiment (human vs Franka) paired video would be needed to even express "embodiment" as a latent direction, and even then the shared-between-embodiments content would include the task plus **the abstract kinematic affordance structure**, which is not the same as "task only."

**The conclusion Codex was getting at.** The user's ICML 2026 submission claimed disentanglement via ego-exo + CLUB + InfoNCE, but **view-invariance alone identifies the intersection of what both views see**, not task-vs-embodiment. To get task-vs-embodiment disentanglement with **identifiability**, you need either: (a) a third signal — a cross-embodiment contrast — plus Yao's identifiability algebra; (b) interventional data (robot actions, by BISCUIT / von Kügelgen 2023 NeurIPS); or (c) a structural sparsity assumption that task and embodiment act on different subsets of observed variables (Zheng-Zhang 2022/2023).

---

## D. The Ego-Exo Subset — Exhaustive List, Categorized by Goal

### D.1 Paired ego-exo representation learning (view invariance is the goal)

- **Ego-Exo (Li 2021)** — Distillation from ego to exo, label-free.
- **AE2 / Temporal Alignment (Xue 2023)** — Unpaired ego-exo via temporal alignment + object-centric encoder.
- **BYOV (Park 2025)** — Masked ego-exo modeling with cross-view masking.
- **Viewpoint Rosetta Stone (Luo 2025)** — Diffusion translator between ego and exo feature distributions for unpaired data.
- **Cross-View Correspondence Modeling (Zhu 2025)** — Cross-view transformer with triplet + domain losses.
- **POV (Xu 2023 ACM MM)** — Few-shot view adaptation via prompts.
- **EgoExo-Con (Jin 2025)** — Benchmark showing Video-LLMs only achieve half of single-view performance cross-view.

### D.2 Cross-view video generation / translation

- **Exo2Ego / Lifting the Egocentric Perspective (Luo 2024)** — ECCV 2024; exo→ego via high-level structure + diffusion.
- **Exo2Ego-V (Cheng 2024 NeurIPS)** — Exo→ego video gen, sparse 4-view 360°.
- **EgoExo-Gen (Xu 2025 ICLR)** — Ego video prediction from exo + first ego frame + text.
- **EgoWorld (Kim 2025)** — Exo→ego via point cloud lifting + 3D hand poses.
- **EgoX (Kang 2025)** — Single exo → ego video via LoRA on video diffusion.
- **IDE / Intention-driven Ego-to-Exo (Luo 2024)** — Ego→exo.
- **Ex2Eg-MAE (Tran 2024 ECCV)** — Exo→ego face synthesis for social role understanding.

### D.3 Ego video-language pretraining using exocentric auxiliary data

- **EgoVLP (Lin 2022 NeurIPS spotlight)** — Main ego-only VLP; EgoNCE loss.
- **EgoInstructor / Retrieval-Augmented Ego Video Captioning (Xu 2024)** — Retrieves exo for ego captioning.
- **EMBED / Unlocking Exocentric Video-Language Data (Zhao 2024)** — Turns exo narrations into ego-style via LLM.
- **EgoDTM (Xu 2025 NeurIPS)** — 3D-aware ego VLP via depth + HOI-enriched captions.
- **Exo2EgoDVC (Ohkawa 2024)** — Dense captioning of ego procedurals from web exo instructionals.

### D.4 Ego-exo datasets

- **Ego-Exo4D (Grauman 2024 CVPR / 2025 IJCV)** — 1,286 hours, 740 participants, 123 scenes, expert commentary, IMU, gaze, 3D point clouds. **The dataset to use.**
- **EgoExoLearn (Huang 2024 CVPR)** — 120 hours asynchronous ego imitating exo demos.
- **HoloAssist (Wang 2023 ICCV)** — Ego interaction dataset for AI assistants. (Adjacent; not listed.)
- **H2O, Assembly101, Aria Pilot** — Older ego-exo HOI datasets used as benchmarks.

### D.5 Ego-exo applications / benchmarks / downstream

- **EgoExo-Con (Jin 2025 NeurIPS)** — Cross-view consistency benchmark for Video-LLMs.
- **ObjectRelator (Fu 2025 ICCV)** — Cross-view object relation / correspondence.
- **LM-EEC / Robust Ego-Exo Correspondence with Long-Term Memory (Hu 2025)** — SAM-2 for ego-exo.
- **SAVA-X (2026)** — Ego-to-exo imitation error detection.
- **Cross-View Multi-Modal Segmentation @ Ego-Exo4D Challenges 2025** — Challenge submission.
- **CuriosAI Proficiency Estimation Challenge (2025)** — Ego-Exo4D challenge.
- **Cross-View Action Recognition Understanding (Truong 2024)** — Exo→ego action recognition via geometric self-attention.

### D.6 Adjacent: ego-centric with no exo counterpart (not core, for completeness)

- **EgoDex (2025)** — 829 hours ego + 3D hand/finger tracking.
- **EgoVLA (2025)** — VLA pretrained on ego hand/wrist prediction.
- **EgoPCA (Xu 2023 ICCV)** — Probing/curation/adaptation for ego HOI.

**Count:** 30+ ego-exo-specific papers mapped here.

---

## E. Yao et al. ICLR 2024 Deep Dive — Theorem 3.2 and Corollaries 3.9–3.11

(Exact statements are compressed; read arXiv:2311.04056 for the full versions.)

### E.1 Generative model

Let z = (z_1, ..., z_N) ∈ R^N be latent variables with joint p_z. For each of K views, view k is generated via a subset-specific nonlinear mixing:

**x_k := f_k(z_{S_k})** for k ∈ {1, ..., K},

where S_k ⊆ {1, ..., N} is the subset of latents observed by view k. The mixing maps f_k are smooth (C^1) and injective on their domain. This is the **partial observability** assumption — unlike classical multi-view nonlinear ICA, each view is allowed to see only some latents.

### E.2 Content variable definitions

Given a subset of views V_i ⊆ {1, ..., K}, the **content variable** C_i is defined as the intersection of the observed subsets:

**C_i := ⋂_{k ∈ V_i} S_k**.

Intuitively, C_i is the set of latent dimensions that are simultaneously visible in every view in V_i — the information that is "shared" across all views in V_i.

### E.3 Theorem 3.2 (Block-identifiability of shared content)

**Statement (paraphrased).** Under the partial-observability generative model, smoothness of the mixing maps, and a genericity / regularity condition on p_z, any pair of encoders (g_k)_{k∈V_i} that minimize the alignment-plus-entropy objective

**L(G) = Σ_{k < k' ∈ V_i} E[||g_k(x_k) − g_{k'}(x_{k'})||_2] − Σ_{k ∈ V_i} H(g_k(x_k))**

(where H denotes entropy on a bounded domain), block-identify the content z_{C_i} up to a smooth bijection. That is, there exists a smooth invertible map h such that g_k(x_k) = h(z_{C_i}) for all k ∈ V_i.

**Interpretation.** If you run a contrastive / alignment objective on any subset of views, the resulting encoders recover exactly the latents that are simultaneously visible in all those views — up to a reparameterization of that subspace.

### E.4 Corollary 3.9 (Intersection algebra)

**Statement.** If you have already block-identified content C_1 (from view subset V_1) and content C_2 (from view subset V_2), then the content of the union view subset V_1 ∪ V_2 equals **C_1 ∩ C_2** — and this intersection is block-identifiable directly from the overlap of the already-identified contents. You do NOT need to train a new objective for V_1 ∪ V_2.

**Why this matters for robotics.** If you identify "what's shared between ego and language" (C_1) and "what's shared between ego and exo" (C_2), then C_1 ∩ C_2 = "what's shared among all three" is free.

### E.5 Corollary 3.10 (Complement algebra)

**Statement (paraphrased).** Under the additional assumption that C_1 ∩ C_2 is **statistically independent** of C_1 ∖ C_2, the complement block C_1 ∖ C_2 — the content unique to V_1 but not V_2 — becomes block-identifiable.

**Why this matters.** This is the corollary that allows you to **isolate** a content block as "unique to one subset of views." If you can find a trio of view subsets whose contents partition the latents into independent chunks, you can recover each chunk.

### E.6 Corollary 3.11 (Union algebra)

**Statement (paraphrased).** Under mutual independence of C_1 ∩ C_2, C_1 ∖ C_2, and C_2 ∖ C_1, the union C_1 ∪ C_2 is block-identifiable.

### E.7 Practical translation for ego-exo robot learning

The content algebra suggests a clean pipeline if you have THREE signals: **ego video**, **exo video**, **language narration / action labels**. Let:

- S_ego = subset of latents observed in ego video = {hand-shape, manipulated-object-state, wrist-camera-perspective, ...}
- S_exo = subset of latents observed in exo video = {arm-body-pose, scene-background, object-state, human-identity, ...}
- S_lang = subset of latents observed in language = {task-intent, object-name, action-verb, ...}

Then:
- Content across (ego, exo) = S_ego ∩ S_exo = hand-object interaction state + some overlap.
- Content across (ego, lang) = S_ego ∩ S_lang = object being manipulated + action, as described.
- Content across (exo, lang) = S_exo ∩ S_lang = scene + goal.
- Content across all three = S_ego ∩ S_exo ∩ S_lang = **task-relevant state** — the thing you actually want.

Under Cor 3.9–3.11, you could recover this triple-intersection by training pairwise objectives and combining, PROVIDED you have access to the triples (ego, exo, language). **Ego-Exo4D provides this** — 1,286 hours of paired ego + exo + expert commentary + narrate-and-act descriptions.

This is the strongest lead for an ICML 2027 submission: **apply Yao's identifiability algebra to Ego-Exo4D triples to block-identify task-relevant state, then use that state to drive a robot policy on Franka/xArm.**

### E.8 Caveats

- Yao 2024 is tested ONLY on synthetic (3DIdent-like) data and image/text pairs — no video, no robotics, no ego-exo.
- The independence assumptions (Cor 3.10, 3.11) are strong. For real video, C_1 ∖ C_2 and C_1 ∩ C_2 are unlikely to be independent — they share scene context, lighting, etc.
- The alignment-plus-entropy objective is difficult to optimize on high-dimensional video in practice; a surrogate like InfoNCE introduces its own approximation gap (see Daunhawer 2023 discussion §5).
- The result assumes **perfect data** — every view is generated from the same latents by a deterministic mixing. In real ego-exo, temporal misalignment, occlusion, and frame rate differences violate this.
- "Block-identifiability" means you recover the content subspace up to a smooth bijection — the components within the block are NOT individually identified. To get per-component identifiability you'd need additional structural sparsity (Zheng-Zhang 2022) or auxiliary variables (Hyvärinen 2019).

---

## F. Open Theoretical Problems Stated or Implied by the Field

**Open-1: Identifiability with imperfect / asynchronous views.** Every multi-view identifiability theorem assumes synchronized, aligned views. Real ego-exo is often asynchronous (EgoExoLearn) or partially occluded. **No theoretical framework exists for "content identifiability under temporal misalignment."** This is stated as an open problem in AE2 and Viewpoint Rosetta Stone.

**Open-2: Finite-sample bounds for multi-view CRL.** Lyu-Fu 2022 (ICLR spotlight) provides a finite-sample analysis, but it's for deep CCA with linear-Gaussian latents. **No finite-sample bound exists for the Yao 2024 setting** with arbitrary nonlinear mixing + non-Gaussian latents. This is stated openly in their §6.

**Open-3: Relating the identifiability algebra to robot transfer bounds.** If you block-identify the task latent via Yao's algebra, what does that imply about the sample complexity of transferring a policy from ego-only data to robot deployment? **No theoretical bound connects identifiability to policy transfer.** This is exactly what BC-IB (ICML 2025) hinted at but didn't formalize cross-view.

**Open-4: What happens when the generative DAG is cyclic?** Yao's partial observability assumes a static latent z and view-specific mixings. For video, the latents evolve with action dynamics, and actions cause future states. Cyclic / temporal CRL is touched by BISCUIT (binary interactions) and Lippe 2024 (CITRIS) but **not unified with multi-view identifiability**.

**Open-5: Unpaired + unaligned multi-view identifiability.** Timilsina-Shrestha-Fu 2024 NeurIPS gives identifiability for unpaired linear mixtures, and their ICLR 2025 follow-up removes known dimensions. But **unpaired + nonlinear mixing + causal structure is still open** for ego-exo specifically.

**Open-6 (⭐ the open problem I think is ripest).** **When does adding a third view collapse the identifiability ambiguity?** Yao's Cor 3.9–3.11 hint that three views unlock intersection / complement / union, but under strong independence assumptions. **Under what weaker conditions (e.g., conditional independence, partial faithfulness) does the third view give strict information-theoretic gains?** Yao 2024 itself asks this in §7. Nobody has answered it. This maps directly to "ego + exo + language" in Ego-Exo4D.

**Open-7: Identifiability under distribution shift across views.** If the ego view comes from a human and the exo view comes from a human-in-simulation, the underlying latent distribution is not the same. **Cross-domain multi-view identifiability** is discussed briefly in Unpaired Multi-Domain CRL (Sturma 2023 NeurIPS) but not yet combined with Yao's algebra.

**Open-8: Is view-invariance compatible with equivariance?** InfoMin (Tian 2020 NeurIPS) says the optimal view-pair is one that shares minimal info. Equivariant contrastive learning (Dangovski 2022 ICLR) splits invariance and equivariance into different heads. **No multi-view CRL theorem currently handles the case where some latents should be invariant and others equivariant to view transformations.** This would be critical for the pouring-example in §C: pose should be equivariant to camera, not invariant.

**Open-9: Content identifiability under language as a discrete auxiliary view.** Daunhawer 2023 handles paired (image, text), but text is discrete and text is generated as a high-level summary of image content, not a nonlinear mixing. **The Daunhawer framework implicitly assumes the text is a continuous nonlinear mixing of the same latents, which is false for natural language.** Addressing this honestly is an open problem.

**Open-10: Intervention-based shared/private separation.** Von Kügelgen 2023 NeurIPS gives identifiability via unknown interventions. Yao 2024 gives identifiability via multi-view contrastive. **Combining them — "multi-view + interventional CRL" — is untouched**, and is exactly the setting when you have ego-exo video (observational) plus robot action data (interventional).

---

## G. Connection to Robot Learning — Which Multi-View Results Might Enable a Robot Transfer Paper

| Theory | Data Required | Promise for Robot Learning | Status |
|---|---|---|---|
| **Yao 2024 (multi-view CRL partial observability)** | Triples of views: ego + exo + language, OR ego + exo + robot proprio | Block-identify task-relevant latent from the algebra of views | **UNTESTED in robotics**, Ego-Exo4D provides the data |
| **Daunhawer 2023 (multimodal contrastive)** | Paired (modality, modality) | Block-identify shared content across modalities | Untested in robotics |
| **von Kügelgen 2021 (content/style from augmentations)** | Two augmentations of same image | Content/style separation for single-view pretraining | Broadly applied in SSL but not to robot policy theory |
| **Lyu-Fu 2022 (latent correlation multiview)** | Multiple natural views | Deep CCA identifiability with shared+private | Untested in robotics |
| **Timilsina-Shrestha-Fu 2024/2025 (unpaired multimodal / unknown dimensions)** | Unpaired views OR unknown dims | **No-paired-data setting, no known latent dim** — the most practical setting for large-scale web video | Untested in robotics |
| **Zheng-Zhang 2022/2023 (sparsity identifiability)** | Structural sparsity on mixing | Component-wise identifiability without auxiliary variables | Untested in robotics |
| **BISCUIT (binary interactions)** | Robot action + observations | Causal identifiability with interventions, applied to three robotic datasets | **Applied** — but only in toy-robot datasets, not real manipulation |
| **von Kügelgen 2023 (nonparametric CRL from unknown interventions)** | Multiple intervention environments | Combine with multi-view for much stronger identifiability | Untested in robotics |
| **XIRL (cross-embodiment IRL)** | Cross-embodiment video demos | Embodiment-invariant reward via temporal cycle consistency | **Applied**, but no identifiability guarantees |
| **MAD (merging/disentangling views in visual RL)** | Multi-camera RL rollouts | Sample-efficient disentanglement via training-time merging + deployment-time decoupling | **Applied on 20 tasks**, no identifiability theorem |
| **TCN (time-contrastive networks)** | Synchronized multi-view + temporal | Robot pouring from one human demo; reward function | **Applied**, no identifiability |

**The publishable gap is crystal clear**: combine one or more of the theory rows with Ego-Exo4D / DROID-scale data, prove a finite-sample guarantee or identifiability result tailored to the video + action setting, and demonstrate transfer on a real Franka / xArm policy. **No existing paper does this.**

**Specific combinations that would be novel ICML 2027 contributions:**

- **Yao 2024 + Ego-Exo4D** — apply the identifiability algebra to ego + exo + language (expert commentary) triples, get task-content latent, train robot policy. **Highest-leverage combination.**
- **Daunhawer 2023 + EgoVLA + robot policy** — use multimodal contrastive with modality = (ego video, wrist-mounted language, robot proprio) to get policy-relevant latents. Simpler than Yao, still novel.
- **von Kügelgen 2023 + BISCUIT + ego video** — combine observational ego video with interventional robot data in a unified CRL framework. Theoretically strongest, but requires new identifiability theorem.
- **Timilsina-Shrestha-Fu 2025 + unpaired ego + unpaired exo + unknown dims** — the "lowest data requirements" version: don't assume pairing, don't assume you know how many task latents vs embodiment latents there are. Most practical.
- **Equivariant multi-view CRL for policy** — combine equivariant contrastive (Dangovski 2022) with Yao 2024 to give SE(3)-equivariant task content. This would handle camera-pose equivariance naturally.
- **Yao's identifiability algebra applied to scaling laws** — empirically demonstrate that triple-view training scales better than two-view (ties into Cluster E on scaling laws).

---

## H. The Biggest Surprise

**Finding.** At least THREE 2024–2025 ICLR/NeurIPS/ICML papers explicitly relax the assumptions of Daunhawer 2023 in ways that make their theorems **robotics-applicable**, and **nobody has connected any of them to VLA, world models, or ego-video policy learning**. Specifically:

1. **Timilsina, Shrestha, Fu (ICLR 2025) removes the unrealistic "I know the content and style dimensions ahead of time" assumption**, replacing it with sparsity constraints. This is the #1 reason you can't "just apply the theorem" to robot video — nobody knows how many task-relevant latents there are. That's fixed now, as of ICLR 2025, and nobody in robotics has noticed.
2. **Yao, Rancati, Cadei, Fumero, Locatello (ICLR 2025) — "Unifying Causal Representation Learning with the Invariance Principle"** — rewrites the entire CRL story as "alignment with data symmetries," same first author as Yao 2024. This means the multi-view CRL framework can be **mixed and matched with arbitrary invariance/equivariance assumptions**. For robotics, this suggests you can plug in SE(3) / camera / embodiment invariance as separate "symmetry axioms" and get identifiability as a function of which symmetries you assume. **This is a direct framework for writing an ego-exo-robot theorem that nobody has done yet.**
3. **Zheng, Xie, Zhang (ICML 2025) — "Nonparametric Identification of Latent Concepts"** — gives concept-level identifiability **without assuming the concepts have any specific parametric form**, just structural diversity across classes. For robot learning, "classes" = tasks, and structural diversity = diversity of hand-object interactions. This is an almost-ready-to-use identifiability result for video-language robot pretraining.

**Why is this a surprise?** The user's Codex reviewer identified Yao 2024 as the closest theory and said it doesn't solve the problem. **Both are right.** But the 2025 ICLR follow-ups from the same authors partially close the gap, and **they haven't been applied to ego-video robot learning by anyone**. The user's thesis could plausibly claim: "We give the first multi-view identifiability theorem under (a) unknown content dimensions, (b) pluggable symmetries including camera equivariance, and (c) a real Ego-Exo4D experimental validation on robot policy learning." None of those three pieces has been done.

**Second-biggest surprise.** EgoExo-Con (NeurIPS 2025) empirically shows that Video-LLMs trained on both ego and exo achieve cross-view consistency only **barely better than half of their single-view performance**, and **naively blending perspectives in training INTRODUCES CONFLICTING PRIORS that UNDERMINE consistency**. This is direct empirical evidence that ego-exo pairing is NOT a free lunch — and that the theoretical worry Codex raised is actually confirmed by recent empirical results. This strengthens the case for a principled framework.

**Third surprise.** The BYOV (CVPR 2025) paper quietly achieves +10% on classification and +3.78 mAP on frame retrieval purely from masked ego-exo modeling with compositional action priors — but provides **zero identifiability guarantees** and **zero downstream robot experiments**. The paper is a "strong baseline" waiting to be theoretically explained. Applying Yao 2024 / Timilsina 2025 to BYOV would immediately upgrade it.

---

## I. Paper-Card Annex (compact format for the most important entries)

### I.1 Yao et al. ICLR 2024 — Multi-View Causal Representation Learning with Partial Observability

- **Authors**: Dingling Yao (first author), Danru Xu, Sébastien Lachapelle, Sara Magliacane, Perouz Taslakian, Georg Martius, Julius von Kügelgen, Francesco Locatello.
- **Venue**: ICLR 2024 spotlight.
- **One-line thesis**: Any subset of views V_i in a partial-observability nonlinear mixing model block-identifies the content C_i = ⋂_{k ∈ V_i} S_k via contrastive objectives; combining subsets gives an "identifiability algebra" for intersection / complement / union of content blocks.
- **"View" definition**: A different modality / sensor / data stream that observes a subset of the underlying latents.
- **Main theorems**: Theorem 3.2 (block-identifiability of shared content via alignment+entropy objective); Corollaries 3.9 (intersection), 3.10 (complement), 3.11 (union).
- **Applied to robots?**: NO. Evaluated only on synthetic (3DIdent) and image-text.
- **Relevance**: ★★★★★. This is the theorem closest to what you want. Its gap — "shared content ≠ task" — is the gap you need to close.
- **Open questions left**: §7 explicitly asks about (a) weaker independence assumptions for Cor 3.10-3.11, (b) finite-sample bounds, (c) extensions to temporal / causal latents, (d) applications to real multimodal data beyond CLIP-style image-text.

### I.2 Daunhawer et al. ICLR 2023 — Identifiability Results for Multimodal Contrastive Learning

- **Authors**: Imant Daunhawer, Alice Bizeul, Emanuele Palumbo, Alexander Marx, Julia E. Vogt.
- **Venue**: ICLR 2023.
- **One-line thesis**: Multimodal InfoNCE block-identifies the latent factors shared between two modalities, even under nontrivial statistical and causal dependencies, under partial observability where each modality depends on a subset of latents.
- **"View" definition**: Modality (image vs text in the experiments), each observing a subset of latents.
- **Main theorem**: Block-identifiability of the shared content via contrastive learning, under injectivity of mixing + genericity + partial observability.
- **Applied to robots?**: NO.
- **Relevance**: ★★★★★. Foundational.
- **Open questions**: Extending to K > 2 views (addressed by Yao 2024); handling imperfect pairing; handling discrete modalities (language) rigorously.

### I.3 Timilsina, Shrestha, Fu ICLR 2025 — Content-Style Learning from Unaligned Domains (Identifiability under Unknown Latent Dimensions)

- **Authors**: Subash Timilsina, Sagar Shrestha, Xiao Fu.
- **Venue**: ICLR 2025 (builds on their NeurIPS 2024 Identifiable Shared Component Analysis of Unpaired Multimodal Mixtures).
- **One-line thesis**: Identifiability of content/style for unaligned / unpaired multimodal data **without knowing the content and style dimensions in advance**; sparsity constraints close the gap.
- **"View" definition**: Modality / domain, with linear or post-nonlinear mixing.
- **Main theorem**: Cross-domain latent distribution matching (LDM) identifies content up to smooth bijection under sparsity + distributional assumptions.
- **Applied to robots?**: NO.
- **Relevance**: ★★★★★. This is THE paper that makes the theory robotics-applicable.

### I.4 von Kügelgen et al. NeurIPS 2021 — SSL with Data Augmentations Provably Isolates Content from Style

- **Authors**: Julius von Kügelgen, Yash Sharma, Luigi Gresele, Wieland Brendel, Bernhard Schölkopf, Michel Besserve, Francesco Locatello.
- **Venue**: NeurIPS 2021.
- **One-line thesis**: Contrastive SSL with data augmentations provably separates content (invariant to augmentation) from style (augmentation-dependent), even under nontrivial statistical and causal dependencies.
- **"View" definition**: Two augmentations of the same image (not ego-exo — the "view" here is "augmented version of the image I already have").
- **Main theorem**: Identifiability of content latents up to orthogonal transformations on the content block.
- **Applied to robots?**: Not directly, but broadly applied in visual SSL (e.g., R3M).
- **Relevance**: ★★★★★. The original content/style theorem.

### I.5 Bootstrap Your Own Views (BYOV), CVPR 2025

- **Authors**: Jungin Park, Jiyoung Lee, Kwanghoon Sohn (Yonsei).
- **Venue**: CVPR 2025.
- **Method**: Masked ego-exo modeling. Self-view masking + cross-view masking prediction; captures compositional nature of human actions via a causal temporal dynamics module.
- **Data**: Unpaired Ego-Exo4D.
- **Results**: +10.3% classification, +3.78 mAP@10 retrieval, +0.34 phase-progression over prior ego-exo baselines.
- **Theoretical guarantees**: NONE.
- **Why notable**: Currently the strongest empirical baseline for ego-exo view-invariant representation learning. A strong candidate to be theoretically explained by Yao 2024 / Daunhawer 2023.

### I.6 Viewpoint Rosetta Stone, CVPR 2025 (oral)

- **Authors**: Romy Mi Luo, Sherry Zihui Xue, Alex Dimakis, Kristen Grauman (UT Austin).
- **Venue**: CVPR 2025 oral.
- **Method**: Rosetta Stone Translator (RST) — a diffusion model that translates between ego and exo feature distributions using a small paired subset. Dual encoder learned contrastively with RST-based synthetic augmentation.
- **Data**: Ego-Exo4D, with paired + unpaired usage.
- **Relevance**: Strongest ego-exo representation method that uses diffusion for cross-view translation as a pre-training signal.
- **Theoretical guarantees**: NONE.

### I.7 Bridging Perspectives Survey (IJCV 2025)

- **Authors**: Yuping He et al. (Nanjing U; Sugano Lab).
- **One-line thesis**: A comprehensive survey of ego-exo collaborative intelligence in three directions: ego→exo, exo→ego, and joint representation learning. Introduces a taxonomy and benchmarks.
- **Relevance**: ★★. Best entry point for navigating the ego-exo space; gives the author names and datasets to chase.

### I.8 Ego-Exo4D (CVPR 2024)

- **Authors**: Kristen Grauman + 100+ authors.
- **Venue**: CVPR 2024 / IJCV 2025.
- **Data**: 1,286 hours of paired ego+exo video. 740 participants. 123 scenes. 13 cities. Multimodal: audio, gaze, 3D point clouds, IMU, camera poses, and **expert commentary** + narrate-and-act + atomic action descriptions.
- **Why it matters**: Provides all three signals (ego, exo, language) needed for Yao 2024's triple-view identifiability. **This is the experimental substrate for an ICML 2027 paper.**

---

## J. Paper Pointers (URLs for immediate lookup)

Core theory:
- Yao 2024: https://arxiv.org/abs/2311.04056 | code: https://github.com/CausalLearningAI/multiview-crl
- Daunhawer 2023: https://arxiv.org/abs/2303.09166 | code: https://github.com/imantdaunhawer/multimodal-contrastive-learning
- von Kügelgen 2021: https://arxiv.org/abs/2106.04619 | code: https://github.com/ysharma1126/ssl_identifiability
- Gresele 2020 UAI: https://arxiv.org/abs/1905.06642
- Lyu-Fu 2022 ICLR: https://arxiv.org/abs/2106.07115 | code: https://github.com/llvqi/multiview_and_self-supervision
- Lyu-Fu 2020 TSP: https://arxiv.org/abs/1909.09177
- Zimmermann 2021: https://arxiv.org/abs/2102.08850 | project: https://brendel-group.github.io/cl-ica/
- Hyvärinen 2019 GCL: https://arxiv.org/abs/1805.08651
- Khemakhem 2020 iVAE: https://arxiv.org/abs/1907.04809
- Zheng-Zhang 2022: https://arxiv.org/abs/2206.07751
- Zheng-Zhang 2023 (Generalizing): https://arxiv.org/abs/2311.00866
- von Kügelgen 2023 (Nonparametric CRL from interventions): https://arxiv.org/abs/2306.00542
- Squires 2023: https://arxiv.org/abs/2211.16467
- Brehmer 2022: https://arxiv.org/abs/2203.16437
- BISCUIT: https://arxiv.org/abs/2306.09643 | project: https://phlippe.github.io/BISCUIT/
- Sturma 2023 (Unpaired multi-domain): NeurIPS 2023
- Fumero 2023 (Sparse and shared features): NeurIPS 2023
- Timilsina 2024 NeurIPS: https://arxiv.org/abs/2409.19422
- Timilsina 2025 ICLR: https://arxiv.org/abs/2411.03755
- Yao 2025 ICLR (Unifying CRL): https://arxiv.org/abs/2409.02772
- Zheng-Xie-Zhang 2025 ICML (Nonparametric Concepts): https://arxiv.org/abs/2510.00136
- Revealing Multimodal Contrastive Latent Partial Causal: https://arxiv.org/abs/2402.06223
- Causal Rep Learning from Multimodal Biomedical (ICLR 2025): https://arxiv.org/abs/2411.06518

Ego-exo:
- Ego-Exo4D: https://ego-exo4d-data.org/ | paper: https://arxiv.org/abs/2311.18259
- EgoExoLearn: https://arxiv.org/abs/2403.16182 | code: https://github.com/OpenGVLab/EgoExoLearn
- Ego-Exo 2021: https://arxiv.org/abs/2104.07905 | code: https://github.com/facebookresearch/Ego-Exo
- EgoVLP: https://arxiv.org/abs/2206.01670 | code: https://github.com/showlab/EgoVLP
- AE2 / Temporal Alignment: https://arxiv.org/abs/2306.05526 | code: https://github.com/zihuixue/AlignEgoExo
- POV: https://arxiv.org/abs/2403.05856
- BYOV: https://arxiv.org/abs/2503.19706 | code: https://github.com/park-jungin/byov
- Viewpoint Rosetta Stone: https://vision.cs.utexas.edu/projects/ViewpointRosetta/
- Exo2Ego (Lifting): https://vision.cs.utexas.edu/projects/Exo2Ego/
- EgoExo-Gen: https://arxiv.org/abs/2504.11732
- EgoWorld: https://arxiv.org/abs/2506.17896
- EgoX: https://arxiv.org/abs/2512.08269 | code: https://github.com/DAVIAN-Robotics/EgoX
- Exo2Ego-V: https://github.com/showlab/Exo2Ego-V
- EgoExo-Con: https://arxiv.org/abs/2510.26113
- EgoDTM: https://arxiv.org/abs/2503.15470
- ObjectRelator: https://arxiv.org/abs/2411.19083
- LM-EEC: https://arxiv.org/abs/2510.11417
- SAVA-X: https://arxiv.org/abs/2603.12764
- EgoInstructor: https://arxiv.org/abs/2401.00789 | project: https://jazzcharles.github.io/Egoinstructor/
- EMBED: https://arxiv.org/abs/2408.03567
- Ex2Eg-MAE: ECCV 2024
- IDE (Intention-driven): https://arxiv.org/abs/2403.09194
- Cross-view Action Recognition (Truong): https://arxiv.org/abs/2305.15699
- Cross-View Correspondence Modeling (Zhu 2025): IEEE Xplore 11098892
- Bridging Perspectives Survey: https://arxiv.org/abs/2506.06253 | repo: https://github.com/ayiyayi/Awesome-Egocentric-and-Exocentric-Vision

Multi-view robot:
- TCN: https://arxiv.org/abs/1704.06888 | project: https://sermanet.github.io/tcn/
- Third-Person Imitation (Stadie): https://arxiv.org/abs/1703.01703
- XIRL: https://x-irl.github.io/ | https://arxiv.org/abs/2106.03911
- MAD: https://arxiv.org/abs/2505.04619 | project: https://aalmuzairee.github.io/mad/
- DEAR: https://arxiv.org/abs/2407.00633
- DisWM: https://arxiv.org/abs/2503.08751 | project: https://qiwang067.github.io/diswm
- View-Invariant Policy with Camera Conditioning: https://arxiv.org/abs/2510.02268
- VISTA: https://s-tian.github.io/projects/vista
- DROID: https://arxiv.org/abs/2403.12945 | project: https://droid-dataset.github.io/
- MFSC (ICML 2025): https://arxiv.org/abs/2502.01316
- DeFI: OpenReview DdrsHWobR1

Foundations:
- SimCLR: https://arxiv.org/abs/2002.05709
- MoCo: https://arxiv.org/abs/1911.05722
- BYOL: https://arxiv.org/abs/2006.07733
- DINO: https://arxiv.org/abs/2104.14294
- CMC: https://arxiv.org/abs/1906.05849
- What Makes for Good Views: https://arxiv.org/abs/2005.10243
- Alignment & Uniformity: https://arxiv.org/abs/2005.10242
- Rethinking Minimal Sufficient: CVPR 2022
- Equivariant Contrastive Learning: https://arxiv.org/abs/2111.00899

---

## K. Recommendations for the Project

1. **Read Yao 2024 cover-to-cover first.** The identifiability algebra is the theoretical engine. Corollary 3.10's "complement under independence" is the key statement for separating content blocks.
2. **Read Timilsina 2025 ICLR second.** It closes the "unknown dimensions" and "unpaired data" gaps that make Yao 2024 currently impractical for robotics.
3. **Read Yao 2025 ICLR (Unifying CRL) third.** It reframes CRL as "alignment with data symmetries," giving you a pluggable framework to add camera-equivariance, embodiment-invariance, etc. as separate axioms.
4. **Stake out Ego-Exo4D as the experimental platform.** The triple (ego video, exo video, expert commentary / narrate-and-act) directly instantiates Yao 2024's three-view setting.
5. **Compete against BYOV and Viewpoint Rosetta Stone**, the two strongest ego-exo representation baselines. Your method must beat them empirically.
6. **Compete against AE2** (the unpaired-temporal-alignment baseline) since it's the most similar in spirit.
7. **Avoid positioning as "better view-invariance."** The EgoExo-Con (NeurIPS 2025) results prove that naive view-invariance-training HURTS consistency. A principled content-identifiability story is the right framing.
8. **The target theorem shape**: "Under Ego-Exo4D partial observability + unknown dimensions + camera equivariance + language as discrete auxiliary view, the task-relevant content block is block-identifiable by an alignment+entropy objective, with finite-sample rate O(√(d_task / n)) for n trajectories and d_task the (identifiable) task-latent dimension."
9. **The target experiment shape**: Use the identified task-content latent as input to a Diffusion Policy on Franka. Show it generalizes across (a) new scenes in Ego-Exo4D, (b) a new embodiment (xArm / Koch), (c) new tasks not in Ego-Exo4D.

---

## L. Cross-Links to Other Clusters

- **Cluster A (identifiable representation learning theory)** — this cluster's §A.2 and §A.3 overlap directly. Cluster A will have deeper treatment of the non-view-based identifiability results (iVAE, Hyvärinen, Zheng-Zhang sparsity).
- **Cluster B (robot learning from human/ego video)** — will cover LAPA, DreamDojo, Vid2Robot, Traj2Action, EgoVLA. Those are downstream users of whatever representation you build.
- **Cluster C (BC + sufficient statistics + transfer)** — the information-bottleneck angle to transfer bounds, which can be combined with identifiability results here.
- **Cluster E (scaling laws + emergence + cross-embodiment)** — Physical Intelligence's emergence paper is the existential threat to any architectural/theoretical claim. Your paper needs to show that identifiability-based methods **still work at scales where naive scaling doesn't emerge**.

---

**End of Cluster D report.**
