# Literature Survey: Ego-Video → Robot Policy (Fundamental Angles)

**Date**: 2026-04-11 (second pass after SlotAsk 6/10 "incremental" outcome)
**Mandate**: find FUNDAMENTALLY novel directions — theorem + experiment papers that are not incremental combinations. Triggered by ICML2026 rejection of `current_states/ICML2026_EgoXEdit.pdf` (previous thesis, score 2/3/3).

---

## 1. The space is deeply crowded (2025-2026)

Ten research threads now share this territory. An incremental paper has <5% chance at ICML 2027 against this competition:

### Thread A — Latent action pretraining from video (heavily crowded)
- **LAPA** (ICLR 2025 + CoRL LangRob Best Paper 2024) — VQ-VAE latent actions, 30× pretraining efficiency
- **ConLA** (arXiv 2602.00557) — contrastive disentanglement of visual appearance from motion; addresses LAPA's shortcut-learning problem
- **LAWM / Latent Action Pretraining Through World Modeling** (arXiv 2509.18428) — adds world model to LAPA
- **Joint-Aligned Latent Action** (arXiv 2602.21736) — scalable in-the-wild VLA pretraining with latent actions
- **LAC-WM / Latent Action Foundation World Models** — shared latent action space across embodiments, 46.7% gain with embodiment scale
- **DreamDojo** (arXiv 2602.06949, NVIDIA, Feb 2026) — 44,711 hours egocentric human video, 32-d continuous latent action via spatiotemporal Transformer VAE, 10.81 FPS real-time

### Thread B — World models from video (heavily crowded)
- **V-JEPA 2** (arXiv 2506.09985, Meta, June 2025) — 1M+ hours internet video, V-JEPA-2-AC for robotic planning (<62 hours unlabeled Droid), zero-shot Franka deployment
- **DINO-WM** (ICLR 2026) — world model on DINOv2 patch features, zero-shot planning
- **DexWM** (arXiv 2512.13644, Dec 2025) — Hand Consistency Loss, 900 hours human + non-dexterous data, beats DP by 50% on Franka+Allegro

### Thread C — Emergence from scale (the biggest bear case for any architectural idea)
- **Emergence of Human-to-Robot Transfer in VLAs** (Physical Intelligence, arXiv 2512.22414, Dec 2025) — human→robot transfer *emerges* from sufficient diverse pretraining; no special architecture needed. Key quote: "with sufficiently diverse robot pre-training our method can nearly double the performance on generalization settings seen only in human data." This paper is the biggest threat to any architectural disentanglement approach.

### Thread D — Egocentric datasets + VLAs
- **EgoExo4D** (Grauman et al., CVPR 2024, IJCV 2025) — 1,286 hours, 740 participants, 123 scenes, 13 cities. Paired ego+exo, IMU, gaze, 3D point clouds, expert commentary. **Most under-exploited asset in the field.**
- **EgoDex** (arXiv 2505.11709) — 829 hours egocentric + paired 3D hand/finger tracking
- **EgoVLA** — VLA pretrained on egocentric hand/wrist prediction
- **Ego4D** (Grauman et al., CVPR 2022) — 3,670 hours, 923 participants

### Thread E — Video as control signal (passive)
- **Vid2Robot** (RSS 2024), **Gen2Act** (NeurIPS 2024), **VRB** — video as goal spec
- **VidBot** (CVPR 2025) — 3D actions from in-the-wild 2D video
- **Traj2Action** (arXiv 2510.00491) — 3D trajectory as intermediate
- **VideoVLA** (arXiv 2512.06963) — video generators as robot policies

### Thread F — Disentanglement approaches (user's own rejected ICML thread)
- **ICML2026 EgoXEdit** (user's rejected paper) — dual contrastive task/embodiment disentanglement via CLUB+InfoNCE for cross-embodiment video editing. Reviewer scores 2/3/3.
- **Egocentric Cross-Embodiment Video Editing via Dual Contrastive** (OpenReview hGcb46DWQD, Oct 2025) — possibly same or concurrent work. Dual contrastive on orthogonal latent spaces.
- **BC-IB** (ICML 2025) — Information Bottleneck principle for behavior cloning; theoretical analysis of IB transferability

### Thread G — Affordances from video
- **Learning Precise Affordances from Egocentric Videos** (ICCV 2025)
- **Robo-ABC**, **VRB** — older affordance work
- Affordances are snapshots, not temporal; limited expressivity

### Thread H — Ego-Exo view-invariant representation learning
- **Bootstrap Your Own Views (BYOV)** (arXiv 2503.19706) — masked ego-exo modeling for fine-grained view-invariant representations; uses causal temporal dynamics + cross-view alignment
- **Viewpoint Rosetta Stone** (CVPR 2025) — unpaired ego-exo for view-invariant representations
- **EgoExo-Gen** (OpenReview 8J2DrrWDKE) — ego video prediction from exo + first ego frame + language
- **EgoX** (DAVIAN Robotics) — ego video generation from a single exo video
- **EgoDTM** (arXiv 2503.15470) — 3D-aware ego video-language pretraining
- **Temporal Alignment for Fine-grained View-Invariant** (arXiv 2306.05526, 2023)

### Thread I — Causal representation learning (adjacent, not yet applied to ego-video+robot)
- **BISCUIT** (Lippe 2023) — causal representation learning from binary interactions, robot-inspired datasets
- **iVAE** (Khemakhem et al., 2020) — identifiable VAE with auxiliary variables
- **Weakly supervised CRL** (Brehmer et al., NeurIPS 2022)
- **Causal Representation Learning with Observable Sources as Auxiliaries** (arXiv 2509.19058)
- **Identifiability Guarantees for Causal Disentanglement from Purely Observational Data** (arXiv 2410.23620)
- **Nonparametric Identifiability of Causal Representations** (NeurIPS 2023)
- **ROPES** — score-based CRL for robot pose
- **Improving Imitation via Causal Confusion Resolution** (arXiv 2507.22380)

### Thread J — Data scaling laws
- **Data Scaling Laws in Imitation Learning** (ICLR 2025 Oral, 40k demos, >15k rollouts) — power-law relationships for same-embodiment generalization
- **Scaling Laws for Pre-training Agents and World Models** (OpenReview HHwGfLOKxq) — language-like scaling emerges in world modeling
- Notable limitation: **ICLR 2025 scaling laws paper studies SAME embodiment only, not cross-embodiment**

---

## 2. What scaling does NOT solve (documented empirically)

From the ICLR 2025 Data Scaling Laws paper and follow-ups:
- **Task-level generalization**: scale to thousands of tasks is infeasible
- **Initial pose sensitivity**: 2-3 cm deviation → total failure
- **Visual generalization**: 40% drop from color change, total failure from camera angle
- **Compositional understanding**: models couldn't find door handles after 200 demos
- **Pretrained vision adds ~0%**: training from scratch matched pretrained weights
- **Data requirements**: ~4M episodes estimated for a generalist

These limitations are where **architecture genuinely matters**, and where a fundamentally novel contribution can live.

---

## 3. Structural gaps (candidates for fundamental novelty)

| # | Gap | Why fundamental | Who's close |
|---|---|---|---|
| **Φ1** | **No identifiability theorem** for disentanglement of task/embodiment factors from ego-video in a robot-manipulation setting | Classical result: unsupervised disentanglement is provably impossible without auxiliary variables or inductive bias. Nobody has provided the right auxiliary variables for this domain. | iVAE (ICA framework), BISCUIT (binary interactions), user's own CLUB+InfoNCE (no identifiability) |
| **Φ2** | **No cross-embodiment scaling law** | ICLR 2025 paper did same-embodiment scaling. Physical Intelligence's emergence paper showed qualitatively but gave no functional form. A cross-embodiment scaling law with predictive power is novel. | Data Scaling Laws (ICLR 2025), PI Emergence (Dec 2025) |
| **Φ3** | **No theory of when emergence happens** | PI's emergence is empirical. Under what conditions on (data diversity, task similarity, embodiment gap) does emergence occur? A theorem + empirical phase diagram would be fundamental. | PI Emergence |
| **Φ4** | **Ego-exo pairing as auxiliary variables** for identifiable CRL in robot learning is **unexplored** | EgoExo4D provides 1,286 hours of paired ego+exo — perfect for multi-view identifiable representation learning, but nobody has used it for robot policy. | BYOV, Viewpoint Rosetta Stone (ego-exo rep learning without identifiability guarantees) |
| **Φ5** | **No combined observational+interventional identifiability** for robot policy | Ego-video is observational; robot deployment is interventional. Combining them theoretically gives identifiability under weaker assumptions than either alone. | Linear Causal Disentanglement via Interventions (2022) |
| **Φ6** | **No information-theoretic transfer bound** for cross-embodiment | What's the minimum mutual information between ego-video and robot trajectory that's sufficient for transfer? BC-IB did IB within behavior cloning but not cross-embodiment. | BC-IB (ICML 2025) |
| **Φ7** | **No compositional grammar of manipulation primitives** with provable identifiability from video | Many latent action methods extract continuous or small-vocabulary latent actions. A compositional grammar (with identifiability) is unexplored. | LAPA, DreamDojo (continuous/VQ-VAE, no grammar, no identifiability) |
| **Φ8** | **No equivariant/group-theoretic formulation** of embodiment | Cross-embodiment could be posed as a group action on trajectories. Equivariant representations give provable transferability. Not applied to ego-video + robot. | E(3)-equivariant networks in robotics (different setting) |

---

## 4. The structure of an ICML/NeurIPS-grade paper in this space

A defensible fundamentally novel paper would have ALL FOUR:

1. **A clean problem formulation** that isolates a specific failure mode of existing methods. E.g. "task/embodiment disentanglement without auxiliary variables is provably non-identifiable, yet every prior work does this unsupervised."
2. **A theorem** that characterizes when the problem is solvable. E.g. "with ego-exo pairing as auxiliary variables, identifiability holds up to permutation under X conditions."
3. **An architecture** instantiating the theorem. E.g. "dual-view encoder with IB constraint."
4. **Empirical verification** that matches the theory. E.g. "on EgoExo4D → LIBERO, the predicted identifiability metric correlates 0.8+ with downstream transfer success."

Incremental papers have 1-2 of these; fundamental papers have 3-4.

---

## 5. The key lesson from ICML2026 rejection

The user's rejected paper "Bridging the Embodiment Gap: Disentangled Cross-Embodiment Video Editing" scored 2/3/3. The rejection critiques (from `AUTO_REVIEW.md`):
- Limited embodiment/task diversity (1 robot, 3 tasks)
- SE(3) annotation dependency
- Masking assumption
- No real-robot validation
- Weak downstream validation (BC losses, modest closed-loop gains)
- No video-only data support
- Limited quantitative disentanglement evidence
- Notation inconsistencies

The meta-issue: **the paper did disentanglement without a theorem and without strong empirical evidence for the claimed transfer benefit**. The next paper must fix both.

---

## 6. Where fundamental novelty can still live (synthesized from gaps)

The highest-leverage directions combine multiple gaps:

- **Φ1 + Φ4**: Identifiability theorem using ego-exo pairing as auxiliary variables
- **Φ2 + Φ3**: Cross-embodiment scaling law + theoretical characterization of emergence
- **Φ5 + Φ6**: Combined obs+interv identifiability with information-theoretic bounds
- **Φ7 + Φ8**: Compositional grammar via equivariant representations

Each of these has the structure (problem + theorem + architecture + empirics) needed for top venue acceptance.

The **tightest, most feasible combination** is **Φ1 + Φ4** — it has:
- A clean theorem (nonlinear ICA identifiability via auxiliary view variable)
- An existing dataset (EgoExo4D, 1,286 hours already collected)
- Straightforward architecture (dual encoder + independence constraint)
- Natural transfer experiment (EgoExo4D → LIBERO)
- Strong differentiation from every competitor in Thread A-F
- Answers the bear case (PI's emergence) by providing a theoretical alternative that works at a fraction of the data

Other strong combinations:
- **Φ3**: a phase-diagram paper on emergence would be empirically heavy but theoretically novel
- **Φ2**: a cross-embodiment scaling law paper would be empirically heavy but predictively useful

---

## 7. What would NOT be fundamentally novel

These ideas would be incremental and should NOT be pursued:
- "Add information bottleneck to LAPA" — incremental combination
- "Scale DreamDojo with our dataset" — just scaling
- "Better contrastive loss for ego-exo" — incremental
- "New benchmark for cross-embodiment aliasing" — tooling, not method
- "Combine V-JEPA 2 with VCA clicks" — architectural mashup
- "Disentangle task from embodiment with dual contrastive objective" — **this is literally the user's rejected paper**
- "TypedAsk / SlotAsk style interactive clarification" — we already did this and it's 6/10

These are the kinds of ideas I'll actively kill in Phase 2.
