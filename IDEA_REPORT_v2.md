# Idea Discovery Report v2 — Fundamental Novelty in Ego-Video → Robot Policy

**Direction**: After ICML2026 rejection (EgoXEdit, 2/3/3) and the SlotAsk 6/10 "borderline" outcome, pivot to fundamentally novel work. Ego-centric human video as substrate, disentangled representation learning as a possible technique, target ICML/NeurIPS not CoRL.

**Date**: 2026-04-11
**Pipeline state**: Phase 1 (wide lit survey) → Phase 2 (fundamental idea generation). Phases 3-5 pending user checkpoint.
**Literature survey**: `refine-logs/ego_video_fundamental_lit_survey.md`
**Previous work**: `current_states/ICML2026_EgoXEdit.pdf` (rejected), `refine-logs/SLOTASK_PROPOSAL.md` (6/10 weak accept — judged incremental)

---

## Phase 1 Synthesis — The Crowding Problem

Ten competing research threads now occupy the ego-video → robot space. Most are incremental combinations. The **structural novelty gaps that remain** are:

- **Φ1**: No identifiability theorem for task/embodiment disentanglement from ego-video.
- **Φ2**: No cross-embodiment scaling law (ICLR 2025 paper is same-embodiment only).
- **Φ3**: No theoretical characterization of when Physical Intelligence's "emergence" happens.
- **Φ4**: Ego-exo pairing as auxiliary variables for identifiable CRL is **unexplored**.
- **Φ5**: No combined observational+interventional identifiability framework for robot learning.
- **Φ6**: No information-theoretic cross-embodiment transfer bound.
- **Φ7**: No compositional manipulation grammar with identifiability guarantees.
- **Φ8**: No equivariant/group-theoretic formulation of embodiment.

The biggest bear case: **Physical Intelligence's "Emergence of H→R Transfer" (Dec 2025)** argues that transfer emerges from scale alone, no architecture needed. Any fundamental paper must answer this directly.

---

## Phase 2 — Ranked Fundamental Ideas

Each idea is scored on 5 dimensions (1-5): **Novelty, Feasibility on 4070 12GB, Theory depth, Empirical testability, ICML acceptance likelihood**. Maximum total: 25.

### 🥇 Idea 1: IdentEgoExo — Identifiable Task/Embodiment Disentanglement via Ego-Exo Pairing ***(RECOMMENDED)***

**Score: 23/25** (Novelty 5, Feasibility 4, Theory 5, Empirical 4, ICML 5)

**One-sentence thesis**: Under mild independence assumptions, using ego-exo paired video as auxiliary variables yields **identifiable** task/embodiment disentanglement up to permutation, in contrast to the provably-non-identifiable contrastive approaches (including the user's rejected ICML paper).

**Theorem (sketch)**:
Let `x_ego` and `x_exo` be paired video observations of the same manipulation event. Assume a generative process:
- `z_task ⊥ z_embody` (independence in prior)
- `x_ego = f_ego(z_task, z_embody)` and `x_exo = f_exo(z_task, z_embody)` with injective `f_·`
- View-specific factors `z_view ∈ {ego, exo}` are observed (auxiliary variable)

Then by Hyvärinen et al.'s nonlinear ICA framework (generalized to auxiliary variables):
`z_task` is identifiable up to component-wise monotonic transformation if:
1. The mapping from `(z_task, z_embody, z_view)` to `(x_ego, x_exo)` is injective.
2. `z_task` and `z_embody` are sufficiently independent.
3. We observe paired data across sufficient `z_view` values.

This gives a **provable** alternative to the user's rejected CLUB+InfoNCE approach, which lacked identifiability.

**Architecture**:
- Frozen V-JEPA 2 / DINOv2 video encoder (no retraining)
- Dual encoder: `g_task` and `g_embody`, each taking frozen features + view-token
- Independence constraint via MI minimization (CLUB) OR variational lower bound (iVAE-style)
- Contrastive pull within task (same event, different view), push across events
- Total params: <50M (fits 12GB easily)

**Empirical**:
1. Train on **EgoExo4D** (1,286 hours, already collected — NO new data needed)
2. Evaluate identifiability via:
   - Mean Correlation Coefficient (MCC) to known latents on synthetic data
   - Linear probe accuracy on task classification vs embodiment classification
3. Downstream transfer: encode robot trajectories from LIBERO/CALVIN via `g_task`, use as task prior for policy
4. Core comparison: **scale-matched baseline** — train without auxiliary view variable (i.e., just contrastive) and show it's NOT identifiable (fails MCC test) despite looking like it works on some tasks

**Why it's fundamentally novel (vs the crowded field)**:
- **vs LAPA/ConLA/LAWM/DreamDojo**: These use contrastive or VQ-VAE but have NO identifiability guarantees. They may look similar but are provably non-identifiable in the unsupervised setting.
- **vs BYOV / Viewpoint Rosetta Stone**: These use ego-exo but for view-invariance, NOT for task/embodiment separation with identifiability.
- **vs user's rejected ICML paper**: That paper used CLUB+InfoNCE but without auxiliary variables, making it provably non-identifiable — this is one concrete reason the ICML reviewers could kill it.
- **vs Physical Intelligence's Emergence**: Directly answers it. PI claims "scale is all you need"; IdentEgoExo claims "with the right auxiliary variables, you need far less data AND get a theorem."

**Pre-committed claim**:
`IdentEgoExo achieves identifiable task disentanglement on EgoExo4D (MCC ≥ 0.85 vs ≤ 0.6 for non-identifiable baseline) AND this identifiability translates to 2x better downstream transfer efficiency to robot policies on LIBERO.`

**Failure mode / pivot**: if MCC doesn't correlate with downstream success, we still have a novel CRL theory paper (no robot experiments needed) — but less punch.

**Compute budget**: ~100 GPU-hours on 4070 (frozen encoders + small trainable heads + LIBERO eval)

**Timeline**: 4 weeks (W1 setup, W2 identifiability experiments on synthetic, W3 EgoExo4D training, W4 LIBERO downstream + paper)

---

### 🥈 Idea 2: Counterfactual Ego-Video (CEV) — Disentanglement via Implicit Interventions

**Score: 20/25** (Novelty 4, Feasibility 4, Theory 4, Empirical 4, ICML 4)

**One-sentence thesis**: Multi-instance ego-video (same task performed by different people in different styles) provides implicit counterfactual interventions on the "style" factor while holding "task" fixed — giving identifiability under weaker assumptions than purely observational approaches.

**Theorem (sketch)**: If we have N≥2 video instances sharing the same task latent `z_task` but different style latents `z_style`, then `z_task` is identifiable up to permutation under sparse mechanism shift assumptions (Brehmer et al., NeurIPS 2022).

**Architecture**: Dual encoder, multi-instance contrastive loss grouping videos by task label, style-contrast between instances.

**Why it's novel**: Uses multi-instance structure of ego-video for identifiability — no one has done this for robot learning.

**Why it's #2 not #1**: Weaker theoretical guarantee (requires sparse mechanism shifts), needs task labels (not fully unsupervised), more overlap with existing multi-instance BC methods.

---

### 🥉 Idea 3: Effect Equivalence Learning (EEL)

**Score: 20/25** (Novelty 4, Feasibility 4, Theory 4, Empirical 4, ICML 4)

**One-sentence thesis**: Two trajectories are "effect-equivalent" iff they produce the same state transition. Cross-embodiment transfer is learning a representation that preserves effect-equivalence, and identifiability holds iff the effect space has full rank.

**Theorem (sketch)**: Effect-equivalence classes form a sufficient statistic for transfer under a measurable regularity condition on the action-to-effect map.

**Architecture**: Contrastive learning on effect-equivalent video pairs (extracted via state change detection from ego-video) + robot policy that operates in effect-space.

**Why it's novel**: Reframes transfer as a sufficient-statistic problem with a clean theoretical characterization.

**Why it's #3**: Less theoretically powerful than IdentEgoExo (sufficient statistic is weaker than identifiable factor).

---

### Idea 4: Structured Causal World Model from Ego-Exo

**Score: 20/25** (Novelty 5, Feasibility 2, Theory 5, Empirical 3, ICML 5)

**One-sentence thesis**: A world model with explicit causal factors (task, embodiment, scene) where ego-exo pairing serves as an intervention on the view factor, enabling identifiable causal variable learning.

**Why not #1**: Ambitious scope — world model training on EgoExo4D is expensive. Risk of not finishing in 4 weeks on a 4070. Best as a longer-horizon paper.

---

### Idea 5: Cross-Embodiment Scaling Law

**Score: 16/25** (Novelty 4, Feasibility 2, Theory 3, Empirical 3, ICML 4)

**One-sentence thesis**: Characterize performance as a functional form `f(N_ego, N_robot, task_div, embody_div)` and use it to predict failure regimes of PI's "emergence".

**Why not #1**: Compute-heavy (needs many training runs). Best as a follow-up paper with collaborator compute.

---

### Idea 6: Emergence Phase Diagram

**Score: 18/25** (Novelty 4, Feasibility 3, Theory 4, Empirical 3, ICML 4)

**One-sentence thesis**: Theoretically characterize and empirically verify WHEN Physical Intelligence's emergence occurs, providing a predictive phase diagram.

**Why not #1**: Requires reproducing PI's emergence baseline, which is expensive.

---

### Idea 7: Compositional Manipulation Grammar

**Score: 18/25** (Novelty 5, Feasibility 2, Theory 4, Empirical 3, ICML 4)

**One-sentence thesis**: A hierarchical VQ-VAE with sparsity regularization extracts a formal grammar of manipulation primitives; prove identifiability of the grammar under sparsity assumptions.

**Why not #1**: Architectural complexity + unclear empirical signature.

---

### Idea 8: Equivariant Task Representation

**Score: 18/25** (Novelty 5, Feasibility 2, Theory 4, Empirical 3, ICML 4)

**One-sentence thesis**: Formalize embodiment as a (approximate) group action on trajectories; learn equivariant representations via group-convolutional networks for provable transferability.

**Why not #1**: Embodiment group is ill-defined (human and robot are topologically different). Theoretical beauty doesn't translate cleanly to practice.

---

### Idea 9: Information-Theoretic Transfer Bound

**Score: 17/25** (Novelty 3, Feasibility 4, Theory 4, Empirical 3, ICML 3)

**One-sentence thesis**: Derive `I(ego; robot_action | task) ≥ H(task | robot_state)` as the minimum MI condition for transfer; verify empirically.

**Why not #1**: Theorem is clean but empirical verification is indirect. Closer to BC-IB territory.

---

### Idea 10: Unsupervised Task Token Emergence

**Score: 15/25**. Too close to existing latent action work.

---

## Killed Ideas (explicit anti-incremental filter)

These are the ideas I actively killed to avoid repeating the SlotAsk mistake:

| Killed idea | Why killed |
|---|---|
| "Add IB to LAPA" | Incremental combination |
| "Better contrastive loss for ego-exo" | Incremental, no theorem |
| "Dual contrastive for cross-embodiment" | **This is literally the user's rejected ICML paper** |
| "Scale DreamDojo with our data" | Just scaling, no science |
| "New aliasing benchmark" | Tooling not method |
| "Combine V-JEPA 2 + VCA clicks" | Architecture mashup |
| "SlotAsk v2 with more modalities" | Codex already rated this 6/10 |
| "Affordance from ego-video" | Crowded, no theorem |
| "Hand retargeting from ego-video" | Many existing papers |
| "Action prediction from ego-hand" | EgoVLA, EgoDex already |

---

## Executive Recommendation

**Proceed with Idea 1: IdentEgoExo** as the lead. Three reasons:
1. **Strongest theoretical grounding**: Hyvärinen-style identifiability gives a PROVABLE result, not just "it works empirically". ICML reviewers reward theorems.
2. **Cleanest empirical story**: MCC → downstream transfer correlation is a falsifiable, interpretable experimental signature.
3. **Directly addresses PI's emergence thesis**: gives a principled alternative that works at a fraction of the data.

Before committing, I recommend:
- **Phase 3 novelty check** on "identifiable CRL with ego-exo auxiliary variables in robot learning" (particularly check recent NeurIPS 2025 and ICML 2026 papers).
- **Phase 4 Codex review** with an explicit instruction to assess against ICML 2027 not CoRL 2026 — the user wants fundamental novelty.

## What I need from you

Three options — tell me which to pursue:

1. **Proceed with IdentEgoExo (Idea 1)** to Phase 3-4 (novelty check + Codex review). Highest-novelty, strongest theory, risk: abstract topic.
2. **Proceed with Counterfactual Ego-Video (Idea 2) or Effect Equivalence (Idea 3)** instead. Slightly less theoretical depth but arguably cleaner empirical story.
3. **Merge ideas 1+4 into a bigger story**: "Identifiable Causal World Model from Ego-Exo Pairing." Most ambitious. Scope risk.
4. **Something else entirely** — if you see a direction I missed, tell me and I'll redirect.

I won't invoke Codex until you pick a direction — last time we burned a review on SlotAsk and got a 6/10. This time I want your alignment first.
