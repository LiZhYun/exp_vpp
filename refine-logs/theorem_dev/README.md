# Theorem Development Workspace — ICML 2027

**Project**: Cross-embodiment robot transfer from human ego-video, theorem-first.
**Target**: ICML 2027 (deadline ~January 2027) or NeurIPS 2026 (deadline ~May 2026).
**Lead**: Aalto, primary robot Franka, cluster Triton, prototype on local 4070 12GB.
**Mandate**: most rigorous work — no incremental, no borderline.

---

## The two candidate theorems

### Theorem 1 — Transfer Identifiability (PRIMARY)

**Informal**: An identifiable task representation `ẑ_task` extracted from human ego-video, satisfying mild conditions, is a sufficient statistic for cross-embodiment robot transfer. The transfer error is bounded by representation error + smooth-BC error + coverage gap, and **does not contain a raw human-robot domain gap term**.

**Why fundamental**: First theoretical connection between Causal Representation Learning theory (CRL) and behavior cloning theory. Published nowhere; the field has been circling this question since Locatello 2019 empirically disproved the assumed link between identifiability and downstream benefit.

**Dependency stack**:
- **Foster, Block, Misra, Rakhlin, Simchowitz 2024**: provides `BC_error` term (Foster's "smooth BC linear rate" replaces compounding)
- **Khemakhem et al. 2020 (iVAE)** + **Hyvärinen et al. 2019**: provides `representation error ε` from auxiliary-variable identifiability
- **Combes et al. 2020 (Generalized Label Shift)**: addresses Zhao 2019's conditional-shift caveat
- **Huang et al. 2022**: provides "action-sufficient" representation theory
- **Lambrechts et al. 2024**: provides recent control-relevant representation theory
- **Foster 2024 + Combes 2020 composition**: a constructive lower bound showing marginal-invariance methods are strictly worse than identified-representation methods (THIS IS THE NOVELTY)

**The hardest piece**: the constructive lower bound (Step 5 in Cluster C's plan). Without it, the theorem is "sufficient statistic + classical DA" — trivial and non-publishable.

### Theorem 2 — PCA Escape for Latent Actions (SECONDARY / supports Theorem 1)

**Informal**: All existing latent action pretraining methods (LAPA, Genie, ConLA, DreamDojo, ...) provably converge to PCA on frame deltas in the linear limit. Under [structural condition], latent actions are identifiable beyond PCA, and this identifiability translates to bounded transfer error via Theorem 1.

**Why fundamental**: Directly extends "What Do Latent Action Models Actually Learn?" (NeurIPS 2025) which proved the PCA limit but did not provide the escape. The escape via [structural condition] is the contribution.

**Dependency stack**:
- **"What Do Latent Action Models Actually Learn?" 2025**: the PCA limit theorem we extend
- **Lachapelle et al.**: sparsity-based identifiability (one candidate structural condition)
- **Yao et al. ICLR 2024**: multi-view auxiliary structure (another candidate)
- **Yao et al. ICLR 2025**: invariance principle framework (the scaffolding)
- **Hyvärinen et al. 2019**: auxiliary variable identifiability foundations

---

## Workspace structure

```
theorem_dev/
  README.md                 - this file
  paper_notes/              - structured notes per load-bearing paper
    yao_2024.md             - Multi-View CRL with Partial Observability
    yao_2025.md             - Unifying CRL with Invariance Principle
    foster_2024.md          - Smooth IL breaks compounding
    khemakhem_2020.md       - iVAE
    hyvarinen_2019.md       - Auxiliary variable nonlinear ICA
    locatello_2019.md       - Impossibility result
    latent_action_pca_2025.md  - "What Do Latent Action Models Actually Learn?"
    combes_2020.md          - Generalized label shift
    lachapelle_sparsity.md  - Mechanism sparsity identifiability
    daunhawer_2023.md       - Multi-modal contrastive identifiability
    gamella_2025.md         - Sanity Checking CRL
    huang_2022.md           - Action-sufficient representation
    lambrechts_2024.md      - Recent control representation
  theorem_1_sketch.md       - Transfer Identifiability draft
  theorem_2_sketch.md       - PCA Escape draft
  dependency_graph.md       - the theorem dependency graph
  open_questions.md         - things we don't yet know
  proof_attempts/           - failed proofs, what we learned, dead ends
```

---

## Workflow

1. **Deep read phase** (current): extract theorem statements, assumptions, limits from each load-bearing paper into `paper_notes/`.
2. **Synthesis phase**: build the dependency graph from the paper notes; identify exactly where our theorems plug in.
3. **Theorem drafting phase**: draft formal statements for Theorem 1 and Theorem 2 with explicit dependencies.
4. **Proof attempt phase**: try the proof; document failures in `proof_attempts/`.
5. **External review phase**: Codex round 3 with the drafted theorems.
6. **Iterate** until theorems are clean.
7. **Empirical validation phase**: synthetic experiments first, then Franka.
8. **Cross-embodiment stretch goal**: Booster + Spot if time permits.

---

## Key constraints

- **Most rigorous**: every assumption traced to a source, every theorem cited verbatim, no hand-waving.
- **Local prototyping**: 4070 12GB for code dev, fast iteration.
- **Cluster training**: Triton for full training runs.
- **Real robot validation**: Franka primary, Booster + Spot stretch.
- **Timeline**: 8-9 months until ICML 2027 deadline.
- **Anti-incremental filter**: every step must contribute to a fundamentally novel result, not a corollary stack.

---

## Status

| Phase | Status |
|---|---|
| Lit review (5 clusters) | ✅ done |
| Master synthesis | ✅ done |
| Workspace setup | ✅ done |
| Deep read phase | 🟡 in progress (6 agents dispatched) |
| Synthesis phase | ⏸ blocked on deep read |
| Theorem drafting | ⏸ blocked on synthesis |
| Proof attempt | ⏸ blocked on theorem drafting |
| External review (Codex r3) | ⏸ blocked on proof attempt |
| Empirical validation | ⏸ blocked on theorems |
| Cross-embodiment stretch | ⏸ blocked on Franka results |

Current focus: the deep read phase. 6 papers in parallel via agents. Once they return, synthesize and start drafting Theorem 1.
