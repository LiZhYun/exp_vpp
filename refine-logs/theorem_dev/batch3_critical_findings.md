# Batch 3 Deep-Read Critical Findings

**Date**: 2026-04-13
**Papers read**: Subramanian 2022, Shrestha & Fu (Timilsina-precursor) 2025, Daunhawer 2023
**Implication**: Theorem 1 v2 has THREE new structural issues from these deep reads. Must address before Codex round 3.

---

## Critical issue #1 — Discrete-T contradicts InfoNCE-style identifiability (load-bearing)

**Source**: Daunhawer 2023 Appendix B.2 Figure 5c.

**Finding**: InfoNCE-based contrastive learning (Daunhawer Theorem 1, Yao 2024 Theorem 3.2) **empirically fails on discrete content with few classes** — style leaks into the encoder.

**Why this matters for our Theorem 1**:
- Theorem 1 v2 commits to **discrete T with K classes** (LIBERO/EgoExo4D vocabulary) to make Combes 2020 GLS applicable.
- But our identifiability ingredient (Yao 2024 / Daunhawer 2023) **fails on discrete content**.
- This is a structural inconsistency: the two ingredients of Theorem 1 cannot be simultaneously instantiated in their standard forms.

**Resolution paths**:
1. **iVAE/Khemakhem 2020 path** (RECOMMENDED). iVAE allows **discrete auxiliary u** (= task labels). Identifiability is up to permutation + monotonic, compatible with discrete content. The diversity condition is a count condition on K rather than a continuity condition.
2. **Continuous task embeddings**. Replace discrete T with a continuous task vector θ_T (e.g., language embedding). Breaks GLS but recovers Daunhawer/Yao.
3. **Continuous-class GLS**. Generalize Combes 2020 GLS to continuous classes via density-ratio matching. Open theoretical problem.

**Action**: pivot identifiability route from Yao 2024 → iVAE/Khemakhem 2020 with discrete auxiliary u = task labels.

---

## Critical issue #2 — Subramanian/Lambrechts is single-POMDP only

**Source**: Subramanian 2022 deep-read.

**Finding**: Subramanian's AIS framework gives sufficient-statistic-for-control bounds **within a single POMDP**. There is no cross-domain extension. The Lambrechts 2024 Theorem 1 reduction is tight to Subramanian Theorem 27.

**Why this matters for our Theorem 1**:
- A2 (task invariance of expert) requires a sufficient statistic for control that is **embodiment-invariant**.
- Subramanian/Lambrechts give us "sufficient for control on a single POMDP", not "sufficient for control across embodiments".
- We need a NEW theorem: "AIS trained on source POMDP is approximately sufficient on target POMDP, with approximation degrading by some d_F(μ^src, μ^tgt) term."

**Resolution paths**:
1. **Construct a cross-domain AIS extension theorem ourselves**. This is genuinely new theoretical work. Compose Subramanian's (AP1) + (AP2b) bounds with a cross-domain TV/Wasserstein distance term.
2. **Restrict A2 to a stronger task-invariance assumption**: assume the expert policy is the same function of (s, T) across embodiments, which makes A2 trivial. Honest but stronger.

**Action**: pursue both — option 2 for the immediate Theorem 1, option 1 as a separate technical lemma if time permits.

---

## Critical issue #3 — Daunhawer assumes deterministic content sharing (Dirac)

**Source**: Daunhawer 2023 Section 7 limitations + Assumption 1.

**Finding**: Daunhawer (and Yao 2024 inheriting the same limitation) assume the shared content `c` is **deterministically identical** across the two views (Dirac at c). Real ego-exo pairs of "the same event" rarely have identical scenes, objects, lighting, camera positions.

**Why this matters for our Theorem 1**:
- A1 (identifiability) becomes vacuous when the deterministic-content assumption is violated.
- Real ego-exo data has CORRELATED (not identical) content.

**Resolution paths**:
1. **Stochastically-shared-content version**. Daunhawer flags this as open. Timilsina (Shrestha & Fu) 2025 partially addresses via sparsity. Still no clean theorem.
2. **Approximate-content theorem**. Add a slack ε_content for content similarity, propagate through identifiability bound. New theorem to prove.
3. **Empirical probe**. Stick with v2's empirically-conditional A1 (probe-measured MCC ≥ τ). The theory only kicks in when probe passes.

**Action**: option 3 (empirically-conditional A1) is already in v2. Frame as a feature, not a bug: "we make no asymptotic identifiability claim, only an empirical one."

---

## Critical issue #4 — Per-domain mixing function (Timilsina/Shrestha-Fu)

**Source**: Shrestha & Fu 2025 deep-read.

**Finding**: Their Theorem 3.4 (sparsity replaces known dimensions) requires a **shared mixing function g across domains**. Ego and exo cameras have different rendering — different intrinsics, viewpoints, lighting models.

**Why this matters**: We can't directly cite Shrestha & Fu 2025 as a black-box theorem.

**Resolution paths**:
1. **Lift viewpoint into style**: treat ego-vs-exo as part of the style latent z_style, keep g shared. This may conflate concepts but preserves the theorem.
2. **Per-domain g extension**: prove identifiability with g^(n). Open theoretical problem.
3. **Cite as inspiration, not theorem**: use the sparsity formulation in our architecture but don't cite as identifiability proof.

**Action**: option 1 for the immediate paper (lift viewpoint to style), option 3 honest in related work.

---

## Critical issue #5 — No finite-sample rates anywhere

**Source**: All three batch-3 papers + earlier batch.

**Finding**: Every CRL identifiability theorem is **population-level only**. No paper gives an explicit finite-sample bound on `ε(ẑ_task) ≤ ε(n)` as a function of training set size n.

**Why this matters**: Theorem 1's bound contains `ε(τ)` term. The empirically-conditional A1 lets us treat ε as a measured quantity, but for a clean asymptotic theorem we'd want `ε(n) → 0` at some rate.

**Resolution paths**:
1. **Empirically-conditional only** (current v2 stance). Treat ε as measured, no asymptotic claim.
2. **Add our own finite-sample analysis**. Use Hellinger / TV concentration on the encoder. Significant theoretical work.
3. **Contractive-gradient-flow argument**. Recent ML-theory technique for showing ε → 0 polynomially.

**Action**: option 1 for the immediate paper, option 2 as future work or a separate paper.

---

## Updated Theorem 1 dependency graph (post batch-3)

```
Identifiability ingredient:
  Yao 2024 / Daunhawer 2023  ──── REPLACE WITH ────►  Khemakhem 2020 (iVAE)
  (fails on discrete T)                              (works on discrete u)
                                                      │
                                                      ▼
                                          A1 holds empirically-conditionally
                                          (probe-measured ε(τ); not asymptotic)
                                                      │
                                                      │
Sufficient-statistic ingredient:                      │
  Subramanian 2022 / Lambrechts 2024 ─── EXTEND ────► A2 holds via stronger task-invariance assumption
  (single-POMDP only)                                 (or via new cross-domain AIS theorem)
                                                      │
                                                      ▼
                                          A2: π*(a|s,T) embodiment-invariant
                                                      │
                                                      │
BC ingredient:                                        │
  Foster 2024 LogLossBC ──────────────────────────► A3 (in-domain BC error)
                                                      │
                                                      │
Conditional shift ingredient:                         │
  Combes 2020 GLS ──────────────────────────────► A6 (GLS on ẑ_task)
                                                      │
                                                      ▼
                                              Theorem 1 (Transfer Identifiability)

Lower bound (Step 6):
  Verified for K=2 with c=1/2 ─────────────────► Step 6 done
  K-class extension ───────────────────────────► Lemma 1'' (drafted next)
```

## Next steps

1. **Draft Lemma 1'' (K-class with multi-environment auxiliary)**. Done in this session.
2. **Re-pivot identifiability ingredient to iVAE/Khemakhem 2020**. Update theorem_1_sketch_v2.md → v3.
3. **Address A2 cross-domain gap**: choose between strong assumption (immediate) vs new theorem (longer).
4. **Codex round 3 on Theorem 1 (the FULL theorem, not just Step 6)**. After v3.
5. **Design synthetic experiment**: build code on local 4070 to verify Step 6 and the eventual Theorem 1.
