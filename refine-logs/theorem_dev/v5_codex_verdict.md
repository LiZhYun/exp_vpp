# Theorem 1 v5 — Codex Round 3 Verdict: Strategic Pivot Recommended

**Date**: 2026-04-14
**Codex verdict**: `NEEDS_REVISION` with 5 NEW critical issues (after fixing v4's 5, which fixed v3's 10).
**Pattern**: v3 (10 issues) → v4 (5 new) → v5 (5 new). Each iteration reveals deeper fundamental problems.
**Codex's own strategic read**: *"Not fundamentally impossible mathematically, but fundamentally infeasible as a black-box composition of existing theorems in our current timeline."*

---

## The v5 CRITICAL issues (unpatchable via black-box composition)

1. **Label-conditioned teacher → marginal student** (distillation): `g_full(s, T, E) → g_marg(s)` is a NEW distillation theorem, not covered by iVAE. Need original lemma.

2. **Block separation** (Z_task vs Z_env): Khemakhem gives permutation identifiability of components, NOT block separation. Daunhawer/Yao are InfoNCE multi-view, different assumptions. Need original block-separation lemma.

3. **Lemma A5' invalid** (approximate GLS): small L² error in latent coords does NOT control TV of induced conditional laws. Classical counterexample: X=0 a.s. vs Y=δ a.s., |X-Y|=δ small but TV=1. Need original metric-to-TV lemma under strong density assumptions.

4. **Foster misspec plug-in undefended**: Foster gives ε_apx in trajectory-Hellinger; v5 identifies it with L_π(ε_id + ε_dist) without deriving trajectory-level control. Need original rep-error-to-Hellinger lemma.

5. **Combes/Foster composition inconsistent**: Combes wants source-side BER; BC trained on robot; final theorem drops BER_H entirely. Need consistent source/target assignment or different composition.

**Each is a research-level problem. Together: 5 original lemmas needed to make the upper bound work.**

## Codex's explicit recommendation (paraphrased verbatim)

> "If you want an upper-bound theorem soon, the realistic move is to weaken it hard:
>   - assume the marginal encoder ĝ(s) directly satisfies approximate GLS and a misspecification constant,
>   - treat iVAE only as an algorithmic motivator,
>   - stop claiming those bridges are discharged by Khemakhem/Daunhawer/Yao/Foster.
>
> If you want a strong, review-safe theory contribution on this schedule, the lower-bound-focused paper is the strategically better option."

---

## What I recommend — Option C (finally)

Given 3 rounds of serious effort and 20 total critical issues across v3/v4/v5, with each round revealing deeper problems, the evidence is overwhelming:

**The full transfer-identifiability upper-bound theorem is NOT achievable as a composition of existing results within our 9-month timeline.**

It would require 5 original lemmas, each a research-paper-worthy result in its own right. Doing all 5 + experiments + writing in 9 months is not realistic.

### Recommended paper structure (revised from CURRENT_THESIS.md)

**Title candidate**: *"A Linear-in-L¹ Lower Bound on Cross-Embodiment Transfer via Marginal-Invariant Representations: Theory and Empirical Verification"*

**Structure**:

1. **Introduction**: the cross-embodiment transfer problem; marginal-invariance-based methods; Zhao 2019's quadratic-JS lower bound; our contribution.

2. **Lower bound (Step 6 K-class + K=2)**: rock solid, verified. Main theoretical contribution.
   - Theorem: for marginal-invariant methods, ε_T ≥ Δ/2 on Δ ∈ (0, 2(K-1)/K] with universal c = 1/2.
   - Corollary: strictly stronger than Zhao 2019's quadratic-JS bound on the moderate-shift regime.
   - Construction: M ≥ K environments with rank(V) = K-1 diversity.
   - Proof via Lemma 1'' (marginal invariance → Φ(S) ⊥ T) + Lemma 2'' (entropy argument).

3. **Upper bound (weaker, honest)**: a **conditional empirical** bound: *if* a learned encoder ĝ empirically satisfies approximate identifiability (probe MCC ≥ τ) and approximate GLS (estimated from held-out data), THEN transfer error is bounded by empirical-estimable quantities. NO claim that specific methods (iVAE, Yao 2024, etc.) automatically achieve ĝ with this property — that's acknowledged as an open algorithmic problem.

4. **Empirical verification**:
   - Synthetic (DONE, 0.5% match to theory).
   - LIBERO-Spatial cross-scene transfer.
   - CALVIN natural M=4 multi-environment.
   - RoboCasa365 scale test.
   - Real Franka + Booster/Spot cross-embodiment.

5. **Methods evaluated**: naive marginal-invariant (DANN, IRM), constrastive multi-view (SimCLR-style), supervised task-aware encoder, oracle, plus our proposed hybrid iVAE-inspired encoder.

6. **Analysis**: scaling studies showing the linear-in-Δ rate holds empirically; phase-diagram of which methods achieve the theoretical floor; open problem: bridging the empirical probe to an asymptotic identifiability theorem.

**Novelty**:
- Lower bound strictly stronger than Zhao 2019 (main theorem).
- K-class extension with universal c = 1/2 (new).
- Empirical verification at unprecedented scale (synthetic + 3 sim benchmarks + real robot).
- Clear framing of "identifiability as an empirical property, not asymptotic guarantee."

**What's DEFERRED to future work** (honestly):
- Bridging empirical identifiability to asymptotic iVAE-style theorem.
- The 5 open lemmas (distillation, block separation, rep-error-to-TV, rep-error-to-Hellinger, Combes/Foster composition).

### Why this is a stronger paper than pushing v6, v7, ...

1. **Clean theorem**: Step 6 is simple, tight, proven. No ambiguity.
2. **Undisputed novelty**: strictly stronger than Zhao 2019. Easy to cite.
3. **Rich empirical story**: 4 benchmark tiers (synthetic → LIBERO → CALVIN → RoboCasa365 → Franka) matching the theory.
4. **Honest open problems**: signals scientific maturity, invites follow-up work.
5. **Review-safe**: no overclaiming. Reviewers who find our "open problems" list will find our acknowledgment there.
6. **Completable**: fits in 9 months. No dependence on 5 original lemmas.

### What I'll do differently

No more v6. If future upper-bound lemmas prove tractable in parallel (e.g., a clean block-separation theorem), they become an EXTENSION in an appendix or a follow-up paper. Main paper is the lower bound + empirical.

---

## Recommended decision

**Accept Option C now.** Focus all remaining effort on:
1. LIBERO Phase A empirical (cross-scene transfer).
2. CALVIN multi-env (natural Theorem K-class validation).
3. RoboCasa365 scale.
4. Real Franka deployment.
5. Polished paper writing.

The theorem machinery we've already built (Step 6 K=2 + K-class) is rock solid. We should invest our remaining time in making the empirical story undeniable.
