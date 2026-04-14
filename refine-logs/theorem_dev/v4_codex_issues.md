# Theorem 1 v4 — 5 New CRITICAL Issues (Codex round 2)

**Date**: 2026-04-14
**Codex thread**: `019d8776-56cb-70a1-a73e-8ef9a5c8be61` (same as v3)
**Verdict**: NEEDS_REVISION. v4 solved v3's surface issues but introduced fundamental new ones.

---

## Issue 1 (CRITICAL) — T-mixture breaks iVAE

**Problem**: Our generative model has $Z_{\text{task}} \mid T, E$ where T is LATENT. Therefore:
$$p(Z_{\text{task}} \mid E) = \sum_t p(Z_{\text{task}} \mid T=t, E) \cdot p(T = t \mid E)$$

This is a T-indexed **mixture**, NOT a factorial exponential family. iVAE Theorem 3 requires `p(Z|u)` itself to be factorial exp-family. Our marginalized prior fails this.

**Counterexample**: T ∈ {0,1}, $Z_{\text{task}}|T=t \sim N(\mu_t, \sigma^2)$. Then $p(Z_{\text{task}}|E=e)$ is a 2-component Gaussian mixture. Not factorial.

**Implication**: iVAE cannot be cited directly for our generative model.

## Issue 2 (CRITICAL) — iVAE identifies Z, not Z_task block

Even if Issue 1 were resolved, iVAE with u=E recovers the FULL latent Z (= Z_task + Z_env + ...), not the task block specifically. No mechanism isolates Z_task.

**Counterexample**: Z = (Z_task, Z_env) with Z_env strongly modulated by E, Z_task varying only through p(T|E) shifts. iVAE recovers a basis dominated by Z_env direction. Nothing forces one block = Z_task.

**Fix needed**: additional block-separation argument, not in iVAE.

## Issue 3 (CRITICAL) — Lemma A5 GLS derivation invalid

A1 gives approximate $L^2$ recovery on target distribution $P_{\text{eval}}$. Lemma A5 claims exact GLS across both human and robot domains. This inference is not justified — A1 says nothing about human-domain encoder accuracy.

**Counterexample**: $\hat g(S, E) = \phi(Z_{\text{task}}) + b_E$ with $b_R = 0$ and $b_H = \varepsilon$. A1 can hold on target ($\varepsilon \le \tau$) yet $p_H(\hat g | T) \ne p_R(\hat g | T)$.

**Fix needed**: replace exact GLS with approximate GLS + explicit TV/JS slack per domain.

## Issue 4 (CRITICAL) — Foster misspec fix not actually implemented

v4 claimed to use Foster misspecified-setting bound (for representation-induced approximation error). But A3.1 still states exact realizability, and theorem cites Corollary 2.1 / 3.1 (exact realizability).

**Counterexample**: two tasks with nearly-identical $\hat g$ under allowed $\varepsilon(\tau)$ distortion but requiring different actions → no policy on $(s, \hat g)$ realizes $\pi^*$ exactly.

**Fix needed**: actually switch to Foster's misspec bound + derive approximation term from $\varepsilon(\tau)$.

## Issue 5 (CRITICAL) — BER source/target convention confused

Combes 3.2: $\varepsilon_S + \varepsilon_T \le 2 \text{BER}_S$ (source BER). v4 writes $\text{BER}_R$ (robot). Inconsistent: if BC trains on robot data, source = robot, but then Combes' H↔R GLS leg has no role.

**Fix needed**: pick consistent source/target convention. Either source = H (Combes applies), or source = R (Combes removed from bound).

## Major issues (4)

6. **Lipschitz policy** in continuous $z_{\text{task}}$ claimed but expert is on discrete T only. Bridge missing.
7. **iVAE Theorem 2 needs twice-differentiable** sufficient statistics + second-order cross-derivatives of f. v4 only says "differentiable."
8. **Probability budget** omits iVAE training randomness (only pilot + BC counted).
9. **Notation errors**: L matrix notation malformed; caveat still says KM≥nk+1 when u=E means M≥nk+1.

---

## Fundamental assessment

**These are not "polish" issues. These are structural problems with using iVAE for this setting.**

The core tension:
- iVAE needs $p(Z|u)$ to be factorial exp-family. Works when T is observable.
- Our T is LATENT. Marginalizing gives mixtures. Breaks iVAE.
- Without iVAE's identifiability theorem, A1 becomes a claim not a result.

**Three options going forward**:

### Option A — Keep pushing iVAE (v5, v6, ...)
Each round reveals new fundamental issues. High risk of hitting a true impossibility. Weeks of theorem work with uncertain outcome.

### Option B — Switch identifiability framework
- **Lachapelle mechanism sparsity** — not tested by Gamella 2025, doesn't require T-mixture factorization. Different assumptions.
- **Semi-supervised / discriminative** — at training, T is observed. Encoder g learns discriminative rep via cross-entropy. Identifiability is "up to T-discriminability." Simpler but loses CRL novelty.
- **Sparsity + supervision hybrid** — Lachapelle + task-label supervision.

### Option C — Narrower theorem, honest story
Pivot paper structure to:
- **Primary contribution**: Step 6 lower bound (K=2 + K-class), rock solid, strictly stronger than Zhao 2019.
- **Secondary contribution**: empirical demonstration that identified-representation methods achieve the lower bound on synthetic + LIBERO + CALVIN + real robot.
- **Upper bound**: acknowledge as open problem, give only a conditional empirical version.

This sidesteps Theorem 1 entirely. Paper title: *"A Linear-in-Δ Lower Bound on Cross-Embodiment Transfer via Marginal-Invariant Representations, and Empirical Evidence for Its Tightness."*

---

## Recommendation

Given ICML 2027 timeline (9 months) and the depth of issues in iVAE approach:

**Primary**: Option C (narrower theorem, lower-bound-focused paper). This is the cleanest, most defensible, most likely to be accepted. The lower bound + empirical verification is a complete story.

**Secondary**: Option B with Lachapelle sparsity, if we can derive a clean upper bound. Keep as research direction for the full theorem but not as primary paper.

**Discouraged**: Option A (more iVAE iterations). Empirically, after v3 → v4 we found 10 + 5 = 15 critical issues. No reason to expect v5 won't find another batch.

**Honest question for the author**: is "narrower theorem that ACTUALLY works" better than "full theorem that's 2 steps ahead of what we can prove"?
