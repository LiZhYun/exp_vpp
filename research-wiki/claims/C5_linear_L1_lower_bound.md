---
type: claim
node_id: claim:C5_linear_L1_lower_bound
title: "Linear-in-L¹ lower bound on marginal-invariant cross-embodiment transfer"
status: supported
thesis: icml2027_transfer_identifiability
created_at: 2026-04-14T00:00:00Z
updated_at: 2026-04-14T00:00:00Z
---

# Claim

For a $K$-task, $M \ge K$-environment cross-embodiment problem with balanced target $\pi_M = (1/K, \ldots, 1/K)$ and rank-$(K-1)$ diversity condition on source environments, **any** representation learner $\Phi$ enforcing marginal invariance $p_H(\Phi(S)) = p_R(\Phi(S))$ suffers target regret

$$\varepsilon_T(h \circ \Phi) \ge \frac{K-1}{K} \ge \frac{\Delta}{2}$$

on $\Delta \in (0, 2(K-1)/K]$, where $\Delta = \|p_H(T) - p_R(T)\|_1$ is the L¹ task-label shift. The constant $c = 1/2$ is universal across $K$.

## Status: SUPPORTED

**Proof**: Verified through 4 rounds of Codex GPT-5.4 xhigh adversarial review.
- K=2 version: 16 issues found, all fixed. See `PROOF_PACKAGE.md`.
- K-class generalization: 11 issues found, all fixed. See `refine-logs/theorem_dev/lemma_1pp_kclass.md`.

**Empirical support**: tested by exp:E1_step6_synthetic (oracle marginal-invariant matches $(K-1)/K$ within 0.5% for $K \in \{2, 3, 5, 10\}$).

## Novelty vs prior work

Strictly stronger than Zhao 2019 Theorem 4.3 ($\Omega(d_{JS}^2)$ quadratic-JS bound). On the moderate-shift regime $\Delta \le 1$, our $\Delta/2$ beats Zhao's Pinsker-chained $\Omega(\Delta^4)$ by a factor of $\Delta^3$.

## Evidence

- `PROOF_PACKAGE.md` — K=2 proof, Codex-verified
- `refine-logs/theorem_dev/lemma_1pp_kclass.md` — K-class extension
- `experiments/step6_empirical/results/step6_killer_figure.pdf` — synthetic validation

## Assumptions (explicit)

1. Discrete tasks $T$, observable environments $E$.
2. Balanced target task distribution $\pi_M = (1/K)_{k=1}^K$.
3. rank$(V) = K-1$ diversity condition on source env task-mixtures (matrix of source env-conditional task distributions has full-minus-one column rank).
4. Marginal invariance: $p_H(\Phi(S)) = p_R(\Phi(S))$ (on target).

## Why it matters

The dominant paradigm for cross-embodiment transfer (DANN, IRM, CDAN) enforces only marginal invariance. Our bound proves a provable linear ceiling that architecture/scale alone cannot escape. Practical implication: conditional invariance (GLS, Combes 2020) or identifiability constraints (iVAE, Khemakhem 2020) are *necessary*, not optional.
