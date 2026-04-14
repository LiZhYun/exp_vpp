---
type: claim
node_id: claim:C6_universal_constant
title: "Universal constant c = 1/2 across all K in linear-L¹ lower bound"
status: supported
thesis: icml2027_transfer_identifiability
created_at: 2026-04-14T00:00:00Z
updated_at: 2026-04-14T00:00:00Z
---

# Claim

The constant $c$ in $\varepsilon_T \ge c \cdot \Delta$ equals $1/2$ independent of task count $K \ge 2$, environment count $M \ge K$, and the rank-$(K-1)$ diversity structure.

## Status: SUPPORTED

**Proof**: The $(K-1)/K$ ceiling combined with $\Delta \le 2(K-1)/K$ (domain bound) gives $\varepsilon_T \ge (K-1)/K \ge \Delta/2$, uniformly. Chain shown in both K=2 and K-class files.

## Why this is non-trivial

Existing bounds (Zhao 2019, Combes 2020) have constants that degrade with K or with the geometry of the distribution shift. A universal $c = 1/2$ means the result is:
1. Distribution-free (no dependence on support/smoothness).
2. Scale-free (no dependence on K).
3. Geometry-free (works for any rank-diversity source set).

## Evidence

- `PROOF_PACKAGE.md` §4 Corollary 1 — K=2 case
- `refine-logs/theorem_dev/lemma_1pp_kclass.md` §5 — K-class case via rank induction
- exp:E1_step6_synthetic matches $c = 1/2$ numerically for $K \in \{2, 3, 5, 10\}$

## Relation to other bounds

- Zhao 2019: $c \to 0$ as $\Delta \to 0$ (quadratic).
- Pinsker-chained variants: $c = c(d_{TV}, d_{KL})$ (depend on metric choice).
- **Ours**: $c = 1/2$ fixed.
