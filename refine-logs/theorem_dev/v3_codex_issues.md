# Theorem 1 v3 Codex Round 1 — 10 Issues, NEEDS_REVISION

**Date**: 2026-04-13
**Codex thread**: `019d8776-56cb-70a1-a73e-8ef9a5c8be61`

## Critical issues (4)

### Issue 1 — Label leakage: u = (T, E) contains T at inference

**Problem**: iVAE learns `q_φ(z|x,u)`. If `u = (T, E)` and T is the task we're trying to recover, then the encoder cheats by reading T from input.

**Resolution path**: u should only contain OBSERVABLE-at-inference signals. Options:
- (a) u = E (environment only). But then iVAE recovers ALL of Z (task + env mixed), not task specifically.
- (b) Semi-supervised: T labels at training, not at inference. Need extension theorem.
- (c) Reformulate: T becomes a latent to recover via multi-environment diversity (different environments have different label marginals).

**Preferred**: (c). With u = E alone, the diversity condition is over environments (M values), and T is identified as the component of Z whose conditional distribution varies across E. This matches our K-class lower bound setup.

### Issue 2 — KM ≥ nk+1 is NECESSARY but NOT SUFFICIENT

**Problem**: Khemakhem diversity requires `rank(L) = nk` where `L = [λ(u_j) - λ(u_0)]`. Just having enough distinct u values doesn't guarantee full rank.

**Counterexample**: n=2, k=1, three distinct u values but all λ(u_j) on a line → rank(L) = 1 < 2.

**Fix**: restate A7 as "there exist nk+1 u values with rank(L) = nk", treat KM ≥ nk+1 only as a necessary condition.

### Issue 3 — Step 6 rank(V) diversity ≠ iVAE rank(L) diversity

**Problem**: v3's dependency graph claimed Lemma 1'' rank(V) implies A7 rank(L). FALSE — these are different objects (V is on label marginals, L is on natural parameters).

**Counterexample**: choose environments with rank(V) = K-1 but λ(t,e) = a_t + b_e in 1D subspace → rank(L) = 1.

**Fix**: remove the dependency arrow. A7 stands on its own.

### Issue 4 — BC training on ẑ_task alone can't realize expert π*(a|s,T)

**Problem**: v3 trains BC on (ẑ_task, a_r) only, but the expert depends on both state s and task T.

**Counterexample**: two robot states s_1, s_2 with same T, different optimal actions. Can't realize from task embedding alone.

**Fix**: train BC on (s_r, ẑ_task, a_r). Use Foster's misspecified-policy bound, not the exact-realizable corollary.

## Major issues (6)

### Issue 5 — A1 does not imply A6 under current model

Z = g*(T, E). Even perfect recovery of Z_task may violate GLS because Z_task can depend on E.

**Fix**: add explicit conditional independence `Z_task ⊥ E | T`, or admit A6 is independent assumption.

### Issue 6 — iVAE smoothness / posterior richness not stated

v3 claims Theorem 3 equivalence (monotonic φ) but doesn't list the extra smoothness assumptions.

**Fix**: add them or downgrade A1 to empirical-only.

### Issue 7 — Shared-mixer f assumption missing

iVAE assumes single injective mixing f. In cross-embodiment, ego and robot have different mixers.

**Fix**: add explicit shared-mixer assumption or reformulate with f_H, f_R.

### Issue 8 — Foster deterministic-expert corollary, but expert may be stochastic

Human demonstrations are likely multimodal. The 8R log/n rate is for deterministic experts.

**Fix**: assume deterministic expert or switch to Foster's stochastic-expert variance-dependent bound.

### Issue 9 — Probability mode / L²(P) undefined

A1's probe event and encoder training randomness aren't specified.

**Fix**: specify all randomness, define P, condition theorem on representation event with own probability budget.

### Issue 10 — Caveat list incomplete

Missing: label leakage, shared-mixer, count-vs-rank, Foster determinism, policy-input mismatch.

**Fix**: add missing caveats or resolve via better assumptions.

## Verdict

**NEEDS_REVISION**. Not review-safe for ICML oral in current form.

## Path forward (v4 plan)

**Core pivot**: formulate the theorem properly around `u = E` (environment only, observed at inference), with T as a LATENT to recover via multi-environment diversity.

**Architectural change**: BC takes (s_r, ẑ_task) as input, not just ẑ_task. Use Foster's misspecified-policy rate.

**Add explicit assumptions**:
- Z_task ⊥ E | T (conditional independence for GLS to hold).
- rank(L) = nk (NOT just distinct u values).
- Shared mixing f (or derive per-domain mixer extension).
- Deterministic expert (or stochastic-variant bound).
- Explicit probability budget.

**Timeline**: v4 draft in next session. 9 months runway gives us time.

**Backup plan**: if v4 hits another wall, consider:
- Pure empirical paper (no general theorem) with Step 6 lower bound + extensive benchmarks.
- Narrower theorem: identification of Z_task on synthetic data only, with empirical probe for real data.
