# ICML 2027 Paper Plan — Lower-Bound-Focused (Option C)

**Decision**: 2026-04-14. After 3 rounds of attempted upper-bound theorems (v3/v4/v5) yielding 20 critical issues and Codex's explicit "strategically infeasible as black-box composition in our timeline" verdict, we pivot to a lower-bound + empirical paper.

**Target**: ICML 2027 (deadline ~January 2027). 9 months runway.

---

## Paper thesis (one sentence)

> We prove a linear-in-L¹ lower bound on cross-embodiment transfer error for any marginal-invariance-based representation learner, strictly stronger than Zhao 2019's quadratic-JS bound on the moderate-shift regime, with universal constant $c = 1/2$ across all task-count settings, and verify it empirically at four scales from synthetic constructions to a real Franka arm.

## Title candidates

1. *"A Linear-in-L¹ Lower Bound on Cross-Embodiment Transfer via Marginal-Invariant Representations"* (clean, precise)
2. *"Why Marginal Invariance Fails: A Tight Lower Bound on Cross-Embodiment Transfer"* (catchy, attacks the dominant approach)
3. *"The Price of Marginal Invariance: A Universal Linear Lower Bound"* (marketing-friendly)

Pick 1 for initial draft; revisit post-results.

---

## Structure (8 sections, ~12 pages incl. appendix)

### §1 Introduction (~1.5 pp)
- The cross-embodiment transfer problem.
- The appeal of marginal-invariance (DANN, IRM, CDAN, ...).
- Zhao 2019's quadratic-JS impossibility, and its weakness via Pinsker (Ω(Δ⁴)).
- Physical Intelligence's "Emergence" as the scale-only counter.
- Our contribution: linear-in-L¹ lower bound, universal $c = 1/2$, 4 tiers of empirical verification.

### §2 Setup + Related Work (~1.5 pp)
- Single-step contextual bandit framing (regret = task classification error).
- Discrete tasks T, observable environments E.
- Multi-environment M ≥ K setup.
- Related work: Zhao 2019, Combes 2020, Foster 2024, Khemakhem 2020, Yao 2024, Physical Intelligence 2025.

### §3 Main theorem (Step 6 K=2 + K-class) (~2 pp)
- **Theorem (Lower Bound)**: For $K \ge 2$, $M \ge K$ environments with $\text{rank}(V) = K-1$ diversity, and balanced target $\pi_M = (1/K, \ldots, 1/K)$:
  $$\varepsilon_T(h \circ \Phi) \ge (K-1)/K \ge \Delta/2 \text{ for } \Delta \in (0, 2(K-1)/K]$$
  with universal constant $c = 1/2$.
- **Corollary (comparison to Zhao 2019)**: our bound is strictly stronger on the moderate-shift regime (Δ ≤ 1) by a factor of Δ³.
- **Lemma 1'' proof**: marginal invariance forces $\Phi(S) \perp T$ under multi-env diversity. 3 Codex xhigh rounds, 11 fixes, verified.
- **Lemma 2'' proof**: entropy argument giving $\varepsilon_T \ge 1 - \max_k \pi_T(k)$.
- Construction with balanced target + canonical shift.

### §4 Synthetic verification (~1 pp + figure)
- Empirical setup: deterministic disjoint class-conditionals, balanced target, K environments.
- Methods: Oracle, GLS, OracleMarginalInvariant, DANN (λ=0.1, 1, 10), IRM (λ=1, 100).
- **Killer figure**: ε_T vs Δ for K ∈ {2, 3, 5, 10}. Empirical OracleMarginalInvariant matches (K-1)/K within 0.5%.
- Table: empirical-theoretical gap per K.

### §5 LIBERO empirical (~1.5 pp) — pipeline validation

**Completed 2026-04-11, results in `experiments/libero_phase_a/results/paper_table_section5.md`.**

- LIBERO-Spatial: $K=10$ tasks, $N=500$ demos, synthetic $M=5$ env assignment.
- Raw-feature baselines: mean-pool 0.638, max 0.142, first/last 0.11–0.22 (chance 0.10).
- Learned encoder ablation (d_task = 32):
  - Vanilla (CE): 0.514 task / 0.186 env
  - CE + env-adv: **0.756 task / 0.152 env** (best)
  - CE + SIGReg: 0.362 task / 0.186 env (SIGReg hurts)
  - CE + env-adv + SIGReg: 0.750 / 0.186 (SIGReg adds no gain)
- Cross-task split (7 train / 3 heldout) — heldout probe $\approx 0.40$ across methods (chance 0.33).
- **§5 framing.** Report LIBERO-Spatial as pipeline validation: env-invariance is achievable; SIGReg should be dropped from the method; core lower-bound verification is deferred to Phase B (CALVIN).

### §5.5 LIBERO-multi-suite (Phase A-5, planned)
- Combine Spatial + Object + Goal → $M = 3$ real scene variation.
- Downloads: 2× ~6 GB. Wan extraction: ~50 min total. Re-run ablation with env_id = suite.
- Purpose: local real-M test before CALVIN cluster run.

### §6 CALVIN multi-environment (~1.5 pp)
- CALVIN 4 environments (A, B, C, D), 34 tasks shared — **natural M=4, K=34 setup**.
- Directly validates Step 6 K-class predictions.
- Train on A, B, C → test on D (cross-env transfer).
- Methods same as §5.
- **Target result**: theoretical curve (K-1)/K = 33/34 ≈ 0.97 matched by marginal-invariance; our method significantly lower.

### §7 RoboCasa365 + Real Franka (~1.5 pp)
- **RoboCasa365**: 365 tasks, multi-kitchen scale test. Does the constant $c = 1/2$ hold at this scale?
- **Real Franka**: deploy best method from sim, measure end-to-end success.
- **Cross-embodiment stretch**: Booster humanoid, Spot dog (optional; appendix).

### §8 Discussion + Open Problems (~1 pp)
- The "conditional empirical upper bound": if probe passes, empirical transfer works. No asymptotic theorem.
- **5 open lemmas** explicitly acknowledged (appendix):
  1. Distillation theorem (g_full → g_marg).
  2. Block separation under semi-supervised iVAE.
  3. Representation-error-to-TV lemma for approximate GLS.
  4. Representation-error-to-Hellinger lemma for Foster misspec.
  5. Clean Combes/Foster composition.
- Each is a potential follow-up paper.
- Limitations: A0-a (task-env independence), A0-c (shared mixer), discrete tasks, offline BC.

---

## What we CAN claim

1. **A linear-in-Δ lower bound**, strictly stronger than Zhao 2019 on $\Delta \in (0, 1]$ and on $(0, 2(K-1)/K]$ more generally.
2. **Universal constant c = 1/2** across all K ≥ 2.
3. **Multi-environment diversity** as the sufficient condition for tight lower bound.
4. **Synthetic verification at 0.5% fidelity** — rare for theory papers.
5. **Four-tier empirical scope** — synthetic + 3 sim benchmarks + real robot — unusually thorough.
6. **Conditional empirical upper bound** for practitioners: if probe passes, transfer works.

## What we DO NOT claim

1. No asymptotic upper-bound theorem that discharges to iVAE/Yao/Daunhawer/Foster automatically.
2. No "emergence" contradiction — scale may still matter; we provide an alternative route to transfer.
3. No unsupervised identifiability — our methods use task labels at training.
4. No cross-domain sufficient-statistic theorem (Subramanian/Lambrechts single-POMDP gap remains).

---

## Timeline

| Month | Focus |
|---|---|
| Apr 2026 | ✅ Theorem K=2 + K-class verified. Synthetic experiment done. Paper plan locked. |
| May 2026 | LIBERO Phase A: Re-extract more demos; train our method + baselines; evaluate cross-scene. |
| Jun 2026 | CALVIN Phase B: multi-env experiment (the paper's centerpiece). |
| Jul 2026 | RoboCasa365 Phase C: scale test. |
| Aug 2026 | Real Franka Phase D: sim-to-real deployment. |
| Sep 2026 | Extra experiments, ablations, cross-embodiment stretch. |
| Oct 2026 | Paper draft v1 (introduction + theorem + synthetic + LIBERO + CALVIN). |
| Nov 2026 | Paper draft v2 (add RoboCasa + Franka). Codex review loops. |
| Dec 2026 | Polish, figures, formatting. Internal review. |
| Jan 2027 | Submit ICML. |

## Risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| CALVIN multi-env doesn't satisfy shared class-conditionals | Medium | Use suite as proxy; note limitation; Phase A LIBERO gives within-scene fallback |
| Real Franka sim-to-real gap dominates | Medium | Short-horizon single-step tasks; ACT-style image obs |
| Reviewer pushback on "lower bound + empirical" being insufficient | Medium | Cite Zhao 2019 + Combes 2020 as the field's theoretical state of the art; our Step 6 is a genuine strengthening |
| Empirical methods achieve lower error than (K-1)/K | Low | That would be a BUG — verify marginal invariance is actually enforced; measure JS divergence |
| RoboCasa365 too slow on local + Triton | Medium | Use subset (50 tasks from 365); scale if time |

---

## Next immediate steps

1. Update `CURRENT_THESIS.md` to reflect the locked Option C structure.
2. LIBERO Phase A — fix demo loading (get 50 demos/task instead of 5). Or use an alternative encoder (DINOv2) that's cheaper to compute over more demos.
3. Design the cross-scene / cross-initial-condition splitting for LIBERO.
4. Implement the method-comparison framework (our method vs DANN vs oracle vs vanilla VPP).
5. Launch first LIBERO training runs.

All 5 open lemmas are documented in `open_lemmas.md` as future work.
