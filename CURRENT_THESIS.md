# Current Thesis & Method — ICML 2027 (LOCKED: Option C, 2026-04-14)

---

## THE DECISION (2026-04-14)

After 3 rounds of attempting a full transfer-identifiability upper-bound theorem (v3/v4/v5) yielding 20 critical issues that require 5 original lemmas to fix, we pivoted to **Option C: lower-bound + empirical paper**. The full theorem becomes follow-up work (see `refine-logs/theorem_dev/open_lemmas.md`).

**Why**: Codex's explicit strategic read — *"Not fundamentally impossible mathematically, but fundamentally infeasible as a black-box composition of existing theorems in our current timeline."* Three iterations, 20 critical issues, each deeper. The evidence is clear.

---

## The paper thesis (final)

> **We prove a linear-in-L¹ lower bound on cross-embodiment transfer error for any marginal-invariance-based representation learner, strictly stronger than Zhao 2019's quadratic-JS bound on the moderate-shift regime, with universal constant c = 1/2 across all task-count settings K ≥ 2, and verify it empirically at four scales from synthetic constructions to a real Franka arm.**

## Core contributions

1. **Main theorem (Step 6 K=2 + K-class)** — proven, verified through 4+3 Codex xhigh rounds, 27 issues fixed. Strictly stronger than Zhao 2019.
2. **Synthetic verification at 0.5% fidelity** — rare precision for theory papers.
3. **Four-tier empirical scope**: LIBERO → CALVIN → RoboCasa365 → real Franka.
4. **Conditional empirical upper bound** for practitioners (no asymptotic claim).

## What's NOT claimed (honest scoping)

1. **No full iVAE-based transfer theorem** — acknowledged as open problem requiring 5 lemmas.
2. **No unsupervised identifiability** — our methods use task labels during training.
3. **No cross-domain sufficient-statistic theorem** (Subramanian single-POMDP gap remains).
4. **No contradiction of Physical Intelligence's emergence** — scale may still matter; we offer an alternative.

---

## The method (for empirical sections)

### Core algorithmic idea

For each benchmark:
1. **Extract a task-identifiable representation** from multi-environment training data.
   - Input: multi-env tuples $(s, T, E)$ from LIBERO/CALVIN/RoboCasa.
   - Output: encoder $\hat g(s)$ such that linear probe on $\hat g$ recovers $T$ with high accuracy (empirical identifiability).
   - Architecture: SIGReg-regularized encoder (LeWM-inspired anti-collapse) + supervised task-classification auxiliary head during training.
   - At inference: $\hat g(s)$ only (no task label).

2. **Condition BC policy** on $\hat g(s_r)$ alongside $s_r$.
   - Foster 2024 misspec rate applies (with ε = empirical identification gap).

3. **Empirical probe** of $\hat g$:
   - Linear MCC against held-out $T$: measures identifiability.
   - Linear MCC against held-out $E$: measures embodiment invariance (should be low).
   - TV estimate of $p_H(\hat g | T)$ vs $p_R(\hat g | T)$: measures empirical GLS.

4. **Baselines**:
   - Oracle (knows T at inference).
   - Vanilla BC (no task conditioning).
   - DANN / IRM / CDAN (marginal-invariance methods).
   - VPP vanilla (our existing baseline in the codebase).
   - GLS-style supervised (uses T labels fully).

### What the method demonstrates

- When our encoder achieves empirical identifiability (probe MCC high) AND approximate GLS (TV estimate low), transfer error is near-zero (Oracle-level).
- When marginal-invariance baselines enforce invariance strongly (JS divergence of encoded → 0), target error approaches the theoretical floor (K-1)/K.
- This validates the TIGHTNESS of our theoretical lower bound + the POSITIVE identifiability side (conditional on probes passing).

---

## Theorems (locked)

### Main Theorem (Lower Bound)

For $K \ge 2$, $M \ge K$ environments with $\text{rank}(V) = K-1$ diversity, balanced target $\pi_M = (1/K, \ldots, 1/K)$, any measurable $\Phi : \mathcal{S} \to \mathcal{Z}$ satisfying multi-environment marginal invariance and any measurable $h : \mathcal{Z} \to \mathcal{A}$:

$$\varepsilon_T(h \circ \Phi) \ge \frac{K-1}{K} \ge \frac{\Delta}{2}, \quad \forall \Delta \in (0, 2(K-1)/K]$$

**Constant**: universal $c = 1/2$ for all $K \ge 2$.

**Verification**: 4 Codex rounds K=2 (PROOF_PACKAGE.md) + 3 Codex rounds K-class (lemma_1pp_kclass.md). All PASS.

**Strict improvement over Zhao 2019**: Zhao gives quadratic-JS bound → via Pinsker $\Omega(\Delta^4)$. Our linear-L¹ bound $\Omega(\Delta)$ is $\Delta^3$ tighter on the moderate regime.

### Corollary (empirical tightness)

In the canonical synthetic construction, the Oracle-marginal-invariant predictor ($\Phi \equiv 0$, $h \equiv \arg\max_k \pi_T(k)$) achieves the theoretical bound exactly, with empirical-theoretical gap $\le 0.01$ across $K \in \{2, 3, 5, 10\}$. Verified at `experiments/step6_empirical/`.

---

## Empirical roadmap (all 4 phases)

### Phase A: LIBERO (Month 1-2)
- LIBERO-Spatial (K=10), LIBERO-Object, LIBERO-Goal.
- Cross-scene / cross-initial-condition splits.
- Methods: our identified-rep + baselines.
- **First milestone**: show the theoretical floor is approached by marginal-invariance baselines; our method beats them.

### Phase B: CALVIN multi-env (Month 3-4)
- Natural M=4 (envs A,B,C,D), K=34 (shared task vocab).
- **Direct theorem validation**: our K-class setup applies to CALVIN by design.
- Train on 3 envs, test on 1 (4-way cross-validation).

### Phase C: RoboCasa365 scale (Month 5-6)
- 365 tasks, multi-kitchen.
- Scale test for $c = 1/2$ constant.
- Compute on Aalto Triton cluster.

### Phase D: Real Franka (Month 7-8)
- Sim-to-real deployment of best method.
- End-to-end cross-embodiment (human ego-video → Franka).
- Booster humanoid + Spot dog as stretch goals.

### Phase E: Writing + submission (Month 9)
- Draft paper.
- Codex review loops.
- Final figures.
- January 2027 submission.

---

## Key files (post-decision)

- `PAPER_PLAN.md` — detailed paper structure (this session).
- `CURRENT_THESIS.md` — this file; top-level summary.
- `PROOF_PACKAGE.md` — Step 6 K=2 proof (verified).
- `refine-logs/theorem_dev/lemma_1pp_kclass.md` — Step 6 K-class proof (verified).
- `refine-logs/theorem_dev/open_lemmas.md` — 5 deferred lemmas (future work).
- `refine-logs/theorem_dev/{theorem_1_sketch_v3,v4,v5}.md` — archived attempts.
- `experiments/step6_empirical/` — synthetic verification, killer figure.
- `experiments/libero_phase_a/` — LIBERO probe infrastructure.

## Archived (deferred, not deleted)

- `theorem_1_sketch_v2.md` — first full upper-bound attempt.
- `theorem_1_sketch_v3.md` — iVAE pivot v1 (10 critical issues).
- `theorem_1_sketch_v4.md` — iVAE pivot v2 (5 new critical issues).
- `theorem_1_sketch_v5.md` — semi-supervised iVAE pivot (5 new critical issues).
- `v3_codex_issues.md`, `v4_codex_issues.md`, `v5_codex_verdict.md` — audit logs.

These are not deleted — they're valuable record of what we tried, what didn't work, and the justification for the pivot. A thoughtful reviewer might appreciate seeing this if we ever write the full theorem.

---

## Risk register (post-decision)

| Risk | Mitigation |
|---|---|
| Reviewer: "lower bound + empirical isn't enough for ICML" | Cite Zhao 2019 + Combes 2020 as the field's theoretical SOTA; our Step 6 is a genuine tight strengthening. Empirical at 4 tiers with real robot is unusually thorough. |
| Reviewer: "your upper bound is only empirical" | Acknowledge explicitly; flag 5 open lemmas as future work. Frame as "pragmatic method with conditional guarantees." |
| CALVIN multi-env doesn't satisfy shared class-conditionals | Use within-suite proxy; note limitation; Phase A LIBERO gives fallback. |
| Empirical methods achieve lower than (K-1)/K | BUG — verify invariance is enforced. |
| Sim-to-real gap dominates Franka | Use short-horizon single-step; ACT-style image obs; frame carefully. |

---

## Moving forward — the next 30 days

### Week 1-2: LIBERO Phase A setup
- Re-encode LIBERO-Spatial with more demos per task (5 → 50 if feasible).
- Design cross-initial-condition splits.
- Implement identified-rep encoder (SIGReg + task-aux head).
- Implement DANN / IRM baselines for fair comparison.

### Week 3-4: LIBERO Phase A runs
- Launch training on local 4070 (prototyping) or Triton (scale).
- Initial results: probe MCC, cross-split success rate.
- Compare to theoretical floor (K-1)/K = 0.9.

### Week 5+: CALVIN Phase B setup
- Download / prepare CALVIN multi-env data.
- Port encoder + baseline methods.
- Design 4-way cross-env split.

### In parallel (always)
- Paper outline polish.
- Figure style consistency.
- Ablation planning.

---

## Bottom line

We have:
- A **proven theorem** (Step 6 K-class, K=2 both verified).
- **Synthetic empirical validation** at 0.5% fidelity.
- A **clear 8-month roadmap** for empirical phases + writing.
- **Honest scoping** with 5 open lemmas flagged as future work.

This is a clean ICML paper. Oral potential if all 4 empirical tiers land cleanly.
