# Open Questions — Things We Don't Yet Know

**Purpose**: track everything we don't understand yet. Each question gets resolved in a subsequent session.

---

## Q1. Is Theorem 1's Step 6 (constructive lower bound) genuinely novel?

**Status**: ✅ **RESOLVED** (2026-04-13).

**Verification process**:
- Step 6 novelty check: `step6_novelty_check.md` — closest existing result is Zhao 2019 Theorem 4.3 (quadratic-in-JS), implying Ω(Δ^4) via Pinsker — strictly weaker than our Ω(Δ).
- Proof verification: 4 rounds of Codex (xhigh) review on `PROOF_PACKAGE.md`. Verdict: PASS.
- Audit log: `PROOF_AUDIT.md`.

**What's proven (K=2 only)**:
- Marginal-invariant methods suffer ε_T ≥ Δ/2 on Δ ∈ (0, 1] with constant c = 1/2.
- Oracle gap is ≥ 3/8 ≥ (3/8)Δ on the same regime.
- Linear-in-Δ rate confirmed; Zhao 2019's quadratic-in-JS is strictly weaker on this regime.

**What remains open**:
- K > 2 extension (Codex confirmed K-class is insufficient with our Lemma 1' approach; needs additional auxiliary structure).
- Δ ∈ (1, 2) regime gives only V-shaped bound, not linear.
- Diffusion-policy analog of part (a) — Foster 2024 is log-loss specific.

---

## Q2. Can Foster 2024 LogLossBC be extended to score-matching / diffusion policies?

**Context**: Our theorem uses Foster 2024 for the single-domain BC term, but Foster 2024 specifically requires log-loss training. Diffusion policies (which we want to use for empirical validation on Franka) optimize a score-matching loss that's closer to MSE. The composition breaks if we can't bridge.

**To check**:
- Is there a recent paper proving Foster-style linear rate for score-matching BC?
- Does any diffusion policy theory paper give a rate comparable to Foster?
- Can we adapt the Hellinger trajectory distance argument to score-matching?

**Fallback**: use log-loss BC as the policy class (not diffusion) for the theoretical section, and add "diffusion empirical extension" as a separate block.

---

## Q3. Does Timilsina et al. ICLR 2025 provide finite-sample rates for multi-view CRL?

**Context**: Yao 2024 and Yao 2025 are population-level only. We need finite-sample rates for empirical validation.

**To check**:
- Timilsina, Shrestha, Fu ICLR 2025 "Content-Style Learning from Unaligned Domains"
- Any other 2024-2025 CRL paper with sample complexity results

---

## Q4. Does Gamella, Bing, Runge 2025 "Sanity Checking CRL" kill our theorem?

**Context**: This paper empirically showed that every CRL method fails on real data even when assumptions hold. If true, our theorem might prove things that can't be verified empirically.

**To check**:
- Deep read of Gamella 2025.
- Understand exactly what methods they tested and what failed.
- Does our proposed method fail or succeed on their benchmark?

---

## Q5. Is the "task invariance of expert policy" assumption (A2) defensible?

**Context**: We assume `π*(a | s, T) = π*(a | s, T, e)` — the expert's action depends on state and task but not embodiment directly. Is this true for interesting tasks? Or does "style" (embodiment-specific) affect action choice?

**To check**:
- For simple tasks (pick-and-place): probably yes.
- For complex tasks (hammering a nail): maybe no — human swing style differs from robot.
- Recent papers on task-vs-style decomposition might clarify.

**Action**: identify a clean task set where A2 is defensible.

---

## Q6. How does our theorem relate to recent "emergence" papers?

**Context**: Physical Intelligence's "Emergence of Human-to-Robot Transfer" (Dec 2025) is the biggest bear case. We argue that emergence is implicit identifiability; can we connect this formally?

**To check**:
- Re-read PI paper's Appendix / mechanism section
- Does PI's experimental setup satisfy our A1-A6?
- What's the cleanest way to phrase "PI's emergence = our theorem, unwittingly"?

---

## Q7. What auxiliary variable structure does EgoExo4D actually provide?

**Context**: We've been assuming (u_task, u_actor, u_scene, u_view) as auxiliary variables. Do these exist in EgoExo4D?

**To check**:
- Review EgoExo4D paper / documentation
- Check our access to:
  - Task labels (from expert commentary?) — how many distinct tasks?
  - Actor/participant IDs — 740 participants?
  - Scene/environment IDs — 123 scenes?
  - View type (ego vs exo) — yes, paired
- Compute whether Khemakhem 2020's diversity condition (`nk+1` distinct u-values with invertible Jacobian) is plausibly satisfied.

---

## Q8. Can we reproduce or use V-JEPA 2 / DINOv2 features as the frozen backbone?

**Context**: Our architecture uses frozen video features + trainable encoder heads. Need to verify which pretrained backbone is best.

**To check**:
- V-JEPA 2 public checkpoints
- DINOv2 variants (v2 / v2-Meta / v2-CVPR24)
- DINO-WM's pretrained patches
- Computational cost per hour of ego video

---

## Q9. Is the "logarithmic loss vs continuous action" mismatch real for Franka?

**Context**: Foster 2024's log-loss is natural for discrete actions. Franka actions are continuous (end-effector delta poses). How to handle?

**To check**:
- Foster 2024 mentions "stochastic experts" (Corollary 3.1) with variance-dependent rates — does this apply to continuous actions?
- Can we discretize the action space a la FAST tokenizer for the theoretical section?

---

## Q10. What's the minimum set of experimental validations that would convince ICML reviewers?

**Context**: A pure theorem paper in robotics is hard to publish at ICML. We need the right experiments.

**To check/decide**:
- Synthetic MCC phase transition (theorem probe) — yes, definitely
- EgoExo4D linear probe on tasks — yes, definitely
- Franka downstream transfer — yes, definitely
- Cross-embodiment Booster/Spot — stretch, but high value
- Real-world quantitative measurement of A1-A6 — required for rigor
- Comparison with PI-emergence-reproduction — high value if feasible on Triton

---

## Q11. What's the right title and framing for maximum ICML impact?

**Context**: The pitch affects reviewer reception more than the theorem itself.

**Candidates**:
- "Transfer Identifiability: From Human Video to Robot Action"
- "When Emergence Meets Identifiability: A Theorem for Cross-Embodiment Transfer"
- "Beyond Scale: Identifiable Task Representations for Robot Learning"
- "Identifiability Is Necessary for Cross-Embodiment Transfer" (if the lower bound is strong)
- "The PCA Limit and Its Escape: Identifiable Latent Actions for Robot Policy Learning"

**Action**: defer until theorems are stable.

---

## Q12. Should we run Codex round 3 before or after drafting a full proof?

**Context**: Codex review is most useful when there's concrete content to attack. Too early = shallow feedback. Too late = wasted work.

**Decision**: run Codex after (a) Theorem 1 formal statement, (b) Step 6 proof sketch, (c) identified the key risks. This is already done in the current draft. Ready for Codex round 3 in the next session.

---

## Resolution tracking

| Q | Status | Resolution |
|---|--------|------------|
| Q1 | ✅ **RESOLVED 2026-04-13** | K=2 lower bound proven and Codex-verified (4 rounds). K>2 remains open. |
| Q2 | Open | Target next session |
| Q3 | Open | Target next session |
| Q4 | Resolved (Batch 2) | Gamella 2025 deep-read; A1 restructured as empirically-conditional |
| Q5 | Open | Need to choose task set |
| Q6 | Open | PI paper re-read |
| Q7 | Open | EgoExo4D documentation dive |
| Q8 | Open | Defer to engineering phase |
| Q9 | Open | Target next session |
| Q10 | Open | Will solidify after Codex round 3 of Theorem 1 (different from Step 6 round 3) |
| Q11 | Deferred | Decide after theorems stable |
| Q12 | Resolved | Codex round 3 done for Step 6 |
