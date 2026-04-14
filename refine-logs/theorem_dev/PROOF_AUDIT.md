# Proof Audit — Step 6 Lower Bound

**Date**: 2026-04-13
**Reviewer model**: GPT-5.4 via Codex MCP, reasoning effort = xhigh
**Codex thread**: `019d85dd-0e3d-7540-a8b8-0b3b0b68ff2c`
**Rounds**: 4
**Final verdict**: **PASS** (acceptance gate met; K=2 review-safe for ICML 2027)

---

## Round-by-round summary

### Round 1 — Initial review (12 issues found)

| # | Issue | Severity | Fix strategy |
|---|---|---|---|
| 1 | Original claim's quantifier scope misread | OVERSTATED+GLOBAL | Restate as existential |
| 2 | Counterexample math wrong (two points don't establish "no universal c") | INVALID+LOCAL | Replace with limit argument |
| 3 | Regret vs classification error confusion in part (c) | INVALID+GLOBAL | Add single-step contextual-bandit reduction |
| 4 | Lemma 1 hypothesis π_S(1)≠π_T(1) not verified at use | INVALID+GLOBAL | Restrict theorem to Δ ∈ (0, 1] |
| 5 | Lemma 2 used discrete sum but Z may be continuous | UNJUSTIFIED+LOCAL | Rewrite with conditional expectation |
| 6 | Foster 2024 high-probability nature suppressed | UNJUSTIFIED+LOCAL | Add "with prob ≥ 1-δ" qualifier |
| 7 | "Identified learner ẑ=T" conflates oracle with empirical A1 | UNCLEAR+GLOBAL | Rename "oracle comparator" |
| 8 | K>2 extension gives no usable lower bound | OVERSTATED+GLOBAL | Demote to open problem; add K=3 counterexample |
| 9 | Construction admits only trivial Φ | UNDERSTATED+LOCAL | Add explicit remark |
| 10 | "Lipschitz" claim has no metric content | UNCLEAR+COSMETIC | Remove |
| 11 | Claim "linear in Δ requires overlapping supports" is FALSE | OVERSTATED+LOCAL | **Major upgrade**: balanced-target gives ε_T ≥ 1/2 ≥ Δ/2 |
| 12 | 1/2 - Δ/4 bound is not strongest | UNDERSTATED+LOCAL | Replace with 1/2 (constant) |

### Round 2 — Re-review (3 new issues from the fixes)

| # | Issue | Severity | Fix strategy |
|---|---|---|---|
| 1 | Part (c) algebra error: 3/8 ≥ Δ/2 fails at Δ=1 | INVALID+GLOBAL | Replace with c_gap = 3/8, distinguish from c_(b) = 1/2 |
| 2 | Lemma 2 still assumes Z standard Borel | UNCLEAR+LOCAL | Rewrite via finite-K partition argument |
| 3 | Oracle policy notation π̂(a|s) but π* depends on T | UNCLEAR+LOCAL | Define context X = (S, T) explicitly |

### Round 3 — Re-review (1 leftover issue)

| # | Issue | Severity | Fix strategy |
|---|---|---|---|
| 1 | Bad inequality "≥ Δ/2" still in proof body of (c) | INVALID+LOCAL | Delete the leftover clause |

### Round 4 — Final verification

**PASS.** Zero open FATAL or CRITICAL issues. K=2 main theorem fully provable as stated.

---

## Acceptance gate (per proof-checker skill)

| Criterion | Status |
|---|---|
| Zero open FATAL or CRITICAL issues | ✅ PASS |
| Every theorem/lemma has explicit hypotheses | ✅ PASS |
| Every lemma/theorem application discharges hypotheses in the ledger | ✅ PASS |
| All big-O / Θ statements declare uniformity scope | ✅ PASS |
| Counterexample pass executed on key lemmas | ✅ PASS (multiple counterexamples found and used to drive corrections) |
| Edge cases handled or excluded | ✅ PASS (Δ=0 excluded, Δ ∈ (1, 2) handled separately, K>2 demoted) |

---

## What is now proven (final)

For the specific 2-task, 2-state, deterministic single-step contextual-bandit construction with balanced target $\pi_T = (1/2, 1/2)$ and source $\pi_S = (1/2 + \Delta/2, 1/2 - \Delta/2)$ where $\Delta \in (0, 1]$:

- **Part (a)**: An oracle comparator with input context $X = (S, T)$, trained via Foster 2024 LogLossBC on $n_R$ iid robot samples, achieves with probability $\ge 1 - \delta_{\text{conf}}$:
  $$J_R(\pi^*) - J_R(\hat\pi^{\text{oracle}}) \le \frac{8 \log(2|\Pi|/\delta_{\text{conf}})}{n_R}.$$

- **Part (b)**: Any marginally-invariant $\Phi : \mathcal{S} \to \mathcal{Z}$ and any predictor $h : \mathcal{Z} \to \mathcal{A}$ satisfy $\varepsilon_T(h \circ \Phi) \ge 1/2$, hence $\varepsilon_T \ge \Delta/2$ for $\Delta \in (0, 1]$ — **linear-in-Δ rate with constant $c_{(b)} = 1/2$**.

- **Part (c)**: For $n_R \ge 64\log(2|\Pi|/\delta_{\text{conf}})$, the gap between marginal-invariant and oracle is at least $3/8$, hence $\ge (3/8) \Delta$ — **linear-in-Δ oracle gap with $c_{\text{gap}} = 3/8$**.

For $\Delta \in (1, 2)$: bound becomes V-shaped, $\varepsilon_T \ge 1 - \Delta/2$, no universal positive linear constant. Limit argument confirms no $c > 0$ works uniformly on $(0, 2)$.

## What is NOT proven (open problems)

1. **K-class extension with provable lower bound**. The single linear constraint from the K-class analog of Lemma 1 is insufficient; reviewer counterexample at K=3 confirms this.
2. **Δ → 2 regime**. The lower bound vanishes; whether a different-norm bound is achievable is open.
3. **Linear rate for Δ > 1 with overlapping supports**. The disjoint-support family fails; whether overlapping constructions recover linear-in-Δ on (1, 2) is open.
4. **Diffusion-policy version of part (a)**. Foster 2024 is log-loss specific; score-matching analog open.

## Notes for the paper draft

- The K=2 theorem is the **first formal linear-in-L^1 lower bound** for marginal-invariance methods on the moderate-shift regime. Closest published result (Zhao 2019 Theorem 4.3) is quadratic-in-JS, hence Ω(Δ^4) via Pinsker, much weaker than our Ω(Δ).
- Part (b) is the headline result: marginal-invariance methods suffer Ω(Δ) target error.
- Part (c) is the comparison-to-oracle framing: useful for connecting Step 6 to the broader Theorem 1 narrative.
- The construction's simplicity (toy 2-state, 2-task) is a feature for a lower-bound: minimal complexity, maximal interpretability.

## Next steps

1. ✅ DONE — Update `theorem_1_sketch_v2.md` to reference the verified Step 6.
2. ✅ DONE — Update `open_questions.md` to mark Q1 resolved.
3. ✅ DONE — K-class extension drafted and verified at `lemma_1pp_kclass.md` (3 Codex rounds, 11 issues fixed).
4. ✅ DONE — Batch 3 deep reads (Subramanian 2022, Shrestha&Fu 2025 [Timilsina was NeurIPS 2024 precursor], Daunhawer 2023). New critical issues at `batch3_critical_findings.md`.
5. NEXT — Address batch 3 critical issues (discrete-T/InfoNCE conflict, Subramanian single-POMDP gap, Daunhawer Dirac-content gap, Timilsina per-domain g, no finite-sample rates).
6. NEXT — Design synthetic experiment for empirical verification (K=2 first, then K-class).

## K-class extension audit (added 2026-04-13)

| Round | Issues | Verdict |
|---|---|---|
| 1 | 5 (1 INVALID+CRITICAL: M≥K not stated; 1 INVALID+MAJOR: wrong K=3 matrix; 1 UNJUSTIFIED+MAJOR: invalid construction for Δ>2/(K-1); 1 UNCLEAR+MAJOR: quantifier drift; 1 OVERSTATED+MED: EgoExo4D overclaim) | NEEDS_REVISION |
| 2 | 6 (1 INVALID+CRITICAL: proof of (b) collapsed to balanced; 1 INVALID+MAJOR: wrong anchor-free formula; 1 UNJUSTIFIED+MAJOR: undefined π_K..π_{M-1}; 1 INVALID+LOCAL: bad (c) algebra; 1 INVALID+LOCAL: wrong rank justification; 1 OVERSTATED+LOCAL: table contradicts caveat) | NEEDS_REVISION |
| 3 | 0 | **PASS** |

Total K-class fixes: 11 distinct issues across 3 rounds.

## Final verified state (K=2 + K-class)

**K=2 case** (Step 6 v2 in PROOF_PACKAGE.md):
- ε_T(marg-inv) ≥ Δ/2 on Δ ∈ (0, 1] with c = 1/2.
- Oracle gap ≥ 3/8 ≥ (3/8)Δ on same regime with c_gap = 3/8.
- Foster 2024 LogLossBC for oracle upper bound (high-prob).

**K-class case** (Lemma 1'' in lemma_1pp_kclass.md):
- Requires M ≥ K environments with diversity rank V = K-1.
- General target: ε_T ≥ 1 - max_k π_M(k).
- Balanced target: ε_T ≥ (K-1)/K, hence ≥ Δ/2 on Δ ∈ (0, 2(K-1)/K].
- Same constant c = 1/2 universally.
- Real EgoExo4D doesn't satisfy "shared class-conditionals across environments"; theorem is for the IDEALIZED setting.
