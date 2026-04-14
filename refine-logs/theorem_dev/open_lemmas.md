# Open Lemmas — Future Work / Follow-up Papers

**Context**: during attempts to prove Theorem 1 (transfer identifiability upper bound) for ICML 2027, Codex identified that 5 original lemmas are required. Each is a research-paper-worthy result. They are documented here for later pursuit.

**Current paper**: pivoted to lower-bound + empirical story (see `PAPER_PLAN.md`). These lemmas are DEFERRED, not abandoned.

---

## Lemma 1 (future) — Label-conditioned teacher to marginal student

**Setting**: iVAE is trained with u = (T, E) as auxiliary, yielding `g_full(s, T, E)` that recovers the latent Z with iVAE identifiability guarantees. We want a MARGINAL encoder `g_marg(s)` (taking only s at inference time) that matches g_full up to controlled error.

**Question**: Under what conditions on the distillation objective + function class does `g_marg` achieve bounded L² distance from E[g_full | S=s]?

**Why hard**: Best L² student is E[g_full | S=s]. If g_full depends non-trivially on T and E, there's irreducible teacher-student gap. Need either (a) g_full nearly σ(S)-measurable, or (b) strong smoothness + capacity assumptions.

**Candidate approaches**:
- Stochastic teacher augmentation.
- Variational distillation.
- Consistency regularization with multiple auxiliary samplings.

**Value for our project**: bridges iVAE training regime to deployment regime.

---

## Lemma 2 (future) — Block separation under semi-supervised iVAE

**Setting**: iVAE with u = (T, E) identifies Z up to permutation + monotonic (Khemakhem Theorem 3). But we want to separately identify Z_task vs Z_env blocks.

**Question**: Under A0-b (block-separable mixing Jacobian) + A1.1 (Z_task exp-family in T only, Z_env exp-family in E only) + A1.2 (diversity in both T and E), does Khemakhem's component permutation refine to block-preserving permutation?

**Why hard**: Khemakhem's proof doesn't use the bipartite structure of (T, E). Need a new argument using the disjoint support of natural parameters.

**Candidate approaches**:
- Exploit that λ_task depends only on T, λ_env only on E.
- Show recovered components inherit the disjoint-support pattern.
- Apply a graph-theoretic argument on the parameter dependence graph.

**Related**: Daunhawer 2023 / Yao 2024 content-style identifiability — related but different assumptions (InfoNCE contrastive, not iVAE).

---

## Lemma 3 (future) — Representation-error to TV bound

**Setting**: ĝ recovers φ(Z_task) with per-domain L² error ε_H, ε_R. Want TV slack bound for approximate GLS: $\text{TV}(p_H(\hat g | T), p_R(\hat g | T)) \le \kappa (\varepsilon_H + \varepsilon_R)$.

**Why hard**: L² error doesn't control TV in general. Counterexample: X = 0 a.s., Y = δ a.s., |X - Y| = δ small but TV = 1.

**Candidate approach**: require smooth bounded densities + Lipschitz bijection, apply change-of-variables to bound Wasserstein, then Pinsker-style to TV. Explicit constants depend on density lower bound + bijection Lipschitz.

**Related**: Villani's optimal transport duality; density-perturbation theorems.

---

## Lemma 4 (future) — Representation-error to Foster misspec term

**Setting**: ĝ approximates identified representation with L² error ε. Foster 2024 misspec bound wants an approximation error α_mis in trajectory-Hellinger.

**Question**: How does L² representation error convert to trajectory-level Hellinger?

**Why hard**: ε is a single-step representation error. Foster's α_mis is the total trajectory log-loss approximation. Conversion requires policy Lipschitzness + horizon-level aggregation.

**Candidate approach**: under A3.2 (Lipschitz policy in z_task), bound policy's log-loss gap per step by L_π · ε. Integrate over horizon with Foster's reward range to get trajectory-Hellinger bound.

---

## Lemma 5 (future) — Clean Combes/Foster composition

**Setting**: Combes 2020 gives $\varepsilon_S + \varepsilon_T \le 2\text{BER}_S$ under GLS. Foster 2024 gives single-domain BC rate. We want a single bound:
$$J_R(\pi^*) - J_R(\hat\pi_R) \le (\text{Combes term}) + (\text{Foster term}) + (\text{coverage term})$$

**Question**: what's the right source/target convention + interaction between Combes and Foster for cross-embodiment BC?

**Why hard**: Combes is a binary-classification joint-error bound; Foster is a sequential-BC regret bound. Composition isn't standard.

**Candidate approach**: treat the representation error as a form of label shift (via A0-a), use Combes to bound cross-domain transfer of classifier error, use Foster for within-robot BC, add terms.

---

## Why these are interesting as individual papers

Each lemma addresses a fundamental gap at the intersection of two fields:
- L1: distillation + identifiability (NeurIPS-level).
- L2: semi-supervised iVAE + block identifiability (ICML-level).
- L3: representation learning + domain adaptation (ICLR-level).
- L4: BC theory + representation theory (COLT/ICML).
- L5: domain adaptation + imitation learning (ICML/NeurIPS).

Solving any one of them rigorously is a contribution. Solving all 5 would yield the full transfer-identifiability theorem.

## Timeline (if pursued)

- L1 (distillation): 3-6 months (requires info-theoretic bounds).
- L2 (block separation): 6-12 months (hardest; may need novel proof techniques).
- L3 (rep-to-TV): 3-6 months (classical analysis).
- L4 (rep-to-Hellinger): 3-6 months.
- L5 (composition): 2-3 months once L3+L4 done.

Total: 18-24 months if done rigorously. Not feasible in our 9-month window.

## Alternative route (later)

After our ICML 2027 lower-bound paper lands, the community will likely pick up at least some of these lemmas. We can revisit the full upper-bound theorem in a follow-up with better theoretical tools available.
