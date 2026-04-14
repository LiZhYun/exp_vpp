# Theorem 1 (Transfer Identifiability) — Draft v2

**Status**: Revised after deep read of 12 papers (6 in Batch 1, 6 in Batch 2). Incorporates critical corrections from Zhao 2019 (Step 6 novelty), Gamella 2025 (empirical threat to CRL), Lachapelle sparsity (alternative identifiability route), and Hyvarinen 2019 (variability condition).
**Supersedes**: `theorem_1_sketch.md` (v1 had errors on Foster 2024 and Step 6's novelty claim).

---

## Critical updates from deep read

### Update 1: Step 6 is "strictly sharper than Zhao 2019", not "first lower bound"
- **v1 claim**: Step 6 is the first lower bound showing marginal-invariance is strictly worse than identification.
- **Reality**: Zhao 2019 Theorem 4.3 already proves `ε_S + ε_T ≥ ½(d_JS(D_S^Y, D_T^Y) - d_JS(D_S^Z, D_T^Z))²`. This is a QUADRATIC-in-JS lower bound.
- **What's still novel**: Our claimed `Ω(Δ)` rate is LINEAR in L1 label shift, which is strictly stronger than Zhao's `Ω(d_JS²)`. Via Pinsker, Zhao's bound converts to `Ω(Δ^4)` — much weaker than our linear rate. But we must prove the linear rate via a direct Le Cam-style argument WITHOUT Pinsker, or we lose the novelty.
- **Action**: retain Step 6 but re-label as "strictly sharper L1-linear lower bound", cite Zhao 2019 as the quadratic-JS precedent, and flag the constant `c(k)` as the critical thing to verify doesn't vanish as `k → ∞`.

**STATUS UPDATE 2026-04-13**: Step 6 now proven and Codex-verified for K=2. Construction: balanced target π_T = (1/2, 1/2), source shifted by Δ. Result: ε_T ≥ Δ/2 on Δ ∈ (0, 1] with c = 1/2. K > 2 extension remains open. See `PROOF_PACKAGE.md` and `PROOF_AUDIT.md`. The proof took 4 Codex rounds and surfaced 16 issues, all fixed.

### Update 2: Gamella 2025 threatens assumption A1
- **v1 claim**: A1 (identifiability of T from human data) is provided by Yao 2024 / Yao 2025 / iVAE.
- **Reality**: Gamella, Bing, Runge 2025 empirically showed that Multi-view CRL (Yao 2024c), Contrastive CRL, and CITRIS ALL fail catastrophically on a real-world optical chamber even with ground-truth content selection. MCC 0.29 on real data vs 0.89 on synthetic. A supervised MLP gets R² = 0.976 on the same data — the information IS there.
- **What this means**: We cannot claim "A1 holds by citing Yao 2024". We must either:
  - (a) restructure A1 as **empirically conditional** — "conditional on a probe-measured MCC ≥ τ, Theorem 1 gives transfer bound X"
  - (b) use a DIFFERENT identifiability route Gamella didn't test — e.g. Lachapelle mechanism sparsity
  - (c) prove a new identifiability theorem robust to Gamella's failure modes
- **Recommendation**: adopt (a) as the main route + (b) as a backup. Our theorem then says: "**if** empirical probing shows identifiable behavior, transfer bound holds", not "identifiability is guaranteed by theory". This is the **empirically-conditional identifiability** move.
- **This actually makes the paper stronger** because it's honest about what theory can and can't guarantee on real data.

### Update 3: Lachapelle sparsity as the backup identifiability route
- Lachapelle et al. CLeaR 2022 + follow-ups: sparsity of the mechanism (e.g., few latents cause each observation) replaces Hyvarinen-style auxiliary variables. Identifiable up to permutation + coordinate reparameterization.
- **Why this matters**: Lachapelle was NOT tested by Gamella. If real ego-video has sparse mechanisms (a task affects a small set of objects, not the whole scene), this identifiability might hold where Yao 2024 fails.
- **Caveat**: sparsity identifiability has open technical problems (sufficient variability under single policy, uniqueness of sparsest decomposition). Our theorem must navigate these.

### Update 4: Foster 2024 is log-loss, not smoothness (carried over from v1)
- Already corrected in v1. Committed: log-loss BC for theory section, diffusion policy for empirical extension.

### Update 5: Combes 2020 GLS requires discrete task classes (carried over from v1)
- Already flagged. Committed: discrete task set for theorem, continuous extension as future work.

---

## Formal setup (v2, rigorous version)

### Probability spaces and random variables

Let `(Ω, F, P)` be the underlying probability space. Define random variables:
- `T : Ω → T` — task latent, taking values in a measurable space `(T, B(T))`. In v1 we had `T` continuous; in v2 we commit to **`T` discrete with `|T| = K` task classes** (LIBERO-style or EgoExo4D task vocabulary) to make Combes 2020 GLS applicable.
- `Z_style : Ω → Z_style` — style latent, embodiment-specific execution details. Continuous.
- `Z_scene : Ω → Z_scene` — scene content, may or may not be shared across embodiments.
- `E : Ω → {H, R}` — embodiment indicator.
- `S : Ω → S_E` — observation (ego-video frame for E=H, robot RGB+proprio for E=R).
- `A : Ω → A_E` — action (human hand-keypoint latent for E=H, robot end-effector delta for E=R).

### Generative model

```
T ~ p_T                               # task prior, shared across embodiments
Z_style ~ p_style(· | E)              # style conditional on embodiment
Z_scene ~ p_scene(· | E)              # scene conditional on embodiment
S = f_E(T, Z_style, Z_scene) + η      # observation mixing, injective given η=0
A ~ π*(· | S, T)                      # expert policy: task invariance is A2
```

### Assumptions (v2, rigorous)

**A1 — Empirically conditional identifiability**. There exists a trained encoder `g : S → T̂` and a measurable probe `P(g) ∈ [0, 1]` (e.g., MCC against a held-out ground-truth task label) such that conditional on `P(g) ≥ τ` for some τ ∈ (0, 1]:
- `||g(S) - φ(T)||_{L^2(P)} ≤ ε(τ)` for some monotonically decreasing function `ε : [0, 1] → R⁺` and some monotonic transformation `φ`.

*(v2 change: A1 is empirically conditional. We don't claim identifiability ex ante. We claim that if a probe shows identifiability empirically, then the bound holds. This dodges Gamella 2025.)*

**A2 — Task invariance of the expert**. `π*(· | s, t, e) = π*(· | s, t)` for all `e ∈ {H, R}`.

*(Strong but defensible for goal-defined tasks. Cite Huang 2022's Action-Sufficient Representation framework: if T is action-sufficient, A2 is automatic. Cite Lambrechts 2024's sufficient-statistic theorem for the recurrent / POMDP extension.)*

**A3 — Log-loss BC realizability (Foster 2024)**. The robot policy class `Π` is such that `π*(· | s, t) ∈ Π` for all `(s, t)`. The learner minimizes expected log-loss on iid robot data `D_R = {(s_r^i, t^i, a_r^i)}_{i=1}^{n_R}`.

**A4 — Bounded cumulative reward (Foster 2024)**. `Σ_{h=1}^H r_h ∈ [0, R]` almost surely, with `R` known.

**A5 — Coverage of target distribution**. Training distribution `p_train(s_r, T | E=R)` covers test distribution `p_test(s_r, T | E=R)` in the `L^∞` sense: `sup_{s,t} p_test(s,t) / p_train(s,t) ≤ C_cov < ∞`.

**A6 — Generalized Label Shift on `ẑ_task` (Combes 2020)**. For all tasks `t ∈ T`: `p_H(g(S) | T = t) = p_R(g(S) | T = t)`.

*(This is the GLS condition applied to our identified representation. It holds under A1 if the identification is truly up to an embodiment-invariant bijection. Verifiable empirically.)*

### Theorem 1 (v2, rigorous informal statement)

Under (A1 with probe value `P(g) ≥ τ`, A2, A3, A4, A5, A6), the target robot regret of the log-loss BC estimate `π̂_R` satisfies:

$$
J_R(\pi^*) - J_R(\hat\pi_R) \;\le\; \underbrace{\frac{8R \log(2|\Pi|/\delta)}{n_R}}_{\text{Foster 2024 LogLossBC}} \;+\; \underbrace{C_1 \cdot L_\pi \cdot \varepsilon(\tau)}_{\text{identifiability distortion}} \;+\; \underbrace{C_2 \cdot \text{BER}_{\mathcal{D}_R}(\hat\pi_R)}_{\text{Combes GLS}} \;+\; \underbrace{C_3 \cdot C_\text{cov}}_{\text{coverage gap}}
$$

with probability at least `1 - δ` over the draw of `D_R`. The bound:
- Depends on the probe value `τ` (not on any Yao 2024 asymptotic guarantee).
- Contains NO raw `(p_H, p_R)` domain gap term.
- Linear in `log|Π|` (not `|Π|`), horizon-independent when `R = O(1)` (sparse rewards), linear in `H` otherwise.
- `L_π` is the Lipschitz constant of `π*(· | s, ·)` in its task argument.
- `C_1, C_2, C_3` are explicit domain-independent constants given in the proof.

### Theorem 1 companion — Step 6 (lower bound, v2)

**v2 statement** (re-labeled, re-positioned):

> There exists a 2-embodiment / K-task instance with bounded observation space and Lipschitz true policy such that:
> (a) An **identified-representation** learner (with `ẑ_task = T` exactly) achieves target regret `Õ(R log|Π|/n_R)` via Foster 2024 log-loss BC.
> (b) Any **marginally-invariant** learner `Φ` with `p_H(Φ(S)) = p_R(Φ(S))` but without the GLS condition suffers target regret at least `c(K) · Δ` where `Δ = ||p_H(T) - p_R(T)||_1` and `c(K) > 0` is independent of the sample size.

**Novelty caveats** (from the novelty check):
- Zhao 2019 Theorem 4.3 proves `ε_S + ε_T ≥ ½(d_JS^Y - d_JS^Z)²` — quadratic in JS, not linear in L1.
- Via Pinsker, Zhao 2019 implies `Ω(Δ^4)` at best — our linear rate is a `Δ^3` improvement IF we can prove it.
- To prove the linear rate, we must use a **direct Le Cam argument on binary / K-class task discrimination**, NOT Pinsker on JS.
- The proof strategy: construct a 2-sample Le Cam reduction where the source is `D_S = (1-α) p_1 + α p_2` and target is `D_T = α p_1 + (1-α) p_2`. The marginal-invariance learner cannot distinguish which task a given observation belongs to, so it commits `(1-2α) · Δ/2` error on at least one task, summing to `Ω(Δ)`.
- The constant `c(K)` must NOT vanish as `K → ∞` — this is the critical risk flagged by the novelty check. For 2 classes we expect `c(2) = 1/2`; for K classes we need to show `c(K) ≥ 1/(some bounded function)`.

**What Step 6 contributes** (revised):
- A linear-in-L1 lower bound where Zhao gave only quadratic-in-JS.
- Paired with an explicit identified-representation upper bound (Foster 2024), demonstrating strict superiority.
- Positioned in the cross-embodiment BC setting that Zhao 2019 does not cover.
- Answers TZWG 2020's upper bound on error gap (linear in L1) with a matching lower bound on marginal-invariance regret (also linear in L1).

**What Step 6 does NOT contribute** (revised):
- The impossibility of marginal-invariance under label shift — that's Zhao 2019.
- A binary counterexample — that's already in Zhao 2019 Section 4.1.
- An asymptotic rate analysis — we focus on finite-sample regret.

---

## Dependency graph (v2, updated)

```
Task auxiliary (u_task) ─┐
Actor auxiliary (u_actor)├── Lachapelle sparsity  ─┐  (primary identifiability route, Gamella-untested)
Scene auxiliary (u_scene)│                         │
                         └── Yao 2024 multi-view ──┤  (backup route, Gamella-flagged)
                                                   │
                                                   ▼
                             Encoder g : S → T̂   (trained on ego-video)
                                                   │
                                                   │
                             Empirical probe P(g) (MCC against held-out task labels)
                                                   │
                                                   │  — conditional on P(g) ≥ τ —
                                                   ▼
                             A1 holds with ε = ε(τ)
                                                   │
                                                   │
Huang 2022 ASR  ───┬──► A2 (task invariance)       │
Lambrechts 2024 ───┘                               │
                                                   │
Foster 2024 ──────► A3 (log-loss BC)               │
                                                   │
                                                   ▼
                             Theorem 1 (upper bound)
                                                   │
Combes 2020 ─────► A6 (GLS)                        │
                                                   │
                                                   ▼
                                            TRANSFER BOUND (no domain gap term)

                        Step 6 (lower bound):
Zhao 2019 ─── gives quadratic-JS lower bound ───┐
                                                 │
NEW: Le Cam argument ─── gives linear-L1 lower ──┤
                                                 ▼
                        Strictly sharper in Δ rate (Δ vs Δ^4)
```

---

## Open questions (v2, updated)

From `open_questions.md`, status after Batch 2 deep read:

| Q | Status (v1) | Status (v2) |
|---|---|---|
| Q1 — Step 6 novelty | Open | ✅ **PARTIAL** — linear rate is novel IFF we prove without Pinsker. Zhao 2019 has quadratic. Need Le Cam argument. |
| Q2 — Foster log-loss vs diffusion | Open | Pending (Batch 3) |
| Q3 — Finite-sample rates from Timilsina 2025 | Open | Pending (Batch 3) |
| Q4 — Gamella 2025 threat | Open | ✅ **HIGH, SURVIVABLE** — must use empirically-conditional A1 |
| Q5 — A2 (task invariance) defensibility | Open | Partial — Huang 2022 ASR gives formal support, but only linear-Gaussian identifiable |
| Q6 — Connection to PI emergence | Open | Pending |
| Q7 — EgoExo4D auxiliary structure | Open | Pending (engineering phase) |
| Q8 — Backbone choice (V-JEPA 2 / DINOv2) | Open | Pending (engineering phase) |
| Q9 — Continuous actions on Franka | Open | Pending (Batch 3) |
| Q10 — Minimum experimental set | Open | Partial — need Gamella-style sanity check as prerequisite |
| Q11 — Title and framing | Deferred | Deferred |
| Q12 — Codex round 3 timing | Resolved | Ready after v2 formalization |
| **NEW Q13** — Does Lachapelle sparsity apply to latent actions? | — | Open (Batch 3) |
| **NEW Q14** — Proof of linear Ω(Δ) via Le Cam, avoiding Pinsker | — | Open (next session's core task) |
| **NEW Q15** — Does Subramanian 2022 JMLR's sufficient-statistic theorem apply to our cross-domain setting? | — | Open (Batch 3) |

---

## What's novel vs existing theory (v2, honest)

| Piece | Source | Novel? | Novelty qualifier |
|---|---|---|---|
| Identifiability of `T` from multi-view / aux-variable ego-video | Yao 2024 + Lachapelle | No | Cited, with Gamella-aware empirical probing |
| LogLossBC single-domain rate | Foster 2024 | No | Cited verbatim |
| GLS conditional-shift escape | Combes 2020 | No | Cited verbatim |
| Sufficient-for-control glue | Huang 2022 / Lambrechts 2024 / Subramanian 2022 | No | Cited |
| **Empirically conditional A1** (probe-measured ε) | — | **YES** | New framing of the Gamella threat |
| **Linear-L1 lower bound for marginal-invariance regret** (Step 6) | Zhao 2019 has quadratic | **YES if provable** | Strictly sharper rate; Le Cam argument; no Pinsker |
| **Composition of above into target regret bound without domain gap** | — | **YES** | First composition, auditable |
| **Cross-embodiment transfer setting** | — | **YES** | Connects CRL to BC to imitation-based robot learning |

The primary novelty is the **composition** (not the individual pieces). The secondary novelty is the **linear-L1 lower bound** (if provable). The tertiary novelty is the **empirically conditional A1** (makes the theorem honest about Gamella 2025).

---

## Minimum viable experimental story (v2)

Informed by Gamella 2025, the experiment structure must include a **sanity check block** BEFORE the main results:

1. **Gamella-style sanity check**: build a controlled real-world system where A1-A6 are designed to hold. Train our identification method. Measure MCC / probe value. **If the probe fails, stop and fix**. If it passes, proceed.

2. **Synthetic identifiability + phase transition**: controlled ICA-style mixing, vary auxiliary diversity, verify MCC tracks the theorem's `ε(τ)` prediction.

3. **Real ego-video pretraining**: on Ego4D / EgoExo4D / EgoDex, with multi-task labels as auxiliary. Measure the empirical probe value `P(g)`.

4. **Franka downstream transfer**: train robot policy with `ẑ_task` conditioning via log-loss BC. Measure transfer error vs baselines (marginal-invariance, no-ẑ_task, vanilla BC).

5. **Phase diagram**: transfer error as a function of probe value `P(g)`. Does it track the theorem's bound?

6. **Stretch**: Booster / Spot cross-embodiment.

**Killer figure**: transfer error vs probe value, with the theorem's prediction (linear in `ε(τ)`) overlaid. Methods that violate A6 (no GLS) should visibly fail.

---

## Decisions to lock in before Codex round 3

- **D1**: commit to proving linear `Ω(Δ)` lower bound via Le Cam argument. If the proof doesn't work after 2 sessions, retreat to Zhao's quadratic as the lower bound and reframe Step 6 as "the pairing is novel, the lower bound is cited from Zhao 2019".
- **D2**: commit to empirically-conditional A1 (not asserted-by-citation A1). This is the honest response to Gamella 2025.
- **D3**: commit to Lachapelle sparsity as the primary identifiability route, with Yao 2024 as a fallback. Lachapelle wasn't Gamella-tested and has a cleaner path to PCA-escape.
- **D4**: commit to log-loss BC for the theoretical section, diffusion policy for empirical extension. Acknowledge the gap explicitly.
- **D5**: commit to discrete task classes for the theorem (LIBERO or EgoExo4D vocabulary). Continuous task extension is future work.

---

## Next session tasks (v2)

1. **Attempt the Step 6 linear-L1 proof** via Le Cam argument on a 2-class toy setup. This is the crux.
2. **Deep read Subramanian 2022 JMLR** (Lambrechts' load-bearing base)
3. **Deep read Timilsina 2025** (finite-sample rates for multi-view CRL)
4. **Deep read Daunhawer 2023** (multi-modal contrastive identifiability, closest to Yao 2024)
5. **Build the Gamella-style sanity check protocol** for our setting (what data? what probe? what decision rule?)
6. **Codex round 3** with this v2 theorem + Le Cam attempt
