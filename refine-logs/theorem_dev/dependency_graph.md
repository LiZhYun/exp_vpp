# Theorem Dependency Graph

**Updated**: 2026-04-11, after deep-read phase completed on 6 load-bearing papers.
**Purpose**: map which existing theorem provides which piece of Theorem 1 (Transfer Identifiability), so we can cite verbatim and identify the genuinely new part.

---

## Correction from the deep read phase

### ⚠️ Foster et al. 2024 is NOT about smoothness

**Wrong belief** (from Cluster C synthesis): "Foster 2024 proves smoothness + offline data suffices for linear-rate BC."

**Reality**: Foster, Block, Misra "Is Behavior Cloning All You Need? Understanding Horizon in Imitation Learning" (NeurIPS 2024 Spotlight, arXiv 2407.15007) uses:
- **Log-loss training** (not MSE / squared error)
- **Realizability** `π* ∈ Π`
- **Bounded cumulative reward range** `R = Σ r_h ∈ [0, R]`
- **Controlled SL complexity** (parameter-shared policy class)

and proves **Corollary 2.1**: `J(π*) - J(π̂) ≤ 8R log(2|Π|/δ) / n` for deterministic experts.

When `R = O(1)` (sparse rewards) → horizon-independent BC.
When `R = H` (dense rewards) → linear in H, matching DAgger.

**No smoothness assumption anywhere.** The "escape from quadratic compounding" comes from switching the loss function (0/1 → log) and using a trajectory-level Hellinger-based analysis, not from policy smoothness.

**Implication for our theorem**: We must use log-loss BC as the single-domain term, not smoothness-based BC. Our policy class must be realizable (i.e., contain the expert's distribution over actions). Our rewards must be bounded. This is a cleaner set of assumptions than "smoothness" but applies to a narrower class of policies.

**For diffusion / flow policies**: diffusion policies optimize an MSE-style score-matching loss, which is different from the log-loss setting of Foster 2024. **We cannot directly plug diffusion into Foster's bound**. We need either (a) to re-prove the bound for score-matching loss, or (b) to adopt log-loss BC as the policy class and give up diffusion, or (c) find a recent paper that bridges the two. This is an open gap.

---

## The 6 papers in the dependency graph

```
     Yao 2025 ─── Yao 2024          Khemakhem 2020       Foster 2024       Combes 2020     PCA-Limit 2025
     (unifying        (multi-view      (iVAE identif-        (log-loss         (GLS for           (PCA limit of
      CRL via          CRL partial      iability with         BC horizon-       conditional         latent actions +
      invariance       observability)   aux variables)        independent)      shift DA)           3 escapes)
      principle)              │                 │                  │                 │                    │
          │                   │                 │                  │                 │                    │
          └─── subsumes as a special case ───┐    │                  │                 │                    │
                                              │    │                  │                 │                    │
                          ┌───────────────────┴────┴──────┐          │                 │                    │
                          │ Identifiability ingredients    │          │                 │                    │
                          │ z_task = invariant block       │          │                 │                    │
                          │ identified via multi-view +    │          │                 │                    │
                          │ auxiliary variable diversity   │          │                 │                    │
                          └────────────┬──────────────────┘          │                 │                    │
                                       │                             │                 │                    │
                                       ▼                             ▼                 ▼                    │
                                       └─ produces ẑ_task ──────► ε error ─┐   conditional-shift term ─┐    │
                                                                            │                            │    │
                                                                            ▼                            ▼    │
                                                                            └───── stacks into ──────────┘    │
                                                                                        │                     │
                                                                                        │                     │
                                                                                        ▼                     │
                                                                   ┌────────────────────────────────────┐     │
                                                                   │   Theorem 1 (ours):                │     │
                                                                   │   transfer_error ≤                 │     │
                                                                   │      Foster LogLossBC(π̂, n)       │     │
                                                                   │      + C₁ · ε(ẑ_task)              │     │
                                                                   │      + C₂ · conditional-shift(GLS) │     │
                                                                   │      + coverage_gap                │     │
                                                                   │   The bound is FREE of raw         │     │
                                                                   │   human-robot domain gap term.     │     │
                                                                   └────────────────────────────────────┘     │
                                                                                                              │
                                                                                                              │
                                       For Theorem 2 (ours):                                                  │
                                       ├─── PCA-Limit 2025 says: LAM methods → PCA on Σ_{q+ε} ◄──────────────┘
                                       ├─── We extend: under sparsity (Lachapelle) OR multi-view (Yao 2024),
                                       │    latent actions are IDENTIFIABLE (not just subspace recovery).
                                       └─── This feeds Theorem 1's ẑ_task ingredient.
```

---

## What each paper provides

### Yao 2024 (ICLR 2024) — Multi-View CRL with Partial Observability
**Provides**: Theorem 3.2 — under (diffeomorphic mixing + smooth + fully-supported prior), minimizing L2 content alignment − entropy block-identifies `z_C = z_{∩k Sk}` up to smooth bijection.

**Our use**: If we treat ego view and exo view (or two different human recordings of the same task) as views, Theorem 3.2 identifies the shared content. **But the shared content for ego+exo of the same event includes task + body + style + scene.** Block-identification only isolates "what's shared across views", not "what's task-specific".

**Caveat flagged in the note**: styles can only be recovered via Cors. 3.10/3.11 under explicit statistical independence conditions. Policy-relevant styles are rarely independent of task content in robot video. **This bites for us.**

**Therefore**: Yao 2024 alone is insufficient for task-vs-embodiment separation. We need additional structure (e.g., multi-instance across actors, Yao 2025's invariance principle, iVAE auxiliaries).

### Yao 2025 (ICLR 2025) — Unifying CRL with Invariance Principle
**Provides**: A unifying framework where multi-view, interventional, temporal, multi-task, domain generalization CRL all become special cases of an "invariance axiom" `ι : R^|A| → M`. Theorem 3.1 proves that an encoder satisfying an invariance constraint + sufficiency constraint block-identifies every invariant block up to diffeomorphism.

**Pluggable axioms recipe** (the 6 ingredients we need to supply):
1. `A_emb` — index set of embodiment-invariant latents
2. `∼_emb` — equivalence relation expressing embodiment invariance
3. Non-triviality check for `ι_emb`
4. Pairing set `V` — how we observe embodiment variation (multi-instance across actors/embodiments)
5. Invariance regularizer — empirical loss enforcing `ι_emb`
6. Sufficiency regularizer — empirical loss enforcing mutual information = full entropy

**Our use**: This is the scaffolding for our Theorem 1. We instantiate the 6 ingredients for the ego-video → robot setting and apply the invariance principle.

**Caveats from the note**:
- Population-level only (no finite-sample guarantees)
- First-order Markov assumption for temporal case
- Provides latent identifiability but NOT policy transfer guarantees (this is Theorem 1's novelty)

### Khemakhem et al. AISTATS 2020 — iVAE
**Provides**: Theorem 1 — under (injective mixing, exponential family prior `p(z|u)`, linearly independent sufficient statistics, `nk+1` distinct auxiliary values with invertible diversity matrix), the latents are identified up to `~_A` (linear mix of sufficient statistics). Theorems 2, 3 tighten to `~_P` (permutation + monotonic) under smoothness.

**Our use**: If we use task labels / scene labels as auxiliary variable `u`, Khemakhem 2020 gives us identifiable `z_task`. The diversity condition says we need `nk + 1` distinct task-scene combinations with a full-rank Jacobian on the natural parameters.

**Caveats from the note**:
- ⚠️ Corrigendum: theorem retracts for discrete observations (Bernoulli decoders). We need continuous.
- Gaussian location-only degeneracy: must use `k ≥ 2` or non-identity sufficient statistics.
- Diversity condition is existential, not quantitative. No error bound as function of empirical diversity.
- **Conditional independence of `z_i` given `u` is the riskiest assumption** for ego-video. Real video latents likely retain correlations.

**Therefore**: iVAE gives us an identifiable task representation under strong assumptions. We might prefer Yao 2025's multi-view framework which doesn't need conditional independence given u.

### Foster, Block, Misra NeurIPS 2024 Spotlight — LogLossBC
**Paper**: "Is Behavior Cloning All You Need? Understanding Horizon in Imitation Learning" (arXiv 2407.15007)

**Provides**: Corollary 2.1 — `J(π*) - J(π̂) ≤ 8R log(2|Π|/δ) / n` for deterministic experts, under (realizability, bounded reward range, log-loss training).

**Our use**: Single-domain BC error term. When a policy class realizes the expert and uses log-loss training, the in-domain BC rate is `Õ(R log|Π| / n)`.

**Caveats from the note**:
- ⚠️ The original cluster synthesis said "smoothness", which is wrong. The paper uses log-loss + realizability.
- Applies to log-loss policies, not score-matching diffusion policies directly.
- Realizability is a strong assumption (the true expert lives in Π).
- Linear in H for dense rewards; horizon-independent for sparse.
- Trajectory-distance machinery (Lemmas D.1-D.3) is reusable for a transfer setting.

**Open for us**: is there an analog for score-matching / diffusion policies? If not, our theorem's "BC term" must adopt log-loss training, which restricts the policy class.

### Combes et al. NeurIPS 2020 — Generalized Label Shift (GLS)
**Paper**: Tachet des Combes, Zhao, Wang, Gordon "Domain Adaptation with Conditional Distribution Matching and Generalized Label Shift" (arXiv 2003.04475)

**Provides**: Theorem 3.2 — under GLS (`D_S(Z|Y=y) = D_T(Z|Y=y)` for every class y), the joint error `ε_S(Ŷ) + ε_T(Ŷ) ≤ 2 BER_{D_S}(Ŷ||Y)`. The Zhao 2019 label-shift floor disappears.

**Our use**: GLS is the escape from Zhao 2019's conditional-shift impossibility. If we can argue that our identified `ẑ_task` satisfies GLS (i.e., the distribution of `ẑ_task` given task is the same across embodiments), then transfer error is bounded by source-only balanced error rate.

**Caveats from the note**:
- **Critical**: GLS requires discrete fixed class set. Our task labels are discrete, which is fine, but task-sub-structure (continuous style variables) may not be.
- No finite-sample bounds.
- Confusion-matrix estimator unstable with large k.
- **NO connection to identifiability in the paper** — this is purely a conditional-matching framework. Our novelty: combine GLS with identifiability.

**Therefore**: GLS gives us a transfer bound that doesn't depend on raw domain gap, but only for discrete task classes. We need to argue that our identified `ẑ_task` supplies the right invariance for GLS to apply.

### "What Do Latent Action Models Actually Learn?" NeurIPS 2025
**Paper**: arXiv 2506.15691, Zhang, Pearce, Zhang, Wang, Chen, Shen, Zhao, Bian

**Provides**: Prop 4.1 — latent action loss reduces to `E[||(BD-I)(q+ε)||²]` = PCA on Σ_{q+ε}. Prop 4.2 — Eckart-Young-Mirsky optimum, B spans top-d_z eigenvectors regardless of action vs distractor origin. Three escapes: (4.2) deterministic policies, (4.3) paired augmentation, (4.4) auxiliary action prediction.

**Our use**: Theorem 2 (PCA Escape) must go beyond these three escapes, because they're already proven. Options:
- **Route A (cleanest proof)**: Sparsity-based identifiability escape — prove that L1 regularization on the IDM decoder yields coordinate-level identifiability, not just subspace recovery.
- **Route B (best project fit)**: Multi-view / multi-embodiment escape using Yao 2024 Theorem 3.2. Prove that multiple embodiments as views recover identifiable latent actions.
- **Route C (most principled)**: iVAE-style auxiliary variable escape — prove that task labels + Khemakhem diversity condition give identifiability.

**Caveats from the note**:
- Methods list doesn't match the cluster report's claim. Paper analyzes LAPO, LAPA, Genie, IGOR, Moto, AdaWorld, Go-1, GR00T-N1, FICC, ILPO, DynaMo, Sun 2024 VCD. NOT the ConLA/DreamDojo/etc. I had listed.
- Zero connection to identifiability / ICA literature — this is our wedge.
- Subspace vs coordinate identifiability is NOT distinguished in the paper — critical to flag in our Theorem 2.
- Linear-to-nonlinear transfer is empirical only. A nonlinear analog would be genuinely new.

---

## What's genuinely new in our planned Theorem 1

**Given the above**, the composition for Theorem 1 is:

1. **Use Yao 2025 invariance principle** to formalize "embodiment invariance" as a pluggable axiom.
2. **Use Yao 2024 Theorem 3.2** (or Yao 2025's multi-view instantiation) to block-identify the embodiment-invariant content `z_task`.
3. **Use Khemakhem 2020 auxiliary variable conditions** to further isolate task-specific factors from the block (via task labels as auxiliary).
4. **Use Foster 2024 LogLossBC** for the single-domain BC error term.
5. **Use Combes 2020 GLS** to argue that the identified `ẑ_task` supplies the invariance GLS needs, so the transfer term is bounded by source-only BER.
6. **The NEW part**: the constructive lower bound showing that without identified `ẑ_task`, the marginal-invariance transfer error is strictly larger by a quantifiable margin.

**The composition is audit-able**. Each of steps 1-5 cites an existing theorem verbatim. Step 6 is the novel contribution and the hardest part.

### Open questions that must be resolved before drafting

1. **GLS requires discrete classes** — our `z_task` includes continuous style, not just discrete labels. Can GLS be generalized to continuous latents? (Minor theory contribution if we do it.)
2. **Foster 2024 uses log loss, not score matching** — can we bridge to diffusion policies, or do we give up diffusion for log-loss BC?
3. **iVAE's conditional-independence-given-u assumption** may not hold for ego-video. Do we use Yao 2024 instead (no need for cond indep) or empirically verify it?
4. **Yao 2025 is population-level only** — we need a finite-sample argument for empirical validation.
5. **Step 6 (the novel lower bound)** — what task family makes this true? Need a counterexample construction.

These are the things to resolve in the next session.

---

## What's new in Theorem 2 (PCA Escape)

Given the PCA-Limit paper already proves 3 escapes, our Theorem 2 must:

- Go BEYOND subspace recovery to COORDINATE-LEVEL identifiability (the paper doesn't distinguish these).
- Give a NONLINEAR analog of the linear-limit PCA result (the paper's linear-to-nonlinear is empirical only).
- OR combine with multi-view (Yao 2024) for cross-embodiment identifiability that the paper doesn't treat.

**Route B (multi-view) is our best fit** because:
- It matches our project goal (cross-embodiment).
- Yao 2024 gives the block-identifiability machinery.
- It produces a theorem that's relevant to the PCA-Limit paper's open question (no cross-embodiment treatment).
- It plugs directly into Theorem 1 (Transfer Identifiability) as the ẑ_task ingredient.

---

## What Theorem 1 + Theorem 2 + experiments gives us

**Paper structure proposal**:

- **Section 2**: preliminaries (nonlinear ICA, iVAE, multi-view CRL, BC bounds, GLS, Foster 2024).
- **Section 3**: our generative model for ego-video → robot policy transfer, formalized.
- **Section 4 (Theorem 2)**: identifiable latent actions from multi-embodiment views (PCA escape via Yao 2024).
- **Section 5 (Theorem 1)**: transfer identifiability — identified ẑ_task bounds cross-embodiment transfer error without a raw domain gap term.
- **Section 6**: the constructive lower bound showing marginal-invariance methods are strictly worse.
- **Section 7**: synthetic experiments (MCC + controlled cross-embodiment transfer).
- **Section 8**: Ego-Exo4D / Ego4D pretraining + Franka downstream validation.
- **Section 9 (stretch)**: Booster humanoid + Spot dog cross-embodiment generalization.
- **Section 10**: discussion (answering PI's emergence argument — scale is implicit auxiliary variables, our method makes them explicit).

This is an ICML 2027 paper. Whether it's a main track acceptance depends on whether Step 6 (the lower bound) is genuinely nontrivial.

---

## Next session plan

1. **Draft Theorem 1 formal statement** with exact assumptions, tracing each assumption to the source paper.
2. **Construct the toy generative model** where Theorem 1 is true — this will be the synthetic experiment setup.
3. **Attempt Step 6** (the lower bound) — try to prove it on the toy model. If it fails cleanly, we know what we need to adjust.
4. **Check the deep reads we haven't done yet**: Hyvarinen 2019, Locatello 2019, Lachapelle sparsity, Daunhawer 2023, Gamella 2025, Huang 2022, Lambrechts 2024.
5. **Codex round 3** once Theorem 1 draft + Step 6 attempt are done.
