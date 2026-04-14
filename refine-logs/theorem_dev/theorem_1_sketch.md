# Theorem 1 (Transfer Identifiability) — Draft v1

**Status**: First draft sketch after deep read of 6 load-bearing papers. Not yet verified. Not yet reviewed by Codex.
**Purpose**: concrete statement to iterate on. Better to have a flawed concrete theorem to attack than a vague intent.

---

## Informal statement

> When a task representation `ẑ_task` is identified from human ego-video up to bounded distortion AND robot actions are conditionally invariant in `(robot_state, z_task)` AND the policy class realizes the expert under log-loss BC, then cross-embodiment transfer error is bounded by `Foster-LogLossBC(n) + C · ε(ẑ_task) + coverage`. The bound contains NO raw human-robot domain gap term.

## Formal setup

### Generative model

Let `H` be the human embodiment and `R` be the robot embodiment. For each domain `e ∈ {H, R}`:
- `s ∈ S_e` observable state (for `e=H`: ego-video frames; for `e=R`: robot proprio + RGB)
- `a ∈ A_e` action (for `e=H`: inferred hand-keypoint latent action; for `e=R`: robot end-effector action)
- `T ∈ T` task latent (shared across embodiments)
- `z_style ∈ Z_style` execution style latent (embodiment-specific)
- `z_scene ∈ Z_scene` scene content latent (possibly shared, possibly not)

Assume the data generating process factorizes as:

```
T ~ p(T)                                     # task prior shared across embodiments
z_style ~ p(z_style | e)                     # style specific to embodiment
z_scene ~ p(z_scene | e)                     # scene specific to embodiment (or shared)
s ~ p_e(s | T, z_style, z_scene)             # observation mixing
a ~ π*_e(a | s, T)                           # expert policy, conditional on (s, T) but NOT z_style
```

Note the crucial assumption: **`π*_e(a | s, T) = π*(a | s, T)` for all `e`** — the expert's action distribution depends on state and task, but not on embodiment directly. (This is the "action is determined by task + state" assumption and is where GLS will apply.)

### Assumptions

**A1 — Identifiability of `T` from human data**: There exists an encoder `g : S_H → T̂` such that under sampling from human data, `||g(s_h) - T|| ≤ ε` in some metric, where `ẑ_task := g(s)` is the learned representation. *(Provided by Yao 2024 / Yao 2025 / iVAE under their respective conditions. For now we parameterize by `ε`.)*

**A2 — Task invariance of the expert policy**: `π*(a | s, T) = π*(a | s, T, e)` for all `e ∈ {H, R}`. That is, given the true task `T` and robot state `s`, the expert distribution does not further depend on which embodiment is executing. *(This is the domain assumption that makes transfer possible. It's strong but defensible for tasks that are defined by goal state, not execution style.)*

**A3 — Realizability (Foster 2024)**: There exists a policy class `Π` such that `π*(· | s, T) ∈ Π` for all `(s, T)`. The learner optimizes log-loss BC on robot training data `D_R`.

**A4 — Bounded reward range (Foster 2024)**: Cumulative reward `Σ r_h ∈ [0, R]`.

**A5 — Coverage of target distribution**: The training distribution `p(s_r, T | e=R)` covers the target distribution `p_test(s_r, T | e=R)` in the sense that `sup d p_test / d p ≤ C_coverage`. *(Standard coverage assumption from BC theory.)*

**A6 — GLS invariance conditional on task**: For all tasks `y ∈ T`, `p_H(ẑ_task | T=y) = p_R(ẑ_task | T=y)`. That is, the identified task representation has the same conditional distribution across embodiments. *(This is how we escape Zhao 2019. If `g` is identifiable up to an embodiment-invariant bijection, this holds.)*

### Theorem 1 (informal, v1)

Under (A1)–(A6), the transfer error of a robot policy `π̂_R` trained via LogLossBC on `(ẑ_task, s_r, a_r)` data from the robot embodiment, evaluated on the target robot distribution, satisfies:

$$
J_R(\pi^*) - J_R(\hat\pi_R) \;\le\; \underbrace{\frac{8R \log(2|\Pi|/\delta)}{n_R}}_{\text{Foster 2024 LogLossBC}} \;+\; \underbrace{C_1 \cdot L \cdot \varepsilon}_{\text{representation distortion}} \;+\; \underbrace{C_2 \cdot \text{BER}_{\mathcal{D}_R}}_{\text{Combes GLS}} \;+\; \underbrace{C_3 \cdot C_{\text{coverage}}}_{\text{coverage gap}}
$$

where:
- `n_R` is the number of robot training examples,
- `L` is the Lipschitz constant of `π*(· | s, ·)` in its second argument (the task latent),
- `ε` is the identifiability distortion from A1,
- `BER_{D_R}` is the source-only balanced error rate,
- `C_1, C_2, C_3` are domain-independent constants.

### The key property

**No term in the bound depends on the raw `(p_H, p_R)` domain gap.** All dependence on cross-embodiment discrepancy is absorbed into the identifiability error `ε` and the GLS-bounded BER term.

---

## What's novel vs existing theory

| Theorem piece | Provided by | Novel? |
|---|---|---|
| Identifiability of `T` from ego-video | Yao 2024 / Yao 2025 / Khemakhem | No (we cite) |
| LogLossBC in-domain rate | Foster 2024 | No (we cite) |
| GLS cond-shift escape | Combes 2020 | No (we cite) |
| Coverage + Lipschitz composition | Standard | No |
| **The composition into a single cross-embodiment transfer bound** | **Nothing** | **YES** |
| **The constructive lower bound (Step 6 of Cluster C plan)** | **Nothing** | **THIS IS THE HARD PART** |

---

## Step 6 — the constructive lower bound

**Purpose**: show that without identified `ẑ_task`, the bound is strictly worse than with identified `ẑ_task`. Without this, reviewers will say "sufficient statistics + DA folklore, trivial".

**Attempted statement**:

> There exists a task distribution `p(T)` and a mixing function `p_e(s | T, z_style)` such that:
> - For the identified-representation learner (using `ẑ_task` that satisfies A1 with `ε = 0`): transfer error is exactly the Foster bound.
> - For any learner using only a marginally-invariant representation `Φ(s)` with `p_H(Φ) = p_R(Φ)` but without class-conditional invariance (A6): transfer error is strictly greater than the Foster bound by `Ω(Δ)` where `Δ = ||p_H(T) - p_R(T)||_1` is the task marginal shift.

**Construction attempt**:
Consider a 2-task binary setting:
- Task 1: "reach left". Task 2: "reach right".
- Human demonstrates Task 1 80% of the time, Task 2 20%.
- Robot deployment: Task 1 20%, Task 2 80%.
- Marginal `p_H(Φ)` and `p_R(Φ)` can be made equal by a representation that averages over tasks (which loses task information).
- The marginal-invariance learner has no way to distinguish the tasks in the representation → failure on the robot.
- The identified-representation learner recovers `ẑ_task` that preserves the task distinction → succeeds on the robot.

**Claim**: the marginal-invariance learner's transfer error is `Ω(Δ)` where `Δ = 0.6`, while the identified-representation learner's error is `Õ(R/n_R)`.

**Why the lower bound works**: the marginal-invariance learner is forced to choose a fixed action distribution for all `s` that satisfy `Φ(s) = φ₀`. If the optimal action differs by task (left vs right) and both tasks map to the same `φ₀`, the learner commits at least `Ω(Δ)` error on the side of the shift.

**Is this nontrivial?** Yes, I think so. It's a clean information-theoretic argument showing that marginal invariance erases the task information that identifiability preserves. But I need to verify this is not already in some domain adaptation paper. Candidates to check:
- Johansson & Sontag 2018 — counterfactual transfer
- Zhao 2019 — the impossibility result itself
- Any more recent paper on "why invariant representations fail under label shift"

**Open question**: is Step 6 a corollary of Combes 2020 (Theorem 2.1 restatement of Zhao 2019) or genuinely new? Possibly a corollary given the right interpretation. Need to re-read Zhao 2019 and Combes 2020 Theorem 2.1.

---

## Known gaps to fill before drafting the paper

### Gap G1: diffusion policy ≠ log-loss BC
Foster 2024 requires log-loss training. Diffusion policies use score matching (approximately MSE on denoised actions). Options:
- (a) Re-prove Foster 2024 for score-matching loss — hard.
- (b) Use log-loss BC as our policy class — gives up diffusion but Foster applies directly.
- (c) Find a recent paper that bridges log-loss to score-matching BC — to be searched.

**Recommendation**: start with (b) for the theorem, note (c) as future work. Diffusion becomes "empirical extension" not "theoretical object".

### Gap G2: GLS requires discrete classes
Combes 2020 assumes discrete class labels `y`. Our task latent `T` is continuous in general (tasks have sub-structure like speed, orientation). Options:
- (a) Treat task as discrete (standard LIBERO style, ~10-100 tasks) — cleanest.
- (b) Extend GLS to continuous latents — minor theory contribution, not trivial.
- (c) Use a continuous analog from a different paper — to be searched.

**Recommendation**: (a) for the theorem, (b) as future work.

### Gap G3: iVAE conditional independence may not hold
Khemakhem 2020 assumes `p(z|u)` factorizes conditionally on `u`. This is risky for real ego-video where latents likely retain correlations even given task labels. Options:
- (a) Use Yao 2024 multi-view framework instead (no need for cond indep) — cleaner.
- (b) Empirically verify cond indep via mutual information tests on real data.

**Recommendation**: use Yao 2024 path primarily, iVAE as backup.

### Gap G4: Yao 2025 is population level
Yao 2025's Theorem 3.1 is population level only. For empirical validation, we need finite-sample rates. Options:
- (a) Adopt a sample complexity argument from a recent CRL paper (e.g., Timilsina 2025).
- (b) Add our own finite-sample analysis as a minor contribution.

**Recommendation**: check if Timilsina 2025 or another recent paper provides the rate directly.

### Gap G5: Is the lower bound (Step 6) really novel?
The construction above is a standard-looking counterexample to marginal invariance. Need to verify:
- Is it already in Zhao 2019 or Combes 2020?
- Is it in Johansson & Sontag 2018 or Shen et al. 2018?
- What's the tightest existing such result?

**Recommendation**: do a focused literature check on "lower bound for marginal-invariant DA under label shift".

---

## Minimum viable experimental story for Theorem 1

Given the theorem, the experimental section must:

1. **Synthetic verification**: construct a toy environment with known latents, verify the theorem's predictions numerically.
2. **Phase diagram**: show that methods satisfying A1-A6 track the bound, methods that don't (marginal-invariance only) violate it.
3. **Real-data implementation**:
   - Pretrain `g` on Ego-Exo4D / Ego4D / EgoDex with the Yao 2024 / 2025 framework
   - Evaluate identifiability via linear probe on task labels
   - Train robot policy with `ẑ_task` conditioning on Franka demos
   - Measure transfer error vs marginal-invariance baselines
4. **The killer figure**: scatter plot of theoretical bound vs empirical transfer error, showing the bound is TIGHT and methods that violate assumptions are worse.

---

## Next steps

1. ~~Draft Theorem 1~~ (done, this file).
2. **Verify the Step 6 lower bound is novel** — targeted literature search on "marginal invariance lower bound label shift".
3. **Check Gap G4** — does Timilsina 2025 (Content-Style Learning from Unaligned Domains) or another recent paper give a finite-sample rate?
4. **Deep read Gamella 2025** — important for understanding why CRL fails on real data. This is the biggest empirical threat to our theorem.
5. **Deep read Huang 2022 + Lambrechts 2024** — action-sufficient representation + control-relevant representation theory.
6. **Codex round 3** with this draft theorem + Step 6 attempt.
7. **Start the synthetic experiment** in parallel with proof development.

## Risks to Theorem 1

- **Step 6 might be a corollary** of existing domain adaptation theory. If so, the theorem is weaker than we hoped.
- **Gap G1 (diffusion vs log-loss)** might force us to give up diffusion, which is an empirical loss.
- **A6 (GLS invariance)** might not hold for identified representations in practice — requires empirical verification.
- **A2 (task invariance of expert policy)** might be violated for some tasks where style genuinely affects success.

Any of these is survivable. Multiple together might force a retreat from the full theorem to a weaker version.
