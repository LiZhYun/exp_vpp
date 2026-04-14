---
paper: Subramanian, Sinha, Seraj, Mahajan JMLR 2022
title: Approximate Information State for Approximate Planning and Reinforcement Learning in Partially Observed Systems
url: https://arxiv.org/abs/2010.08843 (arXiv v2, Sep 3 2021) — also published JMLR 2022
pdf: /tmp/subramanian_2022.pdf (83 pages, verified)
verified: yes — verbatim extraction from arXiv:2010.08843v2
---

# Subramanian 2022 — Approximate Information State

## Summary in 3 sentences

Subramanian, Sinha, Seraj, and Mahajan give a general-purpose framework for approximate planning and RL in partially observed systems built around a formal notion of *information state* — a statistic of history that is (P1) sufficient to compute expected per-step reward given the action, and (P2) sufficient to predict its own next value given the action. They relax these to an *approximate information state (AIS)* defined via an additive error ε on reward prediction (AP1) and an Integral-Probability-Metric (IPM) error δ on self-prediction (AP2), and show every AIS admits an approximate dynamic program whose value-function error is at most α = ε + ρ_F(V̂)·δ + (recursion), with infinite-horizon version α = (ε + γ·ρ_F(V̂*)·δ)/(1−γ) and policy regret 2α. They further show that standard approximation paradigms in the literature — model approximation, state abstraction in MDPs, belief quantisation in POMDPs (Francois-Lavet 2019's ε-sufficient statistic), observation compression, action compression, and bisimulation metrics — are all instances of AIS, and in several cases they sharpen the published bounds by a factor of 1/(1−γ).

## Setting (POMDP / input-output model)

Subramanian et al. do NOT start from a POMDP state-space model but from a general black-box stochastic input-output system (Sec 2.1):

- **Action (control input)** A_t ∈ A (finite)
- **Disturbance** W_t ∈ W, {W_t} independent across t on (Ω, F, P) (finite)
- **Observation** Y_t ∈ Y (finite), Y_t = f_t(A_{1:t}, W_{1:t})
- **Reward** R_t ∈ R, R_t = r_t(A_{1:t}, W_{1:t})
- **History** H_t = (Y_{1:t−1}, A_{1:t−1}) ∈ H_t, the agent's history up to just before choosing action t
- **Policy** π = (π_t)_{t≥1}, π_t : H_t → Δ(A), possibly stochastic and history-dependent
- **Objective (finite horizon)** J(π) = E^π[Σ_{t=1..T} R_t]
- **Objective (infinite horizon)** J(π) = liminf_T E^π[Σ_{t=1..T} γ^{t−1} R_t], γ ∈ (0,1)

Crucially, the framework is *model-free* in the sense that no explicit latent-state POMDP structure is assumed — standard POMDPs, MDPs with delayed observations, LQG, Dec-POMDPs are all recovered as special cases (Sec 2.4, Sec 5).

## Information state — formal definition

**Definition 3 (verbatim, paper p. 6):**
> Let {Z_t}_{t=1}^T be a pre-specified collection of Banach spaces. A collection {σ_t : H_t → Z_t}_{t=1}^T of history compression functions is called an *information state generator* if the process {Z_t}_{t=1}^T, where Z_t = σ_t(H_t), satisfies the following properties:
>
> **(P1) Sufficient for performance evaluation**: for any time t, any realisation h_t of H_t and any choice a_t of A_t,
>     E[R_t | H_t = h_t, A_t = a_t] = E[R_t | Z_t = σ_t(h_t), A_t = a_t].
>
> **(P2) Sufficient to predict itself**: for any time t, any h_t, any a_t, and any Borel subset B of Z_{t+1},
>     P(Z_{t+1} ∈ B | H_t = h_t, A_t = a_t) = P(Z_{t+1} ∈ B | Z_t = σ_t(h_t), A_t = a_t).

**Stronger alternative (P2a)+(P2b), giving predictive sufficiency (Proposition 4):**
- (P2a) State-like evolution: ∃ ϕ_t s.t. Z_{t+1} = ϕ_t(Z_t, Y_t, A_t).
- (P2b) Sufficient for predicting observations: for any Borel D ⊆ Y,
    P(Y_t ∈ D | H_t = h_t, A_t = a_t) = P(Y_t ∈ D | Z_t = σ_t(h_t), A_t = a_t).

Proposition 4: (P2a) ∧ (P2b) ⇒ (P2). (P2) is strictly weaker: counter-example = MDP with two conditionally-independent state components where only the first is reward-relevant (p. 7; Noisy-TV analog).

Note on terminology: (P1)+(P2) define predictive sufficiency for *reward and self-transition*, not for the full posterior over latent state. This is weaker than requiring σ_t(H_t) to be a sufficient statistic for the belief b_t(·|H_t) — Adlakha 2012 and Francois-Lavet 2019 use the stronger latent-state version (see Sec 2.5 discussion).

## Approximate information state (AIS) — formal definition

**Definition 7 (verbatim, paper p. 14–15):**
> Let {Ẑ_t}_{t=1}^T be a pre-specified collection of Banach spaces, F be a function class for IPMs, and {(ε_t, δ_t)}_{t=1}^T be pre-specified positive real numbers. A collection {σ̂_t : H_t → Ẑ_t}_{t=1}^T of history compression functions, along with approximate update kernels {P̂_t : Ẑ_t × A → Δ(Ẑ_{t+1})}_{t=1}^T and reward approximation functions {r̂_t : Ẑ_t × A → R}_{t=1}^T, is called an {(ε_t, δ_t)}-AIS generator if the process {Ẑ_t}, where Ẑ_t = σ̂_t(H_t), satisfies:
>
> **(AP1) Sufficient for approximate performance evaluation**:
>     | E[R_t | H_t = h_t, A_t = a_t] − r̂_t(σ̂_t(h_t), a_t) | ≤ ε_t.
>
> **(AP2) Sufficient to predict itself approximately**: for any Borel B ⊆ Ẑ_{t+1}, let μ_t(B) := P(Ẑ_{t+1} ∈ B | H_t = h_t, A_t = a_t) and ν_t(B) := P̂_t(B | σ̂_t(h_t), a_t); then
>     d_F(μ_t, ν_t) ≤ δ_t.

Here d_F is an **Integral Probability Metric** (Def 6): d_F(μ, ν) := sup_{f ∈ F} |∫ f dμ − ∫ f dν|.
Examples (p. 13):
- F = {f : ||f||_∞ ≤ 1}           ⇒ total variation
- F = {f : ||f||_Lip ≤ 1}         ⇒ Kantorovich / Wasserstein-1
- F = {f : ||f||_∞+||f||_Lip≤1}    ⇒ bounded-Lipschitz (Dudley) metric
- F = RKHS unit ball              ⇒ MMD

Alternative via **(AP2a)+(AP2b)** (Proposition 8): state-like evolution σ̂_{t+1} = ϕ̂_t(σ̂_t, Y_t, A_t) plus approximate observation-prediction d_F(μ^y_t, ν^y_t) ≤ δ/κ_F(ϕ̂_t) imply (AP2). This is the form Lambrechts 2024 (Informed POMDP) actually invokes, because it lets the authors verify (AP2b) via standard BC/likelihood-matching on observations.

## Theorem 9 — finite-horizon AIS approximation theorem

**Verbatim statement (p. 16):**
> **Theorem 9.** Suppose {σ̂_t, P̂_t, r̂_t}_{t=1}^T is an {(ε_t, δ_t)}-AIS generator. Recursively define approximate action-value functions {Q̂_t : Ẑ_t × A → R} and value functions {V̂_t : Ẑ_t → R} as follows: V̂_{T+1}(ẑ_{T+1}) := 0 and for t ∈ {T, …, 1}:
>
> Q̂_t(ẑ_t, a_t) := r̂_t(ẑ_t, a_t) + ∫ V̂_{t+1}(ẑ_{t+1}) P̂_t(dẑ_{t+1} | ẑ_t, a_t)    (14a)
> V̂_t(ẑ_t) := max_{a_t ∈ A} Q̂_t(ẑ_t, a_t)                                       (14b)
>
> Then:
>
> **1. Value function approximation**: For any t, h_t, a_t,
>     |Q_t(h_t, a_t) − Q̂_t(σ̂_t(h_t), a_t)| ≤ α_t    and    |V_t(h_t) − V̂_t(σ̂_t(h_t))| ≤ α_t,
> where α_t satisfies: α_{T+1} = 0 and for t ∈ {T, …, 1},
>     α_t = ε_t + ρ_F(V̂_{t+1}) δ_t + α_{t+1}.
> Therefore, α_t = ε_t + Σ_{τ=t+1}^T [ ρ_F(V̂_τ) δ_{τ−1} + ε_τ ].
>
> **2. Approximately optimal policy**: Let π̂ = (π̂_1, …, π̂_T), where π̂_t : Ẑ_t → Δ(A), be a stochastic policy that satisfies
>     Supp(π̂_t(ẑ_t)) ⊆ arg max_{a_t ∈ A} Q̂_t(ẑ_t, a_t).                         (16)
> Define policy π = (π_1, …, π_T) with π_t : H_t → Δ(A) by π_t := π̂_t ∘ σ̂_t. Then, for any t, h_t, a_t,
>     |Q_t(h_t, a_t) − Q^π_t(h_t, a_t)| ≤ 2 α_t    and    |V_t(h_t) − V^π_t(h_t)| ≤ 2 α_t.     (17)

Here ρ_F(f) := inf{ρ > 0 : ρ^{−1} f ∈ F} is the Minkowski functional: for TV, ρ_F(f) = ½·span(f); for Kantorovich, ρ_F(f) = ||f||_Lip; for MMD, ρ_F(f) = ||f||_H (p. 14).

**Assumptions enumerated**:
1. Banach-space AIS codomain {Ẑ_t} (no further topology assumed for finite horizon).
2. Function class F for the IPM d_F is fixed (typically TV, Kantorovich, BL, or MMD).
3. (AP1) ε_t-accurate reward prediction uniformly over history, action.
4. (AP2) δ_t-accurate self-transition in IPM sense.
5. Either deterministic σ̂_t (Def 7) or its stochastic version (Def 14, Theorem 15).
6. The Minkowski functional ρ_F(V̂_t) is finite — implicit when F captures the regularity of V̂ (e.g. V̂_t bounded for TV; V̂_t Lipschitz for Kantorovich).

**What is bounded**: The performance gap between the optimal history-dependent policy V_t(h_t) and the AIS-based policy V^π_t(h_t), bounded by 2α_t; and the mismatch between the exact optimal value V_t(h_t) and the AIS-model-optimal value V̂_t(σ̂_t(h_t)), bounded by α_t.

**Comparison to exact information state (Theorem 5)**: Theorem 5 shows Q_t(h_t, a_t) = Q̄_t(σ_t(h_t), a_t) exactly and the information-state policy is *exactly* optimal. Theorem 9 is its ε,δ-perturbation: at ε = δ = 0, α_t = 0 and Theorem 9 recovers Theorem 5 (Corollary 10, p. 18). The degradation is additive and summed over the horizon with weights ρ_F(V̂_τ) that encode the regularity of the approximate value function.

## Theorem 27 — infinite-horizon, time-homogeneous AIS (the one Lambrechts actually uses)

**Verbatim statement (p. 33):**
> **Theorem 27.** Suppose ({σ̂_t}_{t≥1}, P̂, r̂) is a time-homogeneous (ε, δ)-AIS generator. Consider the fixed-point equation (46), which we rewrite as follows:
>
> Q̂(ẑ, a) := r̂(ẑ, a) + γ ∫_Ẑ V̂(ẑ') P̂(dẑ' | ẑ, a)                    (47a)
> V̂(ẑ) := max_{a ∈ A} Q̂(ẑ, a)                                           (47b)
>
> Let V̂^* denote the fixed point of (47) and Q̂^* the corresponding action-value function. Then:
>
> **1. Value function approximation**: For any t, h_t, a_t,
>     |Q_t(h_t, a_t) − Q̂^*(σ̂_t(h_t), a_t)| ≤ α    and    |V_t(h_t) − V̂^*(σ̂_t(h_t))| ≤ α,
> where
>     α = (ε + γ ρ_F(V̂^*) δ) / (1 − γ).
>
> **2. Approximately optimal policy**: Let π̂^* : Ẑ → Δ(A) satisfy Supp(π̂^*(ẑ)) ⊆ arg max_a Q̂^*(ẑ, a). Define π = (π_1, π_2, …) with π_t := π̂^* ∘ σ̂_t. Then
>     |V_t(h_t) − V^π_t(h_t)| ≤ 2α   and   |Q_t(h_t, a_t) − Q^π_t(h_t, a_t)| ≤ 2α.

**Additional assumption (Assumption 1)**: The reward process {R_t} is uniformly bounded, R_t ∈ [R_min, R_max]. This is mild and implies the limsup in J(π) is well-defined (p. 29).

**Proof idea**: Apply Theorem 9 to a truncated finite-horizon-T problem, use Proposition 23 (bounds γ^{T−t} R_{max/min}/(1−γ)), take T → ∞ using Banach fixed point (46) and continuity of ρ_F. The key inequality α = (ε + γ ρ_F(V̂^*) δ)/(1−γ) is the geometric-series sum of per-step error.

## Proposition 4 — equivalence of two definitions of information state

**Verbatim statement (p. 7):**
> **Proposition 4.** (P2a) and (P2b) imply (P2).

**Proof sketch** (verbatim, paper p. 7):
> For any Borel subset D of Z_{t+1},
> P(Z_{t+1} ∈ D | H_t = h_t, A_t = a_t)
>   (a) = Σ_{y_t ∈ Y} P(Y_t = y_t, Z_{t+1} ∈ D | H_t, A_t)
>   (b) = Σ_{y_t} 1{ϕ_t(σ_t(h_t), y_t, a_t) ∈ D} · P(Y_t = y_t | H_t, A_t)
>   (c) = Σ_{y_t} 1{ϕ_t(σ_t(h_t), y_t, a_t) ∈ D} · P(Y_t = y_t | Z_t = σ_t(h_t), A_t = a_t)
>   (d) = P(Z_{t+1} ∈ D | Z_t = σ_t(h_t), A_t = a_t).
> (a) law of total probability; (b) by (P2a); (c) by (P2b); (d) law of total probability.

Proposition 8 is the analogous statement for AIS: (AP2a) + (AP2b) with the observation-IPM bound d_F(μ^y_t, ν^y_t) ≤ δ/κ_F(ϕ̂_t) imply (AP2). This is the *recurrent-update* form of AIS that matches encoder-decoder architectures (RNN / transformer state) and that Lambrechts 2024 exploits — their "informed world model" learns ϕ̂ (transition) and a decoder for (AP2b), then inherits (AP2) by Proposition 8.

## Other results relevant to us

- **Theorem 13 (approximate policy evaluation, p. 21)**: For any policy π̂^# defined on Ẑ, the lift π^# = π̂^# ∘ σ̂ has |V^{π^#}_t(h_t) − V̂^{π̂^#}_t(σ̂_t(h_t))| ≤ α^#_t with the same geometric-series structure. Use: bounding the sim-to-real gap for a fixed BC policy.
- **Theorem 15 (stochastic AIS, p. 22)**: Same bound α_t, with σ̂^s_t : H_t → Δ(Ẑ_t), useful when the encoder is a probabilistic model.
- **Theorem 17, Definition 18, Corollary 19 (action compression, p. 24–26)**: Extension when actions are quantised via ψ : A → Â — explicit (ε, δ)-action-quantiser with additional error terms. Relevant if our cross-embodiment setting involves an action abstraction map.
- **Corollary 21 (observation compression, p. 28)**: (ε_t, δ_t)-observation-compression AIS absorbs observation pre-processing into the AIS bound. *Most relevant for cross-embodiment if we model one embodiment's observations as a compression of another's.*
- **Theorem 31 (common-information AIS for Dec-POMDPs, Sec 5)**: Multi-agent version of Theorem 9. Not directly used by us.

## Composition with our project (Theorem 1 — Transfer Identifiability)

Our planned Theorem 1 chains three results:

**1. Sufficient-statistic-for-control piece (currently Lambrechts 2024 Thm 1 → reduces to Subramanian Theorem 27 / Proposition 8).**

Subramanian's role: Given an encoder σ̂ : H → Ẑ trained to achieve (AP1) ε-reward-matching and (AP2b) δ-observation-matching on a source POMDP, Theorem 27 guarantees the induced AIS policy π̂^* ∘ σ̂ is (2α)-optimal with α = (ε + γ ρ_F(V̂^*) δ)/(1 − γ) *on the same POMDP*.

**Verified composition pieces**:
- Yes: Lambrechts 2024's "informed POMDP" world-model training objective directly targets (AP1)+(AP2b). Proposition 8 then closes (AP2) and Theorem 27 gives the value bound. This is rigorous.
- Yes: ε and δ are estimable from data (Sriperumbudur 2012 for IPM estimation; standard BC loss for ε). So the bound is an *a posteriori* computable guarantee given a trained encoder.

**Unverified / potential gaps for cross-embodiment**:
1. **Single-POMDP scope**: Theorems 9 and 27 are stated for a *single* input-output system. They say nothing about a second, distinct POMDP (target embodiment). Composing across domains requires an additional step — e.g., a bound on d_F(μ^src_t, μ^tgt_t) for the target transition kernel, plus an argument that the encoder σ̂ learned on source satisfies (AP1)+(AP2b) on the target with inflated ε_tgt, δ_tgt. Subramanian does not provide this; we must add it.
2. **ρ_F(V̂^*) finite**: For Kantorovich, ρ_F(V̂^*) = ||V̂^*||_Lip. Without a Lipschitz-reward assumption this could blow up. Subramanian cites Hinderer 2005 / Rachelson-Lagoudakis 2010 for bounds on ||V̂||_Lip but does not state explicit Lipschitz-reward requirements in the main theorem — this is hidden in ρ_F. Our Theorem 1 needs to either (a) use TV (with ρ_F(V) = ½·span(V), trivially bounded) accepting coarser bound, or (b) assume Lipschitz rewards and use Kantorovich.
3. **No identifiability content**: Subramanian's AIS is a *sufficient statistic for control*, not a *unique* minimal sufficient statistic. Two different AIS can both satisfy (AP1)+(AP2) with the same ε, δ and differ arbitrarily as functions of history. Our identifiability claim must add a *minimality* argument (e.g., bisimulation reduction, or a non-trivial latent-variable identifiability theorem like Khemakhem 2020 / Hyvarinen-Sasaki-Turner 2019 / Yao 2024). Subramanian alone does not give identifiability.
4. **BC error → (AP1) conversion**: Foster 2024 bounds policy-gap in BC with expert-imitation loss. Converting a BC loss into an (AP1) ε requires either (a) BC loss implies the representation supports accurate value prediction, or (b) an auxiliary reward-prediction head. This conversion is nontrivial and not supplied by Subramanian.

**Composition recipe (draft)**:
1. Train encoder σ̂ on source POMDP with reward head r̂ and observation-prediction head to get (AP1)+(AP2b) with ε_s, δ_s.
2. Show (under distribution-shift assumptions) that σ̂ satisfies (AP1)+(AP2b) on target with ε_t ≤ ε_s + Δε, δ_t ≤ δ_s + Δδ where Δε, Δδ come from the cross-embodiment gap.
3. Apply Theorem 27 on target with (ε_t, δ_t) to get 2α_t policy-regret.
4. Combine with Foster 2024 BC bound to control the policy-instantiation error.
5. Add minimality/identifiability argument (separate — requires Khemakhem/Hyvarinen-type result).

## What the theorem CANNOT do

1. **Does not give uniqueness / identifiability of the AIS.** Multiple functions σ̂ can satisfy (AP1)+(AP2) with the same (ε, δ). If identifiability matters (and for cross-embodiment transfer it does), a separate argument is needed.
2. **Does not handle domain transfer**. Everything is within a single input-output system with fixed f_t, r_t, P on W. No bound relates AIS performance across two distinct POMDPs.
3. **Does not bound BC error directly**. (AP1) requires reward prediction, not action prediction. If we only have expert demonstrations, we need to either add a reward head or use an auxiliary result.
4. **The bound scales with horizon in finite case, with 1/(1−γ) in infinite case**. Not exponential, but can still be loose. The Kantorovich-metric version trades tightness for computability.
5. **ρ_F(V̂^*) can be large / infinite** if V̂^* is not in the span of F (e.g., non-Lipschitz V̂ with Kantorovich F). The paper acknowledges this (p. 19) and references external Lipschitz-continuity results.
6. **Assumes finite action space**; continuous actions require Hernández-Lerma-style measurable-selection conditions (p. 29, Sec 4.1).
7. **Requires bounded reward** (Assumption 1) — standard but worth noting.
8. **Does not speak to sample complexity** of learning (ε, δ). The bound is structural; estimating d_F from samples uses Sriperumbudur 2012 and is orthogonal.

## Limitations the authors acknowledge

Explicitly discussed (Sec 2.5, Sec 3.8, Sec 4.1, Sec 8 Conclusion):

- "We do not pursue the question of existence in this paper." — whether a non-trivial AIS exists for a given model is not addressed (Sec 2.4, p. 9).
- "A time-homogeneous information state may not exist for all partially observed models and it is important to understand conditions under which such an information state exists. However, we do not pursue that direction in this paper." (Sec 4.3, p. 31)
- Bisimulation-metric approaches give similar (ε, δ)-representations but are defined as fixed points of a specific semi-metric, whereas AIS is defined by the two properties directly — the two are complementary but not identical (Sec 3.8).
- Experiments (Sec 7) confirm AIS-PORL beats a PPO+GRU baseline on CheeseMaze, LongCartPole, and a high-dimensional grid-world, but authors note they tested only policy-gradient; extension to DQN-family and Dyna-style model-based RL is left open (Sec 8).
- "This paper restricted attention to the simplest classes of algorithms." (Sec 8)

## Open questions (for our project)

1. **Cross-domain AIS bound**: Can we prove an analog of Theorem 27 where (ε, δ) are measured on the *target* embodiment while σ̂ is learned on the *source*? This needs a novel bound; Subramanian is silent.
2. **Latent identifiability**: Can we compose Subramanian (sufficient-statistic-for-control) with a latent-variable identifiability theorem (Khemakhem 2020 ICA, Hyvarinen 2019, Yao 2024 TCL) to get identifiability of the representation *up to a diffeomorphism that preserves reward & dynamics*? This is the natural plug, but the composition is nontrivial.
3. **Sample complexity of IPM estimation**: To use Theorem 27 as an a-posteriori guarantee, we need finite-sample bounds on d̂_F(μ̂, ν̂). Sriperumbudur 2012 gives these for MMD; the exponential blow-up under Kantorovich in high dimension (observation space = image) is a concern. Lambrechts 2024 uses TV implicitly — we should check their handling.
4. **Tightness of α = (ε + γ ρ_F δ)/(1−γ)**: Subramanian gives the tighter form in Remark 11 using Δ^*_t(V̂_{t+1}) := sup_{h,a} | E[V̂_{t+1} | h, a] − ∫ V̂_{t+1} dP̂ | (the actual Bellman gap, not the IPM upper bound). For our cross-embodiment claim, using Δ^* directly might avoid the ρ_F blowup.
5. **Finite-action vs continuous-action**: Our robot setting is continuous. We need the extension noted in Sec 4.1 (measurable selection conditions per Hernández-Lerma). Not a showstopper but needs care.

## Key equations to reference in our Theorem 1 proof

- AIS conditions: (AP1) + (AP2) [Def 7] or (AP1) + (AP2a) + (AP2b) [Prop 8]
- Finite-horizon bound: α_t = ε_t + ρ_F(V̂_{t+1}) δ_t + α_{t+1}  [Thm 9]
- Infinite-horizon bound: α = (ε + γ ρ_F(V̂^*) δ)/(1−γ)  [Thm 27]
- Policy regret: 2α  [Thm 9 / 27 part 2]
- Minkowski functionals: ρ_F(f) = ½·span(f) (TV), ||f||_Lip (Kantorovich), ||f||_H (MMD)
