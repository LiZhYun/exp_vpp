# Theorem 1 (Transfer Identifiability) — Draft v4

**Status**: draft; addresses all 10 Codex v3 issues.
**Supersedes**: theorem_1_sketch_v3.md.
**Key changes from v3**: u = E only (no label leakage); BC input = (s_r, ẑ_task); explicit rank(L) = nk (not just count); Z_task ⊥ E | T added; shared-mixer flagged; stochastic-expert bound; explicit probability budget; complete caveat list.

---

## Generative model (v4, rigorous)

Random variables:
- $T \in \{1, \ldots, K\}$: task latent, discrete.
- $E \in \{1, \ldots, M\}$: environment, discrete, **observed at inference**.
- $Z_{\text{task}} \in \mathbb{R}^{n_t}$: continuous task representation.
- $Z_{\text{env}} \in \mathbb{R}^{n_e}$: continuous environment/style representation.
- $S \in \mathcal{S}$: observation (ego-video frame).

Generative process:
$$T \sim p(T \mid E), \quad Z_{\text{task}} \sim p(Z_{\text{task}} \mid T, E), \quad Z_{\text{env}} \sim p(Z_{\text{env}} \mid E)$$
$$S = f(Z_{\text{task}}, Z_{\text{env}}) + \eta$$

where $f$ is smooth and injective, $\eta$ has non-vanishing characteristic function.

**New structural assumptions** (resolves Codex issues #5, #7):
- **A0-a (Conditional independence)**: $Z_{\text{task}} \perp E \mid T$. The task representation's distribution depends only on $T$, not on $E$.
- **A0-b (Shared mixer)**: $f$ does not depend on $E$. Ego and robot share the same mixing function (strong assumption; can be relaxed via domain-specific mixers as a separate lemma — see Caveat 2 below).

## Assumptions

### A1 — Identifiability of $Z_{\text{task}}$ via iVAE (Codex issue #1: u = E, not (T, E))

Let $\hat g : \mathcal{S} \times \{1, \ldots, M\} \to \hat{\mathcal{Z}}$ be an encoder taking $(s, e)$ trained via iVAE ELBO on data $\{(s_i, e_i)\}$. Note: **the encoder takes $e$ as input at inference** (the environment is observable), but **does NOT take $T$ as input** (T is latent).

Under iVAE Theorem 3 conditions (listed below as A1.1-A1.4), $\hat g$ recovers $Z$ up to permutation + component-wise monotonic transformation.

**A1.1 — Conditionally exponential-family prior**: $p(Z_i \mid E = e) = \frac{Q_i(Z_i)}{\mathcal{Z}_i(e)} \exp\left(\sum_{j=1}^k T_{i,j}(Z_i) \lambda_{i,j}(e)\right)$, with order $k \ge 2$ (rules out Gaussian location-only; Codex issue #6).

**A1.2 — Diversity (Codex issue #2, #3: rank, not count)**: The matrix $\mathbf{L} \in \mathbb{R}^{(M-1) \times nk}$ with entries $L_{mj, l} = \lambda_{m+1, l}(j) - \lambda_{1, l}(j)$ has **full column rank $nk$**. In particular $M \ge nk + 1$ is necessary but **not sufficient** — rank must be verified empirically or by design.

**A1.3 — Injective mixing $f$** (A0-b above) with smooth inverse on its image.

**A1.4 — Smoothness**: $f$ and the $T_{i,j}$ are differentiable; the variational family $q_\phi(Z | s, e)$ is rich enough to contain the true posterior.

**Empirical conditioning (Codex issue #9)**: Define the probe $P(\hat g)$ = MCC of $\hat g(S, E)$ against ground-truth $Z_{\text{task}}$ on a held-out synthetic / controlled pilot dataset. Conditional on the event $\{P(\hat g) \ge \tau\}$ measured on the pilot (probability $1 - \delta_{\text{probe}}$ over pilot randomness), we have $\|\hat g(S, E) - \phi(Z_{\text{task}})\|_{L^2(P_{\text{eval}})} \le \varepsilon(\tau)$ where $P_{\text{eval}}$ is the target evaluation distribution.

### A2 — Task invariance of expert policy (Codex issue #4: include s_r)

$\pi^*(a \mid s, T) = \pi^*(a \mid s, T, E)$ for all $E \in \{H, R\}$.

This is a **standing assumption** (exogenous), not derived. The expert acts as a function of task and current state, not of embodiment. Policy class takes BOTH $s_r$ and $\hat z_{\text{task}}$ as input — not $\hat z_{\text{task}}$ alone.

### A3 — Foster 2024 BC conditions (Codex issue #8: stochastic expert)

**A3.1 (Realizability)**: the policy class $\Pi$ contains $\pi^*(\cdot | s, t)$ for all $(s, t)$.

**A3.2 (Log-loss training)**: LogLossBC objective on robot data $D_R = \{(s_r^i, \hat z_{\text{task}}^i, a_r^i)\}$.

**A3.3 (Bounded reward range)**: $\sum_h r_h \in [0, R]$ almost surely.

**A3.4 (Expert regime)**: EITHER (a) deterministic expert → Corollary 2.1 rate $\tilde O(R \log|\Pi|/n)$, OR (b) stochastic expert with variance $\sigma^2_{\pi^*}$ → Corollary 3.1 rate $\sqrt{\sigma^2_{\pi^*} \log|\Pi| / n}$.

### A4 — Coverage

$\sup_{(s, t)} p_{\text{test}}(s, t | E = R) / p_{\text{train}}(s, t | E = R) \le C_{\text{cov}} < \infty$.

### A5 — GLS on $\hat z_{\text{task}}$ (derived from A0-a + A1)

**Lemma A5-derivation**: Under A0-a ($Z_{\text{task}} \perp E | T$) and A1 ($\hat g$ recovers $Z_{\text{task}}$ up to monotonic $\phi$), we have:
$p_H(\hat g(S, E=H) | T = t) = p(\phi(Z_{\text{task}}) | T = t, E = H) = p(\phi(Z_{\text{task}}) | T = t) = p_R(\hat g(S, E=R) | T = t).$

Therefore GLS holds as a derived property, not an additional assumption. (Codex issue #5 resolved.)

**Caveat**: this requires A0-a exactly. If $Z_{\text{task}}$ depends on $E$, GLS fails. This is the load-bearing assumption.

---

## Theorem 1 (v4)

**Informal statement**: Under (A0-a, A0-b, A1 with probe $P \ge \tau$, A2, A3, A4), with probability at least $1 - \delta_{\text{conf}} - \delta_{\text{probe}}$ over the joint randomness of pilot + BC training, the cross-embodiment transfer regret of $\hat\pi_R(\cdot | s_r, \hat g(s_r, E=R))$ satisfies:

$$J_R(\pi^*) - J_R(\hat\pi_R) \le \mathcal{R}_{\text{BC}}(n_R, |\Pi|, \delta_{\text{conf}}) + C_1 L_\pi \varepsilon(\tau) + C_2 \text{BER}_R + C_3 C_{\text{cov}}$$

where $\mathcal{R}_{\text{BC}}$ is the appropriate Foster rate (deterministic: $\tilde O(R \log|\Pi|/n_R)$ per Corollary 2.1, or stochastic: $O(\sqrt{\sigma^2 \log|\Pi|/n_R})$ per Corollary 3.1), $L_\pi$ is the Lipschitz constant of $\pi^*$ in $z_{\text{task}}$, $C_1, C_2, C_3$ are explicit.

**Key property**: bound has NO raw human-robot domain gap term. All embodiment dependence absorbed into the identifiability error $\varepsilon(\tau)$ and the BER (via derived GLS from A0-a).

---

## Caveats (v4, complete list)

1. **Label leakage resolved**: u = E only. T remains latent.
2. **Shared mixer f is strong**. In reality, ego and robot have different rendering. Workaround: domain-specific mixers $f_H, f_R$ with an alignment lemma (future work).
3. **A0-a (Z_task ⊥ E | T) is the load-bearing new assumption**. Necessary for GLS to hold as a derived property. Empirically: if a task representation depends on embodiment, this fails.
4. **A1.2 diversity is rank-based, not count-based**. KM ≥ nk + 1 is prerequisite but not sufficient.
5. **iVAE is population-level; empirical A1 is conditional on a pilot probe $P(\hat g) \ge \tau$**. Finite-sample rates remain open.
6. **Foster 2024 rate depends on expert determinism**. Our claim uses whichever matches the data regime.
7. **BC input must include $s_r$**, not just $\hat z_{\text{task}}$. Otherwise unrealizability.
8. **Coverage assumption $C_{\text{cov}}$ is restrictive**. Holds for in-distribution target, not out-of-distribution.
9. **Gamella 2025 threat partially addressed** via empirical probe, but iVAE wasn't specifically tested by Gamella. An iVAE sanity-check benchmark is recommended before scaling.
10. **Probability budget**: pilot event (δ_probe) + BC event (δ_conf) via union bound.

---

## Dependency map (v4, clean)

```
Identifiability:
  iVAE Khemakhem 2020 Thm 3 (discrete u=E, exp-family prior order k≥2)
  + A0-b (shared mixer) + A1.2 (rank-nk diversity) + A1.4 (smoothness)
      │
      ▼
   A1: ẑ = φ(Z_task) up to monotonic; ε(τ) on pilot
      │
      ▼
   Lemma A5-derivation (using A0-a): GLS on ẑ → A5 derived
      │
      ▼
Sufficient statistic:
  Huang 2022 / Lambrechts 2024 (single-POMDP; cross-domain gap noted)
      │
      ▼
   A2: π* invariant to E given (s, T) — standing assumption
      │
      ▼
BC + Coverage:
  Foster 2024 Corollary 2.1 or 3.1 (depending on A3.4)
  + A4 (coverage)
      │
      ▼
  BC error term: R_BC(n_R, |Π|, δ_conf)
      │
      │
All terms combine:
      │
      ▼
  Theorem 1 transfer bound (no raw domain gap)

Lower bound (Step 6):
  Verified K=2 and K-class (c = 1/2 linear-in-Δ).
  Separation: identified-rep strictly beats marginal-invariant by Δ/2.
```

---

## Remaining open problems (post-v4)

1. **Cross-domain AIS theorem** still open. A2 is assumed, not derived. A cross-POMDP stability theorem would strengthen this.
2. **Per-domain mixer** (relaxation of A0-b). Real ego/exo have different $f$. Extension to $f_H, f_R$ with alignment would be a separate lemma.
3. **Finite-sample identifiability rates** for iVAE. Open across CRL.
4. **Diffusion-policy version of BC term**. Foster 2024 is log-loss specific.
5. **Empirical verification of A0-a** (Z_task ⊥ E | T) on real data. Required before claiming GLS on real benchmarks.

---

## Next steps

1. Codex round 2 on v4.
2. Pilot synthetic experiment: verify iVAE recovers Z_task under A0-a + A0-b + A1.2 in controlled setting.
3. LIBERO Phase A empirical: probe existing checkpoints for approximate Z_task ⊥ E | T holds.
