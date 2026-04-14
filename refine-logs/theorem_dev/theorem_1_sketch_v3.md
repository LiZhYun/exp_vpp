# Theorem 1 (Transfer Identifiability) — Draft v3 (iVAE pivot)

**Status**: draft, pending Codex verification.
**Supersedes**: theorem_1_sketch_v2.md.
**Key change**: identifiability ingredient pivoted from Yao 2024 (multi-view, fails on discrete T per Daunhawer 2023 Fig 5c) → Khemakhem 2020 iVAE (works on discrete auxiliary u).

---

## What's new in v3

### The discrete-T problem from v2 (now resolved)

v2 used Yao 2024's multi-view identifiability. But Daunhawer 2023 Appendix B.2 Figure 5c shows **InfoNCE-based contrastive learning fails on discrete content with few classes** — style leaks into the encoder. Since we committed to **discrete T** for Combes 2020 GLS to apply, v2's identifiability ingredient is structurally broken.

### iVAE resolution

Khemakhem et al. AISTATS 2020 (iVAE) gives identifiability up to permutation + component-wise nonlinearity under a **conditionally exponential-family prior** `p(z|u)` with **discrete auxiliary u**. This is exactly our setting: z is the continuous task representation, u is the discrete task label.

The diversity condition is weaker: we need `nk + 1` distinct values of u, where n = dim(z) and k = order of sufficient statistics. For K-class tasks with K ≥ nk + 1, the diversity holds automatically.

### Composition with our K-class lower bound

Our Lemma 1'' (verified) uses M ≥ K environments for the lower bound. For v3's upper bound, we use K distinct task-label values + optionally environment labels for additional diversity.

**Combined auxiliary**: `u = (T, E)` where T ∈ {1,..K} is task and E ∈ {1,..M} is environment. Gives `KM` distinct values, far exceeding any diversity requirement.

---

## Formal setup

### Data generating process

$(S, T, E)$ random variables:
- $T$: task latent, discrete $\{1, \ldots, K\}$.
- $E$: embodiment/environment, discrete $\{1, \ldots, M\}$ with $M \ge K$.
- $S$: observation (ego-video frame / pretrained features), continuous $\mathcal{S} \subseteq \mathbb{R}^d$.

Generative model:
$$Z = g^*(T, E) + \eta_Z \quad \text{(latent task representation + embodiment/env factor)}$$
$$S = f^*(Z) + \eta_S \quad \text{(observation via injective mixing)}$$

where:
- $Z = (Z_{\text{task}}, Z_{\text{env}}) \in \mathbb{R}^n$.
- $g^*$ embeds (task, env) into a continuous latent space.
- $f^*$ is a smooth injective mixing function.
- $\eta_Z, \eta_S$ are noise with non-vanishing characteristic functions.

**Prior structure** (iVAE conditionally factorial exponential family):

$$p(Z_i \mid u = (T, E)) = \frac{Q_i(Z_i)}{\mathcal{Z}_i(u)} \exp\left(\sum_{j=1}^k T_{i,j}(Z_i) \cdot \lambda_{i,j}(u)\right)$$

where $Q_i$ is the base measure, $T_{i,j}$ are differentiable linearly-independent sufficient statistics (order $k$), $\lambda_{i,j}$ are natural parameters depending on $u$.

For $k = 2$ (e.g., Gaussian with u-dependent mean and variance), the diversity condition requires $2n + 1$ distinct values of $u$.

### Assumptions

**A1 — iVAE identifiability of $Z_{\text{task}}$ conditional on auxiliary probing** (v3 pivot).

Let $\hat g : \mathcal{S} \to \hat{\mathcal{Z}}$ be an encoder trained via the iVAE ELBO on data $\{(s_i, u_i = (T_i, E_i))\}$. Define the probe $P(\hat g) \in [0, 1]$ as Mean Correlation Coefficient between recovered $\hat Z_{\text{task}}$ and true $Z_{\text{task}}$ on a held-out set where ground truth is available (e.g., synthetic or controlled pilot).

Assume: conditional on $P(\hat g) \ge \tau$ for some $\tau \in (0, 1]$, $\|\hat g(S) - \phi(Z_{\text{task}})\|_{L^2(P)} \le \varepsilon(\tau)$ for a monotonically decreasing $\varepsilon$ and some monotonic $\phi$ (the identifiability equivalence class from Khemakhem 2020 Theorem 3).

**This is empirically conditional** — we don't claim identifiability a priori (which Gamella 2025 showed fails on real data). We claim: IF the probe passes, THEN the bound holds.

**A2 — Task invariance of expert** (unchanged from v2). $\pi^*(a | s, T, E) = \pi^*(a | s, T)$.

**A3 — Log-loss BC realizability (Foster 2024)** (unchanged). $\pi^* \in \Pi$, log-loss training.

**A4 — Bounded cumulative reward** (unchanged). $\sum_h r_h \in [0, R]$.

**A5 — Coverage** (unchanged). Training covers test distribution.

**A6 — GLS on $\hat Z_{\text{task}}$** (unchanged from v2). $p_H(\hat g(S) | T = t) = p_R(\hat g(S) | T = t)$ for all $t$.

**A7 — iVAE diversity condition** (NEW in v3, replaces Yao 2024's multi-view structure).

The auxiliary variable $u = (T, E)$ takes at least $nk + 1$ distinct values with full-rank difference matrix (Khemakhem 2020 Assumption iv):
$$\mathbf{L} = [\lambda(u_j) - \lambda(u_0)]_{j=1}^{nk}, \quad \mathrm{rank}(\mathbf{L}) = nk.$$

For $K$ discrete tasks × $M$ discrete environments, $|u| = KM$. Diversity holds when $KM \ge nk + 1$, which is easy to satisfy with modest $n$ and $k = 1$ or $2$.

**Important**: Khemakhem 2020 Theorem 2 shows Gaussian with only mean-shift (k=1, $T(z)=z$, Gaussian base) CANNOT satisfy variability. We must use $k \ge 2$ (mean + variance, or non-Gaussian base with non-identity sufficient statistics).

---

## Theorem 1 (v3, informal)

Under (A1, A2, A3, A4, A5, A6, A7), the log-loss BC policy $\hat\pi_R$ trained on $(\hat g(S_r), a_r)$ from the robot embodiment, evaluated on target distribution, satisfies with probability $\ge 1 - \delta_{\text{conf}}$:

$$\boxed{J_R(\pi^*) - J_R(\hat\pi_R) \le \frac{8R \log(2|\Pi|/\delta_{\text{conf}})}{n_R} + C_1 L_\pi \varepsilon(\tau) + C_2 \cdot \text{BER}_{\mathcal{D}_R}(\hat\pi_R) + C_3 C_{\text{cov}}}$$

where $\varepsilon(\tau)$ comes from A1 (empirically probe-verified), and all other terms are as in v2. The bound has **no raw $(p_H, p_R)$ domain-gap term**.

## What's changed from v2

| Ingredient | v2 | v3 |
|---|---|---|
| Identifiability | Yao 2024 multi-view CRL | Khemakhem 2020 iVAE |
| Auxiliary variable | ego-exo pairing + (task, actor, scene) | discrete (task, env) with conditional exp-family prior |
| Discrete-T compatibility | ❌ Fails per Daunhawer 2023 Fig 5c | ✅ iVAE works on discrete u |
| Diversity condition | rank(V) = K-1 with M ≥ K | nk+1 distinct u values with invertible Jacobian |
| BC ingredient | Foster 2024 LogLossBC | (unchanged) |
| GLS | Combes 2020 | (unchanged) |
| A2 (task invariance) | strong assumption; Subramanian single-POMDP gap noted | (unchanged; cross-domain AIS theorem still pending) |
| Step 6 lower bound | K=2 proven | K=2 + K-class both proven (lemma_1pp_kclass.md) |

---

## How v3 composes with Step 6

Step 6 (K=2 and K-class) is the **lower bound** side of the theorem:
- Under marginal invariance ($p_H(\Phi(S)) = p_R(\Phi(S))$) with multi-environment diversity, $\varepsilon_T \ge \Delta/2$.
- Theorem 1 v3 is the **upper bound** side: under A1-A7, transfer error is bounded by explicit terms that sum to $O(\varepsilon(\tau) + \log|\Pi|/n)$.

Together: an identifiable-representation method (Theorem 1 v3) strictly beats any marginal-invariant method (Step 6 lower bound) by a margin of at least $\Delta/2$ when $\Delta \in (0, 1]$ (K=2) or $\Delta \in (0, 2(K-1)/K]$ (K-class).

---

## Critical caveats (v3-specific)

### Caveat 1 — iVAE conditional independence assumption

Khemakhem 2020 requires $p(Z_i | u)$ to **factorize** conditionally on $u$: $p(Z|u) = \prod_i p(Z_i | u)$.

In real ego-video, latents $Z_i$ may remain correlated given the task label alone. To break correlations we need rich-enough $u$ — hence our choice $u = (T, E)$ exploiting both task and environment diversity.

**Practical mitigation**: empirical probe $P(\hat g)$ naturally detects cond-ind failures — MCC won't be high if the conditional factorization is violated.

### Caveat 2 — Gaussian location-only degeneracy

Khemakhem Theorem 2: if $k = 1$, $T_i(z) = z$, and $Q_i$ is standard Gaussian (location-only), the linear indeterminacy $A$ cannot be reduced to a permutation.

**Mitigation**: use $k \ge 2$ sufficient statistics OR non-identity $T_{i,j}$ OR non-Gaussian base. For our implementation: use Gaussian with u-conditional variance (adds second-order statistic), hence $k = 2$.

### Caveat 3 — iVAE is asymptotic only

Khemakhem 2020 gives population-level identifiability; no finite-sample rate.

**Mitigation**: empirically-conditional A1 uses $\varepsilon(\tau)$ from a probe on held-out data, not an asymptotic claim. This is honest and robust to Gamella 2025-style failures.

### Caveat 4 — Gamella 2025 threat remains partial

Gamella 2025 tested multi-view CRL (Yao 2024c), Contrastive CRL (Buchholz 2023), CITRIS. They did NOT test iVAE directly, so v3's ingredient is less-tested on the Gamella benchmark.

**Mitigation**: propose an iVAE-specific sanity check: generate synthetic data matching iVAE's assumptions exactly, verify MCC → 1 at infinite data. Then stress-test by gradually violating the assumptions and track MCC.

### Caveat 5 — Subramanian/Lambrechts single-POMDP remains unresolved

A2 (task invariance of expert) requires sufficient-statistic-for-control to hold cross-embodiment. Subramanian/Lambrechts only give this within a single POMDP.

**Mitigation for v3**: state A2 as a standing assumption (not derived). Note explicitly that a cross-domain AIS theorem would strengthen A2 to something derived from mild data assumptions, but is deferred to future work.

---

## Dependency graph (v3)

```
Identifiability ingredient:
  Khemakhem 2020 iVAE (discrete u works)
      │
      ▼
   A1 empirically-conditional
  (probe-verified ε(τ))
      │
      │
Sufficient-statistic ingredient:       │
  Huang 2022 / Lambrechts 2024  ──► A2 (task invariance, standing assumption)
  (single-POMDP; Subramanian base)     │
      │                                │
      │                                │
BC ingredient:                         │
  Foster 2024 LogLossBC  ──────────► A3 + A4 (BC error term)
      │
      │
Conditional shift ingredient:          │
  Combes 2020 GLS  ────────────────► A6 (GLS on ẑ_task)
      │                                │
      │                                │
Diversity ingredient:                  │
  K-class (Lemma 1'' verified)  ─► A7 (nk+1 distinct u via K·M ≥ nk+1)
      │                                │
      │                                ▼
      ▼                        Theorem 1 v3
   Step 6 lower bound             (upper bound)
   (verified K=2 and K-class)          │
      │                                ▼
      └────────── strict separation ──► c = 1/2 linear-in-Δ gap
```

## What's still open after v3

1. **Cross-domain AIS theorem**: strengthening A2. Requires new theoretical work.
2. **Empirical A1 probe** calibration on real ego-video (pilot experiment needed).
3. **iVAE sanity-check benchmark** (respond to Gamella 2025).
4. **Diffusion-policy version** of the BC term.
5. **Finite-sample rate for iVAE** (open across the whole CRL field).

---

## Next steps

1. Codex round 1 review of this v3 draft (adversarial).
2. If PASS: proceed to Theorem 1 v3 experiment plan + LIBERO phase A integration.
3. If NEEDS_REVISION: iterate.
