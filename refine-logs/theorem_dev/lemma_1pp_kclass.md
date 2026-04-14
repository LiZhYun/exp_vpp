# Lemma 1'' — K-class extension via multi-environment diversity

**Status**: DRAFT (pending Codex verification).
**Replaces**: the K>2 "open problem" remark in PROOF_PACKAGE.md.
**Strategy**: import Hyvärinen 2019's auxiliary-diversity condition, with M ≥ K environments providing K−1 independent shift vectors that span the simplex tangent space.

---

## Setup

- $K \ge 2$ task classes, $\mathcal{T} = \{1, \ldots, K\}$.
- $M$ embodiments (or environments), $\mathcal{E} = \{e_1, \ldots, e_M\}$. Source environment is $e_1 = H$ (human), target is $e_M = R$ (robot); intermediate environments may be additional human actors, sub-tasks, or different scenes.
- Class-conditionals $P(S \mid T = k)$ are **identical across all environments** (pure label shift, generalized to M environments).
- For each environment $m$, label marginal $\pi_m \in \Delta_K$ with $\pi_m(k) = P(T = k \mid E = e_m)$.
- Marginal invariance (extended): $\Phi : \mathcal{S} \to \mathcal{Z}$ satisfies $P_{e_1} \circ \Phi^{-1} = P_{e_2} \circ \Phi^{-1} = \ldots = P_{e_M} \circ \Phi^{-1}$ (same pushforward measure under every environment).

## Diversity condition

For an environment family $\{\pi_m\}_{m=1}^M$ with $M \ge K$ (Codex Issue #1: explicit), define the **shift matrix** with anchor $\pi_1$ as $V \in \mathbb{R}^{(M-1) \times K}$:
$$V_{m, k} := \pi_{m+1}(k) - \pi_1(k), \quad m = 1, \ldots, M-1, \; k = 1, \ldots, K.$$

Note: each row of $V$ sums to 0 (since each $\pi_m$ is a probability vector). So $V$ has rank at most $K - 1$ regardless of $M$ or $K$.

**Equivalent anchor-free formulation**: $\mathrm{rank}(V) = \dim \mathrm{aff}\{\pi_1, \ldots, \pi_M\}$ where $\mathrm{aff}$ denotes the affine hull. (Codex round-2 Issue #2: removed spurious "−1".) Verify: $M=1$ point → aff dim 0, V empty, rank 0; $M=2$ distinct points → aff dim 1, V has 1 nonzero row, rank 1; $M=K$ affinely independent points → aff dim $K-1$, rank $K-1$. So the rank is anchor-invariant.

**Diversity assumption** $\mathrm{(Div)}$: $M \ge K$ AND $\mathrm{rank}(V) = K - 1$.

**Why $M \ge K$ environments?** With $M = K$ and $\mathrm{rank}(V) = K - 1$, $V$ has full row rank. With $M < K$, $\mathrm{rank}(V) \le M - 1 < K - 1$, so $\mathrm{(Div)}$ is impossible and the theorem statement is ill-posed (Codex Issue #1).

**Real-world realization (Codex Issue #5: properly demoted to speculative discussion)**: In an idealized setting where multiple environments share *exactly* the same class-conditionals $P(S \mid T = k)$ but differ in label marginals, the diversity condition is empirically verifiable. **In real EgoExo4D**, scene/actor changes generally induce conditional shift in $P(S \mid T = k)$ as well, so this theorem does not directly apply. A stability theorem handling approximate (vs exact) shared class-conditionals is open.

---

## Lemma 1'' (K-class identifiability under multi-environment marginal invariance)

**Statement.** Let $K \ge 2$. Suppose:

1. (Pure label shift across $M$ environments) $P(S \mid T = k)$ is identical for all $e_m \in \mathcal{E}$.
2. (Diversity $\mathrm{Div}$) The shift matrix $V \in \mathbb{R}^{(M-1) \times K}$ has rank $K - 1$.
3. (Marginal invariance) $\Phi : \mathcal{S} \to \mathcal{Z}$ is measurable and $P_{e_m} \circ \Phi^{-1} = P_{e_1} \circ \Phi^{-1}$ for every $m \in \{2, \ldots, M\}$.

Then for every measurable $B \subseteq \mathcal{Z}$:

$$\mu_1(B) = \mu_2(B) = \cdots = \mu_K(B), \quad \text{where } \mu_k(B) := P(\Phi(S) \in B \mid T = k).$$

Equivalently, $\Phi(S)$ and $T$ are independent under each $P_{e_m}$.

**Proof.** As before, write $\mu_k(B) = P(\Phi(S) \in B \mid T = k)$, well-defined by Hypothesis 1 (does not depend on environment).

For each environment $m$:

$$P_{e_m} \circ \Phi^{-1}(B) = \sum_{k=1}^K \pi_m(k) \cdot \mu_k(B).$$

Marginal invariance (Hypothesis 3) gives, for each $m \in \{2, \ldots, M\}$:

$$\sum_{k=1}^K [\pi_m(k) - \pi_1(k)] \cdot \mu_k(B) = 0 \quad \forall B.$$

In matrix form, for any fixed measurable $B$, define $u(B) \in \mathbb{R}^K$ by $u_k(B) := \mu_k(B)$. Then:

$$V \cdot u(B) = \mathbf{0} \in \mathbb{R}^{M-1} \quad \forall B.$$

By Hypothesis 2 ($\mathrm{rank}(V) = K - 1$), the null space of $V$ is exactly **one-dimensional**. We claim it is spanned by $\mathbf{1} := (1, 1, \ldots, 1) \in \mathbb{R}^K$.

To see this: each row of $V$ sums to 0, so $V \cdot \mathbf{1} = \mathbf{0}$. Hence $\mathbf{1} \in \ker(V)$. Since $\dim(\ker V) = K - \mathrm{rank}(V) = K - (K-1) = 1$, we have $\ker(V) = \mathrm{span}(\mathbf{1})$.

Therefore $u(B) = \alpha(B) \cdot \mathbf{1}$ for some scalar $\alpha(B) \in \mathbb{R}$, i.e. $\mu_1(B) = \mu_2(B) = \cdots = \mu_K(B) = \alpha(B)$.

Since this holds for every measurable $B$, the measures $\mu_k$ are all equal: $\mu_1 = \mu_2 = \cdots = \mu_K$ as probability measures on $\mathcal{Z}$.

Equivalently, $\Phi(S) \perp T$ under each $P_{e_m}$. $\square$

---

## Lemma 2'' (K-class lower bound under multi-environment marginal invariance)

(Same as Lemma 2 from PROOF_PACKAGE.md, applied with $K \ge 2$ general.)

**Statement.** If $\Phi(S) \perp T$ under target distribution $P_{e_M}$, then for any measurable $h : \mathcal{Z} \to \{1, \ldots, K\}$:

$$\varepsilon_{e_M}(h \circ \Phi) \ge 1 - \max_{k} \pi_M(k).$$

**Proof.** Identical to Lemma 2's finite-K partition argument. $\square$

---

## Theorem (K-class general-target version) [Codex Issue #4: split from balanced corollary]

**Statement.** Fix $K \ge 2$, $M \ge K$. Suppose there exist label marginals $\pi_1, \ldots, \pi_M \in \Delta_K$ for $M$ environments and target marginal $\pi_M \in \Delta_K$ such that:
1. (Pure label shift across all $M$ environments) class-conditionals $P(S \mid T = k)$ identical across environments.
2. (Diversity $\mathrm{Div}$) the shift matrix $V \in \mathbb{R}^{(M-1) \times K}$ defined above has rank $K - 1$.
3. (Validity) all $\pi_m \in \Delta_K$ are valid probability vectors (componentwise $\ge 0$, summing to 1).

Consider the canonical contextual-bandit setup: $|\mathcal{S}| = K$, $P(S = s_k \mid T = k) = 1$, expert $\pi^*(a \mid s, t) = \mathbf{1}[a = t]$, single-step reward $r = \mathbf{1}[a = t]$, $R = 1$.

Then:

**(a)** [Oracle upper bound] An oracle comparator with input context $X = (S, T)$, trained via Foster 2024 LogLossBC on $n_R$ iid robot samples from environment $e_M$, achieves with probability $\ge 1 - \delta_{\text{conf}}$:
$$J_M(\pi^*) - J_M(\hat\pi^{\text{oracle}}) \le \frac{8 \log(2|\Pi|/\delta_{\text{conf}})}{n_R}.$$

**(b)** [Marginal-invariance lower bound — general target] Any measurable $\Phi : \mathcal{S} \to \mathcal{Z}$ satisfying multi-environment marginal invariance and any measurable $h : \mathcal{Z} \to \mathcal{A}$ satisfy:
$$\varepsilon_{e_M}(h \circ \Phi) \ge 1 - \max_k \pi_M(k).$$

## Corollary (balanced-target case)

If additionally $\pi_M = (1/K, \ldots, 1/K)$ (balanced target):

**(b')** $\varepsilon_{e_M}(h \circ \Phi) \ge 1 - 1/K = (K-1)/K$.

**(c)** [Linear-in-Δ rate] Let $\Delta := \|\pi_1 - \pi_M\|_1$. For $\Delta \in (0, 2(K-1)/K]$ (the full range of L1 distance from the centroid of $\Delta_K$):
$$\varepsilon_{e_M}(h \circ \Phi) \ge \frac{K-1}{K} \ge \frac{1}{2} \cdot \Delta.$$

The last inequality uses $(K-1)/K \ge \Delta/2 \iff \Delta \le 2(K-1)/K$, which is the maximum feasible L1 distance.

So **constant $c = 1/2$ holds for every $K$** on the regime $\Delta \in (0, 2(K-1)/K]$.

### Canonical construction (K-class), valid over the full regime $\Delta \in (0, 2(K-1)/K]$
- Target: $\pi_M = (1/K, \ldots, 1/K)$, balanced.
- Source 1 (carries the L1 shift Δ): $\pi_1 = u + (\Delta/2) \cdot d_1$ where $d_1 = e_1 - \frac{1}{K-1} \sum_{j=2}^K e_j \in \mathbb{R}^K$. This puts mass $\Delta/2$ on class 1 and removes $\Delta/(2(K-1))$ from each other class.
  - Componentwise: $\pi_1(1) = 1/K + \Delta/2$, $\pi_1(j) = 1/K - \Delta/(2(K-1))$ for $j \ne 1$.
  - $\|\pi_1 - u\|_1 = \Delta/2 + (K-1) \cdot \Delta/(2(K-1)) = \Delta$. ✓
  - Validity: $\pi_1(1) \le 1$ requires $\Delta \le 2(1 - 1/K) = 2(K-1)/K$. ✓ Componentwise nonnegative requires $1/K - \Delta/(2(K-1)) \ge 0 \iff \Delta \le 2(K-1)/K$. ✓ Same constraint, so source 1 is valid over the FULL regime.
- Auxiliary sources (provide additional independent shifts): for $j = 2, \ldots, K-1$, choose $\pi_j = u + \varepsilon \cdot (e_j - e_K)$ for small $\varepsilon \in (0, 1/K)$.
  - These give $\pi_j \in \Delta_K$ for any small $\varepsilon$.

**Verify $\mathrm{(Div)}$ for K = 3, M = 3**:
- $\pi_1 = (1/3 + \Delta/2, 1/3 - \Delta/4, 1/3 - \Delta/4)$.
- $\pi_2 = (1/3, 1/3 + \varepsilon, 1/3 - \varepsilon)$.
- $\pi_M = (1/3, 1/3, 1/3)$.
- Shift matrix with anchor $\pi_1$:
$$V = \begin{pmatrix} \pi_2 - \pi_1 \\ \pi_M - \pi_1 \end{pmatrix} = \begin{pmatrix} -\Delta/2 & \varepsilon + \Delta/4 & -\varepsilon + \Delta/4 \\ -\Delta/2 & \Delta/4 & \Delta/4 \end{pmatrix}.$$
- Rank verification via $2 \times 2$ minor (Codex round-2 Issue #5: corrected — "different first entries" was wrong, both are $-\Delta/2$). The $2 \times 2$ minor on columns 1 and 2:
$$\det \begin{pmatrix} -\Delta/2 & \varepsilon + \Delta/4 \\ -\Delta/2 & \Delta/4 \end{pmatrix} = (-\Delta/2)(\Delta/4) - (-\Delta/2)(\varepsilon + \Delta/4) = -\frac{\Delta^2}{8} + \frac{\Delta^2}{8} + \frac{\Delta\varepsilon}{2} = \frac{\Delta\varepsilon}{2} \ne 0$$
for $\Delta > 0, \varepsilon > 0$. Hence $\mathrm{rank}(V) = 2 = K - 1$. ✓
- Componentwise validity: $\pi_1(j) \ge 0$ for all $j$ iff $\Delta \le 4/3 = 2(K-1)/K$ (for $K=3$). ✓ over the full regime.

**General K rank verification (Codex round-2 Issue #3)**: For arbitrary $K$, $M = K$, with $\pi_1 = u + (\Delta/2) d_1$ and $\pi_j = u + \varepsilon(e_j - e_K)$ for $j = 2, \ldots, K-1$, and $\pi_M = u$:

Define $r_j := \pi_j - \pi_1$ for $j \in \{2, \ldots, K-1, M\}$:
- $r_M = \pi_M - \pi_1 = -(\Delta/2) d_1$ (nonzero, has first coordinate $-\Delta/2$).
- $r_j = \pi_j - \pi_1 = -(\Delta/2) d_1 + \varepsilon(e_j - e_K) = r_M + \varepsilon(e_j - e_K)$.

So $r_j - r_M = \varepsilon(e_j - e_K)$ for $j = 2, \ldots, K-1$. These are $K - 2$ vectors, all with zero first coordinate, that span the $(K-2)$-dimensional subspace of vectors orthogonal to $e_1$ in the hyperplane $\{x : x_1 = 0, \sum x_i = 0\}$.

Adding $r_M$ (which has nonzero first coordinate $-\Delta/2$): the span $\{r_M, r_2 - r_M, \ldots, r_{K-1} - r_M\}$ has dimension $K - 1$ (since $r_M$ is independent from the $K - 2$ zero-first-coord vectors).

Therefore $\mathrm{span}\{r_2, \ldots, r_{K-1}, r_M\} = \mathrm{span}\{r_M, r_2 - r_M, \ldots, r_{K-1} - r_M\}$ has dimension $K - 1$. $\square$

(For $M > K$, simply duplicate environments — the rank only depends on the affine hull, not the multiplicity. So WLOG $M = K$.)

This corrected construction is valid over the full regime $\Delta \in (0, 2(K-1)/K]$.

### Proofs

**Proof of (a).** Foster 2024 Corollary 2.1 with $H = 1$, $R = 1$, oracle context $X = (S, T)$. Same as PROOF_PACKAGE.md K=2 case. $\square$

**Proof of (b) — general target (Codex round-2 Issue #1: corrected to NOT collapse to balanced).** Verify Hypotheses 1, 2, 3 of Lemma 1'':
- 1: by construction.
- 2 (diversity): verified by the rank-$(K-1)$ choice of $\pi_1, \ldots, \pi_{M-1}$.
- 3 (marginal invariance): standing hypothesis of part (b); the bound is conditional on this property holding.

Apply Lemma 1'' to conclude $\Phi(S) \perp T$ under $P_{e_M}$. Apply Lemma 2'' to conclude
$$\varepsilon_{e_M}(h \circ \Phi) \ge 1 - \max_k \pi_M(k). \quad \square$$

**Proof of (b').** Specialize (b) to balanced target $\pi_M = (1/K, \ldots, 1/K)$. Then $\max_k \pi_M(k) = 1/K$, giving $\varepsilon_{e_M} \ge 1 - 1/K = (K-1)/K$. $\square$

**Proof of (c) — corrected algebra (Codex round-2 Issue #4).** From (b'), $\varepsilon \ge (K-1)/K$. The L1 distance constraint $\Delta \le 2(K-1)/K$ (max L1 distance from $u$ in $\Delta_K$) gives:
$$\frac{\Delta}{2} \le \frac{1}{2} \cdot \frac{2(K-1)}{K} = \frac{K-1}{K} \le \varepsilon. \quad \square$$

The chain reads: $\Delta/2 \le (K-1)/K \le \varepsilon$, so $\varepsilon \ge \Delta/2$, giving constant $c = 1/2$.

---

## What's gained over K = 2

| | K = 2 (PROOF_PACKAGE.md) | K-class Lemma 1'' (this draft) |
|---|---|---|
| Number of environments needed | M = 2 (source + target) | M ≥ K environments |
| Lower bound on ε | 1/2 (balanced target) | 1 − 1/K (balanced target) |
| Linear constant on Δ ∈ (0, 2(K-1)/K] | 1/2 | 1/2 (same!) |
| Maximum Δ for balanced target | 1 | 2(K-1)/K → 2 as K → ∞ |
| Hardness of construction | Trivial (2 env) | Requires K diverse environments |
| Real-data realizability | EgoExo4D 2 views (idealized; conditional shift gap remains) | Speculative / approximate only — exact theorem requires shared class-conditionals which real EgoExo4D violates |

**Observation**: the linear constant $c = 1/2$ is preserved across all K. The bound becomes stronger (closer to 1) as K grows. This makes the K-class result interesting and not just a generalization.

## Open issues

1. **Verifying the diversity condition empirically**. For real EgoExo4D, we'd estimate $V$ from sample-based label-marginal estimates and check $\mathrm{rank} \approx K - 1$.

2. **Pseudo-diversity** (when $V$ has rank $K - 1$ but is poorly conditioned). The qualitative theorem still holds but the empirical recovery degrades. A finite-sample analysis would refine this.

3. **Connection to iVAE diversity condition**. Hyvärinen 2019's "$2n + 1$ distinct values" diversity is much weaker than rank-$(K-1)$ for the specific multinomial case. Need to check exact relationship.

4. **The construction needs M ≥ K environments**. If M < K, only weaker block-identifiability applies. For M = 2 (just source-target), this collapses to K = 2.

## Codex verification status

Pending. Will be submitted in next round following PROOF_PACKAGE.md verification template.
