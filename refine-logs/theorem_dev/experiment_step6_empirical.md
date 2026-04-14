# Experiment Plan — Empirical Verification of Step 6 + K-class Extension

**Date**: 2026-04-13
**Goal**: produce the **killer figure** that empirically validates the K=2 and K-class theoretical bounds for an ICML 2027 oral submission.
**Compute**: local 4070 12GB sufficient (synthetic experiment, small models).
**Timeline**: ~3 days (1 day code, 1 day runs, 1 day plotting + writeup).

---

## The killer figure (what the paper will show)

**Title**: *"Marginal-invariant methods empirically achieve our theoretical lower bound."*

**Layout**:
- X-axis: $\Delta = \|\pi_S - \pi_T\|_1 \in (0, 2(K-1)/K]$
- Y-axis: $\varepsilon_T$ (target classification error)
- One subplot per $K \in \{2, 3, 5, 10\}$
- Curves:
  - **Theoretical lower bound** (dashed black): $\varepsilon_T \ge \Delta/2$ for $\Delta \le 2(K-1)/K$
  - **Theoretical max** (dashed grey): $\varepsilon_T = 1 - 1/K$ (constant)
  - **Marginal-invariant baselines** (solid red shades): DANN, IRM, CDAN — should lie ABOVE the theoretical lower bound (ideally close to $1 - 1/K$)
  - **Oracle** (solid green): trained with true $T$ as input — should lie at $O(1/n_R) \approx 0$
  - **GLS-compliant** (solid blue): trained with identified $\hat z_{\text{task}}$ — should lie at $O(\varepsilon)$ where $\varepsilon$ is the identification error
- Confidence intervals: 5 seeds per point.

**Expected outcome**: empirical points cluster between the two theoretical lines, validating the theorem with **tight constants**.

---

## Phase 1 — Synthetic data generation

Implement the canonical construction from `lemma_1pp_kclass.md`:

```python
# pseudocode
def generate_data(K, M, Delta, eps, n_per_env, seed):
    """
    Returns: list of (S, T) datasets, one per environment.
    Class-conditionals: P(S = s_k | T = k) = 1 (deterministic, disjoint).
    Label marginals: balanced target + canonical sources.
    """
    # Source 1: pi_1 = u + (Delta/2) * d_1 where d_1 = e_1 - (1/(K-1)) sum e_j (j>=2)
    pi_1 = np.full(K, 1/K)
    pi_1[0] += Delta / 2
    pi_1[1:] -= Delta / (2 * (K - 1))
    assert pi_1.min() >= 0, f"pi_1 invalid for Delta={Delta}, K={K}"
    
    # Auxiliary sources: pi_j = u + eps * (e_j - e_K), j = 2, ..., K-1
    sources = [pi_1]
    for j in range(2, K):  # j = 2, ..., K-1 (zero-indexed: 1, ..., K-2)
        pi_j = np.full(K, 1/K)
        pi_j[j-1] += eps  # e_j is 1-indexed
        pi_j[K-1] -= eps
        sources.append(pi_j)
    
    # Target: balanced
    pi_M = np.full(K, 1/K)
    
    # Sample data per environment
    datasets = []
    rng = np.random.default_rng(seed)
    for pi in sources + [pi_M]:
        T = rng.choice(K, size=n_per_env, p=pi)
        S = T  # deterministic disjoint class-conditionals
        datasets.append({"S": S, "T": T})
    
    return datasets
```

## Phase 2 — Method implementations

### Method 1: Oracle
```python
class OracleClassifier(nn.Module):
    def __init__(self, K):
        # Input: (s, t). Output: predicted action.
        # Trivial: copy t to action (since pi*(a|s,t) = 1[a=t])
    def forward(self, s, t):
        return F.one_hot(t, K)  # always picks correct class
```

### Method 2: GLS-compliant (uses identified ẑ_task = T)
```python
class GLSPredictor(nn.Module):
    # In our deterministic-disjoint construction, T = unique inverse of S.
    # So we just learn h(S) = T via LogLossBC on robot data.
    # Foster 2024 bound applies.
    def __init__(self, K):
        self.head = nn.Linear(K, K)  # one-hot S → logits
    def forward(self, s_onehot):
        return self.head(s_onehot)
```

### Method 3: Marginal-invariant via DANN (Domain-Adversarial Neural Network)
```python
class DANN(nn.Module):
    def __init__(self, K, M, hidden=64):
        self.encoder = nn.Sequential(
            nn.Linear(K, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.task_head = nn.Linear(hidden, K)
        self.domain_head = nn.Linear(hidden, M)  # adversarial, with GRL
    def forward(self, s_onehot):
        z = self.encoder(s_onehot)
        return self.task_head(z), self.domain_head(GradReverseLayer(z))
```

**Training**: minimize task loss + λ·domain loss (with gradient reversal). Encoder learns to make Φ(S) marginal-invariant across environments.

### Method 4: IRM (Invariant Risk Minimization)
Implement Arjovsky et al. 2019 IRMv1 penalty for K environments.

### Method 5: CDAN (Conditional Domain Adversarial Network)
Long et al. 2018. Variant of DANN with conditional statistics.

## Phase 3 — Experimental sweep

For each $K \in \{2, 3, 5, 10\}$:
- $\Delta \in \{0.1, 0.2, 0.3, ..., 2(K-1)/K\}$ (~10 values per K)
- For each $(K, \Delta)$:
  - Generate $M = K$ environments + 1 target with $n_{\text{per env}} = 1000$
  - Train each method (Oracle, GLS, DANN, IRM, CDAN) for fixed epochs
  - Evaluate on $n_{\text{test}} = 5000$ target samples
  - Repeat with 5 seeds
- Aggregate: mean ± std of $\varepsilon_T$

**Expected results**:
- Oracle and GLS: $\varepsilon_T \approx 0$ (Foster bound rate $O(1/n)$)
- DANN, IRM, CDAN: $\varepsilon_T \approx 1 - 1/K$ when marginal invariance is enforced strongly; degrades to $\Delta/2$ floor when invariance is enforced weakly. The theoretical lower bound $\Delta/2$ should never be violated.

## Phase 4 — Killer figure

```python
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for idx, K in enumerate([2, 3, 5, 10]):
    ax = axes[idx]
    Delta_vals = ...
    # Theoretical bounds
    ax.plot(Delta_vals, Delta_vals / 2, 'k--', label='Theoretical lower bound (Ω(Δ/2))')
    ax.axhline(1 - 1/K, color='gray', linestyle=':', label=f'Saturation 1-1/K = {1-1/K:.2f}')
    # Empirical
    for method in ['Oracle', 'GLS', 'DANN', 'IRM', 'CDAN']:
        means, stds = ...
        ax.errorbar(Delta_vals, means, yerr=stds, label=method)
    ax.set_xlabel('Label shift Δ')
    ax.set_ylabel('Target error ε_T')
    ax.set_title(f'K = {K} tasks')
    ax.legend()
plt.savefig('step6_empirical_validation.pdf')
```

## Phase 5 — Statistical significance + sanity checks

- Confirm DANN/IRM/CDAN actually achieve marginal invariance (measure JS divergence between source and target Φ(S) distributions; should be near 0).
- Confirm oracle achieves Foster's theoretical rate (plot $\varepsilon_T$ vs $1/n$ on log scale; slope should match Foster's bound).
- Confirm K-class diversity condition empirically (compute $\mathrm{rank}(V)$ on the empirical label marginals; should equal $K-1$).
- Robustness: vary $\varepsilon$ (auxiliary source perturbation), $n_{\text{per env}}$, hidden layer size.

## Phase 6 — Report writing

Write `experiments/step6_empirical_report.md` with:
- Killer figure
- Table of empirical vs theoretical constants per K
- Discussion of "where empirical exceeds theoretical" (slack)
- Failure modes (e.g., does CDAN sometimes violate the lower bound? Why?)

---

## Code organization

```
experiments/
  step6_empirical/
    data.py        # Phase 1: data generation
    methods.py     # Phase 2: oracle, GLS, DANN, IRM, CDAN
    train.py       # Phase 3: training loops
    sweep.py       # Phase 3: experimental sweep over (K, Delta, seed)
    plot.py        # Phase 4: killer figure
    sanity.py      # Phase 5: sanity checks
    main.py        # Orchestrates everything
    results/
      raw_results.csv
      figures/
        step6_killer_figure.pdf
        sanity_checks.pdf
    README.md
```

## Risk register

1. **DANN/IRM may not achieve perfect marginal invariance.** If so, the empirical curves may sit above the theoretical lower bound by a slack proportional to the residual invariance gap. Should validate via JS divergence measurement.

2. **Sample noise.** The bound is asymptotic in $n \to \infty$; finite $n$ introduces noise. Need enough seeds + samples to stabilize.

3. **Oracle implementation.** In our deterministic-disjoint construction, Oracle is trivial (just copy T → A). For a more interesting experiment we'd want a non-trivial reduction. But the theorem is about the lower bound on marginal-invariance, not on the oracle structure, so trivial oracle is fine.

4. **K-class diversity.** Empirical $\mathrm{rank}(V)$ may degrade with sample noise. Need $n_{\text{per env}}$ large enough that empirical $\hat \pi_m$ are close to true $\pi_m$.

5. **What if the empirical lower bound is much TIGHTER than $\Delta/2$?** That would mean our proof technique is slack. Could lead to a follow-up paper proving a stronger constant. Acceptable for ICML; not a problem.

6. **What if the empirical lower bound is VIOLATED?** That would mean either a bug in the experiment or a bug in the proof. Need to investigate immediately.

## Composition with Theorem 1

This experiment validates Step 6 (the lower bound). For the FULL Theorem 1 validation, we additionally need:
- An identified-representation method that satisfies A1 (empirically: probe-measured MCC ≥ τ).
- Composition with Foster 2024 LogLossBC on real ego-video → robot transfer.
- Real-data validation on EgoExo4D + Franka (deferred to Phase B of empirical work).

This empirical plan covers the synthetic verification only. Real-data is a separate, larger experimental block.

---

## Next session

1. Implement Phase 1 data generation (1-2 hours).
2. Implement Phase 2 methods (1 day).
3. Run Phase 3 sweep on local 4070 (~3 hours of compute).
4. Generate Phase 4 figure.
5. Sanity checks (Phase 5).
6. Write report.

After this session: full empirical validation of Step 6 (K=2 and K-class) ready for the paper's Section 6.
