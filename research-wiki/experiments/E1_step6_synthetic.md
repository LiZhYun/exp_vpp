---
type: experiment
node_id: exp:E1_step6_synthetic
title: "Synthetic verification of Step 6 lower bound (K = 2, 3, 5, 10)"
status: completed
date: 2026-04-13
thesis: icml2027_transfer_identifiability
---

# Setup

Deterministic class-conditional distributions $p(S|T, E)$ with disjoint support, balanced target $\pi_M = (1/K)$, and $M = K$ source environments with rank-$(K-1)$ diversity. Methods:

- **Oracle** — uses $T$ directly
- **GLS** — conditional invariance preserved (upper baseline)
- **OracleMarginalInvariant** — optimal marginal-invariant classifier (should hit the theoretical floor)
- **DANN** ($\lambda \in \{0.1, 1, 10\}$)
- **IRM** ($\lambda \in \{1, 100\}$)

Sweep $\Delta \in \{0, 0.2, \ldots, 2(K-1)/K\}$ for each $K \in \{2, 3, 5, 10\}$.

# Result

Empirical OracleMarginalInvariant matches the theoretical $(K-1)/K$ floor **within 0.5%** across all four $K$ values and all tested $\Delta$. The $\varepsilon_T \ge \Delta/2$ envelope is tight and consistent with $c = 1/2$.

Killer figure: `experiments/step6_empirical/results/step6_killer_figure.pdf`.

# Claims affected

- **supports** claim:C5_linear_L1_lower_bound
- **supports** claim:C6_universal_constant

# Code

- `experiments/step6_empirical/data.py`
- `experiments/step6_empirical/methods.py`
- `experiments/step6_empirical/sweep.py`
- `experiments/step6_empirical/plot.py`
- `experiments/step6_empirical/REPORT.md`

# Notes

This experiment verifies the theorem in a clean synthetic setting. It does NOT test whether the bound manifests on real video-foundation features (see exp:E2_libero_phase_a_n500 for a first step there, and Phase B for the real multi-env test).
