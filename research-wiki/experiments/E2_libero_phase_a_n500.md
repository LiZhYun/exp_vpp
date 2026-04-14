---
type: experiment
node_id: exp:E2_libero_phase_a_n500
title: "LIBERO-Spatial Phase A benchmark — N=500 demos, 4-way ablation"
status: completed
date: 2026-04-14
thesis: icml2027_transfer_identifiability
---

# Setup

- Dataset: LIBERO-Spatial, K=10 tasks, 500 demos (50/task), extracted Wan2.1-VACE DiT features [512, 1536] per demo.
- Env assignment: synthetic, $e = d \bmod 5$ → $M = 5$. *(Known caveat: no real domain shift.)*
- Model: IdentifiableTaskEncoder (~948K params, d_task = 32), transformer + CLS token + task head + env-adv head + SIGReg.
- Training: 60 epochs, batch=16, lr=5e-4, AdamW + cosine.
- Evaluation: 5-fold linear-probe CV on $z_{task}$ for task-ID and env-ID.

# Results

## Raw Wan feature baselines (no learning)
| Pool | Dim | Task acc | F1 |
|---|---|---|---|
| mean | 1536 | **0.638 ± 0.032** | 0.622 |
| max | 1536 | 0.142 ± 0.031 | 0.139 |
| first-token | 1536 | 0.106 ± 0.027 | 0.104 |
| last-token | 1536 | 0.218 ± 0.020 | 0.220 |
| flat (786K) | 786432 | ~0.82 (from N=50) | — |

## Learned encoder ablation (d_task = 32)
| Method | Task ↑ | Env ↓ (chance 0.20) | Val acc |
|---|---|---|---|
| Vanilla (CE only) | 0.514 | 0.186 | 0.150 |
| CE + env-adv | **0.756** | **0.152** | 0.210 |
| CE + SIGReg | 0.362 | 0.186 | 0.200 |
| CE + env-adv + SIGReg | 0.750 | 0.186 | 0.260 |

## Cross-task split (7 train / 3 heldout)
| Method | Train probe (K=7, ch 0.14) | Heldout (K=3, ch 0.33) |
|---|---|---|
| Vanilla | 0.597 | 0.400 |
| env-adv | 0.426 | 0.407 |
| SIGReg | 0.280 | 0.333 |
| full | 0.143 (collapsed) | 0.333 (collapsed) |

# Claims affected

- **supports** claim:C7_sigreg_harmful_aux (SIGReg degrades task discriminability)
- Pipeline-validates claim:C5_linear_L1_lower_bound but does NOT test it (Δ = 0 by construction under random env assignment)

# Interpretation

- Env-adversarial head achieves env-invariance (env probe 0.152 < chance 0.20) while improving task-ID probe.
- SIGReg is net-harmful; drop from main method.
- Cross-task heldout is near-chance for all methods — expected, since these are tasks never seen during training; not a valid test of the lower bound.
- **Limitation**: synthetic env assignment gives uniform $p(T|E)$, so Δ = 0 and Step 6 predicts 0 regret — untestable here. Need a real cross-env setup (CALVIN ABCD) or a controlled-bias split.

# Code

- `policy_models/module/identifiable_encoder.py`
- `experiments/libero_phase_a/train_identifiable.py`
- `experiments/libero_phase_a/benchmark_all.py`
- `experiments/libero_phase_a/results/paper_table_section5.md`
