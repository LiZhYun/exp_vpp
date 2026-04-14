---
type: experiment
node_id: exp:E3_libero_cross_task_diagnostic
title: "LIBERO cross-task diagnostic — loss-interference isolation"
status: completed
date: 2026-04-14
thesis: icml2027_transfer_identifiability
---

# Motivation

In exp:E2_libero_phase_a_n500 the "full" variant (CE + env-adv + SIGReg) collapsed on the 7-task cross-task subset: training loss plateau at ~2.10 (chance entropy for K=7 is 1.95), and both train-probe and heldout-probe collapsed to single-class prediction (std = 0). Diagnostic to determine whether the collapse is a training-dynamics issue or a representational limit.

# Setup

Same cross-task 7/3 split as E2, but run three separated configs:
- **vanilla** — CE only
- **env_adv_only** — CE + env-adv
- **sigreg_only** — CE + SIGReg

All other hyperparameters identical to E2 (60 epochs, batch=16, lr=5e-4).

# Results

| Variant | Train probe (K=7, ch 0.14) | Heldout (K=3, ch 0.33) | Lift over chance |
|---|---|---|---|
| vanilla | 0.597 | 0.400 | +0.067 |
| env_adv_only | 0.426 | 0.407 | +0.074 |
| sigreg_only | 0.280 | 0.333 | 0.000 |

# Conclusion

The E2 "full" collapse is attributable to **loss interference** between env-adversarial and SIGReg objectives when training on only 7 tasks. Any single objective (including the full-benchmark 10-task case) trains stably. Fix: tune $\lambda_{env}$, $\lambda_{sig}$ separately, warm up CE before enabling extras, or drop SIGReg entirely per claim:C7.

Additionally: SIGReg-only kills cross-task generalization (heldout drops to exact chance), further evidence for claim:C7.

# Claims affected

- **supports** claim:C7_sigreg_harmful_aux

# Code

- `experiments/libero_phase_a/cross_task_diagnostic.py`
- `experiments/libero_phase_a/results/cross_task_diagnostic.json`
