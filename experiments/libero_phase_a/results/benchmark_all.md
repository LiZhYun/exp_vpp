# Phase A Benchmark Results

**Date**: 2026-04-14 13:53

## Raw-feature baselines (no learning)
| method | d_feature | task acc (K=10) | F1 |
|---|---|---|---|
| raw_mean | 1536 | 0.638 ± 0.032 | 0.622 |
| raw_max | 1536 | 0.142 ± 0.031 | 0.139 |
| raw_first | 1536 | 0.106 ± 0.027 | 0.104 |
| raw_last | 1536 | 0.218 ± 0.020 | 0.220 |

## Learned encoders (d_task=32)
| method | task acc ↑ | env acc ↓ | task F1 | val acc |
|---|---|---|---|---|
| vanilla | 0.514 ± 0.033 | 0.186 ± 0.023 | 0.500 | 0.150 |
| no_sig | 0.756 ± 0.032 | 0.152 ± 0.051 | 0.754 | 0.210 |
| no_env | 0.362 ± 0.035 | 0.186 ± 0.043 | 0.330 | 0.200 |
| full | 0.750 ± 0.032 | 0.186 ± 0.029 | 0.749 | 0.260 |

## Cross-task split (7 train / 3 held-out)
- **Train-task probe** (in-distribution): 0.143 ± 0.000  (K=7, chance=0.14)
- **Heldout-task probe** (out-of-distribution): 0.333 ± 0.000  (K=3, chance=0.33)
- Gap = train − heldout = -0.190  (smaller = better generalization)

## Paper table (for §5 of PAPER_PLAN.md)
This table is the core result of LIBERO Phase A.
Interpretation: our method should balance high task-ID probe with low env-ID probe.
