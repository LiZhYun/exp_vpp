# §5 Paper Table — LIBERO Phase A

Self-contained section for the ICML 2027 paper empirical section.

**Setup.** LIBERO-Spatial: $K=10$ manipulation tasks, same scene, varying object layouts. $N=500$ demos total (50 per task). Wan DiT features extracted per demo as $[512, 1536]$ tensors. Synthetic environment assignment $M=5$ ($e = d \mod 5$) to probe the env-adversarial head; note this is **not** a real multi-scene test (see Phase A-5 for that). 5-fold linear-probe CV on $z_{task}$.

## Table 1 — Raw Wan-feature baselines

| Pooling | Dim | Task acc (K=10) | Task F1 |
|---|---:|---|---|
| mean | 1536 | $0.638 \pm 0.032$ | 0.622 |
| max  | 1536 | $0.142 \pm 0.031$ | 0.139 |
| first-token | 1536 | $0.106 \pm 0.027$ | 0.104 |
| last-token  | 1536 | $0.218 \pm 0.020$ | 0.220 |
| *flat* (786K-dim) | 786 432 | $\sim 0.82$† | — |

†Reported from $N=50$; 5-fold LR CV intractable at $N=500$. Chance = 0.10.

## Table 2 — Learned encoder ablation on $z_{task} \in \mathbb{R}^{32}$

Task supervision (CE) + optional env-adversarial head + optional SIGReg.

| Method | Task ↑ | Env ↓ | Val acc | d_task |
|---|---|---|---|---:|
| Vanilla (CE only)            | $0.514 \pm 0.033$ | $0.186 \pm 0.023$ | 0.150 | 32 |
| CE + env-adv                 | $\mathbf{0.756 \pm 0.032}$ | $\mathbf{0.152 \pm 0.051}$ | 0.210 | 32 |
| CE + SIGReg                  | $0.362 \pm 0.035$ | $0.186 \pm 0.043$ | 0.200 | 32 |
| CE + env-adv + SIGReg        | $0.750 \pm 0.032$ | $0.186 \pm 0.029$ | 0.260 | 32 |

Env chance = 0.20. Task chance = 0.10. **CE + env-adv** is the best operating point on LIBERO-Spatial; **SIGReg alone is harmful**, combining it with env-adv yields no gain.

## Table 3 — Cross-task generalization (7 train / 3 held-out)

| Method | Train probe (K=7) | Heldout probe (K=3) | Heldout lift over chance |
|---|---|---|---|
| Vanilla (CE only)            | $0.597$ | $0.400$ | +0.067 |
| CE + env-adv                 | $0.426$ | $0.407$ | +0.074 |
| CE + SIGReg                  | $0.280$ | $0.333$ | $0$ (chance) |
| CE + env-adv + SIGReg        | $0.143$‡ | $0.333$‡ | collapsed |

‡ Training loss plateaued at chance entropy; single-class probe output. Attributed to loss interference on the 7-task subset — see discussion.

Chance for K=7 is 0.143, for K=3 is 0.333.

## Discussion

1. **Env-invariance is achievable.** CE + env-adv gives env-ID probe of 0.152 (below chance 0.20) while still reaching 0.756 task-ID probe. The encoder is both env-invariant and task-discriminative *in-distribution*.

2. **Cross-task transfer is weak but non-zero.** Held-out task probe at 0.407 vs chance 0.333 is a +7.4pp lift. This is consistent with Step 6 Theorem 1: marginal invariance alone does not grant full cross-task transfer; only an additive-offset signal above chance remains.

3. **SIGReg alone hurts.** CE + SIGReg degrades task discriminability (0.362) without improving env-invariance (0.186, same as vanilla). The quadratic moment-matching signal appears to conflict with the demo-level clusterings that task-CE extracts. Recommendation: remove SIGReg from the main method.

4. **Caveat 1 (env assignment).** LIBERO-Spatial uses *synthetic* environment assignment ($e = d \mod 5$), so env-invariance here is near-trivial (random partition of the same scene). A real multi-scene test requires distinct scenes — our Phase A-5 uses LIBERO-Object and LIBERO-Goal as additional real scenes, and Phase B uses CALVIN with four real environments.

5. **Caveat 2 (cross-task ≠ the lower-bound regime).** The Step 6 lower bound concerns cross-*environment* transfer with shared task set $T$ and label shift $\Delta = \|p_H(T) - p_R(T)\|_1$. Our cross-task split trains on 7 of 10 tasks and tests on 3 unseen tasks — no method (including oracle) can do better than chance on tasks never encountered. The near-chance heldout probe (0.40 vs 0.33) is therefore **not** evidence for the lower bound; it is the expected behaviour of *any* label-supervised method facing truly unseen labels. The proper empirical test of Step 6 requires source $=$ (tasks × envs 1..M-1) and target $=$ (tasks × env M) with the same task set shared across envs — CALVIN Phase B realises this.

6. **Verdict for §5.** LIBERO-Spatial is reported as a pipeline-validation experiment: we demonstrate (a) that marginal invariance is achievable (env probe at chance) with CE + env-adv, (b) that SIGReg should be dropped, and (c) that the encoder is trainable at $N=500$. The core lower-bound validation is Phase B (CALVIN).
