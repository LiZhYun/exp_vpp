---
type: claim
node_id: claim:C7_sigreg_harmful_aux
title: "SIGReg as auxiliary loss is net-harmful on Wan-feature task classification"
status: partial
thesis: icml2027_transfer_identifiability
created_at: 2026-04-14T00:00:00Z
updated_at: 2026-04-14T00:00:00Z
---

# Claim

Adding SIGReg (LeWM-style 2-loss anti-collapse: projected-moment matching to $\mathcal{N}(0, I)$) as an auxiliary objective on top of task cross-entropy **degrades** downstream task discriminability on LIBERO-Spatial Wan features, and combined with env-adversarial head destabilizes training on small task sets.

## Status: PARTIAL (invalidated as useful mechanism)

Empirically supported by **exp:E2_libero_phase_a_n500** and **exp:E3_libero_cross_task_diagnostic**:
- CE alone: 0.514 task probe accuracy
- CE + SIGReg: 0.362 (−15pp)
- CE + env-adv: 0.756 (+24pp vs vanilla)
- CE + env-adv + SIGReg: 0.750 (no gain) and collapses to training loss 2.10 on 7-task subset
- Heldout-task probe: SIGReg-only at chance 0.33; vanilla/env-adv at 0.40

## Interpretation

SIGReg was introduced in LeWM (paper:lewm2026) as a JEPA anti-collapse mechanism in a world-modeling context. Our setting (linear probe for task ID on Wan DiT features) does NOT suffer collapse, so the regularizer provides no benefit and its quadratic moment pressure conflicts with the demo-level clusterings that task CE extracts.

## Implication

Drop SIGReg from the final "identifiable task encoder" method. Keep it as an ablation-only reference (shows it's not the magic ingredient).

## Scope and limits

Claim tested only on LIBERO-Spatial with Wan2.1-VACE DiT features. The conclusion might not generalize:
- to pixel-space JEPA (where LeWM showed SIGReg is critical)
- to very high-dim bottleneck without task supervision (where collapse is a real risk)

## Evidence

- `experiments/libero_phase_a/results/benchmark_all.json`
- `experiments/libero_phase_a/results/cross_task_diagnostic.json`
- `experiments/libero_phase_a/PHASE_A_STATUS.md`
