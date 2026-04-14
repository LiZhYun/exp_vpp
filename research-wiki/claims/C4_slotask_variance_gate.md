---
type: claim
node_id: claim:slotask_variance_gate
title: "Diffusion denoising variance is a reliable uncertainty gate for ask-vs-act"
status: reported
confidence: medium
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# Claim

The variance of diffusion-policy action chunks over K=4 denoising samples correlates with task-level ambiguity such that a threshold τ, calibrated on a held-out set, produces an ask-vs-act decision with ask-rate < 50% and success rate ≥ (always-ask - ε) for small ε.

## Testable form

On the SlotAsk benchmark:
- `ROC-AUC(σ, true-ambiguous) ≥ 0.75`
- `success(gated-ask, τ) ≥ success(always-ask) - 3 pp`
- `ask-rate(gated-ask, τ) ≤ 0.5`

## Linked idea

- `idea:slotask`

## Linked experiments

*(none yet)*

## Why it matters

UCFF (He et al., 2025) demonstrated that diffusion variance works as an uncertainty signal for teleop intervention. SlotAsk relies on the same signal for ask-vs-act gating. If the signal is too noisy, the paper needs to switch to conformal prediction (KnowNo-style) as an alternative gate.

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]
