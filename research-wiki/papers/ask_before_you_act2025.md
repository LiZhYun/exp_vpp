---
type: paper
node_id: paper:ask_before_you_act2025
title: "Ask Before You Act: Token-Level Uncertainty for Intervention in Vision-Language-Action Models"
authors: ["anonymous"]
year: 2025
venue: "RSS 2025 OOD Workshop"
external_ids:
  arxiv: null
  openreview: "NX0euXAv98"
  doi: null
  s2: null
tags: [vla, token-level-uncertainty, intervention, pi0-fast, human-in-the-loop, manipulation]
relevance: core
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

Fine-tune a π₀-FAST autoregressive VLA to emit token-level Shannon entropy signals; when mean entropy exceeds a threshold, the robot halts execution and requests a one-step corrective action (teleop) from a human operator.

## Problem / Gap

VLAs execute confidently even when their internal policy prediction is uncertain, leading to silent failures. Need a principled in-execution uncertainty signal and an intervention protocol.

## Method

- Base: fine-tuned π₀-FAST autoregressive VLA (FAST action tokenizer).
- At each step, compute Shannon entropy of the token distribution.
- Aggregate across all non-padding action tokens: mean entropy, perplexity.
- If mean entropy > threshold: halt execution and request a one-step correction.
- Human provides a kinesthetic / teleop corrective action.
- Baselines: no intervention, random intervention.

## Key Results

- Entropy-triggered intervention beats random intervention and no-intervention on success rate and reliability.
- Demonstrates that autoregressive VLAs provide free token-level uncertainty signals.

## Assumptions

- Token-level entropy correlates with action-level uncertainty.
- A single corrective step is sufficient to recover.
- Human teleop is available and fast.
- Autoregressive action tokenization is the right architecture.

## Limitations / Failure Modes

- Only applicable to autoregressive VLAs (π₀-FAST family), not diffusion-policy-based systems.
- **Correction is always teleop** — no text, click, video, or other hint modalities.
- No ambiguity typing; uncertainty is a scalar.
- Single-step correction may be insufficient for compound errors.
- Threshold selection is per-task.

## Reusable Ingredients

- Token-level entropy as a free uncertainty signal for autoregressive VLAs.
- "Halt + request correction" protocol pattern.
- Entropy-threshold calibration procedure.

## Open Questions

- How does token entropy compare to diffusion denoising variance as an uncertainty signal?
- Could the correction modality be extended to cheap non-teleop hints (text, click)?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**Direct precedent for uncertainty-triggered asking at the VLA level** but exclusively for teleop correction. SlotAsk generalizes this by (a) using diffusion denoising variance instead of token entropy, (b) extending the hint modality set beyond teleop to text/click/video, (c) gating on slot type rather than a scalar threshold. Together with UCFF, this paper defines the "correction modality" corner of the landscape that SlotAsk expands.

**Action**: cite as the autoregressive counterpart to SlotAsk's diffusion-based gate. Possible experiment: swap diffusion variance for token entropy on a π₀-FAST backbone as a robustness check.
