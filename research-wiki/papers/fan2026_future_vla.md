---
type: paper
node_id: paper:fan2026_future_vla
title: "FUTURE-VLA: Forecasting Unified Trajectories Under Real-time Execution"
authors: ["Jingling Fan", "et al."]
year: 2026
venue: arXiv
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: [vla, video-policy, multi-task, real-robot]
relevance: related
origin_skill: research-wiki/user-drop
created_at: 2026-04-14T00:00:00Z
updated_at: 2026-04-14T00:00:00Z
---

# One-line thesis

Unifies long-horizon perception and action via spatiotemporal token compression + latent-space autoregressive decoding on a Qwen3-VL backbone, enabling real-time multiview control.

## Problem / Gap

Long-context VLM-based VLAs are too slow for closed-loop robot control. How to compress context while preserving policy quality?

## Method

- Qwen3-VL backbone with DINOv3-4GM + OwenVL-VT token compression
- Spectral action tokenization (FAST)
- Prediction-guided IHL for dynamic gating

## Key Results

- LIBERO 75.4%
- Real-world manipulation 93.6%
- 16× speedup vs open-loop alternatives

## Assumptions / Limitations

- Heavy VLM pretraining needed
- Token compression may lose fine spatial detail
- Action tokenization is task-specific

## Reusable Ingredients

- Spectral (FAST) action tokenization
- Spatiotemporal token compression
- Dual-efficiency design (chunk + forward-pass)

## Open Questions

- Does the compressed representation satisfy marginal invariance?
- How does performance transfer across embodiments when only target-env action tokens differ?

## Relevance to This Project

Useful VLA baseline for §5 tables. Doesn't address identifiability or marginal invariance directly, but the FAST action tokenizer could be a clean modular component in our own pipeline.
