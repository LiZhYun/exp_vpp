---
type: paper
node_id: paper:kim2026_cosmos_policy
title: "Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning"
authors: ["Moo Jin Kim", "et al."]
year: 2026
venue: arXiv
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: [vla, video-policy, diffusion, multi-task, world-model]
relevance: core
origin_skill: research-wiki/user-drop
created_at: 2026-04-14T00:00:00Z
updated_at: 2026-04-14T00:00:00Z
---

# One-line thesis

Adapts a pretrained Cosmos-Predict-2B video diffusion model into a robot policy + world model + value function via latent-frame injection, single-stage fine-tuning on a 50/50 demo/rollout mix.

## Problem / Gap

How to reuse web-scale video pretraining for robot control without extensive architecture redesign or multi-stage training.

## Method

Inserts robot proprioception, action chunks, wrist-camera views as learnable latent frames into the Cosmos-Predict-2B diffusion sequence. Joint training of policy, world model, and value function on a 50% demonstration / 50% rollout mix. Supports both direct control and model-based planning via candidate-future sampling.

## Key Results

- LIBERO 90.5%; real-world tasks 70%+
- Model-based planning +12.5% task completion over direct policy
- Beats diffusion baselines trained from scratch

## Assumptions / Limitations

- Multimodal demos with consistent camera views required
- Action correlations implicit in video model (not explicitly modeled)
- Planning uses sampling, not trajectory optimization

## Reusable Ingredients

- Latent-frame injection pattern for plugging policy into frozen video model
- 50/50 demo/rollout mix for fine-tuning stability
- Joint policy-world-value training objective

## Open Questions

- Does the latent-frame injection preserve marginal-invariance behaviour of the frozen video backbone, or does fine-tuning break it?
- How does performance degrade under distribution shift (LIBERO → Franka)?

## Relevance to This Project

Strong VLA baseline for our §5-§7 empirical tables. Latent-frame injection pattern could be applied to Wan2.1-VACE the same way. If Cosmos Policy fine-tuned on source envs A/B/C preserves marginal invariance (measurable by our probe), our lower bound predicts its target-env D performance is bounded by `(K-1)/K`. A direct candidate to benchmark the lower bound on.
