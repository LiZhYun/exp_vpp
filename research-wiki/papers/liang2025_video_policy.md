---
type: paper
node_id: paper:liang2025_video_policy
title: "Video Generators are Robot Policies"
authors: ["Junbang Liang", "Pavel Tokmakov", "Ruoshi Liu", "et al."]
year: 2025
venue: arXiv
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: [video-policy, representation-learning, diffusion, simulation]
relevance: related
origin_skill: research-wiki/user-drop
created_at: 2026-04-14T00:00:00Z
updated_at: 2026-04-14T00:00:00Z
---

# One-line thesis

Frozen large-scale video diffusion models (SVD) already encode implicit robot policies; training only a lightweight action decoder over the denoiser hidden states recovers strong visuomotor control from small demo sets.

## Problem / Gap

Video foundation models are expensive to fine-tune. Can the policy be "read out" without any backbone training?

## Method

- Frozen Stable Video Diffusion backbone, conditioned on initial state + task
- Action decoder $\sigma$ mapping denoiser hidden activations → actions
- Gradient-stopped video model (only decoder trains)
- Action inference across multiple noise levels

## Key Results

- RoboCasa 59% average success with 50 demos
- Outperforms BC and diffusion-policy baselines at the same data scale
- Zero-shot generalization to unseen scenarios

## Assumptions / Limitations

- Assumes video model captures physical priors
- Diffusion sampling latency bounds real-time control
- Action-free video grounding is implicit, not verified

## Reusable Ingredients

- Frozen-backbone + action-decoder paradigm
- Gradient stop + intermediate-layer feature extraction
- Multi-noise-level action decoding

## Open Questions

- Are the frozen SVD features marginal-invariant w.r.t. embodiment? If yes, decoder-only fine-tuning inherits the `Δ/2` floor.
- What's the relationship between the denoiser hidden states and Subramanian-2022 sufficient statistics?

## Relevance to This Project

Related. This is arguably the closest prior work to our "freeze Wan, train linear probe" setup. We should cite it as the mechanism our LIBERO Phase A replicates (with Wan2.1-VACE instead of SVD). Their RoboCasa result gives us a scale reference for Phase C.
