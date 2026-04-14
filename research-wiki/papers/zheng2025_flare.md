---
type: paper
node_id: paper:zheng2025_flare
title: "FLARE: Robot Learning with Implicit World Modeling"
authors: ["Ruijie Zheng", "et al."]
year: 2025
venue: arXiv
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: [vla, world-model, representation-learning, multi-task]
relevance: core
origin_skill: research-wiki/user-drop
created_at: 2026-04-14T00:00:00Z
updated_at: 2026-04-14T00:00:00Z
---

# One-line thesis

Aligns diffusion-transformer future-latent embeddings with frozen vision-language embeddings via cosine similarity, giving VLAs implicit world-modeling with only a few extra future tokens.

## Problem / Gap

Explicit world models are expensive and often hurt VLA policy performance. FLARE asks whether world-model supervision can be added *implicitly* via representation alignment.

## Method

- Adds $M$ learnable future token embeddings to the DiT input
- Predicts future latent states via flow-matching over intermediate DiT activations
- Aligns future embeddings with VL embeddings of actual future observations via cosine loss
- Minimal architectural footprint

## Key Results

- RoboCasa 70.1%; GR1 Tabletop 59.0%
- Unlocks learning from action-free video (important for cross-embodiment)
- Generalizes to unseen objects

## Assumptions / Limitations

- VL embeddings must encode enough semantic info for alignment
- Only tasks with clear visual transitions benefit
- Future embeddings must be computable from intermediate DiT layers

## Reusable Ingredients

- Future-latent-representation alignment via cosine loss
- DiT-integrated implicit world model
- Action-free video supplementation trick

## Open Questions

- Does FLARE satisfy marginal invariance on Φ(S) = visual tokens? If so, the lower bound directly applies.
- How does the VL alignment interact with identifiability assumptions of iVAE / multi-view CRL?

## Relevance to This Project

**Core**: FLARE's "action-free video supplementation" is exactly our cross-embodiment motif — human ego-video (action-free) used to ground robot policy. Perfect candidate to benchmark the lower bound on. Also a direct ablation point: does the VL-alignment loss make the representation *more* or *less* marginal-invariant?
