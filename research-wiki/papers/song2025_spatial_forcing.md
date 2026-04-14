---
type: paper
node_id: paper:song2025_spatial_forcing
title: "Spatial Forcing: Implicit Spatial Representation Alignment for Vision-Language-Action Model"
authors: ["Weiming Song", "Donglin Wang", "et al."]
year: 2025
venue: arXiv
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: [vla, representation-learning, identifiability, real-robot]
relevance: core
origin_skill: research-wiki/user-drop
created_at: 2026-04-14T00:00:00Z
updated_at: 2026-04-14T00:00:00Z
---

# One-line thesis

Aligns VLA intermediate visual embeddings to pretrained 3D-geometry tokens (from VGGT) via cosine loss, implicitly grounding policy features in 3D structure without any depth input.

## Problem / Gap

2D VLAs are weak on 3D reasoning; explicit 3D input pipelines add cost and error. Can 3D structure be distilled implicitly?

## Method

- Frozen VGGT produces pixel-level spatial tokens per frame
- VLA intermediate layer activations are cosine-aligned to these tokens (auxiliary loss)
- Depth probing on intermediate features validates that 3D info is recoverable

## Key Results

- LIBERO 99.4% (best reported on that bench to date)
- 3.3× training speedup vs explicit 3D baselines
- Depth probing recovers 3D structure from aligned features

## Assumptions / Limitations

- 3D foundation model (VGGT) must encode task-relevant geometry
- Auxiliary alignment may degrade high-level semantic features
- Supervision only at intermediate layers

## Reusable Ingredients

- Frozen-geometry-backbone + auxiliary alignment pattern
- Depth probing as a diagnostic for implicit 3D
- Same pattern could apply to alignment with ANY stable sufficient-statistic (e.g., Subramanian 2022 style)

## Open Questions

- What does the alignment do to the *marginal* distribution of $\Phi(S)$? If 3D tokens are env-invariant, alignment may enforce marginal invariance → our lower bound applies.
- Is the implicit 3D info $T$-identifying (in the sense of iVAE), and does that allow escaping the bound?

## Relevance to This Project

**Core**. Our §5 probe pipeline is essentially a simpler version of their depth probing. Spatial Forcing's alignment loss is structurally similar to SIGReg / DANN — it projects onto a fixed reference distribution. We could replicate their alignment and check whether it lands in the marginal-invariant regime (and thus hits our `Δ/2` floor on cross-env transfer).
