---
type: paper
node_id: paper:interleave_vla2025
title: "Interleave-VLA: Enhancing Robot Manipulation with Image-Text Interleaved Instructions"
authors: ["anonymous"]
year: 2025
venue: "CoRL 2025"
external_ids:
  arxiv: "2505.02152"
  doi: null
  s2: null
tags: [vla, interleaved-instructions, sketch, multimodal-input, zero-shot, open-x-embodiment]
relevance: related
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

Extend existing VLAs to process interleaved image-text instructions via special separator tokens — accepting sketches, camera crops, and web images in a zero-shot manner — trained on a 210K-episode real-world interleaved embodied dataset.

## Problem / Gap

VLAs accept only text instructions, losing the flexibility of mixed-modality task specification (point to something, show an image of the target, draw the path). Need a lightweight way to extend VLAs without full retraining.

## Method

- Lightweight adapter: special separator tokens in the VLA tokenizer.
- Scalable training pipeline on Open-X-Embodiment → interleaved embodied dataset.
- 210K episodes.
- Inference: accepts (text, image, sketch, crop) interleaved.
- Zero-shot generalization to completely unseen instruction formats.

## Key Results

- 2× improvement over text-only baseline on out-of-domain generalization.
- Emergent zero-shot capability on hand-drawn sketches, internet images, cropped scene regions.

## Assumptions

- User always provides the mixed-modality input (no ask mechanism).
- Tokenizer-level separators are sufficient to integrate modalities.
- Open-X-Embodiment diversity enables zero-shot transfer.

## Limitations / Failure Modes

- **Always passive**; no asking, no adaptive gating.
- Relies on user knowing when to provide which modality.
- No uncertainty signal to guide user.
- Modality mixing is unstructured (no type-to-modality routing).

## Reusable Ingredients

- Separator-token approach to multi-modal instruction input — SlotAsk can use the same mechanism to inject hint modalities into the policy.
- 210K interleaved dataset — potential source of pretraining data for SlotAsk's hint encoders.

## Open Questions

- Would a learned gating on top of Interleave-VLA improve efficiency?
- Does zero-shot modality generalization survive on aliased benchmarks?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**The strongest "passive multimodal input" precedent.** Interleave-VLA demonstrates that VLAs can consume rich multimodal instructions at inference time; SlotAsk's innovation is the *when* and *which* of that consumption, driven by uncertainty + slot classification. Interleave-VLA is the passive-upper-bound baseline: if the user provides the optimal modality for every task, does SlotAsk's adaptive routing still help?

**Action**: use as a natural alternative architectural choice. SlotAsk's hint encoders can use the separator-token pattern to inject hints into the diffusion policy cleanly.
