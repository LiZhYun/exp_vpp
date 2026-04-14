---
type: paper
node_id: paper:he2025_ucff
title: "Uncertainty Comes for Free: Human-in-the-Loop Policies with Diffusion Models"
authors: ["Zhanpeng He", "Yifeng Cao", "Matei Ciocarlie"]
year: 2025
venue: arXiv
external_ids:
  arxiv: "2503.01876"
  doi: null
  s2: null
tags: [diffusion-policy, uncertainty, human-in-the-loop, intervention, manipulation]
relevance: core
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

The generative denoising process of a diffusion policy provides a free uncertainty signal; use it to actively request human assistance when needed, both for deployment intervention and for efficient fine-tuning data collection.

## Problem / Gap

Diffusion policies deploy opaquely — no principled way to know when the policy is about to fail. Human-in-the-loop deployment needs minimal intervention triggered only when necessary.

## Method

- Base: standard diffusion policy (Chi et al. style).
- Uncertainty signal: variance across multiple denoising rollouts from the same observation, or noise-trajectory-derived entropy.
- Deployment: if uncertainty > threshold → request human teleop.
- Data collection: use the same uncertainty signal to pick high-leverage samples for fine-tuning.
- No human-robot interaction required during base training.
- Minimal computational overhead.

## Key Results

- Improves deployment success via targeted intervention.
- Reduces labeled-data requirements for fine-tuning.
- Works in both simulated and real-world environments.

## Assumptions

- Diffusion variance is a meaningful uncertainty signal.
- Human teleop is available on demand.
- A single intervention step is sufficient.

## Limitations / Failure Modes

- **Teleop intervention only** — no text, click, or other hint modalities.
- No ambiguity classification; scalar uncertainty.
- Requires multiple denoising samples (computational cost).
- Threshold selection is task-dependent.

## Reusable Ingredients

- **Diffusion denoising variance as the free uncertainty signal** — this is exactly what SlotAsk uses for its ask gate.
- Intervention-as-data-collection dual use.

## Open Questions

- How much does variance-over-K-samples cost vs a single forward pass on the 4070 12GB?
- Does variance correlate with slot-type or only scalar uncertainty?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**Directly provides SlotAsk's uncertainty gate mechanism.** UCFF proves that diffusion variance is a viable free signal on imitation-learning policies. SlotAsk extends this by replacing teleop with slot-routed multimodal hints. The only change needed from UCFF → SlotAsk's gate is the intervention-action side: instead of teleop, request a typed hint.

**Action**: cite as the foundational reference for the uncertainty gate. Copy the variance-over-K-samples implementation pattern.
