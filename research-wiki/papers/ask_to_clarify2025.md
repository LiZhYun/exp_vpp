---
type: paper
node_id: paper:ask_to_clarify2025
title: "Ask-to-Clarify: Resolving Instruction Ambiguity through Multi-turn Dialogue"
authors: ["anonymous"]
year: 2025
venue: arXiv
external_ids:
  arxiv: "2509.15061"
  doi: null
  s2: null
tags: [clarification, vlm, diffusion-policy, manipulation, ambiguity, multi-turn]
relevance: core
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

A VLM + diffusion-policy hybrid that uses a "signal detector" router to decide whether to engage in multi-turn text dialogue or execute, trained with a two-stage knowledge-insulation strategy.

## Problem / Gap

Ambiguous natural-language instructions in robotic manipulation. Addresses the gap that existing VLAs act confidently on under-specified text and fail on the instance-level misinterpretation.

## Method

- Top module: VLM for collaboration and clarification.
- Bottom module: diffusion model for low-level action generation.
- Middle: "connection module" that generates diffusion conditions from VLM outputs.
- "Signal detector" router decides ask vs act.
- Training: two-stage knowledge-insulation scheme to avoid collapsing the VLM into the policy.
- Clarification is **multi-turn** and **text-only**.

## Key Results

- Evaluated on 8 real-world manipulation tasks.
- Claimed to outperform state-of-the-art VLAs (specific numbers not in abstract).

## Assumptions

- User is continuously available for text dialogue.
- Multi-turn clarification is tolerable (no real-time cost model).
- VLM can formulate useful questions without explicit ambiguity-type supervision.
- Text is sufficient to resolve all addressed ambiguities.

## Limitations / Failure Modes

- **Text-only**. Cannot leverage visual affordances (pointer, sketch, video) that are cheaper or more expressive for spatial/action-style ambiguity.
- No explicit ambiguity type or slot classification.
- Multi-turn dialogue is costly per episode (N asks = N× user effort).
- No published Pareto curve over alternative modalities.
- Real-world tasks not explicitly benchmarked against ambiguity-controlled (e.g., N-way aliased) settings.

## Reusable Ingredients

- Signal-detector-as-router architectural pattern — directly relevant to SlotAsk's `ask vs act` gate.
- VLM-over-diffusion-policy composition via connection module.
- Two-stage knowledge-insulation training recipe.

## Open Questions

- Would a multimodal extension of Ask-to-Clarify (add click/sketch/video) outperform the text-only version? This is exactly where SlotAsk lives.
- Does multi-turn dialogue actually help on aliased benchmarks, or does it just delay failure?

## Claims

*(not yet encoded as wiki claims)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**Closest architectural precedent and biggest concurrent-work risk for SlotAsk.** Same basic scaffold (VLM signal detector + diffusion policy) but text-only. The SlotAsk gap is cleanly on the modality-routing axis. If the Ask-to-Clarify authors publish a visual-hint v2 before our CoRL 2026 submission, the novelty window closes.

**Action**: treat as the primary baseline for head-to-head comparison. Cite as the most similar prior work in the SlotAsk paper's related work section.
