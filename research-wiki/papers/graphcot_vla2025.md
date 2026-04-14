---
type: paper
node_id: paper:graphcot_vla2025
title: "GraphCoT-VLA: A 3D Spatial-Aware Reasoning VLA for Robotic Manipulation with Ambiguous Instructions"
authors: ["anonymous"]
year: 2025
venue: arXiv
external_ids:
  arxiv: "2508.07650"
  doi: null
  s2: null
tags: [vla, chain-of-thought, 3d-reasoning, scene-graph, ambiguous-instruction, manipulation]
relevance: peripheral
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

A VLA augmented with structured chain-of-thought reasoning over a 3D pose-object scene graph, resolving ambiguous instructions via internal reasoning rather than user interaction.

## Problem / Gap

Ambiguous manipulation instructions require scene understanding beyond 2D image features; 3D spatial structure can disambiguate.

## Method

- Structured CoT module integrating task understanding, planning, failed-task feedback, and low-level imaginative reasoning.
- 3D pose-object scene graph informs the reasoning module.
- Unilateral resolution (no user interaction).

## Key Results

- Improved performance on ambiguous instructions compared to 2D-reasoning VLAs.

## Assumptions

- 3D scene structure is recoverable.
- CoT reasoning is sufficient to disambiguate.
- No user interaction needed.

## Limitations / Failure Modes

- **Self-contained** — no asking, no user loop.
- Limited to ambiguities that 3D structure resolves.
- Scene graph quality is a bottleneck.

## Reusable Ingredients

- 3D scene graph construction pipeline.
- CoT-over-scene-graph reasoning pattern.

## Open Questions

- What ambiguities can CoT reasoning resolve vs those that require user input?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

Complementary approach: GraphCoT-VLA tries to resolve ambiguity *without* asking, using 3D structure. SlotAsk is the "ask the user" counterpart. Together they define the ends of the unilateral / interactive spectrum. If GraphCoT-style internal reasoning subsumes most ambiguities, SlotAsk's "when to ask" problem becomes harder.

**Action**: cite as a passive/unilateral counterpart. Possible experiment: prepend a GraphCoT-style 3D reasoner to SlotAsk; measure how much asking is still needed.
