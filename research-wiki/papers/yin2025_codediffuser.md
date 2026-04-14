---
type: paper
node_id: paper:yin2025_codediffuser
title: "CodeDiffuser: Attention-Enhanced Diffusion Policy via VLM-Generated Code for Instruction Ambiguity"
authors: ["Guang Yin", "Yitong Li", "Yixuan Wang", "Dale McConachie", "Paarth Shah", "Kunimatsu Hashimoto", "Huan Zhang", "Katherine Liu", "Yunzhu Li"]
year: 2025
venue: "RSS 2025"
external_ids:
  arxiv: "2506.16652"
  doi: null
  s2: null
tags: [diffusion-policy, vlm, code-generation, 3d-attention, instruction-ambiguity, manipulation]
relevance: related
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

A VLM generates task-specific code that queries perception APIs to produce 3D attention maps over task-relevant regions; these attention maps then condition a diffusion policy, resolving ambiguous instructions unilaterally.

## Problem / Gap

Natural-language instructions for manipulation are often ambiguous ("hang a mug on the mug tree") when there are multiple candidate objects/locations. Need a way to ground the instruction before execution.

## Method

- VLM processes (visual observation, language description).
- VLM generates code that calls a perception API (DINOv2, SAM).
- Code produces a 3D attention map highlighting task-relevant regions.
- Attention map concatenated to diffusion policy conditioning.
- Evaluated on contact-rich and multi-object manipulation tasks with combinatorial ambiguity.

## Key Results

- Excels across ambiguous language, contact-rich, and multi-object manipulation.
- Shows that VLM-generated code + 3D attention is a practical disambiguation mechanism.

## Assumptions

- VLM can generate correct code for the target ambiguity type.
- 3D attention map is the right conditioning signal.
- No interactive user loop is needed (unilateral resolution).

## Limitations / Failure Modes

- **Unilateral** — never asks the user; if the VLM gets the attention wrong, no recovery.
- No interactive component.
- Depends on the VLM's code-generation reliability.
- Rigid resolution mechanism (single attention map).

## Reusable Ingredients

- VLM-generated-code as a flexible disambiguation bridge.
- 3D attention map conditioning for a diffusion policy.
- Combinatorial ambiguity benchmark design.

## Open Questions

- What happens when the VLM's code is wrong? Does it fail silently or escalate?
- Could a user-clarification loop be added to catch wrong-attention cases?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**The primary "unilateral VLM resolution" competitor.** CodeDiffuser and SlotAsk sit at opposite ends of the "ask the user" spectrum: CodeDiffuser never asks, SlotAsk sometimes does. If CodeDiffuser's unilateral approach works reliably, SlotAsk must show that asking adds net value under realistic VLM error rates. A defensive experiment for SlotAsk: inject VLM attention noise to show that the user-in-the-loop approach is more robust when the VLM is uncertain.

**Action**: baseline for the "no ask" condition in SlotAsk's experiment matrix. Replace `no-ask` = naive VLA baseline with CodeDiffuser-style VLM-unilateral attention as a stronger no-ask baseline.
