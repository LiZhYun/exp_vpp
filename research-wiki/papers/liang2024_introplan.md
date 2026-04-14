---
type: paper
node_id: paper:liang2024_introplan
title: "Introspective Planning: Aligning Robots' Uncertainty with Inherent Task Ambiguity"
authors: ["Kaiqu Liang", "Zixu Zhang", "Jaime Fernández Fisac"]
year: 2024
venue: "NeurIPS 2024"
external_ids:
  arxiv: "2402.06529"
  doi: null
  s2: null
tags: [llm-planner, uncertainty-alignment, ambiguity, retrieval-augmented, safety]
relevance: core
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

Use retrieval-augmented introspective reasoning (knowledge base of safe/compliant post-hoc rationalizations) to align LLM planner uncertainty with the inherent ambiguity of the instruction, and evaluate compliance/safety/conservativeness on a new Safe Mobile Manipulation benchmark.

## Problem / Gap

LLM planners may hallucinate plans confidently or fail to reflect inherent task ambiguity. Need to align *model uncertainty* with *task ambiguity* so the robot's confidence matches the actual difficulty.

## Method

- Build a knowledge base of introspective reasoning examples — post-hoc rationalizations of human-selected safe/compliant plans.
- At deployment, retrieve relevant examples and prepend to the LLM prompt.
- LLM generates plans conditioned on retrieved rationalizations.
- Introduces Safe Mobile Manipulation benchmark with safety-critical scenarios.
- New metrics: specification compliance, safety, degree of conservativeness.

## Key Results

- Better uncertainty alignment than naive LLM planning.
- Reduces unsafe / non-compliant plans on the new benchmark.
- Demonstrates that retrieval augmentation can inject task-ambiguity awareness.

## Assumptions

- Knowledge base of introspective examples is available or can be curated.
- Post-hoc rationalization is a useful proxy for ambiguity reasoning.
- Plan-level (high-level) uncertainty is the right granularity.

## Limitations / Failure Modes

- Requires curated knowledge base (scalability).
- Plan-level only — doesn't handle low-level policy uncertainty.
- Text-only reasoning, no visual hints.
- Conservativeness as a metric can trade off aggressiveness in legitimate scenarios.

## Reusable Ingredients

- Compliance/safety/conservativeness metric triplet — useful for a cost-aware asking policy.
- Post-hoc rationalization as a supervision signal for "when to be uncertain".
- Safe Mobile Manipulation benchmark.

## Open Questions

- Can introspective planning be combined with modality routing? (e.g., retrieve example pointing out "spatial ambiguity → ask for click")
- Does retrieval augmentation work at the action-policy level as well?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

Complementary: IntroPlan aligns uncertainty with ambiguity via retrieval; SlotAsk aligns the *hint modality* with the ambiguity *slot*. Different granularity (IntroPlan = plan, SlotAsk = policy) but similar conceptual structure. SlotAsk's affordance table is a deterministic analog to IntroPlan's retrieved rationalizations. **Possible synthesis**: IntroPlan-style retrieval over (scene, text, slot) examples as an alternative to a VLM slot classifier.

**Action**: cite as the closest "align uncertainty with ambiguity" precedent. Possible ablation: retrieval-based vs classifier-based slot prediction.
