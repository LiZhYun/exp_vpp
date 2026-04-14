---
type: paper
node_id: paper:park2023_clara
title: "CLARA: Classifying and Disambiguating User Commands for Reliable Interactive Robotic Agents"
authors: ["Jeongeun Park", "Seungwon Lim", "Joonhyung Lee", "Sangbeom Park", "Minsuk Chang", "Youngjae Yu", "Sungjoon Choi"]
year: 2023
venue: "IEEE RA-L"
external_ids:
  arxiv: "2306.10376"
  doi: "10.1109/LRA.2023.10336901"
  s2: null
tags: [clarification, llm, uncertainty, command-classification, tabletop, handover]
relevance: core
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

Use LLM-derived uncertainty to classify user commands as clear / ambiguous / infeasible, and if ambiguous, generate a text clarification question via an LLM.

## Problem / Gap

Robots with LLM-based instruction following act confidently even when the command is underspecified or impossible. Need a pre-execution uncertainty check and classification.

## Method

- LLM uncertainty estimation method that tags each command with one of: clear, ambiguous, infeasible.
- For ambiguous commands: LLM-based text question generation + free-form disambiguation tracking.
- For infeasible commands: refuse.
- Evaluated on a curated dataset of (command, scene description, uncertainty type) pairs plus a tabletop pick-and-place sim and a handover demo.

## Key Results

- Improved success on ambiguous and infeasible commands vs naive LLM baselines.
- Text-only interaction; no visual or gestural modalities.

## Assumptions

- Discrete uncertainty type taxonomy (clear / ambiguous / infeasible) captures the relevant cases.
- LLM confidence is meaningful after situational-context prompting.
- Text is the right clarification channel.

## Limitations / Failure Modes

- **Text-only resolution.** No visual or gestural hints.
- No modality routing.
- No diffusion-policy or VLA integration — operates at the plan / high-level command layer.
- Narrow task regime (pick-and-place + handover).
- No cost calibration; every ambiguous command is asked about identically.

## Reusable Ingredients

- Command-type classification head as a front-end uncertainty gate.
- Dataset structure `(command, scene, uncertainty type)` — SlotAsk can mirror this for slot labels.
- The clear/ambiguous/infeasible split informs SlotAsk's `none / asked-for / rejected` gating.

## Open Questions

- Does CLARA's text-only approach scale to instance-level spatial aliasing (N identical bowls)?
- Would CLARA's classifier transfer to a slot taxonomy (source-object, target-location, action-style)?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**Closest precedent for ambiguity-type classification**, which is exactly the mechanism SlotAsk uses for its slot classifier. CLARA validates that an LLM/VLM-based ambiguity classifier is feasible but crucially leaves the modality-routing question untouched. The SlotAsk contribution relative to CLARA is: (a) slot-typed taxonomy not just ambiguous/clear binary, (b) routing to non-text modalities, (c) integration with diffusion-policy execution not just plan classification.

**Action**: baseline / precursor citation. Frame SlotAsk as "CLARA generalized to multimodal hint routing over a diffusion-policy backbone".
