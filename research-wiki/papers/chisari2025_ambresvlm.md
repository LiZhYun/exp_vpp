---
type: paper
node_id: paper:chisari2025_ambresvlm
title: "Robotic Task Ambiguity Resolution via Natural Language Interaction (AmbResVLM)"
authors: ["Eugenio Chisari", "Jan Ole von Hartz", "Fabien Despinoy", "Abhinav Valada"]
year: 2025
venue: "IROS 2025"
external_ids:
  arxiv: "2504.17748"
  doi: null
  s2: null
tags: [clarification, vlm, scene-grounding, ambiguity, real-robot, manipulation]
relevance: core
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

Ground language goals in the observed scene via a VLM, classify the (task, scene) as ambiguous vs not, and resolve via natural-language interaction — improves real-robot success 69.6% → 97.1%.

## Problem / Gap

Ambiguous task descriptions misinterpret at the instance level in real robot deployments and cause downstream policy failures before they're detectable.

## Method

- VLM processes (task description, image observation).
- First reasoning step: ground task-relevant objects in the visual observation.
- Second step: binary classification — task-image pair is ambiguous or not.
- If ambiguous: natural-language interaction with the user for disambiguation.
- If not: pass to downstream policy.

## Key Results

- Real-robot success rate: 69.6% (baseline, no disambiguation) → 97.1% (with AmbResVLM).
- Demonstrates that scene-grounded pre-execution ambiguity detection reliably improves success.

## Assumptions

- Binary ambiguity classification is sufficient (no type distinctions).
- Text interaction resolves the ambiguity adequately.
- VLM can ground task-relevant objects in cluttered scenes.

## Limitations / Failure Modes

- **Binary classifier** (not typed); loses modality-matching information.
- **Text-only clarification**.
- No explicit cost model / ask-rate trade-off.
- Single interaction per episode; no sequential escalation.
- Real-robot benchmark isn't explicitly ambiguity-controlled (e.g., no N-way aliasing).

## Reusable Ingredients

- Scene-grounded VLM ambiguity detection front-end — SlotAsk can use the same approach but predict a slot label instead of binary.
- Real-world success-rate jump (69.6 → 97.1) as a target baseline for the SlotAsk real-world extension if it happens.

## Open Questions

- How much of the 69.6→97.1 gain comes from better grounding vs actual clarification information?
- Would visual hints (click, sketch) outperform text in the same scene grounding task?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**Closest real-robot text-clarification benchmark.** SlotAsk's pre-task ambiguity detection can use the same VLM scene-grounding approach, then replace the binary classifier with a typed slot classifier and the text dialog with modality routing. If we get real-robot results, AmbResVLM's 69.6→97.1 is the bar to beat.

**Action**: treat as a real-world baseline and precursor to the scene-grounding front-end.
