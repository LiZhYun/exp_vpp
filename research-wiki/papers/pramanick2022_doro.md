---
type: paper
node_id: paper:pramanick2022_doro
title: "DoRO: Disambiguation of Referred Object for Embodied Agents"
authors: ["Pradip Pramanick", "Chayan Sarkar"]
year: 2022
venue: arXiv
external_ids:
  arxiv: "2207.14205"
  doi: null
  s2: null
tags: [referential-disambiguation, multi-view, active-query, embodied, grasping]
relevance: related
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

Aggregate observations from multiple scan views to detect referential ambiguity in grasping tasks and actively generate a clarifying query (text) to resolve which grounded object the user meant.

## Problem / Gap

Robot grasping commands often refer to "the object" in scenes with multiple candidates. Single-view perception misses disambiguating features.

## Method

- Robot scans the scene from multiple views.
- Grounds all candidate objects across views.
- Detects ambiguity when multiple grounded candidates match the command.
- Generates a text clarifying question using the distinguishing features of the candidates.
- Interactive: user answers, robot proceeds.

## Key Results

- Multi-view scanning increases grounding candidate set compared to single-view.
- Text clarification resolves the remaining ambiguity.
- Demonstrated on tabletop grasping.

## Assumptions

- Text clarification is sufficient.
- Objects can be distinguished by visual attributes (color, position, size).
- Multi-view scanning is feasible.

## Limitations / Failure Modes

- **Text-only clarification** — no click/sketch/video.
- Rule-based query generation (limited flexibility).
- Single-turn typically.
- Grasping-task-specific.

## Reusable Ingredients

- Multi-view grounding for referential candidate enumeration.
- Rule-based clarifying-question generator using distinguishing attributes.

## Open Questions

- Would DoRO's multi-view candidate enumeration work as a slot detector for SlotAsk?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**Codex reviewer R1 flagged this as an adjacent-missed paper.** DoRO has the "actively asks for clarification on referential ambiguity" component that SlotAsk builds on. The SlotAsk novelty vs DoRO is: (a) typed slot taxonomy not just referential, (b) multimodal hint choice not just text, (c) diffusion-policy integration not just grasping. Weakens any "first active disambiguation" framing.

**Action**: cite as an adjacent precursor in related work. Narrow the "first" language in SlotAsk's claim accordingly.
