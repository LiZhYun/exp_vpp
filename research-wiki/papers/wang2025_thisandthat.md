---
type: paper
node_id: paper:wang2025_thisandthat
title: "This&That: Language-Gesture Controlled Video Generation for Robot Planning"
authors: ["Boyang Wang", "Nikhil Sridhar", "Chao Feng", "Mark Van der Merwe", "Adam Fishman", "Nima Fazeli", "Jeong Joon Park"]
year: 2025
venue: "ICRA 2025"
external_ids:
  arxiv: "2407.05530"
  doi: null
  s2: null
tags: [video-generation, deictic, pointing, gesture, disambiguation, manipulation, controlnet]
relevance: core
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

Combine 2D pointing gestures ("this" → point1, "that" → point2) with deictic language to resolve instance-level ambiguity, then generate a controllable video plan via a ControlNet-adapted video diffusion model that the robot executes.

## Problem / Gap

People naturally point when giving instructions ("give me that cup"). Pure language instructions are ambiguous and verbose; pure gestures lack the action context. Need a system that uses both.

## Method

- Input: language instruction + 2 static 2D points ("this"=source, "that"=destination) marked on the first frame.
- ControlNet-adapted video diffusion model generates a full task video conditioned on (language, points, first frame).
- Robot execution module translates the video plan into actions.
- Evaluated on a curated ambiguous pick-and-place benchmark.

## Key Results

- Deictic text + gesture → 87.5% success.
- Language alone → 25% on the same ambiguous tasks (~3.5× gain from pointing).
- Three challenges addressed: unambiguous task communication, controllable video generation, visual-plan-to-action translation.

## Assumptions

- 2D points on the first frame are sufficient to disambiguate.
- User always provides points (no ask mechanism — the gestures are always-on inputs).
- Video generation quality is sufficient for plan execution.
- Two-point vocabulary (source / destination) covers relevant ambiguity.

## Limitations / Failure Modes

- **Points are always required**; no adaptive gating.
- **Two points only** — can't handle action-style or attribute ambiguity.
- Dependent on video generation quality.
- No alternative modalities (no video clip, no sketch, no text clarification).
- Explicitly notes "gesture alone does not fully define the task" but doesn't test this with a zero-gesture control on unambiguous text.

## Reusable Ingredients

- Deictic framing: "gesture = referent, language = action".
- 2-point disambiguation primitive (can be subsumed in SlotAsk's click modality).
- ControlNet-adapted video diffusion as a visual plan generator.

## Open Questions

- Is the 2-point format optimal, or would a single click (source or destination) suffice for some ambiguity types?
- Is there a zero-crossing test — does pointing add benefit on *unambiguous* text?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**The conceptual root of SlotAsk's click modality.** This&That established the frame of "gesture as referent". SlotAsk extends this by (a) making the click modality one option among several, not always-on, (b) deciding when to ask for it based on uncertainty, (c) distinguishing source-object vs target-location slots explicitly. Already the primary reference in `refine-logs/FINAL_PROPOSAL.md`.

**Action**: cite as the foundational reference for 2D-point disambiguation. Baseline for the `always-click` condition in the SlotAsk experiment matrix.
