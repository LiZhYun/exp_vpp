---
type: paper
node_id: paper:ren2023_knowno
title: "Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners"
authors: ["Allen Z. Ren", "Anushri Dixit", "Alexandra Bodrova", "Sumeet Singh", "Stephen Tu", "Noah Brown", "Peng Xu", "Leila Takayama", "Fei Xia", "Jake Varley", "Zhenjia Xu", "Dorsa Sadigh", "Andy Zeng", "Anirudha Majumdar"]
year: 2023
venue: "CoRL 2023"
external_ids:
  arxiv: "2307.01928"
  doi: null
  s2: null
tags: [conformal-prediction, llm-planner, ask-for-help, uncertainty, calibration]
relevance: core
origin_skill: research-wiki
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# One-line thesis

Use conformal prediction over an LLM planner's next-step options to produce a calibrated prediction set; if the set has size > 1 the robot asks the human for help, providing statistical guarantees on task completion.

## Problem / Gap

LLM planners hallucinate confidently even when instructions are ambiguous or scene knowledge is insufficient. Need calibrated "I don't know" behavior with formal guarantees.

## Method

- LLM generates candidate next-step plans with confidence scores.
- Conformal prediction calibrates a prediction set at chosen coverage level.
- If |prediction set| > 1: robot asks the human; otherwise executes the single option.
- Zero model fine-tuning; works with frozen LLMs.
- Benchmarked on mobile manipulation and pick-and-place scenarios.

## Key Results

- Statistical guarantees on task completion through conformal coverage.
- Reduces human help required vs naive baselines while maintaining target success rate.
- Shows practical uncertainty calibration for LLM planners.

## Assumptions

- LLM plan-generation space is discrete and enumerable.
- Prediction-set-size is a meaningful proxy for ambiguity.
- Single ask per ambiguous step is sufficient.
- Human is always available and responds via text.

## Limitations / Failure Modes

- **Plan-space only** — doesn't address continuous-action ambiguity in low-level policies.
- Text-only clarification.
- No modality routing.
- Conformal calibration requires a held-out calibration set.
- Doesn't handle ambiguity that the LLM cannot enumerate (unmodeled object identities).

## Reusable Ingredients

- Conformal prediction as an uncertainty-gating mechanism (direct alternative to diffusion denoising variance for SlotAsk).
- "Prediction set size > 1 → ask" as a principled ask-trigger rule.
- Calibration-set protocol.

## Open Questions

- Would conformal prediction on diffusion-policy *action* outputs work better than on LLM plan outputs?
- Can the prediction-set-size trigger extend to multi-modal hint selection (size → which modality)?

## Claims

*(not yet encoded)*

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Relevance to This Project

**Foundational "robot asks for help" work.** KnowNo established that uncertainty-triggered asking is a principled, falsifiable approach with statistical guarantees. Its limitations (plan-level only, text-only) define the specific gap SlotAsk targets: move asking down to the policy level AND extend beyond text. SlotAsk can also use conformal prediction as an alternative / backup to diffusion variance for the ask-gate.

**Action**: cite as the foundational reference for "ask for help" in robotics. Possible ablation: swap diffusion variance for conformal prediction in the SlotAsk gate to compare signal quality.
