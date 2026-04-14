---
type: claim
node_id: claim:slotask_pareto
title: "Slot-based routing Pareto-dominates fixed clarification on grounding ambiguities"
status: reported
confidence: medium
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# Claim

On a benchmark of source-object and target-location ambiguities, slot-based routing (SlotAsk) improves the success-vs-cost Pareto frontier over every fixed-modality clarification baseline at matched user cost.

## Testable form

For task families `T ∈ {source-object, target-location}`:
`success(SlotAsk, T | cost=c) ≥ max_m success(always-m, T | cost=c) ∀ c`

Where `m ∈ {text, click, video}` and cost is in median human-seconds per hint.

## Linked idea

- `idea:slotask` (primary)

## Linked experiments

*(none yet — pending W3 full experiment matrix)*

## Evidence

*(none yet — pre-committed claim)*

## Venue implication by outcome

- **Supported**: Strong CoRL main-track paper.
- **Partial**: Weak Accept (CoRL poster).
- **Invalidated**: Pivot or abandon.

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]
