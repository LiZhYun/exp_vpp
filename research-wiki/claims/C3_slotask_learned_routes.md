---
type: claim
node_id: claim:slotask_learned_routes
title: "A learned slot classifier recovers oracle routing performance"
status: reported
confidence: medium
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# Claim

A lightweight MLP head on frozen Qwen2-VL-2B, trained on synthetic LIBERO-Aliased scene-text-slot triples, produces slot labels that match ground-truth labels at ≥85% accuracy, and closes the performance gap between oracle-SlotAsk and learned-SlotAsk to ≤5 absolute pp on task success.

## Testable form

- Classifier slot accuracy ≥ 85% on held-out set.
- `success(oracle-SlotAsk) - success(learned-SlotAsk) ≤ 5 pp` on the main experiment matrix.

## Linked idea

- `idea:slotask`

## Linked experiments

*(none yet)*

## Why it matters

If this fails, SlotAsk becomes an oracle-only result (not deployable), and the paper loses its "learned router recovers oracle" strength point from the mock CoRL review.

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]
