---
type: idea
node_id: idea:factorask
name: FactorAsk — Factored Policy Uncertainty → Modality Routing
stage: proposed
outcome: null
origin_skill: idea-discovery
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
failure_notes: null
based_on: [paper:he2025_ucff, paper:ask_before_you_act2025, paper:ren2023_knowno]
target_gaps: [G6, G7]
---

# FactorAsk: Factored Policy Uncertainty → Modality Routing

## One-sentence thesis

Decompose the policy's belief over the latent task variable `z` into factored components (which object, where, what action), compute per-factor entropy, and match the highest-entropy factor to its optimal hint modality.

## Core mechanism

- Structured latent `z = (z_object, z_location, z_action)`.
- Per-factor entropy estimation via posterior inference or a trained factored probe.
- Highest-entropy factor selects the hint modality via the same affordance table as SlotAsk.
- Softer routing than SlotAsk's hard classifier output.

## Relationship to SlotAsk

- SlotAsk uses a discrete classifier over slot labels.
- FactorAsk uses continuous per-factor entropy.
- Both route to the same affordance table.
- FactorAsk is scientifically cleaner (principled uncertainty decomposition) but harder to implement (needs factored belief estimator).

## Why it's the backup

- Harder to implement: requires training a factored posterior approximator or running proper posterior inference.
- Pilot experiments are riskier on a 4-week timeline.
- More dependence on a clean structured latent space.

## When to pivot to FactorAsk

- If SlotAsk's discrete classifier fails on a slot type but factored entropy provides a useful signal.
- Or if reviewers specifically push for a more principled uncertainty decomposition.

## Compute

Similar to SlotAsk, plus ~2× for factored posterior inference.

## Status

Proposed. Reserved as a backup to SlotAsk. Partially inherited framing from SlotAsk per Codex reviewer advice ("steal FactorAsk's framing" — slot/factor based types).

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]
