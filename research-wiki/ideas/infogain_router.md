---
type: idea
node_id: idea:infogain_router
name: InfoGain Router — EIG-Calibrated Modality Selection
stage: proposed
outcome: null
origin_skill: idea-discovery
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
failure_notes: null
based_on: [paper:ren2023_knowno, paper:he2025_ucff]
target_gaps: [G6, G8]
---

# InfoGain Router: Expected-Information-Gain Calibration

## One-sentence thesis

For each candidate hint modality, train an info-gain probe that predicts the drop in policy action-entropy after receiving that modality; route to the modality with the highest ratio of expected gain to modality cost.

## Core mechanism

- Info-gain probe per modality: `g_m(text, scene) = E[H(action | before) - H(action | after m)]`.
- Cost `c_m` per modality (from wall-clock seconds).
- Route to modality `argmax_m g_m / c_m`.
- Expected-utility selection.

## Why it's interesting

- Rigorous information-theoretic framing.
- Cost-calibrated routing is principled.
- No need for a discrete slot taxonomy.

## Why it's not the lead idea

- Requires collecting (before-hint, after-hint) posterior triples per modality to train the info-gain probes.
- More infrastructure than SlotAsk.
- Reviewer noted: better as a follow-up paper after SlotAsk lands.

## Relationship to SlotAsk / FactorAsk

- SlotAsk: discrete slot → fixed modality mapping.
- FactorAsk: continuous factor entropy → fixed mapping.
- InfoGain: continuous per-modality gain prediction → dynamic mapping.

## Compute

Higher than SlotAsk. Need to train N info-gain probes (one per modality × one per task type).

## Status

Proposed. Reserved as a follow-up direction.

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]
