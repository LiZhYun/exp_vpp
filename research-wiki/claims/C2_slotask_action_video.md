---
type: claim
node_id: claim:slotask_action_video
title: "Action-style ambiguity requires video hints, not just text/click"
status: reported
confidence: low
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
---

# Claim

On tasks where the object and location are clear but the manipulation style is underspecified (e.g., "close the drawer" — slam vs slow), a 1-second video hint gives significantly better success than text or click clarifications at matched cost.

## Testable form

For task family `action-style`:
`success(SlotAsk with video | c) > max(success(always-text | c), success(always-click | c))`
with effect size ≥ 10 pp at 3 seeds.

## Linked idea

- `idea:slotask`

## Linked experiments

*(none yet — pending W2 pilot + W3 full matrix)*

## Pre-committed fallback

If W2 pilot shows no regime where video clearly wins → **drop video from SlotAsk main paper** and reduce to 2-modality {text, click}.

## Confidence: low

This is the weakest of the four SlotAsk claims. Codex reviewer explicitly warned: "Do not promise video until it earns its place."

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]
