---
type: idea
node_id: idea:referent_not_demo
name: Videos as Referents, Not Demonstrations (P1/P2/P3)
stage: active
outcome: null
origin_skill: research-refine
created_at: 2026-04-10T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
failure_notes: null
based_on: [paper:wang2025_thisandthat, paper:yin2025_codediffuser]
target_gaps: [G1, G2, G3, G10]
---

# Videos as Referents, Not Demonstrations

## One-sentence thesis

Short video clips conditioning a robot policy on ambiguous text act as *referent pointers* (identifying which target the text refers to) rather than *demonstrations* (showing how to execute) — testable via three falsifiable predictions.

## Three falsifiable predictions

- **P1 Prefix Sufficiency**: a 1-second video prefix works as well as the full video. If true, the video is pointing at a target, not showing how to act.
- **P2 Embodiment Irrelevance**: real human hand video ≈ synthetic pointer overlay ≈ static highlighted image give comparable benefit. If true, embodiment and motion are irrelevant.
- **P3 Conditional Usefulness**: video gives zero benefit on unambiguous text and gain grows monotonically with task aliasing (Gini impurity of task posterior).

## Theorem

Under L2 action loss and regular simplex action prototypes: `Gain = (Δ²/2)(E_v[Σ p²(z|t,s,v)] - Σ p²(z|t,s))`. Verified analytically + empirically in `synthetic_bayes_test/`.

## Status

Active. Score 8/10 on `refine-logs/FINAL_PROPOSAL.md` after 3 rounds of refinement. 5 P0 blockers on LIBERO-Aliased benchmark remain (BDDL registration, index alignment, etc.).

## Relationship to SlotAsk

- Referent-vs-demo is the *passive* counterpart to SlotAsk's *active* asking.
- P2 tests 3 modalities (video/pointer/static) passively side-by-side.
- SlotAsk extends P2 from passive evaluation to active selection.
- **Backup plan**: if SlotAsk fails in W2 pilots, fall back entirely to this idea.

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]
