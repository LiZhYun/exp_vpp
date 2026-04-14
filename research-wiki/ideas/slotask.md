---
type: idea
node_id: idea:slotask
name: SlotAsk — Slot-Based Cost-Sensitive Clarification Routing
stage: active
outcome: null
origin_skill: idea-discovery
created_at: 2026-04-11T00:00:00Z
updated_at: 2026-04-11T00:00:00Z
failure_notes: null
based_on: [paper:ask_to_clarify2025, paper:park2023_clara, paper:chisari2025_ambresvlm, paper:ren2023_knowno, paper:liang2024_introplan, paper:ask_before_you_act2025, paper:he2025_ucff, paper:wang2025_thisandthat, paper:vca2026, paper:yin2025_codediffuser]
target_gaps: [G6, G7, G8, G9]
---

# SlotAsk: Slot-Based Cost-Sensitive Clarification Routing

## One-sentence thesis

When a robot decides to ask for clarification, the best hint modality depends on which task slot is under-specified; slot-based routing improves the success-cost tradeoff over fixed-modality clarification for grounding-related ambiguities.

## Core mechanism

- **Pre-task gate**: VLM over (text, scene) → p(ambiguous). If high, ask before execution.
- **Mid-task gate**: diffusion denoising variance σ(s) during execution. If high, halt and request a cheap hint.
- **Slot classifier**: frozen Qwen2-VL-2B → slot ∈ {none, source-object, target-location, action-style}.
- **Routing table (deterministic)**:
  - none → act directly
  - source-object → click
  - target-location → click
  - action-style → video (conditional on pilot evidence)
- **Hint modalities**: {text, click (Gaussian heatmap, no SAM2), video (Wan2.1-VACE features, conditional)}.
- **Pre-task allows all modalities**; mid-task is text/click only.

## Why it's novel

- First manipulation-policy paper using uncertainty-triggered asking AND routing over multiple hint modalities.
- First explicit slot → modality affordance table for robot clarification.
- First cost-calibrated Pareto curve over hint modalities on a VLA-style policy.

## Why it's not a scoop

- CLARA (2023) has the classifier but is text-only.
- Ask-to-Clarify (2025) has the asker router but is text-only and multi-turn.
- AmbResVLM (2025) has binary ambiguity classification + text interaction.
- This&That (2025) has passive 2D pointing.
- DoRO (2022), MIEL (2025): active disambiguation but not in a VLA/DP backbone.

None combine uncertainty + typed classifier + modality routing + policy-level execution.

## Target venue

CoRL 2026 or RSS 2026. NOT ICML/NeurIPS (heuristic affordance table is not principled enough).

## Pre-committed claims

See `claim:slotask_pareto`, `claim:slotask_action_video`, `claim:slotask_learned_routes`, `claim:slotask_variance_gate`.

## Pre-committed pivot plan

1. First pivot (if click dominates on 5/6 tasks in W2 pilot): escalate to harder tasks where click is structurally insufficient (occluded target, orientation-required placement, affordance-dependent action style).
2. Second pivot (if first pivot fails): fall back to `idea:referent_not_demo` (the P1/P2/P3 referent-vs-demonstration paper already in `refine-logs/FINAL_PROPOSAL.md`).

## Compute

- 4070 SUPER 12GB.
- Frozen Wan2.1-VACE-1.3B features (cached).
- Frozen DINOv2 / Qwen2-VL-2B / CLIP.
- Trainable: slot classifier head (MLP on Qwen2-VL features), policy fine-tune (VPP_Policy_DemoGoal).
- Estimated peak VRAM during training: ~5 GB.
- Estimated full experiment matrix: ~150 GPU-hours.

## Timeline

- W1: Fix P0 blockers (LIBERO-Aliased BDDL registration, index alignment, stale tests). Build slot classifier + Gaussian click encoder. Add offline Qwen2-VL-2B inference script. Re-encode Wan features fp16.
- W2: Pilot P1 (modality necessity). Go/no-go on video + first pivot trigger.
- W3: Full experiment matrix (6 tasks × 7 baselines × 3 method variants × 3 seeds × 20-30 episodes).
- W4: Paper writing for CoRL 2026.

## Connections

[AUTO-GENERATED from graph/edges.jsonl — do not edit manually]

## Status

Active, pre-pilot. Codex external review completed (2 rounds, xhigh), mock CoRL 2026 review = 6/10 Weak Accept under outcome B. Proposal at `refine-logs/SLOTASK_PROPOSAL.md`.
