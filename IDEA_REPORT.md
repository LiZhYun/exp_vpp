# Idea Discovery Report — Interactive Multimodal Hint Asking

**Direction**: Video causally resolves aliasing in task text; other hint formats (pointer, marker) do too; extend to an **interactive** setting where the robot checks its own text uncertainty and, when unsure, asks for a hint in the most useful modality. Built on VLAs and imitation-learning policies (DP / flow matching / ACT).

**Date**: 2026-04-11
**Pipeline state**: Phases 1 (lit survey) → 2 (idea generation) → 3 (novelty check) → 4 (external review via Codex, 2 rounds xhigh) → 4.5 (refined proposal) → 5 (final report). **Complete.**
**Context**: Project already has `refine-logs/FINAL_PROPOSAL.md` at score 8.0/10 framing "video as referent" with three falsifiable predictions (P1 prefix sufficiency / P2 embodiment irrelevance / P3 monotonic-in-ambiguity gain). This report extends that with an interactive layer.
**Refined top proposal**: `refine-logs/SLOTASK_PROPOSAL.md` (post-review pivot from "TypedAsk" to "SlotAsk").
**External review**: Codex threadId `019d7bdc-03c2-75a1-9675-b40e72b637af`. Two rounds of xhigh-reasoning critique. Score after revision: 6/10 Weak Accept (CoRL 2026 format, under the B-outcome scenario).

---

## Executive Summary

The literature has three converging but non-overlapping threads: (1) passive multimodal inputs (This&That, CodeDiffuser, VCA, RoVI, Interleave-VLA); (2) active text-only clarification (KnowNo, IntroPlan, CLARA, AmbResVLM, Ask-to-Clarify, Ask-Before-You-Act, MIEL, DoRO); (3) passive uncertainty quantification (Failure-Aware VLA, Uncertainty-Comes-for-Free, SafeVLA). **No manipulation-policy paper in 2023-2026 uses uncertainty to decide whether to ask AND routes across multiple non-text hint modalities based on which task slot is under-specified.** That narrow gap is where this project should live.

**Recommended top idea (post-review) — SlotAsk** *(refined from "TypedAsk" based on Codex round 1+2 feedback)*:
A diffusion-policy denoising-variance gate decides *whether* to ask for clarification; a frozen Qwen2-VL-2B slot classifier identifies *which* task slot is under-specified (from `{none, source-object, target-location, action-style}`); a deterministic affordance table then routes the clarification request to the cheapest sufficient hint from `{text, click, video}`. **Core defensible claim**: *"When a robot decides to ask for clarification, the best hint modality depends on which task slot is under-specified; on our benchmark, slot-based routing improves the success-cost tradeoff over fixed-modality clarification for grounding-related ambiguities."* Full proposal in `refine-logs/SLOTASK_PROPOSAL.md`. Target venue: **CoRL 2026 / RSS 2026** (not ICML/NeurIPS).

**Key changes from initial "TypedAsk" after Codex review**:
1. Renamed TypedAsk → **SlotAsk** (narrower, more honest).
2. Taxonomy reframed from "ambiguity types" to **task slots** (`source-object`, `target-location`, `action-style`), matching the evaluable families in the benchmark.
3. **Dropped `attribute` slot** from the main paper (not in the benchmark; evidence must match claim).
4. **Added explicit `none` option** (act without asking) — SlotAsk is now a decision policy, not forced asking.
5. **Merged click + marker** into a single `click` modality (Gaussian heatmap encoder).
6. **SAM2 dropped** from the main paper (feasibility on 12GB); Gaussian click heatmap instead.
7. **Video kept only conditionally** — if the W2 pilot shows action-style ambiguity genuinely needs video, otherwise drop to 2-modality paper.
8. **Added budget-matched baselines**: `gate+text`, `gate+click`, `gate+video` (so that asking-vs-acting and routing-vs-fixed are not confounded).
9. **Pareto x-axis fixed** as median human seconds per hint (measured on 5 users × 10 examples).
10. **Pre-committed claims matrix** (A-E outcomes) to prevent post-hoc rationalization.
11. **Pre-committed pivot plan** if click dominates early pilots.

**Backup plan**: The existing `refine-logs/FINAL_PROPOSAL.md` (P1/P2/P3 referent-vs-demonstration paper at 8/10) remains the fallback if SlotAsk dies in W2 pilots.

---

## Literature Landscape (condensed)

Full survey in `refine-logs/interactive-hints-lit-survey.md`. Highlights:

| Axis | Closest prior | What they have | What they lack vs user thesis |
|---|---|---|---|
| Active text clarification | KnowNo, IntroPlan, AmbResVLM, Ask-to-Clarify | Uncertainty-triggered text asking | Text-only. No modality choice. |
| Active physical correction | Ask Before You Act, UCFF | VLA entropy / diffusion variance → teleop ask | Always teleop. No language ambiguity handling. |
| Passive visual hint | This&That, CodeDiffuser, VCA, RoVI, Interleave-VLA | Rich visual input modalities | Never asks; user provides. |
| Ambiguity taxonomies | ClearVQA, Talk-to-Resolve, AmbResVLM | Linguistic categories | Not mapped to hint modality affordances. |

Existing project asset: **LIBERO-Aliased** — a continuous-spatial-ambiguity benchmark (N ∈ {1,2,4,8} identical bowls; 15 BDDL files generated, blockers remain). This is the natural evaluation vehicle for an active-asking layer.

---

## Brainstormed Ideas (12 total)

### Tier A — build on existing codebase, strong novelty

#### 🏆 Idea 2 — TypedAsk: Ambiguity-Type Classifier + Hint Affordance Table *(RECOMMENDED)*

**One-line**: A frozen-VLM-based classifier tags each (text, scene) with one of ~5 ambiguity types, and an affordance table routes to request the cheapest sufficient hint modality among {text, click, bbox/marker, 1-sec video}.

**Why it's the right starting point**:
- **Novelty**: No prior work maps ambiguity *types* to *hint modalities*. Most competitors either (a) use fixed-modality asking (text or teleop) or (b) consume multimodal hints passively. TypedAsk is the first to do the matching.
- **Interpretability**: The affordance table is the contribution — a figure that reviewers can discuss. Not a black-box asker.
- **Feasibility**: Frozen VLM (Qwen-VL or CLIP-Qwen family) + a small classifier head + minor changes to `VPP_policy_demo_goal.py`. Fits 4070 12GB.
- **Directly extends existing P2**: The FINAL_PROPOSAL.md's "Embodiment Irrelevance" prediction already tests human-hand-video / synthetic pointer / static highlight as *passive side-by-side variants*. TypedAsk makes them *active adaptive choices*.

**Ambiguity taxonomy (5 types)**:
1. **Referential** ("the bowl") — N indistinguishable copies → optimal hint: click or marker (spatial indexing).
2. **Spatial** ("on the left") — multiple valid targets → optimal hint: click / overlay marker.
3. **Attribute** ("the red one") — multiple candidates differ by property → optimal hint: text ("which color?").
4. **Action / affordance** ("put it away") — multiple plausible executions → optimal hint: 1-sec video prefix.
5. **Referent + Action** (joint) — both underspecified → optimal hint: 1-sec video + click.

**Affordance table example**:
```
Type         | Best modality  | Cost | Fallback
-------------|----------------|------|----------
Referential  | Click/marker   | 1    | Text enumeration
Spatial      | Marker overlay | 1    | Click
Attribute    | Text prompt    | 0.5  | Marker + text
Action       | 1-sec video    | 3    | Sketch of trajectory
Joint        | Video + click  | 4    | Sequential (click, then video)
```

**Training pipeline**:
1. Annotate LIBERO-Aliased scenes with ambiguity type labels (automated: scene has N identical objects → referential; multiple color variants → attribute; multiple valid drop zones → action; etc.).
2. Freeze a VLM (CLIP-Qwen or Qwen2-VL-2B), train a 2-layer classifier head on (text, scene) → type.
3. Hard-code the initial affordance table; learn weights on the table later if time permits.
4. For each type → modality pair, route to the corresponding hint encoder (existing: Wan features for video; add: SAM2 click encoder; add: marker overlay encoder).
5. Condition the diffusion policy (`VPP_Policy_DemoGoal`) on the selected hint.

**Evaluation** (piggybacks on existing LIBERO-Aliased + extensions):
- **Block 1 — Oracle ambiguity type**: Assume the taxonomy is known. Measure success rate per (ambiguity type, hint modality) matrix. Confirms the affordance table is right.
- **Block 2 — Learned classifier**: Replace oracle with the classifier. Measure success loss vs oracle.
- **Block 3 — Baseline comparisons**: Always-text (AmbResVLM-style), always-click (VCA-style), always-video (existing VPP_DemoGoal). TypedAsk should Pareto-dominate on success/effort.
- **Block 4 — Wrong-modality stress test**: Deliberately route spatial ambiguity to text, attribute ambiguity to video. Success should drop — proving the routing matters.
- **Block 5 — Calibration**: Hint-rate vs success trade-off curve. Find the knee.

**Estimated pilot (≤2h GPU)**:
- Small synthetic 2-type, 2-modality sanity check on a toy LIBERO-Aliased N=4 subset. Can be done on 4070 12GB.
- **Pilot hypothesis**: Requesting a click resolves ≥80% of spatial ambiguity on N=4, while text clarification resolves ≤40% (because "the one in the middle" is still ambiguous).
- **Go/no-go**: If pilot shows no gap between modalities on spatial ambiguity, pivot to Idea #11.

**Novelty status (pre-check)**: Clear gap vs Ask-to-Clarify (text-only), AmbResVLM (text-only), RoVI (passive), Interleave-VLA (passive), VCA (click-only), This&That (point-only). Closest: RoVI (multi-symbol sketch) + AmbResVLM (VLM classifier) — but neither does modality routing.

---

#### Idea 11 — FactorAsk: Factored Policy Uncertainty → Modality Routing *(BACKUP)*

**One-line**: Decompose the policy's belief over the latent task variable `z` into factored components (which object, where, what action), compute per-factor entropy, and match the highest-entropy factor to its optimal hint modality.

**Why it's strong**:
- Cleaner scientific framing: entropy is a well-defined quantity; factored entropy is principled.
- Falsifiable: if the factor-modality match is wrong, success should drop.
- Directly extends the Gini-probe already built in `refine-logs/FINAL_PROPOSAL.md`.

**Why it's the backup**:
- Harder to implement (need factored belief estimator — requires training or posterior inference).
- More dependence on having a clean structured latent space.
- Pilot experiments riskier.

**Comparison with TypedAsk**:
- TypedAsk uses a *classifier* over discrete ambiguity types.
- FactorAsk uses a *continuous factored entropy* signal.
- Both route to the same affordance table, but FactorAsk's routing is softer and more principled.

---

#### Idea 3 — InfoGain Router: EIG-Calibrated Modality Selection

**One-line**: For each candidate hint modality, train an "info-gain probe" that predicts the drop in policy action-entropy after receiving that modality; route to the modality with highest ratio of info-gain to (modality cost).

**Why it's interesting**: Rigorous information-theoretic framing. Cost-calibrated asking is novel.

**Why not #1**: Requires collecting (before-hint, after-hint) triples for each modality during training, which is a fair amount of extra infrastructure. Better as a follow-up paper after TypedAsk lands.

---

### Tier B — novel but either higher cost or weaker differentiation

#### Idea 1 — Hint-VLA: End-to-End Asker Head on a Pre-trained VLA
- **Core**: Attach a small "asker head" to π₀-FAST or an open-sourced VLA (OpenVLA 7B) that jointly outputs (should I ask?, which modality?, what specifically?).
- **Upside**: Integrated, end-to-end, could become a feature of foundation VLAs.
- **Downside**: Needs a 7B-scale base. 4070 12GB cannot train even OpenVLA-7B. Would need to freeze everything except the head, but that's fine.
- **Status**: Viable if we freeze the VLA. Similar to TypedAsk but with a learned router instead of a taxonomy classifier.

#### Idea 10 — Modality Dropout Training: Robust Policy for Any Hint Subset
- **Core**: Train `VPP_Policy_DemoGoal` with random modality dropout. At inference, actively pick cheapest modality whose absence is *tolerable* (from calibration).
- **Upside**: Single-stage, builds on existing code.
- **Downside**: Training cost is 3-4× baseline (needs multiple modality variants per batch).

#### Idea 7 — CalibHint: Conformal Prediction over Modality Choice
- **Core**: Treat the modality choice as a discrete random variable; use conformal prediction to calibrate a set of "acceptable modalities" per sample, pick cheapest in the set.
- **Upside**: Clean theoretical story, gives statistical guarantees on success.
- **Downside**: Conformal calibration over multimodal outputs is finicky; needs a large calibration set.

---

### Tier C — interesting but scoped out

#### Idea 5 — Adaptive Multi-Turn Asking (POMDP over hints)
- Multi-round sequential asking with a POMDP belief over task latent. Too heavy for one paper; would require RL.

#### Idea 8 — VLM Asker + Diffusion Executor
- Close to Ask-to-Clarify. Less novel unless we specifically add modality routing.

#### Idea 12 — Benchmark-Only Paper
- Systematic Pareto analysis of all hint modalities on LIBERO-Aliased. Useful but less ambitious than a method paper; worth doing as a companion resource.

---

### Tier D — killed at filter stage

#### Idea 4 — Diffusion Gate (ask-or-act only)
- **Killed**: Subsumed by Uncertainty-Comes-for-Free (arXiv 2503.01876). No modality choice, so the contribution is just "move UCFF to LIBERO-Aliased".

#### Idea 6 — PilotFrame (single-marker-frame ask)
- **Killed**: Subsumed by RoVI + VCA. A single marker overlay is already RoVI's hand-drawn circle primitive.

#### Idea 9 — VideoPrefix-as-Ask (only video hint)
- **Killed**: Special case of TypedAsk (#2). Included as the "action ambiguity → video" row of the affordance table.

---

## Novelty Verification — Top Idea (TypedAsk)

Cross-checked against:
- **Ask-to-Clarify (2509.15061)**: Text-only multi-turn dialogue. Different modality space.
- **AmbResVLM (2504.17748)**: Binary ambiguity classifier + text interaction. Different interaction space.
- **CLARA (2306.10376)**: Classifies commands as clear/ambiguous/infeasible + LLM question generation. **Has an ambiguity-type classifier, but text-only disambiguation.** Closest published competitor on the "classify then resolve" pattern.
- **KnowNo / IntroPlan / LAP**: Plan-level conformal prediction, text-only asking. Different problem space (plan vs policy).
- **RoVI (2505.00693) / Interleave-VLA (2505.02152)**: Rich visual instruction, but passive. No asking.
- **CodeDiffuser (2506.16652)**: VLM-generated 3D attention, unilateral disambiguation. No asking.
- **This&That (2407.05530)**: 2D pointing + language → video gen. Points only, passive.
- **VCA (2602.23583)**: Click + SAM2 → diffusion. Click only, passive.
- **Ask Before You Act (Jun'25)**: Token entropy → teleop ask. Physical correction only.
- **Uncertainty Comes For Free (2503.01876)**: Diffusion variance → teleop ask. Physical only.
- **GraphCoT-VLA (2508.07650)**: CoT reasoning over ambiguous instructions. Self-contained, no asking.
- **Gemini Robotics-ER (2503.20020)**: Points as model output (for its own grounding), not an asker. No clarification loop.
- **ClearVQA / Talk-to-Resolve / InViG**: Taxonomy + text dialogue in VQA / grounding space. No robot manipulation, no modality choice.

**Conclusion**: TypedAsk is novel on the (modality-routing × uncertainty-triggered × manipulation-policy) axis. The closest published competitor is **CLARA (RA-L 2023)** which has the classifier but is text-only; **Ask-to-Clarify (Sep 2025)** which has the asker router but is text-only. Neither matches ambiguity type to non-text hint modality. A 4-5 month window before this becomes crowded.

---

## Pilot Plan (Phase 2 → Phase 3)

**Goal**: Collect a quick empirical signal before committing to TypedAsk as the main thesis.

### Pilot P1 — Modality-Necessity stress test *(~1h GPU)*
- Take existing LIBERO-Aliased N=4 with spatial aliasing.
- Feed the policy four variants: (i) text only, (ii) text + oracle click, (iii) text + oracle video (existing Wan-demo pipeline), (iv) text + oracle marker overlay.
- **Pass criterion**: (ii) / (iii) / (iv) all ≥ 70% success; (i) ≤ 40%.
- **Interpretation**: Confirms modalities work and gap exists. If (ii) ≈ (iii), it means for spatial aliasing, a click is as good as a video — supporting TypedAsk's minimalist routing.

### Pilot P2 — Ambiguity classifier sanity *(~30min GPU)*
- Freeze Qwen2-VL-2B. Prompt it with (text, scene image) → (ambiguity type ∈ {referential, spatial, attribute, action, none}).
- **Pass criterion**: ≥80% accuracy on a hand-curated 50-example LIBERO-Aliased test set.
- **Interpretation**: Classifier is usable off-the-shelf. If not, need fine-tuning.

### Pilot P3 — Wrong-modality contrast *(~30min GPU)*
- Same as P1 but route wrong modalities: spatial → text-only, action → click.
- **Pass criterion**: Success should drop to ≤ (i) text-only baseline.
- **Interpretation**: Confirms modality mismatch costs.

**Total pilot budget**: ~2h GPU. Fits under the `PILOT_MAX_HOURS=2` cap in the workflow constants.

---

## Known Blockers (inherited from existing project state)

These are already in `refine-logs/FINAL_PROPOSAL.md` P0 list and carry forward:

1. **LIBERO-Aliased BDDL problem name unregistered** — generator outputs `LIBERO_Aliased_N{N}_z{z}` but LIBERO expects registered classes. Must rename to `LIBERO_Tabletop_Manipulation` before any pilot can run.
2. **Index alignment** — column-major grid positions in generator vs row-major in recording protocol.
3. **No `tools/extract_human_video_features.py`** — referenced but missing.
4. **No click / marker / sketch encoders** — TypedAsk needs SAM2 click encoder + marker overlay encoder (small additions).
5. **Stale tests** — `test_demo_goal_smoke.py` and `test_e2e_sanity.py` target dead API.

These blockers kill any pilot on real LIBERO-Aliased data. Pilots must run on synthetic scenes or after these are fixed (est. 3 days engineering).

---

## Ranked Ideas Summary

| Rank | Idea | Novelty | Feasibility (12GB) | Fit to existing infra | Pilot cost | Status |
|------|------|---------|--------------------|------------------------|------------|--------|
| 🏆 1 | **TypedAsk** (ambiguity-type → modality) | Strong | Yes | High | 2h | **RECOMMENDED** |
| 2 | **FactorAsk** (factored uncertainty → modality) | Strong | Medium | Medium | 3h | Backup |
| 3 | **InfoGain Router** (EIG calibration) | Strong | Medium | Medium | 4h | Follow-up paper |
| 4 | **Hint-VLA** (asker head on pre-trained VLA) | Medium | Yes w/ frozen base | Medium | 3h | Alternative |
| 5 | **Modality Dropout Training** | Medium | Yes | High | 4h | Supplementary |
| 6 | **CalibHint** (conformal over modalities) | Medium | Yes | Low | 3h | Supplementary |
| 7 | **Hint Pareto benchmark** (Idea 12) | Low-Medium | Yes | High | 6h | Companion resource |
| — | Diffusion gate / PilotFrame / VideoPrefix / VLM asker / POMDP | Killed at filter | — | — | — | — |

---

## Recommended Next Step (post-review)

Per Codex reviewer: **execute the SlotAsk proposal in `refine-logs/SLOTASK_PROPOSAL.md`**. Commit to the pre-committed claims matrix. Run W2 pilot P1 (modality-necessity on 6 tasks × 7 baselines × 3 seeds × 10 episodes). Go/no-go on video based on that pilot. If click dominates even on harder tasks, fall back to the existing `refine-logs/FINAL_PROPOSAL.md` P1/P2/P3 story.

**Main risk**: concurrent work. Ask-to-Clarify (Sep 2025) is the closest architectural scaffold and could absorb this idea quickly — pushing fast to CoRL 2026's earliest submission window is important.

---

## Phase 4 — Codex Review Summary (2 rounds, xhigh reasoning)

### Round 1 — initial TypedAsk review
- **Overall score**: 6.4/10 — Revise.
- **Verdict on novelty**: "Probably novel but under a narrower claim than you wrote." Three adjacent papers I missed: DoRO (2022), MIEL / "Take That for Me" (2508.16143), Social Referencing Disambiguation (2025). **None fully scoop** but all narrow the "first active multimodal" phrasing.
- **Attack on core premise**: "Taxonomy looks reverse-engineered from the available modalities." Discrete types is fine as a benchmark device, not a law of nature. Single-optimal-modality-per-type is false in the strong form.
- **Affordance table critique**: Referential ≈ spatial in robotics practice (merge into source-object / target-location). 1-sec video for action ambiguity is often overkill. **Must add a `null / act now` option** — without it, this is not a decision policy, it's forced asking. "Joint = video + click" is bad: should be sequential escalation, cheap first.
- **Feasibility on 12GB**: Fits ONLY if Qwen2-VL-2B and SAM2 are kept off-GPU during training. Suggested: replace SAM2 with a Gaussian click heatmap for a 3-4 week paper.
- **Fatal flaw**: "This paper dies if one cheap modality, almost certainly click, solves nearly everything on your benchmark." The entire typed-routing thesis collapses under that outcome.
- **Idea ranking**: Keep TypedAsk as lead over FactorAsk, but "steal FactorAsk's framing — make the types slot/factor based (`object, location, attribute, action`)."
- **Venue**: "Not an ICML paper. Not a NeurIPS paper unless you upgrade the router from a heuristic affordance table to something more principled. The honest best-case main-track target is CoRL or RSS."

### Round 2 — revised SlotAsk + claims matrix
- **Name**: SlotAsk confirmed (narrower, more honest than TypedAsk).
- **Core defensible claim**: *"When a robot decides to ask for clarification, the best hint modality depends on which task slot is under-specified; on our benchmark, slot-based routing improves the success-cost tradeoff over fixed-modality clarification for grounding-related ambiguities."*
- **Pre-committed claims matrix** (A-E outcomes) — full table in `refine-logs/SLOTASK_PROPOSAL.md`.
- **Pivot plan**: First pivot = escalate to harder tasks where click is structurally insufficient. Second pivot = fall back to `refine-logs/FINAL_PROPOSAL.md` P1/P2/P3.
- **Mock CoRL 2026 review under outcome B**: 6/10, Confidence 4/5, **Weak Accept**. See `refine-logs/SLOTASK_PROPOSAL.md` §"Mock CoRL Review".

**Total reviewer time investment**: 2 rounds, xhigh reasoning. Score progression: TypedAsk 6.4/10 → SlotAsk (revised) 6/10 Weak Accept (= CoRL main-track borderline).

---

## Documents produced in Phases 1-5

- `refine-logs/interactive-hints-lit-survey.md` — full literature survey (~280 lines, 35+ papers)
- `refine-logs/SLOTASK_PROPOSAL.md` — refined SlotAsk proposal with experiment matrix, pre-committed claims, risk register, mock review
- `IDEA_REPORT.md` — this file (Phase 5 final report)
- Codex threadId `019d7bdc-03c2-75a1-9675-b40e72b637af` (2 rounds xhigh)

## Next steps

- **W1** (immediate): Fix P0 blockers (LIBERO BDDL registration, index alignment, stale tests). Implement slot classifier head. Implement Gaussian click heatmap encoder. Re-encode Wan features to fp16. Add offline Qwen2-VL-2B inference script.
- **W2**: Run Pilot P1 on 6 tasks. Make go/no-go decision on video. If click dominates, execute pivot plan (harder tasks → fallback).
- **W3-W4**: Full experiment matrix + paper draft targeting CoRL 2026.
- **Backup**: `refine-logs/FINAL_PROPOSAL.md` P1/P2/P3 referent-vs-demonstration paper.
