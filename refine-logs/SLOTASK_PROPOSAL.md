# SlotAsk: Slot-Based Cost-Sensitive Clarification Routing for Robot Manipulation

**Status**: Interactive extension proposal for `refine-logs/FINAL_PROPOSAL.md`.
**Parent thesis**: Video causally resolves aliasing in task text (referent vs demonstration framing, P1/P2/P3).
**Extension thesis**: When the robot decides to ask for clarification, the best hint modality depends on which task slot is under-specified.
**Target venue**: CoRL 2026 or RSS 2026. NOT ICML/NeurIPS.
**Last updated**: 2026-04-11
**Review source**: Codex threadId `019d7bdc-03c2-75a1-9675-b40e72b637af` (2 rounds, xhigh reasoning, mock CoRL review = 6/10 Weak Accept under outcome B).

---

## Problem Anchor

**Bottom-line problem**: Natural-language instructions in robot manipulation are frequently ambiguous about *which* instance the user means (source-object slot), *where* the robot should go (target-location slot), and *how* the action should be executed (action-style slot). A policy that always asks in one fixed modality (text, click, video) is suboptimal: spatial ambiguity is efficiently resolved by a click, while action-style ambiguity may need a richer hint.

**Must-solve bottleneck**: Existing active-clarification systems (KnowNo, CLARA, IntroPlan, AmbResVLM, Ask-to-Clarify, Ask Before You Act, UCFF) only support **one** clarification modality — text or teleop correction. Passive multimodal-input systems (This&That, CodeDiffuser, VCA, RoVI, Interleave-VLA) handle rich modalities but never **decide** which one to request. No prior system chooses *which* modality to ask for.

**Non-goals**:
- NOT claiming video conditioning is new.
- NOT claiming ambiguity taxonomies are new.
- NOT claiming uncertainty-triggered asking is new.
- NOT tackling multi-turn escalation in the main paper (discussion only).
- NOT claiming generality beyond the tested families.

**Constraints**: Single 4070 SUPER 12GB, 3-4 week effective timeline, LIBERO-Aliased benchmark (with existing P0 blockers that must be fixed first), frozen Wan2.1-VACE-1.3B features for video hints, frozen Qwen2-VL-2B for slot classification (off-GPU during policy training).

---

## One-Sentence Method Thesis

**SlotAsk**: A diffusion-policy denoising-variance gate decides *whether* to ask for clarification; a frozen VLM-based slot classifier identifies *which* task slot is under-specified; a deterministic affordance table then routes the clarification request to the cheapest sufficient hint modality from a fixed set — {text, click, video}.

---

## Defensible Core Claim (post-review)

> When a robot decides to ask for clarification, the best hint modality depends on which task slot is under-specified; on our benchmark, slot-based routing improves the success-cost tradeoff over fixed-modality clarification for grounding-related ambiguities (source-object, target-location).

This is a narrow, falsifiable claim. It does NOT claim a general ambiguity taxonomy, does NOT claim video is essential unless shown, and does NOT overclaim action-style routing.

---

## Slot Taxonomy (4 slots)

| Slot | Definition | Example | Best hint (pre-commit) |
|---|---|---|---|
| `none` | Instruction fully specifies the action given the scene | "pick up the single red bowl on the table" | **Act directly** (no ask) |
| `source-object` | Multiple visually similar candidates for the OBJECT to be manipulated | "pick up the black bowl" with 4 identical bowls | **Click** on target |
| `target-location` | Object is clear but destination is ambiguous | "put it down" with 3 open drop zones | **Click** on location |
| `action-style` | Object and location clear, but the manipulation style / affordance is underspecified | "close the drawer" vs "slam the drawer" | **Video** (1 sec), **IF** pilot shows video necessity; otherwise **text** |

> Reviewer-required correction: `attribute` slot was DROPPED from the main paper because the benchmark does not evaluate it. Talk is cheap — claims must match evidence. Attribute is discussed in limitations only.

> Reviewer-required correction: The `joint` row is gone. Sequential escalation is a discussion point, not a main-paper experimental axis.

---

## Hint Modality Set (3, possibly 2)

| Modality | Encoder | Cost (median seconds) | Notes |
|---|---|---|---|
| `text` | CLIP text encoder | ~3 s | User types a short disambiguation |
| `click` | Gaussian heatmap at click (x,y) | ~1 s | **Merges click+marker** per reviewer advice |
| `video` | Frozen Wan2.1-VACE-1.3B features | ~8 s | **Kept only if pilot shows necessity** |

If the pilot does NOT show a family where video clearly wins, drop video from the main paper. Reviewer's phrase: "A 2-modality paper is better than a fake 3-modality paper."

**SAM2 is NOT in the main paper**. Click is encoded as a 2D Gaussian heatmap at the clicked point, concatenated to the observation tokens. This was dropped per reviewer feasibility concern — SAM2 + Qwen2-VL + diffusion policy co-resident would OOM on 12GB.

---

## Architecture

```
OFFLINE (once per episode):
  Classifier: Qwen2-VL-2B frozen, 4-bit or CPU inference
    Input: (text instruction, scene RGB)
    Output: slot label ∈ {none, source-object, target-location, action-style}
  
ONLINE (every policy step):
  State: robot cameras → DINOv2 → obs tokens
  Policy: VPP_Policy_DemoGoal (unchanged base) → GCDenoiser → candidate action chunk
  Uncertainty gate: compute denoising variance σ(s) over K=4 noise samples
    If σ(s) < τ: act
    If σ(s) ≥ τ AND slot == none: act (classifier says no ambiguity)
    If σ(s) ≥ τ AND slot != none: ASK
  Routing: deterministic table
    slot == source-object → request a click
    slot == target-location → request a click
    slot == action-style → request a video (if kept) or text (if video dropped)
  Hint consumption:
    text hint → CLIP text embedding → concatenate to goal token
    click hint → Gaussian heatmap at (x,y) → concatenate to obs tokens
    video hint → Wan features (offline) → cross-attend to action tokens
  Re-plan: call policy again with hint, commit action
```

The policy backbone is **unchanged** from `VPP_Policy_DemoGoal.py`. SlotAsk is an additional gating and routing layer on top. The hint encoders are swappable.

---

## Training Protocol

### Stage 1 — Train slot classifier (1 day)
- Freeze Qwen2-VL-2B.
- Generate synthetic supervision for LIBERO-Aliased: each scene's BDDL is parsed to determine the ground-truth slot (N identical bowls → source-object; multiple drop zones → target-location; etc.).
- Train a small (1-layer MLP) head on frozen Qwen2-VL-2B features.
- Target: ≥85% slot classification accuracy on a held-out set.

### Stage 2 — Train diffusion policy with dropout hint consumption (2-3 days)
- Base: `VPP_Policy_DemoGoal` with the existing Wan feature pipeline.
- Per batch: 25% no hint, 25% text hint, 25% click hint, 25% video hint.
- Loss: standard EDM score matching, no auxiliary losses.
- Dropout forces the policy to consume any single modality.
- Frozen: Wan DiT, DINOv2, CLIP, Qwen2-VL-2B. Trainable: obs cross-attn, hint fusion, GCDenoiser.

### Stage 3 — Calibrate uncertainty gate (few hours)
- On a calibration set, sweep τ over denoising-variance quantiles.
- Pick τ such that the ask-rate matches a target budget (e.g., 20% or 40%).
- Report success-cost curve at multiple τ values.

### Stage 4 — Evaluate routing (1 day)
- Fix τ, evaluate each baseline and SlotAsk on the full task matrix.

---

## Experiment Matrix (minimum viable paper)

Per reviewer R2.1: 6 tasks, 3 seeds, 20-30 episodes, budget-matched baselines.

### Tasks (6 total, 2 per family)
- **source-object** (spatial grounding of the object to pick):
  - T1: LIBERO-Aliased N=4 identical bowls, pick the target bowl → place in tray.
  - T2: LIBERO-Aliased N=4 identical cups with different colors (red target), pick the red cup → place in drawer.
- **target-location** (spatial grounding of the destination):
  - T3: Single bowl, 4 identical drop zones on the shelf, place bowl at target zone.
  - T4: Single cup, 3 distinguishable open drawers, place cup in the target drawer.
- **action-style** (affordance / manipulation mode):
  - T5: Close a sliding drawer slowly vs forcefully (same target, different style preferred).
  - T6: Place a bowl upright vs inverted (same object, same location, different style).

### Baselines (7)
1. `no-ask`: policy acts without clarification (text-only VPP-DemoGoal baseline).
2. `always-text`: always ask for text clarification (AmbResVLM/Ask-to-Clarify analog).
3. `always-click`: always ask for a click (VCA analog).
4. `always-video`: always ask for a video clip (Vid2Robot / existing VPP-DemoGoal analog).
5. `gate+text`: uncertainty gate + always ask for text when asking (budget-matched to SlotAsk).
6. `gate+click`: uncertainty gate + always ask for click when asking (budget-matched).
7. `gate+video`: uncertainty gate + always ask for video when asking (budget-matched).

### Method variants (3)
- `oracle-SlotAsk`: ground-truth slot label + deterministic affordance table.
- `learned-SlotAsk`: Qwen2-VL-2B classifier + deterministic table.
- `wrong-SlotAsk`: permuted affordance table (diagnostic, should hurt).

### Non-negotiable ablations
- Oracle vs learned router (measures classifier slack).
- Wrong/permuted affordance table (proves routing matters).
- None-gate variants: never ask / always ask / gated ask.
- Success vs user-cost (empirical wall-clock seconds) Pareto curve.

### Appendix-only
- Full N ∈ {1, 2, 4, 8} scaling on T1, T3.
- Classifier confusion matrices.
- Hint budget sensitivity (τ sweep).
- Click vs marker variants (if we did split them).
- Embodiment variants under P2 framing (carryover from `FINAL_PROPOSAL.md`).

---

## Pre-committed Claims Matrix (R2.2)

| Outcome | Strongest honest claim | Venue | Next step |
|---|---|---|---|
| **A. Best** — oracle-SlotAsk Pareto-dominates every fixed modality; learned tracks oracle (≤5% gap); wrong-table hurts ≥15pp. | "Slot-based cost-sensitive clarification routing Pareto-dominates any fixed clarification modality across multiple ambiguity families, and a learned router recovers oracle routing with minimal loss." | Strong CoRL main-track; RSS plausible. | Add one real-user latency study + harder held-out family. |
| **B. Good** — oracle dominates on 2/3 families (object, location), not action-style; learned tracks oracle; wrong-table hurts 8-15pp. | "Slot-based routing improves the success-effort tradeoff for grounding ambiguities (source-object, target-location), but we do not find convincing evidence that action-style ambiguity requires a richer modality on the current benchmark." | CoRL poster / borderline weak accept; RA-L fallback. | Reframe around grounding-slot clarification. Move action-style to limitations. |
| **C. Medium** — click alone dominates object/location; text does attribute; video adds nothing. | "In our benchmark, instance-level ambiguity is largely resolved by a single click; richer routed modalities and video add no measurable benefit." | Not a method paper. Possibly benchmark/negative-result if analysis is deep. | Pivot: make it about click sufficiency + ambiguity scaling, OR create harder tasks where click provably insufficient. |
| **D. Bad** — click always wins; routing never beats always-click within error bars. | "We find that asking helps, but choosing the clarification modality does not outperform a fixed click clarifier within error bars." | Workshop. | Abandon routing thesis. Don't rationalize. |
| **E. Worst** — uncertainty gate miscalibrated; oracle routing fails. | "On this benchmark, uncertainty-triggered routed clarification does not reliably improve over simple baselines; the chosen uncertainty signal and slot-modality decomposition are not sufficient." | Not ready. | Stop. Rebuild task family OR return to original P1/P2/P3 thesis. |

These claims are **committed before running experiments**. The goal is to prevent post-hoc rationalization.

---

## Pivot Plan (R2.3)

**First pivot (if early pilots show click dominates on 5/6 tasks):**
- **Escalate to harder tasks** where click is structurally insufficient:
  - Same visible target, different valid grasps or placements (requires action-style discrimination).
  - Destination requires orientation or contact mode, not just a point.
  - Occluded / partially observed state where a click cannot convey the needed latent variable.
- If click still wins on the harder tasks, the thesis is wrong (not just under-challenged).

**Second pivot (if first pivot also fails):**
- Fall back to the **original `refine-logs/FINAL_PROPOSAL.md`** (P1 prefix sufficiency, P2 embodiment irrelevance, P3 monotonic-in-ambiguity gain).
- This thesis does NOT depend on cross-modality routing being real. It's a cleaner scientific story that survives even if SlotAsk dies.

**Explicitly NOT pivots we would take**:
- FactorAsk-lite (better uncertainty decomposition doesn't help if modality frontier collapsed).
- Pure user-study paper (weak without a method).
- "Click is all you need" (only a fallback, not a first pivot).

---

## Pareto Curve Instrument (R2.4 → R2.1 point 7)

**Primary x-axis**: median human seconds per hint, measured with a fixed UI/protocol.

- `text`: 3 seconds (typing a short disambiguation, verified on 5 users × 10 examples pilot).
- `click`: 1 second (single mouse click, verified on 5 users × 10 examples pilot).
- `video`: 8 seconds (show a 1-second clip of the target action being performed).

**Y-axis**: task success rate.

**Secondary annotation**: ask rate (queries per episode).

**Supplementary**: post-hoc burden questionnaire (optional, not primary).

Per reviewer: "description length is theoretically cute but useless here" and "cognitive load is too subjective." Wall-clock seconds is the only defensible primary.

---

## Novelty (post-review narrowing)

**Defensible "first-to" claims**:
1. First manipulation-policy paper that uses uncertainty to decide *whether* to ask AND, conditional on asking, routes across multiple hint modalities.
2. First paper to show that routing beats the best fixed modality at matched user cost (if A/B outcome).
3. Budget-matched Pareto curve analysis over hint modalities.

**NOT claiming**:
- First active multimodal disambiguation overall. (MIEL/"Take That for Me" uses GPT-4o + gesture + voice.)
- First active referent disambiguation. (DoRO, Social Referencing Disambiguation predate.)
- First ambiguity-type classification. (CLARA 2023.)
- First visual hint in robot manipulation. (This&That, VCA, RoVI, Interleave-VLA predate.)

**Closest papers to monitor**:
- Ask-to-Clarify (2509.15061) — architectural scaffold; could absorb this idea quickly.
- MIEL / "Take That for Me" (2508.16143) — weakens any "first active multimodal" framing.
- AmbResVLM (2504.17748) — closest on real-robot text clarification success rates.

---

## Infrastructure & Blockers

### Inherited from `refine-logs/FINAL_PROPOSAL.md` (still open)
1. LIBERO BDDL problem name unregistered → generator outputs `LIBERO_Aliased_N{N}_z{z}` but LIBERO dispatches via registered classes. **P0 — must fix.**
2. Index alignment between generator (column-major) and recording protocol (row-major).
3. Missing `tools/extract_human_video_features.py`.
4. Stale `test_demo_goal_smoke.py` and `test_e2e_sanity.py`.

### New for SlotAsk
5. **Slot classifier head**: add to `policy_models/module/`.
6. **Uncertainty gate**: add a method to `VPP_Policy_DemoGoal.py` that runs K=4 denoising samples and returns variance.
7. **Click hint encoder**: Gaussian heatmap generator at a given (x,y), fused into obs tokens.
8. **Offline Qwen2-VL-2B inference script**: pre-compute slot labels for all training scenes. Classifier MUST be off-GPU during policy training.
9. **fp16 Wan feature re-encoding**: `data/wan_features` currently fp32; halve storage.
10. **8-bit AdamW**: use `bitsandbytes` for optimizer states during policy training.

### Feasibility budget (4070 12GB)
| Item | VRAM |
|---|---|
| DINOv2 ViT-S/14 (frozen) | 80 MB |
| VPP_Policy_DemoGoal trainable (~200M) | 800 MB |
| GCDenoiser (trainable) | 200 MB |
| Wan features (cached, fp16, ~256 tokens) | 0 MB (pre-loaded per batch) |
| 8-bit AdamW states | ~200 MB |
| Activations + gradient + batch size 8 | 3 GB |
| **Total (policy training)** | **~4.5 GB** |
| Qwen2-VL-2B classifier (offline, NOT co-resident) | 0 GB during training |
| **Max during training** | **~5 GB** |

Comfortably fits 12GB. OOM risk only if someone accidentally leaves Qwen2-VL-2B on GPU during training.

---

## Timeline

| Week | Tasks | Deliverable |
|---|---|---|
| W1 | Fix P0 blockers (BDDL registration, index alignment, scripts, tests). Build slot classifier + verify ≥85% accuracy. Build Gaussian click heatmap encoder. | Pilot-ready infrastructure. |
| W2 | Run **Pilot P1** (modality-necessity): 6 tasks × 7 baselines × oracle-SlotAsk, 3 seeds, 10 episodes each. Go/no-go decision on video. | Pilot P1 results + pivot decision. |
| W3 | Run full experiment matrix (6 tasks × 7 baselines × 3 method variants × 3 seeds × 20-30 episodes). Generate Pareto curve. Classifier confusion + ablations. | Full experimental results. |
| W4 | Paper writing (CoRL 2026 format). Run appendix experiments (N-scaling, sensitivity). | Submission draft. |

Total: 4 weeks. Assumes pilot P1 passes at least B-outcome by end of W2.

---

## Risk Register

| Risk | Probability | Mitigation |
|---|---|---|
| Click dominates everything → thesis collapses | **High** | Pre-committed pivot plan (escalate harder tasks, then fall back to P1/P2/P3). |
| Ask-to-Clarify authors publish a multimodal extension before submission | Medium | Push fast; submit to CoRL 2026 in the nearest round. |
| Qwen2-VL-2B can't classify slot reliably on LIBERO scenes | Low | Fine-tune a small head (~1K examples, a few hours). |
| Uncertainty gate mis-calibrated → asks at the wrong time | Medium | Calibrate τ on held-out set; compare to conformal-prediction alternative as backup. |
| Video hints don't help any family → drop to 2-modality paper | Medium | Pre-committed: drop video from title/main claim. |
| LIBERO-Aliased blockers take > 1 week to fix | Low | Core files exist; estimated 3 days engineering. |

---

## Mock CoRL 2026 Review (Under Outcome B)

From Codex reviewer, xhigh reasoning:

> **Summary**: SlotAsk, a cost-sensitive clarification framework for ambiguous robot manipulation instructions. Uncertainty gate + frozen VLM slot classifier + deterministic affordance table routes across {text, click, video}. Evaluated on LIBERO-Aliased extension over source-object, target-location, and action-style ambiguities. Oracle SlotAsk improves success-effort Pareto frontier on source-object + target-location; action-style / video branch does not show comparable advantage.
>
> **Strengths**: Relevant underexplored problem (how to ask, not just when). Decomposition into gate + slot + router is experimentally analyzable. Cost metric (seconds) is practical. Oracle and wrong-table ablations interpretable. Learned router close to oracle supports non-artificial slot prediction.
>
> **Weaknesses**: Central multimodal claim only partially supported (action-style/video weak). Benchmark dominated by 2D grounding; source-object and target-location both largely click-solvable. Affordance table hand-designed, limits generality. Simulation only, no robustness to clutter / occlusion / long-horizon. Uncertainty gate contribution less mature than routing.
>
> **Score**: 6/10. **Confidence**: 4/5. **Recommendation**: Weak Accept.
>
> **Minors**: Narrow claim from "multimodal ambiguity" to "slot-based clarification for grounding ambiguity." Report budget-matched baselines. Clarify τ selection. Discuss failure cases. Justify video as primitive vs trajectory sketch / text menu.

---

## Documents produced in Phases 1-4

- `refine-logs/interactive-hints-lit-survey.md` — full literature survey
- `IDEA_REPORT.md` — ranked idea candidates
- `refine-logs/SLOTASK_PROPOSAL.md` — this file (SlotAsk refined proposal)
- Codex threadId: `019d7bdc-03c2-75a1-9675-b40e72b637af` (2 review rounds, xhigh reasoning)

## Next steps

- W1: Fix P0 blockers, build slot classifier, build click encoder.
- W2: Run Pilot P1, commit to or pivot from SlotAsk based on pre-committed claims matrix.
- W3-W4: Full experiment matrix + paper draft.
- Submit: CoRL 2026 (first open deadline).

**If W2 pilots fail**: execute pivot plan (escalate tasks → if still failing, fall back to `FINAL_PROPOSAL.md` P1/P2/P3 story).
