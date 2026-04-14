# Literature Survey: Interactive Multimodal Hint-Asking for VLA Policies

**Date**: 2026-04-11
**Scope**: Uncertainty-aware robot policies that actively request clarification, and the space of multimodal hint modalities (text, pointer, sketch, video, marker).
**Starting context**: The project's existing `refine-logs/FINAL_PROPOSAL.md` already frames "video as referent" with falsifiable predictions P1/P2/P3. This survey focuses on the **interactive extension**: robot detecting its own uncertainty and actively requesting the right hint modality.

---

## 1. The landscape, at a glance

Three distinct research threads converge on the user's thesis but none of them match it exactly:

```
           Passive multimodal input  |  Active text clarification  |  Passive uncertainty quantification
           ========================  |  =========================  |  ===================================
  Where:   This&That (ICRA'25)       |  KnowNo (CoRL'23)           |  Failure-Aware VLA (2025, conformal)
           CodeDiffuser (RSS'25)     |  IntroPlan (NeurIPS'24)     |  SafeVLA (2025, CPO+critic)
           VCA/Click (2026)          |  AmbResVLM (IROS'25)        |  FIPER (2025, chunk entropy)
           RoVI sketch (2025)        |  Ask-to-Clarify (Sep'25)    |  Evaluating VLA Uncertainty (2507.17049)
           Interleave-VLA (2025)     |  Ask Before You Act (RSS'25)|  Uncertainty Comes for Free (2503.01876)
           Vid2Robot (RSS'24)        |  InViG (CVPR'24W)           |
           Gen2Act (NeurIPS'24)      |  MICoBot Mixed-Init (2508)  |
           RT-Trajectory (sketch)    |  SeeAsk (IROS'23)           |
```

The user's direction — **robot detects uncertainty, classifies ambiguity type, selects and requests the right multimodal hint** — sits at the intersection of all three columns and is not covered by any single work.

---

## 2. Closest competitors (ranked by overlap)

### A. Ask-to-Clarify (arXiv 2509.15061, Sep 2025)
- **What it does**: VLM for multi-turn clarification dialogue + diffusion model for low-level actions. A "signal detector" router switches between asking questions and executing. Two-stage knowledge-insulation training.
- **What modality**: **Text-only** dialogue. No pointer, no video, no sketch.
- **How ambiguity is detected**: Implicit, via the collaboration loop — the VLM decides whether to ask or act.
- **Evaluation**: 8 real-world tasks, outperforms SOTA VLAs.
- **Gap vs user's thesis**: No modality selection. All hints are linguistic. No taxonomy of ambiguity types.

### B. AmbResVLM — Robotic Task Ambiguity Resolution via NL Interaction (IROS 2025, arXiv 2504.17748)
- **What it does**: VLM grounds language goals in scene, classifies task-image pair as ambiguous or not, interacts via natural language to clarify.
- **What modality**: **Text-only** natural-language interaction.
- **Result**: 69.6% → 97.1% success on a real-robot benchmark.
- **Gap vs user's thesis**: No richer hint modalities. No calibrated uncertainty signal — detection is categorical (ambiguous or not).

### C. KnowNo / LAP / IntroPlan (2023–2024)
- **KnowNo** (Ren et al., CoRL'23): Conformal prediction over LLM-generated next-step options. If the prediction set has >1 option, ask the human. Text-only, step-level, LLM-plan space.
- **LAP** (Mullen et al., 2024): Adds an affordance check so the robot asks only when ambiguous AND feasible, reducing "unhelpful" asks.
- **IntroPlan** (Liang et al., NeurIPS'24): Retrieval-augmented introspective reasoning aligns LLM confidence with ambiguity; Safe Mobile Manipulation benchmark with compliance/safety metrics.
- **Gap vs user's thesis**: All three operate in the *plan* space (discrete next-step options), not the *policy* space. All use text clarification. None select among hint modalities.

### D. Ask Before You Act (RSS'25 workshop)
- **What it does**: Token-level Shannon entropy on a π₀-FAST VLA. When mean-token-entropy > threshold, robot halts and requests a one-step corrective action from a human operator.
- **What modality**: Human provides a corrective kinesthetic / teleop action. No text, no visual hint.
- **Gap vs user's thesis**: Direct precedent for uncertainty-triggered asking at the VLA level, but the hint is always a physical demonstration. No modality choice, no language ambiguity handling.

### E. Uncertainty Comes for Free (arXiv 2503.01876, 2025)
- **What it does**: Uses the denoising process of a diffusion policy as an uncertainty signal. Requests human teleop intervention when uncertainty is high; also usable for efficient HIL data collection.
- **Gap vs user's thesis**: Same as D — hint modality is always human teleop. No modality choice.

### F. This&That (ICRA'25) — already in FINAL_PROPOSAL.md
- **What it does**: 2D pointing gestures + language → ControlNet-style VDM → robot execution.
- **Modality**: Point clicks only.
- **Gap vs user's thesis**: Points are static and passive (user pre-provides them). No active asking. Not a video or sketch hint.

### G. RoVI — Robotic Visual Instruction (arXiv 2505.00693)
- **What it does**: Hand-drawn sketch (arrows, circles, colors, numbers) → VLM interpretation → VIEW pipeline → manipulation.
- **Modality**: Sketch only. 87.5% on 11 novel tasks with disturbances.
- **Gap vs user's thesis**: Passive only. No asking. No uncertainty check on when a sketch is needed vs redundant.

### H. Interleave-VLA (CoRL'25)
- **What it does**: VLA accepts interleaved image-text, including hand-drawn sketches, camera crops, web images, in a zero-shot manner. 2× OOD improvement over text-only VLAs.
- **Gap vs user's thesis**: Passive input only. Demonstrates that multimodal hints help, but doesn't close the loop.

### I. VCA — Vision-Click-Action (arXiv 2602.23583)
- **What it does**: User click → SAM2 mask → transformer policy. Precise object selection without language.
- **Gap**: Passive. Click is always required.

### J. CodeDiffuser (RSS'25)
- **What it does**: VLM generates code that queries perception APIs → 3D attention map → diffusion policy. Resolves ambiguity *unilaterally* via VLM reasoning, no asking.
- **Gap vs user's thesis**: Zero interactive component.

### K. InViG (CVPR'24W) — Benchmark, not method
- **What it exposes**: 500K human-robot dialogues for open-ended interactive visual grounding. Baseline ~45.6% success. Text dialog only.

---

## 3. What is missing in the whole field

Crossing the matrix **{hint modality} × {active/passive} × {ambiguity-type detection}** reveals a clean gap:

| | Text hint | Point/Click | Sketch/Marker | Video clip | Physical demo |
|---|---|---|---|---|---|
| **Passive (pre-provided)** | standard VLA | VCA, This&That | RoVI, Interleave-VLA, RT-Traj | Vid2Robot, Gen2Act | teleop BC |
| **Active (robot asks)** | KnowNo, LAP, AmbResVLM, Ask-to-Clarify, IntroPlan, MICoBot | **⬛ GAP** | **⬛ GAP** | **⬛ GAP** | Ask Before You Act, UCFF |
| **Active + modality-selected** | **⬛ GAP: no work matches the ambiguity type to the optimal hint modality** |

**No paper in 2023–2026 classifies ambiguity type and actively requests a targeted non-text hint** (video clip for "how to grasp", click for "which one", sketch for "draw the path", etc.). All uncertainty-triggered asking systems either:
- ask in text (KnowNo, Ask-to-Clarify, AmbResVLM, IntroPlan), or
- ask for teleop correction (Ask Before You Act, UCFF).

All visual-hint systems are passive — they consume a hint the user already provided.

---

## 4. Ambiguity taxonomies in prior work

Existing taxonomies split ambiguity by linguistic category, not by which hint modality would resolve it best:
- **ClearVQA (ACL'25, "Teaching VLMs to Ask")**: referential confusion / intent underspecification / spelling errors.
- **Talk-to-Resolve**: attribute / spatial / reference follow-up templates.
- **AmbResVLM**: binary (ambiguous vs not).
- **KnowNo-style**: set-size from conformal prediction.

None of these map ambiguity types to modality affordances. A "spatial ambiguity" ("pick a bowl" with 4 bowls) is best resolved by a click or a single overlay frame; an "action ambiguity" ("place it on the shelf" with unknown grasp preference) is best resolved by a video prefix; an "attribute ambiguity" ("the red one") is best resolved by text.

---

## 5. Key building blocks available

- **Uncertainty signals for VLA**:
  - Token-level Shannon entropy on autoregressive VLAs (Ask Before You Act, π₀-FAST).
  - Conformal prediction over action tokens (Failure-Aware VLA, 2025).
  - Denoising-process variance for diffusion policies (UCFF, 2503.01876).
  - Action-chunk entropy (FIPER).
  - Token-level eight-metric suite (Evaluating VLA Uncertainty, 2507.17049).
- **Ambiguity detection over language + scene**:
  - AmbResVLM scene-grounded classifier.
  - CodeDiffuser 3D attention map.
  - KnowNo conformal prediction set.
- **Multimodal hint encoders**:
  - RoVI sketch encoder + VIEW pipeline.
  - VCA/SAM2 click encoder.
  - Frozen video diffusion features (Wan2.1-VACE, already in this project).
  - Interleave-VLA interleaved image-text tokens.
- **Ambiguity benchmarks**:
  - LIBERO-Aliased (this project — 15 BDDL files generated, blockers remain).
  - CodeDiffuser combinatorial benchmark.
  - ClearVQA / InViG.
  - Safe Mobile Manipulation (IntroPlan).

---

## 6. Open problems specific to the interactive-multimodal angle

1. **Uncertainty-to-modality mapping**: Given a calibrated policy uncertainty plus a scene, which hint modality has highest *expected information gain per user-effort unit*?
2. **Cross-modality uncertainty comparison**: How do you compare "entropy drops by 0.4 if I get a click" vs "entropy drops by 0.7 if I get a 1-sec video"? Requires a shared currency.
3. **Ambiguity-type classifier**: What are the correct *types* (spatial / referential / attribute / action / affordance), and can a VLM reliably tag them from (text, scene)?
4. **Dialogue budget & cost**: Is the robot allowed 1 question, ≤3 questions, or unlimited? Does the modality choice change with budget?
5. **Calibration of refusal-to-ask**: When should the robot just execute without asking, even if slightly uncertain? (See IntroPlan's "conservativeness" metric.)
6. **Generalization across embodiments**: Can the asking policy, once trained, port to a new robot/platform without retraining?

---

## 7. Summary: what would be novel

The project's existing **"video as referent"** framing (P1/P2/P3 in `FINAL_PROPOSAL.md`) is:
- Already novel re: *referent vs demonstration* dichotomy.
- Already tests three hint modalities in P2 (video, synthetic pointer, static highlight) — but **passively**, side by side.

Adding the **interactive ask-and-select** layer would be novel if it is:
1. First to route among ≥3 hint modalities at inference time based on a learned uncertainty-type signal.
2. First to match ambiguity type → hint modality via an *explicit affordance table* (not black-box).
3. First to give a *cost-calibrated* asking strategy over the Pareto frontier {user effort, success rate, #queries}.
4. Evaluated on a *continuous-ambiguity* benchmark that parameterizes distractor count and ambiguity type (LIBERO-Aliased already covers spatial; we'd extend).

No single prior work covers all four. Ask-to-Clarify and AmbResVLM come closest but are text-only.
