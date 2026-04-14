# Round 1 Refinement

## Problem Anchor
[VERBATIM from round 0]
- **Bottom-line problem**: Text instructions are ambiguous about instance-level manipulation details (which object, where to pick, where to place). Human demonstration video resolves this but comes from a different embodiment. No existing method extracts grounded, instance-level task specification from unpaired human video to condition robot policies.
- **Must-solve bottleneck**: The representation must preserve spatial-temporal detail from video that text cannot express, without collapsing to a task-class code.
- **Non-goals**: Not doing video generation/editing. Not doing motion retargeting.
- **Constraints**: Local 4070 12GB for dev, cluster for final experiments. Video encoder flexible (Wan, CogVideoX, V-JEPA, etc.). PH2D + LIBERO locally, other datasets accessible.
- **Success condition**: Video-conditioned policy > text-conditioned policy on aliased tasks, with statistically significant gap in closed-loop success rate.

## Anchor Check
- **Original bottleneck**: Text is ambiguous about instance-level details; video resolves this.
- **Revised method still addresses it**: Yes — contact-centric token selection + cross-attention conditioning directly serves grounding.
- **Rejected as drift**: None of the reviewer's suggestions cause drift. All sharpen the same problem.

## Simplicity Check
- **Dominant contribution**: Contact-centric video token conditioning that causally resolves language aliasing.
- **Removed**: Probing analysis (moved to appendix), goal-image/robot-demo baselines (moved to appendix).
- **Rejected**: No LLM/VLM/planner additions. No contrastive losses. No scene graph extraction.
- **Why still smallest adequate**: The mechanism is still projection + position + cross-attention, but now with a grounding bias (contact-centric selection) that gives the paper identity beyond "more tokens."

## Changes Made

### 1. Contact-centric token selection (reviewer's key suggestion)
- **Reviewer said**: "'Linear projection + cross-attention' may read as adapter plumbing. Add one grounding bias."
- **Action**: Add interaction-aware token selection. From the full Wan feature map, select tokens corresponding to hand-object interaction regions and terminal placement regions. This can be done via:
  - (a) Temporal attention peak: tokens where temporal gradient is highest (motion regions)
  - (b) Learned selection: lightweight binary mask predictor trained end-to-end
  - (c) Hand detection prior: use off-the-shelf hand detector to identify interaction tokens
- **Choice**: Option (b) — learned binary mask. It's end-to-end, doesn't need external models, and the paper contribution becomes "learned interaction-aware video token selection for grounded task specification."
- **Impact**: This IS the paper's identity. Not "more tokens" but "the RIGHT tokens."

### 2. Causal claim structure (reviewer's framing suggestion)
- **Reviewer said**: "Reframe around one causal claim: video advantage appears on aliased instructions, disappears when text is disambiguated, and disappears when video is pooled."
- **Action**: Restructure experiments as a causal argument:
  - (i) Aliased text + video → SUCCESS (video resolves ambiguity)
  - (ii) Disambiguated text → SIMILAR SUCCESS (text resolves when specific enough)
  - (iii) Aliased text alone → FAILURE (ambiguity causes wrong instance)
  - (iv) Pooled video → FAILURE (collapsing destroys grounding detail)
  - Together: the video advantage is CAUSAL, not just "more bits"

### 3. Training protocol locked down
- **Reviewer said**: "Lock the recipe down."
- **Action**:
  - Wan: block 15, timestep 0.5, 16 uniformly sampled frames at 256×256
  - Token reduction: spatial 2×2 average pooling → N=128 tokens from ~512 raw tokens
  - Cross-attention: inserted at every layer of the GCDenoiser encoder (6 layers)
  - Pairing: robot episode matched to random human demo by task template (same object class, different instance)
  - Evaluation: 5 seeds × 20 episodes × 6 tasks

### 4. Benchmark with language aliasing (created, not found)
- **Reviewer said**: "Narrow to a curated aliasing benchmark."
- **Action**: Create from LIBERO by modifying task configurations:
  - 6 tasks: 3 task templates × 2 aliased variants each
  - E.g., "pick up the bowl" with bowl-on-left vs bowl-on-right
  - Same text instruction → different correct actions
  - Human video demo disambiguates which variant
  - This is controlled, cheap to create, and directly tests the thesis

### 5. Feasibility updated
- **Author clarification**: GPU constraint is local dev only. Cluster available for final experiments. Video encoder is flexible. Data is extensible.
- **Impact**: Feasibility score should improve. Can run larger experiments, try different video backbones.

## Revised Proposal

# Video Demos as Grounded Task Specifications Under Language Aliasing

## Problem Anchor
[Same as above — preserved verbatim]

## Technical Gap
[Same as round 0 — the gap is real and well-positioned]

## Method Thesis
- **One-sentence thesis**: Learned interaction-aware token selection from frozen video diffusion features provides grounded task specification that causally resolves language aliasing for robot manipulation.
- **Why smallest adequate**: Projection + learned token mask + cross-attention. Three lightweight components, no new architecture.
- **Why timely**: mimic-video (Dec 2025) showed video features → action decoding works. We extend to cross-embodiment task specification with a grounding bias.

## Contribution Focus
- **Dominant**: Interaction-aware video token conditioning causally resolves language aliasing. The causal structure (video helps on aliased tasks, not on disambiguated text, and fails when pooled) is the core evidence.
- **Supporting**: None needed in main paper. Probing analysis in appendix.

## Proposed Method

### System Overview
```
OFFLINE (once per human demo):
  Human video → Frozen Video DiT → features [F'×H'×W', D_model]
                                       ↓
                    Linear projection + 3D position embeddings
                                       ↓
                 Learned interaction mask (binary gate per token)
                                       ↓
                 Selected tokens [N_sel, D] (N_sel ≈ 32-64, D=384)
                 (hand-object interaction + placement regions)

ONLINE (every robot step):
  Robot camera → DINOv2 → obs tokens [M, 384]

  GCDenoiser with cross-attention:
    Every encoder layer: obs tokens cross-attend to selected video tokens
    Action diffusion head: conditioned on enriched obs tokens
    → 7D robot actions
```

### Core Mechanism: Interaction-Aware Video Token Selection

**Step 1 — Feature extraction**: Frozen video DiT (Wan2.1 or alternative) processes human demo video. Extract intermediate features at a mid-depth block (block 15 for Wan, ~layer 12 for CogVideoX). Output: [N_total, D_model] tokens with spatial-temporal structure.

**Step 2 — Projection + positioning**: Linear layer D_model → D_policy. Add learned 3D position embeddings (frame, height, width).

**Step 3 — Interaction-aware selection**: A lightweight binary mask predictor (2-layer MLP, sigmoid output) scores each token. Top-K tokens are selected (K=32-64). The mask is trained end-to-end — gradient from the action loss teaches it to keep tokens that help the robot succeed. No external supervision needed.

**Intuition**: The mask learns to keep tokens around hand-object contact, grasp approach, and terminal placement — these are the tokens that distinguish "pick up the left cup" from "pick up the right cup." Background tokens, camera ego-motion, and embodiment-specific appearance are filtered out.

**Step 4 — Policy cross-attention**: The GCDenoiser's transformer encoder is augmented with cross-attention layers. At each of 6 encoder layers: obs tokens (Q) attend to selected video tokens (K, V). This follows Octo's pattern.

### Training Plan
1. **Step 0**: Extract features offline. ~1 hour on local GPU.
2. **Step 1**: Joint training of projection + mask + cross-attention + policy.
   - Loss: EDM score matching on actions only. The mask is trained by how well selected tokens help the policy.
   - Pairing: Each robot episode is paired with a random human demo of the same task template (different instance OK).
   - Epochs: 500, batch size 32. ~4 hours on cluster.
3. **Token budget**: Start with K=64, ablate K={16, 32, 64, 128}.

### Failure Modes
- **Mask collapse** (all tokens selected or none): Monitor selection entropy. Add small entropy regularization if needed.
- **Policy ignoring tokens**: Wrong-demo swap test (must decrease success).
- **Grounding failure**: Video helps but on wrong instance → visualize attention maps.

## Claim-Driven Validation

### Claim 1 (MAIN): Video causally resolves language aliasing
**Experiment**: 6 aliased tasks (3 templates × 2 variants), same text → different actions.
| Method | Expected |
|--------|----------|
| Ambiguous text | Low (can't disambiguate) |
| Disambiguated text oracle | High (explicit details) |
| **Our video tokens** | **High (video grounds instance)** |
| Pooled video (single vector) | Low (grounding destroyed) |
| Wrong-demo swap | Low (wrong instance) |

**Metric**: Success rate, 5 seeds × 20 episodes.
**Causal structure**: Video > ambiguous text (signal exists), Video ≈ detailed text (video captures what text can), Pooled = no help (detail is in the tokens, not the average).

### Claim 2: Interaction-aware selection > uniform tokens
**Experiment**: Ablate token selection: (a) learned mask, (b) random subset, (c) all tokens, (d) single vector.
**Expected**: Learned mask > random ≥ all > single vector. Learned mask focuses on interaction regions.

## Compute
- Dev: 4070 12GB locally (feature extraction, debugging, small runs)
- Final: Cluster (multiple GPUs, larger batch, more seeds)
- Total: ~50-100 GPU-hours for full paper (realistic for cluster)
