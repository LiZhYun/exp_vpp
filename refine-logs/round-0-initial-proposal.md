# Research Proposal: Video Demos as Grounded Task Specifications for Robot Manipulation

## Problem Anchor
- **Bottom-line problem**: Text instructions are ambiguous about instance-level manipulation details (which object, where to pick, where to place). Human demonstration video resolves this but comes from a different embodiment. No existing method extracts grounded, instance-level task specification from unpaired human video to condition robot policies.
- **Must-solve bottleneck**: The representation must preserve spatial-temporal detail from video that text cannot express, without collapsing to a task-class code. Current single-vector bottlenecks (512D z_task) destroy this detail.
- **Non-goals**: Not doing video generation/editing. Not doing motion retargeting. Not doing action prediction from human video. Not claiming general cross-morphology transfer.
- **Constraints**: 1x 4070 SUPER 12GB, frozen Wan2.1-VACE-1.3B, PH2D human demos (1140 episodes), LIBERO robot data, no paired human-robot data.
- **Success condition**: Policy conditioned on human video demo outperforms the same policy conditioned on equivalent text instruction, on tasks with language aliasing. Gap is statistically significant in closed-loop task success rate.

## Technical Gap

Current robot policies use text (RT-2, Octo, pi-zero, OpenVLA) or goal images (Octo, SuSIE) for task specification. Text fails when instructions are ambiguous: "pick up the cup" with 3 cups present. Goal images require capturing the desired end state, which may not be available.

Human demonstration video is a natural task specification: it shows WHICH object, WHERE to manipulate, and HOW to approach. But extracting actionable task information from cross-embodiment video is unsolved:
- Gen2Act generates human video then translates — needs paired data and video generation
- mimic-video uses video model features but still relies on text for task specification
- MITTY translates human video to robot video — still needs downstream video-to-action

The missing piece: a method that extracts **multi-token, spatially-grounded task representation** from frozen video model features and feeds it directly to a robot policy, without video generation or paired human-robot data.

## Method Thesis
- **One-sentence thesis**: Frozen video diffusion features from human demonstrations, preserved as multi-token spatial representations without bottleneck compression, provide grounded task specification that resolves language ambiguity for robot manipulation.
- **Why this is the smallest adequate intervention**: We add only a lightweight projection + position encoding to frozen Wan features, then let the policy cross-attend directly. No new encoder architecture, no disentanglement, no video generation.
- **Why this is timely**: Wan2.1/CogVideoX/etc. provide powerful frozen video features that capture manipulation dynamics. mimic-video (Dec 2025) just showed video model features work for action decoding — we extend this to cross-embodiment task specification.

## Contribution Focus
- **Dominant contribution**: Multi-token video task conditioning that resolves language aliasing — demonstrating video > text for instance-level task specification.
- **Optional supporting contribution**: Analysis of what video tokens encode beyond text (spatial grounding, object identity, manipulation style) via probing experiments.
- **Explicit non-contributions**: No new disentanglement method. No video generation. No novel video encoder. No new diffusion policy architecture.

## Proposed Method

### Complexity Budget
- **Frozen / reused**: Wan2.1-VACE-1.3B DiT (video encoder), DINOv2 ViT-S/14 (obs encoder), GCDenoiser (policy)
- **New trainable**: (1) Video token projection + learned position embeddings (~2M params), (2) Cross-attention interface in policy (~1M params)
- **Intentionally excluded**: CLUB/InfoNCE disentanglement, Task Encoder Perceiver, single-vector z_task bottleneck, SVD

### System Overview
```
OFFLINE (once per human demo):
  Human video → Frozen Wan VAE+DiT → block 15 features [F'×H'×W', 1536]
                                          ↓
                     Linear projection + 3D position embeddings
                                          ↓
                     Video task tokens [N_tokens, D] (N=64-256, D=384)
                     (NO pooling, NO CLS, NO bottleneck)

ONLINE (every robot step):
  Robot camera → DINOv2 → patch tokens → obs tokens [M, 384]

  Policy cross-attention:
    Q = obs tokens + action queries
    K,V = video task tokens (frozen per episode)
    → context-enriched tokens → action diffusion head → 7D actions
```

### Core Mechanism: Token-Preserving Video Task Conditioning

**Input**: Frozen Wan DiT block 15 features from human demo video. Shape: [B, N_spatial×N_temporal, 1536].

**Projection**: Linear layer maps 1536D → D_policy (384). Learned 3D position embeddings (frame_idx, height_idx, width_idx) are added to preserve spatial-temporal structure.

**Output**: Video task tokens [N_tokens, 384]. These are NOT compressed to a single vector. The full spatial-temporal structure is preserved.

**Policy integration**: The GCDenoiser is modified to cross-attend to video task tokens instead of using a single goal embedding. This follows Octo's pattern where task tokens attend everywhere in the transformer:
- Observation tokens see task tokens at every layer
- Action denoising queries see task tokens at every layer
- Task tokens are frozen during each episode (computed once from human demo)

**Why this works**: Different human demos produce DIFFERENT token patterns (unlike the collapsed single vector). The policy can attend to specific spatial locations in the demo video that are relevant to the current manipulation state.

**Why no Perceiver/CLS bottleneck**: Our diagnostic showed that mean-pooling + CLS readout collapse all variance (cosine sim → 1.0). Token-preserving conditioning avoids this by design. The policy selects what to attend to, not the encoder.

### Modern Primitive Usage
- **Frozen Wan2.1 DiT**: Feature extractor for human demo video. Role: provides rich spatial-temporal tokens that encode manipulation semantics learned from internet video. This is the "video > text" signal.
- **DINOv2**: Observation encoder. Role: encodes robot's current visual state.
- **Flow matching / EDM diffusion**: Action generation. Role: generates multi-step action sequences conditioned on video tokens + observation.

### Training Plan
1. **Step 0**: Extract Wan features offline for all human demos. Cache as [N, 1536] tensors.
2. **Step 1**: Train the projection + cross-attention + policy jointly.
   - Data: LIBERO robot episodes (obs, actions) paired with randomly sampled human demo features (matched by task).
   - Loss: Standard EDM score matching on actions. No auxiliary disentanglement loss.
   - The video tokens are frozen per sample (no gradient through Wan).
3. **Epochs**: 500+ (previous experiments showed 50 is far too few).
4. **Batch size**: 32 (fits in 12GB with ~4GB model + 4GB activations).

### Failure Modes and Diagnostics
- **Token collapse**: Monitor pairwise cosine similarity of projected tokens across demos. Should be < 0.9 (our diagnostic tool verifies this).
- **Policy ignoring tokens**: Add a "wrong-demo" swap test — conditioning on a wrong task's demo should decrease success.
- **Overfitting to demo pool**: Evaluate with held-out human demos not seen during training.

### Novelty and Elegance Argument
**Closest work**: mimic-video (Dec 2025) uses frozen video model features for action decoding but conditions on text. Gen2Act (2024) uses human video but generates video frames, not embeddings.

**Our difference**: We are the first to use frozen video diffusion tokens as CROSS-ATTENTION task conditioning for a robot policy, without video generation, without text, and without paired human-robot data. The mechanism is minimal: just projection + positions + cross-attention.

**Why focused**: One contribution (video token conditioning resolves language aliasing), one evaluation (video vs text on aliased tasks), one analysis (what tokens encode). No module pile-up.

## Claim-Driven Validation Sketch

### Claim 1: Video demo conditioning outperforms text conditioning under language aliasing
- **Minimal experiment**: Create LIBERO tasks with aliased text (same instruction, different object instances). Compare: (a) ambiguous text, (b) detailed text oracle, (c) our video tokens, (d) goal image, (e) robot demo upper bound.
- **Metric**: Closed-loop task success rate, 5 seeds × 20 episodes per task.
- **Expected**: Video > ambiguous text. Video ≈ detailed text.

### Claim 2: Multi-token conditioning preserves detail that single-vector bottleneck destroys
- **Minimal experiment**: Ablate: (a) full token conditioning vs (b) mean-pooled single vector vs (c) CLS-only readout.
- **Metric**: (i) task success rate, (ii) pairwise token cosine similarity (collapse diagnostic).
- **Expected**: Tokens >> single vector. Single vector ≈ collapsed (confirmed by our diagnostics).

## Experiment Handoff Inputs
- **Must-prove claims**: Video > ambiguous text on aliased tasks; tokens > single vector
- **Must-run ablations**: Token count (16/64/256), Wan layer selection, video vs goal image
- **Critical datasets**: LIBERO with language aliasing (modified), PH2D human demos
- **Highest-risk assumption**: Frozen Wan features from human video encode grounding detail that transfers to robot policy

## Compute & Timeline Estimate
- Wan extraction: ~1 hour (50 videos × ~1min each)
- Training per config: ~2 hours (500 epochs × ~15s/epoch)
- Full experiment suite: ~20 GPU-hours (10 configs × 2 hours)
- Timeline: 1 week for core results
