# Architecture: Cross-Embodiment Robot Learning from Human Video

## The Problem

Given a human demonstration video (no action labels, no motion capture), make a robot perform the same task. The robot only sees its own cameras and receives the human video as a task specification.

## Our Idea

Extract an **embodiment-agnostic task representation** (z_task) from a human demo video using a frozen video diffusion model (Wan2.1), enforce disentanglement from embodiment via CLUB+InfoNCE, and use z_task to condition a robot policy built on VPP's proven pipeline.

**What's new**: The disentangled task encoder that turns raw human video into a robot-actionable goal — no action labels, no SE(3), no retargeting needed. Scalable to any internet video.

## Framework

```
┌──────────────────────── OFFLINE (once per human demo) ────────────────────────┐
│                                                                                │
│  Human Demo Video → Frozen Wan2.1 VAE+DiT → DiT features [F×H×W, 1536]       │
│                                                  │                             │
│                                           Task Encoder                         │
│                                         (Perceiver, trainable)                 │
│                                                  │                             │
│                                          z_task [512D]                         │
│                                    (embodiment-agnostic goal)                  │
│                                                                                │
└────────────────────────────────────────┬───────────────────────────────────────┘
                                         │
┌──────────────── ONLINE (every policy step) ─────────────────┐
│                                                              │
│  Robot cameras → DINOv2 (frozen) → patch tokens               │
│                        │                                     │
│                  Cross-attn downsample                        │
│              (learned queries, single layer)                  │
│                        │                                     │
│                  obs tokens [128, 384D]                       │
│                   (observation)                               │
│                        │                                     │
│            ┌───────────┴───────────┐                         │
│            │                       │                         │
│       state tokens            z_task (goal)                  │
│            │                       │                         │
│            └───────── GCDenoiser ──┘                         │
│                     (VPP's diffusion policy,                 │
│                      unchanged)                              │
│                          │                                   │
│                    Robot Actions                             │
│                                                              │
└──────────────────────────────────────────────────────────────┘

┌──────────────── TRAINING ONLY ──────────────────┐
│                                                  │
│  z_task ──┐                                      │
│           ├── CLUB loss (minimize MI)            │
│  z_emb ──┘   InfoNCE (intra-class consistency)  │
│    ↑                                             │
│  CLIP(end-effector image)                        │
│                                                  │
└──────────────────────────────────────────────────┘
```

## Module-by-Module: What and Why

### 1. Frozen Wan2.1 DiT — Human demo video encoder
- **What**: 1.3B-param video diffusion transformer, frozen, run offline
- **Why needed**: Best available video foundation model for temporal dynamics understanding. DiT intermediate features (1536D) encode rich spatial-temporal semantics.
- **Why frozen**: Can't fine-tune 1.3B on small robotics data without overfitting. Frozen features from internet-scale pretraining generalize better.
- **VACE module**: NOT used. VACE is for controllable video generation. We're encoding, not generating.
- **LoRA/adapter**: Not needed initially. Add only if frozen features prove insufficient.

### 2. Task Encoder (Perceiver) — Wan features → z_task
- **What**: Perceiver cross-attention with CLS readout. Wan features [F×H×W, 1536] → z_task [512D].
- **Why needed**: Raw Wan features are too high-dimensional for goal conditioning. The encoder compresses and selects task-relevant information while the disentanglement objective forces it to ignore embodiment.
- **Why 512D**: Matches VPP's goal_dim (drop-in for CLIP text embedding slot in GCDenoiser).

### 3. DINOv2 — Robot observation encoder (current state)
- **What**: Frozen DINOv2 ViT-S/14 (~22M params, ~80MB). Encodes robot camera images into spatial feature maps.
- **Why DINOv2, not SVD**: VPP uses SVD to predict "what will happen next" — these predictive features encode expected future dynamics. But our method already has the task specification from the human demo (z_task tells the robot what to do). The robot only needs to know its CURRENT visual state ("where am I now"), not predict its future. SVD's predictions may even conflict with z_task (SVD predicts one future, z_task specifies a different task).
- **Why not Wan**: Wan is 1.3B params. Robot obs encoding must be real-time. DINOv2 is 60× smaller.
- **Ablation: SVD obs**: Test whether SVD's predictive features add value on top of z_task. If SVD + z_task > DINOv2 + z_task, the predictive bias helps even with explicit task conditioning.

### 4. Video Former — NOT NEEDED for DINOv2 observations
- **Why removed**: Video Former was built to aggregate 16 predicted SVD frames into compact tokens. With DINOv2 on a single robot image, there is no temporal sequence to aggregate.
- **Replacement**: A lightweight single-layer cross-attention with learnable query tokens downsamples DINOv2 patch features (2×256 patches from two cameras) to a compact set of obs tokens (128 tokens). Much simpler than Video Former's multi-layer Perceiver.
- **SVD ablation**: When `use_svd_obs=True`, Video Former IS used (for the temporal SVD features). This tests whether SVD's temporal prediction adds value.

### 5. GCDenoiser — Diffusion policy
- **What**: VPP's existing EDM-based action diffusion policy. Takes state tokens + 512D goal → denoises action sequences.
- **Why needed**: Proven to work for multi-step robot manipulation in VPP.
- **Changes**: NONE. z_task (512D) drops into the goal slot where CLIP text embedding used to go.

### 6. CLUB + InfoNCE — Disentanglement (training only)
- **What**: CLUB minimizes MI between z_task and z_emb. InfoNCE enforces intra-class consistency for both task and embodiment spaces.
- **Why needed**: Without disentanglement, z_task from human video encodes human-specific appearance/motion that doesn't transfer to robots. CLUB+InfoNCE explicitly removes embodiment information from z_task.
- **At inference**: Only z_task is used. z_emb and all losses are training-time tools.

### 7. Embodiment Encoder — CLIP end-effector image → z_emb
- **What**: MLP on CLIP image features of the agent's end-effector (human hand or robot gripper).
- **Why needed**: Provides the embodiment signal for CLUB/InfoNCE. Training-time only.

## What We DON'T Need

| Module | Why not |
|--------|---------|
| VACE | We encode videos, not generate them |
| SVD pipeline | Replaced by DINOv2 (robot obs) + Wan (human demo) |
| Wan text encoder | Not encoding text |
| VACE adapter/LoRA | Start frozen, add only if needed |
| Human action labels | Video-only is the contribution |
| Two-stage training | Single-stage is simpler and end-to-end |
| HAT/ACT | Wrong robot platform (H1). VPP is our base. |

## Training: Single-Stage

```
Each batch:
  Robot samples: (robot_cameras, robot_actions, human_demo_wan_features, emb_clip, task_label, emb_label)
  Human samples: (human_demo_wan_features, emb_clip, task_label, emb_label)  — no actions

Loss:
  L = L_action(state_tokens, z_task, actions)     [robot samples only]
    + λ_dis · L_CLUB(z_task, z_emb)               [all samples]
    + λ_task · L_InfoNCE(z_task, task_labels)      [all samples]
    + λ_emb · L_InfoNCE(z_emb, emb_labels)        [all samples]
```

z_task comes from a random human demo of the SAME TASK (matched by task label).

## Pipeline Steps

1. **Step 0**: Extract Wan features offline for all human demo videos. Cache as .pt files.
2. **Step 1**: Single-stage joint training. Wan features loaded from cache. Robot obs via DINOv2 (default). Train: Task Encoder + obs cross-attn + GCDenoiser + disentanglement. No Video Former needed.
3. **Step 2**: Evaluate on CALVIN benchmark (simulation). Deploy on Franka / Booster (real).

## VRAM Budget (4070 SUPER 12GB)

| Component | VRAM |
|-----------|------|
| DINOv2 ViT-S/14 (default obs, frozen) | ~80MB |
| -or- SVD pipeline (ablation obs) | ~4GB |
| Obs cross-attn + proj (trainable) | ~10MB |
| Task Encoder (trainable) | ~200MB |
| GCDenoiser (trainable) | ~200MB |
| CLUB + Emb Encoder | ~15MB |
| Activations + optimizer | ~2-3GB |
| **Total (DINOv2 default)** | **~3-4GB** |
| **Total (SVD ablation)** | **~7-8GB** |

Wan extraction (step 0, offline): ~8-10GB FP16. Fits 12GB.

## Evaluation

- **CALVIN benchmark** (simulation, Franka) — VPP's existing evaluation pipeline
- **Real Franka robot arm** with gripper
- **Real Booster robot**

## Stress-Test Ablation

| ID | Method | Demo Input | Disentanglement | Tests |
|----|--------|-----------|-----------------|-------|
| **Ours** | Wan+Dis | Human video | CLUB+InfoNCE | Full method |
| A | Wan only | Human video | None | Is disentanglement needed? |
| B | CLIP+Dis | CLIP frames | CLUB+InfoNCE | Is Wan needed? |
| C | Text goal | Text only | None | VPP baseline (text conditioning) |
| D | Robot demo | Robot video | None | Upper bound (no embodiment gap) |
| E | No demo | None | None | Robot-only lower bound |
| F | +Human actions | Human video+actions | CLUB+InfoNCE | Upper bound (stress test) |
