# Experiment Plan: Cross-Embodiment Robot Learning from Human Video

## Method Overview

**Contribution**: Extract an embodiment-agnostic task representation (z_task) from human demonstration VIDEO ONLY (no action labels, no SE(3), no retargeting) using a frozen Wan2.1 DiT, enforce disentanglement via CLUB+InfoNCE, and condition VPP's proven diffusion policy.

### Architecture

```
Human Demo Video → Frozen Wan DiT (offline) → features [F×H×W, 1536]
                                                    │
                                              Task Encoder
                                            (Perceiver, trainable)
                                                    │
                                             z_task [512D]
                                           (task goal, replaces
                                            CLIP text in VPP)
                                                    │
Robot Cameras → DINOv2 (frozen, current state) ─────┤
              → cross-attn downsampling              │
              (observation tokens, no Video Former)   │
                                                     ▼
                                               GCDenoiser
                                          (VPP diffusion policy)
                                                     │
                                               Robot Actions
```

Why DINOv2, not SVD: VPP uses SVD to predict "what will happen next," but our z_task already encodes the task intent from the human demo. The robot only needs its current visual state, not future predictions. SVD is an ablation (Exp 2).

### What's frozen vs trainable

| Component | Status | VRAM |
|-----------|--------|------|
| Wan2.1 DiT + VAE | Frozen, **offline only** | 0 during training |
| DINOv2 ViT-S/14 (default obs) | Frozen | ~80MB |
| Task Encoder (Perceiver) | Trainable | ~200MB |
| Obs cross-attn + proj | Trainable | ~10MB |
| GCDenoiser | Trainable | ~200MB |
| Embodiment Encoder + CLUB | Trainable | ~15MB |
| **Total (DINOv2 default)** | | **~3-4GB peak** |
| **Total (SVD ablation)** | | **~7-8GB peak** |

### Pipeline Steps

1. **Step 0** — Extract Wan features offline for all human demo videos → cached .pt files
2. **Step 1** — Single-stage joint training (see below)
3. **Step 2** — Evaluate on CALVIN (sim) + deploy on Franka / Booster (real)

## Training Protocol

### Data Sources

| Source | Type | Actions? | Use |
|--------|------|----------|-----|
| **CALVIN robot demos** | Franka sim video + actions | Yes | Policy training + disentanglement |
| **Human demo videos** | Egocentric video of CALVIN-equivalent tasks | No | Task representation + disentanglement |
| **Embodiment images** | CLIP-encoded end-effector (hand/gripper) | — | Embodiment encoder input |

**Human demo data plan (concrete)**:
We will record 10 egocentric videos per CALVIN task (5 tasks × 10 demos = 50 videos) using a handheld camera. The human performs the task on a tabletop setup matching CALVIN's objects (drawer, LED light, slider, blocks). Recording protocol:
- Camera: egocentric (head-mounted or chest-mounted), 30fps, 480p
- Duration: 5-15 seconds per demo
- Tasks: open_drawer, close_drawer, turn_on_lightbulb, push_slider_left, pick_up_block
- Task labels: matched to CALVIN's 34-task vocabulary via manual annotation
- Total: ~50 videos, ~5 minutes of footage, <1 hour to record
- Wan extraction: ~25 minutes (50 × 30s per video)

For scaling experiments: additionally source matching categories from Something-Something V2 (push, pull, open, close) and Ego4D (manipulation segments).

**Task labels**: Derived from CALVIN's language annotations (34 unique tasks). Each human video is tagged with the matching CALVIN task ID.

**Embodiment labels**: human=0, franka=1, booster=2.

### Single-Stage Joint Training

Each batch mixes robot and human samples:

**Robot samples**: `(robot_cameras, robot_actions, human_demo_wan_features_j, emb_clip, task_label, emb_label)`
- `j` = random human demo of the SAME TASK (matched by task_label)
- Robot cameras → DINOv2 → cross-attn downsample → observation tokens

**Human samples**: `(human_demo_wan_features, emb_clip, task_label, emb_label)`
- No actions — disentanglement loss only

**Loss**:
```
L = L_action(obs_tokens, z_task, actions)   [robot samples only]
  + λ_dis · L_CLUB(z_task, z_emb)          [all samples]
  + λ_task · L_InfoNCE(z_task, task_labels) [all samples]
  + λ_emb · L_InfoNCE(z_emb, emb_labels)   [all samples]
```

### Evaluation Protocol

**CALVIN benchmark** (primary):
1. For each of our 5 recorded tasks: match to CALVIN evaluation annotations
2. Human demo → Wan features → Task Encoder → z_task
3. Robot receives z_task as goal (replacing text goal)
4. Evaluate on the 5-task subset of CALVIN with standard chain protocol
5. Report: avg. completed tasks, per-task success rate, comparison to text-goal baseline
Note: We evaluate on a 5-task subset, not full 34-task CALVIN. Expanding to more tasks requires more human demo recordings.

**Real robot** (secondary):
1. Human demonstrates task on video
2. System extracts z_task offline
3. Franka / Booster executes with z_task conditioning
4. Report success rate over 10+ trials per task

## Experiments

### Exp 1: MVP on CALVIN — Video-only demo conditioning

**Setup**: CALVIN benchmark (Franka sim), standard evaluation protocol.

| ID | Method | Demo Input | Disentanglement | Description |
|----|--------|-----------|-----------------|-------------|
| **Ours** | Wan+Dis | Human video | CLUB+InfoNCE | Full method |
| A | Wan-NoDis | Human video | None | Is disentanglement needed? |
| B | CLIP+Dis | CLIP frames | CLUB+InfoNCE | Is Wan needed vs CLIP? |
| C | Text-Goal | Text only | None | VPP baseline (text conditioning) |
| D | Robot-Demo | Robot video | None | Upper bound (no embodiment gap) |
| E | No-Demo | None | None | Robot-only lower bound |

**Key comparisons**:
- Ours vs C: human video demo vs text instruction
- Ours vs A: does disentanglement help?
- Ours vs B: does Wan justify its cost over CLIP?
- Ours vs D: how close to upper bound?

**Metrics**:
- CALVIN avg. completed tasks per chain (primary)
- z_task linear probe: task classification accuracy
- z_task → embodiment cross-prediction (should be at chance)

### Exp 2: Observation encoder ablation

| Obs Encoder | VRAM | Latency | Description |
|-------------|------|---------|-------------|
| SVD (VPP original) | ~4GB | ~50ms | VPP's default predictive features |
| DINOv2 ViT-S/14 | ~80MB | ~5ms | Our proposed lightweight encoder |
| DINOv2 ViT-B/14 | ~300MB | ~10ms | Larger DINO variant |

Report CALVIN success + VRAM + inference latency for each.

### Exp 3: Disentanglement component ablation

| Variant | CLUB | InfoNCE_task | InfoNCE_emb | Expected |
|---------|------|-------------|-------------|----------|
| Full | Yes | Yes | Yes | Best disentanglement |
| w/o CLUB | No | Yes | Yes | Embodiment leakage |
| w/o task contrast | Yes | No | Yes | Weak task clustering |
| w/o emb contrast | Yes | Yes | No | Weak emb clustering |
| w/o all | No | No | No | Entangled baseline |

Plus: λ_dis sweep {0.1, 0.5, 1.0, 2.0} and Wan layer/timestep selection.

### Exp 4: Real-robot validation

**Setup**: Deploy on physical Franka arm and Booster robot.
- Human demonstrates task on egocentric video
- System extracts z_task offline (Wan + Task Encoder)
- Robot executes using trained VPP policy conditioned on z_task
- Report success rate: 10+ trials per task, 3+ tasks

**Tasks**: Pick-and-place, drawer open/close, object handover (overlap with CALVIN).

This is the most impactful experiment for addressing the ICML reviewers' #1 shared weakness (no real-robot validation).

### Exp 5: z_task richness controls (stress test)

Address z_task collapse concern (reviewer suspicion that z_task acts as 3-way task label):
- **Within-task retrieval**: Given z_task, retrieve correct demo from pool of same-task demos
- **Wrong-task shuffle**: Condition robot on z_task from wrong task → should fail
- **Final-frame-only**: z_task from last frame only → tests temporal necessity
- **Object-held-out**: Train on grasping cups, test on grasping bottles → tests generalization

## Priority Order

1. **Exp 1** MVP on CALVIN (proves the concept)
2. **Exp 3** Disentanglement ablation (proves CLUB+InfoNCE helps)
3. **Exp 2** Obs encoder ablation (justifies DINOv2 over SVD)
4. **Exp 5** z_task richness (stress test)
5. **Exp 4** Real robot (strongest evidence, most effort)
