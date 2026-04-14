# LIBERO-Aliased Benchmark Design

## Core Idea

Take LIBERO-Spatial scenes and create **true aliasing**: scenes containing $N \in \{1, 2, 4, 8\}$ identical black bowls at different positions, with an **ambiguous text instruction** that cannot disambiguate which bowl to pick. Only the human video demo reveals which bowl is the target.

The latent task variable $z \in \{1, ..., N\}$ is the **bowl index** — which of the N identical bowls should the robot pick up and place on the plate.

## Key Insight

LIBERO-Spatial already has 2 instances of `akita_black_bowl` in every scene. We exploit this by:
1. **Keeping the visual design** (rendering, physics, plate target) identical to original LIBERO
2. **Changing the language** from specific ("bowl between plate and ramekin") to ambiguous ("pick up the black bowl and place it on the plate")
3. **Adding more bowls** for $N > 2$ by instantiating more copies at different positions
4. **Varying the target** across episodes: sometimes bowl_1, sometimes bowl_2, etc.

## Benchmark Structure

### Three Families

**Family 1: Spatial Aliasing** (primary)
- N identical black bowls at N different spatial positions
- Text: *"pick up the black bowl and place it on the plate"*
- Target z = which bowl is the designated one (determined per-episode)
- Variants: N ∈ {1, 2, 4, 8}

**Family 2: Goal Aliasing**
- 1 bowl, N identical plates at N different positions  
- Text: *"pick up the black bowl and place it on a plate"*
- Target z = which plate is the designated target
- Variants: N ∈ {1, 2, 4}

**Family 3: Relational (optional, appendix)**
- 2-3 bowls, one is the target based on relation to another object
- Text: *"pick up the bowl"* — ambiguous without relation context
- Human video shows WHICH bowl from the spatial context

### Scale

| Family | N values | Episodes per (N, z) | Total episodes |
|--------|----------|--------|---------------|
| Spatial | 1, 2, 4, 8 | 50 | 15 × 50 = 750 |
| Goal | 1, 2, 4 | 50 | 7 × 50 = 350 |
| Relational | 2, 3 | 50 | 5 × 50 = 250 |
| **Total** | | | **~1350 episodes** |

### For Each Configuration

**Training**: Robot demos (LIBERO's scripted policy) for each (N, z) combination. ~50 demos per variant.

**Test**: Held-out episodes with new object positions + held-out human demo videos.

## Aliased BDDL Generator (Specification)

### Input
- Base LIBERO-Spatial task
- Target N (number of aliased bowls)
- Which bowl index is the true target (z)

### Output
- New BDDL file with:
  - N instances of `akita_black_bowl`
  - Placements at N non-overlapping positions on the table
  - Ambiguous language
  - Goal condition: the z-th bowl on the plate

### Bowl Placement Scheme
For N bowls, use a grid layout on the table:
- N=1: center
- N=2: left, right (x ∈ {-0.1, 0.1})
- N=4: 2×2 grid at corners of 0.2m square
- N=8: 4×2 grid

Each episode randomly perturbs positions by ±2cm for robustness.

### Key BDDL Modifications

From original:
```
(:objects
    akita_black_bowl_1 akita_black_bowl_2 - akita_black_bowl
    ...
)
```

To N=8 aliased version:
```
(:objects
    akita_black_bowl_1 akita_black_bowl_2 akita_black_bowl_3 akita_black_bowl_4 
    akita_black_bowl_5 akita_black_bowl_6 akita_black_bowl_7 akita_black_bowl_8 - akita_black_bowl
    plate_1 - plate
    ...
)

(:init
    (On akita_black_bowl_1 position_1)
    (On akita_black_bowl_2 position_2)
    ...
)

(:goal
    (And (On akita_black_bowl_{z} plate_1))   ; z is the true target
)
```

And language field:
```
(:language Pick up the black bowl and place it on the plate)
```

## Evaluation Protocol

1. **Train**: Policy conditioned on (text, robot_obs, video) where video reveals z.
2. **Test**: Held-out episodes with:
   - New bowl positions (±2cm perturbation from training)
   - Held-out human demos (not seen during training)
   - Shuffled which z is target per episode
3. **Metrics**:
   - **Primary**: Task success rate (did the robot pick the z-th bowl and place it on the plate?)
   - **Diagnostic**: Correct-bowl-selected rate (did the robot first grasp the correct bowl, regardless of placement?)
   - **Diagnostic**: Wrong-demo failure rate (when given wrong-z demo video, does the robot pick the wrong bowl, proving it uses the video)

## Expected Results

Based on the validated theorem ($\mathrm{Gain} = \frac{\Delta^2}{2}(1 - 1/N)$):

| N | Text-only success (predicted) | With video (predicted) |
|---|-------------------------------|------------------------|
| 1 | ~90% (no ambiguity) | ~90% |
| 2 | ~50% (random choice) | ~85% |
| 4 | ~25% | ~80% |
| 8 | ~12% | ~75% |

**The gap grows with N** — this is the scaling curve we're trying to verify in simulation.

---

# PART 2: Video Recording Instructions

## What You Need to Record

Total: **~120 videos** covering Family 1 (Spatial Aliasing) at N ∈ {2, 4, 8}. Each is 3-8 seconds, recorded on your phone.

## Setup (Do This Once)

### Equipment
- **Phone with video camera** (any modern smartphone works)
- **Tripod or stable mount** (critical — handheld is too shaky)
- **A table** (any flat surface, 60-100cm wide)
- **N black bowls** (need at least 8 visually identical bowls — any black bowls work; they don't need to match LIBERO's assets)
- **A plate** (one plate, distinct color from bowls)
- **Marker/tape** to mark bowl positions on the table

### Camera Placement
- **Third-person view**, angled down at 30-45° above horizontal
- Camera should see the entire table surface and all bowls
- Position: ~60-80cm from the nearest edge of the table, camera at head height
- **CRITICAL**: Use the same camera position for ALL videos (helps the model learn)
- Mark the tripod position with tape so you can return to it

### Lighting
- Consistent indoor lighting (no backlighting)
- Avoid harsh shadows
- Same lighting for all videos in one session

### Table Layout — Grid Markers
- Use removable tape to mark N positions on the table:
  - **N=2**: two marks, 20cm apart horizontally (left, right)
  - **N=4**: 2×2 grid, 20cm apart each direction
  - **N=8**: 4×2 grid, 20cm wide × 40cm deep
- Mark the plate position at the FRONT of the table, 15cm closer to the camera than the nearest bowl position
- The plate should be in the same position for all videos (target is consistent)

### Object Labels — CANONICAL z-index Mapping

The canonical z-index for each N is defined by `grid_positions()` in
`benchmark_design/build_aliased_bddl.py`. See the rendered diagrams at
`benchmark_design/index_diagrams/index_diagram_N{N}.png` for visual confirmation.

**You MUST match this exact mapping when you record** — the z in your filename
must correspond to the bowl at the position shown in the diagram for that N.

**Summary of mapping** (table top-down view, robot sits at x = +front):

- **N=2**:
  - z=1: front-left  (x = -0.10, y = +0.10)
  - z=2: front-right (x = -0.10, y = -0.10)

- **N=4** (2×2 grid, front row + back row):
  - z=1: front-left  (x = -0.15, y = +0.10)
  - z=2: front-right (x = -0.15, y = -0.10)
  - z=3: back-left   (x = +0.05, y = +0.10)
  - z=4: back-right  (x = +0.05, y = -0.10)

- **N=8** (4 columns × 2 rows):
  - z=1: position 1 (front-left-most)
  - z=2: position 2 (front-right of z=1)
  - ..., z=8: position 8 (back-right-most)
  - See `index_diagrams/index_diagram_N8.png` for exact layout

**Before recording**, print the `index_diagram_N{N}.png` for the variant you are
recording and place it next to your camera as a reference. Number the physical
bowl positions on your table with tape to match the diagram.

---

## Recording Protocol

### For Each Variant (N, z)
- N = number of bowls in the scene (2, 4, or 8)
- z = which bowl is the target (1, 2, ..., N)

**You record 5 videos per (N, z) combination** to give training diversity.

### Number of Videos to Record

| N | Number of z values | Videos per z | Total videos |
|---|--------------------|--------------|--------------|
| 2 | 2 (z=1, z=2) | 5 | 10 |
| 4 | 4 (z=1,2,3,4) | 5 | 20 |
| 8 | 8 (z=1..8) | 5 | 40 |
| **Total** | | | **70 videos for training** |

Plus **5 held-out videos per (N, z)**, shot in a separate session with slightly different lighting/camera angle:

| N | Held-out videos |
|---|-----------------|
| 2 | 10 |
| 4 | 20 |
| 8 | 40 |
| **Total held-out** | **70** |

**Grand total: ~140 videos** (~3-4 hours of recording).

You can start with just N=2 (10 train + 10 held-out = 20 videos, ~30 min) for an initial pilot, then scale up.

### Recording Script (Per Video)

Each video follows this exact sequence:

1. **Start**: Place N identical black bowls at positions 1, 2, ..., N. Place plate at front. Camera is recording.
2. **Frame 0-1s**: Hold empty hands visible to camera (shows starting state)
3. **Frame 1-3s**: Reach with ONE HAND to bowl at position z. Grasp it clearly.
4. **Frame 3-5s**: Lift the bowl, move it in a clear arc to the plate
5. **Frame 5-7s**: Place the bowl on the plate, release
6. **End**: Hand retracts out of frame. Stop recording.

**Total duration: 5-8 seconds per video.**

### Critical Do's and Don'ts

**DO:**
- ✅ Use the same N identical bowls for all videos with the same N (consistency)
- ✅ Use your dominant hand consistently
- ✅ Pick up the bowl cleanly — grasp is visible from above
- ✅ Move slowly and deliberately (don't rush)
- ✅ Keep the camera position identical for all videos in a session
- ✅ Record in landscape orientation (16:9)
- ✅ Name files using the naming convention below

**DON'T:**
- ❌ Don't touch or rearrange other bowls during the video
- ❌ Don't block the camera with your body
- ❌ Don't say anything (silent videos only)
- ❌ Don't wear shirts with text or distracting patterns
- ❌ Don't move the camera between videos in the same session
- ❌ Don't pick up two bowls — one bowl per video

### File Naming Convention

Name each video file as:
```
spatial_N{N}_z{z}_demo{demo_idx}_{session}.mp4
```

Examples:
- `spatial_N2_z1_demo1_train.mp4` — N=2 bowls, target z=1, demo 1, training session
- `spatial_N2_z1_demo2_train.mp4` — N=2 bowls, target z=1, demo 2, training session
- `spatial_N4_z3_demo1_heldout.mp4` — N=4 bowls, target z=3, held-out session

Use `train` for the main recording session, `heldout` for a separate later session.

### Save Location
Save all videos to:
```
/home/zhiyuan/Codes/video-prediction-policy/data/human_videos/
├── spatial/
│   ├── N2/
│   │   ├── z1/
│   │   │   ├── spatial_N2_z1_demo1_train.mp4
│   │   │   └── ...
│   │   └── z2/
│   ├── N4/
│   └── N8/
```

---

## Session-by-Session Recording Plan

**Session 1 (Pilot, ~30 min)**: Record N=2 variant only
- 10 training videos (2 z × 5 demos)
- Test: Does the recording protocol work? Are videos visually clear?

**Session 2 (~1 hour)**: Record N=4 variant
- 20 training videos (4 z × 5 demos)
- Different lighting/time of day from Session 1 ideally

**Session 3 (~1.5 hours)**: Record N=8 variant
- 40 training videos (8 z × 5 demos)
- Hardest — need to keep track of which bowl is position z

**Session 4 (~1.5 hours) — Held-out set**: Record held-out videos for all N
- New session, different lighting, slightly different camera angle
- This tests generalization to novel demo appearances
- 10 + 20 + 40 = 70 videos

---

## How to Verify Your Videos Are Good

After each session, spot-check 3-5 random videos:

1. **Visual check**: Can you clearly see which bowl is being picked up?
2. **Frame check**: Are all N bowls visible at the start of the video?
3. **Duration check**: 3-8 seconds, not shorter, not longer
4. **Audio check**: Silent (or at least no speaking)
5. **Consistency check**: Camera position same as other videos?

If any video fails, re-record it immediately (while the scene is still set up).

---

## Data After Recording

Once you have all ~140 videos, run:
```bash
python tools/extract_human_video_features.py \
    --video_dir ./data/human_videos/spatial \
    --wan_model_dir /home/zhiyuan/.cache/huggingface/hub/Wan2.1-VACE-1.3B \
    --output_dir ./data/human_videos_wan_features
```

This extracts Wan DiT features from each video (~20-30 min total).

After that, we can train the full LIBERO-Aliased model.

---

## Summary: What You Need to Do

1. **Buy/gather 8 identical black bowls + 1 plate** (if you don't already have them)
2. **Set up a tripod** at your table, consistent camera angle
3. **Record Session 1 (N=2, ~30 min)** as a pilot to verify the protocol works
4. **Share the pilot videos with me** — I'll check they're usable for Wan feature extraction
5. **If pilot works**, record Sessions 2-4 over the next few days
6. **Total time commitment**: ~4 hours of recording + ~1 hour of setup

While you record, I will:
- Build the LIBERO-Aliased BDDL generator (programmatic task creation)
- Implement the Wan feature extraction for phone-camera videos
- Extend the sparse gate architecture to support variant-conditioned training
- Write the training script for the new benchmark
