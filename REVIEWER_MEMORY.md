# Reviewer Memory

*Persistent memory for the adversarial GPT reviewer across review rounds.*
*Difficulty: nightmare — reviewer has direct repo access and verifies all claims independently.*

---

## Round 1 — Score: 3/10

- **Suspicion**: Ongoing conceptual confusion between "online state representation" (robot camera obs) and "demo-derived task representation" (from human video). Author may conflate these when describing "replacing VPP's predictive features."
- **Suspicion**: CLUB/InfoNCE implementation has bugs — lazy instantiation after optimizer, commented-out CLUB training step, globals for feature passing. Author may claim these "worked" without fixing them.
- **Suspicion**: "Video-only" claim will quietly reintroduce hand trajectories, object trajectories, or canned embodiment images through the back door.
- **Unresolved**: No actual VRAM measurements provided. Any claim about Wan training on 12GB is unsubstantiated.
- **Unresolved**: No motion-retargeting or text-goal baselines defined. Without these, the same ICML reviewer criticism will return.
- **Patterns**: The CLAUDE.md describes difficulty as "nightmare" but the actual plan is vague — no concrete architecture diagram, no training recipe, no baseline list.
- **Key finding**: VPP's state/goal split is the correct integration point (goal conditioning, not state replacement), but author's framing suggests they haven't realized this yet.
- **Key finding**: Official DiffSynth-Studio VACE and old VACE-E are architecturally different systems — "switching backbones" is not a drop-in.

## Round 1 (v3, experimental review) — Score: 2/10

- **VERIFIED**: z_task collapses — cosine similarity ~0.9985 across all human demos. Task Encoder maps everything to same point.
- **VERIFIED**: Invalid task mapping — same 20 PH2D demos reused for all 10 LIBERO tasks with conflicting labels. InfoNCE-task is contradictory.
- **VERIFIED**: Train/val leakage — train_demo_goal.py trains on full dataset, not train split.
- **VERIFIED**: Camera mismatch — training uses duplicated static image as gripper, eval uses real eye-in-hand.
- **VERIFIED**: Embodiment CLIP embeddings are random placeholders, not real end-effector images.
- **VERIFIED**: LIBERO-Spatial tasks are inferrable from observation alone — goal conditioning unnecessary.
- **Suspicion**: The 0.1167 vs 0.1279 gap is noise, not signal.
- **Pattern**: Author builds clean architecture but experiments are fundamentally broken.

---

## Round 3 (v2) — Score: 5/10

- **Previous suspicions addressed?**:
  - Stale docs: YES — EXPERIMENT_PLAN rewritten, consistent CALVIN/Franka/Booster
  - Architecture-code mismatch: PARTIALLY — code now has CALVIN-compatible subclass but had hard blockers
- **New suspicions**:
  - denoise_actions called with wrong signature in eval_forward → FIXED
  - configure_optimizers excludes new modules → FIXED (override added)
  - condition_dim hardcoded instead of reading from Video Former → FIXED
  - SVD still loaded even when use_dino_obs=True (base class __init__)
- **Unresolved**:
  - No CALVIN training config pointing to new subclass
  - No dataset emitting demo_wan_features
  - Human demo source for CALVIN tasks not yet recorded
  - DINO observation path is ablation, not default (clarified in docs)
- **Patterns**: Author fixes specific bugs promptly but integration plumbing (configs, datasets, eval wiring) consistently lags.

---

## Round 1 (v2, fresh loop) — Score: 4/10

- **Suspicion**: z_task will behave like a 3-way task label, not a rich embodiment-agnostic plan
- **Suspicion**: The repo still trains through SVD-centric VPP codepaths despite plan saying no SVD
- **Suspicion**: Frozen Wan features from one layer/timestep may be too unstable for control
- **Suspicion**: "Video-only" will be attacked unless training-time label dependence is stated explicitly
- **Key recommendation**: Build on HAT/ACT+DINO, not VPP. Isolate contribution to Wan + disentanglement module.
- **Unresolved**: No runnable code for the corrected architecture. No actual training. No results.

---

## Round 2 (old loop) — Score: 5/10

- **Previous suspicions addressed?**:
  - State/goal confusion: YES in docs, partially in code (new VPP_policy_demo_goal.py subclass)
  - CLUB bugs: YES (clean rewrite + gradient freeze test passes)
  - "Video-only" backdoor: NOT YET — protocol specified but not validated with real features
  - VRAM measurements: NOT YET — step0 has measurement code but hasn't been run
  - No baselines: PARTIALLY — baselines defined in docs but no code
- **New suspicions**:
  - Author claimed ModelManager API exists in DiffSynth — it doesn't. Infrastructure claims need extra scrutiny.
  - step0 VAE encoding path may not be correct (Wan VAE expects specific tensor formats)
  - VPP_policy_demo_goal.py subclass hasn't been tested end-to-end — may have integration bugs
- **Unresolved**:
  - No actual VRAM measurements
  - No real Wan feature extraction run
  - CLUB loss is asymmetric (pushes z_task only, not z_emb)
  - No encoder baselines (DINO, CLIP, SVD features without disentanglement)
- **Patterns**: Author concedes genuine issues promptly but replacement claims sometimes don't match code reality.
