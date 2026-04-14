# Research Wiki Index

*Two parallel project threads:*
*(A) Interactive multimodal hint routing (SlotAsk) — ideas + claims C1-C4 + gaps G6-G11.*
*(B) **ICML 2027 transfer-identifiability theorem** — linear-L¹ lower bound on marginal-invariant cross-embodiment transfer. Claims C5-C7 + gaps G12-G15. Active as of 2026-04-14.*
*Auto-generated. Last updated: 2026-04-14.*

## Papers

### Core — SlotAsk thread (9)

- [Ask-to-Clarify (arXiv 2509.15061, 2025)](papers/ask_to_clarify2025.md) — VLM + diffusion + signal-detector router; closest scaffold, text-only
- [CLARA (RA-L 2023)](papers/park2023_clara.md) — LLM uncertainty → clear/ambiguous/infeasible + text Q-gen
- [AmbResVLM (IROS 2025)](papers/chisari2025_ambresvlm.md) — scene-grounded VLM ambiguity detection + text clarification
- [KnowNo / Robots That Ask For Help (CoRL 2023)](papers/ren2023_knowno.md) — conformal prediction for LLM planner asking
- [IntroPlan (NeurIPS 2024)](papers/liang2024_introplan.md) — introspective planning aligns LLM uncertainty with ambiguity
- [Ask Before You Act (RSS 2025 WS)](papers/ask_before_you_act2025.md) — π₀-FAST token entropy → teleop intervention
- [Uncertainty Comes for Free (UCFF, 2025)](papers/he2025_ucff.md) — diffusion denoising variance → HIL intervention
- [This&That (ICRA 2025)](papers/wang2025_thisandthat.md) — 2D pointing + language → video plan
- [CodeDiffuser (RSS 2025)](papers/yin2025_codediffuser.md) — VLM code → 3D attention → diffusion policy

### Core — ICML 2027 transfer-identifiability thread (4)

- [LeWorldModel (arXiv 2603.19312, 2026)](papers/lewm2026.md) — first stable end-to-end pixel JEPA, 2-loss SIGReg anti-collapse, 48× faster planning
- [Cosmos Policy (2026)](papers/kim2026_cosmos_policy.md) — latent-frame injection on Cosmos-Predict-2B; LIBERO 90.5%, real 70%+; candidate VLA baseline for §5-§7
- [FLARE (2025)](papers/zheng2025_flare.md) — future-latent alignment w/ VL embeddings; RoboCasa 70.1%; **action-free video supplementation** = our cross-embodiment motif
- [Spatial Forcing (2025)](papers/song2025_spatial_forcing.md) — auxiliary VGGT 3D alignment; LIBERO 99.4%; alignment loss structurally similar to SIGReg/DANN

### Related (8)

- [VCA Vision-Click-Action (2026)](papers/vca2026.md) — click → SAM2 → transformer policy
- [RoVI (2025)](papers/rovi2025.md) — hand-drawn sketch → VIEW pipeline
- [Interleave-VLA (CoRL 2025)](papers/interleave_vla2025.md) — interleaved image-text instructions
- [DoRO (2022)](papers/pramanick2022_doro.md) — multi-view referential disambiguation + text Q-gen
- [MIEL "Take That for Me" (2025)](papers/miel_take_that_for_me.md) — exophoric multi-signal clarification
- [LPWM Latent Particle World Models (ICLR 2026)](papers/lpwm2026.md) — first scalable real-world object-centric world model with action+language+image conditioning
- [Causal World Modeling (Li 2026)](papers/li2026_causal_world_model.md) — LingBot-VA MoT async dual-stream; "causal" via attention masking, not SCM
- [FUTURE-VLA (Fan 2026)](papers/fan2026_future_vla.md) — Qwen3-VL + FAST spectral action tokens; LIBERO 75.4%
- [Video Generators are Policies (Liang 2025)](papers/liang2025_video_policy.md) — frozen SVD + action-decoder on RoboCasa; closest prior to our freeze-Wan pipeline

### Peripheral (1)
- [GraphCoT-VLA (2025)](papers/graphcot_vla2025.md) — 3D scene graph + CoT for ambiguous instructions

## Ideas (4)

- [SlotAsk](ideas/slotask.md) — **active**, **lead**. Slot-based cost-sensitive clarification routing.
- [Referent Not Demo (P1/P2/P3)](ideas/referent_not_demo.md) — **active**, **backup**. Videos as referent pointers, not demonstrations.
- [FactorAsk](ideas/factorask.md) — proposed. Factored uncertainty → modality routing. Backup to SlotAsk.
- [InfoGain Router](ideas/infogain_router.md) — proposed. EIG-calibrated modality selection. Follow-up paper.

## Experiments (3)

- [E1: Step 6 synthetic verification (K=2,3,5,10)](experiments/E1_step6_synthetic.md) — 2026-04-13, SUPPORTS C5+C6
- [E2: LIBERO Phase A N=500 benchmark](experiments/E2_libero_phase_a_n500.md) — 2026-04-14, SUPPORTS C7, pipeline-validates C5
- [E3: LIBERO cross-task diagnostic (loss interference)](experiments/E3_libero_cross_task_diagnostic.md) — 2026-04-14, SUPPORTS C7

## Claims (7)

**SlotAsk thread**
- [C1: Slot-based Pareto dominance on grounding](claims/C1_slotask_pareto.md) — reported, medium
- [C2: Action-style needs video](claims/C2_slotask_action_video.md) — reported, **low** (conditional)
- [C3: Learned classifier matches oracle](claims/C3_slotask_learned_routes.md) — reported, medium
- [C4: Variance gate reliability](claims/C4_slotask_variance_gate.md) — reported, medium

**ICML 2027 transfer-identifiability thread**
- [C5: Linear-in-L¹ lower bound for marginal-invariant transfer](claims/C5_linear_L1_lower_bound.md) — **SUPPORTED** (Codex-verified, synth-matched within 0.5%)
- [C6: Universal constant c = 1/2 across K](claims/C6_universal_constant.md) — **SUPPORTED**
- [C7: SIGReg net-harmful as auxiliary in this setting](claims/C7_sigreg_harmful_aux.md) — **SUPPORTED** by E2+E3; contradicts paper:lewm2026 context

## Gaps

See [gap_map.md](gap_map.md). **10 active** gaps: G6-G11 (SlotAsk thread) + G12-G15 (transfer-identifiability thread). Old G1-G5 superseded.
