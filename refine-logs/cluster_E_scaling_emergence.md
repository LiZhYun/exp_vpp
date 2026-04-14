# Cluster E — Scaling Laws, Emergence, and Cross-Embodiment Empirics in Robot Learning

**Compiled:** 2026-04-11
**Scope:** Exhaustive literature map for ICML 2027 submission on fundamentally novel robot-learning work. Every claim from a paper is attributed; any unverified detail is flagged with `[unverified]`. Relevance to answering Physical Intelligence's "emergence thesis" is rated on a 1–5 star scale (5 = directly addresses or enables a rebuttal).

**Anchoring question.** Physical Intelligence (Dec 2025) claims: with enough diverse pre-training, cross-embodiment (human→robot) transfer *emerges automatically*, without architectural inductive bias. Any new architectural method pitched to ICML 2027 must confront this head-on. Cluster E tells us what has actually been shown empirically — where scaling works, where it stalls, what "emergence" really looks like, and whether the emergence thesis is airtight.

---

## A. Master paper list

Papers are grouped by sub-area. `[stars]` = relevance to PI-emergence rebuttal.

### A.1 Classic LLM scaling law framework (reference points)

1. **Kaplan et al., "Scaling Laws for Neural Language Models"** (OpenAI, 2020, arXiv 2001.08361). Power-law fit of test loss against N (params), D (data), C (compute) across >7 orders of magnitude. Thesis: larger models are more sample-efficient; optimal compute is spent mostly on model size. `[2/5]` — framework only; does not constrain robotics claims directly.
2. **Hoffmann et al., "Training Compute-Optimal Large Language Models" (Chinchilla)** (DeepMind, NeurIPS 2022, arXiv 2203.15556). 400 models, 70M–16B params, 5B–500B tokens. Conclusion: model and data should scale ~equally (≈20 tokens per parameter). Chinchilla (70B, 1.4T tokens) beat Gopher (280B, 300B tokens). `[2/5]`.
3. **Wei et al., "Emergent Abilities of Large Language Models"** (2022, arXiv 2206.07682). Catalogues 137 benchmarks where performance is "near-random until a critical scale, then rises sharply." This is the canonical *positive* emergence thesis. `[4/5]` — PI's argument is a direct translation of this into embodiment.
4. **Schaeffer et al., "Are Emergent Abilities of Large Language Models a Mirage?"** (NeurIPS 2023, arXiv 2304.15004). Counter-thesis: apparent emergence is an artifact of non-linear/discontinuous metrics (e.g., exact-match, multiple-choice grade); continuous metrics show smooth scaling. ≥92% of Wei et al.'s claimed emergences disappear under rescaled metrics. `[5/5]` — this is the direct rebuttal template for any emergence claim, PI's included.
5. **Michaud, Liu, Girit, Tegmark, "The Quantization Model of Neural Scaling"** (NeurIPS 2023, arXiv 2303.13506). Theorises that networks learn discrete "quanta" of skill; when quanta frequencies follow a power law, so does loss; emergence is the phase at which a quantum is acquired. `[4/5]` — gives a mechanism under which emergence is still real but predictable from data frequencies.
6. **Bahri, Dyer, Kaplan, Lee, Sharma, "Explaining Neural Scaling Laws"** (PNAS 2024, arXiv 2102.06701). Four scaling regimes (variance-limited / resolution-limited × parameters / data) from geometry of the data manifold. `[3/5]`.
7. **Clauw, Stramaglia et al., "Information-Theoretic Progress Measures reveal Grokking is an Emergent Phase Transition"** (2024, arXiv 2408.08944). Uses higher-order mutual information / O-information to detect the transition from redundancy-dominated (memorisation) to synergy-driven (generalising) circuits. `[3/5]`.
8. **"Scaling Laws Are Unreliable for Downstream Tasks: A Reality Check"** (2025, arXiv 2507.00885). Large-scale meta-analysis: only ~39% of downstream tasks exhibit linear scaling from pre-training loss; the rest show emergence, inverse, or U-shaped scaling. `[5/5]` — tells us that emergence claims extrapolated from pre-training loss are *usually wrong*.
9. **"Scaling Laws for Predicting Downstream Performance in LLMs"** (2024, arXiv 2410.08527). Tries to rehabilitate the extrapolation via two-stage linear-in-loss models. `[2/5]`.
10. **"Reconciling Kaplan and Chinchilla Scaling Laws"** (2024, arXiv 2406.12907). Explains discrepancy between the two sets of fits. `[1/5]`.

### A.2 Scaling laws in robot learning (the core target)

11. **Lin, Hu, Zhang, Wei, Cao, Pan, Shao, Gao, Zhang, Wu, "Data Scaling Laws in Imitation Learning for Robotic Manipulation"** (ICLR 2025 Oral, CoRL 2024 X-Embodiment WS best paper, arXiv 2410.18647). 40k demonstrations, 15k+ real rollouts. **Fitted exponents (Fig. 5):** Pour-Water α ≈ −0.36 (objects), −0.28 (environments), −0.32 (env-obj pairs); Mouse-Arrangement α ≈ −0.33 / −0.27 / −0.30 ; r > 0.96. Scales M ∈ {1,2,4,8,16,32} environments and N ∈ {1,2,…,32} objects. **Key finding:** diversity of environments and objects matters far more than demos per env; performance plateaus around 50 demos per env-obj pair; 32 environments × 50 demos → ≈90% success on novel env + novel obj. **Visual backbone ablation:** fine-tuning DINOv2 ViT beat ImageNet-ResNet and CLIP ViT; DINOv2 wins because it captures scene layout and object boundaries. **Critical detail:** initial-pose randomisation is required to avoid overfitting. `[5/5]`.
12. **Pearce, Rashid, Kanervisto, Bignell, Sun, et al., "Scaling Laws for Pre-training Agents and World Models"** (Microsoft / ICML 2025, OpenReview HHwGfLOKxq, arXiv 2411.04434). Shows Kaplan-style power laws hold in *both* world modelling and imitation learning on tokenised observation/action agents. **Crucial caveat:** the coefficients (and compute-optimal N/D ratios) depend heavily on the *tokenizer's* compression rate — more tokens per observation shifts the optimum. `[4/5]` — the tokenizer dependence is a giant opening; the "right representation" is free variance in the scaling-law coefficients, and architecture picks the representation.
13. **Sartor, Thompson, "Neural Scaling Laws in Robotics"** (MIT FutureTech, 2024, arXiv 2405.14005). Meta-analysis of 327 papers. Claim: robot performance follows power laws and "scales notably faster than language tasks." Pro-scaling but qualitative — no specific exponents reported publicly. `[3/5]`.
14. **"Is Diversity All You Need for Scalable Robotic Manipulation?"** (AgiBot / OpenDriveLab, 2025, arXiv 2507.06219). Decomposes diversity into task / embodiment / expert axes. **Findings:** (i) task diversity follows predictable power-law scaling ; (ii) **multi-embodiment pre-training is optional** — high-quality single-embodiment pretraining can transfer *better* during fine-tune ; (iii) expert diversity *hurts* via velocity multimodality, their "GO-1-Pro" debias gives +15% = equivalent to 2.5× more data. `[5/5]` — directly challenges PI's "diverse embodiments drive emergence" claim.
15. **Saxena, Garg, Sundaralingam et al., "What Matters in Learning from Large-Scale Datasets for Robot Manipulation"** (NVIDIA, ICLR 2025, arXiv 2506.13536). Controlled dataset-composition study. Finding: **camera pose and spatial arrangement** are the *most critical* axes of diversity; retrieval strategies over DROID can outperform training on the full DROID by up to 70%. `[4/5]`.
16. **Belkhale, Sadigh, "Efficient Data Collection for Robotic Manipulation via Compositional Generalization"** (Stanford, 2024, arXiv 2403.05110). Shows compositional data collection: 77.5% success on novel combinations vs. 2.5% without. But also flags failures when composed factors physically interact (e.g., object shape × gripper). `[3/5]`.
17. **Xue, blog + project, "Pathways to Data Scaling Law of Robotics Foundation Model"** (2025). Review synthesising current estimates; notes significantly slower rate than LLMs in terms of data efficiency per demonstration. `[2/5]`.
18. **CoRL 2024 Workshop "Data-Driven Policy Learning Meets Scaling Law: Robot's New Era?"**. Venue where most of the above work was first aired — useful to scan programme for follow-ups.

### A.3 Physical Intelligence papers (the competing thesis)

19. **π₀: "A Vision-Language-Action Flow Model for General Robot Control"** (Physical Intelligence, 2024, arXiv 2410.24164). 3B PaliGemma-backbone + flow-matching action expert; trained on a proprietary multi-robot mixture (single arm, dual arm, mobile). Generalist benchmark: competitive on Bridge/ALOHA/Libero, strong on long-horizon real-world tasks. `[5/5]`.
20. **π₀-FAST** (Physical Intelligence, 2025). Introduces Frequency-space Action Sequence Tokenization (DCT-based) → enables AR version of π₀ with ≈5× faster training than flow matching. `[3/5]` — mostly training efficiency, not scaling.
21. **π₀.₅: "a Vision-Language-Action Model with Open-World Generalization"** (Black et al., CoRL 2025 Oral, arXiv 2504.16054). Heterogeneous co-training: robot teleop + web data + semantic sub-task prediction + object detections. **Headline demo:** cleans kitchens/bedrooms in unseen homes; 10–15 min multistage behaviours. The paper's claim is that *heterogeneous co-training is how open-world generalisation arrives*. `[5/5]`.
22. **π*₀.₆: "a VLA That Learns From Experience"** (Physical Intelligence, Nov 2025, arXiv 2511.14759). Introduces RECAP (RL with Experience and Corrections via Advantage-conditioned Policies). **Claims:** throughput on hardest tasks doubles, failure rates halve; fold laundry in novel homes, run an espresso bar 5:30am–11:30pm, assemble 59 packaging boxes without interruption. `[4/5]` — shifts the frontier from pure imitation to deployment RL.
23. **"Emergence of Human to Robot Transfer in Vision-Language-Action Models"** (Physical Intelligence, Dec 2025, arXiv 2512.22414). **THE paper to beat.** See deep dive in §D. `[5/5]`.

### A.4 Cross-embodiment / generalist robot policies

24. **Brohan et al., "RT-1: Robotics Transformer for Real-World Control at Scale"** (Google, 2022, arXiv 2212.06817). 130k episodes over 17 months, 13 EDR robots, 700+ tasks. 97% success on seen tasks; ablations show success scales with number of tasks and data fraction. `[3/5]`.
25. **Brohan et al., "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control"** (Google, 2023, arXiv 2307.15818). Internet VLM co-training. Unseen-scenario success: 32% (RT-1) → 62% (RT-2). "Emergent" capabilities via web pretraining: reasoning over novel commands, novel objects, math/arithmetic prompts. `[4/5]` — first "emergence in robotics" claim in earnest.
26. **Open X-Embodiment Collaboration (Padalkar et al.), "Open X-Embodiment: Robotic Learning Datasets and RT-X Models"** (2024, arXiv 2310.08864). 1M+ trajectories across 22 embodiments. **Cross-embodiment numbers:** RT-1-X averages +50% success vs. single-robot baselines; RT-2-X *triples* real-world performance and shows 3× emergent-skill success vs. RT-2. `[5/5]`.
27. **Octo Model Team (Ghosh, Walke, Levine et al.), "Octo: An Open-Source Generalist Robot Policy"** (RSS 2024, arXiv 2405.12213). 800k trajectories from OXE, transformer diffusion policy, 9 real robot setups. Beats RT-1-X; matches RT-2-X at ~10x less params. `[4/5]`.
28. **OpenVLA (Kim, Pertsch et al.)** (2024, arXiv 2406.09246). 7B Llama-2 + DINOv2+SigLIP on 970k demos. Beats RT-2-X (55B) by 16.5 pts in absolute success — 7× smaller, an order of magnitude fewer params. First reproducible open VLA. `[4/5]`.
29. **MiniVLA** (SAIL 2024/25 blog). OpenVLA scaled *down* from 7B → 1B improves LIBERO-90 from 62% → 82% — **evidence that bigger is not better at fixed data**. `[5/5]`.
30. **VLA-0-Smol** (Robot Learning Collective, 2025). 500M param model matches performance of models 6× larger on LIBERO. `[4/5]`.
31. **Doshi, Yang, Mees, Chen, Finn, "CrossFormer: Scaling Cross-Embodied Learning"** (CoRL 2024 Oral, arXiv 2408.11812). 900k trajectories, 30 embodiments (single/dual arm, wheeled, aerial, quadruped). **No manual observation/action alignment.** Matches specialist policies; beats prior cross-embodiment SOTA. `[4/5]`.
32. **Wang, Chen, Zhao, He, "HPT: Heterogeneous Pre-trained Transformers"** (NeurIPS 2024 Spotlight, arXiv 2409.20537). 1B param trunk, 50 datasets, 200k trajectories (real + sim + video + deployed). >20% lift on unseen tasks. `[4/5]`.
33. **RDT-1B (Liu, Wu et al.)** (2024, arXiv 2410.07864). 1.2B diffusion transformer, 46 datasets, 1M+ episodes; Physically Interpretable Unified Action Space to harmonise robot action spaces. `[3/5]`.
34. **X-VLA: Soft-Prompted Transformer** (2025, arXiv 2510.10274, ICLR 2026). Adds per-embodiment learnable "soft prompts" to a shared flow-matching transformer. 0.9B model reaches SOTA on 6 sim + 3 real platforms. `[4/5]` — architectural answer to embodiment diversity.
35. **NVIDIA GR00T N1 / N1.6** (2025, arXiv 2503.14734). 2B-param dual-system (System-1 reflex + System-2 VLM) humanoid foundation model, co-trained Omniverse/Cosmos synthetic + real humanoid data. `[3/5]`.
36. **Gemini Robotics** (Google DeepMind, 2025). Gemini 2.0 backbone + action decoder; dexterous tasks like origami, playing cards; June 2025 on-device variant. Details sparse / proprietary. `[3/5]`.
37. **Figure Helix** (Figure AI, 2025). VLA for full humanoid upper-body continuous control; "Project Go-Big" claims direct human→robot transfer from egocentric video. `[3/5]`.
38. **Generalist AI GEN-0 / GEN-θ / GEN-1** (Nov 2025 + Apr 2026 blog). 270k → 500k+ hours of **real-world manipulation** interaction data. Claim: "Harmonic Reasoning" (think + act simultaneously), cross-embodiment 6/7/16+ DoF, explicit scaling-law claims for robotics. GEN-1 claims ~99% reliability on physical tasks. `[4/5]`.
39. **Bytedance GR-1: "Unleashing Large-Scale Video Generative Pre-training for Visual Robot Manipulation"** (2023, arXiv 2312.13139). Video pretrain → finetune. CALVIN success 88.9% → 94.9%. `[3/5]`.
40. **GR-2: "Generative Video-Language-Action Model with Web-Scale Knowledge"** (Bytedance, 2024, arXiv 2410.06158). 38M video clips, 50B tokens pretraining. 97.7% avg success across 100+ manipulation tasks. `[4/5]` — the current best empirical case for video-pretraining scaling.
41. **RoboAgent** (2023, arXiv 2309.01918). 7500 trajs → 12 skills over 38 tasks; 40% lift vs. prior methods. Early "data-efficient generalist" evidence. `[2/5]`.
42. **BC-Z** (Jang, Irpan et al., CoRL 2021, arXiv 2202.02005). 25,877 demos, 100+ tasks. Zero-shot success on 24 unseen tasks at 44%. First real evidence that scaling tasks → zero-shot generalisation. `[2/5]`.
43. **BridgeData V2** (Walke et al., CoRL 2023, arXiv 2308.12952). 53,896 trajs, 24 environments. Cross-institution generalisation shown; used as the canonical "small but diverse" benchmark. `[2/5]`.
44. **Mobile ALOHA** (Fu, Zhao, Finn, CoRL 2024, arXiv 2401.02117). Bimanual whole-body teleop; co-training with static ALOHA lifts success by up to 90% with just 50 demos per task. `[2/5]`.
45. **DROID** (Khazatsky, Pertsch et al., RSS 2024, arXiv 2403.12945). 76k trajectories, 350h, 564 scenes, 86 tasks, 52 buildings, 13 institutions. Policies trained on DROID gain +22 ID / +17 OOD pts vs. OXE. `[3/5]`.
46. **MimicGen / HumanoidGen** (NVIDIA, 2023–25). 1000 demos from 10 originals via spatial augmentation. `[2/5]`.
47. **EgoMimic** (2025). Co-train manipulation policies from Aria-glasses human video + bimanual teleop. `[3/5]`.

### A.5 Pretrained vision & video representations for control

48. **Nair, Rajeswaran, Kumar, Finn, Gupta, "R3M: A Universal Visual Representation for Robot Manipulation"** (CoRL 2022, arXiv 2203.12601). Ego4D + time-contrastive + video-language + L1; +20% over scratch, +10% over CLIP/MoCo on 12 sim tasks. Limitation: *fully frozen* R3M caps ceiling — PLEX etc. do better with tunable encoders. `[3/5]`.
49. **Majumdar, Yadav et al., "Where are we in the search for an Artificial Visual Cortex for Embodied Intelligence?" (VC-1)** (NeurIPS 2023, arXiv 2303.18240). CortexBench 17 tasks; MAE on 4.3M images / 4000h egocentric video; VC-1 wins on average but does not dominate any task — task-specific adaptation needed. `[4/5]` — empirical basis of "pretrained-vision-alone isn't enough".
50. **Hu, Chen, Nagarajan et al., "For Pre-Trained Vision Models in Motor Control, Not All Policy Learning Methods are Created Equal"** (ICML 2023). Documents that the benefit of frozen PVRs depends heavily on downstream policy class. `[3/5]`.
51. **Zhao, "What Makes Representation Learning from Videos Hard for Control?"** (2024 pre-print). Distribution shift between videos and robot observations eats most of the benefit. `[3/5]`.
52. **ViPRA: Video Prediction for Robot Actions** (2025, arXiv 2511.07732). Unlabeled-video pretraining → future visual + latent action prediction, then fine-tune with actions. `[3/5]`.

### A.6 Generalisation bottlenecks / OOD failures

53. **RoboFail: "Analyzing Failures in Robot Learning Policies"** (2024, arXiv 2412.02818). Deep RL meta-model predicts where VLAs will fail; finds language-conditioned VLAs still hit ~47.8% in language-following benchmarks and rely more on vision than instructions. `[4/5]`.
54. **"Unpacking Failure Modes of Generative Policies"** (2024, arXiv 2410.04640). Runtime monitoring of consistency + progress; VLAs fail on subtle visual perturbations, OOD object poses. `[4/5]`.
55. **REALM: "Real-to-Sim Validated Benchmark for Generalization"** (2025, arXiv 2512.19562). 15 perturbation factors, 7 skills, 3500+ objects. Isolates: texture, lighting, camera, distractors, table height, etc. `[4/5]`.
56. **PolaRiS: Real-to-Sim Evaluation for Generalist Policies** (2025, arXiv 2512.16881). Neural reconstruction → interactive sim from real scans. `[3/5]`.
57. **"Grounding Sim-to-Real Generalization in Dexterous Manipulation"** (2025, arXiv 2603.22876). OOD-sim vs. real correlation; finds domain-randomisation helps, rendering fidelity does too. `[3/5]`.
58. **SimplerEnv** (Li, Ren, Xu, Wu, 2024, arXiv 2405.05941). 1500+ paired sim/real evaluations; strong correlation between sim and real policy rankings. `[3/5]`.
59. **"Robot Policy Evaluation for Sim-to-Real Transfer: A Benchmarking Perspective"** (2025, arXiv 2508.11117). Review. `[2/5]`.
60. **"How Generalizable is My Behavior Cloning Policy? A Statistical Framework"** (Vincent et al., Stanford 2024). Hypothesis testing for policy generalisation. `[3/5]`.

### A.7 Behaviour cloning theory (sample-complexity foundations)

61. **Foster, Block, Misra, Krishnamurthy, Sun, "Is Behavior Cloning All You Need? Understanding Horizon in Imitation Learning"** (NeurIPS 2024, arXiv 2407.15007). Shows BC with log-loss can achieve *horizon-independent* sample complexity if cumulative payoff is controlled — kills the classical "BC has quadratic horizon blow-up" story under the right conditions. `[4/5]`.
62. **Tu, Robey, Matni, Pappas, Morari, "On the Sample Complexity of Stability-Constrained Imitation Learning"** (L4DC 2022). Incremental-gain stability of expert → polynomial-in-T generalisation bounds. `[3/5]`.

### A.8 Project-internal references

63. Internal memory `project_redesign_state.md` — the H2ReGo / cross-embodiment project is currently at 6/10 post-review; Cluster E feeds the "what must our architecture beat" question.

---

## B. The 10 must-read empirical papers

Ranked by direct relevance to the PI-emergence debate *and* to defending an architectural method.

| # | Paper | Why it's essential |
|---|------|-------------------|
| 1 | **PI, "Emergence of Human→Robot Transfer in VLAs" (2512.22414)** | The paper we must answer. Sets the bar. |
| 2 | **Lin et al., "Data Scaling Laws in Imitation Learning" (2410.18647)** | The only rigorous fit of α for robot manipulation: α≈0.27–0.36 (env/obj/env-obj), plateau at ≈50 demos/pair. |
| 3 | **Pearce et al., "Scaling Laws for Pre-training Agents and World Models" (2411.04434)** | Scaling coefficients depend on tokenizer — i.e. on *representation choice*, which is architecture's playing field. |
| 4 | **Schaeffer et al., "Are Emergent Abilities a Mirage?" (2304.15004)** | The rebuttal template: remeasure PI's emergence with linear metrics before believing it. |
| 5 | **Shi et al., "Is Diversity All You Need for Scalable Robotic Manipulation?" (2507.06219)** | Direct challenge: single-embodiment data can beat multi-embodiment pretraining for transfer; expert diversity hurts. |
| 6 | **Open-X-Embodiment / RT-X (2310.08864)** | +50% (RT-1-X) / 3× (RT-2-X) cross-embodiment lifts — the *canonical* positive cross-embodiment number. |
| 7 | **π₀ (2410.24164)** + **π₀.₅ (2504.16054)** | PI's architectural + data story pre-emergence paper. The "recipe" the emergence paper is built on. |
| 8 | **Saxena et al., "What Matters in Learning from Large-Scale Datasets" (2506.13536)** | Camera pose + spatial arrangement are the critical axes; retrieval beats full-dataset training by up to 70%. |
| 9 | **Wei et al., "Emergent Abilities of LLMs" (2206.07682)** | The ideological parent of PI's thesis. Know the original. |
| 10 | **MiniVLA blog + VLA-0-Smol (2025)** | Cold-water evidence that *bigger is not better*: 1B beats 7B on LIBERO, 500M matches 3B — pure scaling is not everything. |

---

## C. "Scaling does / does not solve X" matrix

Each cell cites the best published evidence. `[S]` = solved by scale, `[P]` = partial, `[N]` = not solved.

| Generalisation axis | Status | Best evidence |
|----|----|----|
| **Novel object (within trained category)** | `[S]` | Lin 2025: 32 env × 1 obj each × 50 demos → 90% on unseen objects. RT-2 emergent object recognition. |
| **Novel environment / scene (same task)** | `[S]` | Lin 2025 power-law α≈0.28. π₀.₅: kitchens in unseen homes. |
| **Novel task (language command unseen at train)** | `[P]` | BC-Z 44% on 24 unseen tasks; RT-2 32→62% on unseen scenarios. π₀.₅ needs semantic co-training to reach competent. |
| **Compositional combinations (new object×new skill)** | `[P]` | Belkhale 2024: 77.5% with compositional collection vs. 2.5% without; still fails on physically-interacting factors. |
| **Cross-embodiment (same morphology class, different arm)** | `[S]` | RT-X +50% (RT-1-X), 3× (RT-2-X); CrossFormer matches specialist. |
| **Cross-embodiment (single→dual arm, arm→mobile)** | `[P]` | CrossFormer/HPT works; but "Is Diversity All You Need" shows **multi-embodiment pretraining is optional** — often single-embodiment pretrain + fine-tune wins. |
| **Cross-embodiment (human→robot)** | `[P]` | PI 2512.22414: emerges at scale, 2× on generalisation settings, but scale threshold is high and *egg sort* still fails without human video even after full pretrain. |
| **Initial-pose sensitivity** | `[N]` | Lin 2025: pose randomisation is *required*; policies overfit without it. Multiple OOD studies confirm sensitivity. |
| **Background color / texture change** | `[N]` | REALM 2512.19562 lists this as a failure mode; Zhao 2024 video-representation paper identifies distribution shift as core issue. RoboFail finds >20pt drops from texture swap. |
| **Camera pose shift** | `[N]` | Saxena 2025: camera pose is the #1 diversity axis *because* policies are extremely sensitive to it. PolaRiS treats it as a major OOD axis. |
| **Lighting changes** | `[P]` | Mitigated by domain randomisation but not solved; REALM benchmark shows per-factor drops of 10–30 pts. |
| **Distractor objects** | `[N]` | RoboFail, Unpacking Failure Modes (2410.04640): VLAs confused by added objects. |
| **Physical property shift (mass, friction)** | `[N]` | Sim-to-real studies repeatedly show failure; RL-tuned π*₀.₆ helps by closing-the-loop. |
| **Long-horizon (10–15 min task)** | `[P]` | π₀.₅, π*₀.₆ both demonstrate but with significant caveats (interventions, RL, heterogeneous co-training). |
| **Language OOD (novel compositions)** | `[P]` | RT-2 claims web-knowledge emergence; Wei-style benchmarks show *on language* only. Ground-robot compositional generalisation still brittle. |
| **Spatial OOD (unseen 3D configurations)** | `[P]` | 3D-enhanced policies help; pure 2D VLAs degrade significantly. |
| **Force / contact-rich manipulation** | `[N]` | Reliably identified as a failure axis across RT, π, Octo evaluations. |
| **Data-efficient single-task policy** | `[N]` under naive scale | Lin 2025 shows diminishing returns after ~50 demos per env-obj pair — additional demos add nothing. Diversity matters, not volume. |
| **Transfer without action-space alignment** | `[S]` | CrossFormer, HPT, Octo all work without manual alignment. |
| **Zero-shot to new robot morphology class** | `[P]` | CrossFormer shows limited; most methods require at least a few fine-tune trajectories on the target. |

**Bottom line for the "does NOT scale" column:** initial pose, camera pose, lighting/texture/distractor robustness, physical property shifts, force-contact tasks, demo-volume beyond diversity threshold. Everything that requires *active* or *causal* understanding of the scene stalls at scale.

---

## D. Physical Intelligence emergence paper deep dive (arXiv 2512.22414)

### D.1 The exact claim

> "Human-to-robot transfer *emerges* once the VLA is pre-trained on sufficient scenes, tasks, and embodiments. … Diverse pretraining produces embodiment-agnostic representations for human and robot data."

The paper positions itself as an embodied analogue of Wei et al.'s emergence-of-LLMs claim.

### D.2 What they actually measure

Builds on **π₀.₅** as the base VLA. Human-data source: ≈14 hours of **egocentric video** from wearable cameras; action representation = **3D hand positions**. Co-training recipe is deliberately "simple": treat human videos as just another embodiment in the data mixture, no special losses.

**Four generalisation scenarios evaluated:**
1. Scene generalisation (tidying unseen apartments)
2. Object generalisation (bussing novel kitchen items)
3. Task generalisation (sorting eggs *by colour* — a concept not in any robot data)
4. Mobile manipulation (spice + dresser tidying)

**Reported per-task lifts (no-human → +human):**
- Spice: 32% → 71% (+39 pts)
- Dresser: 25% → 50% (+25 pts)
- Bussing: 53% → 63% (+10 pts)
- Sort-eggs: 57% → 78% (+21 pts)

### D.3 The "emergence" structure

**Monotone improvement of lift with pretrain scale** (from the "0–25% / 50% / 75% / 100% / 100%+Xemb" sweeps):
- 0–25% pretrain diversity → no meaningful transfer
- 50–75% → marginal gains
- ≥75% → significant transfer
- 100% + cross-embodiment data → maximum

The paper's strongest mechanistic claim is a **t-SNE plot**: without pre-training, human and robot features sit in disjoint clusters; with diverse pre-training, the clusters overlap, and *overlap correlates with task performance*.

### D.4 What the paper does not say (and where to push)

- **No explicit parameter count for the emergence threshold.** Emergence is defined relative to dataset-fraction sweeps, not absolute scale. This is Schaeffer-vulnerable: the "emergence" visualisation is partly driven by the zero-dominated lower end of the plot.
- **No failure analysis for egg sorting without human data.** The plateau at 57% is presented as a baseline, but there is no demonstration that this is *unreachable* by other architectural means.
- **No comparison to architectural alternatives.** They never test "same data, different architecture." The scale–architecture confound is total.
- **"Bussing" only gains 10 points.** This is the one task where *both* baselines are high; the emergence story is driven by the tasks with low baselines. A linear / continuous remetric would significantly flatten the effect.
- **3D-hand-position action representation is an architectural choice.** They glibly describe their recipe as "simple", but the hand-pose representation *is* an inductive bias; it decides what counts as "the same action" across embodiments.

### D.5 Bear case for architecture-based methods (as PI would frame it)

1. Architecture is a *bottleneck* on data efficiency — but the bound is flat, data scale can clear it anyway.
2. Robots will soon have internet-scale data (GEN-0 claims 270k → 500k hrs); by 2027 any inductive-bias advantage will be dominated by data.
3. Most of PI's "surprising" lifts come from *scale × heterogeneous co-training*, which is available to anyone with a dataset mixture — therefore architecture is not on the critical path.

### D.6 Where PI's claim is weakest (attack surfaces)

1. **Confound: scale × representation × co-training are never disentangled.** The "emergence" could be entirely the representation doing work that architecture is usually credited with.
2. **Tokenizer dependence (Pearce et al. 2024).** Scaling-law coefficients in world modelling *depend on* the tokenizer — so "same data, better representation" can change the scaling curve itself. This is *exactly* an architectural lever.
3. **Only 4 tasks, all from π₀.₅'s favoured distribution.** No adversarial scenarios — e.g. force-control, precise insertion, non-kitchen domains.
4. **The "simple co-training" is not metric-controlled.** Schaeffer's critique applies: re-measure with success-probability rather than discrete thresholds and the emergence looks smoother (i.e., the phase-transition story weakens).
5. **3-D hand actions are *not* embodiment-agnostic.** They are already a kinematic abstraction. If representation matters that much, architecture (which picks representations) is back in play.
6. **Single-embodiment baseline missing.** Shi et al. (2507.06219) already showed single-embodiment pretraining can match multi-embodiment. PI does not ablate against this.
7. **Cost asymmetry.** PI's result required π₀.₅-scale pretraining; an architectural method that gets similar lifts at 10× less data is *more* useful, regardless of whether PI's approach *eventually* works.

---

## E. Scaling laws for robot learning — state of the art

**Best functional forms found so far.**

- **Lin et al. 2025 (imitation learning, single task).** Optimality-gap vs. diversity follows `G(X) = β · X^α` with:
  - Pour-Water: α = −0.36 (objects), −0.28 (environments), −0.32 (env-obj pairs)
  - Mouse-Arrangement: α = −0.33, −0.27, −0.30
  - r > 0.96 across sweeps
  - Saturation around 50 demos / env-obj pair
- **Pearce et al. 2025 (world modelling + IL, tokenized agents).** Kaplan-style joint fit `L(N, D) = E + (A/N^α) + (B/D^β)` holds, but α and β *depend on tokenizer compression rate*. No clean universal exponent.
- **Sartor & Thompson 2024 (327-paper meta).** Qualitative claim: "faster than language"; no public exponents.
- **Physical Intelligence / Generalist AI blogs (2025–26).** Claim proprietary scaling laws; numbers not published.
- **Shi et al. 2025 ("Diversity All You Need").** *Task diversity* follows predictable power-law; *embodiment diversity* does not meaningfully improve on single-embodiment pretraining in their sweeps; *expert diversity* hurts due to velocity multimodality.

**Caveats that matter for any ICML 2027 claim:**

- Exponents are tiny (|α| ≈ 0.3) — *much shallower than LLM loss scaling* (|α| ≈ 0.05–0.1 but on loss, not success). Translating "doubling demonstrations halves error" is too optimistic.
- Robot "loss" is usually evaluated as *success rate*, a thresholded metric — so a Schaeffer-style critique applies: success curves could look emergent while the underlying action-distribution likelihood is scaling smoothly.
- Demonstration count is *not* the right variable; environment and object diversity are. Any compute-optimal formula must be in (N_env, N_obj, M_demos/pair), not total demos.
- Model-size scaling in robot policies is **negative or flat** past a certain point (MiniVLA 1B > OpenVLA 7B; VLA-0-Smol 500M ≈ 3B models on LIBERO). Robots are **not** in a regime where "scale up the model" is the right lever.
- Tokenizer / action-representation is a hidden variable: Pearce shows it dominates α.

---

## F. Where naive scaling fails — specific empirical failures

Each item is a place an architectural intervention can legitimately claim to help, *provided* we can show architecture closes the gap faster than scale.

1. **Initial-pose sensitivity without randomisation (Lin 2025 appendix).** Policies overfit to initial gripper pose; doubling demos does not fix this — diversity does. An inductive bias that is *pose-equivariant* (e.g., SE(3)-equivariant networks, object-centric representations) would predict less sensitivity a priori.
2. **Background colour / texture perturbations (REALM 2512.19562, RoboFail 2412.02818).** Success drops >20 pts under texture changes; scale does not robustly close this.
3. **Camera-pose shifts (Saxena 2025).** Identified as the *largest* failure axis; retrieval on DROID improves by up to 70% suggesting the *existing* data is under-exploited — architecture that is viewpoint-invariant (or actively re-computes view) wins here.
4. **Distractor objects (RoboFail, Unpacking Failure Modes).** VLAs confuse distractors with task objects.
5. **Physical contact / force tasks.** π*₀.₆ needs RL fine-tuning; pure IL scaling does not solve insertion, bolt-threading, precise peg-in-hole.
6. **Compositional novel combinations (Belkhale 2024).** Factor interactions break policies; collection strategy helps but is not architectural.
7. **Velocity-multimodality from multiple experts (Shi 2025).** Expert diversity *hurts*. An architectural solution (mixture policies with mode-index, energy-based policies) could recover the loss and beat naive averaging.
8. **Model-size plateau (MiniVLA 1B > OpenVLA 7B).** Scaling *model* is currently net-negative at fixed data. Something about the training objective is under-using parameters.
9. **Demonstration plateau past 50 demos/pair (Lin 2025).** Additional *same-env* demos add nothing. An architecture that *extracts more causal structure* per demo (e.g., counterfactual augmentation, causal masking) could break the plateau.
10. **Single-embodiment transferring as well as multi-embodiment (Shi 2025).** This breaks PI's embodiment-diversity thesis: if single-embodiment pretraining can match or beat multi-embodiment, the gains are not coming from "exposure to many bodies" — they are coming from *better representations*.
11. **Frozen PVR ceiling (VC-1, R3M, PLEX analysis).** Frozen pretrained vision models hit a hard ceiling on control benchmarks; tunable or task-aware visual modules do better.
12. **Only 39% of downstream tasks linear in loss (Scaling Laws Unreliable 2507.00885).** You can hit pretraining loss frontier and still have erratic downstream behaviour.
13. **Tokenizer dependence of scaling coefficients (Pearce 2025).** Representation choice is *inside* the scaling-law constant.
14. **Human-to-robot transfer fails for sort-eggs without human data (PI 2512.22414).** Even at full pretrain scale, concept transfer has holes. Scale did not emerge its way out of that one without a targeted data addition.

---

## G. Stated open problems (from the literature, ordered by how much they help our cluster E rebuttal)

From the papers themselves:

- **(Lin 2025)** "We studied two tasks; scaling laws for long-horizon and contact-rich manipulation remain open."
- **(Lin 2025)** "This paper is about *data* scaling; RL scaling laws in robotics are unknown."
- **(Pearce 2025)** "Optimal N/D ratio is tokenizer-dependent — finding tokenizer-agnostic scaling laws is open."
- **(PI 2512.22414)** Implicitly: emergence threshold and rate are not characterised; why egg-sort needs human data and bussing does not is not explained.
- **(Shi 2025)** "Understanding *which* axes of diversity generalise is open; embodiment diversity seems less important than task diversity."
- **(Saxena 2025)** "Retrieval strategies vs. training strategies for large datasets — no theoretical understanding of why retrieval beats training."
- **(Schaeffer 2023)** "We do not claim *no* emergence exists; open question: under what conditions are abrupt capability gains not metric artifacts?"
- **(Scaling Laws Unreliable 2025)** "How to *predict* non-linear downstream behaviour from pretraining loss is unresolved."
- **(Sartor 2024)** "Robotics scaling laws lack the rigorous compute-optimal experiments that exist in LLMs."
- **(Foster 2024 BC theory)** "Horizon-independent bounds hold under log-loss and bounded cumulative payoff; open: extending to continuous actions and partial observability."
- **(Michaud 2023 Quantization)** "Automatic discovery of quanta is only heuristic; rigorous procedure is open."
- **(Bahri 2024)** "Which of the four regimes a model is in cannot be predicted a priori."

---

## H. What would qualify as a "principled answer to emergence"?

A reviewer willing to side against the PI thesis would, in my best reading of the literature, accept *any one* of the following as convincing evidence that architecture matters *at scale*:

### H.1 The minimal acceptable result

*"Under identical data, compute, and training objective, architecture A reaches performance P₁ at scale S, while architecture B reaches P₁ only at scale 10×S — or does not reach it at all within the budget."*

In other words: a controlled experiment where everything but architecture is matched, across at least **two scale points**, on a task where scale has been shown to help. This is the standard the community already uses for scaling laws (Hoffmann, Kaplan), just applied to architecture.

### H.2 Stronger forms that would be noticed at ICML

1. **Different scaling-law coefficients (α) for different architectures.** If the exponent of the power law itself moves — even by 0.05 — this is decisive. Pearce et al. 2025 already shows the tokenizer changes the coefficient; extending that to "our architecture changes the coefficient" would be a landmark.
2. **Emergence-threshold reduction.** A task that emerges at scale S under a baseline architecture but emerges at S/k under the proposed one. k > 3 is publishable; k > 10 is headline.
3. **Emergence that *never* happens without the architectural prior.** A generalisation axis where *no amount* of scaled multi-embodiment pretraining closes the gap, but the architecture does. Candidates: force/contact, compositional physical interactions (Belkhale 2024), initial-pose invariance under new objects (Lin 2025).
4. **Causal / representation argument.** Show that the architecture learns a representation that provably (by a linear-identifiability or mutual-information measurement) captures an axis PI's models do not — and show this translates to OOD success lifts. This ties into Cluster A (identifiable CRL) and Cluster D (multi-view identifiability).
5. **Inverse scaling under baseline + flat/positive under new architecture.** If one can construct a natural task where naive scaling *hurts* (inverse scaling, non-trivial but documented), and show architecture cures it.
6. **Tokenizer-free demonstration.** Re-derive Pearce et al. scaling law jointly over (architecture × tokenizer) and show architectural choice is not absorbed by tokenizer rechoice.
7. **A-B sweep replicating PI's exact emergence experiment** (arXiv 2512.22414) with a different architecture under identical data, and showing either (a) more efficient emergence, (b) smoother continuous scaling (undercutting the "phase transition" framing), or (c) emergence on a task where PI plateaus (e.g., sort-eggs without human data).
8. **Demonstration of what *inside* emergence is happening.** Following Clauw 2024 (information-theoretic progress measures), show the emergence is (i) a circuit-level phase transition in PI, (ii) does not require that phase transition under the new architecture. This is a mechanistic explanation, which Schaeffer explicitly said is what the community is missing.

### H.3 Principles a winning paper should obey

- **Match data.** The *exact* PI dataset or a controlled superset. If this is infeasible, use a public surrogate (OXE + DROID + human video corpus) with full transparency.
- **Use continuous metrics.** Action-likelihood or calibrated success probability, not only thresholded task success. This immunises against Schaeffer's critique.
- **Measure at ≥ 2 scale points.** A single-point comparison is not a scaling claim.
- **Report negative / inverse results honestly.** Most architectures *will* fail to clear this bar; that is fine, but it must be visible.
- **Characterise when emergence does not happen under naive scale.** A catalogue of "scale-resistant" axes (from §F) grounds the method's necessity.
- **Offer a mechanism.** Even a partial theory (causal identifiability, equivariance, energy-based consistency, active view selection) is worth a dozen empirical wins because it tells the reviewer *why* architecture mattered.

---

## Bottom line for the project

**PI's emergence paper is not as sealed as it looks.** The actual empirical structure is: four kitchen-adjacent tasks, scale-fraction sweeps, a t-SNE picture, and 2× lifts on sub-populations. No architectural ablation. No continuous metrics. No independence of scale / representation / co-training. No stress test on force-control or compositional physical interaction. The claim is plausible but **confounded** and **narrow**.

**The state of robot-scale fitting is early.** The only clean exponents are α ≈ 0.27–0.36 for environment/object diversity (Lin 2025), and Pearce 2025 showed even those depend on the tokenizer. Model-size scaling is currently *flat or inverse* (MiniVLA). "Scaling laws for robotics" as a public science is maybe 18 months old.

**Where architecture has room.** Pose / camera / texture OOD, contact/force, compositional physical interactions, demonstration plateau, model-size plateau, single-embodiment equivalence, tokenizer dependence of α, and the mechanistic explanation of why emergence happens when it does. Any one of these, attacked cleanly in an A/B-at-two-scale-points design with a continuous metric and a mechanistic story, would clear the ICML 2027 bar for answering PI.

**Biggest surprise.** *Multi-embodiment pre-training appears to be optional.* Shi et al. (arXiv 2507.06219, "Is Diversity All You Need") find that **single-embodiment** pretraining transfers to new embodiments *at least as well* as multi-embodiment pretraining, and that **expert diversity actively hurts** (their debias method recoups +15%, equivalent to 2.5× more data). This directly undercuts PI's "scale across embodiments → emergent shared representation" framing: if single-embodiment data is enough to get the transfer, the mechanism is not cross-embodiment exposure, it is *something about representation quality*, which is architecture's job. Runner-up: MiniVLA 1B beats OpenVLA 7B on LIBERO at 7× fewer parameters — *scaling the model is currently net negative* in published VLA regimes, which means PI's "more scale" story is only half a story.
