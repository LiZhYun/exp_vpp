# Cluster B — Robot Learning from Human/Egocentric Video: Exhaustive Literature Map

**Scope**: All major lines of work on using human/ego video for robot policy learning, as of April 2026.
**Compiled**: 2026-04-11
**Purpose**: ICML 2027 positioning after ICML 2026 rejection on cross-embodiment disentanglement. Identify the crowded subspaces, the open seams, and the state of the "emergence vs. architecture" debate.

---

## Table of Contents

- [A. Master paper list (72 papers, by line)](#a-master-paper-list-72-papers-by-line)
- [B. The 15 must-read papers (with longer summaries)](#b-the-15-must-read-papers)
- [C. Empirical landscape — what has and has not been shown to work](#c-empirical-landscape)
- [D. Crowded vs. uncrowded subspaces](#d-crowded-vs-uncrowded-subspaces)
- [E. Stated open problems (quoted)](#e-stated-open-problems)
- [F. Recurring architectural patterns](#f-recurring-architectural-patterns)
- [G. Datasets analysis](#g-datasets-analysis)
- [H. The PI-emergence-vs-architecture debate](#h-the-pi-emergence-vs-architecture-debate)

---

## A. Master paper list (72 papers, by line)

Legend for **Relevance** column (to "fundamental novel work on ego-video → robot policy"):
- **5** = central / must-read / directly shapes the space
- **4** = strong technical contribution in the space, regularly cited
- **3** = meaningful contribution but narrower or older
- **2** = adjacent or platform work
- **1** = tangential

### Line 1 — Visual pretraining for robotics ("encoder pretraining")

| Paper | Authors | Year | Venue | arXiv | Thesis (1 line) | Architecture | Data | Headline result | What's left open | Rel |
|---|---|---|---|---|---|---|---|---|---|---|
| **R3M** | Nair, Rajeswaran, Kumar, Finn, Gupta | 2022 | CoRL 2022 | 2203.12601 | Pretrain a universal visual encoder on Ego4D with time-contrastive + video-language alignment + L1 sparsity | ResNet-50 / ViT, frozen for downstream BC | Ego4D (~3670h) | +20% absolute over scratch, +10% over CLIP/MoCo on 12 sim tasks; real Franka with 20 demos | No action signal, no cross-embodiment grounding, frozen encoder ceiling | 5 |
| **MVP** | Xiao, Radosavovic, Darrell, Malik | 2022 | CoRL 2022 | 2203.06173 | MAE on in-the-wild + egocentric images gives strong motor-control features | ViT, MAE, frozen for RL | Internet/YouTube + Ego | Up to 80% absolute gain over supervised encoders, near-oracle on some manip tasks | MAE reconstruction is not manipulation-centric | 5 |
| **Voltron** | Karamcheti, Nair, Chen, Kollar, Finn, Sadigh, Liang | 2023 | RSS 2023 | 2302.12766 | Language-driven masked reconstruction from human videos produces strong policy-ready features | MAE + language captioning | Sth-Sth, Ego4D | Gains across 5-task evaluation suite (ARC-suite) | Single-frame, no temporal prediction, no action | 4 |
| **VC-1** | Majumdar, Yadav, Arnaud, Ma, Chen, et al. | 2023 | NeurIPS 2023 | 2303.18240 | Biggest empirical study of PVRs: MAE on 4000+h ego video → universal visual cortex | ViT MAE (86M–307M) | 4000h egocentric from 7 sources + ImageNet | Beats prior PVRs on CortexBench (17 tasks) but scale alone doesn't universally dominate | Scale ≠ universality; task-specific adaptation needed | 5 |
| **VPT** | Baker, Akkaya, Zhokhov, et al. (OpenAI) | 2022 | NeurIPS 2022 | 2206.11795 | Learn to act from unlabeled Minecraft videos via semi-supervised IDM pseudo-labels | Transformer BC on IDM-labeled video | 70k labeled + 70M unlabeled YouTube Minecraft | Reached diamond pickaxe, first ML agent to do so | Domain-specific to Minecraft, IDM needs some labels | 5 |
| **MPI** | Zeng, Zhang, Jiang, Yan, Yu, Li, et al. | 2024 | RSS 2024 | 2406.00439 | Manipulation Pretraining Interface: predict interaction state + detect interaction object | Multimodal transformer encoder + decoder | Ego4D subsets | +64% real-world, +10% Franka Kitchen, +23% RefExp grounding | Still 2D, no 3D or action | 4 |
| **MCR** | Jiang, Hou, Xiao, et al. ("Robots Pre-train Robots") | 2025 | ICLR 2025 | 2410.22325 | Pretrain visual encoder on DROID robot data using dynamics/action priors | ResNet w/ action prediction + time contrastive | DROID robot dataset | +14.8% over strongest PVR baseline, +76.9% absolute real-world gain | Robot data ≠ human video; domain-specific | 4 |
| **EgoVLP** | Lin, Grauman, et al. | 2022 | NeurIPS 2022 | 2206.01670 | First ego-video–language pretraining with EgoClip | Dual encoder contrastive | EgoClip from Ego4D | New SOTA on EPIC-Kitchens-MIR | No control signal | 3 |
| **EgoDTM** | Xu, Qiu, Wang, et al. | 2025 | CVPR 2025 workshop | 2503.15470 | Depth-aware ego video-language pretraining with pseudo-depth maps | Dual encoder + 3D-aware decoder | Ego4D enriched | SOTA on several ego benchmarks, 3D-aware visual understanding | Doesn't ground actions, downstream robot TBD | 3 |

### Line 2 — Latent action pretraining from video ("VLA-from-action-free-video")

| Paper | Authors | Year | Venue | arXiv | Thesis | Architecture | Data | Headline result | Left open | Rel |
|---|---|---|---|---|---|---|---|---|---|---|
| **LAPO** | Schmidt, Jiang | 2023/24 | ICLR 2024 spotlight | 2312.10812 | Recover latent actions purely from videos via IDM + FDM consistency, then decode to true actions | VQ latent IDM + FDM | Procgen, video games | First to recover latent-action structure from pixel-only | Highly procedural domain, not robotic | 5 |
| **Genie** | Bruce, Dennis, Edwards, Parker-Holder, Shi, Zhao, Robine, Cong, et al. | 2024 | ICML 2024 | 2402.15391 | 11B foundation world model with a VQ-VAE latent action model, trained on unlabeled internet video | Spatiotemporal tokenizer + dynamics + latent action | 200k+ hours of 2D platformer videos | First generative interactive environment w/o action labels | Cartoon/platformer domain, small codebook | 5 |
| **LAPA** | Ye, Jang, Jeon, Joo, Jung, et al. | 2024 | ICLR 2025 (Best Paper CoRL LangRob 2024) | 2410.11758 | VQ-VAE latent action pretrain on videos, then decode latent→robot actions with small labeled data | VQ latent action + LVA predictor + decoder | Open-X + Ego4D + Sth-Sth | 30× pretraining efficiency; outperforms SOTA VLA with GT actions | Shortcut learning (appearance not motion) | 5 |
| **AdaWorld** | Gao, Zhou, Du, Zhang, Gan | 2025 | ICML 2025 | 2503.18938 | Learn adaptable world models with latent actions, transfer via 1 demo of an action | Latent action autoencoder + autoregressive WM | Cross-domain videos | Adapts to new environments from a single action example | Visual planning only, not full policy | 4 |
| **LAWM** | Tharwat, et al. | 2025 | arXiv | 2509.18428 | Add world modeling objective to LAPA-style training | VLA + video prediction pretraining | Robot + human videos | Outperforms supervised pretraining on LIBERO and real setup | Same shortcut learning risk as LAPA | 4 |
| **CoLA-World** | Wang, Zhang, Zhan, Zhao, Wang, Bian | 2025 | arXiv | 2510.26433 | Co-evolve latent action model with pre-trained video generator (OpenSora) via warm-up to avoid collapse | VQ + OpenSora DiT backbone | Open-Sora data + robot data | Adapts video generators into controllable world models | Representational collapse challenge, cost | 4 |
| **CLAP** | Zhang, Wang, et al. | 2026 | arXiv | 2601.04061 | Contrastively align video latent space with proprio latent space from robot trajectories | Dual encoder + VQ codebook | Human videos + robot traj | First to use contrastive video↔proprio alignment for LAMs | Still needs some robot traj | 4 |
| **ConLA** | Dai, et al. | 2026 | arXiv | 2602.00557 | Contrastive disentanglement of motion dynamics from visual appearance, uses action category priors | Contrastive LAM | Ego4D / in-the-wild human | First to beat robot-trajectory pretraining using only human video | Category priors are a fragile crutch | 5 |
| **JALA** | BeingBeyond team | 2026 | CVPR 2026 | 2602.21736 | Jointly aligned latent actions — transition-aware behavior-centric latent space | Predictive action embedding + alignment to real actions | UniHand-Mix (7.5M videos, 2000h) | Scales to heterogeneous lab + wild | How to scale training stability | 4 |
| **Motus** | THU-ML | 2025 | arXiv | 2512.13030 | Unified latent action world model integrating understanding / generation / action experts | Mixture-of-Transformer + UniDiffuser scheduler | Multiple robot + video | +15% sim over X-VLA, +45% over π0.5, +11–48% real-world | Very large and complex to train | 4 |
| **LAC-WM** | (DeepMind-affiliated) | 2025 | OpenReview vEZgPr1deb | — | Shared latent action space across embodiments in a foundation world model | Latent action conditioned WM | Cross-embodiment data | Up to 46.7% improvement over explicit-action WM; scales with embodiment count | No public code | 4 |
| **DreamDojo** | NVIDIA + UCB/Stanford | 2026 | arXiv | 2602.06949 | 44,711h human video → 32-d continuous latent action via spatiotemporal Transformer VAE | ST-Transformer VAE + distilled real-time WM | DreamDojo-HV 44.7kh, 6015 tasks, 9869 scenes | 10.81 FPS real-time; 60s stable rollouts; enables model-based planning | Continuous 32-d latent, no grammar, no identifiability | 5 |
| **"What Do LAMs Actually Learn?"** | Nikulin, et al. (Microsoft) | 2025 | NeurIPS 2025 | 2506.15691 | Analytical study of LAMs; shows they often capture noise, not action-relevant change | Linear LAM proxy | — | Proves LAM ≈ PCA in limit; gives data-augmentation / cleaning prescriptions | First formal critique of LAMs — supports ConLA | 5 |
| **Learning Latent Action World Models In The Wild** | — | 2026 | arXiv | 2601.05230 | — | — | — | — | — | 3 |

### Line 3 — World models from video

| Paper | Authors | Year | Venue | arXiv | Thesis | Architecture | Data | Headline | Left open | Rel |
|---|---|---|---|---|---|---|---|---|---|---|
| **DreamerV3** | Hafner, Pasukonis, Ba, Lillicrap | 2023/25 | Nature 2025 | 2301.04104 | General model-based RL with a latent WM works across 150+ tasks with single config | RSSM latent WM + actor-critic | Per-task online data | Quadruped walks in 1h real-world; Minecraft diamond | Does not use internet video pretraining | 4 |
| **UniPi** | Du, Yang, Florence, Xia, Wahid, Ichter, et al. | 2023 | NeurIPS 2023 spotlight | 2302.00111 | Cast decision-making as text-conditioned video generation, extract actions via IDM | Video diffusion + IDM | Internet + benchmark | Generalizes combinatorially via text prompts | Sim-to-real open, IDM bottleneck | 4 |
| **GR-1** | Wu, Yan, Jiang, Xiao, Kong, Song (ByteDance) | 2023 | ICLR 2024 | 2312.13139 | GPT-style transformer pretrained on large-scale video, predicts future images + actions | Transformer trunk, dual head | Ego4D-like video + CALVIN | 53→85% zero-shot scene transfer on CALVIN | Single-camera, no 3D | 4 |
| **GR-2** | Cheang, et al. (ByteDance) | 2024 | arXiv | 2410.06158 | Scale GR-1 to 38M clips + 50B tokens; fine-tune for video generation + action | Generative VLA | 38M internet video clips | 97.7% average across 100+ tasks; strong generalization | Proprietary | 4 |
| **GR-3** | ByteDance Seed | 2025 | TR | 2507.15493 | Generalist VLA, co-trains web VL + human VR traj + robot data, bi-manual + deformable | VLA + co-training recipe | VR-collected human + robot | Strong on long-horizon table bussing, 80%+ with only 10 human demos per object | Proprietary | 4 |
| **GR00T N1** | NVIDIA Learning & Perception Lab | 2025 | arXiv | 2503.14734 | Dual-system humanoid foundation: System 2 VLM + System 1 action, co-trained with ego human video + sim + real | Dual-system | Ego video + 780k synth + real | +40% vs real-only via synth-augmented training | Humanoid-specific | 5 |
| **VPP** | Hu, et al. (user's project) | 2024 | ICML 2025 Spotlight | 2412.14803 | Fine-tune video diffusion models on robot + human data, then aggregate predictive visual reps for actions | VDM + action head via cross-attention | CALVIN, MetaWorld, real Panda + XHand | +18.6% on CALVIN ABC-D, +31.6% real dexterous | Requires a good VDM, inference cost | 5 |
| **VidMan** | Wen, Zhao, et al. | 2024 | NeurIPS 2024 | 2411.09153 | Two-stage: video diffusion WM then self-attention adapter to inverse dynamics | VDM + layer-wise adapter | Open-X-Embodiment | +11.7% vs GR-1 on CALVIN | Single camera, pixel-level | 4 |
| **V-JEPA 2** | Assran, Bardes, et al. (Meta) | 2025 | arXiv | 2506.09985 | 1M+ hours video JEPA pretraining + V-JEPA-2-AC action-conditioned post-training with <62h Droid | ViT-JEPA + action-conditioning | Internet video + DROID | 77.3 SSv2, 39.7 EK-100; zero-shot Franka pick/place in 2 labs | Only zero-shot planning, not full policy | 5 |
| **DINO-WM** | Zhou, Du, et al. | 2024 | ICML 2025 | 2411.04983 | World model on DINOv2 patch features; plan via MPC on learned dynamics | ViT WM on DINOv2 patches | Per-task offline BC data | Zero-shot planning on 6 environments, beats SOTA without reward / inverse model | Still task-specific data, no language | 5 |
| **DexWM** | Guha, et al. (FAIR/NYU) | 2025 | arXiv | 2512.13644 | Dexterous hand-object WM with hand consistency loss on finger-keypoint actions | Latent WM + hand consistency aux | 900h human + non-dex robot | Beats Diffusion Policy by +50% on Franka+Allegro (grasp/place/reach) | Still needs non-trivial hand tracking | 5 |
| **Genie 2** | DeepMind | 2024 | Blog / TR | — | Large-scale foundation world model; generates interactive 3D worlds up to 1 min from 1 image + keyboard/mouse | Large-scale WM | Web video + game data | Emergent physics + agent modeling | No paper, no robot deployment shown | 4 |
| **Training Agents Inside Scalable World Models** | Hafner, et al. | 2025 | arXiv | 2509.24527 | Train agents inside a scalable WM | Scalable WM + in-WM RL | — | — | — | 3 |
| **WHAM (World and Human Action Models)** | Microsoft (Bethesda Game Studios) | 2025 | Nature 2025 | — | 1.6B generative WM for game ideation | Generative WM | Game data | Generates consistent gameplay + user edits | Gaming, not robotics | 2 |

### Line 4 — Direct from-video / affordance / tracking methods

| Paper | Authors | Year | Venue | arXiv | Thesis | Architecture | Data | Headline | Left open | Rel |
|---|---|---|---|---|---|---|---|---|---|---|
| **VRB** | Bahl, Mendonca, Chen, Jain, Pathak | 2023 | CVPR 2023 | 2304.08488 | Extract contact region + post-contact wrist trajectory from in-the-wild human video; use as affordance for 4 RL/BC paradigms | Hand-object interaction detector + affordance model | Ego4D + EPIC-Kitchens | 4 envs, 10 tasks, 2 platforms in the wild | Affordances are a snapshot, not temporal | 5 |
| **MimicPlay** | Wang, Fan, et al. (NVIDIA + Stanford) | 2023 | CoRL 2023 Oral | 2302.12422 | Hierarchical: high-level plan from human play data predicts 3D hand trajectories; low-level BC on few teleop demos | Goal-conditioned latent plan + low-level policy | Human play video + small robot teleop | Outperforms prior by +50% on 14 long-horizon tasks | Requires some teleop | 4 |
| **VideoDex** | Shaw, Bahl, Sivakumar, Kannan, Pathak (CMU) | 2023 | CoRL 2023 | 2212.04498 | Clip internet videos of humans, retarget to robot embodiment, use as pseudo-experience for dex manipulation | Retargeting + imitation on robot arm + dex hand | Internet video | Strong across many dex manipulation tasks | Retargeting fragility | 4 |
| **DexMV** | Qin, Wu, Van Wyk, et al. | 2022 | ECCV 2022 | 2108.05877 | Platform + pipeline: extract 3D hand/obj poses from video, translate to robot, imitate | Multi-finger hand sim + 3D pose tracker | Human hand videos | Solves tasks RL alone cannot | Sim-only, translation is lossy | 3 |
| **Vid2Robot** | Jain, Attarian, et al. (Google) | 2024 | RSS 2024 | 2403.12943 | End-to-end video-conditioned policy learning via cross-attention between demo video and robot state | Cross-attention transformer policy | Paired human video + robot traj | +23% over prior video-conditioned policies; composes motions | Still uses paired robot data | 4 |
| **Gen2Act** | Bharadhwaj, Dwibedi, et al. (DeepMind + CMU + Stanford) | 2024 | arXiv (NeurIPS 2024 ws) | 2409.16283 | Zero-shot human video generation (VideoPoet) then run a single BC policy conditioned on that generated video | Video gen + BC + point-track aux | Robot data + pretrained VideoPoet | +30% absolute on new objects/motions | Open-loop, depends on video gen fidelity | 4 |
| **Track2Act** | Bharadhwaj, Mottaghi, Gupta, Tulsiani | 2024 | ECCV 2024 | 2405.01527 | Predict how points should move in the image for a goal; residual policy converts to actions | Track prediction + residual policy | Internet videos (human + robot) | 30 tasks, unseen kitchens/offices | Still 2D track | 4 |
| **ATM** | Wen, Lin, et al. | 2024 | RSS 2024 | 2401.00025 | Any-point trajectory model: pretrain on action-free video, then few-shot action-labeled BC guided by tracks | Language-conditioned track predictor | Action-free video + few-shot demos | +80% relative over prior (63% vs 37%) on 130+ tasks | Points not 3D, task-conditioned only | 5 |
| **Traj2Action** | Zhou, Cao, Ma, Fang, Qi | 2025 | arXiv | 2510.00491 | Co-denoising framework using 3D end-effector trajectory as intermediate | Flow matching / co-denoising | Human + robot | +27% short-horizon, +22.25% long-horizon; scales with human data | Trajectory only, not full dynamics | 4 |
| **VidBot** | Chen, et al. (ETH) | 2025 | CVPR 2025 | 2503.07135 | 3D affordance from 2D monocular video via depth model + SfM; coarse-to-fine diffusion for trajectory | Depth + SfM + diffusion policy | In-the-wild 2D human video | Beats counterparts on 13 tasks zero-shot | Estimated depth limits real-world scaling | 4 |
| **Robo-ABC** | Ju, Hu, et al. | 2024 | ECCV 2024 | 2401.07487 | Retrieve similar objects from affordance memory; diffusion-based semantic correspondence transfers contact points | Memory + diffusion correspondence | Human video → affordance memory | +31.6% retrieval accuracy; 85.7% real-world cross-category grasp | Retrieval brittle to distribution shift | 3 |
| **Aff-Grasp (ICCV 2025)** | Tsagkas, Song, Mon-Williams, Vijayakumar, Shao, Sevilla-Lara | 2025 | ICCV 2025 | 2408.10123 | Label-free affordance from ego video + 3D geometry; enables tool grasp / handover | Ego video + VFMs + geometry | Ego video | +13.8% mIoU; 77.1% grasp success (179 trials) | Affordance still a snapshot | 3 |
| **UMI (Universal Manipulation Interface)** | Chi, Xu, Pan, Cousineau, Burchfiel, Feng, Tedrake, Song | 2024 | RSS 2024 | 2402.10329 | Handheld GoPro-mounted gripper lets non-robot users collect robot-ready data in the wild | Diffusion policy trained on handheld traces | In-the-wild UMI traces | Dynamic bimanual, precise, long-horizon tasks work hardware-agnostically | Handheld gripper ≠ hand | 4 |
| **EgoMimic** | Kareer, et al. | 2024 | arXiv | 2410.24221 | Full-stack: Project Aria glasses + low-kinematic-gap bimanual arm; co-train hand + robot | Project Aria + ALOHA-style + co-train | Aria ego video + small teleop | Significant gains on long-horizon bimanual; 1h hand data ≫ 1h robot data | Needs the hardware | 4 |
| **EgoZero** | Liu, Adeniji, et al. (NYU) | 2025 | arXiv | 2505.20290 | Smart glasses only; egocentric 3D points as unified state; 20 min/task, 0 robot data, 70% zero-shot on Franka | Aria MPS triangulation + closed-loop transformer | In-the-wild Aria video | 70% over 7 tasks, zero robot data | Gripper only, limited dexterity | 5 |
| **OKAMI** | Li, et al. (UT Austin RPL) | 2024 | CoRL 2024 | 2410.11792 | Single RGB-D human video → humanoid manipulation plan via object-aware retargeting | Open-world VFMs + retargeting + visuomotor policy | Single demo video | 79.2% average across 6 representative tasks without teleop | Needs RGB-D; retargeting fragility | 4 |
| **HumanPlus** | Fu, Zhao, Wu, Wetzstein, Finn | 2024 | CoRL 2024 | 2406.10454 | Humanoid shadowing transformer (RL in sim via 40h human motion) + humanoid imitation transformer for skills | HST + HIT, 33 DoF humanoid | AMASS + real humanoid data | Whole-body teleop through RGB; shadowing unlocks data collection | Needs a humanoid | 4 |
| **H2O / OmniH2O** | He, et al. (LeCAR) | 2024 | IROS 2024 / CoRL 2024 | 2403.04436 / 2406.08858 | Real-time whole-body teleop for H1 via sim-to-real RL on human motion | Whole-body control policy | Human mocap | Teleop boxing / walking; OmniH2O adds dexterous hands + VR | Still teleop, not autonomy | 3 |
| **HumanVLA** | Xu, et al. | 2024 | NeurIPS 2024 | 2406.19972 | VLA for physical humanoid object rearrangement via RL-distilled teacher | State-based teacher → VLA student | Human-in-the-Room dataset | Push/carry/pull under language + vision | Simulation only | 3 |
| **VRB + Vid2Robot + Gen2Act + Track2Act** lineage | Bharadhwaj et al. | 2023–2024 | Various | — | Passive video as input/signal for robot control | — | — | — | — | — |
| **UniSkill** | Kim, Kang, et al. | 2025 | CoRL 2025 | 2505.08787 | Inverse + Forward Skill Dynamics distills embodiment-agnostic skills from cross-embodiment video | Skill ISD + FSD | Cross-embodiment video | Robot policies imitate from human video prompts | No identifiability | 4 |
| **TraceGen** | Lee, Huang, et al. | 2025 | CVPR 2026 | 2511.21690 | World model in 3D "trace-space" — scene trajectories; 80% success with 5 target videos | 3D trace WM via TraceForge pipeline | 123k videos, 1.8M obs-trace-language | 50–600× faster inference than video WMs, 67.5% from 5 phone-captured demos | Trace-space may be lossy | 4 |

### Line 5 — Vision-Language-Action models

| Paper | Authors | Year | Venue | arXiv | Thesis | Architecture | Data | Headline | Left open | Rel |
|---|---|---|---|---|---|---|---|---|---|---|
| **RT-1** | Brohan, et al. (Google) | 2022 | RSS 2023 | 2212.06817 | First web-scale robotics transformer; tokenized actions; 130k trajectories across 700+ tasks | Transformer (35M params), FiLM-EfficientNet, TokenLearner | Everyday Robots 17 months | 97% seen tasks; +25/36/18% generalization to new tasks/distractors/backgrounds | Data collection doesn't scale cheaply | 5 |
| **RT-2** | Brohan, et al. (Google DeepMind) | 2023 | CoRL 2023 | 2307.15818 | Co-fine-tune PaLM-E / PaLI-X with robot actions as text tokens for emergent semantic control | 12B PaLM-E and 55B PaLI-X | Robot data + web VQA | 32 → 62% on unseen task variants | Closed-source, expensive | 5 |
| **Open X-Embodiment / RT-X** | OXE collaboration (21 labs, DeepMind) | 2023 | ICRA 2024 | 2310.08864 | Pool 60 datasets → 1M traj / 22 embodiments / 527 skills; RT-1-X and RT-2-X show positive cross-robot transfer | Joint training across embodiments | OXE dataset | RT-1-X: +50% small-data; RT-2-X: +3× emergent | Still only robot data | 5 |
| **Octo** | Octo team | 2024 | RSS 2024 | 2405.12213 | Open-source 800k-traj transformer diffusion policy, flexible obs + action spaces | Transformer diffusion policy | OXE 800k | Beats RT-1-X under language | No language VQA pretraining | 4 |
| **OpenVLA** | Kim, Pertsch, et al. (Stanford + TRI + Princeton) | 2024 | CoRL 2024 | 2406.09246 | 7B VLA on SigLIP+DinoV2 + Llama-2 trained on 970k OXE trajs; beats RT-2-X with 7× fewer params | SigLIP+DinoV2 encoder + Llama-2 backbone | OXE 970k | +16.5% over RT-2-X (55B) | Consumer-GPU fine-tunable but data-hungry | 5 |
| **π0** | Black, Kim, Levine, et al. (Physical Intelligence) | 2024 | arXiv | 2410.24164 | Flow-matching VLA on 7 platforms + 68 tasks; open-sourced Feb 2025 | VLM + flow-matching action head | 8 robots, dexterous tasks | Laundry, table bussing, grocery bagging, box assembly | Data-hungry | 5 |
| **π0-FAST** | Pertsch, Kim, et al. (PI) | 2025 | arXiv | 2501.09747 | Autoregressive π0 via DCT-based action tokenization; 5× faster training | DCT + BPE action tokens | Same as π0 | Solves same dex tasks 5× faster training | Still autoregressive | 4 |
| **π0.5** | Physical Intelligence | 2025 | arXiv | 2504.16054 | Heterogeneous co-training → open-world generalization to new homes; 10–15 min long horizon | VLA + co-training | Multi-robot, web, semantic | Cleans kitchens in unseen homes | Proprietary | 5 |
| **CogACT** | Microsoft Research | 2024 | arXiv | 2411.19650 | Componentized VLA: VLM as cognition + diffusion action transformer | VLM + DiT action head | OXE 0.4M | +35% sim / +55% real over OpenVLA | Closed model | 4 |
| **Dita** | Hou, et al. | 2025 | ICCV 2025 | 2503.19757 | DiT in-context denoiser of continuous action sequences | DiT + in-context cond | OXE | SOTA on sim + 10-shot real | — | 4 |
| **LAP** | Zha, et al. | 2026 | arXiv | 2602.10556 | Represent low-level actions as natural language; zero-shot cross-embodiment transfer | VLA w/ language-action format | Multi-embodiment | +50% avg zero-shot new robots, 2× prior SOTA | Language as action is a lossy projection | 4 |
| **X-VLA** | 2toinf authors | 2025 | ICLR 2026 | 2510.10274 | Soft-prompted flow-matching transformer for cross-embodiment scaling | Soft prompts + flow-matching | 6 sims + 3 real | SOTA with 0.9B params; quick adaptation | Still needs paired data per embodiment | 4 |
| **Helix** | Figure AI | 2025 | Blog / TR | — | Dual-system (S2: 7B VLM, S1: 80M 200Hz policy) VLA for full humanoid upper body; multi-robot coordination | S2 VLM + S1 visuomotor | Figure + ego video (Go-Big) | Picks 1000s of unseen objects; end-to-end nav from only ego human video in Go-Big | Closed model | 5 |
| **GR00T N1** | NVIDIA | 2025 | arXiv | 2503.14734 | (already above; humanoid VLA) | — | — | — | — | 5 |
| **ET-VLA** | — | 2025 | arXiv | 2511.01224 | Embodiment transfer learning via synthetic continued pretraining + Embodied Graph of Thought | SCP + EGoT | Multiple embodiments | +53.2% over OpenVLA on 6 real bimanual tasks | Complex pipeline | 3 |
| **BAKU** | Haldar, Peng, Pinto (NYU) | 2024 | NeurIPS 2024 | 2406.07539 | Efficient decoder-only transformer for multi-task policy w/ action chunking + multi-head | Transformer + action heads | 129 sim tasks (LIBERO/MW/DMC) + real | +18% vs RT-1 / MT-ACT | Not VLA; no language priors | 3 |
| **Diffusion Policy** | Chi, Feng, Du, Xu, Cousineau, Burchfiel, Tedrake, Song | 2023 | RSS 2023 | 2303.04137 | Conditional denoising diffusion as visuomotor policy; stable + multimodal | U-Net + cross-attention | 15 tasks in 4 benchmarks | +46.9% average over prior BC methods | Expensive inference | 4 |
| **MimicGen** | Mandlekar, Nasiriany, et al. (NVIDIA) | 2023 | CoRL 2023 | 2310.17596 | Data generation system synthesizes 50k+ demos from <200 human demos via object-centric transforms | Object-centric splitting/stitching | Robomimic | Achieves strong BC on long-horizon tasks | Simulation-reliant | 3 |

### Line 6 — Egocentric datasets & benchmarks

| Dataset / Benchmark | Year | Scale | Annotations | Venue | Relevance |
|---|---|---|---|---|---|
| **Ego4D** (Grauman et al.) | 2022 | 3670h, 931 cam-wearers, 74 locations, 9 countries | Narrations, hand-obj bboxes, 3D meshes, audio, stereo, eye gaze | CVPR 2022 | 5 |
| **Ego-Exo4D** (Grauman et al.) | 2024 | 1286h, 740 participants, 13 cities, 123 scenes | Paired ego+exo, IMU, gaze, 3D point clouds, camera poses, expert commentary, 4-5 GoPros + Aria | CVPR 2024 / IJCV 2025 | 5 |
| **EgoDex** (Apple) | 2025 | 829h @ 30Hz 1080p, 338k demos, 194 tabletop tasks | 3D head+upper body+25 hand joints via Vision Pro | arXiv 2505.11709 | 5 |
| **HOI4D** (Liu et al.) | 2022 | 2.4M RGB-D frames, 4000 sequences, 9 participants, 800 objects, 16 categories, 610 rooms | Panoptic seg, motion seg, 3D hand pose, cat-level obj pose, hand action | CVPR 2022 | 4 |
| **EPIC-Kitchens-100** (Damen et al.) | 2022 | 100h, 20M frames, 90k actions, 700 videos, 45 environments | Dense action + object annotations, narrations | IJCV 2022 | 4 |
| **Something-Something V2** | 2018 | 220k trimmed clips, 174 action categories | Crowd-sourced captions with "something" templates | ICCV 2017 | 3 |
| **DROID** | 2024 | 76k trajectories, 350k physical hours | Franka data, multi-site | RSS 2024 | 3 |
| **Open X-Embodiment** | 2023 | 1M+ traj, 22 embodiments, 60 sub-datasets, 527 skills | Pooled robot data | ICRA 2024 | 5 |
| **UniHand-Mix** | 2026 | 7.5M videos, 2000h | Hand traj | CVPR 2026 | 3 |
| **DreamDojo-HV** | 2026 | 44,711h, 6015 tasks, 9869 scenes | Egocentric human video | arXiv 2602.06949 | 5 |
| **Project Go-Big (Figure)** | 2025 | Planet-scale (100k Brookfield units) | Ego video, embodiment-agnostic | Blog | 4 |

### Line 7 — Cross-embodiment emergence / transfer

| Paper | Authors | Year | Venue | arXiv | Thesis | Key finding | Rel |
|---|---|---|---|---|---|---|---|
| **Emergence of Human-to-Robot Transfer in VLAs** | Physical Intelligence | 2025 | arXiv | 2512.22414 | With sufficiently diverse pretraining, a simple co-training recipe gives human→robot transfer for free | "nearly doubles performance on generalization settings seen only in human data" once scene/task/embodiment diversity is high | 5 |
| **Open X-Embodiment** | OXE collaboration | 2023 | ICRA 2024 | 2310.08864 | Positive transfer exists across 22 embodiments via joint training | +50% small-data; +3× emergent on RT-2 | 5 |
| **Data Scaling Laws** | Tsinghua IIIS + Shanghai QZ + Shanghai AI Lab | 2024 | ICLR 2025 Oral | 2410.18647 | Power-law in num envs × num objects, not num demos; 32 envs × 50 demos → 90% | Once per-env demos are "enough", more is wasted; per-embodiment only | 5 |
| **Scaling Laws for Pre-training Agents and World Models** | Pearce, et al. | 2024 | ICML 2025 | 2411.04434 | Language-like scaling laws also hold for world models + imitation, but tokenizer/task/architecture change coefficients | Finds functional-form scaling | 4 |
| **UniSkill** | Kim, Kang, et al. | 2025 | CoRL 2025 | 2505.08787 | Cross-embodiment skill representations via unpaired video | Imitation from human video prompts | 4 |
| **MOTIF** | — | 2026 | arXiv | 2602.13764 | Learning action motifs for few-shot cross-embodiment transfer | Motifs guide flow-matching DiT | 3 |
| **X-VLA (ICLR 2026)** | 2toinf team | 2025 | ICLR 2026 | 2510.10274 | Soft prompts enable cross-embodiment scaling | SOTA at 0.9B | 4 |
| **LAP** | Zha et al. | 2026 | arXiv | 2602.10556 | Language-format actions enable zero-shot cross-embodiment | 50% avg on unseen robots | 4 |
| **Embodiment Transfer Learning (ET-VLA)** | — | 2025 | arXiv | 2511.01224 | Synthetic continued pretraining + EGoT | +53.2% on 6 real bimanual tasks | 3 |

### Line 8 — Ego-Exo multi-view representation learning (relevant but not yet robot-policy)

| Paper | Year | Thesis | Rel |
|---|---|---|---|
| **EgoVLP** (Lin, Grauman) | 2022 | First ego-video-language pretraining on EgoClip | 3 |
| **Ego-Exo (ICCV 2021)** | 2021 | Transfer third-person representations to first-person | 2 |
| **Viewpoint Rosetta Stone** (CVPR 2025) | 2025 | Unpaired ego-exo for view-invariant representations | 3 |
| **EgoExo-Gen** (OpenReview 8J2DrrWDKE) | 2025 | Ego video prediction from exo + first ego frame + language | 3 |
| **BYOV (Park et al.)** | 2025 | CVPR 2025 | Masked ego-exo modeling for fine-grained view-invariant reps | 4 |
| **EgoDTM** | 2025 | 3D-aware ego-video–language pretraining via pseudo-depth | 3 |
| **Temporal Alignment for Fine-grained View-Invariant** | 2023 | arXiv 2306.05526 | 2 |
| **EgoExoLearn** | 2024 | New dataset for cross-view activity understanding | 3 |

### Line 9 — Information Bottleneck / theory papers adjacent

| Paper | Year | Thesis | Rel |
|---|---|---|---|
| **BC-IB** (Bai, et al.) | 2025 | ICML 2025 | Extends IB to BC; theorems 4.1/4.2 bound generalization error by MI(input;latent); reducing redundancy improves transferability | 4 |
| **"What Do LAMs Actually Learn?"** | 2025 | Linear analysis of LAMs ≈ PCA; prescriptions for data aug/cleaning | 5 |

### Line 10 — Affordance from human video

| Paper | Year | Venue | Rel |
|---|---|---|---|
| **VRB** | 2023 | CVPR 2023 | 5 |
| **Robo-ABC** | 2024 | ECCV 2024 | 3 |
| **Aff-Grasp (ICCV 2025)** | 2025 | ICCV 2025 | 3 |
| **RAM** | 2024 | arXiv 2407.04689 | 3 |

### Line 11 — Egocentric VLM + VLA

| Paper | Year | Thesis | Rel |
|---|---|---|---|
| **EgoVLA** | 2025 | arXiv 2507.12440 | Learn VLA from ego human videos, aligning wrist + MANO hand, retarget to humanoid | 5 |
| **PhysBrain** | 2025 | arXiv 2512.16793 | Human ego data as a bridge from VLM → physical intelligence via E2E-3M (3M VQA) | 4 |

---

**Total papers listed: 72 unique citations.**

---

## B. The 15 must-read papers

Ranked by blast radius (how much they shape the conversation), not date.

### 1. LAPA — "Latent Action Pretraining from Videos" (Ye et al., ICLR 2025)
**arXiv 2410.11758**.
- First to show you can pretrain a VLA *without* action labels by learning VQ-VAE latent actions between frames, then decoding them to real actions on small robot data.
- Reports **30× pretraining efficiency** relative to conventional action-labeled VLA pretraining and beats the prior SOTA trained with ground-truth actions.
- The seed paper for Thread 2 (latent action pretraining). Every ConLA / CLAP / LAWM / Motus / DreamDojo / CoLA-World pins itself against LAPA.
- What it leaves open (and is now the central criticism from follow-ups): the VQ latents often encode **appearance**, not motion dynamics. This is the shortcut-learning failure mode that ConLA, CLAP, and "What Do LAMs Actually Learn?" all target.

### 2. "What Do Latent Action Models Actually Learn?" (Nikulin et al., NeurIPS 2025)
**arXiv 2506.15691**.
- Formal analysis of LAMs via a tractable linear proxy.
- Main claim: LAMs converge to something close to **PCA on frame deltas**, and whether they capture action-relevant change depends on data-generating policy entropy, augmentation, and auxiliary action prediction.
- Provides prescriptions: data cleaning, augmentation, auxiliary action-prediction loss — these are exactly the moves ConLA / CLAP / JALA made later.
- The best existing theoretical lens on the latent-action-from-video line. Strongly supports the case that **identifiability of latent actions in this setting is an open problem**.

### 3. V-JEPA 2 + V-JEPA-2-AC (Assran, Bardes, et al., Meta, 2025)
**arXiv 2506.09985**.
- 1M+ hours of internet video → JEPA-style encoder; **V-JEPA-2-AC post-trains with <62h of unlabeled Droid data** and is deployed **zero-shot** on Franka arms in two different labs without any data from those environments.
- 77.3 top-1 on SSv2, 39.7 R@5 on EK-100, strong VQA after LLM alignment.
- Single biggest external validation that internet-scale video pretraining genuinely transfers to robots with minimal interaction data. The strongest empirical pillar of the "scale is all you need" side.

### 4. Emergence of Human-to-Robot Transfer in VLAs (Physical Intelligence, Dec 2025)
**arXiv 2512.22414**.
- **"With sufficiently diverse robot pre-training our method can nearly double the performance on generalization settings seen only in human data."**
- A simple co-training recipe (no special architecture) shows that human→robot transfer **emerges** once scenes / tasks / embodiments are diverse enough.
- Paints analogous picture to LLM emergence: scale + diversity → qualitatively new capabilities.
- This is the single biggest bear case against any architectural / disentanglement / identifiability-based approach to the human→robot gap. Any ICML 2027 paper in this space must have an answer to this paper.

### 5. DreamDojo (NVIDIA + UCB + Stanford, Feb 2026)
**arXiv 2602.06949**.
- **44,711 hours of egocentric human video across 6015 tasks and 9869 scenes**.
- 32-d continuous latent action via spatiotemporal Transformer VAE; real-time 10.81 FPS; 60s stable rollouts.
- Largest-scale realization of the LAPA-style latent-action-from-video line.
- Leaves open: (1) continuous latent action has no identifiability guarantees, (2) no compositional grammar of actions, (3) no theoretical characterization of what 32 dimensions buys you.

### 6. π0 + π0-FAST + π0.5 (Physical Intelligence, 2024–2025)
**arXiv 2410.24164 / 2501.09747 / 2504.16054**.
- Flow-matching VLA trained on 7 platforms + 68 tasks; open-sourced. The open-weights baseline every VLA paper benchmarks against in 2025.
- π0.5 extends with heterogeneous co-training → **long-horizon open-world generalization in unseen homes (10–15 minutes of autonomy for kitchen cleaning)**.
- Strong empirical statement that heterogeneous co-training unlocks cross-scene + cross-task generalization. Companion of Thread C (emergence).

### 7. R3M (Nair et al., CoRL 2022)
**arXiv 2203.12601**.
- The grandparent of Thread 1 (visual pretraining for robotics from human video).
- Time-contrastive + video-language + L1 sparsity on Ego4D; +20% over scratch, +10% over CLIP/MoCo on 12 sim tasks; real Franka with 20 demos.
- Still the cleanest baseline for "did my new ego-pretraining objective actually help?"

### 8. VC-1 (Majumdar, Yadav, et al., NeurIPS 2023)
**arXiv 2303.18240**.
- Largest empirical study of pretrained visual reps for embodied AI: 4000+ hours of egocentric video from 7 sources → MAE → VC-1.
- Crucially, the paper concludes that **scaling dataset size and diversity does NOT universally improve downstream performance**, and that task-specific adaptation is needed.
- Counterbalances the scale-is-all-you-need view at the encoder level — a must-cite in any "scale vs. architecture" argument.

### 9. VPT — Video Pre-Training (Baker et al., OpenAI, NeurIPS 2022)
**arXiv 2206.11795**.
- The earliest demonstration that you can pretrain a behavior model on unlabeled internet video by bootstrapping pseudo-labels from a small labeled IDM.
- In Minecraft, this was enough to reach the diamond-pickaxe milestone.
- Every latent-action-from-video paper pays it a conceptual debt.

### 10. Data Scaling Laws in Imitation Learning (Lin et al., ICLR 2025 Oral)
**arXiv 2410.18647**.
- 40k real demonstrations + 15k real rollouts.
- **Diversity of envs × objects** follows a power law; per-env demos saturate quickly. 32 envs × 50 demos → 90% in-category success.
- The cleanest empirical scaling-law paper in robot manipulation.
- Critical caveat: study is **same-embodiment**. Nobody has yet written the equivalent for cross-embodiment — this is a stated gap.

### 11. Genie (Bruce et al., DeepMind, ICML 2024)
**arXiv 2402.15391**.
- 11B foundation interactive world model trained on unlabeled internet video.
- The cleanest realization of VQ-VAE latent action model + spatio-temporal tokenizer + dynamics model. The LAPA lineage builds on Genie's latent action model.
- Demonstrates that an interpretable action codebook can emerge from pixel video alone — though in 2D platformer domain, not robot manipulation.

### 12. VRB — Vision-Robotics Bridge (Bahl et al., CVPR 2023)
**arXiv 2304.08488**.
- The affordance-from-human-video paper that started the direct-from-video line in the modern era.
- Extracts contact regions + post-contact trajectories from Ego4D / EPIC-Kitchens using hand-object interaction detectors.
- Affordance model integrates with four learning paradigms. Works across 10+ tasks, 2 platforms in the wild.

### 13. DINO-WM (Zhou, Du, et al., ICML 2025)
**arXiv 2411.04983**.
- World model on frozen DINOv2 patch features; plan via model-predictive control.
- **Zero-shot planning on 6 environments** without reward / inverse model / expert demos.
- Shows a pre-trained visual foundation model can be turned into a policy via world modeling in latent space. Important counterpoint to reconstruction-based world models.

### 14. DexWM (Guha et al., FAIR + NYU, Dec 2025)
**arXiv 2512.13644**.
- Dexterous hand-object world model with a **hand-consistency auxiliary loss** that enforces accurate hand configurations from finger keypoints.
- 900h human + non-dexterous robot data; beats Diffusion Policy by **+50%** on average for Franka + Allegro (grasp / place / reach).
- Shows that predicting visual features alone is insufficient — you need an auxiliary signal about the manipulator. A concrete case study of structured inductive bias beating pure pixel prediction.

### 15. EgoZero (Liu, Adeniji et al., May 2025)
**arXiv 2505.20290**.
- **Zero robot data**. Smart glasses + Aria MPS + hand estimator → egocentric 3D points as a unified state.
- 70% zero-shot success on 7 manipulation tasks with Franka after 20 minutes per task of only human data collection.
- Strong existence proof that the smart-glasses-only, human-video-only path to robot policies works in practice (with a gripper).

---

## C. Empirical landscape

### What is DEMONSTRATED to work

| Capability | Best evidence | Numbers |
|---|---|---|
| **Pretrained visual encoders transfer from human video to robot manipulation** | R3M, VC-1, MVP, Voltron | R3M +20% abs vs scratch on 12 sim tasks |
| **Internet-scale video JEPA produces a zero-shot planner** | V-JEPA 2 / V-JEPA-2-AC | Zero-shot Franka pick-place in 2 labs with <62h Droid post-training |
| **Latent actions discovered from video + small robot data match / beat action-labeled pretraining** | LAPA | 30× pretraining efficiency over ground-truth-action baseline |
| **Contrastive disentanglement cures latent-action shortcut learning** | ConLA (claims), CLAP | First to beat robot-traj pretraining using only human video (ConLA) |
| **Generative video models pretrained on internet video improve action prediction** | GR-1, GR-2, VPP, UniPi, VidMan, Motus | VPP +18.6% CALVIN ABC-D, +31.6% real dex; GR-1 53→85% zero-shot scene |
| **Affordance-from-human-video enables real-robot zero-shot** | VRB, VidBot, Aff-Grasp | VRB 10 tasks / 2 platforms in the wild; VidBot 13 tasks; Aff-Grasp 77% / 179 trials |
| **Point / trajectory prediction abstracts embodiment** | ATM, Track2Act, Traj2Action, TraceGen | ATM 63% vs 37% across 130+ tasks; TraceGen 80% with 5 target videos |
| **Cross-embodiment joint training gives positive transfer** | RT-X, LAP, X-VLA | RT-1-X +50% small-data; LAP 50% avg zero-shot new robots |
| **Hand-consistency regularization fixes WM failure on dexterous tasks** | DexWM | +50% over Diffusion Policy on Franka+Allegro |
| **Smart-glasses-only policies work for gripper tasks** | EgoZero, EgoMimic, Project Go-Big | EgoZero 70% on 7 tasks (0 robot data); Figure Helix nav from ego only |
| **Humanoid whole-body teleop from RGB works** | H2O, OmniH2O, HumanPlus | Real-time mocap teleop on H1 |
| **Single-video humanoid imitation works for table-top manip** | OKAMI | 79.2% avg on 6 representative tasks without teleop |
| **Heterogeneous co-training → open-world generalization** | π0.5 | 10–15 min autonomy in unseen homes |
| **Scaling law for same-embodiment manipulation holds** | Data Scaling Laws ICLR 2025 | Power-law in envs × objects; 32 envs × 50 demos → 90% in-category |
| **Human→robot transfer emerges with sufficient diversity** | PI Emergence | Nearly doubles gen. on settings seen only in human data |

### What is NOT yet demonstrated

| Missing demonstration | Closest relevant work | What's still open |
|---|---|---|
| **Theorem-backed identifiability of latent actions from video** | "What Do LAMs Actually Learn?" (characterization only) | No identifiability result; no cross-embodiment scaling law |
| **Cross-embodiment scaling law with functional form** | Data Scaling Laws ICLR 2025 (same-embodiment only), PI Emergence (qualitative) | No power-law fit, no predictive scaling function for cross-embodiment |
| **Unified state space that is provably embodiment-agnostic** | EgoZero (points), TraceGen (3D traces), UMI (handheld gripper), LAP (language) | None provide formal invariance / provable embodiment-agnosticism |
| **Compositional grammar of manipulation primitives with identifiability** | LAPA / DreamDojo (continuous 32-d) | None provide a compositional grammar |
| **Works for dexterous high-DoF hands at scale** | DexWM (900h, Franka + Allegro), EgoDex (829h dataset), GR00T N1, Helix | Not yet shown for arbitrary hands across many robots |
| **Generalizes to truly unseen robot families via video alone** | PI Emergence (partial), LAP, X-VLA | Still needs paired demos per embodiment for most methods |
| **Learns rare tail-distribution tasks** | Scaling laws say data is not enough | Many-shot efficiency is where architecture still matters |
| **Information-theoretic transfer bound for human→robot** | BC-IB (within single embodiment) | No cross-embodiment IB bound |
| **Precise placement / assembly with <1 mm tolerance** | Data scaling laws show 2–3 cm deviation already kills models | Precision-insertion is open |
| **Truly low-data setting (<50 demos) in novel scenes** | MimicPlay, OKAMI single-video | Results improve but still not reliable |

---

## D. Crowded vs. uncrowded subspaces

### Heavily crowded (expect incremental publication to score 4–5/10 at ICML 2027)

1. **Latent action pretraining from video (LAPA lineage).** ≥ 10 papers in 18 months (LAPA, LAPO, Genie, LAWM, ConLA, CLAP, JALA, Motus, AdaWorld, LAC-WM, DreamDojo, CoLA-World). Any new "improved latent action model" will need a theorem or a huge empirical result to stand out.

2. **Video-diffusion-model-as-policy.** GR-1, GR-2, GR-3, VPP, VidMan, UniPi, Dita, Gen2Act, Motus, CoLA-World. The user's VPP lives here. New entrants need strong real-robot dexterity numbers.

3. **VLA + co-training (open-world generalization via heterogeneous data).** π0 / π0-FAST / π0.5, OpenVLA, RT-2, GR-2/3, GR00T N1, Helix, CogACT, Dita, X-VLA, LAP, BAKU, Octo. This is the centre of gravity of 2025–2026.

4. **Affordance from ego video.** VRB, Robo-ABC, Aff-Grasp, VidBot, RAM, VideoDex. Affordances are snapshots, and the space seems mined out unless lifted to 4D / compositional.

5. **Single-video imitation for humanoids / tabletop.** OKAMI, MimicPlay, HumanPlus, Vid2Robot. Works but is "better retargeting", not fundamental novelty.

### Underexplored (where fundamental novelty can still live)

1. **Ego-exo pairing as auxiliary variables for identifiable CRL in robot learning.** EgoExo4D (1286h paired) is the most underexploited asset in the field. BYOV / EgoExo-Gen / EgoDTM use it for view-invariant *representation* learning, but nobody has used it to get an **identifiability theorem** for task / embodiment disentanglement or for downstream robot policy transfer.

2. **Cross-embodiment scaling law.** The ICLR 2025 scaling laws paper is same-embodiment only. PI's emergence paper is qualitative. A predictive functional form for cross-embodiment scaling (e.g. success-rate ∼ f(# embodiments, task overlap, data)) would be a genuine fundamental result.

3. **Theoretical characterization of when emergence happens.** PI's emergence is a data point; conditions are empirical. A phase diagram of emergence vs. (task similarity × embodiment gap × data diversity), with theoretical predictions, would be fundamental.

4. **Combined observational + interventional identifiability for robot policy.** Ego-video is observational; robot deployment is interventional. Combining both is theoretically weaker than either alone. Work in the CRL community has begun this, but not for robotics.

5. **Information-theoretic transfer bound for cross-embodiment.** BC-IB (ICML 2025) gave an IB bound **within a single embodiment**. Extending to cross-embodiment would have real teeth.

6. **Compositional grammar of manipulation primitives with identifiability.** LAPA / Genie / DreamDojo use continuous or small-vocab latent actions. Nobody has a compositional grammar (type system, hierarchy, identifiability of the grammar).

7. **Equivariant / group-theoretic formulation of embodiment.** Embodiment-change as a group action on trajectories. Would give provable transfer. E(3)-equivariant nets exist in robotics but not for ego-video-to-robot.

8. **Identifiability of latent actions against the "What LAMs Learn" critique.** The paper shows LAMs ≈ PCA in the limit. No paper has provided a latent-action method that is **provably non-trivial** beyond PCA.

9. **Exploitation of EgoExo4D's expert commentary.** 1286h paired ego-exo with coach/teacher narration is unused in VLA pretraining. It's the cleanest aligned multimodal pedagogical data in robotics-relevant video.

10. **Eye gaze as a robotic attention signal.** Ego4D / EgoExo4D have gaze. Only a handful of papers (not VLA) use it. Gaze is a cheap, rich proxy for task-relevant attention.

---

## E. Stated open problems (quoted)

*Quotes may be paraphrased from abstracts / intros where the verbatim wording is not strictly needed for the argument.*

- **LAPA (ICLR 2025, arXiv 2410.11758)**: "Existing VLA models require action labels typically collected by human teleoperators during pretraining, which significantly limits possible data sources and scale." — leaves open: how to make the latent action space robust to shortcut learning.

- **"What Do Latent Action Models Actually Learn?" (NeurIPS 2025, 2506.15691)**: "A core concern is whether the latents capture the changes caused by actions or irrelevant noise." Paper shows LAMs approximate PCA on frame deltas under linear assumptions, and prescribes data augmentation / cleaning / auxiliary action prediction.

- **ConLA (2602.00557)**: "Previous VQ-VAE based frameworks suffer from shortcut learning, where models rely excessively on visual appearance cues rather than modeling true motion dynamics." Proposes contrastive disentanglement "but category priors are used" — opens: how to do disentanglement without explicit category priors.

- **Emergence of Human-to-Robot Transfer (PI, 2512.22414)**: "This emergent capability arises because diverse pretraining produces embodiment-agnostic representations for human and robot data." — leaves open: theoretical conditions under which emergence happens.

- **Data Scaling Laws (ICLR 2025 Oral, 2410.18647)**: "The generalization performance of the policy follows a roughly power-law relationship with the number of environments and objects. The diversity of environments and objects is far more important than the absolute number of demonstrations." — explicitly limited to same-embodiment.

- **V-JEPA 2 (2506.09985)**: "V-JEPA 2-AC ... enables picking and placing of objects using planning with image goals, without collecting any data from the robots in these environments and without task-specific training or reward." — leaves open: (a) only zero-shot **planning**, not closed-loop dexterous policies; (b) what data-diversity threshold is needed for this to work.

- **PI Emergence (2512.22414)**: "These results suggest that, as with large language models, scaling up VLAs might lead not only to better performance, but also to new capabilities." — open: what those new capabilities are, and whether / when they emerge.

- **DreamDojo (2602.06949)**: "A real-time speed of 10.81 FPS and stable continuous rollouts of 60 seconds" — leaves open: (a) continuous 32-d latent has no structure / grammar; (b) scaling to longer horizons / more dexterity.

- **GR00T N1 (2503.14734)**: "GR00T N1 is a generalist robot model trained on a diverse dataset that includes egocentric human videos, real and simulated robot trajectories, and synthetic data." — leaves open: what fraction of capability comes from which data source; no ablation breaks this down publicly.

- **BC-IB (2502.02853)**: "The generalization error admits an upper bound governed by the mutual information between the input and the latent representation." — bound is **within** BC, not across embodiments.

- **VC-1 (2303.18240)**: "Scaling dataset size and diversity does not improve performance universally (but does so on average)." Task-specific adaptation recovers gains. — direct challenge to the "more pretraining data = better" framing.

- **VPP (2412.14803)**: "We fine-tune pre-trained video foundation models on robot datasets along with internet human manipulation data" — leaves open: the conditional independence structure between predicted future representation and underlying robot action (user's own paper).

- **EgoVLA (2507.12440)**: "aligning human and robot action spaces through a unified representation based on wrist pose and MANO hand parameters" — open: the MANO-to-robot retargeting is lossy; no guarantees.

- **OKAMI (2410.11792)**: "humanoid imitates a manipulation task from a single human video" — open: generalizes object-level but not task-level.

- **Robo-ABC (2401.07487)**: "robots can generalize to manipulate out-of-category objects in a zero-shot manner" — open: retrieval is brittle to distribution shift.

- **Motus (2512.13030)**: "current methods are built on isolated models for understanding, world modeling, and control. This fragmentation prevents unifying multimodal generative capabilities and hinders learning from large-scale, heterogeneous data." — open: how to fuse understanding / WM / action without loss.

- **Aff-Grasp (ICCV 2025)**: "affordance research still faces three key challenges: data scarcity, poor generalization, and real-world deployment" — open: none of these are solved.

- **TraceGen (2511.21690)**: "Differences in embodiment, camera, and environment hinder [video] direct use." Uses 3D trace-space as a unifying symbolic representation.

---

## F. Recurring architectural patterns

Grouped so you can see the combinatorial structure of the space.

### F.1 Frozen visual encoder + small action head (Thread 1 core)
- **Papers**: R3M, VC-1, MVP, Voltron, MPI, MCR, EgoDTM (downstream) — and used as baseline in many of Threads 2–5.
- **Structure**: Encoder $\phi$ pretrained with MAE / time-contrastive / VL contrastive on ego video → frozen → small MLP / BC head on top.
- **Strength**: Parameter-efficient, compose with many downstream.
- **Weakness**: Ceiling effect; frozen features lose policy-specific detail. VC-1 shows scale alone doesn't universally help downstream.

### F.2 VQ-VAE latent actions + LLM-style predictor (Thread 2 core)
- **Papers**: LAPA, LAPO, Genie, CoLA-World, CLAP, ConLA (contrastive), JALA, Motus (DVQ variant).
- **Structure**: Given $(o_t, o_{t+k})$, VQ encoder outputs discrete code $z$; FDM $p(o_{t+k} \mid o_t, z)$; downstream VLA predicts $z$ from language + obs; decoder maps $z$ to real actions with small labeled set.
- **Strength**: Only needs video. Efficient.
- **Weakness**: Shortcut learning (appearance not motion). Characterized by "What Do LAMs Actually Learn?" as ≈ PCA. No identifiability.

### F.3 Continuous latent action via Transformer VAE (Thread 2 variant)
- **Papers**: DreamDojo, AdaWorld, LAC-WM, JALA.
- **Structure**: Two-frame / N-frame input → Transformer-VAE → continuous $d$-dim latent (e.g. 32-d).
- **Strength**: High expressivity; compatible with diffusion decoders.
- **Weakness**: Same shortcut-learning risk, plus lack of interpretability/grammar.

### F.4 Video diffusion world model + inverse dynamics adapter (Thread 3)
- **Papers**: VPP, VidMan, GR-1 / GR-2 / GR-3, UniPi, Motus (diffusion variant), CoLA-World, Dita.
- **Structure**: Pretrain video-diffusion model on internet + robot video; freeze or fine-tune; small adapter / cross-attention reads off predictive visual representations; action head regresses trajectory.
- **Strength**: Uses web-scale video; strong CALVIN / MetaWorld numbers.
- **Weakness**: Inference cost; VDM quality upper-bounds policy quality.

### F.5 JEPA + action-conditioned head (Thread 3 variant)
- **Papers**: V-JEPA, V-JEPA 2, V-JEPA-2-AC, DINO-WM.
- **Structure**: JEPA predicts masked representation patches; action-conditioning is small post-training step on robot data; planner runs MPC over learned dynamics.
- **Strength**: Avoids pixel reconstruction; more efficient and more abstract.
- **Weakness**: Only zero-shot **planning**, not always closed-loop policies.

### F.6 Dual-system (fast visuomotor S1 + slow VLM S2)
- **Papers**: GR00T N1, Helix (Figure), π0 (flow-matching head + VLM trunk implements this dichotomy implicitly).
- **Structure**: S2 large VLM reasons / plans; S1 small fast visuomotor policy executes at high rate.
- **Strength**: High-frequency control + semantic reasoning in one system.
- **Weakness**: Complex to train end-to-end.

### F.7 Point / track / 3D trace prediction as embodiment-agnostic intermediate (Thread 4)
- **Papers**: ATM, Track2Act, Traj2Action, VidBot, TraceGen.
- **Structure**: Pretrain a track-prediction model on video; policy generates tracks from language; residual / denoising head converts tracks to actions.
- **Strength**: Embodiment abstraction is implicit.
- **Weakness**: 2D points or partial traces are lossy; not dexterity-friendly.

### F.8 Hand-keypoint / MANO retargeting as bridge (Thread 4 variant)
- **Papers**: DexMV, VideoDex, MimicPlay, EgoVLA, OKAMI, EgoDex, EgoZero, DexWM.
- **Structure**: Extract MANO / 25-joint hand / finger keypoints from ego video; map to robot hand via kinematic retargeting.
- **Strength**: Explicit physical interpretation; leverages body-tracking foundation models.
- **Weakness**: Retargeting gap; only works for morphologically close robots; extreme dexterity gap for e.g. 2-finger gripper.

### F.9 Language-action tokenization
- **Papers**: RT-2, OpenVLA, LAP, π0-FAST (DCT tokens), X-VLA (soft prompts), Dita.
- **Structure**: Emit robot actions as discrete tokens (natural-language or DCT-compressed) from a VLM.
- **Strength**: Directly inherits web VQA priors.
- **Weakness**: Action precision capped by tokenization resolution.

### F.10 Affordance + semantic retrieval
- **Papers**: VRB, Robo-ABC, Aff-Grasp, RAM, VidBot (partially).
- **Structure**: Mine contact regions + wrist trajectories from human video; retrieve / transfer to novel objects via VFMs.
- **Strength**: Works zero-shot on picking-class tasks.
- **Weakness**: Affordances are snapshots; not closed-loop; not dexterous.

### F.11 Co-training on heterogeneous data (the "emergence" architecture)
- **Papers**: π0 / π0.5, Helix, GR00T N1, GR-3, PI Emergence paper.
- **Structure**: Mix ego video + web VQA + multi-robot trajectories at training time; rely on joint representations to transfer.
- **Strength**: Single biggest empirical win of 2025.
- **Weakness**: Data-hungry; no theoretical account of when / why it works.

---

## G. Datasets analysis

### Dataset × capability matrix

| Dataset | Scale | Paired ego-exo | Hand/Finger | Action labels | Language | 3D | Enables | Underexploited? |
|---|---|---|---|---|---|---|---|---|
| **Ego4D** | 3670h | No (except small subset) | Partial (hand bboxes) | No | Narrations | No (audio only) | Encoder pretraining, affordance, LAPA-style | Not really |
| **Ego-Exo4D** | 1286h | **Yes (4–5 GoPros + Aria)** | No (some hand bboxes) | No | **Expert commentary** + narrations | Camera poses, point clouds | View-invariant reps, multi-view learning, CRL with auxiliary variables | **YES — massively underexploited for robot policy and for identifiability** |
| **EgoDex** | 829h | No | **Yes (25 joints, Vision Pro)** | No (but hand traj = proxy) | Per-task | 3D via Vision Pro | Dexterous hand learning, EgoVLA-style retargeting | Partially |
| **HOI4D** | 2.4M RGB-D frames (4000 seq) | No | 3D hand pose | No | Action segments | RGB-D, panoptic, cat-level obj pose | Hand-object dynamics, sim-to-real hand pose | Moderately |
| **EPIC-Kitchens-100** | 100h | No | Bboxes | No | Action+object | No | Action recognition, fine-grained understanding | Somewhat |
| **Sth-Sth V2** | 220k clips | No | No | No (class labels only) | Template captions | No | Encoder pretraining | Mined out |
| **Open X-Embodiment** | 1M traj, 22 embodiments | No | Depends on source | **Yes** | Language descriptions | Varies | Multi-embodiment VLA training | Already dominant |
| **DROID** | 76k traj | No | No | Yes | Language | Stereo | V-JEPA-2-AC post-training; site-diverse | Growing |
| **UniHand-Mix** | 7.5M videos / 2000h | No | Hand traj | No | No | No | Scale-up of LAPA-style with hand priors | Very new |
| **DreamDojo-HV** | 44,711h | No | Unknown | No | Tasks | No | Largest-scale latent WM training | Brand new |

### Underexploited datasets (for fundamental-novelty angles)

1. **Ego-Exo4D** — paired ego+exo with expert commentary. This is the natural auxiliary-variable dataset for identifiability theorems in the iVAE / CRL sense. Nobody has used it for the robot-policy end-task in a disciplined way.
2. **EgoDex** — 829h paired ego + hand joints. The cleanest dataset for dexterous-hand from-video. Apple's release is very recent.
3. **HOI4D** — RGB-D ego. Depth opens 3D grounding, but nobody has combined it with latent action / WM / ICL approaches at scale.

### Datasets where the headroom looks small

- **Ego4D** — mined; R3M, VC-1, MPI, Voltron, EgoVLP, etc. all use it. New work needs a specific new angle, not a new pretraining objective.
- **Sth-Sth V2** — too short, not robotic.
- **EPIC-Kitchens** — strong benchmark, not much headroom for robot policy pretraining per se.

### Datasets that enable the cross-embodiment scaling-law paper

- **Open X-Embodiment** (22 embodiments, the natural axis for cross-embodiment scaling)
- **RT-X + DROID + Bridge + Libero + MetaWorld + RoboTwin** as the controlled axis
- Combined with **human video (Ego4D, EgoDex, EgoExo4D, DreamDojo-HV)** for the human→robot transfer axis

---

## H. The PI-emergence-vs-architecture debate

This is the central intellectual dispute in the space as of April 2026.

### The pro-scale / emergence position

**Key papers**: PI "Emergence of Human-to-Robot Transfer in VLAs" (2512.22414), V-JEPA 2 / V-JEPA-2-AC (2506.09985), π0.5 (2504.16054), DreamDojo (2602.06949), Figure "Project Go-Big" (2025), GR00T N1 (2503.14734), GR-2 / GR-3, OpenVLA, Helix.

**Claim**: If you train a sufficiently expressive VLA on sufficiently diverse scenes / tasks / embodiments / human video, then **human→robot transfer, cross-embodiment generalization, long-horizon open-world capability emerge for free from joint representations**. No special architectural inductive bias is needed.

**Supporting evidence**:
- PI Emergence (Dec 2025): a **simple co-training recipe** nearly doubles performance on settings seen only in human video once pretraining diversity crosses a threshold.
- V-JEPA 2: a huge internet-video JEPA + tiny Droid post-training → zero-shot Franka deployment in 2 different labs.
- π0.5: heterogeneous co-training → clean unseen homes for 10–15 minutes.
- Figure Helix (Go-Big): navigation in unseen real-world spaces from language using **only ego human video pretraining, no robot-specific demos**.
- GR-3: 80%+ success on new objects with only 10 human VR demos per object, thanks to web + human + robot co-training.
- Octo, OpenVLA, RT-X all show that joint training gives positive transfer.

**Position implications**: Architecture papers should give up and work on data curation + diversity + scale.

### The pro-architecture / "scale isn't enough" position

**Key papers**: VC-1 (2303.18240), Data Scaling Laws in Imitation Learning (ICLR 2025 Oral 2410.18647), BC-IB (ICML 2025 2502.02853), "What Do LAMs Actually Learn?" (NeurIPS 2025 2506.15691), ConLA (2602.00557), DexWM (2512.13644), DINO-WM (ICML 2025 2411.04983), MCR / Robots-Pre-Train-Robots (ICLR 2025 2410.22325), MPI (RSS 2024 2406.00439), AffGrasp (ICCV 2025 2408.10123).

**Claim**: Scale helps but hits ceilings that architecture has to solve. Specifically:

1. **VC-1** (NeurIPS 2023): "Scaling dataset size and diversity does not improve performance universally (but does so on average)." Task-specific adaptation is the real win. Encoder scale alone is not monotone improvement.

2. **Data Scaling Laws ICLR 2025**: diversity dominates demo count, but only **same-embodiment**. Extending to cross-embodiment is flagged as open. The paper itself is a data-centric result but the caveat is architecture-friendly.

3. **BC-IB (ICML 2025)**: formally bounds generalization error by MI between input and latent representation. Compression (an architectural choice) improves transferability. This is a theorem that scale alone cannot fix.

4. **"What Do LAMs Actually Learn?"** (NeurIPS 2025): LAMs converge to PCA-like behavior. Shortcut learning is real; you need explicit inductive bias.

5. **DexWM (Dec 2025)**: "predicting visual features alone is insufficient; we incorporate a hand consistency loss that enforces accurate hand configurations." Direct empirical demonstration that structured auxiliary loss > more data.

6. **MCR / Robots Pre-train Robots (ICLR 2025)**: pretraining on **in-domain** robot data beats pretraining on **more** human video, when architected with dynamics-aware contrastive loss.

7. **DINO-WM (ICML 2025)**: a world model on frozen DINOv2 patches does zero-shot planning **without** the massive-video-diffusion regime.

8. **MPI (RSS 2024)**: explicit interaction-prediction objective beats MAE / CLIP baselines.

9. **ConLA / CLAP (2026)**: contrastive disentanglement on top of LAPA is what makes human-video pretraining actually beat robot-trajectory pretraining.

**Position implications**: Data and scale get you to a ceiling. Architectural inductive bias (hand consistency, contrastive disentanglement, world-model-on-patches, IB compression) is where ICML-grade progress lives beyond the ceiling.

### The current state of the debate

The evidence from 2025 decisively favors scale **on the plateau end** of the current frontier (picking, placing, simple cooking, long-horizon tidying in known environments) — this is where PI, V-JEPA-2-AC, π0.5, GR00T N1, Helix make their strongest case.

But there are empirically-visible architectural wins on the **margin of the frontier**:
- DexWM's hand-consistency loss (+50% on dexterous Franka+Allegro) is not subsumed by scale.
- DINO-WM with frozen DINOv2 + planning works without a massive-video diffusion model.
- ConLA with contrastive disentanglement beats robot-trajectory pretraining where raw LAPA doesn't.
- BC-IB gives a theorem that predicts which architectures will transfer better; a scale argument can't produce this.
- VC-1's explicit finding that scale is not monotone.

**Current consensus (as we read it)**: Neither pure position is right.

- **Pure scaling is enough** for a large envelope of tasks that are close to the pretraining distribution, and this envelope is actively expanding as diversity grows. This is the π0.5 / PI-Emergence / Helix / V-JEPA 2 frontier.
- **Architecture matters on the margin**, especially for (a) dexterity beyond grippers (DexWM), (b) cross-embodiment transfer at low data (BC-IB / MCR / ConLA), (c) long-tail precision / assembly, and (d) cases where identifiability of structure (tasks, primitives, embodiment factors) provides a data-efficiency multiplier.

### Consequences for ICML 2027 positioning

A paper in this space needs to **acknowledge emergence directly** and either:

- **(A) Show an architectural advantage at data scales where emergence has not yet kicked in** (e.g. <100h human video, 1–5 embodiments, novel dexterous hand). Make the thesis: "architecture is the data-efficiency multiplier that complements emergence."

- **(B) Give a theorem that characterizes when emergence happens and when it does not.** Turn the PI empirical result into a phase diagram or an IB / CRL bound. This is the "architecture is needed to *explain* scale" move.

- **(C) Target a frontier where emergence has clearly failed**: dexterous high-DoF hand manipulation with ≤1000h paired data, precise insertion / assembly, or fast online adaptation with a novel robot where no labeled demos exist.

- **(D) Provide identifiability that produces an interpretable / controllable interface** (e.g. a compositional grammar of primitives, or a task / embodiment decomposition) — something emergence does not give, even if its raw performance is higher.

Positioning ideas that will **not** work:
- "Yet another LAPA variant with a new contrastive term" — ConLA / CLAP / JALA already did this.
- "LAPA + IB" — straightforward combination; no theorem.
- "Scale our ego video dataset to Nh hours" — same move that DreamDojo / Project Go-Big / GR00T N1 are already executing.
- "Architectural disentanglement without a theorem" — this is exactly the path the user's ICML 2026 rejection walked.

---

## Appendix — Selected arXiv / venue links

- LAPA: https://arxiv.org/abs/2410.11758
- V-JEPA 2: https://arxiv.org/abs/2506.09985
- DINO-WM: https://arxiv.org/abs/2411.04983
- DexWM: https://arxiv.org/abs/2512.13644
- PI Emergence: https://arxiv.org/abs/2512.22414
- DreamDojo: https://arxiv.org/abs/2602.06949
- "What Do LAMs Actually Learn?": https://arxiv.org/abs/2506.15691
- R3M: https://arxiv.org/abs/2203.12601
- MVP: https://arxiv.org/abs/2203.06173
- VC-1: https://arxiv.org/abs/2303.18240
- VPT: https://arxiv.org/abs/2206.11795
- Voltron: https://arxiv.org/abs/2302.12766
- MPI: https://arxiv.org/abs/2406.00439
- MCR / Robots Pre-train Robots: https://arxiv.org/abs/2410.22325
- Genie: https://arxiv.org/abs/2402.15391
- LAPO: https://arxiv.org/abs/2312.10812
- AdaWorld: https://arxiv.org/abs/2503.18938
- LAWM: https://arxiv.org/abs/2509.18428
- ConLA: https://arxiv.org/abs/2602.00557
- CLAP: https://arxiv.org/abs/2601.04061
- JALA: https://arxiv.org/abs/2602.21736
- Motus: https://arxiv.org/abs/2512.13030
- CoLA-World: https://arxiv.org/abs/2510.26433
- VPP: https://arxiv.org/abs/2412.14803
- VidMan: https://arxiv.org/abs/2411.09153
- UniPi: https://arxiv.org/abs/2302.00111
- GR-1: https://arxiv.org/abs/2312.13139
- GR-2: https://arxiv.org/abs/2410.06158
- GR-3: https://arxiv.org/abs/2507.15493
- GR00T N1: https://arxiv.org/abs/2503.14734
- RT-1: https://arxiv.org/abs/2212.06817
- RT-2: https://arxiv.org/abs/2307.15818
- Open X-Embodiment: https://arxiv.org/abs/2310.08864
- Octo: https://arxiv.org/abs/2405.12213
- OpenVLA: https://arxiv.org/abs/2406.09246
- π0: https://arxiv.org/abs/2410.24164
- π0-FAST: https://arxiv.org/abs/2501.09747
- π0.5: https://arxiv.org/abs/2504.16054
- CogACT: https://arxiv.org/abs/2411.19650
- Dita: https://arxiv.org/abs/2503.19757
- X-VLA: https://arxiv.org/abs/2510.10274
- LAP: https://arxiv.org/abs/2602.10556
- ET-VLA: https://arxiv.org/abs/2511.01224
- BAKU: https://arxiv.org/abs/2406.07539
- Diffusion Policy: https://arxiv.org/abs/2303.04137
- MimicGen: https://arxiv.org/abs/2310.17596
- VRB: https://arxiv.org/abs/2304.08488
- Robo-ABC: https://arxiv.org/abs/2401.07487
- Aff-Grasp: https://arxiv.org/abs/2408.10123
- MimicPlay: https://arxiv.org/abs/2302.12422
- VideoDex: https://arxiv.org/abs/2212.04498
- DexMV: https://arxiv.org/abs/2108.05877
- Vid2Robot: https://arxiv.org/abs/2403.12943
- Gen2Act: https://arxiv.org/abs/2409.16283
- Track2Act: https://arxiv.org/abs/2405.01527
- ATM: https://arxiv.org/abs/2401.00025
- Traj2Action: https://arxiv.org/abs/2510.00491
- VidBot: https://arxiv.org/abs/2503.07135
- UMI: https://arxiv.org/abs/2402.10329
- EgoMimic: https://arxiv.org/abs/2410.24221
- EgoZero: https://arxiv.org/abs/2505.20290
- OKAMI: https://arxiv.org/abs/2410.11792
- HumanPlus: https://arxiv.org/abs/2406.10454
- H2O: https://arxiv.org/abs/2403.04436
- OmniH2O: https://arxiv.org/abs/2406.08858
- HumanVLA: https://arxiv.org/abs/2406.19972
- EgoVLA: https://arxiv.org/abs/2507.12440
- PhysBrain: https://arxiv.org/abs/2512.16793
- UniSkill: https://arxiv.org/abs/2505.08787
- TraceGen: https://arxiv.org/abs/2511.21690
- Data Scaling Laws: https://arxiv.org/abs/2410.18647
- Scaling Laws for Agents / WMs: https://arxiv.org/abs/2411.04434
- BC-IB: https://arxiv.org/abs/2502.02853
- Ego4D: https://arxiv.org/abs/2110.07058
- Ego-Exo4D: https://arxiv.org/abs/2311.18259
- EgoDex: https://arxiv.org/abs/2505.11709
- HOI4D: https://arxiv.org/abs/2203.01577
- EPIC-Kitchens: https://arxiv.org/abs/1804.02748
- BYOV: https://arxiv.org/abs/2503.19706
- EgoDTM: https://arxiv.org/abs/2503.15470
- EgoVLP: https://arxiv.org/abs/2206.01670

---

**Report ends.**
