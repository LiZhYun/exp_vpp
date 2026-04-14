# Query Pack

**Two parallel threads.**

**Thread A (ACTIVE)** — ICML 2027 transfer-identifiability: linear-in-L¹ lower bound $\varepsilon_T \ge \Delta/2$ on any marginal-invariant cross-embodiment learner, strictly stronger than Zhao 2019's $\Omega(\Delta^2)$, universal constant $c = 1/2$. Proof verified through 4 Codex GPT-5.4 xhigh rounds (K=2 + K-class). Empirical track: synthetic verified within 0.5%; LIBERO-Spatial pipeline done; CALVIN multi-env + real Franka pending.

**Thread B (dormant-but-valid)** — SlotAsk: interactive multimodal hint routing on LIBERO-Aliased (CoRL/RSS 2026 track). Pre-pilot.

## Top Gaps (unresolved)

**Thread A**
- **G12**: Empirical demonstration of $\varepsilon_T \ge \Delta/2$ slope on real Wan features with controlled Δ. LIBERO-Spatial synthetic-env assignment gives Δ=0; need real multi-env (CALVIN ABCD) or controlled-bias splits.
- **G13**: Real cross-embodiment pairing (human video → robot) for direct test. PH2D on disk (31 GB); task-set mapping with LIBERO TBD. EgoDex candidate for scale.
- **G14**: GLS-satisfying / iVAE-based positive baseline that beats the marginal-invariance ceiling in a robot setting. Currently no "ours" method in the paper that demonstrably escapes the bound.
- **G15**: Upper-bound theorem matching our lower bound. 5 lemmas deferred to `refine-logs/theorem_dev/open_lemmas.md`: distillation, block separation, rep→TV, rep→Hellinger, Combes/Foster composition.

**Thread B** — G6–G11 (see gap_map.md). Uncertainty-triggered modality routing; slot-type→modality affordance; cost-calibrated Pareto; typed ambiguity classification; aliased benchmark; referent-vs-demonstration role.

## Paper Clusters (Thread A focus)

**Cluster X — Domain adaptation impossibility** (Zhao 2019, Combes 2020 GLS, Ganin 2015 DANN, IRM). Classic marginal-invariance machinery. Our bound strictly beats Zhao's Ω(Δ²) on moderate-shift regime.

**Cluster Y — Causal / identifiable representation** (iVAE Khemakhem 2020, Yao 2024 multi-view, Daunhawer 2023 contrastive, Timilsina 2025). Provides identifiability that *avoids* the marginal-invariance ceiling.

**Cluster Z — Foster 2024 LogLossBC + Subramanian 2022** (BC under log-loss, POMDP sufficient statistics). Infrastructure for converting representation invariance to regret.

**Cluster W — World-model VLAs** (LeWM 2026, LPWM 2026, Cosmos Policy 2026, FLARE 2025, Li 2026 causal). Candidate VLA architectures to benchmark the lower bound on. FLARE's action-free video supplementation is a direct match for the cross-embodiment motif.

**Cluster V — Auxiliary representation-alignment** (Spatial Forcing 2025, FLARE 2025, LeWM 2026 SIGReg). All apply cosine / moment alignment on intermediate features. claim:C7 shows SIGReg hurts on Wan+task-CE; open question whether FLARE and Spatial Forcing's alignments land in the same regime.

**Cluster U — Frozen video model + decoder** (Liang 2025 Video Policies, Kim 2026 Cosmos Policy, our Phase A). Shared paradigm: freeze a large video generative model, train a light policy head. Our lower bound directly applies if the frozen representation is marginal-invariant w.r.t. embodiment.

## Failed Attempts

**Thread A**
- **Upper-bound Theorem 1 v3** — 10 critical Codex issues: label leakage u=(T,E), KM≥nk+1 insufficient, misspec BC underdefined. Rejected.
- **Upper-bound Theorem 1 v4** — 5 new issues: T-mixture breaks iVAE, block separation not proven, Foster misspec unimplemented. Rejected.
- **Upper-bound Theorem 1 v5** — 5 new issues: distillation gap, block separation lemma missing, L²-to-TV invalid, Foster misspec plug-in unjustified. Explicitly declared "strategically infeasible as black-box composition" by Codex. Pivoted to Option C (lower-bound + empirical).
- **SIGReg as general anti-collapse** (claim:C7): net-harmful when combined with task CE on Wan features. Drop from final method; cite LeWM context for *why* it works there and not here.

**Thread B** — none yet (pre-pilot); pre-committed failure modes in `refine-logs/SLOTASK_PROPOSAL.md`.

## Top Papers (Thread A centrality)

1. `paper:lewm2026` — SIGReg template (contradicted in our setting; see C7)
2. `paper:kim2026_cosmos_policy` — candidate SOTA VLA baseline (LIBERO 90.5%); latent-frame injection pattern
3. `paper:zheng2025_flare` — future-latent + VL alignment; **action-free video = cross-embodiment motif**; candidate for G13
4. `paper:song2025_spatial_forcing` — auxiliary 3D alignment (LIBERO 99.4%); same family as SIGReg, worth testing if it hits the same floor
5. `paper:liang2025_video_policy` — closest prior to our freeze-Wan pipeline (SVD + action decoder on RoboCasa)
6. `paper:fan2026_future_vla` — Qwen3-VL + FAST action tokens; baseline reference
7. `paper:li2026_causal_world_model` — "causal" factorization (attention-masking, not SCM)
8. Khemakhem 2020 iVAE — identifiability via auxiliary variable (to be ingested)
9. Zhao 2019 impossibility — our theorem strictly beats it on moderate shift (to be ingested)
10. Foster 2024 LogLossBC — log-loss BC upper bound (to be ingested)
11. Combes 2020 GLS — Generalized Label Shift (see G14)
12. Subramanian 2022 sufficient statistics (deep-read done)

**Thread B** (quick refs)
- `paper:ask_to_clarify2025`, `paper:park2023_clara`, `paper:chisari2025_ambresvlm` — nearest scaffolds for SlotAsk.

## Claims Currently Held

- **claim:C5** (SUPPORTED): linear-L¹ lower bound. Codex-verified + synth-matched.
- **claim:C6** (SUPPORTED): universal $c = 1/2$.
- **claim:C7** (SUPPORTED): SIGReg net-harmful in CE+Wan setting; context-dependent (contradicts LeWM). 

## Active Chains

- `Zhao 2019` --superseded-by--> `claim:C5` on $\Delta \le 1$ regime (by factor $\Delta^3$).
- `paper:lewm2026` --contradicts--> `claim:C7` (context: pixel JEPA vs Wan features + task CE).
- `exp:E1_step6_synthetic` --supports--> `claim:C5`, `claim:C6`.
- `exp:E2_libero_phase_a_n500` + `exp:E3_cross_task_diagnostic` --supports--> `claim:C7`.

## Open Unknowns (next experiments)

- Linear-L¹ slope on controlled-bias LIBERO-Spatial (local, ~30 min compute; the single highest-value missing experiment).
- CALVIN ABCD on Aalto Triton — real M=4, K=34 (cluster infra needed).
- PH2D → LIBERO cross-embodiment pair (requires task-mapping work).
- Decision: propose a GLS-satisfying or iVAE "positive baseline" method for the paper, or keep it a pure negative-result paper?
