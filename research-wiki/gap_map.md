# Gap Map

*Updated 2026-04-11 after idea-discovery pipeline on interactive multimodal hint routing. Old G1-G5 (cross-embodiment) preserved but superseded by the new thesis.*

## Active gaps (current thesis: interactive multimodal hint routing + referent-vs-demonstration)

| ID | Gap | Status | Linked Ideas | Linked Papers |
|----|-----|--------|-------------|---------------|
| G6 | Uncertainty-triggered multimodal hint routing in a VLA / diffusion-policy backbone (no existing work combines ask-gating with modality selection) | unresolved | idea:slotask, idea:factorask | paper:ask_to_clarify2025, paper:park2023_clara, paper:chisari2025_ambresvlm, paper:ask_before_you_act2025, paper:he2025_ucff |
| G7 | Slot-type to hint-modality affordance mapping for active robot clarification (no taxonomy maps ambiguity types to optimal non-text hint modalities) | unresolved | idea:slotask, idea:factorask | paper:park2023_clara, paper:wang2025_thisandthat, paper:rovi2025, paper:vca2026 |
| G8 | Cost-calibrated clarification Pareto curves in robot manipulation (no published Pareto analysis over hint modalities by user effort) | unresolved | idea:slotask, idea:infogain_router | paper:he2025_ucff, paper:ren2023_knowno |
| G9 | Ambiguity / slot type classification over (text, scene) in cluttered manipulation scenes (CLARA does binary, AmbResVLM does binary, none do typed classification for routing) | unresolved | idea:slotask | paper:park2023_clara, paper:chisari2025_ambresvlm, paper:liang2024_introplan |
| G10 | Continuous-ambiguity aliased benchmarks for robot manipulation (existing benchmarks mostly test distinct objects; need parameterized N-way aliased setups) | partial | idea:referent_not_demo, idea:slotask | paper:wang2025_thisandthat, paper:yin2025_codediffuser |
| G11 | Referent-vs-demonstration role distinction for video hints (no published falsifiable test battery for "is video a pointer or a demonstration?") | unresolved | idea:referent_not_demo | paper:wang2025_thisandthat |

## Active gaps (ICML 2027 transfer-identifiability thesis — parallel track)

| ID | Gap | Status | Linked Claims | Linked Experiments |
|----|-----|--------|--------------|--------------------|
| G12 | Empirical demonstration of $\varepsilon_T \ge \Delta/2$ slope on real Wan-feature data with swept, controlled Δ (synthetic-bias splits on LIBERO or real multi-env like CALVIN) | unresolved | claim:C5, claim:C6 | (not yet) |
| G13 | Real cross-embodiment (human video → robot) pairing that permits computing Δ and testing lower bound under distribution shift | unresolved | claim:C5 | (PH2D + LIBERO mapping TBD) |
| G14 | GLS-satisfying or iVAE-based baseline that provably avoids the marginal-invariance ceiling in a robot setting — "positive" counterpart to the lower bound | unresolved | claim:C5 (would complement) | (none yet) |
| G15 | Upper-bound theorem matching our lower bound (Option A/B from strategic decision) — 5 deferred lemmas listed in `refine-logs/theorem_dev/open_lemmas.md` | acknowledged-open | none | none |

## Superseded gaps (preserved for history — old cross-embodiment project)

| ID | Gap | Status | Notes |
|----|-----|--------|-------|
| G1 | Cross-embodiment transfer from human video without action labels or SE(3) | superseded | Partially addressed by `refine-logs/FINAL_PROPOSAL.md` P2 (embodiment irrelevance) |
| G2 | Disentangling task intent from embodiment appearance in video representations | superseded | Project pivoted away from CLUB+InfoNCE disentanglement framing |
| G3 | Scalable video-only task conditioning for robot policies (no motion capture) | superseded | Subsumed by G6/G10 |
| G4 | Real-robot validation of cross-embodiment video transfer methods | superseded | Still relevant but not the primary thesis |
| G5 | Multi-embodiment generalization beyond single robot platform | superseded | Project scope narrowed to LIBERO-Aliased |
