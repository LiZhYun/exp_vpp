# Experiment Plan

**Problem**: Text instructions are ambiguous about instance-level manipulation details. Human video resolves this.
**Method Thesis**: Learned sparse token gate over frozen video diffusion features provides grounded task specification that causally resolves language aliasing.
**Date**: 2026-04-09

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|-------|----------------|-----------------------------|---------------|
| C1: Video causally resolves aliasing | Core thesis — video > text BECAUSE of grounding | 5-row causal table: matched video >> ambiguous text, ≈ detailed text, >> pooled, >> wrong-demo | B1, B3 |
| C2: Learned gating > uniform | Paper identity — sparse gate IS the method | Gated > random > all > single-vector | B2 |
| Anti: Not just extra signal | Prevents "obvious extra modality" dismissal | Pooled video ≈ no video (grounding destroyed), wrong video ≈ no video (wrong instance) | B1 |

## Paper Storyline
- **Main paper must prove**: C1 (causal table) + C2 (gating ablation) + gate visualization
- **Appendix can support**: Token budget sweep, Wan layer selection, backbone sensitivity, held-out demo breakdown per task
- **Experiments cut**: Multi-embodiment generalization (not enough morphologies yet), real-robot evaluation (future work), disentanglement metrics (dropped from method)

## Experiment Blocks

### Block 1: Causal Aliasing Table (MAIN RESULT)
- **Claim tested**: C1 — video tokens causally resolve language aliasing
- **Why**: This is the entire paper. If this table doesn't show the right pattern, nothing else matters.
- **Dataset**: LIBERO Aliased Benchmark (custom, 6 tasks = 3 templates × 2 variants)
- **Compared systems**:
  | Row | Method | Text Input | Video Input | What It Tests |
  |-----|--------|-----------|-------------|---------------|
  | A | Ours (full) | ambiguous | matched variant gated tokens | Full method |
  | B | Text-only | ambiguous | none (zero tokens) | Aliasing failure |
  | C | Oracle text | disambiguated | none | Text can work IF specific |
  | D | Pooled video | ambiguous | mean-pooled single vector | Detail destroyed |
  | E | Wrong video | ambiguous | wrong variant tokens | Wrong grounding |
- **Metrics**: Task success rate (primary), action MSE (secondary)
- **Setup**: 500 epochs, batch 32, 3 seeds, 20 eval episodes per task per seed
- **Success criterion**: Row A > B by ≥15 percentage points. Row A ≈ C (within 10pp). Row D ≈ B. Row E ≈ B.
- **Failure interpretation**: If A ≈ B, the video tokens don't help. If A >> C, video adds beyond what any text can express. If D >> B, pooling preserves enough detail (undermines token argument).
- **Table target**: Table 1 (main result)
- **Priority**: MUST-RUN

### Block 2: Gating Ablation (NOVELTY ISOLATION)
- **Claim tested**: C2 — learned sparse gating matters
- **Why**: Proves the gate is doing something meaningful, not just "more tokens"
- **Dataset**: Same aliased benchmark
- **Compared systems**:
  | Variant | Token Selection | Expected |
  |---------|----------------|----------|
  | Learned gate (ours) | Sparse soft weighting | Best |
  | Random K=64 | Random subset, no learning | Moderate |
  | All tokens (no gate) | All 512 tokens, uniform weight | Moderate-Low |
  | Single vector | Mean-pool to 1 token | Low |
- **Metrics**: Task success rate
- **Setup**: Same training config, 3 seeds
- **Success criterion**: Learned > Random ≥ All > Single. Clear ordering.
- **Failure interpretation**: If All ≈ Learned, the gate isn't needed (simpler method wins). If Random ≈ Learned, the LEARNING isn't needed (any subset works).
- **Table target**: Table 2
- **Priority**: MUST-RUN

### Block 3: Held-Out Demo Generalization
- **Claim tested**: Grounding transfers to unseen human demos (not memorized)
- **Why**: Reviewers will ask if the policy memorizes specific demo identities
- **Dataset**: Same benchmark, split 4 train + 2 held-out demos per variant
- **Compared**: Train demos vs held-out demos (same method)
- **Metrics**: Success rate gap (train-demo vs held-out-demo)
- **Success criterion**: Gap < 10 percentage points
- **Failure interpretation**: Large gap → memorization, not generalizable grounding
- **Table target**: Table 3 or merged into Table 1
- **Priority**: MUST-RUN

### Block 4: Gate Visualization
- **Claim tested**: Gate weights localize task-relevant regions
- **Why**: Interpretability + visual evidence of what the gate learns
- **Setup**: Overlay gate weights on video frames for 3-4 example tasks
- **Expected**: High weights near hand-object interaction, low elsewhere
- **Caveat**: Only claim "interaction-aware" if visualizations clearly support it
- **Figure target**: Figure 3
- **Priority**: MUST-RUN

### Block 5: Token Budget Sweep (APPENDIX)
- **Claim tested**: Method is robust to token count
- **Compared**: K ∈ {16, 32, 64, 128, 256}
- **Expected**: Sweet spot around 32-64, graceful degradation
- **Table target**: Appendix Table A1
- **Priority**: NICE-TO-HAVE

## Run Order and Milestones

| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|-----------|------|------|---------------|------|------|
| M0: Implement | New architecture + aliased benchmark + human demos | Code only | Architecture compiles, forward/backward works | 2 days | Medium: cross-attn integration with GCDenoiser |
| M1: Sanity | Overfit 1 task, 1 seed, verify loss decreases + nonzero success | R001-R002 | Loss < 0.05 after 500 epochs on 1 task | 4 GPU-hrs | High: base policy may not work with DINOv2 obs |
| M2: Baseline | Train text-only baseline (Row B), verify it works | R003-R004 | Nonzero success on non-aliased tasks | 4 GPU-hrs | Medium |
| M3: Main result | Full causal table (Block 1), 3 seeds | R005-R019 | C1 pattern holds | 30 GPU-hrs | High: the core bet |
| M4: Ablations | Gating ablation (Block 2) + held-out (Block 3) | R020-R031 | C2 pattern holds | 20 GPU-hrs | Low if M3 works |
| M5: Polish | Visualizations (Block 4) + token sweep (Block 5) | R032-R037 | Figures look reasonable | 5 GPU-hrs | Low |

**Total**: ~63 GPU-hours, ~2-3 weeks

### Critical Path
```
M0 (implement)
  ↓
M1 (sanity — STOP if base policy doesn't learn)
  ↓
M2 (baseline — STOP if text-only already solves aliased tasks)
  ↓
M3 (main result — the paper lives or dies here)
  ↓
M4 (ablations) + M5 (polish) — in parallel
```

### M0: Implementation Tasks (DETAILED)

| Task | Description | Est. Time | Dependency |
|------|-------------|-----------|------------|
| M0.1 | Implement SparseGatedTokenConditioner module | 4 hrs | None |
| M0.2 | Modify GCDenoiser to accept cross-attention from video tokens | 4 hrs | M0.1 |
| M0.3 | Create LIBERO aliased benchmark (modify task configs) | 4 hrs | None |
| M0.4 | Record 36 human demo videos | 2 hrs | M0.3 (need to know tasks) |
| M0.5 | Extract Wan features from human demos | 1 hr | M0.4 |
| M0.6 | Build variant-consistent data loader | 2 hrs | M0.3, M0.5 |
| M0.7 | Update training script for new architecture | 2 hrs | M0.1, M0.2, M0.6 |
| M0.8 | End-to-end smoke test (1 batch forward+backward) | 1 hr | M0.7 |

**M0.1 and M0.3 can run in parallel.**

### M1: Sanity Check Protocol

| Run | Config | Expected | Decision |
|-----|--------|----------|----------|
| R001 | 1 task, 1 variant, 500 epochs, gated tokens | Train loss → 0, val success > 0% | If success=0% → debug obs/action pipeline |
| R002 | Same but with robot-demo tokens (not human) | Higher success than R001 | If robot-demo also fails → base policy broken |

### M3: Main Result Runs

| Run | Row | Text | Video | Seeds |
|-----|-----|------|-------|-------|
| R005-R007 | A: Full method | ambiguous | matched gated | 3 |
| R008-R010 | B: Text-only | ambiguous | none | 3 |
| R011-R013 | C: Oracle text | disambiguated | none | 3 |
| R014-R016 | D: Pooled video | ambiguous | mean-pooled | 3 |
| R017-R019 | E: Wrong video | ambiguous | wrong variant | 3 |

## Compute and Data Budget
- **GPU-hours**: ~63 total (local dev: ~10, cluster: ~53)
- **Human demo recording**: ~2 hours (36 videos × 3 min each including setup)
- **Wan extraction**: ~1 hour (36 videos)
- **Biggest bottleneck**: M0 implementation (~2 days) then M3 main results (~1 week)

## Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Base policy doesn't learn with DINOv2 obs | Medium | Fatal | M1 catches this early. Fallback: add proprioception, increase epochs, or use SVD obs |
| Text-only baseline already solves aliased tasks | Low | Fatal for thesis | M2 catches this. Redesign aliasing to be harder if needed |
| Video tokens don't help beyond pooled | Medium | Paper-killing | Investigate: wrong Wan layer? Positions lost? Gate collapsed? Try different extraction recipe |
| 36 human demos not enough | Medium | Weakens generalization claim | Record more (cheap), add temporal augmentation |
| LIBERO aliased benchmark too easy | Low | Weakens thesis | Add more aliasing variants, harder tasks |

## Final Checklist
- [ ] Main paper Table 1 (causal aliasing) covered by Block 1
- [ ] Main paper Table 2 (gating ablation) covered by Block 2
- [ ] Generalization to held-out demos covered by Block 3
- [ ] Gate visualization covered by Block 4
- [ ] Novelty isolated (Block 2 proves gate matters)
- [ ] Simplicity defended (no extra losses, no disentanglement needed)
- [ ] Anti-claim ruled out (pooled + wrong-demo controls)
- [ ] Nice-to-have runs separated (Block 5 = appendix)
