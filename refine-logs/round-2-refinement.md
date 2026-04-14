# Round 2 Refinement

## Problem Anchor
[VERBATIM — preserved]

## Anchor Check
- Original bottleneck: text aliasing → grounded video tokens
- Revised method still addresses it: Yes. Sparse gating + variant pairing sharpen the grounding signal.
- Rejected as drift: None.

## Simplicity Check
- Dominant contribution: Interaction-aware sparse token gating that causally resolves language aliasing.
- Removed: encoder flexibility from main paper (pick one backbone: Wan 2.1).
- Why still smallest adequate: Soft gating replaces hard top-K — same mechanism, properly differentiable.

## Changes Made

### 1. Selector gradient path: soft sparse gating
- **Reviewer said**: "Hard binary top-K is not implementable. State the estimator."
- **Action**: Replace hard top-K with differentiable soft sparse gating:
  - Gate predictor: 2-layer MLP → logits per token → sigmoid → continuous weights ∈ (0,1)
  - Sparsity: L1 penalty on gate values (λ_sparse = 0.01) encourages most gates → 0
  - At inference: threshold at 0.5 for hard selection (or use top-K as post-hoc)
  - During training: soft-weighted tokens flow through cross-attention (fully differentiable)
  - Token contribution: K,V values in cross-attention are multiplied by gate weight — near-zero gates produce near-zero contribution, equivalent to being removed
- **Impact**: Gradient flows from action loss through cross-attention through gate weights to the MLP. No straight-through estimator needed. The gate MLP learns which tokens the policy benefits from.

### 2. Variant-consistent pairing
- **Reviewer said**: "Template-level pairing is too noisy for aliased tasks."
- **Action**: Define pairing at the VARIANT level, not template:
  - Training: each robot episode (e.g., "pick bowl from LEFT") is paired only with human demos of the SAME variant (human picking from left side). Never cross-variant within a batch.
  - Wrong-demo negatives: explicitly defined as opposite-variant demos. "Pick bowl from LEFT" robot episode + "picking from RIGHT" human demo = negative pair. Used only for evaluation (wrong-demo swap test), not training.
  - Data implication: need at least 2 human demos per variant (minimum 12 total for 6 tasks). This is cheap to record.
  
### 3. Commit to one backbone
- **Reviewer said**: "Pick one primary frozen video backbone."
- **Action**: Main paper uses Wan2.1-VACE-1.3B (block 15, timestep 0.5). Alternative backbones (CogVideoX, V-JEPA) are appendix sensitivity analysis only.

## Revised Proposal (FINAL VERSION)

# Interaction-Aware Video Token Gating for Grounded Robot Task Specification

## Problem Anchor
[Same — text is ambiguous about instance-level details; video resolves this]

## Method Thesis
**One-sentence**: A learned sparse token gate over frozen video diffusion features selects interaction-relevant tokens from human demonstration video, providing grounded task specification that causally resolves language aliasing in robot manipulation.

## Core Mechanism

### Architecture
```
OFFLINE (once per human demo):
  Human video (16 frames, 256×256)
    → Frozen Wan2.1 DiT block 15 → raw tokens [~512, 1536]
    → Linear projection (1536→384) + 3D position embeddings
    → Sparse gate MLP (384→1, sigmoid) → gate weights g_i ∈ (0,1)
    → Gated tokens: t_i * g_i for each token
    → Effective ~32-64 non-zero tokens [N_eff, 384]

ONLINE (every policy step):
  Robot camera → DINOv2 → obs tokens [M, 384]

  GCDenoiser with gated cross-attention:
    At each encoder layer (6 layers):
      Q = obs tokens
      K = gated video tokens (t_i * g_i)
      V = gated video tokens (t_i * g_i)
    Action diffusion head → 7D actions
```

### Sparse Gate MLP (the paper's core novel component)
- Input: projected video token [384]
- Architecture: Linear(384, 128) → ReLU → Linear(128, 1) → Sigmoid
- Output: gate weight g_i ∈ (0,1) per token
- Training signal: action loss gradient flows back through cross-attention K,V scaling
- Sparsity: L1(mean(g)) penalty with λ=0.01 encourages selective gating
- At inference: tokens with g_i < 0.5 are dropped (hard threshold, equivalent during soft training)
- Parameters: ~50K (negligible)

### What the gate learns (expected behavior)
- High g: tokens at hand-object contact points, grasp approach vectors, terminal placement locations
- Low g: background, camera ego-motion, human body (embodiment-specific)
- Visualization: gate weights overlaid on video frames should highlight manipulation-relevant regions

### Training Protocol
- **Data**: LIBERO aliased benchmark (6 tasks: 3 templates × 2 variants)
- **Pairing**: Each robot episode paired with human demo of SAME VARIANT (not just template)
- **Loss**: L = L_action (EDM score matching) + λ_sparse * L1(mean(g))
- **No auxiliary losses**: No contrastive, no InfoNCE, no CLUB. Action loss alone teaches the gate.
- **Frozen**: Wan DiT, DINOv2. Trainable: gate MLP, projection, cross-attention, GCDenoiser.
- **Schedule**: 500 epochs, AdamW lr=1e-4, batch 32, cosine decay.

### Human Demo Data Plan
- Record 4 human demos per variant × 6 tasks = 24 egocentric videos
- Each 5-10 seconds, handheld camera, tabletop matching LIBERO objects
- Task variants: e.g., "pick from left" vs "pick from right", "red bowl" vs "blue bowl"
- Wan extraction: ~30 minutes

## Claim-Driven Validation

### Claim 1 (MAIN): Video tokens causally resolve language aliasing
| Condition | Text | Video | Expected Success |
|-----------|------|-------|-----------------|
| Aliased text + matched video | "pick bowl" | correct variant | HIGH |
| Aliased text only | "pick bowl" | none | LOW |
| Disambiguated text | "pick bowl from left" | none | HIGH |
| Aliased text + pooled video | "pick bowl" | mean-pooled | LOW |
| Aliased text + wrong video | "pick bowl" | wrong variant | LOW |

**Causal structure**:
- Row 1 > Row 2: video provides missing information
- Row 1 ≈ Row 3: video ≈ detailed text (captures same info)
- Row 1 > Row 4: detail is in the tokens, not the average
- Row 1 > Row 5: grounding is instance-specific, not generic

### Claim 2: Learned gating > uniform selection
| Selection | Expected |
|-----------|----------|
| Learned sparse gate | Best |
| Random K tokens | Moderate |
| All tokens (no gating) | Moderate-Low (attention diluted) |
| Single vector (mean pool) | Low (collapsed) |

### Ablation: Token budget K
| K | Expected |
|---|----------|
| 16 | Good (focused) |
| 32 | Best (sweet spot) |
| 64 | Good (slightly diluted) |
| 128 | Moderate (too many) |

## Novelty Argument
**Closest**: mimic-video (video features → action, text task spec), Gen2Act (video task spec, generates video), Octo (multi-modal tokens, no video demo).
**Ours**: First learned sparse gating over frozen video tokens for cross-embodiment grounded task specification. The gate is the mechanism; the causal aliasing evaluation is the evidence.

## Compute
- Feature extraction: ~2 GPU-hours (local)
- Training per config: ~4 GPU-hours (cluster)
- Full suite (10 configs × 5 seeds): ~200 GPU-hours
- Timeline: 2-3 weeks
