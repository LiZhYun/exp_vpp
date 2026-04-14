# Research Proposal: Videos as Referents, Not Demonstrations

**Status**: Reframed plan after This&That (ICRA 2025) discovery + Path B theorem verification.
**Last updated**: 2026-04-10

## One-Sentence Thesis

When a robot faces an ambiguous instruction, a short video clip acts as a **referent pointer** — identifying WHICH target the instruction refers to — not as a demonstration of HOW to execute the task. This role is distinct from imitation learning, testable via three falsifiable predictions, and economically distinct via selective invocation.

## Problem Anchor

- **Bottom-line problem**: Text instructions in robot manipulation are frequently ambiguous at the instance level (which cup, which bowl, which location). Policies conditioned on text alone fail predictably on these instances.
- **Must-solve bottleneck**: Prior work that conditions on video treats it as a demonstration (imitation target). We claim the video can play a weaker but sufficient role — pure referent identification — and that this role has distinctive signatures.
- **Non-goals**: We are NOT claiming video conditioning is new. We are NOT doing video generation. We are NOT doing general cross-embodiment motion retargeting.
- **Constraints**: Local 4070 12GB dev + cluster for experiments. Wan2.1 as primary video encoder. User-recorded phone videos + LIBERO-Aliased custom benchmark. 3-4 week timeline.

## Related Work Positioning (Honest)

### The closest prior work: This&That (ICRA 2025, Wang et al.)

**What they do**: Use 2D pointing gestures ("this" → point1, "that" → point2) as a deictic referent signal to disambiguate language for robot manipulation. Framing: gesture = referent, language = action. Explicit claim: "gesture alone does not fully define the task; it needs to be interpreted alongside the text prompt."

**What they show**: Deictic text + gesture → 87.5% success, language alone → 25% on ambiguous pick tasks.

**What they do NOT do**:
1. Use video clips as the referent modality (they use 2 static points)
2. Run a controlled experiment showing gesture gives ZERO benefit on unambiguous text (only notes this in passing)
3. Vary distractor count k and show monotonic scaling
4. Test whether the referent signal is modality-invariant (pointing vs video vs static highlight)

**Our extension**: We take their conceptual frame ("visual reference disambiguates") and extend to video clips, then test three falsifiable predictions that distinguish the referent hypothesis from the demonstration hypothesis. This&That established the frame; we provide the test battery.

### Secondary neighbors

- **Vid2Robot (RSS 2024)**: Video-only conditioning, fixed 16 frames, no length or embodiment-variant ablation. Tests human-vs-robot RGB video, finds embodiment does matter (weak form contradiction of our P2). Different because: treats video as full demonstration.
- **Gen2Act (NeurIPS 2024)**: Generates human video from text, uses as task spec. Different because: full demonstration framing, no ambiguity control.
- **DeL-TaCo (ICLR 2023)**: Robot demo + text, always-on concat, same-embodiment, qualitative ambiguity discussion. Different because: always-on, no adaptive gating, no falsifiable predictions.
- **AmbResVLM (IROS 2025)**: Binary VLM classifier gates dialog clarification. Different because: dialog not video, binary not continuous, no scaling curve.
- **CodeDiffuser (RSS 2025)**: VLM generates 3D attention maps, benchmark with combinatorial options. Different because: VLM attention not video, always-on, no referent-vs-demonstration separation.

### Claim

We are **not the first to condition on video**, **not the first to frame this as disambiguation**, **not the first to use a gated policy**. We ARE the first to:
1. Posit the referent-vs-demonstration dichotomy explicitly
2. Provide three falsifiable signatures that distinguish the two roles
3. Extend visual-referent disambiguation from 2D points (This&That) to video clips
4. Verify the Gini-impurity-based scaling theorem both analytically and empirically
5. Build a continuous-aliasing benchmark that parametrizes ambiguity with distractor count

## Theorem (Verified in Path B)

Under L2 action loss and regular simplex action prototypes with pairwise distance Δ:

$$\mathcal{L}_T^* = \frac{\Delta^2}{2}\left(1 - \sum_z p(z | t, s)^2\right)$$

$$\mathrm{Gain}(t, s) = \frac{\Delta^2}{2}\left(\mathbb{E}_v\left[\sum_z p(z | t, s, v)^2\right] - \sum_z p(z | t, s)^2\right)$$

**Corollary** (N-way uniform aliasing, fully informative video):
$$\mathrm{Gain} = \frac{\Delta^2}{2}\left(1 - \frac{1}{N}\right)$$

**Empirical verification** (`synthetic_bayes_test/`): Max error 0.0016 across 16 (N, η) combinations; Gini prediction exact across 6 non-uniform posteriors including the Shannon counterexample [0.01, 0.99, 0, 0].

**Honest limits of the theorem**:
- It's a Bayes risk decomposition — a corollary of law of total variance, not a deep result.
- L2 loss is not closed-loop task success; for discrete aliasing the Bayes-optimal text policy (mean of prototypes) points between targets and is physically nonsensical.
- Δ = 0 (tasks diverge only later) gives vacuous bound.
- Real learned policies have excess risk on top.

**The theorem's role**: provide a clean predictive quantity (Gini impurity) that a probe can target, not "prove" the method works.

## Three Falsifiable Predictions (The Paper's Signature)

### P1: Prefix Sufficiency
**Claim**: A short video prefix (1-2 sec showing only reach-toward-target) works as well as the full video demonstration for downstream robot policy success.

**Why this tests the referent hypothesis**: If prefix works, the video is functioning as "pointing at the target" not "showing how to manipulate." The execution portion (lift, move, place) is irrelevant.

**Test**: Ablation over prefix length ∈ {1s, 3s, 5s, full}. Primary metric: task success rate.

**Expected (if referent hypothesis)**: Flat curve across prefix lengths ≥1s.
**Expected (if demonstration hypothesis)**: Monotonic improvement with length, plateau at full video.

**Novelty status**: NOVEL. No prior work ablates video conditioning length for this question.

### P2: Embodiment Irrelevance (Strong Form)
**Claim**: Videos from qualitatively different embodiments — real human hand, synthetic pointer overlay, static image with target highlighted — give comparable benefit to the robot policy.

**Why this tests the referent hypothesis**: If the referent is all that matters, any signal that identifies the target should work. Motion, embodiment appearance, and trajectory should be irrelevant.

**Test**: Three conditioning variants per (N, z):
1. Real human hand video (phone recording)
2. Synthetic pointer overlay (generated from scene + target position)
3. Static image with colored highlight on target

**Expected (if referent hypothesis)**: All three give similar benefit.
**Expected (if demonstration hypothesis)**: Real human hand > synthetic > static (motion and embodiment matter).

**Novelty status**: NOVEL in the strong form. Vid2Robot tested human-vs-robot RGB only (weak form, and found embodiment DOES matter). We test the strong form with qualitatively abstracted variants.

### P3: Conditional Usefulness (Monotonic in Ambiguity)
**Claim**: Video conditioning provides ZERO benefit when text is unambiguous; benefit grows monotonically with ambiguity (Gini impurity of task posterior).

**Why this tests the referent hypothesis**: If video's only role is referent identification, then when the referent is already specified by text, video should add nothing. This is the causal zero-crossing.

**Test**: 
- Unambiguous control: explicit text ("pick up the leftmost bowl") → video should give ~0 gain
- N=1, 2, 4, 8 curve: gain should grow as $\frac{\Delta^2}{2}(1 - \frac{1}{N})$

**Expected (if referent hypothesis)**: Flat line at 0 for unambiguous, monotonic curve for ambiguous.
**Expected (if auxiliary demonstration hypothesis)**: Video adds motion/affordance information even on unambiguous tasks.

**Novelty status**: PARTIALLY SCOOPED by This&That (they note ambiguity matters but don't run the zero-crossing test). Our differentiators: (a) video clips not points, (b) controlled zero-crossing baseline, (c) monotonicity in N.

### Signature Result Logic

- **All three hold** → strong top-venue paper. "Video is a referent" becomes a demonstrable claim.
- **P1 and P2 hold, P3 partially holds** → still strong. "Video can act as a referent; disambiguation is one role."
- **Only one holds** → incremental paper. We have a new benchmark + an ablation finding.
- **None hold** → negative result. Video is acting as a demonstration, referent framing is wrong. We would need to pivot.

## Method Architecture

```
OFFLINE (once per referent):
  Referent variant (video / synthetic / static):
    → Frozen Wan2.1 DiT block 15 → token features [~512, 1536]
    → Linear projection + 3D position embeddings
    → Sparse Gate MLP (sigmoid + L1 penalty) → gated tokens

GINI PROBE (new component, to be implemented):
  Frozen VLM (CLIP) features of (text, scene image)
    → Probe MLP → estimated p̂(z | t, s)
    → Gini impurity ĝ = 1 - Σ p̂²

ADAPTIVE ROUTER (new component, to be implemented):
  if ĝ < threshold: → text-only path (skip video)
  else: → video-conditioned path (cross-attend to gated tokens)

ONLINE (every policy step):
  Robot camera → DINOv2 → obs tokens
  [if routed to video] → cross-attention to gated referent tokens
  → GCDenoiser diffusion head → action
```

## Benchmark: LIBERO-Aliased

**Built via programmatic BDDL generation** (must be fixed; P0 blocker):
- **Spatial Aliasing**: N ∈ {1, 2, 4, 8} identical `akita_black_bowl` instances
- Ambiguous text: "Pick up the black bowl and place it on the plate"
- Target z varies per episode
- Unambiguous control: "Pick up the leftmost/front/specific bowl"

**Current state**: 15 BDDL files generated, but the problem class name is unregistered → LIBERO doesn't load them. **Must fix before anything else.**

**Metrics**:
- Task success rate (primary, closed-loop)
- Correct-bowl-selected rate (diagnostic)
- Wrong-referent failure rate (proves video is actually used)

## Data Plan

### Real Human Videos (P2 primary variant)
- User records ~70 matched phone videos:
  - N=2: 10 videos (2 z × 5 demos)
  - N=4: 20 videos
  - N=8: 40 videos
- Protocol in `benchmark_design/LIBERO_ALIASED_DESIGN.md` (needs index alignment fix)
- Pilot session: N=2 only (10 videos, 30 min) before committing to full set

### Synthetic Variants (P2 baselines) — NO recording needed
- **Synthetic pointer**: programmatic overlay of a hand shape / arrow on the sim rendered scene at the target position
- **Static highlight**: colored circle on the target bowl in a single frame
- Both generated at runtime from scene images + known target position

### Prefix Extraction (P1 ablation) — NO recording needed
- Cut recorded videos at 1s, 3s, 5s marks → 4 variants per original video

### Held-out videos
- Separate recording session with different lighting/camera angle for generalization test

## Experiments

### Block 1: Scaling Curve (P3 main result)
- Train policy on N ∈ {1, 2, 4, 8}
- Measure text-only success, video-conditioned success, gain
- Expected: gain ≈ $\frac{\Delta^2}{2}(1 - \frac{1}{N})$ (empirical analogue)
- Plot: gain vs log N

### Block 2: Prefix Ablation (P1)
- Fix method, vary conditioning video length ∈ {1s, 3s, 5s, full}
- Expected: flat success rate across lengths ≥ 1s

### Block 3: Embodiment Variant Ablation (P2)
- Fix method, vary conditioning signal: real human video / synthetic pointer / static highlight
- Expected: all three give comparable success

### Block 4: Unambiguous Control (P3 zero-crossing)
- Same scenes, swap text to explicit disambiguation ("pick up the leftmost bowl")
- Expected: video gives ~0 additional gain

### Block 5: Adaptive Router (practical payoff)
- Train Gini probe, learn routing threshold
- Compare: always-on video / text-only / adaptive router
- Expected: router matches always-on at ~50% video cost

### Block 6: DeL-TaCo / CodeDiffuser / AmbResVLM comparison
- Port their methods to LIBERO-Aliased (or closest analog)
- Ours should Pareto-dominate on the specific ambiguity axis

## Implementation Blockers (from last review, still OPEN)

### P0 — Must fix before ANY recording or further experiments

1. **LIBERO BDDL problem name**: My generator outputs `LIBERO_Aliased_N{N}_z{z}` but LIBERO dispatches by registered problem classes. Must rename to `LIBERO_Tabletop_Manipulation` and verify `OffScreenRenderEnv` actually loads them.

2. **Index alignment**: Generator uses column-major `grid_positions()`, recording protocol says row-major. Must unify and produce a visual diagram showing the canonical index.

3. **Missing scripts**: `tools/extract_human_video_features.py` is referenced in protocol but doesn't exist. Must implement.

4. **Gini probe + adaptive router**: The proposal claims these as core novelty but they're prose-only. Must implement and test.

5. **Stale tests**: `test_demo_goal_smoke.py` and `test_e2e_sanity.py` target dead API. Must update.

### P1 — Implementation refinement

6. Save real (frame, height, width) positions from Wan extractor (currently discarded)
7. Implement synthetic pointer and static highlight variant generators (new)
8. Implement prefix extraction script (new)
9. Port DeL-TaCo as baseline

## Timeline (Realistic)

| Phase | Duration | Deliverable |
|-------|----------|-------------|
| Fix P0 blockers | 3 days | BDDL loads, generator=protocol alignment, extraction scripts, probe+router code |
| Render preview scenes | 0.5 day | User can see what scenes look like |
| Pilot recording (N=2, 30 min) | 0.5 day | 10 phone videos, validation that protocol is sound |
| Full recording (N=4, N=8) | 1 day | ~60 more phone videos |
| Generate synthetic variants | 0.5 day | Automated scripts produce pointer/highlight variants |
| Train scaling curve | 1 week | Block 1 results |
| Run P1, P2, P3 ablations | 1 week | Blocks 2, 3, 4 |
| Run router experiment | 3 days | Block 5 |
| Port baselines | 3 days | Block 6 |
| Writing | 1 week | Draft |

**Total: 4-5 weeks**

## Realistic Outcome Estimate

- **All three predictions hold** (P1 flat prefix, P2 all embodiments equivalent, P3 zero-crossing + monotonic): 8-9/10 paper. Distinctive contribution. Top venue viable.
- **P1 and P2 hold, P3 partial**: 7-8/10 paper. Still distinctive. Second-tier venue or workshop.
- **Only one holds**: 6-7/10 paper. Benchmark + ablation finding. Workshop.
- **None hold**: Negative result paper about why video is NOT a pure referent. Still publishable but different framing.

The risk is now **empirical, not conceptual**. That's the right kind of risk.

## Explicit Honesty

**What we're claiming as novel**:
- Referent-vs-demonstration dichotomy as an explicit testable framing
- Three falsifiable signatures as a test battery
- LIBERO-Aliased continuous-ambiguity benchmark
- Video-clip extension of This&That's point-based disambiguation
- Gini probe + adaptive router (if implemented and shown to Pareto-dominate)

**What we're NOT claiming as novel**:
- Video as task specification (BC-Z, Vid2Robot, Gen2Act, R+X, etc.)
- "Visual reference disambiguates" as a concept (This&That)
- Ambiguity-gated robot policy (AmbResVLM, DeL-TaCo concept)
- Adaptive conditioning (SDP, MoE approaches)
- Sparse gated tokens in a generic sense

**What we're extending**:
- This&That's 2D-point framing to video clips
- DeL-TaCo's always-on joint conditioning to adaptive routing
- AmbResVLM's binary classifier to continuous probe
- CodeDiffuser's combinatorial ambiguity to referential aliasing
