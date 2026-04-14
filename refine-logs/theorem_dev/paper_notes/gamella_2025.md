---
paper: Gamella, Bing, Runge 2025
title: Sanity Checking Causal Representation Learning on a Simple Real-World System
authors: Juan L. Gamella, Simon Bing, Jakob Runge
affiliation: ETH Zurich; TU Berlin; ScaDS.AI Dresden/Leipzig / TU Dresden
arxiv: https://arxiv.org/abs/2502.20099
pdf_v2: https://arxiv.org/pdf/2502.20099v2
code: https://github.com/simonbing/CRLSanityCheck
datasets: https://github.com/juangamella/causal-chamber (dataset: lt_crl_benchmark_v1)
venue: ICML 2025
verified: yes  (full PDF extracted via pdftotext; Sections 1–4, all three method results, Appendices A–C read line-by-line)
local_text_dump: /tmp/gamella/paper.txt
---

# Gamella 2025 — Sanity Checking Causal Representation Learning on a Simple Real-World System

## Summary in 3 sentences

Gamella, Bing, and Runge build a "light tunnel" — a controlled optical chamber whose known control inputs (R, G, B, θ1, θ2) serve as ground-truth causal factors and whose image/sensor outputs constitute the observed mixing — and then evaluate three representative CRL methods (Contrastive CRL / Buchholz 2023; Multi-view CRL / Yao et al. 2024c; CITRIS / Lippe et al. 2022) on data where the mixing-function assumptions of these methods hold by construction and where a supervised MLP recovers the latents near-perfectly (R² ≈ 0.976). All three methods fail catastrophically on the real data, and critically two of the three (Multi-view CRL and CITRIS) *also fail* on a deterministic synthetic ablation that strips all the noise from the real data-generating process, leaving only CCRL as a method whose failure can be cleanly attributed to the noisy / stochastic mixing. The authors conclude that the gap between theoretical identifiability and empirical performance is not primarily a theorem-gap — the theory is "already quite advanced" — but a reproducibility/engineering gap driven by fragile architectures, preprocessing dependence, and assumption violations (deterministic mixing, additive noise, ICA-style latent independence) that silently break in any real physical system.

## The experimental setup

### Physical apparatus

The test system is a **light tunnel** — an elongated chamber with a controllable light source, two linear polarizers mounted on rotating frames, a camera, and multiple sensors. Introduced earlier in Gamella, Peters, Bühlmann (Nature Machine Intelligence 2025), this paper uses the same physical system as a CRL testbed.

**Control inputs (ground-truth causal factors, N=5):**
- `R, G, B ∈ {0, …, 255}` — the brightness setting of the red, green, and blue LEDs (integer, 8-bit)
- `θ1, θ2 ∈ [−90, 90]°` — the position of the two linear polarizers
- So the latent space is `z = (R, G, B, θ1, θ2) ∈ R^5`.

**Outputs (observations):**
- `Ĩm` — the image captured by the camera. Dimension is not stated explicitly in the main text but appears to be 64×64×3 from the supervised MLP architecture (Linear((3·64·64) × 64)), Table 6.
- `Ĩ1, Ĩ2, Ĩ3` — uncalibrated infrared light-intensity measurements at three positions (before, between, and after the polarizers relative to the light source)
- `Ṽ1, Ṽ2, Ṽ3` — corresponding visible-light intensity measurements
- `C̃` — electrical current drawn by the light source
- `θ̃1, θ̃2` — noisy voltage-read-out measurements of the polarizer angles

The physics is well-understood and documented: the sensor response to (R, G, B) is approximately linear (modulo camera overexposure), the polarizer dimming follows Malus' law (factor `cos²(θ1 − θ2)`), and the dependence of the angle sensors on the polarizer positions is affine (R² = 1.00 for both angle sensors in their own calibration, cf. Figure 11 p. 21).

### Ground truth and sanity check

Because the authors control the experimental inputs, they have perfect ground truth for `(R, G, B, θ1, θ2)`. A standalone supervised sanity check (Appendix B, Table 5, p. 18) trains a tiny MLP (5 fully-connected layers, Table 6) with mean-squared error on `5000` training images and evaluates on `500` test images, achieving **R² = 0.976** on the CCRL/Multiview CRL dataset and **R² = 0.914** on the CITRIS dataset. Quote: "the latent variables do indeed leave a detectable trace in the data." This directly rules out "the information is not in the data" as an explanation for the unsupervised failures.

### Data sizes

- **CCRL / Multiview CRL dataset**: 60K observations, split 80/10/10. For CCRL, this decomposes as 10K per environment across 6 environments (observational + 5 single-node interventions). For Multiview CRL, all 60K are pooled.
- **CITRIS dataset**: A 100K-length time series (train 80K / val 10K / test 10K) plus an additional 1K-sample dataset with latents sampled uniformly at random for final metric computation.
- **Compute**: ~100 A100 GPU-hours total.

### The synthetic ablation (the key second experiment)

For every method, the authors also run a **deterministic synthetic ablation** (Appendix C) where the real light-tunnel data-generating process is replaced by:
1. A mechanistic simulator for sensor readings, derived from first principles + datasheets (Malus' law, inverse-square law, linear photodiode response). Observed R² between real and synthetic sensor measurements: **0.86–1.00** across all sensors (Figure 11).
2. A simple 4-layer MLP decoder (Table 9) trained on 108,900 images to produce synthetic camera output from `(R, G, B, θ1, θ2)` via MSE. The simulator is deterministic and noise-free.

The synthetic ablation preserves the assumption structure of the real data but strips the real-world noise, stochasticity, and subtle artifacts (chromatic aberration, polarizer-frame reflections, 2 kHz LED flicker, sensor photon noise, etc.). Together, these give a clean 2×2 matrix: {real, synth} × {CCRL, Multiview, CITRIS}.

## The assumptions being tested

The paper is *explicit* that only the assumptions about the **mixing function** can be evaluated with this testbed. The latent causal SCM is synthetic (the authors sample `z` from whatever distribution each method requires), so assumptions on the latent SCM structure — intervention availability, graph structure, faithfulness — are satisfied by construction, not tested.

### Assumptions the light tunnel satisfies by construction

| Assumption | How satisfied |
|---|---|
| Different inputs → different observations (injective mixing) | Physical system is near-deterministic given inputs; authors state "Different inputs always result in different images" (p. 3) |
| Low-dimensional latents (N = 5) | True by construction — the 5 control inputs are the only causal factors |
| Physics is simple / approximately smooth | Linear response + Malus' law; a simple MLP achieves visually convincing reconstructions (Figure 2 E/F) |
| Latent independence / graph structure | Satisfied *by sampling* (the authors choose a linear SCM with additive Gaussian noise for CCRL/Multiview; a temporal DBN for CITRIS) |
| Intervention targets are known (single-node, hard/soft) | True — the authors directly set variables in software |
| Diffeomorphic view-specific mixing (for Multiview CRL) | Each view = a deterministic physical transducer of a known subset of inputs |
| Temporal Markov + known intervention targets (for CITRIS) | Satisfied by construction of the temporal process |

### Assumptions potentially violated despite the design

| Assumption | Why violated |
|---|---|
| **Deterministic mixing function** (required by CCRL's implementation, Buchholz et al. 2023 Asm. 1; implicit in many other methods) | Real mixing is stochastic: LED 2 kHz flicker, camera photon noise, sensor noise. The paper states: "the 'mixing function' of the light tunnel is not a deterministic process. Furthermore, this stochasticity is not captured by an additive noise model." (p. 4) |
| **Additive noise model** (relaxation used in some theorems) | The noise is multiplicative / position-dependent: sensor noise and LED flicker interact with polarizer positions θ1, θ2 in a complex, non-additive way. |
| **Smoothness of latents → observables at all relevant scales** | Chromatic aberration, polarizer-frame reflections, camera on-board processing introduce subtle non-smooth artifacts (p. 3). |
| **MCC applicable to entangled latents** | CCRL and similar methods assume element-wise identifiability up to permutation, but Buchholz 2023 also allows a linear mix; however the MCC metric still requires the found representation to correlate with individual factors. |
| **Zero-mean noise in SCM** | CCRL specifically required the noise terms of the underlying SCM to have mean zero — "non-zero mean led to the failure of the method" (Appendix A.1.2, p. 13). This is an informal assumption not stated in the original paper but uncovered empirically here. |

## Methods tested

The authors explicitly select **one representative method from each of three major CRL approach families** and use the authors' own code ("original implementations as much as possible"). All three are from ICML/NeurIPS/ICLR 2022–2024.

### 1. Contrastive CRL (CCRL) — Buchholz, Rajendran, Rosenfeld, Aragam, Schölkopf, Ravikumar, NeurIPS 2023

- **Paper**: "Learning linear causal representations from interventions under general nonlinear mixing" (NeurIPS 2023)
- **Family**: Interventional CRL, single-node interventions per variable
- **Assumptions**:
  - Latent SCM is linear with additive Gaussian noise (Asm. 2)
  - Mixing function is nonlinear but **deterministic** (Asm. 1)
  - One single-node intervention per latent variable (Asm. 3); interventions shift the mean
- **Identifiability guarantee**: Recover latents up to a linear transformation + graph recovery (Theorem 1). The authors mention that in principle it extends to stochastic mixing with additive noise, but the actual experiments and implementation assume deterministic mixing.
- **Data for this method**: Authors sample `z = (R, G, B, θ1, θ2)` from a linear SCM with additive zero-mean Gaussian noise (`Unif[0.01, 0.02]` variance); interventions shift the mean by `η ~ Unif[1, 2]`; 10K samples per environment × 6 environments = 60K total.
- **Metrics**: MCC (mean correlation coefficient, Hyvärinen–Morioka 2016) for latents; Structural Hamming Distance (SHD) for graph.
- **Result on REAL**: `MCC = 0.285 ± 0.054`, `SHD = 7.60 ± 0.89` (5 seeds). Graph recovery is essentially random — each random initialization returns a vastly different latent graph (Figure 3 right).
- **Result on SYNTH**: `MCC = 0.891 ± 0.005`, `SHD = 2.00 ± 0.00` (5 seeds). Works well, recovers most of the graph.
- **Verdict**: **Fails on real, works on synth**. The only method with a clean pass on the synthetic ablation.

### 2. Multi-view CRL — Yao, Xu, Lachapelle, Magliacane, Taslakian, Martius, von Kügelgen, Locatello, ICLR 2024c

- **Paper**: "Multi-view causal representation learning with partial observability" (ICLR 2024)
- **Family**: Multi-view CRL, assuming access to multiple views each of which is a nonlinear mixture of a subset of latents
- **Assumptions**:
  - Latents have any smooth, continuous, positive-density distribution (Asm. 2.1) — much weaker than CCRL
  - Each view-specific mixing `f_k` is a diffeomorphism
  - Content selection (which latents are shared between views) is known
- **Identifiability guarantee**: **Block-identifiability** (Lachapelle & Lacoste-Julien 2022) of the content block — the intersection of the input index subsets across views — *up to an invertible transformation*. The style block is discarded: "all and only information about [the content block]" (Yao 2024c, Defn. 2.3).
- **Data for this method**: Same 5-latent SCM as CCRL. Views:
  - View 1 = images `Ĩm` (depends on all 5 latents)
  - View 2 = `(C̃, Ĩ1, Ṽ1, Ĩ2, Ṽ2)` (depends only on `R, G, B`)
  - View 3 = `θ̃1` (depends only on `θ1`)
  - View 4 = `θ̃2` (depends only on `θ2`)
  - Pool 60K observational+interventional samples, no explicit interventions needed.
  - **Uses ground-truth content selection** during training (as in the original paper §5.3) — this is a favorable setting.
- **Metrics**: R² of a nonlinear estimator predicting each ground-truth factor from subsets of the learned view-specific encodings. Success = R² ≈ 1 for content latents, much lower for style.
- **Result on REAL**: The R² gap between content and style is small across most view pairs. **Critically**, for view pairs involving views 3 and 4 (angle sensors), the model "fails to disentangle θ1 and θ2". Specifically, panel D of Figure 5 shows that even though view 4 (θ̃2) is **almost perfectly linearly correlated with θ2** (R² = 1.00 on calibration), the learned representation does *not* recover θ2.
- **Result on SYNTH**: "No prominent decrease in performance from the synthetic to the noisy real data." The method fails on both.
- **Verdict**: **Fails on real AND fails on synth.** The failure is not about the noise — it is about the encoder's failure to extract the angle information from the image channel, even though the information is demonstrably present (Appendix B supervised baseline achieves R² = 0.976).
- **Authors' diagnosis for this method**: "Subtlety of the trace of the polarizer angle information (θ1, θ2) in the image data and the model's failure to learn this pattern in the image encoder. Given the fact that image data is captured in distinct red, green and blue channels, it is unsurprising the ground-truth factors (R, G, B) are more easily learned by the image encoder than the polarizer angles." (p. 6)

### 3. CITRIS — Lippe, Magliacane, Löwe, Asano, Cohen, Gavves, ICML 2022

- **Paper**: "CITRIS: Causal identifiability from temporal intervened sequences"
- **Variant used**: CITRIS-VAE
- **Family**: Temporal CRL with known intervention targets
- **Assumptions**:
  - Latents follow a first-order Markov, stationary dynamic Bayesian network without instantaneous causal effects
  - Access to the intervention target at each time step (one-hot vector)
  - Observations = latents + noise (explicit in the theoretical assumptions)
- **Identifiability guarantee**: Multi-dimensional ground-truth factors identifiable under temporal structure + intervention targets.
- **Data for this method**: Authors define a time-evolving SCM (equations on p. 16 of the paper) where R, θ1 follow random walks, G chases R, B chases G, and θ2 tries to match θ1 to maximize the blue/red pixel ratio. At each step, intervene on one of the 5 factors with prob 0.7 (uniform over 5) or on none with prob 0.3. Collect 100K sequential samples + 1K additional samples with uniformly random latents for final evaluation.
- **Important deviation**: The authors drop the **triplet loss** used in the original CITRIS paper for model selection, because it requires ground-truth factor access during training, which the authors consider unrealistic. They replaced the validation loss with the training loss and verified this did not lead to suboptimal model selection (they checked correlation metrics throughout training).
- **Metrics**: Diagonal R² and Spearman's rank correlation coefficient between the learned latent groupings and the ground-truth factors (Lippe et al. 2022 metric). Success = high diagonal, low off-diagonal.
- **Result on REAL**: `R² diag = 0.092 ± 0.056`, `R² sep = 0.620 ± 0.091` (catastrophic failure). Spearman `diag = 0.230 ± 0.058`, `sep = 0.801 ± 0.052`.
- **Result on SYNTH**: `R² diag = 0.120 ± 0.068`, `R² sep = 0.636 ± 0.107`. Spearman `diag = 0.245 ± 0.055`, `sep = 0.809 ± 0.072`. **Essentially the same catastrophic failure as on real data.**
- **Robustness checks tried**: auto-regressive prior without normalizing flows; setting latent dim to ground-truth dim; fixing latent-to-factor assignment; training for 500 vs 250 epochs. **None** improved the final score.
- **Verdict**: **Fails on real AND fails on synth** — the worst case. The authors do not pinpoint the cause: "CITRIS is a complex method with many sub-modules that interact during training. We hypothesize that a failure in one of these modules, such as the encoder struggling to extract information about one of the latents, can compound and drive down the method's performance. … the exact reason for the failure in this setting remains elusive."

## The failure mode

Cataloguing precisely **how** each method fails:

- **CCRL on real data**: MCC drops from 0.89 → 0.28, graph recovery collapses (each seed returns a different graph). Authors attribute this to **noise sensitivity** — CCRL relies on "detecting interventions in the latent space, a sensitive statistical problem for which it may lack power in the case of a noisy mixing process." This is a failure of the deterministic-mixing assumption.

- **Multiview CRL on real AND synth**: Content/style R² gap is small; θ1, θ2 are never disentangled from each other or from the color channels, even though view 3 and view 4 are near-perfect one-to-one functions of θ1 and θ2 respectively. The failure is **not** about noise (no real-vs-synth gap). It is about the **image encoder failing to extract angle information** from the image channel, despite that information being demonstrably present (supervised MLP R² = 0.976).

- **CITRIS on real AND synth**: Both diagonal R² ≈ 0.1, both off-diagonal R² ≈ 0.6. The learned representation does not align at all with the ground-truth factors and does not even separate them pairwise. Authors suggest one module's failure compounds across the whole pipeline.

**Pattern across methods**: Of the three, only CCRL behaves as a "theorem works, implementation choked on real noise" story. Multiview CRL and CITRIS fail on data where **every stated identifiability assumption holds**, which is a much more alarming pattern.

## The diagnosis

The paper does not try to cleanly attribute failures to a single source — that is what makes this threatening. The authors propose several non-exclusive diagnoses:

1. **Assumption violation (CCRL only)**: The deterministic-mixing assumption of CCRL is straightforwardly violated by real sensor noise, and CCRL's empirical recovery on synth but not real is consistent with this. But the paper also notes "this stochasticity is not captured by an additive noise model" (p. 4) — even the relaxed form of CCRL's theory (stochastic mixing with additive noise) would not cover it.

2. **Encoder capacity / architecture failure**: The Multiview CRL failure on the angle sensors is diagnosed as the image encoder's failure to learn the subtle polarizer trace. Given the information is present (supervised probe recovers it), this is an **inductive-bias / optimization mismatch**, not a theorem gap. Quote: "giving us no reason to believe this task to be fundamentally ill-posed" (p. 6).

3. **Reproducibility / implementation fragility**: The paper hammers this point explicitly. Key quotes:
   - "We find that pre-processing steps and implementation decisions—such as network architectures and training procedures—have a drastic effect on the performance of some of the methods. This also highlights a potential difficulty in re-implementing CRL methods to reproduce their results." (p. 4)
   - "Our initial experiments revealed it was crucial that the noise terms of the underlying SCM have mean zero. Attempts with a non-zero mean led to the failure of the method." (Appendix A.1.2, p. 13, about CCRL) — an *undocumented* assumption revealed only through extensive debugging.
   - "performance on this simpler synthetic data was not significantly better than on the real data [except for CCRL]. This highlights a deeper problem, underscoring the fragility of these methods and their dependence on pre-processing steps and other implementation decisions" (p. 8).

4. **Optimization / loss-landscape issue** (authors' speculation for CITRIS): multiple interacting sub-modules (encoder, intervention classifier, prior, flow) can compound failures when one component can't extract a given latent's information.

5. **Reading between the lines**: The pattern — methods that claim identifiability up to some equivalence class but fail to recover anything resembling that class on data where assumptions are structurally satisfied — is consistent with the theorems being **population-level statements whose finite-sample / optimization reality does not track**. The authors do not say this explicitly but it is the natural meta-level takeaway.

## The authors' proposed fix / recommendations

The paper is deliberately not prescriptive on *how* to fix CRL, but Section 4.1 (Outlook) makes two main pleas:

1. **Real-world benchmarks with ground truth**: Don't evaluate CRL only on synthetic data generated by the method's own authors — this is conflict-of-interest data. Use method-agnostic, physically grounded benchmarks (like the light tunnel).

2. **Engineering effort, not more theorems**: Quote (p. 8): "We argue that, in many regards, the theory in the field is already quite advanced and is, therefore, not the only bottleneck. It is equally important to make a real effort to implement and apply the existing theory in a robust, reproducible, and efficient manner. Without pursuing the engineering endeavor to develop actionable algorithms from the existing theory, we cannot hope to know where the true obstacles to application lie."

3. **Publicly release everything**: Full code (`github.com/simonbing/CRLSanityCheck`) and datasets (`causalchamber` package, `lt_crl_benchmark_v1`). They invite the field to submit new methods for evaluation.

4. **Caveat on conclusions**: The paper is explicit that the current testbed **only tests mixing-function assumptions**, not latent-SCM assumptions, because the latent causal structure is set by the experimenter. So their failure result is *strictly stronger* than it would otherwise be — they show methods fail on the part of CRL that is *easiest* to test.

## Empirical results (verbatim)

Consolidating the numerical results in one place:

| Method | Setting | Metric | Real | Synth ablation |
|---|---|---|---|---|
| CCRL | MCC ↑ | 0.285 ± 0.054 | **0.891 ± 0.005** |
| CCRL | SHD ↓ | 7.600 ± 0.894 | **2.000 ± 0.000** |
| Multiview CRL | R² content/style gap | Small (fails to separate θ1, θ2) | Similar (no real-vs-synth gap) |
| CITRIS | R² diag ↑ | 0.092 ± 0.056 | 0.120 ± 0.068 |
| CITRIS | R² sep ↓ | 0.620 ± 0.091 | 0.636 ± 0.107 |
| CITRIS | Spearman diag ↑ | 0.230 ± 0.058 | 0.245 ± 0.055 |
| CITRIS | Spearman sep ↓ | 0.801 ± 0.052 | 0.809 ± 0.072 |
| Supervised MLP (sanity check) | R² test | **0.976** (CCRL/Multiview dataset), **0.914** (CITRIS dataset) | — |

The supervised baseline is the load-bearing number: it proves that the information the CRL methods are supposed to find is cleanly present in the observations and can be linearly decoded with a trivial architecture.

Number of random seeds: 5 for each method. Standard deviations are over seeds.

## Implications for the field

The paper's empirical claim, stated as cleanly as possible:

> **Three identifiability-result-bearing CRL methods, evaluated on a physically simple real-world system where their core mixing-function assumptions hold by construction, all fail to recover the ground-truth factors. Two of the three also fail on a deterministic synthetic ablation of the same system.**

Consequences the authors draw explicitly:
- A method that fails on this simple, tightly-controlled testbed "can be expected to fail in other, more complex, real-world scenarios" (p. 2). The contrapositive does not hold — passing this testbed is necessary, not sufficient.
- The theory-to-application gap in CRL is *not primarily* a theorem gap. It is an engineering gap: architecture choices, preprocessing, undocumented assumptions about hyperparameters, and fragility to implementation details.
- New CRL methods should be sanity-checked against such real benchmarks before their theorems are celebrated.

Consequences they do *not* draw but that follow:
- For any researcher claiming to *use* a CRL identifiability theorem as a building block in a downstream result (e.g., a transfer-learning bound, a policy theorem that assumes an identified representation), the empirical support for "the representation is identified" is now under explicit attack. The default assumption should be that it is *not* identified unless the paper can exhibit a real-world recovery result.

## Relevance to our project

This paper is the biggest empirical threat to Theorem 1. Theorem 1 (as drafted in `theorem_1_sketch.md`) currently has:

- **A1 (Identifiability of task latent T from human data)**: "*Provided by Yao 2024 / Yao 2025 / iVAE under their respective conditions. For now we parameterize by ε*." 
- The identifiability error `ε` is the load-bearing term — if `ε` is not small in practice, the whole theorem's utility collapses, because everything downstream (GLS invariance, Foster's LogLossBC rate, coverage bound) is multiplicatively attenuated by `L · ε`.

**Direct threat: Multi-view CRL (Yao 2024c) is one of the three methods Gamella 2025 tests, and it fails on the light tunnel even with ground-truth content selection**, both on real data and on the deterministic synthetic ablation. This is *the same paper* we cite in A1.

### Does our theorem make assumptions that would be violated by Gamella's setup?

Analyzing each assumption of our draft Theorem 1 against the light tunnel:

| Our assumption | Gamella's test | Effect |
|---|---|---|
| A1: `ẑ_task := g(s)` with `\|g(s) - T\| ≤ ε` | Yao 2024c used as representative method — R² gap between content and style small, θ1/θ2 not disentangled | **ε is empirically large even under favorable conditions.** |
| A1 via Yao 2025 (invariance principle) | Not directly tested by Gamella (no method from Yao 2025 family) | Unknown, but Yao 2025 subsumes Yao 2024c as a special case, so the failure very likely transfers |
| A1 via iVAE | Not tested | Unknown, but iVAE's auxiliary-variable independence assumption is very likely violated by real ego-video |
| A2: `π*(a\|s, T)` does not depend on embodiment | Not tested — our domain is robotics, Gamella's is optics | Not affected by Gamella directly |
| A6: `p_H(ẑ_task \| T) = p_R(ẑ_task \| T)` (GLS cond-invariance) | Not tested by Gamella | Not affected directly, but depends on `ẑ_task` being meaningful to begin with |
| A5: coverage | Not tested | Not affected |

**The critical channel of attack is A1.** If `ẑ_task` is garbage (as Multi-view CRL's θ outputs are garbage on the light tunnel), then:
- Our bound's `C_1 · L · ε` term becomes dominant (ε is large)
- The theorem technically still holds but is vacuous — it just says "if you magically have an identified representation, transfer works; we have no evidence anyone can actually get an identified representation from real-world data"

### Would our proposed method survive their benchmark?

This is the hard question. Our planned method uses:
- **Human ego-video as input** (high-dimensional, real sensor data — directly analogous to Gamella's image channel)
- **Yao 2024 / Yao 2025 framework for identifiability** (exactly one of the methods that failed)
- **Task latent `T`** as the target of identification (analogous to Gamella's angle latents θ1, θ2 — the ones Multiview CRL specifically failed to disentangle)

Concretely, if I port the light tunnel scenario to our setup:
- Our `T` ≈ Gamella's `(θ1, θ2)` (subtle, low-entropy-per-image signal)
- Our ego-video frame ≈ Gamella's `Ĩm` (camera image)
- Our Yao 2024 encoder ≈ Gamella's Yao 2024c encoder
- **Expected outcome**: the encoder learns the high-contrast information (scene appearance, color, lighting) but fails to extract the task latent, exactly as Gamella observed.

The **only degree of freedom** that distinguishes our setting from Gamella's is:
1. **Scale**: we use much larger datasets (Ego-Exo4D, Ego4D) than Gamella's 60K–100K. It is plausible but not proven that more data fixes this.
2. **Inductive biases**: if we use a pretrained video encoder (e.g., VPP's Stable Video Diffusion backbone) instead of training from scratch, we may inherit better features for extracting task-relevant content. Gamella's encoders were trained from scratch on 60K images.
3. **Multi-view nature**: we have paired (ego, exo) or (human, robot) views; Gamella also has multi-view, but only 4 views and no sense of "semantic" shared content.
4. **Auxiliary labels**: our setting often has task IDs, language descriptions, or other auxiliary signal. Gamella explicitly used **ground-truth content selection** for Multiview CRL and still failed.

### What would we need to add to our theorem to make it robust to their failure modes?

Three options, from least to most disruptive:

**Option 1 (minimally disruptive, ≥ viable)**: Replace A1's "ε from theorem" with "ε empirically measured via a supervised probe on held-out task-labeled data". This is the Gamella 2025 move in reverse: instead of pretending the theorem gives us ε, we *measure* it on a small labeled set, and the theorem becomes conditional on the measurement. This is a **conditional-on-identification** theorem. It survives Gamella because it does not rely on theorem-based identification — it is empirically grounded. But it requires labeled task data for validation.

**Option 2 (mid-disruptive)**: Add an explicit **architectural assumption** to A1 that the encoder class can extract the task latent. Make the theorem say "if the encoder class is expressive enough that a supervised probe on task labels achieves `R²_sup`, then the unsupervised/contrastive method loses at most `R²_unsup - R²_sup = Δ` compared to supervised". This is a **representational capacity gap** theorem. It survives Gamella because it explicitly acknowledges that the unsupervised method might achieve less than the supervised upper bound, and it quantifies the gap.

**Option 3 (most disruptive)**: Move to a setting where the latent is less "subtle" than Gamella's angles — e.g., use language-grounded task representations from pretrained VLMs as `ẑ_task` instead of learning from scratch. This sidesteps the identifiability machinery but loses the CRL-theorem connection. The theorem would become about **transfer under a given pretrained representation** rather than **transfer under an identified one**.

### Is this a survivable critique for an ICML paper, or does it kill the direction?

**Survivable but expensive.** My read:

- **Not a killer** because Gamella 2025 does not actually prove that identification is impossible on real data. It proves that specific implementations of specific methods fail on one testbed. The threat is empirical, not mathematical.
- **Expensive** because any ICML reviewer who has read Gamella 2025 will immediately ask "how do you know your ẑ_task is actually identified on ego-video?" and we need an answer. The answer cannot be "Yao 2024c says so" — Yao 2024c is exactly what Gamella tested and it failed.
- **The most damaging specific finding for us** is that Multiview CRL failed to disentangle the *subtle* latents (angles) even though they were linearly readable from the image (R² = 1.00 from a trivial MLP). Our task latent `T` is almost certainly more subtle than Gamella's angles — it is about intent / goal, not a scalar pose parameter. The prior probability that Yao 2024c recovers `T` on real ego-video is, given Gamella, very low.

**Recommended actions**:

1. **Adopt Option 1 (empirical-ε theorem) as the v2 draft of Theorem 1.** The theorem's empirical claim becomes: "conditional on `ẑ_task` achieving R² ≥ τ on a probe, transfer error is bounded by X". We then *measure* the probe R² on a small labeled subset of our data.
2. **Add Gamella 2025 as a directly cited empirical motivator in the paper.** Frame our theorem as "responsive to the Gamella critique: we do not assume identifiability, we measure it".
3. **Run our own sanity check before the theorem** — use a synthetic ablation or a controlled setup analogous to the light tunnel, to show our specific pipeline *does* recover its target latent. If our pipeline fails this check, we must debug before any theorem becomes meaningful.
4. **Do not frame the theorem as "our method is identified by Yao 2024c/2025".** Frame it as "if identification holds, transfer works; we empirically demonstrate identification holds for our specific pipeline on our data".

### Open questions

- Does Yao 2025's invariance-principle framework (which subsumes 30+ identifiability results) specifically address any of the failure modes Gamella 2025 exposes? The Yao 2025 paper postdates some of Yao 2024c but its counterexamples focus on theoretical/population-level pathologies, not practical implementation fragility. We should ask whether Yao 2025 reports real-world recovery experiments — my Yao 2025 notes suggest mostly synthetic evaluation.

- **Does Gamella 2025 test Yao 2025 or any "multi-task / domain-generalization" variant?** No — they only test Yao 2024c (ICLR 2024), not Yao 2025 (ICLR 2025, postdates the submission of Gamella 2025 which was Feb 2025 arxiv). However, Yao 2024c is a special case of the Yao 2025 framework (same authors), so the Yao 2025 framework almost certainly inherits the empirical failure.

- **Is there a follow-up paper by the CRL community responding to Gamella 2025?** Worth a targeted search. If yes, we should read it. If no, the community has not yet replied and Gamella's critique is still hot.

- **Light-tunnel-level benchmarks for video/temporal CRL?** The light tunnel is static and low-dimensional. Our setting needs a video equivalent. Does one exist? If not, our own experiments would need to construct one.

- **How does the Gamella critique interact with our Step 6 lower bound?** Step 6 is about the gap between marginal-invariant and identified representations. If no practical method can achieve identification in the first place, Step 6 is comparing two theoretical objects, neither of which is achievable. The lower bound still serves as a theoretical separation, but its empirical relevance becomes purely about the "identified side" being empirically reachable.

- **Could we use a stronger form of auxiliary supervision** (language labels, goal images) to make identification empirically tractable? If the failure is about the encoder not extracting subtle latents, strong auxiliary signal (e.g., a text description of the task) might fix it. This moves us closer to iVAE's auxiliary-variable framework, which Yao 2025's framework generalizes.
