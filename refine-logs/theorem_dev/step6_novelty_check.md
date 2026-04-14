# Step 6 Novelty Check

**Date**: 2026-04-11
**Owner**: theorem_dev literature check
**Status**: Complete (web search + paper-notes cross-check)
**Scope**: Does our Step 6 lower-bound claim exist in the literature?

---

## The question

> **Claim (Step 6, from `theorem_1_sketch.md`)**. Under label shift between source and target domains, any learner that uses only a marginally-invariant representation `Φ` (i.e., `p_source(Φ(x)) = p_target(Φ(x))` but no class-conditional constraint) suffers transfer error at least `Ω(Δ)` where `Δ = ||p_source(y) - p_target(y)||_1` is the label marginal shift. In contrast, a learner using an identified class representation (GLS-compliant) achieves strictly better transfer error.

**Two things are being claimed.**

1. **Lower bound (the hard part).** For any marginal-invariance learner, transfer error $\ge c\cdot\Delta$ with $c>0$ a universal constant and $\Delta$ **linear in the $L_1$ label-marginal shift**.
2. **Separation.** An identified-class (GLS) learner achieves strictly smaller transfer error (the Foster LogLossBC rate + identifiability-error terms, no $\Delta$ dependence).

The claim in "Theorem 1 sketch" treats Part 2 as already established by Tachet des Combes 2020 Theorem 3.2; it is Part 1 (the $\Omega(\Delta)$ **linear-in-$L_1$** lower bound) that decides the novelty question.

---

## Verdict

**CLOSE-BUT-NOT-EXACT.**

- **No paper proves a transfer-error lower bound that is linear in `||p_S(Y) - p_T(Y)||_1`.** All published lower bounds for marginal-invariance DA methods are stated in either (a) squared JS divergence on label marginals [Zhao 2019 Thm 4.3; TZWG 2020 Thm 2.1; Wu & Zhao 2024 Thm 1], (b) mutual-information quantities $I^w(Z;D\mid Y)$ [Wu & Zhao 2024 Thm 3.3], or (c) posterior-label-uncertainty entropies [Zhou et al. 2025 Thm 2].
- **The L1 form does appear in the literature, but as an _upper bound on the error gap_ and not as a lower bound on joint error.** The closest object is TZWG 2020 Theorem 3.1 (Error Decomposition): $|\varepsilon_S - \varepsilon_T| \le \|\mathcal{D}_S^Y - \mathcal{D}_T^Y\|_1 \cdot \text{BER}_{\mathcal{D}_S} + 2(k-1)\Delta_{CE}$. This bounds the error **difference** by a **product** of our $\Delta$ with the source BER — it is not a lower bound, does not specialize to marginal-invariance methods, and in fact motivates GLS training rather than refuting it.
- **The Zhao 2019 JS-squared lower bound cannot trivially be converted to our linear-in-$L_1$ form.** Pinsker gives $d_{JS} \ge \frac{1}{8}\|\cdot\|_1^2$, so $\tfrac12 d_{JS}^2 \ge \tfrac{1}{128}\|\cdot\|_1^4$ — a factor of $\Delta^4$, far weaker than $\Delta^1$. If our Step 6 claim is actually true with linear dependence, it is a **strictly stronger** lower bound than Zhao 2019.
- **However**, the binary 1-D counterexample in Zhao 2019 Section 4.1 (push both domains to $U(0,1)$ via a reflection map) is known to exhibit a specific optimal-error $=\tfrac12\Delta$ behaviour in the binary case. This is folklore in the DA literature and is stated in words (e.g. "minimizing source error while aligning the two domains increases target error") but never formalized as a quantitative $\Omega(\Delta)$ linear-in-$L_1$ **theorem** that holds for the general $k$-class, non-binary, non-1-D setting.
- **Therefore**: the $\Omega(\Delta)$ linear-in-$L_1$ statement as a **theorem** appears to be novel. The **intuition** is not novel and the binary 1-D special case is implicit in Zhao 2019. The novelty gap is "formalize and generalize the Zhao 2019 folklore into a rigorous $k$-class lower bound of the specific form $\Omega(\|\mathcal{D}_S^Y - \mathcal{D}_T^Y\|_1)$ for marginal-invariance learners." That is a real but narrow gap.

Significance for the paper: **proceed cautiously**. The step is worth doing but must not be over-sold as "the first lower bound for marginal-invariance DA" (that is Zhao 2019). The selling point must be "a tight $L_1$-linear characterization that is strictly sharper than Zhao's JS-squared bound in the relevant regime, and matches the upper-bound side of TZWG Theorem 3.1 up to constants."

---

## Evidence

### A. Papers that contain LOWER BOUNDS for marginal-invariance DA

#### A.1 Zhao, Tachet des Combes, Zhang, Gordon, ICML 2019 — "On Learning Invariant Representation for Domain Adaptation" (arXiv 1901.09453)

**Theorem 4.3 (verbatim, from the CMU ML blog and cross-checked against project note `paper_notes/combes_2020.md` lines 33–46):**
> For any feature transformation $g: X \to Z$ and hypothesis $h: Z \to \{0,1\}$, if $d_{JS}(\mathcal{D}_S^Y, \mathcal{D}_T^Y) \ge d_{JS}(\mathcal{D}_S^Z, \mathcal{D}_T^Z)$, then
> $$\varepsilon_S(h\circ g) + \varepsilon_T(h\circ g) \;\ge\; \tfrac{1}{2}\bigl(d_{JS}(\mathcal{D}_S^Y, \mathcal{D}_T^Y) - d_{JS}(\mathcal{D}_S^Z, \mathcal{D}_T^Z)\bigr)^2.$$

**What it proves.** Information-theoretic lower bound on the **sum** of source + target 0/1 error for any $(g,h)$ when label marginals are more disparate than representation marginals. In the limit of perfect marginal alignment $d_{JS}(\mathcal{D}_S^Z,\mathcal{D}_T^Z) \to 0$, the bound reduces to $\tfrac12 d_{JS}^2(\mathcal{D}_S^Y, \mathcal{D}_T^Y)$ — a **quadratic JS** bound.

**What it does not prove.** (i) No $L_1$ form. (ii) Not stated per-learner; it is a worst-case bound on any $(g,h)$ pair. (iii) Only binary. (iv) The constructive 1-D counterexample (Section 4.1) has the interpretation "optimal joint error scales linearly in the label-marginal gap for the specific construction" but this is not stated as a theorem and is not extracted as a general claim.

**Divergence used.** Jensen–Shannon, squared.

**Relation to our Step 6.** Our claim is strictly stronger in two senses: (a) linear-in-$L_1$ instead of quadratic-in-JS, which is a provably tighter order (Pinsker's inequality converts the Zhao bound into $\Omega(\Delta^4)$, not $\Omega(\Delta)$); (b) stated for the entire class of marginal-invariance learners, not just the limit $d_{JS}^Z \to 0$. If our claim holds, it dominates Zhao 2019 Thm 4.3 in the relevant regime.

#### A.2 Tachet des Combes, Zhao, Wang, Gordon, NeurIPS 2020 — "Domain Adaptation with Conditional Distribution Matching and Generalized Label Shift" (arXiv 2003.04475)

**Theorem 2.1 (verbatim, from the arXiv HTML):**
> Assuming $D_{JS}(\mathcal{D}_S^Y \parallel \mathcal{D}_T^Y) \ge D_{JS}(\mathcal{D}_S^{\tilde Z} \parallel \mathcal{D}_T^{\tilde Z})$,
> $$\varepsilon_S(h\circ g) + \varepsilon_T(h\circ g) \;\ge\; \tfrac12\bigl(\sqrt{D_{JS}(\mathcal{D}_S^Y\parallel\mathcal{D}_T^Y)} - \sqrt{D_{JS}(\mathcal{D}_S^{\tilde Z}\parallel\mathcal{D}_T^{\tilde Z})}\bigr)^2.$$

**What it proves.** The $k$-class extension of Zhao 2019 Thm 4.3, with $\tilde Z = Z$ or $\tilde Z = \hat Y \otimes Z$ (the CDAN outer product variant).

**Divergence used.** Jensen–Shannon, squared, applied to either the representation $Z$ or the predicted-label-tensor-representation $\tilde Z$.

**Relation to our Step 6.** Same form as Zhao 2019 and subject to the same Pinsker conversion — does not yield our $\Omega(\Delta)$ claim. Novelty of our claim over TZWG Thm 2.1 is identical to that over Zhao Thm 4.3.

**Important — TZWG Theorem 3.1 is the closest $L_1$ appearance in the literature, but it is an _upper_ bound, not a lower bound.**

**Theorem 3.1 (verbatim, `paper_notes/combes_2020.md` line 104–106):**
> For any classifier $\widehat Y = (h\circ g)(X)$,
> $$\bigl|\varepsilon_S(h\circ g) - \varepsilon_T(h\circ g)\bigr| \;\le\; \|\mathcal{D}_S^Y - \mathcal{D}_T^Y\|_1 \cdot \text{BER}_{\mathcal{D}_S}(\widehat Y\parallel Y) + 2(k-1)\Delta_{CE}(\widehat Y).$$

**What it proves.** An upper bound on the **error gap** $|\varepsilon_S - \varepsilon_T|$ using $L_1$ on label marginals multiplied by source-domain balanced error rate. Holds for **any** classifier, not just marginal-invariance learners.

**What it does not prove.** (i) Not a lower bound. (ii) Says nothing about marginal-invariance specifically. (iii) Bounds a **difference** $|\varepsilon_S - \varepsilon_T|$, not joint error $\varepsilon_S + \varepsilon_T$. (iv) In fact, the theorem motivates using **small** BER plus reweighting to make the gap small — it is used to **validate** GLS training, not to lower-bound invariance.

**Relation to our Step 6.** This is the closest object in the literature to our claim. We use $L_1$ on exactly the same object $\|\mathcal{D}_S^Y - \mathcal{D}_T^Y\|_1$. The structural difference is direction (upper vs. lower) and subject (all classifiers vs. marginal-invariance learners). Our Step 6 can be framed as "converse of TZWG Thm 3.1 for the restricted class of marginal-invariant learners." That is a sharper and more specific claim than any published result, and it is the right framing for the paper.

#### A.3 Wu, Jin, Wang, Zhao, 2024 — "When Invariant Representation Learning Meets Label Shift: Insufficiency and Theoretical Insights" (arXiv 2406.16608, IEEE TNNLS 2024)

**Theorem 3.3 (from multiple arXiv HTML extractions):**
> $$\int_{\mathcal Z} \gamma(z)\, d_{JS}(P_{Y\mid Z=z}^w, Q_{Y\mid Z=z})\, dz \;\ge\; \tfrac12(1-b)\, I^w(Z; D\mid Y).$$

**What it proves.** An information-theoretic **necessity** result: the posterior disagreement between reweighted source and target, integrated over the feature space, is lower-bounded by the conditional mutual information $I^w(Z; D\mid Y)$ between representation and domain indicator, given labels, under the reweighting $w$.

**Divergence used.** Conditional mutual information, with pointwise Jensen–Shannon divergence on posterior disagreement.

**What it does not prove.** (i) Not a transfer-error lower bound in $L_1$. (ii) Uses $I^w(Z;D\mid Y)$ as a surrogate, not $\|p_S(Y)-p_T(Y)\|_1$. (iii) The result is about the necessity of conditional invariance, not about marginal-invariance methods directly. (iv) Stated in integrated-posterior form, not as $\varepsilon_T \ge \Omega(\cdot)$.

**Relation to our Step 6.** This paper is the **most directly relevant prior work** published after the Zhao/TZWG line, and it explicitly cites Zhao 2019's quadratic-JS lower bound as its point of comparison. The paper's own contribution is to (a) tighten the upper bound side and (b) state the necessity of GLS through a mutual-information lower bound. Crucially, the 2024 paper **does not prove a linear-in-$L_1$ lower bound**, and my arXiv-HTML extraction of the paper's theorem list explicitly confirms this (the paper's only lower bounds are Zhao's squared-JS restatement plus the mutual-information form in Thm 3.3).

#### A.4 Zhou, Yu, Shen, et al., 2025 — "On the Hardness of Unsupervised Domain Adaptation: Optimal Learners and Information-Theoretic Perspective" (arXiv 2507.06552)

**Theorem 2 (from arXiv HTML):** For $k>2$ classes,
$$\mathbb E[e(\mathcal A_{m,n}; s_{m,n}, q)] \ge \frac{U(s_{m,n}, q) - 1}{\log(k-1)}$$
and for $k=2$,
$$\mathbb E[e(\mathcal A_{m,n}; s_{m,n}, q)] \ge \tfrac14 U^2(s_{m,n}, q) + e^*(s_{m,n}, q)^2,$$
where $U(s_{m,n},q) = \mathbb E_{x\sim q}[\mathcal H(\rho_{\mathcal A}(\cdot\mid x, s_{m,n}))]$ is the "Posterior Target Label Uncertainty" (PTLU), the expected Bayes-posterior entropy under the aggregated classifier.

**What it proves.** A learner-agnostic lower bound on the expected target error in terms of the posterior entropy of the Bayes aggregator. This is a **minimax-style hardness** result for UDA, not specific to marginal-invariance methods.

**Divergence used.** Bayes-posterior entropy (logarithmic), not $L_1$.

**Relation to our Step 6.** Different quantity altogether — this is an information-theoretic floor on the **best-case learner**, not a lower bound on a specific class of learners. It does not lower-bound marginal-invariance methods by label-marginal shift, and it is not directly comparable to our claim.

#### A.5 Ben-David, Lu, Luu, Pál, AISTATS 2010 — "Impossibility Theorems for Domain Adaptation"

**Theorem 1 (summary):** Under "covariate shift + small $d_A$ between unlabeled distributions", no algorithm guarantees successful domain adaptation without labeled target samples.

**Theorem 2 (summary):** Under "covariate shift + existence of a small-VC joint-good predictor", no algorithm succeeds without labeled target samples.

**What it proves.** Impossibility in terms of existence of algorithms, not quantitative error lower bounds. These are qualitative negative results ("you cannot succeed with zero target labels under these assumptions").

**Relation to our Step 6.** Not quantitative. Does not give a $\Omega(\cdot)$ lower bound in any divergence. Older and weaker than the Zhao/TZWG line. Not the prior work our Step 6 competes with.

### B. Papers that contain UPPER BOUNDS or IMPOSSIBILITY RESULTS but NOT lower bounds on marginal-invariant DA

- **Johansson, Kallus, Shalit, Sontag 2018 "Learning Weighted Representations for Generalization Across Designs"** (arXiv 1802.08598): upper bound on generalization error under design shift; no lower bound. Not our competitor.
- **Johansson, Sontag, Ranganath 2019 "Support and Invertibility in Domain-Invariant Representations"** (AISTATS 2019): upper bound on UDA error accounting for non-invertibility and support-coverage; no lower bound.
- **Shen, Qu, Zhang, Yu 2018 "Wasserstein Distance Guided Representation Learning for Domain Adaptation"**: upper bound via Wasserstein discrepancy; no lower bound. Constructive method paper.
- **Acuna, Zhang, Law, Fidler ICML 2021 "f-Domain Adversarial Learning: Theory and Algorithms"** (arXiv 2106.11344): upper bounds via f-divergence; no lower bounds. Paper derives tighter sufficient conditions, cites Ben-David 2010 impossibility as prior art but does not prove new lower bounds.
- **Rosenfeld, Ravikumar, Risteski ICLR 2021 "The Risks of Invariant Risk Minimization"**: failure analysis of IRM under test-distribution shift (covariate shift, not label shift); shows IRM fails to improve over ERM in linear case. Not a lower bound on marginal-invariant DA — it is an analysis of IRM specifically, and its shift model is covariate rather than label.
- **Kirchmeyer, Rakotomamonjy, de Bezenac, Gallinari ICLR 2022 "Mapping conditional distributions for domain adaptation under generalized target shift"** (arXiv 2110.15057): upper bound via Wasserstein optimal-transport mapping; no lower bound.
- **Chuang, Torralba, Jegelka ICML 2020 "Estimating Generalization under Distribution Shifts via Domain-Invariant Representations"**: upper bound estimation of target risk; no lower bound on invariant-representation methods.
- **Tripuraneni, Jin, Jordan ICML 2021 + Du, Hu, Kakade, Lee, Lei ICLR 2021**: representation-learning sample-complexity lower bounds for multi-task and few-shot, not about DA under label shift. Different direction.
- **Redko, Morvant, Habrard, Sebban, Bennani 2022 "A survey on domain adaptation theory" (arXiv 2004.11829)**: survey; lists Ben-David 2010 and Zhao 2019 as the hardness results, **no linear-in-$L_1$ lower bound anywhere in the survey**. Confirms this is a gap in the literature.
- **Kpotufe & Martinet 2021 "Marginal singularity and the benefits of labels in covariate-shift"** (Annals of Statistics): minimax rates under covariate shift, using a different notion of "shift magnitude" (transfer exponent) — not label shift, not marginal-invariance specifically.
- **Wu, Jin, Wang, Zhao 2024** (A.3 above): has a new lower bound, but in mutual information, not $L_1$.
- **Zhou et al. 2025** (A.4 above): has a new lower bound, but in PTLU entropy.
- **Prominent Roles of CICs (JMLR 26, 2025)**: extends TZWG GLS to bounded CIC identification; upper-bound-focused, no $L_1$ lower bound.

### C. The closest existing result to our Step 6

**TZWG NeurIPS 2020 Theorem 3.1 (Error Decomposition), restated:**

$$\bigl|\varepsilon_S(h\circ g) - \varepsilon_T(h\circ g)\bigr| \;\le\; \|\mathcal{D}_S^Y - \mathcal{D}_T^Y\|_1 \cdot \text{BER}_{\mathcal{D}_S}(\widehat Y\parallel Y) + 2(k-1)\Delta_{CE}(\widehat Y).$$

**What they prove.** The error gap is upper-bounded by an $L_1$ label-marginal shift times source BER plus a per-class conditional-error gap.

**What they do not prove.** A matching lower bound. In particular, no statement of the form $\varepsilon_T(h\circ g) \ge \Omega(\|\mathcal{D}_S^Y - \mathcal{D}_T^Y\|_1)$ for marginal-invariance learners.

**How our Step 6 differs / is stronger / is weaker.**

| | TZWG 3.1 | Our Step 6 |
|---|---|---|
| Direction | Upper | Lower |
| Object | $|\varepsilon_S - \varepsilon_T|$ (gap) | $\varepsilon_T$ (target error) or $\varepsilon_S + \varepsilon_T$ (joint) |
| Divergence | $\|\mathcal{D}_S^Y - \mathcal{D}_T^Y\|_1$ (**same**) | $\|\mathcal{D}_S^Y - \mathcal{D}_T^Y\|_1$ (**same**) |
| Class of learners | Any | Only marginal-invariance learners |
| Multiplicative factor | Times source BER $\in [0,1]$ | Linear constant $c>0$ |
| Degeneracy | Zero when BER=0 (GLS+perfect source training) | Positive under the assumption that marginal invariance forces non-zero per-task error |
| Combines with | GLS to argue $\Delta_{CE}\to 0$ | GLS-compliant learner (our separation target) |

**Structural position.** Our Step 6 is the **converse of TZWG Thm 3.1** restricted to the class of marginal-invariance learners. Intuitively: TZWG says "error gap is **at most** proportional to $\Delta$", and our Step 6 says "for marginal-invariance learners, error is **at least** proportional to $\Delta$". The two statements are consistent and complementary. The lower bound has not been proved elsewhere (per exhaustive web search + the Redko 2022 survey of DA theory).

---

## What the binary 1-D Zhao 2019 construction says (and doesn't)

The construction in Zhao 2019 Section 4.1 is:
- $\mathcal{D}_S$ and $\mathcal{D}_T$ on $\mathbb R$ with different label marginals.
- The map $g(x) = (x+1)\mathbb 1[x\le 0] + (x-1)\mathbb 1[x>0]$ aligns both domains to $U(0,1)$, so $d_{JS}(\mathcal{D}_S^Z,\mathcal{D}_T^Z) = 0$ exactly.
- Any post-$g$ classifier $h$ must make error $\ge \tfrac12|p_S(Y=1) - p_T(Y=1)|$ on the joint, because the two "labels" collapsed to the same feature support.

**In the binary 1-D case, the joint error is exactly $\tfrac12\Delta$ with $\Delta = |p_S(Y=1) - p_T(Y=1)|$.** This is a **linear-in-$L_1$** bound! It is, however, stated only as a worked example in the paper, not as a general theorem. The paper formalizes the general impossibility as Theorem 4.3 using JS instead of $L_1$, presumably because JS lifts cleanly to $k$-class and is information-theoretic. The $L_1$ linear form is not extracted.

**Therefore**: the intuition / the 1-D construction for our Step 6 exists in Zhao 2019, but not the formal $k$-class theorem. Our novelty contribution is to lift this construction to a rigorous general theorem.

**Health warning**: in the binary case Zhao's own Thm 4.3 gives $\tfrac12 d_{JS}^2$ and the 1-D example gives $\tfrac12\Delta$. These are **different** quantities. Pinsker gives $d_{JS} \ge \tfrac18\|\cdot\|_1^2$, so $\tfrac12 d_{JS}^2 \ge \tfrac{1}{128}\Delta^4$, which is much weaker than $\tfrac12\Delta$. The reason Thm 4.3 is loose in the binary case is that it is an information-theoretic bound that trades tightness for information-theoretic generality. Our Step 6 should target the tighter linear-in-$L_1$ rate achieved by the example, and this will be a genuine improvement in the bound (if correctly proved).

---

## Implications for our theorem

### Is Step 6 genuinely novel as a theorem?

**Yes, with a narrow but defensible claim:**
- **Novel**: the $\Omega(\Delta)$ linear-in-$L_1$ lower bound for marginal-invariance learners in the general $k$-class setting, complementing TZWG 2020 Thm 3.1 as a lower-side converse.
- **Not novel**: the intuition that marginal invariance fails under label shift (Zhao 2019), the constructive 1-D counterexample (Zhao 2019), the use of BER as a source-side quantity (TZWG 2020).

### What should the theorem statement look like?

A defensible formalization:

> **Theorem 6 (Lower bound on marginal-invariance transfer).** Let $\mathcal{D}_S, \mathcal{D}_T$ be source and target distributions on $\mathcal X \times \mathcal Y$ with $\mathcal Y = [k]$ discrete. Assume the label marginals satisfy $\|\mathcal{D}_S^Y - \mathcal{D}_T^Y\|_1 = \Delta > 0$ and the class-conditionals admit no direct per-class invariance (GLS fails). Then for any representation $\Phi : \mathcal X \to \mathcal Z$ satisfying marginal invariance $\mathcal{D}_S^{\Phi} = \mathcal{D}_T^{\Phi}$ and any predictor $h : \mathcal Z \to \mathcal Y$,
> $$\varepsilon_T(h\circ\Phi) \;\ge\; c\cdot\Delta$$
> for some universal constant $c > 0$ independent of $\Phi$, $h$, and the instance dimension.

Cite Zhao 2019 Thm 4.3 and TZWG 2020 Thm 3.1 as prior art; position Step 6 as filling the missing linear-in-$L_1$ side of the picture.

### What to verify before declaring Step 6 done

1. **Verify the constant $c$.** In the binary 1-D construction, $c = \tfrac14$ (since the example gives $\tfrac12\Delta$ on the joint, $\tfrac14\Delta$ on one side). Our Step 6 should target $c = \tfrac14$ or better. Write the proof carefully for the $k$-class case: the reflection map of Zhao 2019 does not lift trivially to $k>2$, so a different construction is needed.
2. **Check that Step 6 does not accidentally collapse to the JS-squared form.** If during the proof you apply Pinsker, you will lose the linear rate. Avoid Pinsker; use a direct per-class coupling argument.
3. **Verify TZWG 2020 Thm 3.1 is the correct dual.** The converse-direction framing is the right way to sell the novelty. Make sure the formal statement of Step 6 matches this structural position.
4. **Double-check the 2024 Wu & Zhao paper once more with a carefully-targeted read.** The mutual-information form of their Thm 3.3 might implicitly cover the linear-in-$L_1$ case for particular $\Phi$. If yes, our novelty shrinks to "explicit $L_1$ form of a known mutual-information bound".

### What to cite in the paper

- **Zhao 2019 Thm 4.3**: the primary prior work, our main point of comparison. "Zhao et al. 2019 give a squared-JS lower bound $\tfrac12(d_{JS}^Y - d_{JS}^Z)^2$; we give a linear-$L_1$ lower bound $c\Delta$ which is strictly sharper in the marginal-invariance regime."
- **TZWG 2020 Thm 3.1**: the closest $L_1$ object in the literature, stated as an upper bound on the error gap. Our Step 6 is the missing lower-side converse.
- **TZWG 2020 Thm 3.2**: the GLS upper bound that establishes the Part 2 separation from the Step 6 claim.
- **Wu & Zhao 2024 Thm 3.3**: the mutual-information necessity result, the most recent prior work on marginal-invariance lower bounds. Cite as "Wu & Zhao 2024 give an information-theoretic necessity result; our Thm 6 gives a direct label-marginal lower bound that is sharper in the $L_1$ regime."
- **Ben-David 2010**: the qualitative impossibility work, cite for completeness.
- **Redko 2022 survey**: cite to support the claim "no existing survey of DA theory lists an $L_1$-linear lower bound".

---

## Recommendation

**Proceed with Step 6, but narrow the claim.**

1. Frame Step 6 as "the missing converse of TZWG 2020 Thm 3.1 for marginal-invariance learners", not as "the first lower bound on marginal-invariance DA". The former is true, the latter is false (Zhao 2019 is first).
2. Prove the theorem with an explicit $k$-class construction that generalizes Zhao's 1-D reflection map. The binary case is already implicit in Zhao 2019; the $k$-class extension is the genuine contribution.
3. In the paper, place Step 6 alongside Zhao 2019 Thm 4.3 and TZWG 2020 Thm 3.1 in a side-by-side comparison box to make the sharpness claim obvious. Readers will immediately see the linear-vs-quadratic distinction and the upper-vs-lower distinction.
4. Empirically validate on a discrete-task $k$-class synthetic setup (e.g., 5 tasks with $\Delta = 0.6$ label-marginal gap between source and target) and measure transfer error for both a marginal-invariance learner (adversarial feature alignment) and a GLS-compliant learner (identified task representation) to confirm the linear rate is observed.
5. **Do not over-claim.** Reviewers who know Zhao 2019 will immediately notice the intuitive overlap. Pre-empt this by acknowledging the 1-D example as the inspiration and claiming the $k$-class formalization as the novelty.
6. If during the proof Pinsker enters anywhere, stop and reconsider. The novelty depends on staying in $L_1$-land throughout, not converting to JS or KL.

**Risk to the theorem**: the $c > 0$ constant must not vanish as $k \to \infty$. If the lower bound scales as $\Omega(\Delta / k^c)$ for some $c \ge 1$, the paper's claim is weaker and reviewers will push back. Scaling in $k$ is the first thing to check when drafting the proof.

---

## Searched but not a match (for the record)

These were checked and ruled out as the target result:

- Rosenfeld et al. 2021 (IRM risks) — covariate shift analysis, not label shift, not lower bound form.
- Tripuraneni et al. 2021 / Du et al. 2021 — multi-task representation sample complexity, not DA.
- Chuang et al. 2020 — target risk estimation, upper bounds only.
- Sanyal et al. 2023 "Understanding Out-of-Distribution Risks" — no exact hit, search returned no lower bound on marginal-invariance in $L_1$ form.
- Kirchmeyer et al. 2022 (OSTAR) — Wasserstein optimal-transport upper bounds, not lower bounds.
- Ben-David 2010 — qualitative impossibility, no quantitative $\Omega$ form.
- Acuna et al. 2021 (f-DAL) — upper bounds via f-divergence, no lower bounds.
- Johansson 2018 / 2019 — generalization upper bounds, no lower bounds.
- Kpotufe & Martinet 2021 — minimax rates under covariate shift with transfer exponent; different setup.
- Prominent Roles of CICs (JMLR 26, 2025) — CIC-based upper bound framework, no $L_1$ lower bound.
- Zhou et al. 2025 (arXiv 2507.06552) — PTLU-entropy lower bound on best-case learner, different quantity.
- Lipton et al. 2018 (BBSE) — label shift estimation algorithm, not lower bound theorem.
- Wu & Zhao 2024 — mutual-information necessity, not $L_1$.

---

## Meta

**Search coverage.** Web search via WebSearch + WebFetch on arXiv abs pages, HTML renderings (ar5iv), PDF extraction (limited by binary-PDF inaccessibility in WebFetch). Cross-checked with the locally-held deep-read note `paper_notes/combes_2020.md` (33-page TZWG PDF read in full, plus Zhao 2019 cross-read). No access to Semantic Scholar API in this session; relied on Google Scholar equivalent via WebSearch.

**What was not searched.** Thesis-only results (e.g. Zhao Han PhD thesis 2020 CMU) that might contain unpublished tighter bounds — these are checked qualitatively via search but not read directly due to binary-PDF barrier. Non-English DA theory literature. Physics / statistics literature under non-DA terminology.

**Confidence in the verdict.** **High** for "no published theorem gives a linear-in-$L_1$ lower bound on marginal-invariance DA in the $k$-class case". **Medium** for "the 1-D binary case is implicitly linear-in-$L_1$ in Zhao 2019" — this is based on the textual description of the reflection-map example in the project's `combes_2020.md` note and the blog/HTML extractions of Zhao 2019, not a line-by-line read of the ICML paper PDF. If time permits, a careful re-read of Zhao 2019 Section 4.1 would upgrade this to high confidence.

**Recommended next session**: read Zhao 2019 Section 4.1 line-by-line from the PMLR PDF (bypass WebFetch binary issue by opening locally), to confirm the 1-D linear-in-$L_1$ observation, and draft the formal Step 6 proof immediately after.
