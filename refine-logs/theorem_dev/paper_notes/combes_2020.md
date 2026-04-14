---
paper: Combes et al. NeurIPS 2020
title: Domain Adaptation with Conditional Distribution Matching and Generalized Label Shift
authors: Remi Tachet des Combes, Han Zhao, Yu-Xiang Wang, Geoff Gordon
url: https://arxiv.org/abs/2003.04475
venue: NeurIPS 2020 (34th Conference on Neural Information Processing Systems, Vancouver, Canada)
verified: yes (PDF downloaded from arXiv 2003.04475 v3 dated 11 Dec 2020; 33 pages including appendix; all theorem statements and proofs read in full; Zhao 2019 ICML paper (arXiv 1901.09453) also cross-read for the impossibility statement)
note_author: CC (Claude Opus 4.6), 2026-04-11
---

# Combes et al. NeurIPS 2020 — Generalized Label Shift

## Author note on citation

The first author is **Remi Tachet des Combes** (his family name is "Tachet des Combes"; some venues list him as just "Remi Tachet"). The task prompt abbreviated this as "Combes", which can be confusing: there is no co-author named Carin on this paper. The four authors are **Tachet des Combes, Zhao, Wang, Gordon**. I will refer to the paper as **TZWG** throughout these notes to avoid any ambiguity with other "Combes" or "Carin" papers.

Two of the authors of TZWG (Tachet des Combes and Zhao) are also on the Zhao et al. ICML 2019 impossibility paper, which is the load-bearing caveat TZWG is trying to escape. So TZWG is literally "the same people showing the way out of their own impossibility result."

## Summary in 3 sentences

TZWG introduces the **Generalized Label Shift (GLS)** assumption, which requires that under some learned representation $Z = g(X)$, the class-conditional feature distributions match between source and target: $\mathcal{D}_S(Z\mid Y=y) = \mathcal{D}_T(Z\mid Y=y)$ for all $y$. Under GLS, they prove a joint-error upper bound (Theorem 3.2: $\varepsilon_S(\widehat{Y}) + \varepsilon_T(\widehat{Y}) \le 2\mathrm{BER}_{\mathcal{D}_S}(\widehat{Y}\Vert Y)$) that crucially does **not** contain the label-distribution-mismatch term $\lVert\mathcal{D}_S^Y - \mathcal{D}_T^Y\rVert_1$ which drives the Zhao et al. ICML 2019 impossibility. They also give an algorithmic estimator for the class importance weights $w_y = \mathcal{D}_T(Y=y)/\mathcal{D}_S(Y=y)$ via confusion-matrix inversion (a method of moments), turning GLS into a plug-in modification of DANN / CDAN / JAN.

## Background: the Zhao 2019 impossibility

### Zhao et al. ICML 2019 setting (arXiv 1901.09453)

- **Setting**: Binary classification (k=2 in main body), labels $Y\in\{0,1\}$, input $X\in\mathcal{X}$.
- **Source** $\mathcal{D}_S$ and **target** $\mathcal{D}_T$ are joint distributions over $(X,Y)$.
- **Feature map** $g: \mathcal{X}\to\mathcal{Z}$ with **induced marginals** $\mathcal{D}_S^Z$, $\mathcal{D}_T^Z$ on $\mathcal{Z}$.
- **Predictor** $\widehat{Y} = h(g(X))$, with induced label marginals $\mathcal{D}_S^{\widehat{Y}}$, $\mathcal{D}_T^{\widehat{Y}}$ on $\{0,1\}$.
- **Errors**: $\varepsilon_S(h\circ g) = \Pr_{\mathcal{D}_S}(\widehat{Y}\ne Y)$, analogously for T.

### The formal impossibility (Zhao 2019 Theorem 4.3)

> **Theorem 4.3 (Zhao et al. 2019, informal).** Assume the Markov chain $X\xrightarrow{g} Z\xrightarrow{h}\widehat{Y}$, and assume the marginal label distributions are different enough that
> $$d_{\mathrm{JS}}(\mathcal{D}_S^Y, \mathcal{D}_T^Y) \ge d_{\mathrm{JS}}(\mathcal{D}_S^Z, \mathcal{D}_T^Z),$$
> where $d_{\mathrm{JS}}(\cdot,\cdot) = \sqrt{D_{\mathrm{JS}}(\cdot\Vert\cdot)}$ is the Jensen-Shannon distance. Then
> $$\varepsilon_S(h\circ g) + \varepsilon_T(h\circ g) \;\ge\; \frac{1}{2}\Big(d_{\mathrm{JS}}(\mathcal{D}_S^Y, \mathcal{D}_T^Y) - d_{\mathrm{JS}}(\mathcal{D}_S^Z, \mathcal{D}_T^Z)\Big)^2.$$

**What this says in words**: If you learn a "perfectly invariant" representation, i.e., drive $d_{\mathrm{JS}}(\mathcal{D}_S^Z,\mathcal{D}_T^Z) \to 0$, then whenever the label marginals $\mathcal{D}_S^Y\ne\mathcal{D}_T^Y$ disagree, the joint error $\varepsilon_S + \varepsilon_T$ is forced to be **at least** $\frac{1}{2} d_{\mathrm{JS}}(\mathcal{D}_S^Y,\mathcal{D}_T^Y)^2$. This is an information-theoretic floor: no algorithm can break it.

**The constructive 1-D example (Zhao 2019 Sec 4.1)** makes the impossibility concrete:
- $\mathcal{D}_S = U(-1,0)$ with $f_S(x) = \mathbb{1}[x>-1/2]$, $\mathcal{D}_T = U(1,2)$ with $f_T(x) = \mathbb{1}[x<3/2]$.
- The map $g(x) = (x+1)\mathbb{1}[x\le 0] + (x-1)\mathbb{1}[x>0]$ sends both domains onto $U(0,1)$, achieving **perfect** marginal invariance $d(\mathcal{D}_S^Z,\mathcal{D}_T^Z)=0$.
- In this aligned space, the optimal source labelling function is $f'_S(x)=\mathbb{1}[x>1/2]$ while the optimal target labelling function is $f'_T(x)=\mathbb{1}[x<1/2]$; they disagree on all of $U(0,1)$, so **every** $h:[0,1]\to\{0,1\}$ has $\varepsilon_S(h\circ g) + \varepsilon_T(h\circ g) = 1$.
- The closer you drive $g$ to marginal invariance, the worse the worst-case joint error becomes — invariance actively **hurts**.

### Why this is a problem for adversarial DA (DANN, CDAN, etc.)

Adversarial DA methods (DANN [Ganin et al. 2016], CDAN [Long et al. 2018]) are explicitly designed to minimize a divergence between $\mathcal{D}_S^Z$ and $\mathcal{D}_T^Z$ (typically JS divergence, via a discriminator). Zhao 2019 says: when label marginals disagree, this objective is **fundamentally flawed** — it trades source error for target error with a floor that cannot be beaten. Worse, the failure is monotonic in how well the adversary succeeds: a perfect discriminator drives you exactly into the impossibility.

This is exactly the result TZWG restate as **Theorem 2.1** in the paper (extended to $k$ classes and to the CDAN outer product $\widetilde{Z} = \widehat{Y}\otimes Z$):

> **Theorem 2.1 (TZWG k-class lower bound).** Assuming $D_{\mathrm{JS}}(\mathcal{D}_S^Y\Vert\mathcal{D}_T^Y) \ge D_{\mathrm{JS}}(\mathcal{D}_S^{\widetilde{Z}}\Vert\mathcal{D}_T^{\widetilde{Z}})$:
> $$\varepsilon_S(h\circ g) + \varepsilon_T(h\circ g) \;\ge\; \frac{1}{2}\Big(\sqrt{D_{\mathrm{JS}}(\mathcal{D}_S^Y\Vert\mathcal{D}_T^Y)} - \sqrt{D_{\mathrm{JS}}(\mathcal{D}_S^{\widetilde{Z}}\Vert\mathcal{D}_T^{\widetilde{Z}})}\Big)^2.$$
> (Here $\widetilde{Z} = Z$ recovers DANN and $\widetilde{Z} = \widehat{Y}\otimes Z$ covers CDAN.)

Proof idea (Appendix A.3): JS distance is a metric, so $\sqrt{D_{\mathrm{JS}}(\mathcal{D}_S^Y,\mathcal{D}_T^Y)} \le \sqrt{D_{\mathrm{JS}}(\mathcal{D}_S^Y,\mathcal{D}_S^{\widehat Y})} + \sqrt{D_{\mathrm{JS}}(\mathcal{D}_S^{\widehat Y},\mathcal{D}_T^{\widehat Y})} + \sqrt{D_{\mathrm{JS}}(\mathcal{D}_T^{\widehat Y},\mathcal{D}_T^Y)}$. The middle term is bounded by data processing through the channel from $\widetilde Z$ to $\widehat Y$. The outer terms are bounded by $\sqrt{\varepsilon_S}$ and $\sqrt{\varepsilon_T}$ via a Pinsker-style total-variation-to-error argument (their Eqn 13).

### Sharp takeaway

**Zhao 2019 does not say "domain adaptation is impossible."** It says "domain adaptation *by making marginals invariant* is impossible **when label marginals disagree**." The impossibility is specifically about the class of algorithms that match $\mathcal{D}_S^Z$ to $\mathcal{D}_T^Z$. If label marginals match (standard label shift), the bound is trivial (zero). The whole point of TZWG is: relax "match $\mathcal{D}^Z$" to "match $\mathcal{D}^{Z\mid Y}$", and the floor disappears.

## The Generalized Label Shift assumption

### Definition (Definition 3.1 verbatim, Eq. 2)

> **Definition 3.1 (Generalized Label Shift, GLS).** A representation $Z = g(X)$ satisfies GLS if
> $$\mathcal{D}_S(Z\mid Y=y) = \mathcal{D}_T(Z\mid Y=y), \quad \forall y\in\mathcal{Y}. \tag{2}$$

### Relationship to other DA assumptions

From Table 1 of TZWG:
- **Covariate shift**: $\mathcal{D}_S^X\ne\mathcal{D}_T^X$ but $\mathcal{D}_S(Y\mid X=x) = \mathcal{D}_T(Y\mid X=x)$ $\forall x$.
- **Label shift**: $\mathcal{D}_S^Y\ne\mathcal{D}_T^Y$ but $\mathcal{D}_S(X\mid Y=y) = \mathcal{D}_T(X\mid Y=y)$ $\forall y$.
- **GLS**: $\mathcal{D}_S(Z\mid Y=y) = \mathcal{D}_T(Z\mid Y=y)$ where $Z = g(X)$.

GLS is a **strictly weaker** condition than standard label shift: when $g$ is the identity, GLS reduces to standard label shift on the input space. GLS is trivially satisfied for any constant $g$, so the content of the assumption is that the specific learned $g$ must create class-conditional invariance. Conversely, GLS is **more demanding** than requiring marginal invariance $\mathcal{D}_S^Z = \mathcal{D}_T^Z$: marginal invariance says $\int p(z\mid y)p(y)dy$ agree, GLS says $p(z\mid y)$ agree for every $y$.

### The key property (paper's italicized remark)

> GLS is always achievable for any distribution pair $(\mathcal{D}_S, \mathcal{D}_T)$: any constant function $g\equiv c\in\mathbb{R}$ satisfies GLS. The most important property is arguably that, unlike label shift, GLS is compatible with a perfect classifier (in the noiseless case). Precisely, if there exists a ground-truth labelling function $h^*$ such that $Y = h^*(X)$, then $h^*$ satisfies GLS.

This is the sanity check: standard label shift $\mathcal{D}_S(X\mid Y)=\mathcal{D}_T(X\mid Y)$ often fails in practice (e.g., MNIST → USPS: the handwriting styles are literally different images per class). But the *labelling function* $h^*$ creates an invariant class-conditional distribution at the prediction level: for any fixed class $y$, $h^*(X)=y$ always, so $\mathcal{D}_S(h^*(X)\mid Y=y) = \delta_y = \mathcal{D}_T(h^*(X)\mid Y=y)$. **Any predictor that agrees with the Bayes classifier on both domains automatically satisfies GLS.** This is why GLS is compatible with zero joint error, whereas marginal invariance is not.

## How GLS escapes Zhao 2019

The Zhao 2019 impossibility is driven by a specific pathology: if you match $\mathcal{D}_S^Z = \mathcal{D}_T^Z$ but the conditionals $\mathcal{D}_S(Y\mid Z)$ and $\mathcal{D}_T(Y\mid Z)$ disagree, then any $h$ on $Z$ will make errors in at least one domain. Formally, the Zhao 2019 bound contains the term $\min\{\mathbb{E}_{\mathcal{D}_S}[\lvert f_S - f_T\rvert], \mathbb{E}_{\mathcal{D}_T}[\lvert f_S - f_T\rvert]\}$ (Theorem 4.1 of Zhao 2019), which measures the distance between optimal labelling functions in the representation space.

GLS removes this pathology by construction:
- If $\mathcal{D}_S(Z\mid Y) = \mathcal{D}_T(Z\mid Y)$, then by Bayes,
  $$\mathcal{D}_S(Y\mid Z) \;\propto\; \mathcal{D}_S(Z\mid Y)\,\mathcal{D}_S(Y), \qquad \mathcal{D}_T(Y\mid Z) \;\propto\; \mathcal{D}_T(Z\mid Y)\,\mathcal{D}_T(Y).$$
- These posteriors differ **only** by a factor $w_y = \mathcal{D}_T(Y=y)/\mathcal{D}_S(Y=y)$ — the class importance weights. So if you know $\mathbf{w}$, you can cancel the label-marginal discrepancy by reweighting.
- The Zhao 2019 floor $\frac{1}{2}(d_{\mathrm{JS}}(\mathcal{D}_S^Y,\mathcal{D}_T^Y))^2$ is no longer a floor because GLS does **not** force $\mathcal{D}_S^Z = \mathcal{D}_T^Z$. GLS only forces the *class-conditional* $Z$ distributions to match — and the *marginal* $\mathcal{D}^Z$ is then free to inherit the label-marginal discrepancy: $\mathcal{D}^Z(z) = \sum_y \mathcal{D}(Y=y)\mathcal{D}(Z\mid Y=y)$.

**Intuition in one line**: Marginal invariance erases information about $Y$ that should be preserved; class-conditional invariance preserves $Y$ info while eliminating the spurious domain channel.

**Intuition in a picture (my paraphrase of their MNIST contour example)**: Imagine the digit "5" in MNIST vs. USPS. The pixel distributions are very different, so **label shift fails**. But after a good representation $g$, both "5"s collapse to the same semantic feature cluster — the class-conditional feature distribution matches. **GLS holds** while label shift (at the input level) does not.

## The main theorems

### Error Decomposition (Theorem 3.1) — the general decomposition before GLS

> **Theorem 3.1 (Error Decomposition Theorem).** For any classifier $\widehat{Y} = (h\circ g)(X)$,
> $$\big\lvert\varepsilon_S(h\circ g) - \varepsilon_T(h\circ g)\big\rvert \;\le\; \lVert\mathcal{D}_S^Y - \mathcal{D}_T^Y\rVert_1\cdot\mathrm{BER}_{\mathcal{D}_S}(\widehat{Y}\Vert Y) + 2(k-1)\Delta_{\mathrm{CE}}(\widehat{Y}),$$
> where $\lVert\mathcal{D}_S^Y - \mathcal{D}_T^Y\rVert_1 = \sum_{i=1}^k \lvert\mathcal{D}_S(Y=i) - \mathcal{D}_T(Y=i)\rvert$ is the $L_1$ distance between label marginals, $k$ is the number of classes, and $\Delta_{\mathrm{CE}}(\widehat{Y})$ is the conditional error gap defined next.

**Definitions used:**

> **Definition 3.2 (Balanced Error Rate).** $\mathrm{BER}_{\mathcal{D}_S}(\widehat Y\Vert Y) := \max_{j\in[k]}\mathcal{D}_S(\widehat Y\ne Y\mid Y=j)$.

> **Definition 3.3 (Conditional Error Gap).** Given joint distribution $\mathcal{D}$, the conditional error gap of classifier $\widehat Y$ is
> $$\Delta_{\mathrm{CE}}(\widehat Y) := \max_{y\ne y'\in\mathcal{Y}^2}\lvert\mathcal{D}_S(\widehat Y=y'\mid Y=y) - \mathcal{D}_T(\widehat Y=y'\mid Y=y)\rvert.$$

**When GLS holds**, every per-class misclassification probability matches between source and target, so $\Delta_{\mathrm{CE}}(\widehat{Y}) = 0$. The remaining $\lVert\mathcal{D}_S^Y - \mathcal{D}_T^Y\rVert_1\cdot\mathrm{BER}_{\mathcal{D}_S}$ term bounds the error **gap** (not the joint error) by something that depends only on (i) the known label-marginal shift and (ii) the source-side balanced error rate, which is learnable from labelled source data alone. This is the mechanism that turns Theorem 3.1 into a trainable objective.

**Assumptions of Theorem 3.1**: none beyond $k$-class classification with source/target joints on $\mathcal{X}\times\mathcal{Y}$ and a classifier $\widehat Y = (h\circ g)(X)$. Crucially, GLS is **not** an assumption of Theorem 3.1; Thm 3.1 is stated for any classifier, and GLS simply zeroes out one of its terms.

**Proof technique (App A.4)**: Decompose error as $\mathcal{D}(\widehat Y\ne Y) = \sum_{i\ne j}\mathcal{D}(\widehat Y=i, Y=j) = \sum_{i\ne j}\gamma_j\mathcal{D}(\widehat Y=i\mid Y=j)$ where $\gamma_j = \mathcal{D}(Y=j)$. Then
$$|\varepsilon_S - \varepsilon_T| = \Big|\sum_{i\ne j}\gamma_{S,j}\mathcal{D}_S(\widehat Y=i\mid Y=j) - \gamma_{T,j}\mathcal{D}_T(\widehat Y=i\mid Y=j)\Big| \le \sum_{i\ne j}|\gamma_{S,j}\mathcal{D}_S(\widehat Y=i\mid Y=j) - \gamma_{T,j}\mathcal{D}_T(\widehat Y=i\mid Y=j)|.$$
The key technical lemma (Lemma A.2) splits each term as $|\gamma_{S,j}\mathcal{D}_S - \gamma_{T,j}\mathcal{D}_T| \le |\gamma_{S,j} - \gamma_{T,j}|(\alpha_j\mathcal{D}_S + \beta_j\mathcal{D}_T) + \gamma_{S,j}\beta_j\Delta_{\mathrm{CE}} + \gamma_{T,j}\alpha_j\Delta_{\mathrm{CE}}$ for any $\alpha_j+\beta_j=1$, then picks $\alpha_j=1,\beta_j=0$ and uses Hölder's inequality to get $\sum_{i\ne j}|\gamma_{S,j}-\gamma_{T,j}|\mathcal{D}_S(\widehat Y=i\mid Y=j) \le \lVert\mathcal{D}_S^Y - \mathcal{D}_T^Y\rVert_1\cdot\mathrm{BER}_{\mathcal{D}_S}$.

### Theorem 3.2 — the joint-error bound under GLS (this is **the** theorem)

> **Theorem 3.2.** If $Z = g(X)$ satisfies GLS, then for any $h:\mathcal{Z}\to\mathcal{Y}$ and letting $\widehat Y = h(Z)$ be the predictor, we have
> $$\varepsilon_S(\widehat Y) + \varepsilon_T(\widehat Y) \;\le\; 2\,\mathrm{BER}_{\mathcal{D}_S}(\widehat Y\Vert Y).$$

**What is bounded**: The **sum** of source and target error by a **source-only** balanced error rate. Note the striking property: the RHS depends **only on source-domain quantities** and the learned $h$. If you can train $h$ to have low BER on source (which is possible since labels are available) and you can verify GLS holds under your $g$, then you have a certified upper bound on target error.

**Assumptions**:
1. $Z = g(X)$ satisfies GLS: $\mathcal{D}_S(Z\mid Y=y) = \mathcal{D}_T(Z\mid Y=y)$ for all $y\in\mathcal{Y}$.
2. $k$-class classification setup, predictor $\widehat Y = h(Z)$ (stochastic hypothesis allowed).
3. Nothing about label marginals — they may be arbitrarily mismatched.

**Proof (App A.5)**: By total probability,
$$\varepsilon_S(\widehat Y) + \varepsilon_T(\widehat Y) = \sum_{j=1}^k\sum_{i\ne j}\mathcal{D}_S(\widehat Y=i\mid Y=j)\mathcal{D}_S(Y=j) + \mathcal{D}_T(\widehat Y=i\mid Y=j)\mathcal{D}_T(Y=j).$$
Since $\widehat Y = h(Z)$ is a function of $Z$ alone, GLS on $Z$ implies $\mathcal{D}_S(\widehat Y=y'\mid Y=y) = \mathcal{D}_T(\widehat Y=y'\mid Y=y)$ (this is the crucial step — it uses the fact that the conditional distribution of a function of $Z$ given $Y$ only depends on $\mathcal{D}(Z\mid Y)$). Then the expression collapses to
$$\sum_{j}\mathcal{D}_S(\widehat Y\ne Y\mid Y=j)\cdot(\mathcal{D}_S(Y=j) + \mathcal{D}_T(Y=j)) \le \max_j\mathcal{D}_S(\widehat Y\ne Y\mid Y=j)\cdot 2 = 2\,\mathrm{BER}_{\mathcal{D}_S}.$$
The total mass of $\mathcal{D}_S(Y=j) + \mathcal{D}_T(Y=j)$ summed over $j$ is 2 because each is a probability distribution. **The proof is 5 lines long and the key step is a 1-line consequence of GLS.** This is in sharp contrast to Zhao 2019's impossibility proof which needed JS-distance Pinsker bounds.

### Theorem 3.3 — sufficient condition for GLS (clustering implies sufficiency)

> **Theorem 3.3 (Clustering structure implies sufficiency).** Let $Z = g(X)$ such that $\mathcal{D}_T(Z) = \mathcal{D}_S^{\mathbf{w}}(Z)$, where $\mathcal{D}_S^{\mathbf{w}}$ denotes the reweighted source marginal with weights $w_y$. Assume $\mathcal{D}_T(Y=y)>0$ for all $y$. If there exists a partition $\mathcal{Z} = \bigcup_{y\in\mathcal{Y}}\mathcal{Z}_y$ such that $\mathcal{D}_S(Z\in\mathcal{Z}_y\mid Y=y) = \mathcal{D}_T(Z\in\mathcal{Z}_y\mid Y=y) = 1$ for all $y$, then $Z = g(X)$ satisfies GLS.

**Assumptions**:
1. The reweighted source marginal matches the target marginal: $\mathcal{D}_T(Z) = \mathcal{D}_S^{\mathbf w}(Z)$.
2. Target label marginals have full support: $\mathcal{D}_T(Y=y)>0$ for all $y$.
3. **Clustering assumption**: there exist disjoint regions $\mathcal{Z}_y \subset\mathcal{Z}$ (one per class) that support the class-conditional distributions in **both** source and target.

**What this says**: If there exists a partition of the feature space such that all instances with label $y$ (from either domain) fall in the region $\mathcal{Z}_y$, then aligning the *reweighted* source marginal to the target marginal is **sufficient** to guarantee full GLS. This is the key theoretical justification for the algorithm: instead of trying to align the (much higher-dimensional) class-conditional distributions, you can estimate class weights and align the reweighted marginals — and if the clustering assumption holds, you get GLS "for free."

**Proof sketch (App A.7)**: From $\mathcal{D}_T(Z) = \sum_y\mathcal{D}_T(Y=y)\mathcal{D}_T(Z\mid Y=y) = \sum_y\mathcal{D}_T(Y=y)\mathcal{D}_S(Z\mid Y=y)$ and the partition property, show that for any measurable $E\subset\mathcal{Z}_y$, $\mathcal{D}_T(Z\in E\mid Y=y) = \mathcal{D}_S(Z\in E\mid Y=y)$. The partition makes $\mathcal{D}_S(Z\in E\mid Y=y')=0$ for $y'\ne y$, which lets you extract the $y$-th term cleanly from the sum.

**Caveat I want to flag for our project**: "Clustering" here means a **hard** partition — instances of different classes have disjoint representation supports. This is a strong assumption. If representations have any overlap between classes (e.g., because of noise or ambiguous examples), the theorem does not directly apply. TZWG acknowledge this is "may seem strong, but it is consistent with the goal of reducing classification error."

### Theorem 3.4 — the quantitative / approximate version of GLS

> **Theorem 3.4.** Let $\widehat Y = h(Z)$, $\gamma := \min_{y\in\mathcal{Y}}\mathcal{D}_T(Y=y)$, and $w_M := \max_{y\in\mathcal{Y}}w_y$. For $\widetilde Z = Z$ or $\widetilde Z = \widehat Y\otimes Z$:
> $$\max_{y\in\mathcal{Y}} d_{\mathrm{TV}}(\mathcal{D}_S(Z\mid Y=y), \mathcal{D}_T(Z\mid Y=y)) \;\le\; \frac{w_M\varepsilon_S(\widehat Y) + \varepsilon_T(\widehat Y) + \sqrt{8D_{\mathrm{JS}}(\mathcal{D}_S^{\mathbf w}(\widetilde Z)\Vert\mathcal{D}_T(\widetilde Z))}}{\gamma}.$$

**What this bounds**: The worst-case total-variation distance between class-conditional feature distributions (i.e., the violation of GLS) in terms of (i) source error, (ii) target error, and (iii) the JS divergence between the **reweighted** source marginal and the target marginal in feature space.

**Why this is important**: It says that if the reweighted source marginal is matched to the target marginal ($D_{\mathrm{JS}}\to 0$) and classifier errors are small, then GLS holds **approximately**. This is what makes the algorithm provably sensible: minimizing the adversarial reweighted alignment loss drives us toward GLS, which in turn gives us the Theorem 3.2 joint-error bound.

**Assumptions**:
1. $\gamma > 0$ (every target class has nonzero probability).
2. $\mathbf{w}$ finite ($w_M < \infty$).
3. No clustering assumption — this is the weakest of the three sufficient conditions.

**Proof sketch (App A.8)**: For any measurable $E\subset\mathcal{Z}$ and label $y$, decompose
$$|\mathcal{D}_S(Z\in E\mid Y=y) - \mathcal{D}_T(Z\in E\mid Y=y)| \le \frac{1}{\gamma}|\mathcal{D}_S(Z\in E, Y=y)w_y - \mathcal{D}_T(Z\in E, Y=y)|.$$
Then split the numerator through three terms by inserting $\mathcal{D}_T(Z\in E, \widehat Y=y)$ and $\mathcal{D}_S^{\mathbf w}(Z\in E,\widehat Y=y)$ as intermediaries. The three pieces bound to $\varepsilon_T$, $w_M\varepsilon_S$, and $d_{\mathrm{TV}}(\mathcal{D}_S^{\mathbf w}(Z), \mathcal{D}_T(Z))$ respectively. Finally, Pinsker-like bound $d_{\mathrm{TV}}\le\sqrt{8 D_{\mathrm{JS}}}$ (Briët-Harremoës [10]) converts TV to JS. Combined with Theorem 3.2 under matched features, this even gives **equivalence** (i.e., successful feature-marginal matching + zero errors $\Leftrightarrow$ GLS).

## The estimation procedure

### Necessary condition (Lemma 3.1)

> **Lemma 3.1 (Necessary condition for GLS).** If $Z = g(X)$ satisfies GLS, then
> $$\mathcal{D}_T(\widetilde Z) = \sum_{y\in\mathcal{Y}} w_y\cdot\mathcal{D}_S(\widetilde Z, Y=y) =: \mathcal{D}_S^{\mathbf w}(\widetilde Z),$$
> where $\widetilde Z$ verifies either $\widetilde Z = Z$ or $\widetilde Z = \widehat Y\otimes Z$ and $w_y = \mathcal{D}_T(Y=y)/\mathcal{D}_S(Y=y)$.

### The confusion-matrix inversion estimator (Lemma 3.2)

> **Definition 3.5.** Let $\mathbf{C}\in\mathbb{R}^{|\mathcal Y|\times|\mathcal Y|}$ with $\mathbf{C}_{y,y'} := \mathcal{D}_S(\widehat Y=y, Y=y')$ (source confusion matrix, joint), and $\boldsymbol\mu\in\mathbb{R}^{|\mathcal Y|}$ with $\mu_y := \mathcal{D}_T(\widehat Y=y)$ (target prediction marginal).

> **Lemma 3.2.** If GLS is verified and if the confusion matrix $\mathbf C$ is invertible, then $\mathbf w = \mathbf C^{-1}\boldsymbol\mu$.

**Proof (App A.9)**: Under GLS, $\mathcal{D}_S(\widehat Y=h(Z)\mid Y=y) = \mathcal{D}_T(\widehat Y=h(Z)\mid Y=y)$ for all $y$ (because $\widehat Y$ is a function of $Z$). Then
$$\mu_y = \mathcal{D}_T(\widehat Y=y) = \sum_{y'}\mathcal{D}_T(\widehat Y=y\mid Y=y')\mathcal{D}_T(Y=y') = \sum_{y'}\mathcal{D}_S(\widehat Y=y\mid Y=y')\mathcal{D}_T(Y=y') = \sum_{y'}\mathbf{C}_{y,y'}w_{y'},$$
giving $\boldsymbol\mu = \mathbf{C}\mathbf{w}$, hence $\mathbf w = \mathbf C^{-1}\boldsymbol\mu$.

### QP-based robust version (Eq. 5)

Matrix inversion is unstable with finite samples, so they instead solve a quadratic program:
$$\min_{\mathbf w}\tfrac{1}{2}\lVert\hat{\boldsymbol\mu} - \hat{\mathbf C}\mathbf w\rVert_2^2 \quad\text{s.t.}\quad \mathbf w\succeq 0,\quad\mathbf w^\top\mathcal{D}_S(Y) = 1.$$
Complexity: $O(|\mathcal Y|^3)$ per solve, so $O(k^3)$ in the class count. For $k=65$ (Office-Home) this is about 100 ms, negligible.

### The IWDAN / IWCDAN / IWJAN algorithm (Algorithm 1)

**Inputs**: source $(x_S,y_S)$, target $x_T$, base DA networks $g_\theta, h_\phi, d_\psi$.

Outer loop over epochs. Inner loop over batches:
1. **Sample** a source and target batch.
2. **Maximize** the **reweighted** DA loss w.r.t. the discriminator $\psi$: $\mathcal L_{DA}^{\mathbf w} = -\frac{1}{s}\sum w_{y_S^i}\log(d_\psi(g_\theta(x_S^i))) + \log(1-d_\psi(g_\theta(x_T^i)))$ (Eq. 7).
3. **Minimize** the reweighted DA loss and reweighted classifier loss w.r.t. $\theta,\phi$: $\mathcal L_C^{\mathbf w}(x_S^i,y_S^i) = -\frac{1}{s}\sum \frac{w_{y_S^i}}{k\mathcal{D}_S(Y=y_S^i)}\log(h_\phi(g_\theta(x_S^i))_{y_S^i})$ (Eq. 8).
4. **Update estimators** $\hat{\mathbf C}, \hat{\boldsymbol\mu}$ by exponential moving average of per-batch confusion matrices and target predictions.
5. **At epoch end**, solve QP to get $\mathbf w_{t+1} = \lambda\cdot\mathrm{QP}(\hat{\mathbf C},\hat{\boldsymbol\mu}) + (1-\lambda)\mathbf w_t$ (where $\lambda=0.5$ in practice).

**Key observation**: The weight update is **asymptotic**, not a fixed point. Lemma 3.3 says that if training has converged to $\varepsilon_S(h\circ g)=0$ and $D_{\mathrm{JS}}(\mathcal{D}_S^{\mathbf w}(Z),\mathcal{D}_T(Z))=0$, then the estimated $\mathbf w$ equals the true $\tilde{\mathbf w}$. But during training, the weight estimation and the alignment co-evolve in a coupled dynamical system. Lemma B.1 gives a partial convergence result under the additional assumption $\min(\tilde w_y\mathcal{D}_S(Y=y),\mathcal{D}_T(Y=y))\le\mu_y\le\max(\tilde w_y\mathcal{D}_S(Y=y),\mathcal{D}_T(Y=y))$, showing monotone improvement $\lVert\mathbf w_{t+1} - \mathbf w^*\rVert \le \lVert\mathbf w_t - \mathbf w^*\rVert$. **They explicitly state "the exact dynamics of $\mathbf w$ are complex, and we do not claim understand them fully. ... the dynamics are also inherently linked to the success of domain adaptation, which to this day remains an open problem."**

## When GLS holds and when it fails

The paper is explicit about both.

**When GLS is reasonable**:
- Classification tasks where the same semantic classes exist in both domains (same label set).
- Tasks where a rich enough representation class can create cluster-structured features (Theorem 3.3 regime).
- Tasks where classes are well-separated in feature space (Theorem 3.4 regime with small $d_{\mathrm{TV}}$ per class).
- Real-world DA benchmarks (Office-31, Office-Home, Visda, Digits) — empirically, IWDAN/IWCDAN always matches or beats the base DA method, suggesting GLS is at least approximately satisfied after training.

**When GLS fails**:
- **Partial DA** (a strict subset of source classes appear in target, so some $\mathbf w_y=0$) — the authors note this is covered by related work [11,12,13] and can be handled as a special case of GLS with sparse weights.
- **Disjoint input distributions** (e.g., synthetic → real images when the representations are not rich enough to create class clusters) — the paper mentions Shrivastava [52] and Zhang [62] as cases where label shift (and by extension naive GLS application at the input level) fails. The reweighted feature alignment helps but convergence to true GLS is not guaranteed.
- **Incorrect number of classes / novel classes in target** — the $\mathbf w$ vector has fixed dimension $|\mathcal Y|$, so novel target classes break the framework. The paper does not address this.
- **High class count + small target sample**: the confusion-matrix inversion is numerically unstable; the QP regularization helps but does not eliminate the issue.
- **Non-injective confusion matrix**: Lemma 3.2 requires $\mathbf C$ invertible. If the source classifier is too poor to distinguish some classes (rank-deficient $\mathbf C$), weights cannot be estimated.

**Domain generalization (multiple source domains, unlabelled target)**: Explicitly mentioned in Section 6 "Future Work" as a "more challenging but also more interesting future direction" — **not handled by the current framework**.

## Empirical validation

### Setup
- **Datasets**: Digits (MNIST ↔ USPS, 2 tasks), Visda (synthetic→real, 1 task), Office-31 (6 tasks, 31 classes), Office-Home (12 tasks, 65 classes), and artificial subsampled versions (sDigits, sVisda, sO-31, sO-H) where one domain has 30% of samples for half the classes, to create a controlled $D_{\mathrm{JS}}(\mathcal{D}_S^Y,\mathcal{D}_T^Y)$ signal.
- **Algorithms**: 3 base DA methods (DANN, CDAN, JAN) + their importance-weighted versions (IWDAN, IWCDAN, IWJAN) + oracle versions (IWDAN-O, etc.) that use the true weights instead of the estimator.

### Results
- **Full datasets (Table 2 of paper)**: Average gains are small but consistent. IWDAN beats DANN by 1.75, 1.64, 1.16, 2.65% on Digits, Visda, Office-31, Office-Home; IWCDAN beats CDAN by 0.18, 0.89, 0.07, 1.07%. On 85-100% of individual (seed, task) combinations, the weighted version outperforms the base.
- **Subsampled datasets (Table 2, sX columns)**: Gains are much larger. IWDAN beats DANN by 9.3, 7.33, 6.43, 5.58% on sDigits, sVisda, sO-31, sO-H. IWCDAN beats CDAN by 4.99, 5.64, 2.26, 4.49%. **IWJAN beats JAN by up to 6.48% on sO-H.**
- **JSD correlation (Fig. 1)**: The improvement from IWDAN over DANN correlates strongly and linearly with $d_{\mathrm{JS}}(\mathcal{D}_S^Y,\mathcal{D}_T^Y)$. This is exactly what the theory predicts — the worse the label-marginal mismatch, the more the correction helps.
- **Weight estimation convergence (Fig. 2)**: The Euclidean distance between estimated and true weights decreases monotonically for IWDAN, reaches near-zero for IWDAN-O (as expected, since oracle), and stays high (~2.16) for vanilla DANN. Both weight and accuracy improve together.
- **Ablations (Table 3)**: Gains come primarily from the reweighted adversarial loss for DANN; for CDAN, both reweighting the classifier and the adversary help.
- **Per-class diagnostics (Tables 17, 18, 19)**: For the subsampled sU→M digit task, **DANN confuses under-represented source classes (digits 1, 3, 4) with target-over-represented ones (8, 5, 9) exactly as predicted by Theorem 2.1**: to match marginals despite mismatched labels, the network has to mislabel. IWDAN and IWDAN-O do not show this pattern.

### What I find empirically convincing
1. The **JSD correlation result (Fig. 1)** is a strong signature that the theory is capturing the right failure mode.
2. The **Table 17 confusion matrix for DANN** is a smoking gun for the Zhao 2019 impossibility — you can see the exact pattern predicted by the theorem, in the exact classes predicted.
3. The **oracle vs. estimated gap is small** on most datasets (IWDAN-O is only marginally better than IWDAN), suggesting the weight estimator actually works.

### What I find empirically unconvincing
1. **Gains on full (unsubsampled) datasets are small**, often less than a percentage point. Real-world DA benchmarks may already have nearly-balanced label distributions where the correction is nearly trivial.
2. **The subsampling is artificial** — picking 30% of half the classes creates a very specific kind of label shift that may not match real-world label drift.
3. **Convergence is not proven, only observed** (Fig. 2). There are no convergence guarantees on the joint training of $g,h,\mathbf w$.
4. **No ImageNet-scale or non-image experiments.** The framework is in principle applicable to any DA task but is only validated on smallish classification benchmarks.

## Limitations

Direct from the paper (Sec 6, Broader Impact):

> "our method is a variation over existing deep learning algorithms. As such, it carries with it the uncertainties associated to deep learning models, in particular a lack of interpretability and of formal convergence guarantees."

> "the failure in the weight estimation of some classes might result in poor performance on those." (i.e., estimator errors on specific classes cascade into per-class accuracy drops)

> "our framework is a variation over existing deep learning algorithms" (no new architecture, no new loss beyond reweighting)

Things they do **not** call out but I think are real limitations:

1. **GLS is an assumption about the learned $g$, not a property the algorithm enforces.** The algorithm only enforces the *necessary* condition $\mathcal{D}_S^{\mathbf w}(Z) = \mathcal{D}_T(Z)$ (Lemma 3.1). Whether this implies the full GLS depends on assumptions like clustering (Thm 3.3) or small errors (Thm 3.4) that are themselves unverifiable at train time. So the practical guarantee is: *if* your features end up clustering by class *and* your estimator converges, *then* Thm 3.2 gives you a bound. There is no certificate.

2. **Weights are estimated on the source classifier's own predictions.** This creates a self-referential loop: if the source classifier is biased, $\mathbf C$ and $\boldsymbol\mu$ are biased, $\mathbf w$ is biased, the reweighted alignment drifts, etc. Lemma B.1 shows this can be locally monotone but there is no global guarantee.

3. **Fixed class set.** No open-set, no partial, no universal DA.

4. **Discrete classification only.** The entire framework assumes $Y\in[k]$ finite. It does not directly extend to regression or structured prediction.

5. **No finite-sample guarantees.** All theorems are population-level. The appendix gives consistency of the domain adversarial loss (Lemma A.1) but no concentration / Rademacher-style bounds on the final target error.

## Connection to identifiable representation learning

**TZWG does NOT connect GLS to identifiable representation learning.** This is the most important observation for our project. The paper is purely a **conditional distribution matching** framework:
- There is no notion of a "true" latent variable model $p(X\mid Z^*)$ with identifiable $Z^*$.
- $Z = g(X)$ is just whatever a neural network computes; its semantic meaning is not constrained.
- The guarantee is purely extrinsic: if $g$ happens to satisfy (some sufficient condition for) GLS, the joint error is bounded. Nothing is said about *why* $g$ would satisfy it or what $Z$ represents.
- Clustering (Thm 3.3) is the closest the paper gets to a "semantic" assumption — it requires a partition of $\mathcal{Z}$ aligned with true class labels. But this is not identifiability in the iVAE / causal sense; it is a hard geometric partition.

**Implication for our project**: There is a **gap** here that looks like an opportunity. iVAE / Khemakhem-style identifiability gives a structural guarantee on $Z$ (recoverability up to a known equivalence class), and this is a **much stronger** property than GLS requires. If our identified $Z^*$ is a function of $Y$ (or vice versa) in an identifiable way, GLS is likely either (i) automatic, or (ii) combinable with GLS to get a sharper bound. The paper does **not** explore this direction, which means it is wide open.

## Relevance to our project (Transfer Identifiability Theorem)

This is the **load-bearing note for our Theorem 1 draft**. The planning context (Task #25) is that we want to prove a "Transfer Identifiability" result that says: if we learn an identifiable $Z^*$ from data in source, it is useful for downstream task transfer in target. Zhao 2019 is the canonical obstacle we must face. TZWG is how people face it.

### Question 1: Can we use GLS to escape Zhao 2019 in our setting?

**Yes, but with caveats.** GLS gives us the right target: instead of trying to make our representation $\mathcal{D}^{Z}$ invariant across source and target (which Zhao 2019 says is a trap), we should try to make $\mathcal{D}(Z\mid Y=y)$ invariant for each task label $y$. In a robot-learning context, "Y" is typically the task / subgoal / language instruction. So the GLS analogue would be: **class-conditional feature invariance at the task level**.

**Caveat**: GLS assumes a discrete, fixed $\mathcal Y$. Robot tasks are often continuous (end-effector pose, trajectory), partially specified (language), or open-ended (new skills at test time). A clean GLS statement requires us to either (i) discretize tasks, (ii) generalize GLS to continuous $Y$ (which TZWG don't do — this would be a technical contribution), or (iii) restrict to a fixed task set. Option (ii) is interesting and may be a subtheorem in our paper.

### Question 2: What conditions would we need on the identified task representation?

For GLS to hold on our identified representation $Z^*$, we would need:
1. **Task-conditional invariance**: The distribution of $Z^*$ given task label must match between training (source) and deployment (target) environments. If $Z^*$ captures a truly identifiable causal factor of the task, this should be approximately true — the task-relevant invariants are the same on- and off-training. But if $Z^*$ leaks environmental factors (lighting, camera pose, etc.), it will fail.
2. **Sufficient richness**: The representation must be expressive enough to create per-class clustering (Thm 3.3) or low per-class TV (Thm 3.4). Identifiability alone does not imply this; you also need the class structure to be preserved by the identified map.
3. **Label marginal access**: To apply the bound at test time, you either need access to target label marginals (via unlabelled target data + an estimator like Lemma 3.2) or you need a side channel (e.g., language supervision) that gives you $\mathcal{D}_T^Y$.

### Question 3: Is there a way to combine GLS with iVAE-style identifiability?

**Yes, and this is where I think the theorem opportunity sits.** Sketch:

- iVAE identifies $Z^*$ up to an affine transformation (or more generally, a known equivalence class) given auxiliary information (typically $Y$, the task label).
- If $Z^*$ is identified from auxiliary $Y$, then by construction $p(Z^*\mid Y)$ is the same up to an invertible map across the source distribution used in training. This is a **stronger** condition than GLS: identifiability gives you $p(Z^*\mid Y)$ structure, not just distributional equality.
- **Conjecture for Theorem 1**: Under iVAE-style identifiability of $Z^*$ via auxiliary $Y$, GLS holds for $Z^*$ across any two distributions whose auxiliary $Y$ marginal is free to vary but whose conditional $p(X\mid Z^*,Y)$ is invariant (which is the DGM's invariance, not additional). Then Theorem 3.2 of TZWG gives a joint-error bound by $2\,\mathrm{BER}_{\mathcal D_S}(\widehat Y\Vert Y)$.
- **Open technical issue**: iVAE identifies up to a nuisance (affine) transformation. Does Thm 3.2 still hold under this residual ambiguity? I think yes, because $\mathrm{BER}$ is invariant to invertible transformations of $Z$ applied before $h$ (the classifier can absorb them), but this needs a careful lemma.

### Question 4: What are the gaps that we'd need to fill?

Concretely, to turn TZWG into a Transfer Identifiability Theorem for our project, we need:
1. **Lift GLS from discrete $Y$ to our setting.** Either a continuous version of GLS with a notion of "effective class" (e.g., discretize task via a conditional density), or a finite-task regime where the theorem directly applies. (~1 page of new work.)
2. **Chain iVAE identifiability into GLS.** Show: iVAE-identifiable $Z^*$ + benign conditions $\Rightarrow$ GLS holds for $Z^*$. This requires handling the affine-transformation ambiguity. (~1 new lemma.)
3. **Estimator for $\mathbf w$ in our regime.** The confusion-matrix estimator assumes discrete classes. If we discretize tasks we can reuse it, otherwise we need a density-ratio estimator on the task space (which has its own literature — Sugiyama et al., KLIEP, etc.).
4. **Finite-sample bound.** TZWG is population-level; for ICML 2027 we want a PAC-style bound that ties everything to $n$, generalization error, and iVAE identifiability sample complexity.
5. **Empirical corroboration on robot tasks.** TZWG show a beautiful confusion-matrix diagnostic (Table 17) that the Zhao impossibility is real; we should replicate this on robot policy transfer (e.g., MetaWorld source → LIBERO target) to show the same pathology exists in our setting.

### What TZWG gives us that we should cite
- **Theorem 3.2** is the cleanest form of "GLS implies transferable bound." We will cite this as the central inspiration.
- **Theorem 2.1 / Theorem 4.3 of Zhao 2019** is the impossibility we must escape. Will cite both.
- **Theorem 3.4** is the approximate version we may need for the case when GLS holds only approximately (e.g., due to finite-sample estimation of $Z^*$).
- **Algorithm 1** is an existence proof that the theory can be made practical — useful for the experimental section.

### What TZWG does NOT give us
- **No identifiability.** They do not engage with whether $Z$ represents anything meaningful; they only care about conditional distributional properties. Our theorem contribution is precisely in filling this gap.
- **No continuous / structured $Y$.** Their framework is crisply for discrete classification only.
- **No multi-view / egocentric data structure.** Our setting has natural two-view structure (ego + exo, or robot + human); TZWG is single-view. Multi-view identifiability (Yao 2024, 2025) is orthogonal to their framework.
- **No compositionality over tasks.** TZWG treats tasks as atomic labels. We probably want compositional task representations (trajectory, language, subgoal decomposition).

## Open questions

1. **Can GLS be weakened to "approximate GLS" with a quantified gap?** Theorem 3.4 is a step in this direction, but the bound still requires clean estimators of $\mathbf w$ and classifier errors. What is the right version for the small-sample regime?

2. **What class of generative models automatically produces representations satisfying GLS?** iVAE seems like a candidate but I am not sure. The more general question is: under what structural assumptions on the data-generating process is a learned $Z^*$ guaranteed to satisfy GLS for downstream tasks?

3. **Is there a Lipschitz / metric version?** The current GLS is "equality of class-conditional distributions." A Lipschitz version — "class-conditional distributions are $\epsilon$-close in some metric" — would give robustness. Theorem 3.4 provides this in TV / JS; is there a Wasserstein version?

4. **How does the weight estimation interact with the identifiability guarantee?** If $Z^*$ is identified up to an equivalence class, the confusion matrix $\mathbf C$ (and hence $\mathbf w$) depends on which element of the class we picked. Does the equivalence class have a canonical representative that makes the estimator stable?

5. **Can we handle novel target classes?** All of TZWG is closed-set. Our robot setting often has novel skills at test time (few-shot learning, language-instructed new tasks). The framework would need to extend to handle unseen $y$ values, which probably requires a continuous $Y$ formulation.

6. **What is the sample complexity?** TZWG does not provide finite-sample bounds. For a paper claim, we need $O(\text{poly}(k,1/\epsilon))$-style guarantees on target error as a function of source sample size, target unlabelled sample size, and the GLS violation.

7. **Where does the prediction head $h$ come from in the target domain?** TZWG assume $h$ is shared across source and target (it is part of the learned network). If at test time we want a task-specific head (e.g., a language-conditioned policy), the framework needs extension.

8. **Does GLS compose under downstream fine-tuning?** If we pretrain $g$ to satisfy GLS for a distribution pair $(\mathcal D_S, \mathcal D_T)$, then fine-tune $h$ on a new task, does GLS still hold for the new task? This seems important for pretraining-based robotics.

## Verification gaps

Things I am **certain** about (verified verbatim from the downloaded PDF):
- Author list (Tachet des Combes, Zhao, Wang, Gordon — NeurIPS 2020, arXiv 2003.04475).
- All theorem statements (2.1, 3.1, 3.2, 3.3, 3.4) and lemma statements (3.1, 3.2, A.1, A.2, B.1) are transcribed directly from the PDF text.
- All proofs were read in full from Appendix A.
- The Zhao 2019 Theorem 4.3 statement is transcribed from the Zhao 2019 PDF (arXiv 1901.09453) which I also downloaded and read (pages 5-11 in particular for Sec 4.1 and Thm 4.3).

Things I am **less certain** about:
- **My paraphrasing of the proofs** — the proof sketches above are my condensed version, not verbatim copies. They may be slightly imprecise; for a paper draft we should re-verify each step.
- **The clustering assumption is "strong"** — this is my interpretation, not a direct quote. The paper says "the bound is in sharp contrast with upper bounds from previous work" but does not call clustering strong; I am importing this judgment.
- **"No identifiability"** — I searched the paper for the word "identifiable" / "identifiability" / "iVAE" / "nonlinear ICA" and found zero matches. This is a strong claim but only verified by keyword search. There may be an implicit connection I missed.
- **The exact dynamics of the weight estimator** — TZWG explicitly say "we do not claim to understand them fully." My Lemma B.1 summary is what they show; the rest is their own disclaimer.
- **Theorem 2.1 of TZWG vs. Theorem 4.3 of Zhao 2019**: they are extensions of each other. TZWG Thm 2.1 handles $k$-class and the CDAN outer product; Zhao 2019 Thm 4.3 is binary with $\widetilde Z = Z$. I treated them as "the same statement generalized," but for our paper we may need to cite both for maximum rigor.
- **Our project applicability claims**: the "Relevance to our project" section is heavily my own speculation. The claims about iVAE + GLS are conjectures, not theorems I have proven. Do not copy these into a paper without deriving them first.

### What I did not read
- The Zhao 2019 appendix (pages 12-21) — I only read the main body through Thm 4.3. The full proof of Zhao 2019 Thm 4.3 is in Sec 4.3 of that paper; the details may matter if we want to adapt the proof technique.
- TZWG Section B.6-B.9 details on the 100-task subsampling generation — I read the summary but not the exact methodology. Relevant if we want to replicate.
- Related work (Section 5) was only skimmed; I took the paper's own framing of the literature at face value.

### What I would double-check before publication
1. Theorem 3.2's proof — specifically that the 1-line GLS-to-predictor step is rigorous (i.e., that $\widehat Y = h(Z)$ being a function of $Z$ really implies the per-class classification probabilities are equal). I believe it is, but it deserves scrutiny because it is doing all the heavy lifting.
2. Whether Theorem 3.3 generalizes to "soft" partitions (distributions with overlap). My suspicion is no, but it may with extra assumptions.
3. The $\lambda=0.5$ EMA update for weights in Algorithm 1 — this is a hyperparameter choice that affects convergence and is not theoretically motivated.

## Key file paths

- Downloaded PDF: `/tmp/paper_dl/combes_2020.pdf` (632 KB, 33 pages)
- Zhao 2019 cross-reference PDF: `/tmp/paper_dl/zhao_2019.pdf` (702 KB, 21 pages)
- This note: `/home/zhiyuan/Codes/video-prediction-policy/refine-logs/theorem_dev/paper_notes/combes_2020.md`
- Project theorem dev directory: `/home/zhiyuan/Codes/video-prediction-policy/refine-logs/theorem_dev/`
- Relevant project task: Task #24 (this note) and Task #25 (synthesizing deep reads into Theorem 1 sketch)
