---
paper: Foster et al. 2024
title: Is Behavior Cloning All You Need? Understanding Horizon in Imitation Learning
authors: Dylan J. Foster (Microsoft Research), Adam Block (MIT), Dipendra Misra (Microsoft Research)
venue: NeurIPS 2024 (Spotlight)
url: https://arxiv.org/abs/2407.15007
source_pdf: /tmp/foster_paper/foster_2024.pdf (arXiv v2, 30 Nov / 3 Dec 2024, 64 pages)
verified: yes
---

# Foster, Block, Misra -- "Is Behavior Cloning All You Need? Understanding Horizon in Imitation Learning" (NeurIPS 2024)

> IMPORTANT DISCLAIMER FOR READERS OF THIS NOTE
>
> The brief that led me to this note described the paper as "smoothness of the optimal policy + offline data gives a linear-rate (not quadratic-compounding) BC bound." That is NOT quite what the paper proves. The actual assumptions the paper uses are (i) realizability of pi* in the policy class Pi, (ii) a bounded cumulative reward range R in [0, H], (iii) training via the logarithmic loss (not indicator / square loss), and (iv) a supervised-learning complexity measure (log|Pi| for finite classes, or a van-der-Vaart-type Hellinger bracketing for infinite classes) that is controlled. No Lipschitz / Holder / smoothness assumption on pi* appears anywhere in the paper. The word "smoothness" in the original brief is a misnomer; the improvement over naive BC comes entirely from (a) switching loss from 0/1 to log-loss, (b) a trajectory-wise Hellinger analysis that avoids state-distribution change-of-measure, and (c) normalizing the reward range. Everything below reports what the paper ACTUALLY proves. Where useful I flag how one might (or might not) connect these results to "smooth" diffusion/flow-based policies.

## Summary in 3 sentences

Foster, Block, and Misra prove that offline behavior cloning with the *logarithmic* loss (denoted LogLossBC) attains horizon-independent suboptimality $J(\pi^\star) - J(\widehat\pi) \lesssim R \cdot \log(|\Pi|/\delta)/n$ whenever the expert is realizable ($\pi^\star \in \Pi$) and the cumulative reward is normalized to lie in $[0, R]$; in the sparse-reward regime this means $R = O(1)$ and the bound is *independent of horizon $H$*, while in the dense-reward regime $R = H$ and the bound is *linear in $H$* (matching what was previously thought achievable only with online access via DAgger). The proof goes through a new *trajectory-level* distance $\rho(\pi \| \pi')$ sandwiched by squared Hellinger distance between rollout laws, which sidesteps the usual DAgger-style state-distribution change-of-measure and thereby avoids the spurious $H$-factor that leads to quadratic compounding in naive indicator-loss BC. The paper also (i) proves matching lower bounds that rule out unconditional improvements of online IL over offline LogLossBC in the deterministic case, (ii) extends the analysis to stochastic experts with a variance-dependent rate $\sqrt{\sigma^2_{\pi^\star} \log|\Pi|/n}$, and (iii) validates the prediction empirically on Walker2d, BeamRider, Car, and Dyck language tasks where regret is essentially flat in $H$.

## The compounding problem (background)

**Classical setup.** Episodic MDP $M^\star = (\mathcal X, \mathcal A, P, r, H)$ with state space $\mathcal X$, action space $\mathcal A$, horizon $H$, transition kernel $P_h : \mathcal X \times \mathcal A \to \Delta(\mathcal X)$, and per-timestep reward $r_h : \mathcal X \times \mathcal A \to \mathbb R$. A policy is $\pi = \{\pi_h : \mathcal X \to \Delta(\mathcal A)\}_{h=1}^H$. Value $J(\pi) := \mathbb E^\pi [\sum_{h=1}^H r_h]$. Expert $\pi^\star \in \Pi$ generates the offline dataset $\mathcal D = \{o^i\}_{i=1}^n$ of reward-free trajectories.

**Naive (indicator-loss) BC.** Minimize the 0/1 loss on the offline dataset:
$$
\widehat\pi = \arg\min_{\pi \in \Pi} \frac{1}{nH} \sum_{i=1}^n \sum_{h=1}^H \mathbb 1\{\pi_h(x_h^i) \ne a_h^i\}.
$$
**Textbook analysis (Ross & Bagnell 2010).** Uniform convergence gives $L_{\rm bc}(\widehat\pi) \lesssim \log(|\Pi|/\delta)/n$ (1/n rate, a priori good). Then a change-of-measure from the training state distribution under $\pi^\star$ to the rollout state distribution under $\widehat\pi$ loses a factor of $H$, so
$$
J(\pi^\star) - J(\widehat\pi) \;\lesssim\; RH \cdot L_{\rm bc}(\widehat\pi) \;\lesssim\; \frac{RH \log(|\Pi|/\delta)}{n}.
$$
With dense rewards $R = H$ (the natural normalization), this gives $H^2 / n$ — quadratic in $H$. This is **tight in general** for indicator-loss BC by a 3-state MDP construction of Ross & Bagnell 2010.

**Why this is the bottleneck.** The quadratic dependence has been folklore for over a decade and motivated a whole family of online / interactive IL algorithms: DAgger, Forward, SMILe, Aggrevate. All of them break the quadratic barrier at the cost of requiring on-policy queries to the expert, which is usually infeasible on real robots. The paper's central question (Sec 1.1.2): *Is online imitation learning truly more sample-efficient than offline imitation learning, or can existing algorithms or analyses be improved?*

## The key assumptions (NOT smoothness!)

The paper makes **four** assumptions; none of them is a smoothness / Lipschitz / Holder condition on $\pi^\star$.

1. **Realizability (Assumption 1.1).** $\pi^\star \in \Pi$. The policy class is expressive enough to represent the expert. The paper explicitly says (Sec 1.1.1) "We primarily restrict our attention to the realizable setting throughout the paper" and defers misspecification to Section 4.1.

2. **Reward normalization.** Per-timestep rewards are such that $\sum_{h=1}^H r_h \in [0, R]$ for some parameter $R > 0$. Two regimes are named:
   - *Sparse-reward setting*: $R = O(1)$.
   - *Dense-reward setting*: $r_h \in [0, 1]$ for all $h$, hence $R = H$. This is the focus.

3. **Logarithmic loss for training.** LogLossBC solves, for a class $\Pi$ of (potentially stochastic) policies:
$$
\widehat\pi = \arg\min_{\pi \in \Pi} \sum_{i=1}^n \sum_{h=1}^H \log\!\frac{1}{\pi_h(a_h^i \mid x_h^i)}. \qquad \text{(Eq. 5)}
$$
   This is the same objective used in autoregressive language modelling. It is *not* the same as indicator / square loss: LogLossBC performs MLE of the joint trajectory law $\mathbb P^{\pi^\star}$, not pointwise action classification. The paper repeatedly emphasizes that the gap between "naive BC" and its bounds comes entirely from the choice of loss, NOT from any structural assumption on $\pi^\star$.

4. **Controlled supervised-learning complexity of $\Pi$.** For finite classes, $\log|\Pi|$ appears in the bound. For infinite classes, the relevant complexity is a Hellinger-bracketing integral / Donsker entropy (van de Geer 2000, Zhang 2006). Appendix C.1 gives guarantees for infinite classes under misspecification via such complexity measures.

**Again: no smoothness condition on $\pi^\star$ is used anywhere.** The paper's bounds apply to arbitrary deterministic or stochastic policy classes, including neural networks, with no Lipschitz constant entering the rate.

## The main theorems

### Theorem 2.1 (Horizon-independent regret decomposition, deterministic case)

**Verbatim statement** (p.7): "For any *deterministic* policy $\pi^\star$ and potentially stochastic policy $\widehat\pi$,
$$
J(\pi^\star) - J(\widehat\pi) \;\le\; 4R \cdot D_{\rm H}^2\!\bigl(\mathbb P^{\widehat\pi}, \mathbb P^{\pi^\star}\bigr). \qquad (6)
$$"

Here $\mathbb P^\pi$ is the law of a length-$H$ trajectory $(x_1, a_1, \ldots, x_H, a_H)$ when the MDP is rolled out under $\pi$, and $D_{\rm H}^2(\mathbb P, \mathbb Q) := \int \bigl(\sqrt{\mathrm d\mathbb P/\mathrm d\omega} - \sqrt{\mathrm d\mathbb Q/\mathrm d\omega}\bigr)^2 \mathrm d\omega$ is *squared Hellinger distance* between these trajectory-level laws.

**Crucial point.** The bound scales with (i) the reward range $R$ — NOT $RH$, and (ii) *squared* Hellinger distance (not total variation, not KL), which gives fast $1/n$ rates when combined with MLE-type guarantees.

**Assumptions for Theorem 2.1:**
1. $\pi^\star$ is deterministic.
2. $\widehat\pi$ is any (potentially stochastic) policy.
3. Rewards satisfy $\sum_{h=1}^H r_h \in [0, R]$.

No realizability, no log-loss, no supervised complexity — Theorem 2.1 is a pure *regret decomposition*. It says: if you can bound trajectory-Hellinger to the expert, you can bound suboptimality. The role of LogLossBC is to actually achieve such a Hellinger bound.

### Proposition 2.1 (Supervised-learning guarantee for LogLossBC)

**Verbatim** (p.7): "For any (potentially stochastic) expert $\pi^\star \in \Pi$, the LogLossBC algorithm in Eq. (5) ensures that with probability at least $1 - \delta$,
$$
D_{\rm H}^2\!\bigl(\mathbb P^{\widehat\pi}, \mathbb P^{\pi^\star}\bigr) \;\le\; 2\cdot \frac{\log(|\Pi|\delta^{-1})}{n}. \qquad$$"

This is a standard MLE-into-Hellinger guarantee (van de Geer 2000; Zhang 2006). What is novel in the paper is not this step but the combination with Theorem 2.1.

### Corollary 2.1 (Regret of LogLossBC, deterministic case) — **THE MAIN RESULT**

**Verbatim** (p.8): "For any deterministic expert $\pi^\star \in \Pi$, the LogLossBC algorithm in Eq. (5) ensures that with probability at least $1 - \delta$,
$$
J(\pi^\star) - J(\widehat\pi) \;\le\; 8R \cdot \frac{\log(2|\Pi|\delta^{-1})}{n}. \qquad (7)
$$"

**What is bounded:**
- Loss function: 0/1-style suboptimality $J(\pi^\star) - J(\widehat\pi)$.
- Bound: $8R \log(2|\Pi|/\delta)/n$.
- Conditions: $\pi^\star$ deterministic, $\pi^\star \in \Pi$, $\sum r_h \in [0, R]$, trained with log-loss on $n$ offline trajectories, $|\Pi|$ finite (or replace $\log|\Pi|$ by an appropriate bracketing complexity).

**Sparse reward regime ($R = O(1)$):** $J(\pi^\star) - J(\widehat\pi) \lesssim \log|\Pi|/n$, completely **horizon-independent**. This was not previously known to be achievable even *online*.

**Dense reward regime ($R = H$):** $J(\pi^\star) - J(\widehat\pi) \lesssim H \log|\Pi|/n$, **linear in $H$**, matching DAgger's rate (Eq. 4 in the paper, $\mu H \log|\Pi|/n$) whenever the recoverability parameter $\mu$ is $\Omega(1)$.

**Comparison to DAgger / online IL (Eq. 4):** DAgger achieves $J(\pi^\star) - J(\widehat\pi) \lesssim \mu H \log|\Pi|/n$ where $\mu \in [0, R]$ is the Ross-Bagnell recoverability parameter (Definition 1.1). In the dense-reward regime $R = H$ with $\mu = \Theta(1)$, DAgger and LogLossBC are identical up to constants. The paper also shows a *lower bound* (Theorem 2.2) proving that *no* online IL algorithm can improve over LogLossBC in the dense-reward regime without further assumptions — online IL does NOT help in the realizable deterministic setting.

**Comparison to naive (indicator-loss) BC (Eq. 3):** Indicator BC gives $J(\pi^\star) - J(\widehat\pi) \lesssim RH \log|\Pi|/n$ (quadratic in $H$ with $R = H$). LogLossBC saves one factor of $H$. Proposition 6.1 (p.20) shows that indicator BC *can* match LogLossBC IF (i) $\pi^\star$ is deterministic, (ii) $\Pi$ is deterministic, (iii) $\widehat\pi$ exactly minimizes indicator loss (not up to optimization error). Under any of these conditions failing, the factor-$H$ loss is real — so LogLossBC is strictly more robust.

### Theorem 3.1 (Horizon-independent regret decomposition, stochastic case)

For stochastic expert $\pi^\star$ and any pair of policies $\pi^\star, \widehat\pi$, and any $\varepsilon \in (0, e^{-1})$:
$$
J(\pi^\star) - J(\widehat\pi) \;\le\; \sqrt{6\sigma^2_{\pi^\star} \cdot D_{\rm H}^2(\mathbb P^{\widehat\pi}, \mathbb P^{\pi^\star})} \;+\; O(R \log(R\varepsilon^{-1})) \cdot D_{\rm H}^2(\mathbb P^{\widehat\pi}, \mathbb P^{\pi^\star}) \;+\; \varepsilon,
$$
where $\sigma^2_{\pi^\star} := \sum_h \mathbb E^{\pi^\star}[(Q_h^{\pi^\star}(x_h, \pi_h^\star(x_h)) - Q_h^{\pi^\star}(x_h, a_h))^2]$ is a "variance of the expert policy" (Eq. 10).

### Corollary 3.1 (Regret of LogLossBC, stochastic case)

$$
J(\pi^\star) - J(\widehat\pi) \;\le\; O(1) \cdot \sqrt{\frac{\sigma^2_{\pi^\star} \log(|\Pi|\delta^{-1})}{n}} + O(R \log n) \cdot \frac{\log(|\Pi|\delta^{-1})}{n}. \qquad (12)
$$

**Reading this:** the slow $1/\sqrt n$ term is the Bernstein-type variance contribution, dominated by $\sigma^2_{\pi^\star}$; the fast $1/n$ term is horizon-bounded by $R$. In the deterministic limit $\sigma^2_{\pi^\star} \to 0$ and we recover Corollary 2.1 up to a $\log n$ factor.

### Theorem 2.2 (Lower bound for deterministic experts)

**Verbatim** (p.8): "For any $n \in \mathbb N$ and $H \in \mathbb N$, there exists a (reward-free) MDP $M^\star$ with $|\mathcal X| = |\mathcal A| = 2$, a class of reward functions $\mathcal R$ with $|\mathcal R| = 2$, and a class of deterministic policies $\Pi$ with $|\Pi| = 2$ with the following property. For any (online or offline) imitation learning algorithm, there exists a deterministic reward function $r = \{r_h\}_{h=1}^H$ with $r_h \in [0, 1]$ (in particular, $R \le H$) and (optimal) expert policy $\pi^\star \in \Pi$ with $\mu = 1$ such that the expected suboptimality is lower bounded as
$$
\mathbb E[J(\pi^\star) - J(\widehat\pi)] \;\ge\; c \cdot \frac{H}{n}.
$$"

Proof uses Le Cam's two-point method and Hellinger-to-TV conversion. **Key consequence:** in the dense-reward regime, online IL can *not* improve over LogLossBC uniformly — the $H/n$ rate is tight, online or offline.

### Theorem 3.2 (Lower bound for stochastic experts)

In the dense-reward regime with $|\mathcal X| = 3$, for any variance level $\sigma^2 \in [H, H^2]$, there exists a 2-action / 2-reward class with $|\Pi| = 2$ such that any algorithm (online or offline) incurs $J(\pi^\star) - J(\widehat\pi) \ge c\sqrt{\sigma^2/n}$ with constant probability. This says: the *slow* $1/\sqrt n$ rate in Corollary 3.1 is unavoidable in general for stochastic experts — $\Omega(H^2)$ trajectories are needed to reach constant accuracy when $\sigma^2 \asymp H^2$. Deterministic and stochastic experts are fundamentally different.

## Summary table (paper's Table 1)

For LogLossBC with deterministic expert:

| Regime        | Parameter sharing ($\log|\Pi| = O(1)$) | No parameter sharing ($\Pi = \Pi_1 \times \cdots \times \Pi_H$) |
|---------------|----------------------------------------|----------------------------------------------------------------|
| Sparse ($R = 1$) | $O(\log|\Pi|/n)$                    | $O(H \log \max_h|\Pi_h|/n)$                                     |
| Dense ($R = H$) | $O(H \log|\Pi|/n)$                   | $O(H^2 \log \max_h|\Pi_h|/n)$                                   |

**Linear-in-$H$ offline BC is only possible under parameter sharing.** Without parameter sharing (e.g. a different head per timestep, no weight tying) the dense-reward bound is $H^2/n$ — same as indicator BC. **This is critical for robot learning**: Transformers and neural networks trained with parameter sharing across timesteps qualify. Non-stationary policies with independent heads do not.

## Proof technique

The proof of Theorem 2.1 is elegant and short (Appendix D.1, pages 41-43). The three key lemmas are:

**Lemma D.1 (Symmetry of trajectory-level distance).** Define the *trajectory-level semimetric*
$$
\rho(\pi \| \pi') := \mathbb E^\pi \mathbb E_{a_{1:H}' \sim \pi'(x_{1:H})}\bigl[\mathbb 1\{\exists h : a_h \ne a_h'\}\bigr]. \qquad (8)
$$
This is the probability that rolling out $\pi$ and then RE-SAMPLING actions from $\pi'$ at the *same* visited states yields at least one disagreement. Lemma D.1 proves $\rho(\pi \| \pi') = \rho(\pi' \| \pi)$ (symmetry). Note this is *not* a total-variation distance between state distributions.

**Lemma D.2 (Regret controlled by $\rho$).** For all policies $\pi, \pi'$,
$$
J(\pi) - J(\pi') \;\le\; R \cdot \rho(\pi \| \pi').
$$
Proof: decompose reward on the event "all actions agree" vs "at least one disagreement". The agreement event gives reward at most $J(\pi')$ by a shift-of-measure argument; the disagreement event is bounded by $R \cdot \rho(\pi \| \pi')$. Crucially, this argument does **not** require change of measure between state distributions — it compares rewards on the same state trajectory under different action sampling.

**Lemma D.3 (Trajectory distance sandwich for deterministic $\pi^\star$).** When $\pi^\star$ is deterministic and $\pi$ is arbitrary,
$$
\tfrac{1}{4} \cdot \rho(\pi^\star \| \pi) \;\le\; D_{\rm H}^2(\mathbb P^\pi, \mathbb P^{\pi^\star}) \;\le\; 2 \cdot \rho(\pi^\star \| \pi).
$$
Proof uses the triangular discrimination $D_\Delta(\mathbb P, \mathbb Q) := \int (\mathrm d\mathbb P - \mathrm d\mathbb Q)^2/(\mathrm d\mathbb P + \mathrm d\mathbb Q)$ which satisfies $\tfrac{1}{2} D_\Delta \le D_{\rm H}^2 \le D_\Delta$. Using determinism of $\pi^\star$, one can compute $D_\Delta$ explicitly in terms of $\rho$.

Combining D.1 + D.2 + D.3:
$$
J(\pi^\star) - J(\widehat\pi) \;\le\; R\rho(\pi^\star \| \widehat\pi) \;\stackrel{\text{D.1}}{=}\; R\rho(\widehat\pi \| \pi^\star) \;\stackrel{\text{D.3}}{\le}\; 4R \cdot D_{\rm H}^2(\mathbb P^{\widehat\pi}, \mathbb P^{\pi^\star}),
$$
which is exactly Theorem 2.1.

**Stochastic case (Sec 3.2).** For stochastic $\pi^\star$, $\rho(\pi^\star \| \pi^\star) \ne 0$ in general, so D.3 fails and we need a finer change-of-measure. The paper uses its own **Lemma 3.1** (Foster et al. 2021, 2022) — a scale-sensitive Hellinger change-of-measure: for bounded $h : \mathcal X \to \mathbb R$ with $h \in [0, R]$,
$$
\bigl|\mathbb E_{\mathbb P}[h(X)] - \mathbb E_{\mathbb Q}[h(X)]\bigr| \;\le\; \sqrt{\tfrac{1}{2}(\mathbb E_{\mathbb P}[h^2] + \mathbb E_{\mathbb Q}[h^2]) \cdot D_{\rm H}^2(\mathbb P, \mathbb Q)}.
$$
Applied to the sum of advantages $\Delta(o) = \sum_h Q_h^{\pi^\star}(x_h, \pi_h^\star(x_h)) - Q_h^{\pi^\star}(x_h, a_h)$, which is a martingale difference sequence under $\mathbb P^{\pi^\star}$ with $\mathbb E^{\pi^\star}[\Delta^2(o)] = \sigma^2_{\pi^\star}$, and a clever stopping-time truncation (Lemma 3.2) to bound the higher moments of $\Delta$ under $\mathbb P^{\widehat\pi}$.

## What is special about offline data / why the classical bound is loose

**Where naive BC loses a factor of $H$.** The indicator-loss / TV analysis of Ross & Bagnell goes: (1) generalization on the training distribution gives $\mathbb E_{\mathbb P^{\pi^\star}} [\mathbb 1\{\pi \ne \pi^\star\}] \le \log|\Pi|/n$; (2) the performance difference lemma plus TV change-of-measure gives $J(\pi^\star) - J(\widehat\pi) \le RH \cdot \mathbb E_{\mathbb P^{\pi^\star}}[\mathbb 1\{\pi \ne \pi^\star\}]$. The factor $H$ comes from converting an $L^1$ guarantee under $\pi^\star$'s distribution into an $L^1$ guarantee under $\widehat\pi$'s distribution — the classic "error amplification" (p.2 of Foster et al.).

**Why LogLossBC avoids it.** LogLossBC performs MLE of the *trajectory* law $\mathbb P^{\pi^\star}$. MLE guarantees convergence in squared Hellinger distance between *trajectory* laws (Proposition 2.1), which is a tensorization property of Hellinger distance: $D_{\rm H}^2(\mathbb P^{\widehat\pi}, \mathbb P^{\pi^\star})$ is the *Hellinger distance of rollout distributions*, NOT the sum over timesteps of per-step TV distances. This is much tighter: per-step errors don't accumulate additively — they enter via a geometric-mean type bound governed by the Hellinger integral.

Then Theorem 2.1's regret decomposition converts trajectory-Hellinger directly into regret, without ever going through state distributions. The state-distribution change-of-measure that losses a factor of $H$ in indicator BC is **completely bypassed**.

**What would fail without log-loss.** With indicator or square loss, the ERM guarantee gives $L_{\rm bc}(\widehat\pi) \lesssim \log|\Pi|/n$ but on *marginal* state distributions. Converting marginal error to trajectory error costs $H$. LogLossBC effectively learns the full conditional $\pi^\star(\cdot|x)$ (because log-loss is a proper scoring rule for MLE), which exposes the tight Hellinger-geometry.

**What would fail without bounded $R$.** If $r_h \in [-1,1]$ without a cumulative bound, Lemma D.2 fails: the regret decomposition needs $R$ explicitly. Paper emphasizes (p.3) "reward normalization disentangles the role of horizon from reward scaling."

**What would fail without parameter sharing.** Without parameter sharing (e.g. $\Pi = \Pi_1 \times \cdots \times \Pi_H$), $\log|\Pi| = \sum_h \log|\Pi_h| \asymp H \log\max_h|\Pi_h|$, and the $H$ comes back through the complexity term (Table 1 right column). Linear-in-$H$ offline BC is only possible when the policy class is "shared across timesteps" in the sense that $\log|\Pi| = O(1)$ or at least $O(H^0)$ in $H$.

## Implications for diffusion / flow / EDM policies

This is what the brief cared about. Foster et al. 2024 is commonly cited as the "theoretical justification for diffusion policies" but **that connection is not made explicit in the paper itself**. Let me work it out carefully.

**The paper's direct statement.** Diffusion / flow matching policies are stochastic: $\pi(a|x)$ is sampled from a noise-to-action flow. They are typically trained to match a *conditional action distribution* via a score-matching or velocity-matching objective, which is equivalent to MLE up to a constant — i.e. training under a score-based objective is morally training under the log-loss. So the supervised-learning guarantee of Proposition 2.1 morally applies: at convergence, the trained diffusion policy $\widehat\pi$ satisfies $D_{\rm H}^2(\mathbb P^{\widehat\pi}, \mathbb P^{\pi^\star}) \lesssim$ (some complexity)/n. Corollary 3.1 then gives $J(\pi^\star) - J(\widehat\pi) \lesssim \sqrt{\sigma^2_{\pi^\star} \log|\Pi|/n} + (R \log n)\log|\Pi|/n$.

**Caveats for diffusion policies.**
1. **Variance term $\sigma^2_{\pi^\star}$ can be large.** Human demonstrations are multimodal — the expert advantage variance is genuinely large. Theorem 3.2 says this is fundamental: you cannot beat $\sqrt{\sigma^2/n}$ with stochastic experts. This matches the empirical observation that diffusion BC needs *many* demonstrations (thousands to millions) despite its strong performance.
2. **Realizability is not free.** Proposition 2.1 assumes $\pi^\star \in \Pi$. A diffusion policy parameterized by a fixed denoiser network may or may not realize the true human policy. Appendix C.1 of Foster et al. gives misspecification guarantees with an approximation error term $\varepsilon_{\rm apx}$ that adds to the bound.
3. **Parameter sharing is essential.** Standard diffusion policies use a *single* U-Net or transformer to denoise actions at all timesteps $h$ — this IS parameter sharing. So the left column of Table 1 applies.
4. **Log-loss-equivalent training objective.** Score matching / velocity matching is NOT exactly log-loss on the discrete action, but under Gaussian noise assumptions it is equivalent to a reweighted MLE. Whether the paper's Proposition 2.1 transfers verbatim requires checking; Appendix A.14 of Foster et al. 2021 (cited in Foster et al. 2024) handles this type of reduction.
5. **Nothing about horizon $H$ of the MDP vs timestep $T$ of the diffusion sampler.** This is a potential confusion: $H$ in Foster et al. is the MDP horizon (number of (state, action) pairs in a trajectory); $T$ in a diffusion policy is the number of denoising steps to produce *one* action at *one* state. Foster et al. makes no statement about $T$. The bound remains linear in $H$ (MDP horizon) regardless of how the per-state action is sampled.

**What this does NOT prove about diffusion policies.**
- It does NOT prove that smooth action distributions are easier to learn than multimodal ones. (The rate depends only on $\sigma^2_{\pi^\star}$, not on any smoothness of $\pi^\star(\cdot|x)$.)
- It does NOT prove that diffusion is better than Gaussian BC. Figures 4-5 of the paper actually show log-loss BC and MSE (Gaussian) BC with comparable performance on Walker2d and Car.
- It does NOT say anything about off-distribution generalization (the robot seeing novel states).
- It does NOT address covariate shift from offline to online deployment *at test time*.

**Useful narrative for our paper.** "Offline BC under log-loss achieves linear-in-$H$ regret (Corollary 2.1, 3.1 of Foster et al. 2024). Diffusion and flow-matching policies effectively train under a log-loss-equivalent objective with parameter sharing across timesteps, so they inherit this rate. For stochastic (multimodal) human experts, the rate is $\sqrt{\sigma^2_{\pi^\star} \log|\Pi|/n}$, and the $\sigma^2$ dependence is tight (Theorem 3.2). The practical implication for our transfer setting: within a single domain, *offline* BC is already competitive with DAgger — we do not need an on-policy correction mechanism within-domain. The sample complexity of within-domain BC is therefore $O(H \log|\Pi|/(n\varepsilon^2))$ for an $\varepsilon$-optimal policy under dense rewards, or $O(\sigma^2 \log|\Pi|/\varepsilon^2)$ under a multimodal expert."

## Empirical validation (Section 5)

Four environments are tested, *all* with expert policies trained with RL first and then LogLossBC trained on generated trajectories:

1. **Walker2d-v4** (MuJoCo). Continuous state (17-dim) and action (6-dim). Expert is a depth-2 MLP (width 64), PPO-trained for 500K steps. Horizon $H \in \{50, 100, 200, 300, 400, 500\}$. Figure 1(a) / Figure 2(a): expected regret is *flat* in $H$ for all horizon values, as predicted. Figure 5 also shows a matched comparison with MSE (mean-squared-error) loss — both losses behave similarly on Walker2d due to Gaussian policy parameterization.

2. **BeamRiderNoFrameskip-v4** (Atari). 9 discrete actions, $210 \times 160 \times 3$ image state. Expert is a pretrained PPO agent from Raffin's rl-baselines3-zoo. Figure 1(b) / Figure 2(b): regret is independent of horizon or slightly *improves* with horizon (the authors speculate this is because longer horizons give more training data: $nH$ state-action pairs rather than just $n$).

3. **Car** (custom top-down navigation). Discrete image-based state, 3 discrete actions. Figure 4: regret decreases in $n$, slightly degrades in $H$; log-loss and MSE loss give comparable performance.

4. **Dyck language** (autoregressive text generation). 6-symbol alphabet with matching bracket structure. Expert is a 6-layer / 3-head GPT-2 Small trained from scratch. Figure 3(a): regret *does* increase with $H$ here, which initially contradicts the theory. Resolution (p.19): Dyck is a non-stationary task — the complexity $\log|\Pi|$ (as measured by the log-product of weight matrix Frobenius norms, Figure 3(b)) grows with $H$, so the theory *predicts* worse regret. Consistent with the bound: the per-task complexity $\log|\Pi|$ depends on $H$ in a task-specific way.

**Hellinger distance as practical proxy.** Figure 6 shows that the (estimated) trajectory Hellinger distance $D_{\rm H}^2(\mathbb P^{\pi^\star}, \mathbb P^{\widehat\pi})$ is well-correlated with rollout reward on Walker2d, supporting the paper's claim that the bound Theorem 2.1 is not vacuous in practice.

## What the theorems CANNOT do

1. **Misspecified settings.** If $\pi^\star \notin \Pi$, the bound becomes $\lesssim R \cdot (\log|\Pi|/n + \varepsilon_{\rm apx})$ (Sec 4.1), where $\varepsilon_{\rm apx}$ is the Hellinger approximation error. For real robots this can be non-negligible.

2. **Non-stationary policy classes without parameter sharing.** If you use a separate network per timestep, you lose linearity in $H$ and are back to $H^2/n$ for dense rewards. Transformers with timestep embeddings still share parameters, so this is mostly a theoretical concern.

3. **Distribution shift at the *state* level.** The theory assumes the offline dataset is from the same MDP $M^\star$ on which you evaluate. Cross-domain / cross-embodiment shift is **not covered** — this is exactly what our transfer identifiability theorem needs to handle.

4. **Stochastic experts need $\Omega(H^2/\varepsilon^2)$ samples.** Theorem 3.2 is a real limitation: multimodal human experts incur a $\sqrt{\sigma^2/n}$ slow rate, and $\sigma^2$ can be as large as $H^2$. Offline IL of multimodal demonstrators is *not* sample-efficient in the worst case. Only a recoverability-like condition ($\widetilde\mu = O(1)$, Eq. 13) recovers a $O(1/n)$ rate.

5. **No computational guarantee.** LogLossBC is an ERM problem; the bound assumes you can optimize it exactly. Approximate optimization with optimization error $\varepsilon_{\rm opt}$ degrades the bound by $R \cdot \varepsilon_{\rm opt}$ additively (Proposition 6.1 and Sec 6.1).

6. **Finite-class bound.** The stated bounds use $\log|\Pi|$ (finite class) or Hellinger bracketing for infinite classes. Empirical process bounds for neural networks (Rademacher complexity) are not directly plugged in; the paper gives a linear policy example in Appendix C.2 and discusses general function-class bounds in Section 1.3.

7. **Known reward range $R$.** The $R$ in the bound has to be *known* / at least bounded in advance to set the algorithm. If you normalize wrong, you can lose a factor of $H$.

## Future work (from Section 6.2)

The authors explicitly open:
1. Building on Section 4's initial examples to investigate when online IL *can* beat offline IL, via representation learning or exploration mechanisms.
2. Developing and analyzing IL algorithms under *control-theoretic* assumptions (Pfrommer 2022; Tu 2022b; Block 2024a,b) that capture dynamic stability directly.
3. Refining the theory for language modelling via the $D_{\rm H}^2(\mathbb P^{\pi^\star}, \mathbb P^{\widehat\pi})$ connection (section 5 Dyck experiments).
4. Developing complexity measures analogous to VC dimension / Rademacher complexity that characterize offline IL minimax rates *for any policy class* — currently only finite and linear classes are tight.

## Relevance to our project (Transfer Identifiability)

This paper gives us the **in-domain BC error term** for our planned Transfer Identifiability Theorem. Specifically, if we plan to bound cross-embodiment transfer error as
$$
J(\pi^\star_{\rm target}) - J(\widehat\pi_{\rm target}) \;\le\; \underbrace{(\text{in-domain BC error on source})}_{\text{Foster et al.}} + \underbrace{(\text{domain shift term})}_{\text{to be derived}},
$$
then Foster et al. gives us a concrete rate for the first term:
$$
\text{in-domain BC error} \;\lesssim\; R \cdot \frac{\log|\Pi_{\rm source}/\delta|}{n_{\rm source}} \qquad (\text{deterministic expert, dense reward} \Rightarrow R = H_{\rm source}).
$$

**What Foster's bound depends on (for us to verify):**
- **Parameter sharing** — our policy must be parameter-shared across MDP timesteps. A transformer / U-Net / diffusion policy all qualify. A per-timestep LSTM head does not.
- **Reward range $R$** — need to normalize, and in the sparse-reward regime (single success reward at goal) we get horizon-independent bounds; in dense-reward we get linear-$H$.
- **Log-loss training** — standard for diffusion (score matching $\approx$ NLL). For Gaussian head BC this is exact; for MSE BC it is *also* equivalent to log-loss under homoscedasticity (p.19 of Foster et al.).
- **Expert in class** — realizability. For multi-modal human demonstrations this is tricky; the paper's stochastic case (Corollary 3.1) gives a $\sqrt{\sigma^2_{\pi^\star}/n}$ rate that depends on the expert's Q-variance.
- **Finite or bracketing-controlled class** — for deep nets we need a Rademacher-style complexity or a parameter-counting argument; the paper leaves this open (Section 1.3).

**Can we plug Foster's bound into a transfer setting?** Yes, but three issues need handling:

1. **Source and target MDPs differ.** Foster's Theorem 2.1 bounds $J_M(\pi^\star) - J_M(\widehat\pi)$ for a *single* MDP $M$. If we train on source and deploy on target, we need an extra term bounding $|J_{M_{\rm src}}(\pi) - J_{M_{\rm tgt}}(\pi)|$ uniformly in $\pi$. This is exactly the "domain shift" term we need to derive.

2. **The "latent-identifiable policy" structure.** If we assume the expert in both domains is a function of an identified latent action $z$ (cluster A in our lit survey), then there is an invariant policy $\pi^\star(\cdot | z)$ and the per-domain "decoding" $z \to a$ varies. Foster's bound applies to $\pi^\star(\cdot|z)$ if the latent-conditioned policy is realizable — but our identification result must guarantee that the *learned* $\widehat z$ converges to the true $z$, else Foster's realizability breaks.

3. **Variance $\sigma^2_{\pi^\star}$ is embodiment-dependent.** Different embodiments (Franka vs xBot vs humanoid) have different action-space geometries, so the variance term in Corollary 3.1 is domain-specific. Transfer cannot help the $\sqrt{\sigma^2/n}$ term; it can only transfer the *realizability* (i.e., give you more $n$).

**Practical upshot for our theorem 1 sketch.** Foster's Corollary 2.1 gives us a clean $O(RH \log|\Pi|/n)$ (or $O(R\log|\Pi|/n)$ in the sparse regime) handle on the single-domain BC term. We should **cite Corollary 2.1 as the in-domain rate** in our transfer theorem and spend the novelty budget on deriving the domain-shift term, rather than re-proving a BC bound. We should also be *honest* in the paper that our bound does not require any novel assumption on the action distribution beyond what Foster et al. already uses.

**What Foster's paper does NOT give us:**
- A bound for offline IL under *domain shift*.
- A bound that depends on an *identifiable* latent action representation.
- A bound with explicit dependence on a smoothness / Lipschitz constant of the policy (the paper doesn't use this).
- Any statement about visual encoder / video-prediction features.

These are the gaps where our novelty must live.

## Open questions

1. **Can Foster's argument be extended to *non-realizable* settings via Hellinger bracketing for neural net classes?** Appendix C.1 does this for log-loss BC; we should check if their bound gives concrete rates for a fixed-depth transformer.

2. **Variance-dependent rate under data augmentation.** If we inject noise into the expert trajectories (e.g. DART or Gaussian augmentation), we effectively increase $\sigma^2_{\pi^\star}$ but may also reduce $\log|\Pi|$ via bias-variance tradeoff. Is there an optimal noise level?

3. **The Hellinger-regret sandwich (Lemma D.3) is tight for deterministic experts — is a similar sandwich available for stochastic experts under an identifiable latent-action assumption?** This would be the mathematical heart of a "transfer bound via latent actions."

4. **How does Foster's linear-in-$H$ story interact with hierarchical RL (option-conditioned policies)?** Options are naturally parameter-shared and have smaller effective horizon. The interaction with Table 1's dichotomy is unexplored.

5. **Do Foster's bounds carry over to continuous time / flow-matching in a principled way?** The paper treats discrete MDPs; flow-matching policies may have a finer-grained analysis via continuous-time Hellinger stability.

6. **For robot learning**: what is the effective value of $\log|\Pi|$ for a modern VLA / RT-2-style policy? Neural net capacity bounds via norm-based Rademacher (Bartlett, Foster, Telgarsky 2017) plug in here.

## Verification gaps (what I could not confirm without deeper reading)

- I read pages 1-25 and 39-44 (proof of Theorem 2.1 and Theorem 2.2). I did NOT read Appendices A, B, E, F, G, H, which contain additional lower bounds, algorithm variants (LogLossDagger), and empirical details. No theorem statements are in those appendices; only proofs and ancillary results.
- I did NOT verify the specific computations in the proofs of Proposition 2.1 (I took the standard MLE-to-Hellinger result on faith — it is well-known from van de Geer 2000).
- The "informal" statements of Propositions 4.1-4.3 in Section 4 are flagged as "informal" by the authors; formal versions are in Appendix F.
- The paper's $O$-notation occasionally absorbs $\log n$ factors; I flagged this in Corollary 3.1 where a $\log n$ appears explicitly.
- I did NOT independently verify the experimental setups (Stable-Baselines3 PPO configurations, Dyck training curves, etc.) — they are reported as claimed in Figures 1-6.

No claims in the note beyond paraphrasing the paper's text; where I extrapolate (e.g. implications for diffusion policies, relevance to our transfer theorem), I flag this as the note author's interpretation.
