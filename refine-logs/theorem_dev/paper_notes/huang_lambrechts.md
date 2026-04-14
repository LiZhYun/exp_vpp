---
papers: Huang et al. 2022, Lambrechts et al. 2024
titles:
  - Action-Sufficient State Representation Learning for Control with Structural Constraints (Huang 2022)
  - Informed POMDP: Leveraging Additional Information in Model-Based RL (Lambrechts 2024)
authors:
  - Biwei Huang, Chaochao Lu, Liu Leqi, Jose Miguel Hernandez-Lobato, Clark Glymour, Bernhard Schoelkopf, Kun Zhang
  - Gaspard Lambrechts, Adrien Bolland, Damien Ernst
venues:
  - Huang 2022 -- ICML 2022 (PMLR v162, pp 9260-9279)
  - Lambrechts 2024 -- Reinforcement Learning Journal v2, 2024 (also presented at ICML 2023 Workshop on New Frontiers in Learning, Control, and Dynamical Systems)
urls:
  - https://arxiv.org/abs/2110.05721  (Huang 2022, v2 19 Jun 2022)
  - https://proceedings.mlr.press/v162/huang22f/huang22f.pdf
  - https://arxiv.org/abs/2306.11488  (Lambrechts 2024)
  - https://people.montefiore.uliege.be/lambrechts/pdf/informed-pomdp-f4lcd.pdf
source_pdfs:
  - /tmp/papers/huang2022.pdf  (20 pages, verified)
  - /tmp/papers/lambrechts_informed.pdf  (13 pages, verified)
verified: yes
---

# Huang 2022 + Lambrechts 2024 -- Sufficient Representations for Control

> Reader note. Both papers are about "what subset / statistic of the state (resp. history) is *enough* to recover an optimal policy?" but they attack *different* questions:
>
>  - **Huang 2022**: Given a factored MDP with high-dim observations, identify the subset of latent state dimensions that are necessary for the optimal policy. The object is a *dimension mask* on the latent state, not a learned recurrent summary of history.
>  - **Lambrechts 2024**: Given a POMDP with additional training-time information, learn a *recurrent statistic* `f : H -> Z` of history that is sufficient for optimal control of the POMDP. The object is a time-series summary, not a factored-state mask.
>
> Both yield variants of "given this representation, the optimal policy depends on nothing else". Their compositions with our transfer theorem are different in character (see "Combined implications" below).

---

## Huang 2022: Action-Sufficient State Representation Learning

### Summary

Huang et al. formulate the problem of identifying, inside a partially observable, factored-state MDP, the subset of latent state dimensions that are *sufficient* for policy learning under reward maximization. They formalize ASRs (Action-Sufficient state Representations) via d-separation on a DAG over (state dimensions, actions, rewards, observations), prove a characterization theorem (Proposition 1) saying that the ASR subset is exactly the set of state dimensions that are *not* conditionally independent of the next reward given past actions and past states, and give a linear-Gaussian identifiability result (Proposition 2). They operationalize this via a structured sequential VAE (SS-VAE) that estimates both the environment model and the sparse structural masks, and show on CarRacing + VizDoom that ASRs dramatically improve both model-free and model-based RL performance versus VRL, SLAC, PlaNet, DBC, Dreamer baselines.

### Generative model / MDP structure

Observation + reward + latent state factorization (paper eq. 1, 2):
```
o_t     = f(s_t, e_t)
r_{t+1} = g(s_t, a_t, e_{r,t+1})
s_t     = h(s_{t-1}, a_{t-1}, eta_t)
```
where `o_t, r_t, s_t` are observations, rewards, and latent states, `a_t` is action, and `e_t, e_{r,t}, eta_t` are mutually independent iid noise terms. `s_t` has `d` dimensions `s_{1,t},...,s_{d,t}`, and each can have its own causal parents among `s_{t-1}` and `a_{t-1}`.

The structure is encoded by three binary adjacency matrices:
- `D_{s->s} in {0,1}^{d x d}`: which latent dimensions at `t-1` influence which at `t` (transition graph).
- `D_{a->s} in {0,1}^{1 x d}`: which latent dimensions at `t` are affected by `a_{t-1}`.
- `D_{s->r} in {0,1}^{1 x d}`: which dimensions directly cause reward (reward parents).
- `D_{a->r}`, `D_{s->o}` analogous.

They write the full factorized transition with explicit parent sets using these masks, then formulate reduced dynamics `s_{i,t} = h_i(Pa(s_{i,t-1}), eta_{i,t})` for each latent coordinate.

**Graphical illustration (Figure 1)**: grey = observed (`o, a, r`), white = unobserved latent states. Dimensions `s_{1,t}, s_{2,t}, s_{3,t}` each have their own parents. `a_{t-1}` is a parent of `s_{2,t}` only (so coordinates differ in how action affects them). Reward `R_{t+1}` depends on `(s_{2,t}, s_{3,t})`.

### Key definitions

**Definition 1 (Action-Sufficient State Representations, ASRs)** (paper, Section 2.1). *Given the graphical representation corresponding to the environment model, such as the representation in Figure 1, we define recursively ASRs that affect the future reward as: (1) `s_{i,t}` has an edge to the reward in the next time-step `r_{t+1}`, or (2) `s_{i,t}` has an edge to another state dimension in the next time step `s_{j,t+1}`, such that the same component at time `t` is in ASRs, i.e., `s_{j,t} in s_{ASR}_t`.*

In words: the ASR set is the **closure of reward-parents under backward reachability in the transition graph**. A latent dimension is in the ASR iff it either directly affects reward next step, or affects a dimension that is in the ASR (recursively). Non-ASR dimensions are those you could delete without changing future rewards, *given* you keep executing the policy.

**Definition 2 (Global Markov Condition)**: Standard — `A perp B | C` in the distribution whenever `A d-sep B | C` in the DAG.

**Definition 3 (Faithfulness Assumption)**: Standard — there are no conditional independencies in the distribution that are not entailed by the Markov condition.

### Main theorem: Proposition 1

**Verbatim (paper, Section 2.1)**:

> **Proposition 1.** Under the assumption that the graphical representation, corresponding to the environment model, is Markov and faithful to the measured data, `s_{ASR}_t subseteq s_t` are a minimal subset of state dimensions that are sufficient for policy learning, and `s_{i,t} in s_{ASR}_t` if and only if
>
> `s_{i,t} perp_not R_{t+1} | a_{1:t}, s_{t-1}`.

Unpacking: a latent coordinate `s_{i,t}` belongs to the action-sufficient representation iff it is NOT conditionally independent of next-step reward given the full past action history `a_{1:t}` and the previous state `s_{t-1}`. This gives an operational (mutual-information-based) test for membership.

**Assumptions**:
1. The latent-variable DAG exists and is known (or is being learned) -- specifically, the structure of eq.(2).
2. Global Markov Condition on the DAG (Definition 2).
3. Faithfulness Assumption (Definition 3): no "canceling" independencies.
4. Training signal is reward maximization (the policy is executed to maximize `E[sum gamma^k r_{t+k}]`).
5. The latent state is high-dimensional but has sparse factorization into coordinates that may or may not be reward-relevant.

No assumption of fully observed state (observations `o_t` are generic, potentially high-dimensional images).

**What is proved** (see Appendix A of the paper for the proof):

The proof is in 3 steps.
1. (**Necessity**) If `s_{i,t}` is in the ASR (i.e. has a directed path to reward `r_{t+tau}` not using action nodes), then by faithfulness `s_{i,t} perp_not R_{t+1} | a_{1:t}, s_{t-1}`.
2. (**Characterization**) `s_{i,t} perp_not R_{t+1} | a_{1:t}, s_{t-1}` iff `s_{i,t} perp_not R_{t+1} | a_{1:t}, s_{ASR}_{t-1}` (the conditioning can equivalently be done on just the ASR subset of `s_{t-1}`).
3. (**Sufficiency**) Therefore `s_{ASR}_t` is a minimal set with the property that conditioning on it d-separates the non-ASR dimensions from future rewards. Hence the optimal policy `pi*(a | s_t)` can be written as `pi*(a | s_{ASR}_t)` without loss.

So the formal content is: **the optimal value function and optimal policy depend only on the ASR projection of the state**, and this projection is *minimal* (no smaller subset has the same property).

**Proposition 2 (identifiability in linear-Gaussian case)**: Under assumptions A1-A4 (observation + reward + state are all linear Gaussian, sufficient independent sources, full-rank controllability, stationarity), the parameters `(D_{s->o}, D_{s->r}, D_{a->r}, D_{s->s}, D_{a->s})` and noise covariances are identifiable **up to an orthogonal transformation** of the latent state `s_t`. The orthogonal ambiguity can be further reduced by imposing sparsity on the adjacency matrices.

Key structural consequence of Proposition 2: if you additionally impose the sparsity pattern on `D_{s->r}` (which rows are zero), you can identify *which latent coordinates are the reward-parents* up to a permutation of the non-zero coordinates within a single "block". The full ASR mask is then identifiable by following the recursive definition.

**Important limitation**. The paper does **not** prove identifiability in the nonlinear case. It gives heuristic regularizers (eq. 5 of the paper, sparsity + VAE ELBO + minimality of conditional mutual info) that are claimed to recover ASRs empirically, but nonlinear identifiability remains open. Section 6 / Conclusion explicitly flags nonlinear identifiability as future work.

### Relevance to our Theorem 1

Our Theorem 1 requires the statement "`z_task` is sufficient for the expert policy" -- i.e., there exists a realizable policy class `Pi` such that `pi^*(a | s_r, z_task)` is the unique optimum. Huang 2022 gives one concrete instantiation of this when:

- The true latent state `s` factorizes as `s = (z_task, z_nuisance, ...)`.
- The task `T` enters the generative DAG as a parent of the reward (so changing task `T` changes which coordinates of the latent state are reward-relevant).
- We interpret `ASR(T)` = the subset of latent coordinates that are ASR *when the task variable is `T`*.

Under this interpretation, Huang 2022 Proposition 1 says: **conditional on knowing which task is being solved, the optimal policy depends on the state only through the task-specific ASR projection**. That is,

```
pi^*(a | s, T) = pi^*(a | ASR_T(s), T)
```

and `ASR_T(s)` is recoverable from the conditional-independence pattern in trajectory data under that task.

For our Theorem 1, we want the *stronger* statement:

```
pi^*(a | s, T) = pi^*(a | s, z_task)  (where z_task is our learned rep)
```

Huang 2022 doesn't give us this directly, because its ASR is a dimension-mask on the true latent state, not a learned encoder of observations. Two gaps:

1. **Encoder gap**. Huang 2022 operates at the level of the true latent state `s_t`. Yao 2024 / Yao 2025 handle the encoder identifiability (observation -> latent) separately. To use Huang for our Theorem 1, we'd need to compose: "Yao identifies `s = (z_task, z_nuisance)` up to bijection" + "Huang shows `pi^*` depends on `s` only through `ASR`" + "the Yao bijection maps `ASR` to an embodiment-invariant set". The last piece is NOT proved.

2. **Nonlinear identifiability gap**. Huang 2022 Proposition 2 is linear-Gaussian only. Our setting (visual robotics) is nonlinear. We can cite Huang 2022 for the *structural definition* of action-sufficiency, but we cannot cite Huang 2022 for *identifiability of that structure* in the nonlinear case.

**Bottom line**. Huang 2022 gives us a clean formal definition of "action-sufficient" and proves that if we know the true latent DAG and it is Markov+faithful, then the optimal policy depends only on the ASR subset. This is the "Proposition 1 half" of what we need. It does not give us the "encoder recovers the ASR" half -- that's Yao 2024/2025's job -- and it does not give us nonlinear identifiability of the ASR mask -- that's an open gap.

---

## Lambrechts 2024: Informed POMDP and Recurrent Sufficient Statistics

### Summary

Lambrechts, Bolland, and Ernst generalize POMDP RL to the setting where *additional information* `i_t` is available at training time but not execution time (e.g., simulator internals, privileged state, RAM dumps in Atari). They call this the **informed POMDP**. They then (1) define what it means for a statistic `f : H -> Z` of history `h = (o_0, a_0, r_0, ..., o_t)` to be sufficient for optimal control, (2) prove a theorem (Theorem 1) characterizing sufficiency via a *recurrent + predictive* condition, (3) derive an ELBO-style objective that uses the training-time information `i` to regularize a recurrent world model, and (4) integrate this into DreamerV3 to yield "Informed Dreamer" with faster convergence on Mountain Hike, Flickering Atari, Velocity Control, Flickering Control.

### Key definitions

**Informed POMDP** (Section 2.1). `barP = (S, A, I, O, T, R, bartildeO, gamma)`, where `S, A, O` are state/action/observation spaces (same as a standard POMDP), and `I` is the new information space. The observation distribution factorizes:
```
bartildeO(o | s) = int_I bartildeO(o | i) tildeI(i | s) di
```
with the key conditional independence `p(o | i, s) = p(o | i)` (observation depends on state only through the information `i`). At training time, you get samples `(i_t, o_t)` from this joint; at execution time, you only get `o_t`.

**Underlying execution POMDP** `P`: throw away the `i` samples, marginalize. A policy `eta : H -> Delta(A)` is optimal for the informed POMDP iff it is optimal for the execution POMDP. So informed POMDP is about *faster learning*, not a different policy class.

**Definition (Sufficient statistic)** (paper, Section 3.1). *In an informed POMDP `barP` and its underlying execution POMDP `P`, a statistic `f : H -> Z` from the history is sufficient for the optimal control if and only if*
```
max_{g : Z -> Delta(A)} J(g circ f) = max_{eta : H -> Delta(A)} J(eta).
```

That is: `f` is sufficient iff there *exists* a policy defined on `f(h)` alone that achieves the same optimal expected return as any policy defined on the full history `h`.

**Corollary 1 (Sufficiency of optimal policies)**: if an optimal policy `eta^* = g circ f` factors through `f`, then `f` is sufficient for the optimal control. (Trivial direction, but needed to connect the definition to the existence of a learnable recurrent architecture.)

### Main theorem: Theorem 1

**Verbatim (paper, Section 3.2)**:

> **Theorem 1 (Sufficiency of recurrent predictive sufficient statistics).** *In an informed POMDP `barP`, a statistic `f : H -> Z` is sufficient for the optimal control if it is (i) recurrent and (ii) predictive sufficient for the reward and next information given the action:*
>
> (i)  `f(h') = u(f(h), a, o')`, `forall h' = (h, a, o')`,
>
> (ii) `p(r, i' | h, a) = p(r, i' | f(h), a)`, `forall (h, a, r, i')`.

Unpacking:
- **(i) Recurrence**: `f` can be computed online by an RNN-like update -- there is some update function `u` such that `f(h_{t+1}) = u(f(h_t), a_t, o_{t+1})`. Equivalent to: `f` is realizable as the hidden state of a recurrent model.
- **(ii) Predictive sufficiency for reward + next information**: given `(f(h), a)`, the joint distribution of `(r, i')` (immediate reward AND next information) matches the distribution under the full history. **Crucially, this uses the information `i'`, which is available at training time.** This is what makes the theorem useful as a learning objective.

**Assumptions**:
1. Informed POMDP factorization with `p(o | i, s) = p(o | i)` (observation is a function of the information, which is itself a function of the state).
2. The statistic class is recurrent (i.e., realizable by an RNN / RSSM).
3. No further assumptions on the policy class or reward structure.

**What is proved** (see Appendix A of the paper, pp 9-10, using Subramanian, Sinha, Seraj, Mahajan 2022 JMLR as the base result):

Subramanian et al. 2022 prove (Proposition 4 + Theorem 5) that a statistic is sufficient for optimal control of an **execution** POMDP iff it is recurrent and predictive sufficient for reward and next **observation** given action. Lambrechts Theorem 1 extends this by replacing "next observation" with "next information" under the informed POMDP factorization.

Proof sketch:
1. Let `f` satisfy (i) and (ii). Show that (ii) on `(r, i')` implies (ii') on `(r, o')`:
   - By law of total probability: `p(r, o' | f(h), a) = int p(o' | r, i', f(h), a) p(r, i' | f(h), a) di'`.
   - Markov blanket of `o'` in the Bayesian net of the informed POMDP (Figure 1 of paper) is `{i'}`, so `p(o' | i', f(h), a) = p(o' | i')`.
   - Substituting, `p(r, o' | f(h), a) = int p(o' | i') p(r, i' | f(h), a) di' = int p(o' | i') p(r, i' | h, a) di'` (by (ii)), which equals `int p(r, o', i' | h, a) di' = p(r, o' | h, a)`.
2. So (ii) + informed-POMDP structure implies predictive sufficiency for `(r, o')`.
3. By Subramanian 2022 Proposition 4 + Theorem 5, combined with recurrence (i), `f` is sufficient for optimal control of the underlying execution POMDP.

**Practical objective** (paper eq. 11):
```
max_{g, f_theta}  J(g circ f_theta) + L(f_theta),  L(f_theta) = E log q(r, i' | f_theta(h), a).
```
The statistic is trained jointly via RL objective + a predictive objective that uses the training-time information `i`. `L(f_theta)` is an ELBO lower-bounding `log p(r, i' | f_theta(h), a)`.

**Data-processing-inequality argument for why `i` helps**: if `p(o | s) = int p(o | i) p(i | s) di` (so `i` is a Markov blanket between `s` and `o`), then `I(s, i' | f(h), a) >= I(s, o' | f(h), a)` by DPI. So using `i` as the prediction target puts more pressure on `f` to capture state-relevant information than using `o` does.

### Differences from Huang 2022

| Aspect | Huang 2022 | Lambrechts 2024 |
|---|---|---|
| Object | Dimension mask on latent state | Recurrent statistic of history |
| Domain | Factored MDP (POMDP with factored latent) | POMDP with no factoring assumption |
| Sufficiency target | Optimal policy depends only on ASR coords | Optimal policy depends only on `f(h_t)` |
| Characterization | `s_i perp_not R | a_{1:t}, s_{t-1}` | `p(r, i' | f(h), a) = p(r, i' | h, a)` + recurrence |
| Identifiability result | Proposition 2: linear-Gaussian only, up to orthogonal transform | None -- only sufficiency is proved, no identifiability |
| Needs structural DAG? | Yes (reward-parents recursion) | No (just the MDP / POMDP factorization) |
| Uses training-time privileged info? | No | Yes -- `i` is the key ingredient |
| Empirical algorithm | SS-VAE + structured sparse priors | Informed Dreamer (modified DreamerV3) |

### Relevance to our Theorem 1

Lambrechts 2024 gives us two things we couldn't get from Huang 2022:

1. **A history-level notion of sufficiency**. Our `z_task` is intended to be extracted from ego-video, which is a *temporal* signal, so it's naturally a function of history (or of a fixed-length window). Huang 2022's "dimension mask on latent state" is not the right object for us -- Lambrechts 2024's "recurrent statistic of history" is.

2. **A learnable sufficient-statistic objective that uses privileged training-time information**. Our setting has exactly the structure Lambrechts assumes: at training time, we have paired human-robot data (human ego-video `o_H` + possibly robot action labels or task text `i`), and at execution time the robot sees only its own observation `o_R`. The informed POMDP formalism fits.

**Interpretation for our transfer theorem**. Suppose we identify `z_task` via a recurrent encoder `f` that is (i) recurrent in the video stream, and (ii) predictive sufficient for the reward signal (or for task-relevant labels, like hand-object contact events) given actions. Then Lambrechts Theorem 1 says `z_task = f(h)` is sufficient for the optimal policy of the informed POMDP. In combination with the embodiment-invariance assumption (A2 of Theorem 1), we'd get:

```
pi^*_R(a | h_t^R, z_task) = pi^*_R(a | z_task)  for optimal robot policy
```

which is exactly the realizability condition we need for Foster 2024 LogLossBC to be applied with `z_task` as the policy input.

**Gap to our actual Theorem 1**. Lambrechts 2024 proves *existence* of a sufficient recurrent statistic (any `f` satisfying (i)+(ii) is sufficient) but does NOT prove:
- *Identifiability* of the sufficient statistic: many non-equivalent `f`'s can satisfy (i)+(ii). The uniqueness / faithfulness question is not addressed.
- *Cross-domain invariance*: if `f_H` is sufficient for an informed POMDP on the human embodiment and `f_R` is sufficient for one on the robot, there's no guarantee they represent the same underlying task latent. This is where we still need Yao 2024/2025 or Khemakhem-type identifiability.
- *BC error bound*: Lambrechts gives an RL (value-function) objective, not a BC error bound. To compose with Foster 2024, we need to move from "policy achieves optimal value" to "policy has bounded log-loss".

---

## Combined implications for Theorem 1

What these two papers together give us:

1. **A precise definition of "sufficient for control"** -- two flavors:
   - Dimension-mask version (Huang 2022 Definition 1 + Proposition 1): given a factored latent state, the ASR is the minimal subset of coordinates such that `pi^*(a | s) = pi^*(a | ASR(s))`.
   - Recurrent-statistic version (Lambrechts 2024 Theorem 1): given a POMDP with privileged training-time info, any recurrent statistic that is predictive-sufficient for (reward, next info) given action is sufficient for optimal control.

2. **Conditions under which a learned representation is control-sufficient**:
   - Huang: Markov + faithful DAG, plus linear-Gaussian for full identifiability. Provably recovers the ASR mask via SS-VAE with sparsity priors.
   - Lambrechts: access to training-time privileged info `i` satisfying `p(o | s, i) = p(o | i)`. Trains the statistic jointly via RL loss + `log q(r, i' | f(h), a)`.

3. **Open gaps our Theorem 1 would need to close**:
   - Neither paper proves **non-linear identifiability** of the sufficient representation. Huang is linear-Gaussian; Lambrechts doesn't address identifiability at all.
   - Neither paper proves **cross-domain invariance** of the sufficient representation. Huang stays within one MDP; Lambrechts stays within one POMDP.
   - Neither paper gives a **BC-style error bound**. Both work in the RL value-function framework, not the imitation-learning log-loss framework.
   - Huang's "action-sufficient" is a *state-subset* claim; for ego-video we really want a *learned encoder* claim. The composition requires Yao-style encoder identifiability.
   - Lambrechts's sufficient statistic is *underdetermined* -- many distinct `f`'s satisfy the sufficiency condition -- so by itself it does not give a unique, transferable `z_task`.

For our Theorem 1, the most honest use of these two papers is:

> *"By Huang 2022 Proposition 1 (resp. Lambrechts 2024 Theorem 1), if `z_task` is the action-sufficient projection of the latent state (resp. the recurrent predictive sufficient statistic of ego-video), then the optimal policy `pi^*(a | s, T)` depends on `T` only through `z_task`; formally, `pi^*(a | s, T) = pi^*(a | s, z_task)` (A2'). Combined with the identifiability of `z_task` across embodiments (Yao 2024/2025, A1), this yields the realizability condition A3 needed to apply Foster 2024 LogLossBC."*

In other words, these two papers justify Theorem 1's Assumption A2 (policy sufficiency of the task latent). They do NOT substitute for Assumption A1 (identifiability) or Assumption A6 (GLS invariance).

---

## Connection to BC error bounds (Foster 2024)

Foster 2024 proves the LogLossBC bound

```
J(pi^*) - J(hatpi) <= 8R log(2|Pi|/delta) / n
```

under the assumption `pi^* in Pi` (realizability). The question is: *can we compose Huang/Lambrechts action-sufficiency into Foster's realizability?*

**Composition via Huang 2022** (dimension-mask route):

If the policy class `Pi` is parameterized as `{pi_theta(a | ASR(s), T) : theta}` (i.e. policies that consume *only* the ASR projection and the task), and the true expert satisfies `pi^*(a | s, T) = pi^*(a | ASR_T(s), T)` by Huang Proposition 1, then `pi^* in Pi` iff `Pi` is expressive enough on the ASR space. So **Huang gives us a principled reason to define the policy class on a small subspace** without losing realizability.

Pay attention to what breaks: if the learned ASR mask `hatASR` differs from the true `ASR_T` (e.g. because the SS-VAE regularization didn't converge), then policies in `Pi` parameterized by `hatASR` no longer realize `pi^*`, and Foster's realizability fails. Foster 2024 extends to "misspecified" classes in Section 4, paying an approximation-error cost; Huang's Proposition 2 (linear-Gaussian identifiability) could in principle bound this approximation error in the linear case, but the nonlinear case is open.

**Composition via Lambrechts 2024** (recurrent statistic route):

Parameterize `Pi = {pi_theta(a | f_phi(h))}` where `f_phi` is jointly trained with `pi_theta`. Lambrechts Theorem 1 says *if* `f_phi` satisfies (i)+(ii), then there exists a `g*` with `pi^* = g* circ f_phi`, so `pi^* in Pi` provided `pi_theta` has enough capacity on `Z`. Combined with Foster 2024 this gives

```
J(pi^*) - J(hatpi) <= 8R log(2|Pi_Z|/delta) / n_R
```

where `|Pi_Z|` is the complexity of the policy class *on the learned statistic space*, which can be MUCH smaller than `|Pi_H|` (the complexity on the raw history). This is where the sufficiency buys you sample efficiency.

**Open question**: neither Huang nor Lambrechts makes their learned representation's complexity explicit as a function of sample size -- they just say "use a VAE" or "use an RNN". To get a clean composition with Foster, we'd need to (a) bound the generalization error of the statistic-learning step (VAE or RNN), (b) bound the policy-class complexity on the statistic space. This is a two-level analysis that nobody has done yet, to our knowledge. It is a plausible contribution for our Theorem 1 proof.

**Risk flag**: if the statistic `f_phi` is learned from the SAME trajectories used for LogLossBC, there's a double-use / overfitting concern. Foster 2024 assumes the policy class is fixed a priori. A rigorous bound would require sample splitting (learn `f_phi` on one split, then apply LogLossBC with `Pi_Z` fixed to that `f_phi` on the second split). This is mentioned nowhere in the two papers.

---

## Open questions

1. **Non-linear identifiability of ASR.** Huang Proposition 2 is linear-Gaussian. Can we extend to a nonlinear setting via Yao-style contrastive / auxiliary-variable identifiability? (This is essentially the core question of our Theorem 1.)

2. **Uniqueness of Lambrechts's sufficient statistic.** Theorem 1 gives existence; any `f` satisfying (i)+(ii) is sufficient, but many non-equivalent `f`'s can satisfy these. Is there a *canonical* choice? (Lambrechts doesn't address this; Subramanian 2022 might.)

3. **Cross-domain invariance of ASR/sufficient statistic.** Neither paper discusses what happens when the ASR / sufficient statistic changes across environments. For our transfer theorem, we need the ASR projection learned on human data to *equal* the ASR projection on robot data (up to bijection). Nothing in either paper tells us when this holds.

4. **Composition with Foster 2024 LogLossBC via sample splitting.** As noted above, the cleanest way to compose is to split data -- learn `z_task` on split 1, LogLossBC on split 2 with a fixed `Pi_Z`. Nobody has written down this composition. It would be a clean technical contribution for our Theorem 1 proof.

5. **Is Lambrechts Theorem 1 tight?** (Is the "recurrent + predictive sufficient for reward + next info" condition necessary or only sufficient? The paper only proves one direction.) If not tight, could there be a weaker condition that still gives sufficiency, and would that help us?

6. **Bridge from value-function sufficiency to log-loss closeness.** Both papers prove "the optimal policy depends only on z". For Foster 2024, we need "realizable log-loss expert". These are related but not identical. A policy can be optimal for value without being the log-loss minimizer; e.g. optimal deterministic policies are non-unique. The realizability assumption of Foster 2024 needs `pi^* in Pi` as a *distributional* object, which is slightly stronger than Huang/Lambrechts's value-optimality sense.

---

## References used

- Huang, B., Lu, C., Leqi, L., Hernandez-Lobato, J.M., Glymour, C., Scholkopf, B., Zhang, K. (2022). Action-Sufficient State Representation Learning for Control with Structural Constraints. ICML 2022. arXiv:2110.05721. PDF: /tmp/papers/huang2022.pdf
- Lambrechts, G., Bolland, A., Ernst, D. (2024). Informed POMDP: Leveraging Additional Information in Model-Based RL. Reinforcement Learning Journal, vol 2, 2024. arXiv:2306.11488. PDF: /tmp/papers/lambrechts_informed.pdf
- Subramanian, J., Sinha, A., Seraj, R., Mahajan, A. (2022). Approximate Information State for Approximate Planning and Reinforcement Learning in Partially Observed Systems. JMLR 23(12):1-83. *(Referenced but not deeply read here; contains the base Proposition 4 + Theorem 5 that Lambrechts builds on.)*
- Spirtes, P., Glymour, C., Scheines, R. (1993). Causation, Prediction, and Search. *(Cited by Huang for the Markov + faithfulness assumption.)*
- Zhang, K., Hyvarinen, A. (2011). A general linear non-gaussian state-space model: Identifiability, identification, and applications. ACML. *(Cited by Huang Proposition 2 for the linear identifiability base.)*
- Foster, D.J., Block, A., Misra, D. (2024). Is Behavior Cloning All You Need? NeurIPS 2024. *(Composition target -- see foster_2024.md.)*
- Yao 2024, Yao 2025 (see yao_2024.md, yao_2025.md -- provide the encoder identifiability piece that Huang/Lambrechts do not address.)
