# Research Digest: Off-policy actor-critic (new Ch. 5) and Soft Actor-Critic (first half of new Ch. 6)

Compiled 2026-10-01. Chapters 5–6 and Labs 4–5 are written from this file and nothing else, so every number below is sourced.

**Labels (on every fact):**
- **VERIFIED**: read in the primary source during this session. The source key (table below) gives the URL; the bullet gives section, equation, table or figure.
- **FROM-KNOWLEDGE**: from memory and not checked against the source this session. Re-check before printing.
- **DERIVED**: computed in this session with a short numpy script (reproducible; snippets in §14). These numbers come from no paper and must never be attributed to one.

**How sources were read.** For arXiv papers I downloaded the LaTeX source (`arxiv.org/e-print/<id>`) and the PDF, converted the PDF with `pdftotext`, and took equation numbers from the PDF. Where numbers sat inside figures or image-only tables, I rendered the page and read the image. Those spots say "read off figure". Library defaults come from source files at a pinned version or commit.

## Source key

| Key | Source | URL / version read |
|---|---|---|
| DQN | Mnih et al., "Human-level control through deep RL", *Nature* 518:529–533 (2015) | https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf (DeepMind-hosted copy of the Nature paper incl. Methods + Extended Data) |
| TS93 | Thrun & Schwartz, "Issues in Using Function Approximation for RL", Proc. 4th Connectionist Models Summer School (1993) | https://www.ri.cmu.edu/pub_files/pub1/thrun_sebastian_1993_1/thrun_sebastian_1993_1.pdf |
| DQ10 | van Hasselt, "Double Q-learning", NeurIPS 2010 | https://papers.nips.cc/paper_files/paper/2010/file/091d584fced301b442654dd8c23b3fc9-Paper.pdf |
| DDQN | van Hasselt, Guez, Silver, "Deep RL with Double Q-learning", AAAI 2016 | https://arxiv.org/abs/1509.06461 (v3, 8 Dec 2015) |
| DPG | Silver et al., "Deterministic Policy Gradient Algorithms", ICML 2014 | http://proceedings.mlr.press/v32/silver14.pdf |
| DDPG | Lillicrap et al., "Continuous control with deep RL", ICLR 2016 | https://arxiv.org/abs/1509.02971 (v6, 5 Jul 2019) |
| TD3 | Fujimoto, van Hoof, Meger, "Addressing Function Approximation Error in Actor-Critic Methods", ICML 2018 | https://arxiv.org/abs/1802.09477 (v3, 22 Oct 2018) |
| SAC1 | Haarnoja, Zhou, Abbeel, Levine, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor", ICML 2018 | https://arxiv.org/abs/1801.01290 (**v2**, 8 Aug 2018 = ICML version; cross-checked against http://proceedings.mlr.press/v80/haarnoja18b/haarnoja18b.pdf + supp) |
| SAC1-v1 | the same arXiv id, **v1** (4 Jan 2018), pre-ICML draft | https://arxiv.org/pdf/1801.01290v1 |
| SAC2 | Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" | https://arxiv.org/abs/1812.05905 (v2, 29 Jan 2019) |
| SQL | Haarnoja, Tang, Abbeel, Levine, "RL with Deep Energy-Based Policies", ICML 2017 | https://arxiv.org/abs/1702.08165 |
| Z08 | Ziebart, Maas, Bagnell, Dey, "Maximum Entropy Inverse RL", AAAI 2008 | https://cdn.aaai.org/AAAI/2008/AAAI08-227.pdf |
| Z10 | Ziebart, PhD thesis "Modeling Purposeful Adaptive Behavior with the Principle of Maximum Causal Entropy", CMU-ML-10-110 (Dec 2010) | https://www.cs.cmu.edu/~bziebart/publications/thesis-bziebart.pdf |
| KW13 | Kingma & Welling, "Auto-Encoding Variational Bayes" | https://arxiv.org/abs/1312.6114 |
| MRFM20 | Mohamed, Rosca, Figurnov, Mnih, "Monte Carlo Gradient Estimation in Machine Learning", JMLR 21 (2020) | https://arxiv.org/abs/1906.10652 |
| QTOPT | Kalashnikov et al., "QT-Opt: Scalable Deep RL for Vision-Based Robotic Manipulation", CoRL 2018 | https://arxiv.org/abs/1806.10293 |
| SB3 | Stable-Baselines3 | https://github.com/DLR-RM/stable-baselines3. Release tag **v2.9.0** (latest PyPI release, uploaded 2026-06-15); master `7cfb4dd` (2026-09-09, version.txt `2.9.2a0`) has identical defaults except an added `n_steps` arg. Files: `sac/sac.py`, `sac/policies.py`, `td3/td3.py`, `td3/policies.py`, `common/distributions.py`, `common/buffers.py`, `common/off_policy_algorithm.py` |
| CRL | CleanRL | https://github.com/vwxyzjn/cleanrl, `cleanrl/sac_continuous_action.py` and `cleanrl/td3_continuous_action.py`, master, last commit touching both = `004f8a0` (2025-07-08) |
| SFUJIM | Author TD3 code | https://github.com/sfujim/TD3 (master: `main.py`, `TD3.py`, `README.md`) |
| SOFTL | Author SAC v2 code (softlearning) | https://github.com/rail-berkeley/softlearning, `softlearning/algorithms/sac.py` (master) |
| SPINUP | OpenAI Spinning Up | https://github.com/openai/spinningup, `spinup/algos/pytorch/sac/core.py` (master) |
| LEROBOT | LeRobot vendored in Lucas's HIL-SERL project | `/mnt/Storage/projects/hil-serl/vendor/lerobot` @ `4cec234` (2026-08-30): `src/lerobot/rl/algorithms/sac/{configuration_sac,sac_algorithm}.py`, `src/lerobot/policies/gaussian_actor/{configuration,modeling}_gaussian_actor.py` |

---

## 0. Notation crosswalk: collisions with the book's front-matter table

The book fixes $\pi_\theta$ (policy parameters $\theta$), $\tau$ (trajectory), $\epsilon$ (PPO clip), $H$ (chunk horizon), $u$ (flow time), $z$ (flow noise), $c$ (advantage condition), $\alpha$ (RECAP baseline damping) and $\beta$ (AWR temperature, and $\pi_\beta$ the behaviour policy). The papers below reuse most of these letters. VERIFIED against each paper's text; the *recommendations* are mine.

| Symbol in papers | Meaning in papers | Collides with book's | Recommendation |
|---|---|---|---|
| $\theta$ | **critic** params in TD3 (actor = $\phi$) and SAC1/SAC2 ($Q_\theta$, $\pi_\phi$, $V_\psi$). In DDPG, $\theta^Q$ and $\theta^\mu$; in DQN, the Q-net | $\pi_\theta$ = policy | Keep actor $\pi_\theta$/$\mu_\theta$; write critic $Q_\phi$, target $Q_{\bar\phi}$. **Warn the reader every time a paper equation is quoted with the letters swapped.** |
| $\tau$ | Polyak/soft target rate (DDPG, TD3, SAC) | trajectory $\tau$ | Use $\tau_{\text{tgt}}$ (stays recognisable as `tau` in code) |
| $\alpha$ | SAC/SQL temperature; also the step size in DQ10 eq. 1, DDQN eq. 1 and TD3 eq. 4 | RECAP baseline damping $\alpha$ | Keep $\alpha$ for the temperature (code says `alpha`, `log_alpha`, `ent_coef`); flag the collision once |
| $\epsilon,\ \epsilon_t$ | TD3 target-smoothing noise; SAC reparameterisation noise $\epsilon_t\sim\mathcal N$; ε-greedy (DQN); T&S error half-width $\varepsilon$ | PPO clip $\epsilon$ | Flag; consider $\xi$ for SAC's noise |
| $c$ | TD3 noise-clip bound; T&S $c=\varepsilon\frac{n-1}{n+1}$ | CFG advantage condition $c$ | Flag |
| $\mathcal H,\ \bar{\mathcal H}$ | entropy; SAC2 writes the target as $\mathcal H$ in eq. 11 and $\bar{\mathcal H}$ in eqs. 17–18 (same quantity) | chunk horizon $H$ | Use calligraphic $\mathcal H$ for entropy and $\bar{\mathcal H}$ for the target throughout |
| $u$ | SAC1 App. C: the pre-tanh Gaussian sample, $a=\tanh(u)$ | flow time $u$ (Ch. 9 after renumbering) | **Rename the pre-squash sample**, e.g. $\tilde a$, because Ch. 6 later discusses flow policies |
| $\mu$ | DPG/DDPG deterministic actor $\mu_\theta(s)$; SAC1 App. C density $\mu(u\mid s)$; Gaussian mean | no book symbol | Flag the density-vs-actor clash inside SAC App. C |
| $\mathcal D,\ D$ | replay buffer (SAC); divergence $D$ (QTOPT eq. 1); action dimension $D$ (SAC App. C) | no book symbol | Flag |
| $C$ | DQN target-copy period; DDQN Thm. 1 mean-squared error | no book symbol | Flag |
| $d$ | TD3 policy delay | no book symbol | OK |
| $m$ / $n$ | number of discrete actions (DDQN uses $m$, T&S uses $n$) | no book symbol | Pick one |
| $\beta$ | behaviour policy in DPG/DDPG ($\rho^\beta$) | $\pi_\beta$ | Consistent |
| $Z(s)$ | soft-policy normaliser (SAC eq. 4) | Ch. 4's $Z(s)$ | Consistent; say so, since it is the same object |

Paper typos to avoid copying (VERIFIED in the SAC2 TeX `body.tex`): SAC2 eq. (7) prints $Q_\theta(s_t,s_t)$ (should be $Q_\theta(s_t,a_t)$), and the dual-step text prints $\pi_T(s_T\mid s_T)$ (should be $\pi_T(a_T\mid s_T)$). DDPG §7 prints the pixel-net init range as "[3×10⁻⁴, 3×10⁻⁴]"; the minus sign is missing.

---

## 1. DQN: replay buffer and target network (Mnih et al. 2015, *Nature*)

Source: DQN. Main-text equations are unnumbered in the Nature letter; locations given by section.

- **Loss.** VERIFIED (main text p. 529):
$$L_i(\theta_i)=\mathbb{E}_{(s,a,r,s')\sim U(D)}\Big[\big(r+\gamma\max_{a'}Q(s',a';\theta_i^-)-Q(s,a;\theta_i)\big)^2\Big]$$
$\theta_i^-$ are the target-network parameters, "only updated with the Q-network parameters ($\theta_i$) every $C$ steps and are held fixed between individual updates". $U(D)$ means uniform sampling from the replay memory $D$.
- **Algorithm 1 terminal handling.** VERIFIED (Methods, Alg. 1): $y_j=r_j$ if the episode terminates at step $j{+}1$, otherwise $y_j=r_j+\gamma\max_{a'}\hat Q(\phi_{j+1},a';\theta^-)$. "Every C steps reset $\hat Q=Q$."
- **Why replay.** VERIFIED (Methods, "Training algorithm for deep Q-networks"), three stated reasons. (1) "each step of experience is potentially used in many weight updates, which allows for greater data efficiency". (2) Consecutive samples are strongly correlated, and "randomizing the samples breaks these correlations and therefore reduces the variance of the updates". (3) On-policy learning makes the current parameters determine the next training data, so "unwanted feedback loops may arise". With replay "the behaviour distribution is averaged over many of its previous states". Replay forces off-policy learning, "which motivates the choice of Q-learning". The buffer keeps only the last $N$ tuples and samples uniformly; the paper notes uniform sampling "gives equal importance to all transitions" (it points at prioritized sweeping as an improvement).
- **Why the target network.** VERIFIED (Methods): "an update that increases $Q(s_t,a_t)$ often also increases $Q(s_{t+1},a)$ for all $a$ and hence also increases the target $y_j$, possibly leading to oscillations or divergence of the policy. Generating the targets using an older set of parameters adds a delay…making divergence or oscillations much more unlikely."
- **Error clipping.** VERIFIED (Methods): the TD error is clipped to $[-1,1]$, which "corresponds to using an absolute value loss function for errors outside of the (−1,1) interval". This is the Huber loss; the paper does not use that name.
- **Hyperparameters, Extended Data Table 1.** VERIFIED (rendered table image, PDF p. 10):

| Hyperparameter | Value | Paper's description |
|---|---|---|
| minibatch size | 32 | |
| replay memory size | 1,000,000 | "SGD updates are sampled from this number of most recent frames" |
| agent history length | 4 | frames stacked as input |
| **target network update frequency** | **10,000** | "measured in the number of parameter updates … corresponds to the parameter C from Algorithm 1" |
| discount factor | 0.99 | |
| action repeat | 4 | |
| update frequency | 4 | "number of actions selected by the agent between successive SGD updates" |
| learning rate | 0.00025 | RMSProp |
| gradient momentum / squared gradient momentum / min squared gradient | 0.95 / 0.95 / 0.01 | RMSProp |
| initial / final exploration ε | 1 / 0.1 | linear anneal over the **final exploration frame** = 1,000,000 |
| replay start size | 50,000 | "A uniform random policy is run for this number of frames before learning starts" |
| no-op max | 30 | |

  - DERIVED: $C=10{,}000$ updates × 4 actions per update × 4 frames per action = 160,000 emulator frames between target copies. **Unit discrepancy:** DDQN's text says "the number of *frames* between each two copies of the target network" is 10,000 (see §2.3). Write "every 10,000 updates (Nature, Ext. Data Table 1)".
- **Other training facts.** VERIFIED (Methods): 50M frames of training ("around 38 days of game experience"); positive rewards clipped to +1 and negative to −1 during training; network input 84×84×4; conv 32@8×8 stride 4 → conv 64@4×4 stride 2 → conv 64@3×3 stride 1 → FC 512 → linear output, one per action (4–18 actions). Evaluation used ε = 0.05, 30 games of up to 5 min each.
- **Headline.** VERIFIED (main text): 49 Atari games; DQN beat the best prior RL methods on 43; reached "more than 75% of the human score on more than half of the games (29 games)".
- **Ablation of replay and target network, Extended Data Table 3.** VERIFIED (rendered table, PDF p. 12). 10M frames; best of 3 learning rates; agent evaluated every 250k frames for 135k frames; highest average episode score reported:

| Game | replay + target Q | replay, no target | no replay, target | no replay, no target |
|---|---|---|---|---|
| Breakout | 316.8 | 240.7 | 10.2 | 3.2 |
| Enduro | 1006.3 | 831.4 | 141.9 | 29.1 |
| River Raid | 7446.6 | 4102.8 | 2867.7 | 1453.0 |
| Seaquest | 2894.4 | 822.6 | 1003.0 | 275.8 |
| Space Invaders | 1088.9 | 826.3 | 373.2 | 302.0 |

  Teaching point (DERIVED from the table; corrected 2026-10-01 after Ch. 5 review): removing both is worst in every game. In four of the five games removing replay costs more than removing the target network; **Seaquest is the exception** (822.6 without the target network vs 1003.0 without replay).

- **Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed.** VERIFIED (PDF http://incompleteideas.net/book/RLbook2020.pdf, read 2026-10-01). Ch. 6 "Temporal-Difference Learning" (§6.4 "Sarsa: On-policy TD Control", §6.5 "Q-learning: Off-policy TD Control", §6.6 "Expected Sarsa": "just like Q-learning except that instead of the maximum over next state–action pairs it uses the expected value, taking into account how likely each action is under the current policy", §6.7 "Maximization Bias and Double Learning"). Ch. 11 "Off-policy Methods with Approximation", **§11.3 "The Deadly Triad"**: instability and divergence arise "whenever we combine all of the following three elements, making up what we call the deadly triad": function approximation; bootstrapping ("update targets that include existing estimates … rather than relying exclusively on actual rewards and complete returns"); off-policy training ("Training on a distribution of transitions other than that produced by the target policy"). "If any two elements of the deadly triad are present, but not all three, then instability can be avoided." Bibliographical remarks: first identified by Sutton (1995b); the name is due to Sutton (2015a).

---

## 2. Overestimation from a max over noisy estimates

### 2.1 Thrun & Schwartz (1993)

Source: TS93 (PDF pp. 2–4, read as page images).

- **Setup.** VERIFIED (§2): the stored values are $Q^{\text{approx}}(s',\hat a)=Q^{\text{target}}(s',\hat a)+Y^{\hat a}_{s'}$, where the noise $Y$ comes from the function approximator, has zero mean, and in the analysis is "independent, uniformly distributed random variables in the interval $[-\varepsilon,\varepsilon]$". The error in the update target is (their eq. 2)
$$Z_s=\gamma\Big(\max_{\hat a}Q^{\text{approx}}(s',\hat a)-\max_{\hat a}Q^{\text{target}}(s',\hat a)\Big).$$
  Key sentence: "zero-mean noise $Y$ may easily result in $Z_s$ with positive mean … max causes overestimation because it does not preserve the zero-mean property of the errors of its operands."
- **Lemma.** VERIFIED: if all $n$ actions share the same target Q-value, the average overestimation is $E[Z_s]=\gamma c$ with $c\overset{\text{def}}{=}\varepsilon\,\frac{n-1}{n+1}$. **Corollary:** $0\le E[Z_s]\le\gamma c$. The maximum occurs when all Q-values are equal, the minimum when the error intervals of the best and second-best actions do not overlap (Fig. 1). They expect $E[Z_s]$ near $\gamma c$ in "fine-grained navigation domains" (many near-equal actions) and near 0 in games (few good moves).
- **Failure bounds** (§3: goal-reward-only task, $r_{\text{goal}}=1$, deterministic transitions, optimal path of length $L$). VERIFIED. Necessary monotonicity condition (eq. 3): $Q(s_i,a_i)\le Q(s_{i+1},a_{i+1})$.
  - Theorem 1: with maximal repeated overestimation $\gamma c$ along the path, Q-learning "is expected to fail to learn an optimal policy if $\gamma>\frac{1}{1+c}$".
  - Condition (4): $\gamma^{L-1}-\gamma^L\ge\gamma c$. Theorem 2: failure expected if $\varepsilon>\frac{n+1}{n-1}\cdot\frac{(L-2)^{L-2}}{(L-1)^{L-1}}\ (\approx\frac1L)$. Theorem 3: failure if $\gamma^{L-1}-\gamma^L<\gamma c$.
  - Table 1 worked example: "if episodes of length $L=60$ with $n=5$ actions shall be learned, $\varepsilon$ must be smaller than .00943". DERIVED check: $\tfrac{6}{4}\cdot 58^{58}/59^{59}=0.009433$ ✓.

### 2.2 Double Q-learning (van Hasselt 2010)

Source: DQ10.

- **Cause named.** VERIFIED (abstract, §2): the overestimation comes from "a positive bias that is introduced because Q-learning uses the maximum action value as an approximation for the maximum expected value". The paper relates this to the "Winner's Curse" and says it "can be shown to follow from Jensen's inequality". Its emphasis is **stochastic environments** (noisy rewards and transitions), whereas TS93's is function-approximation noise.
- **Single vs double estimator.** VERIFIED (§2.1–2.2, eqs. 3–7):
  - The single estimator $\max_i\mu_i(S)$ estimates $\max_i E\{X_i\}$ (eq. 4). It is an unbiased estimate of $E\{\max_j\mu_j\}$ (eq. 5), not of $\max_i E\{X_i\}$, so it is biased upward.
  - The double estimator splits the samples into $S^A$ and $S^B$, picks $a^*$ with $\mu^A_{a^*}=\max_i\mu^A_i$, and reports $\mu^B_{a^*}$ (eq. 6).
  - **Lemma 1:** $E\{\mu^B_{a^*}\}=E\{X_{a^*}\}\le\max_iE\{X_i\}$, strict iff $P(a^*\notin\mathcal M)>0$. So the double estimator **can underestimate**. It "is unbiased when the variables are iid".
- **Algorithm 1 (tabular Double Q-learning).** VERIFIED. Randomly choose UPDATE(A) or UPDATE(B). For A: $a^*=\arg\max_aQ^A(s',a)$, then
$$Q^A(s,a)\leftarrow Q^A(s,a)+\alpha(s,a)\big(r+\gamma Q^B(s',a^*)-Q^A(s,a)\big),$$
  and symmetrically for B. Actions are chosen ε-greedily on the **average** of $Q^A$ and $Q^B$. "It is important that both Q functions learn from separate sets of experiences." The paper also says outright that underestimation "can occur".
- **Convergence.** VERIFIED (Thm. 1): both $Q^A$ and $Q^B$ converge to $Q^*$ w.p. 1 under the usual tabular conditions (finite MDP, $\gamma<1$, lookup table, infinitely many updates of each, Robbins–Monro step sizes, bounded reward variance).
- **Roulette example.** VERIFIED (§4.1): $\gamma=0.95$; 170 betting actions plus one "walk-away" action (USD 0); almost all bets pay an expected USD 0.947 per dollar (−USD 0.053 per play). After 100,000 trials of synchronous updates of all 171 actions, Q-learning valued **every** betting action at **USD 22.63–22.67** with a linear step size $1/n$, and at **USD 9.58–9.64** with a polynomial step size $1/n^{0.8}$. Double Q-learning "does not suffer from significant underestimations" there. The true value of every bet is negative.
- **Grid-world example.** VERIFIED (§4.2): a small grid; each non-terminal step pays −12 or +10 with equal probability; the goal pays +5 and ends the episode; the optimal policy ends in 5 actions, so the optimal average reward per step is +0.2. The optimal start-state value is $5\gamma^4-\sum_{k=0}^{3}\gamma^k\approx0.36$. Exploration: $\epsilon(s)=1/\sqrt{n(s)}$. Double Q gets much better average reward. Its value estimate does **not** get much closer to 0.36 within 10,000 steps, yet its policies are "clearly much better".
- **Not optimism.** VERIFIED (§5): Q-learning "can overestimate actions that have been tried often", unlike optimism in the face of uncertainty.

### 2.3 Double DQN (van Hasselt, Guez, Silver 2016)

Source: DDQN.

- **Targets.** VERIFIED (eqs. 2–4 and the Double DQN section):
$$Y^{Q}_t=R_{t+1}+\gamma\max_aQ(S_{t+1},a;\theta_t)\quad(2),\qquad Y^{DQN}_t=R_{t+1}+\gamma\max_aQ(S_{t+1},a;\theta^-_t)\quad(3)$$
$$Y^{DoubleQ}_t=R_{t+1}+\gamma Q\big(S_{t+1},\arg\max_aQ(S_{t+1},a;\theta_t);\theta'_t\big)\quad(4)$$
$$Y^{DoubleDQN}_t=R_{t+1}+\gamma Q\big(S_{t+1},\arg\max_aQ(S_{t+1},a;\theta_t);\theta^-_t\big)\quad\text{(unnumbered)}$$
  The max "uses the same values both to select and to evaluate an action". Double DQN selects with the online net and evaluates with the target net, which is "perhaps the minimal possible change to DQN". The target net is still a periodic copy. It is "not fully decoupled" from the online net.
- **How DDQN restates TS93.** VERIFIED (p. 2): with errors uniform in $[-\epsilon,\epsilon]$, "each target is overestimated up to $\gamma\epsilon\frac{m-1}{m+1}$, where $m$ is the number of actions". This matches TS93's Corollary.
- **Theorem 1 (lower bound).** VERIFIED (TeX + PDF p. 2): take a state where all true $Q_*(s,a)=V_*(s)$. Suppose the estimates are unbiased overall, $\sum_a(Q_t(s,a)-V_*(s))=0$, but not all correct: $\frac1m\sum_a(Q_t(s,a)-V_*(s))^2=C>0$, with $m\ge2$. Then
$$\max_aQ_t(s,a)\ \ge\ V_*(s)+\sqrt{\tfrac{C}{m-1}}.$$
  "This lower bound is tight." Under the same conditions "the lower bound on the absolute error of the Double Q-learning estimate is zero". The theorem does **not** assume independent errors.
- **Uniform example.** VERIFIED (appendix theorem): if the errors are independent and uniform in $[-1,1]$, then $E[\max_aQ_t(s,a)-V_*(s)]=\frac{m-1}{m+1}$.
- **Figure 1.** VERIFIED (caption and rendered figure): bias of a single Q-learning update with independent standard-normal errors, for 2…1024 actions, averaged over 100 repetitions. The orange (Q-learning) bars grow with the number of actions; the blue (double, independent second set) bars sit near 0. Caution: the bar heights (≈0 at 2 actions up to ≈1.5 at 1024) **do not equal** $E[\max$ of $m$ iid $\mathcal N(0,1)]$ (§14: 0.56 at $m=2$, 3.24 at $m=1024$). Do not redraw the figure as that quantity, and do not quote its bar heights as such.
- **Figure 2 (deterministic function-approximation example).** VERIFIED (rendered figure). 10 actions per state, all with the same true value. Each action's estimate is a degree-$d$ polynomial fit to exact samples, using a different subset of integer states per action.

| Row | True $V_*(s)$ | $d$ | avg error of $\max_aQ_t$ | avg error of Double-Q estimate |
|---|---|---|---|---|
| top | $\sin(s)$ | 6 | **+0.61** | −0.02 |
| middle | $2\exp(-s^2)$ | 6 | **+0.47** | +0.02 |
| bottom | $2\exp(-s^2)$ | 9 | **+3.35** | −0.02 |

  Message (VERIFIED, text): the more flexible fit ($d=9$) matches the samples exactly but overestimates far more at unsampled states. The process "is fully deterministic", so the bias needs neither environment noise nor an inflexible approximator.
- **Atari evidence.** VERIFIED (Fig. 3, text):
  - Estimated value = $\frac1T\sum_{t=1}^T\max_aQ(S_t,a;\theta)$ over evaluation phases of $T=125{,}000$ steps, compared with the actual discounted return of the final policy.
  - "Overestimations were observed for DQN in all 49 tested Atari games." Asterix and Wizard of Wor show extreme, log-scale overestimation, and the score drops when the overestimation begins.
  - Training: 200M frames, ≈1 week on one GPU per game.
- **Scores.** VERIFIED (Tables 1–2), human-normalised:

| Evaluation | DQN median / mean | Double DQN median / mean | Double DQN (tuned) |
|---|---|---|---|
| no-op starts, 5 min, 49 games (Table 1) | 93.5% / 241.1% | 114.7% / 330.3% | — |
| human starts, 30 min, 49 games (Table 2) | 47.5% / 122.0% | 88.4% / 273.1% | 116.7% / 475.2% |

  "Tuned" means: target-copy interval raised from 10,000 to 30,000 frames (paper's unit), exploration ε 0.1 → 0.01 in training and 0.001 in evaluation, and a single shared bias across action values. Untuned Double DQN changes *only* the target.
- **Overestimation is not always harmful.** VERIFIED: "Overoptimism does not always adversely affect the quality of the learned policy. For example, DQN achieves optimal behavior in Pong despite slightly overestimating the policy value". Also: "If all values would be uniformly higher then the relative action preferences are preserved".

---

## 3. Deterministic Policy Gradient (Silver et al. 2014)

Source: DPG (PMLR PDF).

- **Stochastic PG theorem (for contrast).** VERIFIED (eq. 2): $\nabla_\theta J(\pi_\theta)=\int_S\rho^\pi(s)\int_A\nabla_\theta\pi_\theta(a|s)Q^\pi(s,a)\,da\,ds=\mathbb E_{s\sim\rho^\pi,a\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a|s)Q^\pi(s,a)]$.
- **Intuition.** VERIFIED (§3.1, eqs. 6–7): in continuous action spaces greedy improvement "becomes problematic, requiring a global maximisation at every step". Instead, "move the policy in the direction of the gradient of $Q$":
$$\theta^{k+1}=\theta^k+\alpha\,\mathbb E_{s\sim\rho^{\mu^k}}\Big[\nabla_\theta\mu_\theta(s)\,\nabla_aQ^{\mu^k}(s,a)\big|_{a=\mu_\theta(s)}\Big]\quad(7)$$
  "By convention $\nabla_\theta\mu_\theta(s)$ is a Jacobian matrix such that each column is the gradient $\nabla_\theta[\mu_\theta(s)]_d$ of the $d$th action dimension".
- **Theorem 1 (Deterministic Policy Gradient Theorem).** VERIFIED (eq. 9), under regularity conditions A.1:
$$\nabla_\theta J(\mu_\theta)=\int_S\rho^\mu(s)\,\nabla_\theta\mu_\theta(s)\,\nabla_aQ^\mu(s,a)\big|_{a=\mu_\theta(s)}\,ds=\mathbb E_{s\sim\rho^\mu}\Big[\nabla_\theta\mu_\theta(s)\,\nabla_aQ^\mu(s,a)\big|_{a=\mu_\theta(s)}\Big].$$
  As in the stochastic theorem, "there is no need to compute the gradient of the state distribution".
- **Theorem 2 (limit of the stochastic PG).** VERIFIED (eq. 10): for $\pi_{\mu_\theta,\sigma}(a|s)=\nu_\sigma(\mu_\theta(s),a)$ with $\sigma$ controlling the variance, $\lim_{\sigma\downarrow0}\nabla_\theta J(\pi_{\mu_\theta,\sigma})=\nabla_\theta J(\mu_\theta)$.
- **Why it can be more sample-efficient.** VERIFIED (§1): "in the stochastic case, the policy gradient integrates over both state and action spaces, whereas in the deterministic case it only integrates over the state space … computing the stochastic policy gradient may require more samples, especially if the action space has many dimensions."
- **Off-policy DPG.** VERIFIED (eqs. 14–15): objective $J_\beta(\mu_\theta)=\int_S\rho^\beta(s)Q^\mu(s,\mu_\theta(s))ds$, with gradient $\nabla_\theta J_\beta(\mu_\theta)\approx\mathbb E_{s\sim\rho^\beta}[\nabla_\theta\mu_\theta(s)\nabla_aQ^\mu(s,a)|_{a=\mu_\theta(s)}]$. **This is an approximation:** "we have dropped a term that depends on $\nabla_\theta Q^{\mu_\theta}(s,a)$".
- **OPDAC (Q-learning critic), eqs. 16–18.** VERIFIED:
$$\delta_t=r_t+\gamma Q^w(s_{t+1},\mu_\theta(s_{t+1}))-Q^w(s_t,a_t),\quad w\leftarrow w+\alpha_w\delta_t\nabla_wQ^w(s_t,a_t),\quad \theta\leftarrow\theta+\alpha_\theta\nabla_\theta\mu_\theta(s_t)\nabla_aQ^w(s_t,a_t)|_{a=\mu_\theta(s)}.$$
  "Because the deterministic policy gradient removes the integral over actions, we can avoid importance sampling in the actor; and by using Q-learning, we can avoid importance sampling in the critic."
- **Compatible function approximation.** VERIFIED (Thm. 3): the critic does not bias the gradient if (1) $\nabla_aQ^w(s,a)|_{a=\mu_\theta(s)}=\nabla_\theta\mu_\theta(s)^\top w$ and (2) $w$ minimises the MSE between $\nabla_aQ^w$ and $\nabla_aQ^\mu$. Example form: $Q^w(s,a)=(a-\mu_\theta(s))^\top\nabla_\theta\mu_\theta(s)^\top w+V^v(s)$.
- **Experiments.** VERIFIED (§5):
  - Continuous bandit with quadratic cost $-r(a)=(a-a^*)^\top C(a-a^*)$, eigenvalues of $C$ in $\{0.1,1\}$, $a^*=[4,\dots,4]^\top$, $m=10,25,50$. COPDAC-B beats the stochastic actor-critic "by a very wide margin that grows larger with increasing dimension".
  - Octopus arm: 6 segments, 50 state variables, **20 action dimensions**, solved with COPDAC-Q.
- **Naming trap.** VERIFIED: in DPG, "**SAC**" (e.g. "SAC-B") means **stochastic actor-critic**, not Soft Actor-Critic.

---

## 4. DDPG (Lillicrap et al. 2015 / ICLR 2016)

Source: DDPG (v6).

- **The max problem, in the paper's words.** VERIFIED (§1): "DQN cannot be straightforwardly applied to continuous domains since it relies on a finding the action that maximizes the action-value function, which in the continuous valued case requires an iterative optimization process at every step."
  - Discretisation example: "a 7 degree of freedom system (as in the human arm) with the coarsest discretization $a_i\in\{-k,0,k\}$ for each joint leads to an action space with dimensionality: $3^7=2187$."
  - §3: greedy improvement "is too slow to be practical with large, unconstrained function approximators and nontrivial action spaces."
- **Equations.** VERIFIED (eqs. 2–7):
  - Bellman equation for a deterministic target policy: $Q^\mu(s_t,a_t)=\mathbb E_{r_t,s_{t+1}\sim E}[r(s_t,a_t)+\gamma Q^\mu(s_{t+1},\mu(s_{t+1}))]$ (3). "The expectation depends only on the environment. This means that it is possible to learn $Q^\mu$ off-policy".
  - Critic loss $L(\theta^Q)=\mathbb E_{s_t\sim\rho^\beta,a_t\sim\beta,r_t\sim E}[(Q(s_t,a_t|\theta^Q)-y_t)^2]$ (4).
  - Actor: $\nabla_{\theta^\mu}J\approx\mathbb E_{s_t\sim\rho^\beta}[\nabla_aQ(s,a|\theta^Q)|_{s=s_t,a=\mu(s_t)}\nabla_{\theta^\mu}\mu(s|\theta^\mu)|_{s=s_t}]$ (6). Footnote: "we ignored the discount in the state-visitation distribution $\rho^\beta$."
  - Exploration policy $\mu'(s_t)=\mu(s_t|\theta^\mu_t)+\mathcal N$ (7). Exploration is treated "independently from the learning algorithm".
- **Algorithm 1.** VERIFIED: a random process $\mathcal N$ is initialised per episode. Each step: act with $a_t=\mu(s_t|\theta^\mu)+\mathcal N_t$, store the tuple, sample $N$ transitions, then
$$y_i=r_i+\gamma Q'(s_{i+1},\mu'(s_{i+1}|\theta^{\mu'})|\theta^{Q'}),\qquad L=\tfrac1N\sum_i(y_i-Q(s_i,a_i|\theta^Q))^2,$$
  sampled actor gradient as in (6), and soft target updates $\theta^{Q'}\leftarrow\tau\theta^Q+(1-\tau)\theta^{Q'}$, $\theta^{\mu'}\leftarrow\tau\theta^\mu+(1-\tau)\theta^{\mu'}$. The algorithm has no terminal mask; implementations add one.
- **Soft targets.** VERIFIED (§3): "similar to the target network used in (Mnih et al., 2013) but modified for actor-critic and using 'soft' target updates, rather than directly copying the weights … with $\tau\ll1$." "We found that having both a target $\mu'$ and $Q'$ was required to have stable targets." Fig. 2: "Target networks are crucial."
- **Batch normalisation.** VERIFIED (§3): used on the state input, all layers of $\mu$, and all layers of $Q$ before the action input, to handle features with different physical units.
- **Hyperparameters.** VERIFIED (§7 "Experiment details"):
  - Adam, lr **1e-4 actor / 1e-3 critic**; L2 weight decay **1e-2** on $Q$; $\gamma=0.99$; **$\tau=0.001$**; ReLU hidden layers.
  - Actor output: tanh. Low-dim nets: 2 hidden layers of **400 and 300**; "Actions were not included until the 2nd hidden layer of Q."
  - Final-layer init uniform $[-3\times10^{-3},3\times10^{-3}]$ (low-dim) and $\pm3\times10^{-4}$ (pixels); other layers uniform $[-1/\sqrt f,1/\sqrt f]$ with $f$ the fan-in.
  - Minibatch **64** (low-dim) / 16 (pixels); replay buffer **10⁶**.
  - Exploration: **Ornstein–Uhlenbeck, $\theta=0.15$, $\sigma=0.2$** ("temporally correlated … in physical environments that have momentum").
  - Pixels: 3 conv layers of 32 filters, no pooling, then 2 FC layers of 200; action repeat 3; 9 feature maps; 64×64 input.
- **Results.** VERIFIED: "more than 20 simulated physics tasks". Table 1 is normalised so random = 0 and an iLQG planner with full model access = 1, over 5 replicas, ≤2.5M steps. Conclusion: "Nearly all of the problems we looked at were solved within 2.5 million steps of experience (and usually far fewer), a factor of 20 fewer steps than DQN requires for good Atari solutions."
- **DDPG's own view of value accuracy.** VERIFIED (Fig. 3 text): "in simple tasks DDPG estimates returns accurately without systematic biases. For harder tasks the Q estimates are worse". TD3 later measured clear overestimation on Hopper and Walker (§5). Present both rather than contradicting DDPG outright.

---

## 5. TD3 (Fujimoto, van Hoof, Meger 2018)

Source: TD3 (v3, incl. supplementary appendices A–F).

- **Name.** VERIFIED (§1 and §6, PDF of v3 read 2026-10-01): "the Twin Delayed Deep Deterministic policy gradient algorithm (TD3)".

### 5.1 Overestimation exists in deterministic actor-critic

- **Discrete-case statement.** VERIFIED (§4): $\mathbb E_\epsilon[\max_{a'}(Q(s',a')+\epsilon)]\ge\max_{a'}Q(s',a')$ (Thrun & Schwartz). "even initially zero-mean error can cause value updates to result in a consistent overestimation bias, which is then propagated through the Bellman equation."
- **Actor-critic argument (§4.1, eqs. 4–7).** VERIFIED. Take normalised gradient steps of size $\alpha$:
$$\phi_{\text{approx}}=\phi+\tfrac{\alpha}{Z_1}\mathbb E_{s\sim p_\pi}[\nabla_\phi\pi_\phi(s)\nabla_aQ_\theta(s,a)|_{a=\pi_\phi(s)}],\qquad \phi_{\text{true}}=\phi+\tfrac{\alpha}{Z_2}\mathbb E_{s\sim p_\pi}[\nabla_\phi\pi_\phi(s)\nabla_aQ^\pi(s,a)|_{a=\pi_\phi(s)}].$$
  For small enough $\alpha$: $\mathbb E[Q_\theta(s,\pi_{\text{approx}}(s))]\ge\mathbb E[Q_\theta(s,\pi_{\text{true}}(s))]$ (5) and $\mathbb E[Q^\pi(s,\pi_{\text{true}}(s))]\ge\mathbb E[Q^\pi(s,\pi_{\text{approx}}(s))]$ (6). **If** additionally $\mathbb E[Q_\theta(s,\pi_{\text{true}}(s))]\ge\mathbb E[Q^\pi(s,\pi_{\text{true}}(s))]$, then $\mathbb E[Q_\theta(s,\pi_{\text{approx}}(s))]\ge\mathbb E[Q^\pi(s,\pi_{\text{approx}}(s))]$ (7). App. B covers unnormalised gradients under a stronger condition (eq. 22).
  - Paper's caveats: the overestimation "may be minimal with each update", but it can grow, and "a feedback loop is created, in which suboptimal actions might be highly rated by the suboptimal critic".
- **Empirical evidence, Figure 1.** VERIFIED (text + rendered figure).
  - Method: DDPG and CDQ on Hopper-v1 and Walker2d-v1 over 1M steps. Estimated value = "average value estimate over 10000 states". True value = "the average discounted return over 1000 episodes following the current policy, starting from states sampled from the replay buffer".
  - Magnitudes at 1M steps, read off the figure (≈, ±10):

| Env | DDPG estimate | DDPG true | CDQ estimate | CDQ true |
|---|---|---|---|---|
| Hopper-v1 | ≈350 | ≈272 | ≈300 | ≈305 |
| Walker2d-v1 | ≈435 | ≈307 | ≈400 | ≈400 |

  So DDPG overestimates by roughly 80 (Hopper) and 130 (Walker), about 30–40% of the true value. CDQ tracks the true value, and on Hopper sits slightly below it. Quote these only as "approximately, read from TD3 Fig. 1".
- **Figure 2.** VERIFIED: the actor-critic variants of Double DQN (eq. 8, $y=r+\gamma Q_{\theta'}(s',\pi_\phi(s'))$) and Double Q-learning (eq. 9, a pair of actors and critics) also overestimate. "with the slow-changing policy in actor-critic, the current and target networks were too similar to make an independent estimation, and offered little improvement." Double Q-learning "is more effective, it does not entirely eliminate the overestimation."

### 5.2 Clipped Double Q-learning: the argument for the min

VERIFIED (§4.2):

- The two critics "are not entirely independent, due to the use of the opposite critic in the learning targets, as well as the same replay buffer. As a result, for some states s we will have $Q_{\theta_2}(s,\pi_{\phi_1}(s))>Q_{\theta_1}(s,\pi_{\phi_1}(s))$ … we propose to simply upper-bound the less biased value estimate $Q_{\theta_2}$ by the biased estimate $Q_{\theta_1}$." This gives eq. (10):
$$y_1=r+\gamma\min_{i=1,2}Q_{\theta'_i}(s',\pi_{\phi_1}(s')).$$
- **What it guarantees (exact wording):** "the value target cannot introduce any additional overestimation over using the standard Q-learning target. While this update rule may induce an underestimation bias, this is far preferable to overestimation bias, as unlike overestimated actions, the value of underestimated actions will not be explicitly propagated through the policy update."
- **Implementation:** a single actor optimised against $Q_{\theta_1}$, and the same target $y_2=y_1$ for $Q_{\theta_2}$. "If $Q_{\theta_2}>Q_{\theta_1}$ then the update is identical to the standard update and induces no additional bias. If $Q_{\theta_2}<Q_{\theta_1}$, this suggests overestimation has occurred and the value is reduced similar to Double Q-learning."
- **Secondary (variance) benefit:** "the minimum operator should provide higher value to states with lower variance estimation error, as the expected minimum of a set of random variables decreases as the variance of the random variables increases … leading to safer policy updates with stable learning targets."
- **Convergence:** App. A proves only the **finite-MDP, tabular** case. The target is $y=r+\gamma\min(Q^A(s',a^*),Q^B(s',a^*))$ with $a^*=\arg\max_aQ^A(s',a)$ (eq. 16), and both tables are updated toward $y$ (eq. 17). Under the usual tabular conditions it converges to $Q^*$ w.p. 1 (Theorem 1).

### 5.3 Variance: target networks and delayed policy updates (§5.1–5.2)

- **Error accumulation.** VERIFIED (eqs. 11–12): with residual TD error $\delta$, $Q_\theta(s,a)=r+\gamma\mathbb E[Q_\theta(s',a')]-\delta(s,a)$. Unrolling gives
$$Q_\theta(s_t,a_t)=\mathbb E_{s_i\sim p_\pi,a_i\sim\pi}\Big[\sum_{i=t}^T\gamma^{i-t}(r_i-\delta_i)\Big],$$
  so the estimate's variance grows with the variance of future rewards *and* future TD errors.
- **Figure 3.** VERIFIED: one random Hopper-v1 state's value estimate with $\tau\in\{1,0.1,0.01\}$, for a fixed and a learned policy. With a fixed policy all rates converge ($\tau=1$ is more volatile). "When the policy is trained with the current value estimate, the use of fast-updating target networks results in highly divergent behavior."
- **Delayed policy updates.** VERIFIED: "the policy network should be updated at a lower frequency than the value network, to first minimize error before introducing a policy update … only update the policy and target networks after a fixed number of updates $d$ to the critic." "This creates a two-timescale algorithm."

### 5.4 Target policy smoothing (§5.3)

- VERIFIED: "deterministic policies … can overfit to narrow peaks in the value estimate." The idealised target is $y=r+\mathbb E_\epsilon[Q_{\theta'}(s',\pi_{\phi'}(s')+\epsilon)]$ (13), approximated by
$$y=r+\gamma Q_{\theta'}(s',\pi_{\phi'}(s')+\epsilon),\qquad\epsilon\sim\text{clip}(\mathcal N(0,\sigma),-c,c)\qquad(14).$$
  "Reminiscent of Expected SARSA"; the noise is "chosen independently of the exploration policy"; "similar actions should have similar value."
- App. D (VERIFIED): the smoothed action is also clipped to the valid range, $\text{clip}(\pi_{\phi'}(s')+\epsilon,\ \text{min action},\ \text{max action})$.

### 5.5 TD3 assembled

- **Target (eq. 15).** VERIFIED:
$$y=r+\gamma\min_{i=1,2}Q_{\theta'_i}(s',\pi_{\phi'}(s')+\epsilon),\qquad\epsilon\sim\text{clip}(\mathcal N(0,\sigma),-c,c).$$
- **Algorithm 1.** VERIFIED:
  1. Initialise $Q_{\theta_1},Q_{\theta_2},\pi_\phi$ and targets $\theta'_i\leftarrow\theta_i$, $\phi'\leftarrow\phi$.
  2. Each step: act with $a\sim\pi_\phi(s)+\epsilon$, $\epsilon\sim\mathcal N(0,\sigma)$; store the transition.
  3. Sample $N$ transitions; set $\tilde a\leftarrow\pi_{\phi'}(s')+\epsilon$ with $\epsilon\sim\text{clip}(\mathcal N(0,\tilde\sigma),-c,c)$, and $y\leftarrow r+\gamma\min_iQ_{\theta'_i}(s',\tilde a)$.
  4. Update **both** critics: $\theta_i\leftarrow\arg\min N^{-1}\sum(y-Q_{\theta_i}(s,a))^2$.
  5. If $t \bmod d$: update $\phi$ by the DPG on **$Q_{\theta_1}$ only**, $\nabla_\phi J=N^{-1}\sum\nabla_aQ_{\theta_1}(s,a)|_{a=\pi_\phi(s)}\nabla_\phi\pi_\phi(s)$, then Polyak-update all targets.

  Note the two noise symbols: $\sigma$ for exploration, $\tilde\sigma$ for smoothing.
- **Terminal handling.** VERIFIED (App. D): $y=r$ only "if terminal $s'$ and $t<$ max horizon". A time-limit end still bootstraps.
- **Hyperparameters.** VERIFIED (§6.1 text + Table 3 + App. C):

| | TD3 / "Our DDPG" | original DDPG (Table 3 column) |
|---|---|---|
| critic lr / actor lr | 1e-3 / 1e-3 | 1e-3 / 1e-4 |
| critic regularisation | none | $10^{-2}\cdot\|\theta\|^2$ |
| optimiser | Adam | Adam |
| target update rate $\tau$ | **0.005** | 0.001 |
| batch size | **100** | 64 |
| iterations per time step | 1 | 1 |
| discount | 0.99 | 0.99 |
| reward scaling | 1.0 | 1.0 |
| normalised observations | False | True |
| gradient clipping | False | False |
| exploration | **$\mathcal N(0,0.1)$** | OU, $\theta=0.15,\mu=0,\sigma=0.2$ |
| networks | 400–300 ReLU; **critic gets (s,a) at the first layer**; actor tanh output | 400–300; action enters at the 2nd critic layer |

  TD3-only: target smoothing $\tilde\sigma=0.2$ (noise $\mathcal N(0,0.2)$), clip $c=0.5$ ("clipped to (−0.5, 0.5)"); delay **$d=2$** ("only updating the actor and target critic network every d iterations"); "the critics are only trained once per time step". Warm-up: "purely exploratory policy for the first 10000 time steps of stable length environments (HalfCheetah-v1 and Ant-v1) and the first 1000 time steps for the remaining environments". OU noise "offered no performance benefits". Replay "containing the entire history of the agent". 1M steps, evaluation every 5000 steps (10 episodes, no noise), 10 seeds.
- **Results, Table 1** (max average return over 10 trials of 1M steps). VERIFIED (rendered table):

| Env | TD3 | DDPG | Our DDPG | PPO | TRPO | ACKTR | SAC (old, see note) |
|---|---|---|---|---|---|---|---|
| HalfCheetah | 9636.95 ± 859.07 | 3305.60 | 8577.29 | 1795.43 | −15.57 | 1450.46 | 2347.19 |
| Hopper | 3564.07 ± 114.74 | 2020.46 | 1860.02 | 2164.70 | 2471.30 | 2428.39 | 2996.66 |
| Walker2d | 4682.82 ± 539.64 | 1843.85 | 3098.11 | 3317.69 | 2321.47 | 1216.70 | 1283.67 |
| Ant | 4372.44 ± 1000.33 | 1005.30 | 888.77 | 1083.20 | −75.85 | 1821.94 | 655.35 |

  Note (VERIFIED, App. E): this SAC was the author's **old** code (`haarnoja/sac`) with a **4-component Gaussian-mixture** policy, reward scale 3 for Walker2d/Ant and 1 elsewhere, and **1** gradient step per env step instead of the authors' 4. "This comparison is against a prior version of Soft Actor-Critic, while the most recent variant includes our Clipped Double Q-learning in the value update and produces competitive results to TD3 on most tasks."
- **Ablation, Table 2** (average return over the last 10 evaluations, 10 trials). VERIFIED (rendered). AHE = "our architecture, hyper-parameters and exploration":

| Method | HCheetah | Hopper | Walker2d | Ant |
|---|---|---|---|---|
| TD3 | 9532.99 | 3304.75 | 4565.24 | 4185.06 |
| DDPG | 3162.50 | 1731.94 | 1520.90 | 816.35 |
| AHE | 8401.02 | 1061.77 | 2362.13 | 564.07 |
| AHE + DP | 7588.64 | 1465.11 | 2459.53 | 896.13 |
| AHE + TPS | 9023.40 | 907.56 | 2961.36 | 872.17 |
| AHE + CDQ | 6470.20 | 1134.14 | 3979.21 | 3818.71 |
| TD3 − DP | 9590.65 | 2407.42 | 4695.50 | 3754.26 |
| TD3 − TPS | 8987.69 | 2392.59 | 4033.67 | 4155.24 |
| TD3 − CDQ | 9792.80 | 1837.32 | 2579.39 | 849.75 |
| DQ-AC | 9433.87 | 1773.71 | 3100.45 | 2445.97 |
| DDQN-AC | 10306.90 | 2155.75 | 3116.81 | 1092.18 |

  Paper's reading: "While the addition of only a single component causes insignificant improvement in most cases, the addition of combinations performs at a much higher level." Removing CDQ hurts most on Hopper, Walker and Ant (Ant 4185 → 850).
- **Author code drifted from the paper.** VERIFIED (SFUJIM `README.md`: "Code is no longer exactly representative of the code used in the paper. Minor adjustments to hyperparamters"):

| | paper | current `sfujim/TD3` main.py/TD3.py |
|---|---|---|
| warm-up | 1e3 or 1e4 | `start_timesteps=25e3` |
| batch | 100 | 256 |
| lr | 1e-3 | 3e-4 (actor and critic) |
| network | 400–300 | 256–256 |

  Unchanged: expl_noise 0.1, $\gamma$ 0.99, $\tau$ 0.005, policy_noise 0.2, noise_clip 0.5, policy_freq 2.

---

## 6. Soft Actor-Critic v1 (Haarnoja, Zhou, Abbeel, Levine; ICML 2018)

Source: SAC1 = arXiv v2 (identical to the ICML text; App. C equation numbers 20–21 confirmed in the PMLR supplement).

- **Max-entropy objective.** VERIFIED (eq. 1):
$$J(\pi)=\sum_{t=0}^T\mathbb E_{(s_t,a_t)\sim\rho_\pi}\big[r(s_t,a_t)+\alpha\mathcal H(\pi(\cdot|s_t))\big].$$
  "The conventional objective can be recovered in the limit as $\alpha\to0$." **SAC1 then drops $\alpha$**: "we will omit writing the temperature explicitly, as it can always be subsumed into the reward by scaling it by $\alpha^{-1}$." So SAC1's equations have no $\alpha$, and **reward scale** plays its role. The discounted infinite-horizon form is in App. A (eq. 14).
- **Stated benefits.** VERIFIED (§3.2): the policy "is incentivized to explore more widely, while giving up on clearly unpromising avenues"; it "can capture multiple modes of near-optimal behavior"; and the authors observe faster learning.
- **Soft policy evaluation.** VERIFIED (eqs. 2–3):
$$\mathcal T^\pi Q(s_t,a_t)\triangleq r(s_t,a_t)+\gamma\,\mathbb E_{s_{t+1}\sim p}[V(s_{t+1})],\qquad V(s_t)=\mathbb E_{a_t\sim\pi}[Q(s_t,a_t)-\log\pi(a_t|s_t)].$$
  Lemma 1: repeated application converges to the soft Q of $\pi$ (assumes $|A|<\infty$). Proof (App. B.1): standard policy evaluation with the entropy-augmented reward $r_\pi(s_t,a_t)\triangleq r(s_t,a_t)+\mathbb E_{s_{t+1}}[\mathcal H(\pi(\cdot|s_{t+1}))]$ (eq. 15).
- **Soft policy improvement.** VERIFIED (eq. 4, Lemma 2, Thm. 1):
$$\pi_{\text{new}}=\arg\min_{\pi'\in\Pi}D_{KL}\Big(\pi'(\cdot|s_t)\,\Big\|\,\frac{\exp(Q^{\pi_{\text{old}}}(s_t,\cdot))}{Z^{\pi_{\text{old}}}(s_t)}\Big).$$
  $Z$ "does not contribute to the gradient". Lemma 2 gives $Q^{\pi_{\text{new}}}\ge Q^{\pi_{\text{old}}}$. Theorem 1: soft policy iteration converges to the optimum **within the class $\Pi$** (tabular, $|A|<\infty$).
- **Practical SAC1 losses (three function approximators $V_\psi$, $Q_\theta$, $\pi_\phi$ plus target $V_{\bar\psi}$).** VERIFIED (eqs. 5–13):
$$J_V(\psi)=\mathbb E_{s_t\sim\mathcal D}\Big[\tfrac12\big(V_\psi(s_t)-\mathbb E_{a_t\sim\pi_\phi}[Q_\theta(s_t,a_t)-\log\pi_\phi(a_t|s_t)]\big)^2\Big]\quad(5)$$
$$\hat\nabla_\psi J_V=\nabla_\psi V_\psi(s_t)\big(V_\psi(s_t)-Q_\theta(s_t,a_t)+\log\pi_\phi(a_t|s_t)\big)\quad(6)\quad\text{(actions from the current policy, not the buffer)}$$
$$J_Q(\theta)=\mathbb E_{(s_t,a_t)\sim\mathcal D}\Big[\tfrac12\big(Q_\theta(s_t,a_t)-\hat Q(s_t,a_t)\big)^2\Big],\quad \hat Q(s_t,a_t)=r(s_t,a_t)+\gamma\,\mathbb E_{s_{t+1}\sim p}[V_{\bar\psi}(s_{t+1})]\quad(7,8)$$
$$J_\pi(\phi)=\mathbb E_{s_t\sim\mathcal D}\Big[D_{KL}\Big(\pi_\phi(\cdot|s_t)\,\Big\|\,\frac{\exp(Q_\theta(s_t,\cdot))}{Z_\theta(s_t)}\Big)\Big]\quad(10)$$
$$a_t=f_\phi(\epsilon_t;s_t)\quad(11),\qquad J_\pi(\phi)=\mathbb E_{s_t\sim\mathcal D,\epsilon_t\sim\mathcal N}\big[\log\pi_\phi(f_\phi(\epsilon_t;s_t)|s_t)-Q_\theta(s_t,f_\phi(\epsilon_t;s_t))\big]\quad(12)$$
$$\hat\nabla_\phi J_\pi=\nabla_\phi\log\pi_\phi(a_t|s_t)+\big(\nabla_{a_t}\log\pi_\phi(a_t|s_t)-\nabla_{a_t}Q(s_t,a_t)\big)\nabla_\phi f_\phi(\epsilon_t;s_t)\quad(13)$$
  - Why reparameterise (VERIFIED, §4.2): "the target density is the Q-function, which is represented by a neural network an can be differentiated, and it is thus convenient to apply the reparameterization trick instead, resulting in a lower variance estimator." Eq. 13 "extends the DDPG style policy gradients … to any tractable stochastic policy".
  - FROM-KNOWLEDGE (reading of eq. 13): the first term is the *explicit* $\phi$-dependence of $\log\pi_\phi$ with $a_t$ held fixed; the second is the path through $a_t$. Autodiff on eq. 12 produces both automatically.
- **Why a separate V (SAC1 only).** VERIFIED (§4.2): "There is no need in principle to include a separate function approximator for the state value … but in practice, including a separate function approximator for the soft value can stabilize training and is convenient to train simultaneously". The related-work section credits it with making "training more stable" compared with SVG(0).
- **Two Q-functions.** VERIFIED (§4.2): two Q-functions trained independently on $J_Q(\theta_i)$; "We then use the minimum of the Q-functions for the value gradient in Equation 6 and policy gradient in Equation 13, as proposed by Fujimoto et al. (2018)." SAC1 can learn a 21-D Humanoid with one Q, but two "significantly speed up training, especially on harder tasks". In SAC1 the min enters the **V regression target**; the Q target uses $V_{\bar\psi}$, not a min.
- **Algorithm 1.** VERIFIED. Per env step: $a_t\sim\pi_\phi$, store. Per gradient step: update $\psi$, then $\theta_{1,2}$, then $\phi$, then $\bar\psi\leftarrow\tau\psi+(1-\tau)\bar\psi$. "In practice, we take a single environment step followed by one or several gradient steps."
- **tanh squashing and its log-likelihood correction.** VERIFIED (**Appendix C, eqs. 20–21**; in SAC2 the same equations are **App. C, eqs. 25–26**). "We use an unbounded Gaussian as the action distribution", with $u\in\mathbb R^D$ having density $\mu(u|s)$ and $a=\tanh(u)$ elementwise:
$$\pi(a|s)=\mu(u|s)\,\Big|\det\Big(\frac{da}{du}\Big)\Big|^{-1}\quad(20),\qquad \log\pi(a|s)=\log\mu(u|s)-\sum_{i=1}^D\log\big(1-\tanh^2(u_i)\big)\quad(21).$$
  The Jacobian $da/du=\text{diag}(1-\tanh^2(u))$ is diagonal.
- **Hyperparameters, App. D Table 1.** VERIFIED:

| | SAC | SAC (hard target update) |
|---|---|---|
| optimiser / lr | Adam / 3·10⁻⁴ (shared) | same |
| discount | 0.99 | same |
| replay buffer | 10⁶ | same |
| hidden layers / units (all networks) | 2 / 256 | same |
| minibatch | 256 | same |
| nonlinearity | ReLU | same |
| target smoothing $\tau$ | 0.005 | 1 |
| target update interval | 1 | 1000 |
| gradient steps | 1 | 4 (1 for humanoids) |

- **Reward scale, App. D Table 2.** VERIFIED. Action dims and reward scale per env: Hopper-v1 3 → **5**, Walker2d-v1 6 → **5**, HalfCheetah-v1 6 → **5**, Ant-v1 8 → **5**, Humanoid-v1 17 → **20**, Humanoid (rllab) 21 → **10**.
- **Sensitivity (Fig. 3, Ant-v1).** VERIFIED:
  - (a) Evaluating with the **mean action** beats stochastic evaluation. "The mean action does not, in general, correspond the optimal action for the maximum return objective."
  - (b) Reward scale ∈ {1, 3, 10, 30, 100}: too small gives a nearly uniform policy that "fails to exploit the reward signal"; too large "learns quickly at first, but the policy then becomes nearly deterministic, leading to poor local minima". "In practice, we found reward scale to be the only hyperparameter that requires tuning."
  - (c) $\tau\in\{0.0001,0.001,0.01,0.1\}$: a large $\tau$ can be unstable, a small one is slower. "The range of suitable values of $\tau$ [is] relatively wide", and 0.005 was used everywhere.
- **Stochastic vs deterministic (Fig. 2, App. E Fig. 4).** VERIFIED. The deterministic SAC variant is "equivalent to DDPG that uses two Q-functions, hard target updates, and removes the target actor", with fixed Gaussian exploration noise. It "exhibits very high variability across seeds" on Humanoid (rllab). "Learning a stochastic policy with entropy maximization can drastically stabilize training."
- **Comparative results.** VERIFIED (§5.1): SAC matches the baselines on easy tasks and beats them on hard ones. "DDPG fails to make any progress on Ant-v1, Humanoid-v1, and Humanoid (rllab)". Five seeds, one evaluation rollout every 1000 steps; the shaded band is min/max. SAC1 compares against TD3 "(concurrent)" using the author implementation.
- **Version history (important).** VERIFIED (SAC1-v1 text, 4 Jan 2018): the **first arXiv draft** differed from the ICML paper:
  - policy: a **Gaussian mixture, K = 4** ("typically just two or four [components] is sufficient");
  - policy gradient: the **likelihood-ratio (score-function) estimator** with a baseline, because "if the policy depends on discrete latent variables, such as is the case for mixture models, the reparametrization trick cannot be used";
  - **no twin Q / min** anywhere in the text;
  - shared hyperparameters lr 3·10⁻⁴, $\gamma$ 0.99, **$\tau$ 0.01**, K = 4, 2 layers of **128** units;
  - reward scales Swimmer (rllab) 100, Hopper 1, HalfCheetah 1, Walker2d 3, Ant 3, Humanoid (rllab) 3; gradient steps 4, 4, 4, 4, 1, 1.

  The TD3 paper's SAC baseline is this version (TD3 App. E).

---

## 7. SAC v2: "Soft Actor-Critic Algorithms and Applications" (Haarnoja et al. 2018/2019)

Source: SAC2 (v2). Authors: Haarnoja, Zhou, Hartikainen, Tucker, Ha, Tan, Kumar, Zhu, Gupta, Abbeel, Levine (UC Berkeley + Google Brain). Code: github.com/rail-berkeley/softlearning.

- **The temperature is explicit again.** VERIFIED (eqs. 1, 3, 4):
  - Objective $\pi^*=\arg\max_\pi\sum_t\mathbb E_{(s_t,a_t)\sim\rho_\pi}[r(s_t,a_t)+\alpha\mathcal H(\pi(\cdot|s_t))]$;
  - $V(s_t)=\mathbb E_{a_t\sim\pi}[Q(s_t,a_t)-\alpha\log\pi(a_t|s_t)]$;
  - improvement target $\exp(\tfrac1\alpha Q^{\pi_{\text{old}}}(s_t,\cdot))/Z^{\pi_{\text{old}}}(s_t)$.

  Motivation (VERIFIED, §1): "Unlike in conventional reinforcement learning, where the optimal policy is independent of scaling of the reward function, in maximum entropy reinforcement learning the scaling factor has to be compensated by the choice a of suitable temperature, and a sub-optimal temperature can drastically degrade performance".
- **V network removed.** VERIFIED (footnote 1, §4.2): "In (Haarnoja et al., 2018c) we introduced an additional function approximator for the value function, but later found it to be unnecessary." The soft value is computed implicitly from Q and $\pi$ via eq. 3, using a **target soft-Q** $\bar\theta$ (an exponential moving average):
$$J_Q(\theta)=\mathbb E_{(s_t,a_t)\sim\mathcal D}\Big[\tfrac12\Big(Q_\theta(s_t,a_t)-\big(r(s_t,a_t)+\gamma\,\mathbb E_{s_{t+1}\sim p}[V_{\bar\theta}(s_{t+1})]\big)\Big)^2\Big]\quad(5)$$
$$\hat\nabla_\theta J_Q=\nabla_\theta Q_\theta(a_t,s_t)\Big(Q_\theta(s_t,a_t)-\big(r(s_t,a_t)+\gamma(Q_{\bar\theta}(s_{t+1},a_{t+1})-\alpha\log\pi_\phi(a_{t+1}|s_{t+1}))\big)\Big)\quad(6)$$
  Here $a_{t+1}$ is sampled from the **current** policy. There is no target actor.
- **Policy loss.** VERIFIED (eqs. 7, 9, 10). Eq. 7 is printed with the typo $Q_\theta(s_t,s_t)$:
$$J_\pi(\phi)=\mathbb E_{s_t\sim\mathcal D}\big[\mathbb E_{a_t\sim\pi_\phi}[\alpha\log\pi_\phi(a_t|s_t)-Q_\theta(s_t,a_t)]\big]\ (7),\quad J_\pi(\phi)=\mathbb E_{s_t\sim\mathcal D,\epsilon_t\sim\mathcal N}\big[\alpha\log\pi_\phi(f_\phi(\epsilon_t;s_t)|s_t)-Q_\theta(s_t,f_\phi(\epsilon_t;s_t))\big]\ (9)$$
- **Twin Q.** VERIFIED (§6): "use the minimum of the soft Q-functions for the stochastic gradient in Equation 6 and policy gradient in Equation 10". So the min applies in **both** the critic target and the actor loss.
- **Automatic temperature: the constrained problem.** VERIFIED (eq. 11):
$$\max_{\pi_{0:T}}\ \mathbb E_{\rho_\pi}\Big[\sum_{t=0}^Tr(s_t,a_t)\Big]\quad\text{s.t.}\quad\mathbb E_{(s_t,a_t)\sim\rho_\pi}[-\log\pi_t(a_t|s_t)]\ge\mathcal H\quad\forall t.$$
  - "For fully observed MDPs, the policy that optimizes the expected return is deterministic, so we expect this constraint to usually be tight and do not need to impose an upper bound on the entropy."
  - Why not just fix the entropy: "the policy should be free to explore more in regions where the optimal action is uncertain, but remain more deterministic in states with a clear distinction between good and bad actions". So only the **average** entropy is constrained.
- **Dual derivation.** VERIFIED (eqs. 12–17). Solved backward in time. At the last step, with dual variable $\alpha_T$:
$$\max_{\pi_T}\mathbb E[r(s_T,a_T)]=\min_{\alpha_T\ge0}\max_{\pi_T}\mathbb E[r(s_T,a_T)-\alpha_T\log\pi(a_T|s_T)]-\alpha_T\mathcal H\quad(13).$$
  "We have also used strong duality, which holds since the objective is linear and the constraint (entropy) is convex function in $\pi_T$." Recursive soft Q (eq. 15); optimal dual variable
$$\alpha^*_t=\arg\min_{\alpha_t}\mathbb E_{a_t\sim\pi^*_t}\big[-\alpha_t\log\pi^*_t(a_t|s_t;\alpha_t)-\alpha_t\bar{\mathcal H}\big]\quad(17).$$
- **Practical temperature loss.** VERIFIED (eq. 18, §6):
$$J(\alpha)=\mathbb E_{a_t\sim\pi_t}\big[-\alpha\log\pi_t(a_t|s_t)-\alpha\bar{\mathcal H}\big].$$
  This approximates dual gradient descent with truncated primal optimisation: "can be shown to converge under convexity assumptions … While such assumptions do not apply to the case of nonlinear function approximators such as neural networks, we found this approach to still work in practice." The paper does **not** specify optimising $\log\alpha$; implementations do (§10).
  - DERIVED: $\partial J/\partial\alpha=\mathbb E[-\log\pi]-\bar{\mathcal H}=\mathcal H(\pi)-\bar{\mathcal H}$. Gradient descent therefore *lowers* $\alpha$ when the entropy is above target and *raises* it when below.
- **Target entropy.** VERIFIED (App. D Table 1): "entropy target $-\dim(\mathcal A)$ (e.g., −6 for HalfCheetah-v1)". The paper gives no derivation; it is a heuristic default. SOFTL names it `heuristic_target_entropy`, $=-\prod(\text{action\_space.shape})$.
- **Algorithm 1.** VERIFIED. Inputs $\theta_1,\theta_2,\phi$; $\bar\theta_i\leftarrow\theta_i$. Per gradient step: $\theta_i\leftarrow\theta_i-\lambda_Q\hat\nabla J_Q(\theta_i)$ for $i=1,2$; $\phi\leftarrow\phi-\lambda_\pi\hat\nabla_\phi J_\pi(\phi)$; $\alpha\leftarrow\alpha-\lambda\hat\nabla_\alpha J(\alpha)$; $\bar\theta_i\leftarrow\tau\theta_i+(1-\tau)\bar\theta_i$.
- **Hyperparameters, App. D Table 1.** VERIFIED: Adam; lr 3·10⁻⁴; $\gamma$ 0.99; buffer 10⁶; 2 hidden layers of 256 (all networks); batch 256; entropy target $-\dim(\mathcal A)$; ReLU; $\tau$ 0.005; target update interval 1; gradient steps 1.
- **Benchmarks.** VERIFIED (§7.1, Fig. 1): both learned-$\alpha$ and fixed-$\alpha$ (tuned per env) SAC are compared with DDPG, TD3 and PPO on v2 MuJoCo envs and rllab Humanoid, 5 seeds. "The automatic temperature tuning scheme works well across all the environments, and thus effectively eliminates the need for tuning the temperature."
- **Real robot 1: Minitaur quadruped.** VERIFIED (§7.2):
  - Hardware: Minitaur, a small quadruped with **8 direct-drive actuators**, two per leg, moving in the sagittal plane.
  - Action: swing angle and extension of each leg, mapped to motor positions tracked by a PD controller.
  - Observation: motor angles plus roll, pitch and their angular velocities; yaw excluded "since it is unreliable due to drift". Latency and contacts make the dynamics non-Markovian, so the state stacks "the current and past five observations and actions".
  - Reward: forward velocity (from **motion capture**), minus a penalty on angular acceleration (finite differences of the last three actions), plus penalties for large pitch and for extending the front legs under the robot (the most common failures needing manual reset).
  - Networks: 2×256. Pipeline: asynchronous training on a workstation and data collection on an on-board **Nvidia Jetson TX2**.
  - Result: "learns to walk from **160k environment steps, or approximately 400 episodes with maximum length of 500 steps**, which amount to approximately **2 hours** of real-world training time". Trained on flat terrain only, it walks up and down a slope, rams through a wooden-block obstacle and steps down stairs "without any additional learning". Claimed "the first example of a deep reinforcement learning algorithm learning underactuated quadrupedal locomotion directly in the real world without any simulation or pretraining".
- **Real robot 2: dexterous valve turning (D'Claw).** VERIFIED (§7.3, Figs. 3–4):
  - Hardware: 3-finger "dclaw" hand, **9 DoF**, Dynamixel servos; the policy sends target joint angles to an on-board PID.
  - Task: rotate a faucet-like valve so its colored part faces right, from a uniformly random start each episode.
  - Observation: **raw RGB images (32×32 per Fig. 3)** plus finger joint positions and velocities. The valve angle comes from a reset motor, used for the reward but **not given to the policy**.
  - Image network: two conv layers (four 3×3 filters) with max-pool (3×3), then two FC layers of 256.
  - Result: **from images, 300k environment steps ≈ 20 hours** "including all resets and neural network training time". **From the valve angle (no images), 3 hours**, versus **7.4 hours** reported earlier with PPO on the same task (Zhu et al. 2018, arXiv 1810.06045). Fig. 4 plots median distance to target (radians).
  - Not stated in the paper: a success rate or an episode count for the valve task. Do not invent them.

---

## 8. Soft Q-learning and max-entropy background (short)

### 8.1 Soft Q-learning (Haarnoja, Tang, Abbeel, Levine 2017)

Source: SQL.
- **Objective.** VERIFIED (eq. 2): $\pi^*_{\text{MaxEnt}}=\arg\max_\pi\sum_t\mathbb E_{(s_t,a_t)\sim\rho_\pi}[r(s_t,a_t)+\alpha\mathcal H(\pi(\cdot|s_t))]$. This differs from Boltzmann exploration and PGQ, "which greedily maximize entropy at the current time step, but do not explicitly optimize for policies that aim to reach *states* where they will have high entropy in the future."
- **Energy-based policy.** VERIFIED (eq. 3): $\pi(a_t|s_t)\propto\exp(-\mathcal E(s_t,a_t))$ with $\mathcal E=-\frac1\alpha Q_{\text{soft}}$.
- **Theorem 1 (eqs. 4–6).** VERIFIED:
$$V^*_{\text{soft}}(s_t)=\alpha\log\int_{\mathcal A}\exp\Big(\tfrac1\alpha Q^*_{\text{soft}}(s_t,a')\Big)da',\qquad\pi^*_{\text{MaxEnt}}(a_t|s_t)=\exp\Big(\tfrac1\alpha\big(Q^*_{\text{soft}}(s_t,a_t)-V^*_{\text{soft}}(s_t)\big)\Big).$$
  $\frac1\alpha Q_{\text{soft}}$ "acts as the negative energy, and $\frac1\alpha V_{\text{soft}}$ serves as the log-partition function."
- **Soft Bellman equation.** VERIFIED (eq. 7, Thm. 2): $Q^*_{\text{soft}}(s_t,a_t)=r_t+\gamma\mathbb E_{s_{t+1}\sim p_s}[V^*_{\text{soft}}(s_{t+1})]$. The hard equation is recovered as $\alpha\to0$, where the log-integral becomes a hard max.
- **Soft Q-iteration** (eqs. 8–9, Thm. 3) converges (citing Fox et al.). In practice:
  - $V_{\text{soft}}$ is estimated by importance sampling, $\alpha\log\mathbb E_{q_{a'}}[\exp(\frac1\alpha Q(s_t,a'))/q_{a'}(a')]$ (eq. 10);
  - $Q$ is trained on $J_Q(\theta)=\mathbb E[\frac12(\hat Q^{\bar\theta}_{\text{soft}}-Q^\theta_{\text{soft}})^2]$ against a target network (eq. 11);
  - sampling from the EBM uses an **amortized Stein variational gradient descent (SVGD)** sampling network (eqs. 12–14).
- **Relation to actor-critic.** VERIFIED (§4 related work): the SVGD actor update "differs [from DDPG] only in the addition of the $\kappa$ term", and without it "our actor would estimate a maximum a posteriori (MAP) action"; this casts "DDPG as simply an approximate Q-learning method, where the actor serves the role of an approximate maximizer". SAC1 §2 says SQL "is not a true actor-critic algorithm: the Q-function is estimating the optimal Q-function, and the actor does not directly affect the Q-function except through the data distribution".
- **Experiments.** VERIFIED (§6): a multi-goal 2D point mass where the max-ent policy reaches all four goals while DDPG "randomly commits to a single goal"; exploration in swimmer and quadruped mazes; **pretraining** a quadruped to run in arbitrary directions, then finetuning on hallways and a U-maze, which beats a DDPG-pretrained initialisation.

### 8.2 Ziebart: where "soft" values come from

- **MaxEnt IRL (2008).** VERIFIED (Z08 eq. 2): for deterministic MDPs the max-ent path distribution is $P(\zeta_i|\theta)=\frac{1}{Z(\theta)}e^{\theta^\top f_{\zeta_i}}=\frac{1}{Z(\theta)}e^{\sum_{s_j\in\zeta_i}\theta^\top f_{s_j}}$. "Plans with equivalent rewards have equal probabilities, and plans with higher rewards are exponentially more preferred." Data: GPS traces from **25 Yellow Cab drivers over 12 weeks, >100,000 miles, >3,000 hours, ~13,000 trips** around Pittsburgh (route-preference modelling).
- **Maximum causal entropy (2010 thesis).** VERIFIED (Z10 Theorem 6.8, eqs. 6.5–6.6):
$$Q^{\text{soft}}_\theta(a_t,s_t)=\mathbb E_{P(s_{t+1}|s_t,a_t)}[V^{\text{soft}}_\theta(s_{t+1})]+\theta^\top f_{s_t,a_t},\qquad V^{\text{soft}}_\theta(s_t)=\operatorname{softmax}_{a_t}Q^{\text{soft}}_\theta(a_t,s_t),$$
  with $\operatorname{softmax}_xf(x)\triangleq\log\sum_xe^{f(x)}$ (a log-sum-exp "smooth interpolation … of the maximum") and $\pi_\theta(a|s)=e^{Q^{\text{soft}}_\theta(s,a)-V^{\text{soft}}_\theta(s)}$.
  - Remark 6.9: scaling $\theta$ by $\alpha\to\infty$ makes the recurrence "equivalent to the Bellman equation".
  - SAC1/SAC2 cite Ziebart (2010) for "maximum entropy policies are robust in the face of model and estimation errors" (VERIFIED as a citation in SAC1 §1). The robustness theorem itself was **not** read this session (FROM-KNOWLEDGE that the thesis argues it).

---

## 9. Reparameterisation; pathwise vs score-function gradients

### 9.1 Kingma & Welling (2013)

Source: KW13.
- **The trick.** VERIFIED (§2.4): express $z\sim q_\phi(z|x)$ as $z=g_\phi(\epsilon,x)$ with "$\epsilon$ … an auxiliary variable with independent marginal $p(\epsilon)$". Then $\int q_\phi(z|x)f(z)dz=\int p(\epsilon)f(g_\phi(\epsilon,x))d\epsilon\simeq\frac1L\sum_lf(g_\phi(x,\epsilon^{(l)}))$, which is differentiable in $\phi$. Gaussian example: $z=\mu+\sigma\epsilon$, $\epsilon\sim\mathcal N(0,1)$.
- **Which distributions qualify.** VERIFIED (§2.4): (1) a tractable inverse CDF (Exponential, Cauchy, Logistic, …); (2) location-scale families (Laplace, Student's t, Gaussian, …); (3) compositions (Log-Normal, Gamma, Dirichlet, Beta, …).
- **Motivation.** VERIFIED (§2.2): the naive score-function estimator $\nabla_\phi\mathbb E_{q_\phi}[f(z)]=\mathbb E_{q_\phi}[f(z)\nabla_\phi\log q_\phi(z)]$ "exhibits very high variance … and is impractical for our purposes."

### 9.2 Mohamed, Rosca, Figurnov, Mnih (2020)

Source: MRFM20 (JMLR version, arXiv v2).
- **Problem.** VERIFIED (eq. 2): $\eta=\nabla_\theta\mathbb E_{p(x;\theta)}[f(x)]$.
- **Score-function estimator** (§4.2, eqs. 13a–d, 14). VERIFIED: $\eta=\mathbb E_{p(x;\theta)}[f(x)\nabla_\theta\log p(x;\theta)]$, with the unbiased baseline form $\mathbb E[(f(x)-\beta)\nabla_\theta\log p(x;\theta)]$. It needs only evaluations of $f$; $f$ can be non-differentiable or a black box.
- **Pathwise estimator** (§5.2, eqs. 29a–d). VERIFIED: with sampling path $x=g(\epsilon;\theta)$, $\eta=\mathbb E_{p(\epsilon)}[\nabla_\theta f(g(\epsilon;\theta))]$. It requires a **differentiable cost** (§5.3.2: "we will be unable to use the pathwise gradient estimator for discontinuous cost functions").
- **Statements a textbook can safely make** (all VERIFIED, §3 and §5.3.2 unless noted):
  1. "The variance of the pathwise estimator can be shown to be bounded by the squared Lipschitz constant of the cost function" (Glasserman 2013 §7.2.2; Fan et al. 2015 §10 give a **dimension-free** bound for Gaussian measures). Hence "we can expect to get low-variance gradient estimates, even in high-dimensional settings."
  2. Pathwise gradients use "only the specific path through which any individual parameter influences the cost"; "unlike the score-function estimator, the gradient does not sum over terms for which the parameter has no effect, allowing the estimator variance to be much lower."
  3. **Pathwise is not always lower variance:** "as the cost function becomes highly-variable, i.e. its Lipschitz constant increases, we enter regimes where, even with the elementary functions we considered, the variance of the pathwise estimator can be higher than that of the score-function method." It "will not always have lower variance when compared to other methods".
  4. §3 toy (Figs. 2–3; $\mathcal N(x|\mu,\sigma^2)$ with $\mu=\sigma=1$, costs $(x-k)^2$, $\exp(-kx^2)$, $\cos(kx)$). For quadratics there is a "rule-of-thumb ranking: the highest variance estimator is the score function, lower variance is obtained by the pathwise derivative", but "this lack of universal ranking is a general property of gradient estimators."
  5. Score-function variance and dimension (§4.3.3): in high dimensions the importance ratio becomes "highly skewed … leading to high variance". If the cost is a sum of $D$ terms, "the variance of the score-function estimator … will be of order $O(D^2)$".
  6. Control variates (baselines) reduce score-function variance substantially (§3 and §7). Pathwise "is restricted to differentiable cost functions" (§5.3.4).
- **What this means for SAC (my synthesis, labelled):** SAC's actor cost is $\alpha\log\pi-Q_\phi(s,a)$ with $Q_\phi$ a smooth MLP, so it is differentiable and the pathwise estimator applies. SAC1 asserts it gives "a lower variance estimator" (VERIFIED as SAC's claim). By MRFM20 that holds when $Q$ is smooth (small Lipschitz constant in $a$); it is not a theorem. A sharp, spiky critic is exactly the regime where pathwise gradients degrade. That links to TD3's "overfit to narrow peaks" motivation for target smoothing. This link is my synthesis (DERIVED/FROM-KNOWLEDGE), not a sentence in any one paper.

---

## 10. Library defaults the reader will meet in code

### 10.1 Stable-Baselines3 v2.9.0: `SAC` (VERIFIED, `sac/sac.py`, `sac/policies.py`)

| Arg | Default | Notes from source |
|---|---|---|
| `learning_rate` | `3e-4` | "the same learning rate will be used for all networks (Q-Values, Actor and Value function)"; also used for the entropy-coefficient optimizer (`lr=self.lr_schedule(1)`) |
| `buffer_size` | `1_000_000` | |
| `learning_starts` | `100` | before it, actions = `action_space.sample()` (uniform), `off_policy_algorithm.py` |
| `batch_size` | `256` | |
| `tau` | `0.005` | |
| `gamma` | `0.99` | |
| `train_freq` / `gradient_steps` | `1` / `1` | `gradient_steps=-1` → as many gradient steps as env steps in the rollout |
| `ent_coef` | `"auto"` | **initial value 1.0** (`init_value = 1.0`); `"auto_0.1"` sets init 0.1; optimizes **`log_ent_coef`** ("slightly different from the paper", softlearning issue #37) |
| `target_entropy` | `"auto"` | `-np.prod(action_space.shape)` = $-\dim\mathcal A$ |
| `target_update_interval` | `1` | Polyak every gradient step |
| `action_noise` | `None` | |
| `use_sde` | `False` | gSDE option |
| policy `net_arch` | `[256, 256]` | `n_critics=2`, `share_features_extractor=False`, ReLU |
| `LOG_STD_MIN`, `LOG_STD_MAX` | **−20, 2** | `th.clamp(log_std, …)` (hard clamp; "Original Implementation to cap the standard deviation") |
| log-prob | `SquashedDiagGaussianDistribution`, `epsilon=1e-6` | `log_prob -= sum(log(1 - actions**2 + 1e-6))` |

Train-step order (VERIFIED, `train()`):
1. Sample a batch; compute `actions_pi, log_prob` from the current actor.
2. **Entropy-coefficient loss** `-(log_ent_coef * (log_prob + target_entropy).detach()).mean()` and step its optimiser. The `ent_coef` used for this step's other losses is read *before* this step (`th.exp(log_ent_coef.detach())`).
3. Target $=r+(1-d)\gamma(\min_i Q^{\text{targ}}_i(s',a')-\alpha\log\pi(a'|s'))$ with $a'\sim\pi(\cdot|s')$.
4. Critic loss `0.5 * sum(mse(Q_i, target))`.
5. Actor loss `(ent_coef * log_prob - min_i Q_i(s, actions_pi)).mean()` (min over **all** critics).
6. Polyak every `target_update_interval`.

Docstring: "we use double q target and not value target", i.e. no V network. `ent_coef` is described as "Equivalent to inverse of reward scale in the original SAC paper". Timeouts: `ReplayBuffer(handle_timeout_termination=True)` by default; `dones` are masked by `1 - timeouts` (`TimeLimit.truncated`), so time-limit ends still bootstrap.

### 10.2 Stable-Baselines3 v2.9.0: `TD3` (VERIFIED, `td3/td3.py`, `td3/policies.py`)

| Arg | Default |
|---|---|
| `learning_rate` | **`1e-3`** |
| `buffer_size` | `1_000_000` |
| `learning_starts` | `100` |
| `batch_size` | `256` |
| `tau` / `gamma` | `0.005` / `0.99` |
| `train_freq` / `gradient_steps` | `1` / `1` |
| `action_noise` | **`None`**: no exploration noise unless the user passes e.g. `NormalActionNoise` |
| `policy_delay` | `2` |
| `target_policy_noise` | `0.2` |
| `target_noise_clip` | `0.5` |
| `net_arch` | **`[400, 300]`** ("Default network architecture, from the original paper"); `[256, 256]` with `NatureCNN` |

Train step (VERIFIED): `noise ~ N(0, 0.2).clamp(±0.5)`; `next_actions = (actor_target(s') + noise).clamp(-1, 1)`; target $=r+(1-d)\gamma\min_iQ^{\text{targ}}_i$; critic loss `sum(mse)`. Every `policy_delay` updates: actor loss `-critic.q1_forward(s, actor(s)).mean()` (**first critic only**), then Polyak on critic **and** actor targets.

### 10.3 CleanRL `sac_continuous_action.py` (VERIFIED, commit `004f8a0`)

| Arg | Default |
|---|---|
| `env_id` | `"Hopper-v4"` |
| `total_timesteps` | `1000000` |
| `buffer_size` | `1e6` |
| `gamma` / `tau` | `0.99` / `0.005` |
| `batch_size` | `256` |
| **`learning_starts`** | **`5e3`** (uniform random actions before) |
| `policy_lr` / **`q_lr`** | `3e-4` / **`1e-3`** |
| **`policy_frequency`** | **`2`** |
| `target_network_frequency` | `1` (comment: "Denis Yarats' implementation delays this by 2.") |
| `alpha` | `0.2` (used only if `autotune=False`) |
| `autotune` | `True` |

- **log-std squashing (not clamping).** `LOG_STD_MAX = 2`, `LOG_STD_MIN = -5`; `log_std = tanh(log_std)`, then `log_std = LOG_STD_MIN + 0.5*(LOG_STD_MAX - LOG_STD_MIN)*(log_std + 1)` (comment: "From SpinUp / Denis Yarats"). This maps the raw output smoothly into $[-5,2]$.
- **Action scaling.** `action = tanh(x_t) * action_scale + action_bias`. The log-prob correction **includes the scale**: `log_prob -= log(action_scale * (1 - y_t**2) + 1e-6)`, summed over dimensions. The deterministic action is `tanh(mean)*scale + bias`.
- **Autotune.** `target_entropy = -prod(action_shape)`. `log_alpha = zeros(1)` gives **initial $\alpha=1.0$**. The alpha optimizer uses **`lr=q_lr` (1e-3)**. Loss: `(-log_alpha.exp() * (log_pi + target_entropy)).mean()`, with `log_pi` recomputed under `no_grad`.
- **Delayed actor with compensation.** When `global_step % policy_frequency == 0`, run `policy_frequency` actor (and alpha) updates in a loop: "compensate for the delay by doing 'actor_update_interval' instead of 1". Same actor-update count on average, bunched.
- **Losses.** Critic `mse(qf1) + mse(qf2)` against $r+(1-d)\gamma(\min(Q'_1,Q'_2)-\alpha\log\pi)$; actor `(alpha*log_pi - min(qf1_pi, qf2_pi)).mean()`.
- **Timeouts.** The buffer is built with `handle_timeout_termination=False`, but **only `terminations` are stored as dones**; truncated episodes store `final_observation` as next obs. So time-limit ends bootstrap correctly.
- Networks 256–256 ReLU for both Q and actor; one Adam over both Q-nets.

CleanRL `td3_continuous_action.py` (VERIFIED, same commit): `learning_rate 3e-4` (actor and critic), `buffer 1e6`, `gamma 0.99`, `tau 0.005`, `batch 256`, `policy_noise 0.2`, `exploration_noise 0.1` (× `action_scale`), **`learning_starts 25e3`**, `policy_frequency 2`, `noise_clip 0.5` (smoothing noise × `action_scale`), 256–256 nets, tanh actor.

### 10.4 Other reference implementations (short)

- **softlearning (author SAC v2).** VERIFIED (SOFTL `sac.py`): `policy_lr=Q_lr=alpha_lr=3e-4`, `target_entropy='auto'` → `heuristic_target_entropy = -prod(action_space.shape)`, `tau=5e-3`, `target_update_interval=1`, `discount=0.99`, `reward_scale=1.0`. `log_alpha = tf.Variable(0.0)`, so **initial α = 1**. Alpha loss `-alpha * stop_gradient(log_pis + target_entropy)`, differentiated w.r.t. `log_alpha`.
- **Spinning Up SAC.** VERIFIED (SPINUP `core.py`): `LOG_STD_MIN=-20`, `LOG_STD_MAX=2` (clamp). The numerically stable tanh correction is `logp_pi -= (2*(log(2) - pi_action - softplus(-2*pi_action))).sum(axis=1)`. PyTorch's `TanhTransform.log_abs_det_jacobian` uses the same formula `2*(log 2 - x - softplus(-2x))` (VERIFIED by source inspection, torch 2.11.0 in the hil-serl venv). DERIVED: identity $\log(1-\tanh^2u)=2(\log2-u-\text{softplus}(-2u))$ checked numerically (max abs diff 2.7e-10 on $u\in[-8,8]$).
- **LeRobot SAC (the code behind Lucas's HIL-SERL runs).** VERIFIED (LEROBOT `configuration_sac.py`, `sac_algorithm.py`, `configuration_gaussian_actor.py`, `modeling_gaussian_actor.py`):
  - `actor_lr = critic_lr = temperature_lr = 3e-4`; `discount 0.99`; `critic_target_update_weight 0.005` (= τ); `use_backup_entropy True` (entropy term in the target); `num_critics 2`; `num_subsample_critics None`; `utd_ratio 1`; `policy_update_freq 1`; `grad_clip_norm 40.0`.
  - `temperature_init 1.0` (`log_alpha = log(temperature_init)`).
  - **`target_entropy` default = $-|\mathcal A|/2$**, not $-|\mathcal A|$ (comment: "defaults to `-|A|/2` where `|A|` is the total action dimension (continuous + 1 if there is a discrete action head)").
  - Temperature loss `(-log_alpha.exp() * (log_probs + target_entropy)).mean()`.
  - Actor: tanh-squashed diagonal Gaussian (`TanhMultivariateNormalDiag`, built on torch `TanhTransform`); **std = exp(raw) clamped to [`std_min`=1e-5, `std_max`=10.0]** (clamped in std space, not log-std); final-layer init uniform ±0.05; actor/critic MLPs `[256, 256]`. RLPD-specific options belong to the Ch. 6 RLPD digest.

---

## 11. QT-Opt: "sample many actions" instead of an actor (Kalashnikov et al. 2018)

Source: QTOPT (§4–6, Appendices A, C, F).

- **Why no actor.** VERIFIED (§4.2): prior work either amortises the max with "a second network" (NFQCA, DDPG), which is "notoriously unstable", or makes Q convex in $a$ (NAF, ICNN). "Action-convex value functions are a poor fit for complex manipulation tasks such as grasping, where the Q-function is far from convex in the input. For example, the Q-value may be high for actions that reach toward objects, but low for the gaps between objects."
- **Bellman error.** VERIFIED (eq. 1): $\mathcal E(\theta)=\mathbb E_{(s,a,s')}[D(Q_\theta(s,a),Q_T(s,a,s'))]$ with $Q_T=r(s,a)+\gamma V(s')$. $D$ is the **cross-entropy**, "since total returns are bounded in [0, 1]", which they found more stable than squared error (App. C).
- **Target.** VERIFIED (§4.1):
$$V(s')=\min_{i=1,2}Q_{\bar\theta_i}\big(s',\arg\max_{a'}Q_{\bar\theta_1}(s',a')\big).$$
  $\bar\theta_1$ is a Polyak average of $\theta$ with "averaging constant of 0.9999" (i.e. $\tau=10^{-4}$); $\bar\theta_2$ is $\bar\theta_1$ "lagged by about 6000 gradient steps". The paper calls this "a combination of Polyak averaging and clipped double Q-learning". Policy: $\pi(s)=\arg\max_aQ_{\bar\theta_1}(s,a)$.
- **CEM maximisation.** VERIFIED (§4.2): the cross-entropy method "samples a batch of $N$ values at each iteration, fits a Gaussian distribution to the best $M<N$ of these samples, and then samples the next batch of $N$ from that Gaussian. In our implementation, we use **$N=64$ and $M=6$**, and perform **two iterations** of CEM. This is used both to compute targets at training time, and to choose actions in the real world." CEM is "moderately robust to local optima for low-dimensional problems".
- **Action space.** VERIFIED (App. D): Cartesian gripper translation $t\in\mathbb R^3$, vertical rotation as sin–cos $r\in\mathbb R^2$, a one-hot open/close command $\{0,1\}^2$, and a learned termination action $e$.
- **Scale.** VERIFIED (§4.3, §5):
  - Data: **580k** real grasp attempts over ~4 months, **~800 robot hours**, on **7 KUKA LBR IIWA** arms with 4–10 training objects per robot (objects swapped every 4 hours in business hours).
  - Infrastructure: **1000 "Bellman updater" jobs** run CEM to label targets; **10 training workers**; "up to 15M" gradient steps; Q-network of **1.2M parameters**; over-the-shoulder monocular RGB only.
  - Reward: binary, 1 if an object is lifted above a height at episode end.
  - App. F: "damped discount factor of $\gamma=.9$" alongside clipped double Q "to decrease overestimation bias".
- **Results, Table 1.** VERIFIED. Test objects unseen in training. Test protocol: 7 robots × 102 attempts with replacement. Bin emptying: 28 objects, 30 attempts, ×5.

| Method / data | Test | Bin empty first 10 / 20 / 30 |
|---|---|---|
| QT-Opt, 580k off-policy + **28k on-policy** joint finetuning | **96%** | 88% / 88% / 76% |
| Levine et al. 2016, 900k grasps | 78% | 76% / 72% / 72% |
| QT-Opt, 580k off-policy only | **87%** | — |
| Levine et al. 2016, 400k grasps from QT-Opt dataset | 67% | — |

  Caption: on-policy finetuning gives "a failure rate more than four times lower than prior work".
- **Clipped double Q matters on the real robot.** VERIFIED (App. A, Table 5, off-policy, scripted termination): Double Q-learning **63%** vs Clipped Double Q-learning **81%**. "Crucial for good performance in real experiments". In sim the gain was "small" (App. C Fig. 9), and they suggest "the primary gains of Clipped Double DQN come when it is used with off-policy data."
- **Data efficiency.** VERIFIED (App. A, Table 6): 580k grasps → 87%; 320k grasps (first 440 robot hours) → 78%.
- **Emergent behaviours.** VERIFIED (§6.2): regrasping, probing, singulating objects, knocking over a ketchup bottle to grasp it, reacting to perturbations.

---

## 12. Side-by-side: what each algorithm puts in the target and the actor update

DERIVED (assembled from §§1–7, 10–11, each cell VERIFIED there):

| | DQN | DDPG | TD3 | SAC1 (ICML) | SAC2 | QT-Opt |
|---|---|---|---|---|---|---|
| action space | discrete | continuous | continuous | continuous | continuous | continuous, low-dim |
| how $\max_a Q$ is found | exact max | actor $\mu$ (gradient ascent on Q) | actor $\pi_\phi$ on $Q_{\theta_1}$ | stochastic actor, KL to $\exp Q$ | same, with $\alpha$ | CEM, N=64, M=6, 2 iters |
| target action $a'$ | $\arg\max$ of target net | $\mu'(s')$ (target actor) | $\mu'(s')+\text{clip}(\mathcal N(0,0.2),\pm0.5)$ | via $V_{\bar\psi}(s')$ | $a'\sim\pi_\phi(\cdot\mid s')$, no target actor | CEM on $Q_{\bar\theta_1}$ |
| critics in target | 1 | 1 | min of 2 | (V target; min used in V's regression) | min of 2 | min of 2 (Polyak + lagged) |
| entropy term | — | — | — | inside V ($-\log\pi$; α folded into reward scale) | $-\alpha\log\pi(a'\mid s')$ | — |
| actor uses | — | $Q$ | $Q_{\theta_1}$ only, every $d=2$ | min of 2 Qs | min of 2 Qs | — |
| target update | hard copy every 10k updates | Polyak τ=0.001 | Polyak τ=0.005, every d | Polyak τ=0.005 (on V) | Polyak τ=0.005 | Polyak 0.9999 + 6k-step lag |
| exploration | ε-greedy 1→0.1 | OU(0.15, 0.2) | $\mathcal N(0,0.1)$ | policy's own noise | policy's own noise; α auto | (App. B; not read in detail) |
| batch / lr | 32 / 2.5e-4 RMSProp | 64 / 1e-4 actor, 1e-3 critic | 100 / 1e-3 | 256 / 3e-4 | 256 / 3e-4 | — |

---

## 13. Measurement recipes in the sources (for Lab 4 forensics)

- **Overestimation measurement (TD3 §4.1, Fig. 1).** VERIFIED: estimated value = mean of $Q(s,\pi(s))$ over 10,000 states; true value = mean discounted Monte-Carlo return over 1,000 episodes run with the current policy *from states sampled from the replay buffer*. Plot both against training steps.
- **Overestimation measurement (DDQN Fig. 3).** VERIFIED: $\frac1T\sum_t\max_aQ(S_t,a;\theta)$ over evaluation phases ($T=125{,}000$ steps), compared with the average actual discounted return from each visited state under the final policy (a horizontal line). "These straight lines would match the learning curves at the right side of the plots if there is no bias."
- **Value-vs-return density plot (DDPG Fig. 3).** VERIFIED: a scatter/density of estimated Q against observed returns on test episodes (5 replicas), with a unity line.
- **Single-state value trace (TD3 Fig. 3).** VERIFIED: track one random state's $Q$ across training for several $\tau$, with a fixed vs a learning policy. This isolates the target network's role.
- **SAC sensitivity sweeps (SAC1 Fig. 3).** VERIFIED: deterministic (mean) vs stochastic evaluation; reward scale ∈ {1, 3, 10, 30, 100}; $\tau$ ∈ {1e-4, 1e-3, 1e-2, 1e-1}. The Ant-v1 curves are the reference shape.
- **Seed-variability check (SAC1 Fig. 2).** VERIFIED: plot individual seeds, not only the mean, to expose instability (deterministic variant vs SAC).
- **Library log keys** (VERIFIED in source): SB3 SAC logs `train/ent_coef`, `train/ent_coef_loss`, `train/actor_loss`, `train/critic_loss`. CleanRL logs `losses/qf1_values`, `losses/qf2_values`, `losses/qf1_loss`, `losses/qf2_loss`, `losses/actor_loss`, `losses/alpha`, `losses/alpha_loss`.

---

## 14. Toy numbers computed here (DERIVED: never attribute to a paper)

Computed with numpy 1-D quadrature and Monte Carlo (4×10⁶ samples):
- **Expected max of $m$ iid $\mathcal N(0,1)$** (pure "max of noise" bias when all true values are equal): $m=2$: **0.5642** ($=1/\sqrt\pi$); $m=4$: **1.0294**; $m=10$: **1.5388**; $m=100$: **2.5078**; $m=1000$: **3.2417**.
- **Uniform errors on $[-1,1]$:** $(m-1)/(m+1)$ = 0.333 ($m=2$), 0.600 (4), 0.818 (10), 0.980 (100), 0.998 (1000). This is the DDQN appendix theorem evaluated.
- **Min of two iid $\mathcal N(0,1)$:** $E[\min]=-1/\sqrt\pi=-0.5642$ (MC −0.5635). So the min of two *unbiased, independent* noisy critics is biased **down** by $0.564\,\sigma$.
- **Single vs double vs clipped-double estimator,** $m=10$ actions, all true values 0, independent $\mathcal N(0,1)$ errors, 10⁶ trials: single $\max_aQ^A$: **+1.538**; double $Q^B(\arg\max Q^A)$: **+0.0004** (≈0, unbiased in this iid case); clipped $\min(Q^A(a^*),Q^B(a^*))$: **−0.047**.
- **Polyak time scales:** half-life $\ln 0.5/\ln(1-\tau)$ = **693** updates (τ=0.001), **138** (τ=0.005), **69** (τ=0.01); $1/\tau$ = 1000 / 200 / 100.
- **tanh-correction size per dimension:** $-\log(1-\tanh^2u)$ = 0 at $u=0$; **0.868** at $u=1$ ($a=0.762$); **2.650** at $u=2$ ($a=0.964$); **4.619** at $u=3$ ($a=0.995$). Saturated actions *raise* $\log\pi(a)$ relative to the Gaussian's $\log\mu(u)$, so the squashed policy's entropy is lower than the Gaussian's.
- **Gaussian entropy per dimension** $\tfrac12\log(2\pi e\sigma^2)$: $\sigma=1$: 1.419; $\sigma=0.242$: ≈0; $\sigma=0.1$: −0.884. An *unsquashed* Gaussian meets a target of −1 nat per dimension at $\sigma\approx0.089$. For the tanh-squashed policy the entropy is lower still (previous bullet), so no closed form. Do not present "target entropy −dim(A) ⇔ σ = 0.089" as exact for SAC.
- **Pathwise vs score-function variance**, gradient w.r.t. $\mu$ of $\mathbb E_{\mathcal N(\mu,1)}[f]$ at $\mu=1$ (MRFM20's setting):

| cost | pathwise var | score-fn var | score-fn + mean baseline |
|---|---|---|---|
| $(x-k)^2$, $k=-3$ | 4.00 | 495.4 | 138.2 |
| $(x-k)^2$, $k=0$ | 4.00 | 30.1 | 18.1 |
| $(x-k)^2$, $k=3$ | 4.00 | 87.1 | 42.1 |
| $\cos(kx)$, $k=0.5$ | 0.039 | 0.455 | |
| $\cos(kx)$, $k=1.58$ | **1.051** | **0.325** | |
| $\cos(kx)$, $k=5$ | **12.5** | **0.499** | |

  Both estimators agree on the mean gradient in every row (checked). For the wiggly cosine, pathwise is *worse*, which matches MRFM20 §5.3.2 qualitatively.

---

## 15. Hooks for the second half of Ch. 6 (SAC and generative policies): brief

The RLPD/HIL-SERL material belongs to the separate RLPD digest. Only SAC-side facts that the "why SAC cannot train a flow-matching VLA" argument needs are listed here.
- VERIFIED (SAC2 §4.2, eqs. 7–10): the SAC actor update needs (i) a **reparameterised sample** $a=f_\phi(\epsilon;s)$ and (ii) a **tractable $\log\pi_\phi(a|s)$** at that sample, for the $\alpha\log\pi$ term and for $J(\alpha)$ in eq. 18. SAC2 §5 notes the constrained formulation "makes it possible to learn the entropy with more expressive policies … such as policies based on normalizing flows … for which no closed form expression for the entropy exists". Normalizing flows have exact log-densities by construction.
- VERIFIED (SAC1-v1 §4.2): when the policy has discrete latents (a mixture), "the reparametrization trick cannot be used", and v1 fell back to a likelihood-ratio gradient. Historical precedent for "the policy class dictates the gradient estimator".
- FROM-KNOWLEDGE (not checked against a flow-matching paper this session): a flow-matching or diffusion policy produces $a$ by integrating an ODE/SDE over many steps. Sampling is reparameterisable (backprop through the integrator), but $\log\pi(a|s)$ needs the instantaneous change-of-variables formula (a trace-of-Jacobian integral along the trajectory) or is unavailable for SDE samplers. Hence the entropy term and $J(\alpha)$ are expensive or intractable. Verify against the Ch. 9 flow-matching digest before printing.

---

## 16. Statements a chapter must NOT make

1. **"SAC needs a separate V network."** False since SAC2: "we introduced an additional function approximator for the value function, but later found it to be unnecessary" (footnote 1). Even SAC1 says it is "no need in principle" and only "can stabilize training". SB3, CleanRL, softlearning and LeRobot have no V net.
2. **"SAC was always a Gaussian policy with twin-Q min."** The first arXiv draft (v1, Jan 2018) used a **4-component Gaussian mixture**, a **likelihood-ratio** gradient, **no** twin-Q, τ = 0.01 and 128-unit layers. The ICML version (arXiv v2) switched to Gaussian + reparameterisation + min of two Qs, credited to TD3. The TD3 paper's "SAC" column is the old GMM version with 1 gradient step/env step (TD3 App. E).
3. **"SAC = TD3 + an entropy bonus."** Verified differences:
   - SAC's target action is sampled from the **current** stochastic policy (no target actor, no clipped smoothing noise);
   - SAC's **actor uses the min of both Qs**, TD3's actor uses **$Q_{\theta_1}$ only**;
   - SAC (paper and SB3) updates the actor **every** step, while TD3 delays by $d=2$ (CleanRL's SAC delays with compensation; that is an implementation choice, not the paper);
   - SAC explores with its own policy noise, TD3 adds $\mathcal N(0,0.1)$;
   - SAC carries $-\alpha\log\pi$ in the target;
   - SAC's actor gradient is pathwise *through a sample*.
   
   Say they share twin critics, Polyak targets, replay and a pathwise actor gradient.
4. **"The min of two critics removes overestimation / is unbiased / is a lower bound on the true Q."** TD3 claims only that the target "cannot introduce any additional overestimation over using the standard Q-learning target" and that it "may induce an underestimation bias". The two critics share a replay buffer and targets, so they are correlated; if both are too high, the min is still too high. The convergence proof is tabular only (TD3 App. A). DERIVED: with independent unbiased errors the min is biased **down** by $0.564\sigma$ for two critics.
5. **"Double Q-learning is unbiased."** DQ10 Lemma 1: the double estimator can **underestimate** ($E\{\mu^B_{a^*}\}\le\max_iE\{X_i\}$). It is unbiased only in special cases (e.g. iid variables). DDQN Thm. 1 says only that the *lower bound* on Double-Q's absolute error is zero.
6. **"Double DQN is Double Q-learning with neural nets."** DDQN evaluates with the **target network**, which is "not fully decoupled" from the online net, as "the minimal possible change to DQN". TD3 found the actor-critic analogue ineffective because current and target nets "were too similar" (TD3 §4.2).
7. **"Overestimation comes from environment noise"** (or "only from function approximation"). TS93 modelled function-approximation noise; DQ10 emphasised stochastic environments; DDQN shows "estimation errors of any kind can induce an upward bias", even in a fully deterministic fit (Fig. 2).
8. **"Overestimation always hurts."** DDQN: uniform overestimation preserves action rankings, and "DQN achieves optimal behavior in Pong despite slightly overestimating". The harm comes from *non-uniform* overestimation plus bootstrapping.
9. **"DQN uses Polyak averaging"** or **"DDPG invented target networks."** DQN copies hard every $C=10{,}000$ **parameter updates**. DDPG introduced *soft* targets for both actor and critic ($\tau=0.001$). Do not state the DQN period in frames (DDQN's "frames" wording conflicts with Nature's "parameter updates").
10. **"DDPG uses Gaussian exploration noise."** Original DDPG used **Ornstein–Uhlenbeck** ($\theta=0.15$, $\sigma=0.2$). TD3 switched to $\mathcal N(0,0.1)$ after finding OU "offered no performance benefits".
11. **"TD3's exploration noise and target-smoothing noise are the same thing."** Exploration: $\mathcal N(0,0.1)$ at acting time. Smoothing: $\mathcal N(0,0.2)$ clipped to ±0.5 on the *target* actor at learning time, "chosen independently of the exploration policy".
12. **"TD3 delays critic updates."** It delays the **actor and the target networks** ($d=2$); "the critics are only trained once per time step".
13. **"The off-policy DPG is the exact gradient."** DPG eq. 15 is an approximation that "dropped a term that depends on $\nabla_\theta Q^{\mu_\theta}(s,a)$". What is exact is that no importance sampling is needed in the actor (no action integral), and none in a Q-learning critic.
14. **"Reparameterisation always has lower variance than the score function."** MRFM20 §5.3.2: pathwise variance is bounded by the cost's squared Lipschitz constant and "will not always have lower variance". DERIVED counterexample: $\cos(5x)$ gives pathwise variance 12.5 vs score-function 0.50. Safe wording: "for smooth critics, typically much lower, and dimension-free for Gaussians". SAC's "lower variance" is SAC's claim, not a theorem.
15. **"The target entropy −dim(A) is derived / optimal."** It is a heuristic default (SAC2 App. D table entry; softlearning calls it `heuristic_target_entropy`). LeRobot defaults to **−|A|/2**. It is a hyperparameter.
16. **"Automatic temperature makes SAC hyperparameter-free."** SAC2 says it "largely eliminates the need for per-task hyperparameter tuning" of the temperature; the target entropy remains. The convergence argument for the α update assumes convexity, which "do[es] not apply … to neural networks".
17. **"`ent_coef='auto'` / autotune starts at α = 0.1 (or 0.2)."** SB3 starts at **1.0** (unless `"auto_0.1"`); CleanRL `log_alpha=0` → **1.0**; softlearning `log_alpha=0.0` → **1.0**; LeRobot `temperature_init=1.0`. CleanRL's `alpha=0.2` is used only when `autotune=False`.
18. **"The tanh correction is just $\log(1-a^2)$."** It is $-\sum_i\log(1-\tanh^2(u_i))$, summed over action dimensions (SAC1 App. C eq. 21). Implementations add `1e-6` inside the log (SB3, CleanRL) or use the softplus form (Spinning Up, PyTorch `TanhTransform`). If actions are rescaled, the scale enters the Jacobian (CleanRL subtracts `log(action_scale*(1-y²)+1e-6)`).
19. **"Max-entropy RL just adds an entropy bonus at the current step."** SQL: max-ent RL optimises for reaching states with high *future* entropy, unlike greedy Boltzmann/PGQ. In SAC the entropy appears **inside the soft value** (the target), not only in the actor loss.
20. **"Soft Q-learning is the same as SAC."** SQL learns the *optimal* soft Q with an amortised SVGD sampler; SAC1 calls SQL "not a true actor-critic algorithm".
21. **"The original SAC paper showed real-robot results."** The ICML paper (1801.01290) is simulation only. Minitaur and D'Claw are in 1812.05905.
22. **"Minitaur learned from images,"** or **"the valve task took 2 hours."** Minitaur used proprioception + IMU, with motion capture for the reward: 160k steps ≈ 400 episodes ≈ 2 h. The valve took **20 h from 32×32 images** (300k steps) and **3 h from the valve angle** (vs 7.4 h PPO). The paper gives no success rate or episode count for the valve.
23. **"QT-Opt reached 96% purely offline."** Offline-only gave **87%**; 96% needed **28k additional on-policy grasps** of joint finetuning. QT-Opt's CEM ($N=64$, $M=6$, 2 iterations) is described as robust "for low-dimensional problems". Do not imply it scales to high-dimensional (e.g. 7-DoF × chunk) action spaces.
24. **"Q-learning cannot work with continuous actions."** It can if the max is approximated: an actor (DDPG/TD3/SAC), sampling and optimisation (QT-Opt CEM), or a Q convex in $a$ (NAF/ICNN, which QT-Opt says fit grasping poorly).
25. **"DDPG's critic was always found to overestimate."** DDPG's own Fig. 3 reports accurate estimates on simple tasks and worse ones on harder tasks. TD3 measured overestimation on Hopper and Walker. Present both.
26. **"SAC beats TD3"** or **"TD3 beats SAC"** as a general fact. Each paper's comparison used the other's code under its own protocol (TD3 against the old GMM SAC with 1 gradient step; SAC2 against TD3 on v2 envs). Report them as each paper's results.
27. **"Reward scale doesn't matter for SAC."** For fixed-α SAC it is "the only hyperparameter that requires tuning" (SAC1); SAC2 adds automatic α precisely because "a sub-optimal temperature can drastically degrade performance".
28. Avoid quoting **DDQN Fig. 1 bar heights** as "expected max of m Gaussians"; the bars do not match that quantity (§2.3). Use the DERIVED table in §14 with that label.

---

## 17. Could not verify / open items

- **DDQN Fig. 1 exact setup:** the bar heights (≈0 at 2 actions, ≈1.5 at 1024) do not match $E[\max]$ of $m$ iid standard normals. I could not reconstruct the exact quantity plotted; the figure is used only qualitatively.
- **TD3 Fig. 1 magnitudes** were read off a rendered plot (±10); the paper gives no numeric table for them.
- **SAC2 valve:** no success rate or episode count in the paper (only median distance to target and wall-clock).
- **Ziebart 2010 robustness claim** ("max-ent policies are robust to model and estimation errors"): only the citation in SAC1 and the soft recurrence (Thm. 6.8) were read; the specific robustness result in the thesis was not located.
- **Flow-matching log-likelihood** cost (§15, third bullet) is FROM-KNOWLEDGE; confirm against the Ch. 9 flow-matching digest.
- **QT-Opt exploration policy details** (App. B) and network architecture (App. E) were not read in detail.
- **SAC's "Learning to Walk via Deep RL"** (Haarnoja et al., arXiv 1812.11103, the dedicated Minitaur paper) was **not** read; all Minitaur numbers above come from SAC2 §7.2 only.
