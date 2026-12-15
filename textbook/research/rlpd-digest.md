# Research Digest: RLPD and its lineage (new Chapter 6, second half; Lab 5)

Compiled 2026-10-01 for the new Chapter 6 ("Soft actor-critic and RLPD", RLPD half) and Lab 5 (RLPD seeded with the Lab 2 offline dataset).

**Labels.**
- **VERIFIED**: read in the full paper text. A URL and section/table/equation/figure is given.
- **VERIFIED-CODE**: read in the official repository at a pinned commit. A file and line are given.
- **VERIFIED-LOCAL**: read in Lucas's own vendored stack (`/mnt/Storage/projects/hil-serl/vendor/lerobot`, commit 4cec234f, 2026-08-30) or in his configs.
- **DERIVED**: computed or reasoned here, with the computation shown.
- **FROM-KNOWLEDGE**: not re-checked in a primary source during this pass.

**Sources actually read** (all papers in full via arxiv.org/html; all repos cloned):

| Work | arXiv (version read) | Code read (commit) |
|---|---|---|
| RLPD, Ball, Smith, Kostrikov, Levine (ICML 2023) | 2302.02948 v4 | github.com/ikostrikov/rlpd @ c90fd4b (2023-02-12) |
| REDQ, Chen, Wang, Zhou, Ross (ICLR 2021) | 2101.05982 v2 | github.com/watchernyu/REDQ @ 7b5d1bf, `redq/algos/redq_sac.py` |
| DroQ, Hiraoka et al. (ICLR 2022) | 2110.02034 v2 | paper only (Appendix H, I) |
| A Walk in the Park, Smith, Kostrikov, Levine (2022) | 2208.07860 v1 | github.com/ikostrikov/walk_in_the_park @ 40321ec |
| Primacy bias, Nikishin et al. (ICML 2022) | 2205.07802 v1 | paper only |
| SERL, Luo et al. (ICRA 2024) | 2401.16013 v4 | github.com/rail-berkeley/serl @ 1fa2af7 |
| HIL-SERL, Luo, Xu, Wu, Levine (2024) | 2410.21845 v3 | github.com/rail-berkeley/hil-serl @ c32939b |
| Cal-QL, Nakamoto et al. (NeurIPS 2023) | 2303.05479 v4 | paper only |
| IQL, Kostrikov, Nair, Levine (ICLR 2022) | 2110.06169 v1 | paper only |

Short code links below use `RLPD:` = `https://github.com/ikostrikov/rlpd/blob/c90fd4baf28c9c9ef40a81460a2e395092844f88/`, `SERL:` = `https://github.com/rail-berkeley/serl/blob/1fa2af7496be042e43d36120a7c8d1b71f1bfb59/`, `HIL:` = `https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/`, `WITP:` = `https://github.com/ikostrikov/walk_in_the_park/blob/40321ecb3561f7be98d73a2c12337a878b0c18e1/`.

---

## 1. RLPD: "Efficient Online Reinforcement Learning with Offline Data"

### 1.1 What it is

- **VERIFIED** (https://arxiv.org/html/2302.02948, Abstract and §1). The paper asks whether existing off-policy methods can use offline data "when learning online, without offline RL pre-training or explicit imitation terms that privilege the prior offline data". Its answer is yes, but only with "a set of minimal but important changes". The paper names three general design choices: (1) symmetric sampling, (2) LayerNorm in the critic, (3) sample-efficient learning (high UTD regularized by a large critic ensemble). It adds a workflow for three environment-specific choices. The name RLPD means "Reinforcement Learning with Prior Data".
- **VERIFIED** (§4, ¶2). "We base our algorithm design on SAC".
- **VERIFIED** (§2, "Offline RL pre-training"). "We do not perform any offline pre-training but run online RL from scratch with offline data included in a replay buffer." In the code, `train_finetuning.py` has a `--pretrain_steps` flag with default 0, and the README commands never set it (VERIFIED-CODE `RLPD:train_finetuning.py#L46`).
- **VERIFIED** (§2, "Constraining to prior data"). RLPD adds no behavior-cloning term and does not reset to demonstration states. The paper calls it "agnostic to the quality of the data".

### 1.2 Algorithm 1, transcribed (VERIFIED, §4.5, Algorithm 1)

1. Select LayerNorm, a large ensemble size $E$, gradient steps $G$, and an architecture.
2. Initialize critics $\theta_i$ and targets $\theta_i' = \theta_i$ for $i = 1..E$, plus the actor $\phi$. Select $\gamma$, $\alpha$, and the critic EMA weight $\rho$.
3. Choose the number of critic targets to subset, $Z \in \{1, 2\}$.
4–5. Start with an empty online buffer $\mathcal{R}$, and an offline buffer $\mathcal{D}$ filled with the offline data.
9–10. Act with $a_t \sim \pi_\phi(\cdot|s_t)$ and store the transition in $\mathcal{R}$.
11. Then, $G$ times:
   - 12–14. Draw a batch of $N/2$ from $\mathcal{R}$ and $N/2$ from $\mathcal{D}$, then combine them into a batch of size $N$.
   - 15. Sample a set $\mathcal{Z}$ of $Z$ indices from $\{1..E\}$.
   - 16. Compute $y = r + \gamma \min_{i\in\mathcal{Z}} Q_{\theta_i'}(s', \tilde a')$ with $\tilde a' \sim \pi_\phi(\cdot|s')$.
   - 17. "Add entropy term $y = y + \gamma\alpha\log\pi_\phi(\tilde a'|s')$" (sign issue, see §1.10).
   - 18–20. Update **every** $\theta_i$ on $L = \frac1N\sum (y - Q_{\theta_i}(s,a))^2$, all toward the same $y$.
   - 21. Update the targets with $\theta_i' \leftarrow \rho\theta_i' + (1-\rho)\theta_i$ (convention issue, see §1.10).
23. Once per environment step, outside the $G$ loop, update the actor by maximizing

$$\frac{1}{E}\sum_{i=1}^{E} Q_{\theta_i}(s,\tilde a) - \alpha\log\pi_\phi(\tilde a|s),\qquad \tilde a\sim\pi_\phi(\cdot|s).$$

So **the actor uses the mean over all $E$ critics, not the min.** VERIFIED in Algorithm 1, line 23. VERIFIED-CODE: `q = qs.mean(axis=0)` at `RLPD:rlpd/agents/sac/sac_learner.py#L169`.

The correct target that the code implements is (VERIFIED-CODE, `sac_learner.py#L219-L230`):

$$y = r + \gamma\, m\Big(\min_{i\in\mathcal{Z}} Q_{\theta_i'}(s',\tilde a') \;-\; \alpha\log\pi_\phi(\tilde a'|s')\cdot \mathbb{1}[\text{backup\_entropy}]\Big),\quad m = 1-\text{terminal}$$

### 1.3 Symmetric sampling

- **VERIFIED** (§4.1). "For each batch we sample 50% of the data from our replay buffer, and the remaining 50% from the offline data buffer, resembling the scheme used by Ross & Bagnell (2012)." The paper says this adds no computational overhead and needs no tuning.
- **VERIFIED** (§4.1, Fig. 1). Symmetric sampling alone, bolted onto plain SAC, "does not yield strong performance". The other design choices are needed.
- **VERIFIED-CODE** (`RLPD:train_finetuning.py#L36,#L66-L80,#L183-L190`). `offline_ratio` defaults to 0.5. Each environment step draws `batch_size*utd_ratio*0.5` transitions from each buffer. These are interleaved (`tmp[0::2] = offline`, `tmp[1::2] = online`), and the result is cut into `utd_ratio` consecutive minibatches. Every minibatch is therefore exactly 128 offline + 128 online. The offline data is **never copied into** the online buffer.
- **VERIFIED** (§5.1 "Buffer initialization", Figs. 10–11). The paper compares against initializing the online buffer with the offline data, which is the SACfD baseline, in two settings:
  - Adroit with expert demos only. Symmetric sampling "clearly improves exploration by ensuring increasing reward density within mini-batches" (Pen). It also "improv[es] stability and decreases variance" (Door). The caption of Fig. 10 says it "does not work by simply increasing the reward density in a batch".
  - Large sub-optimal data (locomotion-medium). Buffer initialization "struggles asymptotically, likely due to a lack of on-policy data sampling". Symmetric sampling matches asymptotic performance with lower variance.
- **VERIFIED** (§5.1 "Sampling proportion sensitivity", Fig. 12). "RLPD is not very sensitive to sampling proportion." 25% offline "can marginally help asymptotic performance" on walker2d-medium, but costs variance and sample efficiency on sparse tasks. "We also affirm with our 100% offline results that RLPD is not an offline method."

### 1.4 LayerNorm: placement and the paper's argument

- **Placement (VERIFIED-CODE)**, `RLPD:rlpd/networks/mlp.py#L21-L34` and `sac_learner.py#L101-L108`. The critic MLP hidden layer is `Dense → [Dropout if set] → LayerNorm → ReLU`, applied to **every** hidden layer, including the last one (`activate_final=True`). After that comes a final `Dense(1)` with no norm (`networks/state_action_value.py`). The critic input is `concat(obs, action)`. **The actor MLP has no LayerNorm** (`sac_learner.py#L84-L86`, where `use_layer_norm` is not passed). Flax `nn.LayerNorm()` has a learnable scale and bias by default. This is the same order as DroQ (Weight → Dropout → LayerNorm → ReLU; DroQ §3, Fig. 1).
- **Why it is needed (VERIFIED, §4.2, Fig. 2).** Standard off-policy RL queries the critic at out-of-distribution actions, which causes "significant overestimation" and "possible divergence when the critic is trying to catch up with a constantly increasing value". This happened with SAC + symmetric sampling on complex tasks. Adding LayerNorm made the divergence disappear.
- **The argument (VERIFIED, §4.2, unnumbered display).** The paper writes $Q_{\theta,w}(s,a) = w^\top \mathrm{relu}(\psi_\theta(s,a))$, where $\psi$ is the LayerNorm output (with bias ignored, footnote 1), and then

$$\|Q_{\theta,w}(s,a)\| \le \|w\|\,\|\mathrm{relu}(\psi_\theta(s,a))\| \le \|w\|\,\|\psi(s,a)\| \le \|w\|.$$

  The paper's conclusion: "the Q-values are bounded by the norm of the weight layer, even for actions outside the dataset". It adds that LayerNorm "does not explicitly constrain the policy to remain close to the offline data", unlike anti-exploration penalties.
- **Correction (DERIVED, checked numerically).** The last step is off by a factor of $\sqrt d$. A LayerNorm output with no affine parameters has zero mean and unit variance across its $d$ units, so $\|\psi\|_2 = \sqrt d$ exactly. With $d=256$, the measured mean norm is 16.000 and $\sqrt{256} = 16$. With flax's learnable gain $g$ and bias $b$, the bound becomes $|Q| \le \|w\|(\|g\|_\infty\sqrt d + \|b\|) + |b_{out}|$. **What matters is unchanged:** the bound does not depend on the size of the input $(s,a)$. It is not a fixed constant over training, because $w$, $g$ and $b$ are learned.
- **Toy check (DERIVED).** A random 2-layer ReLU net (width 256, input dim 4) is evaluated along a fixed direction at input scales 1, 10, 100, 1000.
  - Without LN: outputs −0.10, −1.08, −11.0, −110.6. This is linear extrapolation.
  - With LN: −0.30, −0.22, −0.21, −0.21, against a bound $\|w\|\sqrt d \approx 16.0$.
  This matches the paper's own toy (VERIFIED, §4.2, Fig. 3): inputs on a disc of radius 0.5 with labels $y=\|x\|$. A plain 2-layer ReLU MLP "leads to unbounded extrapolation outside of the support", while "LayerNorm bounds the values".
- **Evidence (VERIFIED, §5.1, Fig. 7).** LayerNorm is "crucial" on Adroit. Without it there is "significantly higher variance across seeds and reduce[d] mean performance". On the expert-only Adroit subset ("just 22 of the 500 trajectories"), removing LayerNorm "results in collapsed performance, with no progress made on any task". The paper also reports gains on AntMaze and Humanoid Walk.
- **Nuances (VERIFIED, Appendix A).**
  - A.1: on Relocate, LayerNorm "slightly harms mean performance" but "greatly reduces variance on the Pen and Door".
  - A.3 (D4RL locomotion): "The impact of LayerNorm is not so clear cut", and LN "can marginally help" on narrow expert data.
  - A.2, Fig. 15: "LayerNorm is incredibly effective in a setting whereby we perform a single gradient update per time-step. This may be required for learning on real robots."

### 1.5 Ensemble size, subset min, UTD

- **VERIFIED** (Table 1). Ensemble size $E = 10$. Gradient steps (state based), "$G$ or UTD" = 20.
- **VERIFIED** (Algorithm 1, line 3, and §4.5). The target-min subset is $Z \in \{1,2\}$. The recommended starting point is "Line 3: Subset 2 critics". Table 2 calls $Z=2$ "CDQ = True" and $Z=1$ "CDQ = False". **$Z=1$ means the target uses one randomly chosen target critic, with no min. It does not mean the ensemble mean.**
- **VERIFIED-CODE**. `configs/rlpd_config.py`: `num_qs=10`, `num_min_qs=2`, `critic_layer_norm=True`. `networks/ensemble.py#L65`: indices are drawn with `jax.random.choice(..., replace=False)`, a fresh draw for every minibatch. The code comment cites "M in RedQ".
- **VERIFIED** (§4.3). UTD is raised "allowing the offline data to become 'backed-up' more quickly". The regularizer chosen is "random ensemble distillation" (REDQ) over L2 and Dropout.
- **VERIFIED** (§5.1 "Critic regularization", Fig. 9). "Ensembling is the strongest form of regularization." Dropout does well on walker2d-medium but "does not generalize to challenging sparse reward environments". Weight decay (0.01, footnote 3) is "less performant in all domains".
- **VERIFIED** (§5.1 "Design choice workflow", Fig. 8). "The standard 2 member critic ensemble perform[s] worse than the 10 member ensemble we use by default" on pixel tasks.
- **VERIFIED** (Appendix A.2, Fig. 16). Raising gradient steps per environment step improves "both sample efficiency [and] stability greatly" (RLPD vs SAC+LN+offline data).
- **UTD in the code (VERIFIED-CODE)**, `sac_learner.py#L255-L272`. Each environment step runs `utd_ratio` critic updates, each followed by a target EMA update. **Then one actor update and one temperature update run on the last minibatch.** The UTD multiplies critic updates only.

### 1.6 Entropy backup, temperature, target entropy

- **VERIFIED** (§4.5). Recommended start: "Line 16: Remove entropy" (the entropy line is actually 17, an off-by-one in the paper). Table 2 gives **Entropy Backups = True only for Locomotion.** It is False for AntMaze, Adroit, and DMC-pixels. §5.1 / Fig. 8 adds: "using entropy backups and smaller networks always results in worse performance" on the hardest tasks.
- The **actor objective always keeps** $-\alpha\log\pi$ (Algorithm 1, line 23, and code `#L170-L172`). With `backup_entropy=False` the temperature still exists. It is still auto-tuned, and it shapes the policy update. It is only left out of the critic target.
- **VERIFIED** (Table 1). Initial entropy temperature $\alpha_0 = 1.0$. Target entropy $= -\dim(\mathcal A)/2$.
- **VERIFIED-CODE**. `configs/sac_config.py`: `init_temperature=1.0`, `temp_lr=3e-4`, `backup_entropy=True` (the base default). `sac_learner.py#L78-L79`: `target_entropy = -action_dim / 2` when unset. Temperature is stored as `log_temp` (`temperature.py`). The loss is `temperature * (entropy - target_entropy)` (`#L183`), with entropy estimated as `-mean(log_prob)` from the actor update's samples. **Pixel config differs:** `configs/drq_config.py` sets `init_temperature = 0.1`, which Table 1 does not mention.

### 1.7 Hyperparameter tables as the paper gives them (VERIFIED, Appendix B.2)

**Table 1: RLPD hyperparameters**

| Parameter | Value |
|---|---|
| Online batch size | 128 |
| Offline batch size | 128 |
| Discount ($\gamma$) | 0.99 |
| Optimizer | Adam |
| Learning rate | $3\times10^{-4}$ |
| Ensemble size ($E$) | 10 |
| Critic EMA weight ($\rho$) | 0.005 |
| Gradient Steps (State Based) ($G$ or UTD) | 20 |
| Network Width | 256 Units |
| Initial Entropy Temperature ($\alpha$) | 1.0 |
| Target Entropy | $-\dim(\mathcal A)/2$ |
| *Pixel-based:* Action repeat | 2 |
| *Pixel-based:* Observation size | [64, 64] |
| *Pixel-based:* Image shift amount | 4 |

**Table 2: environment-specific hyperparameters**

| Environment | CDQ | Entropy Backups | MLP Architecture |
|---|---|---|---|
| Locomotion | True | True | 2 Layer |
| AntMaze | False | False | 3 Layer |
| Adroit | True | False | 3 Layer |
| DMC (Pixels) | False | False | 2 Layer |

**Cross-check against code (VERIFIED-CODE, README.md and configs/).** Everything matches:
- Locomotion: README uses `rlpd_config` defaults, i.e. `num_min_qs=2`, `backup_entropy=True`, `(256,256)`.
- AntMaze: `--config.backup_entropy=False --config.hidden_dims="(256, 256, 256)" --config.num_min_qs=1`.
- Adroit: `backup_entropy=False`, 3 layers, `num_min_qs` left at 2.
- Pixels: `rlpd_pixels_config.py` has `num_qs=10`, `num_min_qs=1`, `critic_layer_norm=True`, `backup_entropy=False`, `(256,256)`.

The learning rate of $3\times10^{-4}$ applies to the actor, critic and temperature (`td_config.py`, `sac_config.py`).

**Other settings found only in code (VERIFIED-CODE, `train_finetuning.py`)**

- **Start of training.** The flag default is `start_training = 1e4`, but every README command passes `--start_training 5000`. Before that step, actions are **uniform random** (`env.action_space.sample()`, `#L153-L154`) and no updates happen. Pixels: the flag default is `1e3`, and the README uses 5000.
- **Batch.** `batch_size=256` total, i.e. 128 + 128.
- **Online buffer capacity.** `max_steps`: the buffer keeps everything.
- **Time limits.** `mask = 1.0` if not done or if `TimeLimit.truncated`, else 0 (`#L159-L162`). Truncated episodes keep bootstrapping.
- **AntMaze reward.** `batch["rewards"] -= 1` for AntMaze (`#L192-L193`), applied to both the offline and online halves. This is not mentioned in the paper.
- **Evaluation** uses `dist.mode()`, i.e. tanh of the Gaussian mean (`agents/agent.py#L20-L22`). Data collection samples.
- **Runs.** README `max_steps`: 250k (locomotion), 300k (AntMaze), 1M (Adroit), 300k (V-D4RL).
- **Actor.** The actor is a tanh-squashed diagonal Gaussian with state-dependent log-std clipped to [−20, 2] (`distributions/tanh_normal.py`).
- **Pixels (`train_finetuning_pixels.py`, `drq_learner.py`).** The `utd_ratio` default is **1**, and the V-D4RL README command does not override it. The conv encoder is shared and **trained only through the critic loss**: the actor gets `stop_gradient` on conv features (`networks/pixel_multiplexer.py`). Random-shift augmentation is used. The paper text matches: "we test increasing UTD to 10 on one of the tasks" (§5, Fig. 6).

### 1.8 Headline results

- **VERIFIED** (Abstract). "Correct application of these simple recommendations can provide a **2.5×** improvement over existing approaches across a diverse set of competitive benchmarks, with no additional computational overhead." The body states it more narrowly (§5): "we outperform the best reported performance on the Sparse Adroit 'Door' task by **2.5×**". §1 says "sometimes by 2.5×" and §6 says "up to 2.5×". **2.5× is the best case (Adroit Door), not an average.**
- **VERIFIED** (§5). The main comparison covers 21 tasks: Sparse Adroit (3: pen, door, relocate; scored by completion speed, following Kostrikov et al. 2022), D4RL AntMaze (6), and D4RL Locomotion (12). The baselines are the per-suite "Prior SoTA" (IQL + Finetuning for Adroit and AntMaze, Off2On for Locomotion) and SACfD. All runs use 10 seeds, reported as mean ± std. The full study covers "a total of 30 different tasks" (§6), including V-D4RL pixels. Fig. 4 aggregates the 21 tasks.
- **VERIFIED** (§5). RLPD "reaches or surpasses this performance in the order of just 10k online samples". Read in context, "this performance" refers to prior methods that start from offline pre-training. The wording is ambiguous: quote it, don't paraphrase it as a precise number. The paper also says RLPD is, "to our knowledge… the first to effectively 'solve' all AntMaze tasks", and does so "in less than a third the time-step budget allocated to prior methods" (Fig. 1: "We run RLPD for 300k steps due to early convergence").
- **VERIFIED** (§5 "Does RLPD transfer to pixels?", Figs. 5–6). V-D4RL is tested under a "10%DMC" budget. RLPD consistently beats Online (same architecture, no offline data) and DrQ-v2, and often beats BC. At UTD 10 on Cheetah Run Expert, the paper calls it "to our knowledge… the first demonstration of a high UTD approach improving model-free pixel-based continuous control."
- **VERIFIED** (Appendix A.2, Fig. 17). IQL + Finetuning learns "a strong initialization" but "struggles to improve beyond this". RLPD "is able to quickly match, then greatly exceed IQL".
- Exact numbers at given step counts appear **only in plots**. The paper has no results table, so none were extracted.

### 1.9 Recommended workflow (VERIFIED, §4.5 and §5.1)

Start with $Z=2$, no entropy backup, and a 3-layer MLP. "We recommend ablating these Purple design choices first, and in the order stated above."
- With CDQ, AntMaze-Large-Diverse "performance deteriorates", and "subsetting 1 critic is crucial to recovering strong performance".
- Humanoid-Walk-Expert behaves the same way: "CDQ is detrimental".
- §4.4 says CDQ "may not be universally useful as it can be too conservative", "especially… sparse reward tasks".

### 1.10 Differences between paper and code (and inside the paper)

1. **Sign of the entropy term (paper typo).** Algorithm 1, line 17 says "$y = y + \gamma\alpha\log\pi$". The soft backup subtracts $\gamma\alpha\log\pi$, i.e. adds $\gamma\alpha\mathcal H$. The code does `target_q -= discount * masks * temperature * next_log_probs` (`sac_learner.py#L225-L230`). The code is right.
2. **EMA convention (paper inconsistency).** Algorithm 1, line 21 writes $\theta' \leftarrow \rho\theta' + (1-\rho)\theta$. Table 1 sets $\rho = 0.005$. Taken literally, that would almost copy the online weights every step. The code uses `optax.incremental_update(critic.params, target.params, tau=0.005)`, which is $0.005\,\theta + 0.995\,\theta'$ (`#L248-L250`). **0.005 is the weight on the online network.** REDQ's code writes the same thing as `polyak=0.995`.
3. **Line numbering.** §4.5 says "Line 16: Remove entropy". In the listing, entropy is line 17.
4. **Initial temperature for pixels.** Table 1 gives 1.0. The pixel config uses 0.1 (`configs/drq_config.py#L20`).
5. **Pixel UTD.** Table 1 gives 20 for state-based runs only. The pixel default is 1, and 10 was used in one experiment.
6. **Start of training.** Not stated in the paper. README commands use 5000 random-action steps.
7. **AntMaze reward −1 shift.** Code only.
8. **Batch slicing.** The code draws one big batch and slices it into `utd_ratio` minibatches. That is statistically the same as $G$ fresh draws.
9. **Extra code options not in the paper:** `use_pnorm`, `use_critic_resnet`, `critic_dropout_rate`, `critic_weight_decay`, `pretrain_steps`. All are off by default.

---

## 2. REDQ: "Randomized Ensembled Double Q-Learning: Learning Fast Without a Model"

- **VERIFIED** (https://arxiv.org/html/2101.05982, Abstract and §2). REDQ has three ingredients: "(i) a UTD ratio ≫ 1; (ii) an ensemble of Q functions; (iii) in-target minimization across a random subset of Q functions from the ensemble". Its goal was to match MBPO, which is model-based and uses UTD 20–40, without a model.
- **VERIFIED** (§2, Algorithm 1). There are $N$ Q-functions. At each of the $G$ updates, sample a set $\mathcal M$ of $M$ **distinct** indices. The shared target is

$$y = r + \gamma\Big(\min_{i\in\mathcal M} Q_{\phi_{\text{targ},i}}(s',\tilde a') - \alpha\log\pi_\theta(\tilde a'|s')\Big),$$

  and all $N$ critics are regressed to this same $y$. The policy is updated **once per environment step** on

$$\frac1N\sum_{i=1}^N Q_{\phi_i}(s,\tilde a_\theta(s)) - \alpha\log\pi_\theta(\tilde a_\theta(s)|s).$$

  **This is the average over all $N$ critics.**
- **VERIFIED** (§2 and Appendix B, Table 1). Defaults are $N=10$, $M=2$, $G=20$. "When N=M=2 and G=1, then REDQ simply becomes the underlying off-policy algorithm such as SAC." With $N=M>2$ it is "similar to, but not equivalent to" Maxmin Q-learning. Shared settings: Adam, lr $3\cdot10^{-4}$, $\gamma=0.99$, target smoothing $\rho=0.005$, buffer $10^6$, 2 hidden layers × 256, ReLU, batch 256, and 5000 random starting data points ("using a high UTD from the very beginning with a very small amount of data can easily lead to complete divergence on SAC-20").
- **VERIFIED-CODE** (`redq/algos/redq_sac.py`). Defaults are `num_Q=10`, `num_min=2`, `utd_ratio=20`, `polyak=0.995`, `start_steps=5000`, `target_entropy='mbpo'` (per-environment values copied from MBPO), and `policy_update_delay=20`. The policy therefore updates once per 20 critic updates, i.e. once per environment step. Subset indices are drawn with `np.random.choice(..., replace=False)`.
- **Bias analysis (VERIFIED, §3).** The normalized bias is

$$\frac{Q_\phi(s,a) - Q^\pi(s,a)}{\big|\mathbb E_{\bar s,\bar a\sim\pi}[Q^\pi(\bar s,\bar a)]\big|},$$

  with $Q^\pi$ estimated by discounted Monte Carlo returns of the current policy and $Q_\phi$ the ensemble average. The paper reports both the **mean** and the **std** of this bias across visited state-action pairs. Its argument: "a uniform bias is not necessarily harmful as it does not change the action selection", so the std matters as much as the mean. REDQ keeps "a very low normalized std of bias for most of training" and "a small and near-constant under-estimation bias". SAC-20 has fluctuating mean bias and high std. AVG (ensemble mean in the target) lowers std relative to SAC-20 but has no bias control (Fig. 2, Ant).
- **VERIFIED** (§3.1, Theorem 1, tabular setting with zero-mean independent errors):
  1. $\mathbb E[Z_{M,N}]$ does not depend on $N$.
  2. $\mathbb E[Z_{1,N}] \ge 0$.
  3. $\mathbb E[Z_{M+1,N}] \le \mathbb E[Z_{M,N}]$.
  4. For bounded errors, some $M$ makes the bias negative.
  In the paper's words: "we can control the post-update bias with M and separately control the variance of the average of the ensemble with N." Maxmin ($M=N$) cannot separate the two. Theorem 2 (the "Weighted" variant, which averages over all $M$-subsets) gives target variance → 0 as $N\to\infty$.
- **Ablations (VERIFIED, §4, Fig. 3, Ant).**
  - Larger $N$ (2, 3, 5, 10, 15) gives more stable bias and better returns. "Even a small ensemble (e.g., N=5) can greatly help."
  - Raising $M$ lowers the bias. Too large an $M$ gives "large negative bias [that] makes learning difficult". $M=2$ is best.
  - Maxmin with $N>3$ diverges through "highly negative Q bias" in MuJoCo.
  - MinPair ≈ REDQ. Weighted is worse on Ant. REM ≈ AVG with positive bias.
- **Results (VERIFIED, §2.1 and Appendix C, Tables 2–3).** Five seeds; MBPO's training lengths (125k Hopper, 300k others).
  - REDQ is 1.4× MBPO at the halfway point and 1.1× at the end, and 4.5× / 2.1× SAC at 150k / 300k.
  - Samples to reach a score:

    | Score | SAC | REDQ |
    |---|---|---|
    | Hopper 3500 | 933k | 116k (8.04×) |
    | Walker2d 3500 | 440k | 141k (3.12×) |
    | Ant 5000 | 771k | 153k (5.04×) |
    | Humanoid 5000 | 945k | 255k (3.71×) |

    REDQ-OFE reaches the Ant and Humanoid targets 7.27× and 7.05× faster than SAC.
  - REDQ uses 26–70% of MBPO's parameters. MBPO "roughly takes 75% longer" on a 2080-Ti.
- **VERIFIED** (Appendix F). Policy delay (fewer policy updates) helps SAC-20 consistently. For REDQ the effect is mixed: better on Hopper and Humanoid, slightly worse on Walker2d and Ant.
- **VERIFIED** (Appendix G, Ant). REDQ improves monotonically with UTD up to 20. SAC improves slightly at 5 and 10 "but becomes much worse at 20".

---

## 3. DroQ: "Dropout Q-Functions for Doubly Efficient Reinforcement Learning"

- **VERIFIED** (https://arxiv.org/html/2110.02034, Abstract and §3). DroQ is "a variant of REDQ that uses a small ensemble of dropout Q-functions". A dropout Q-function is "equipped with dropout connection and layer normalization". "Layer normalization… is applied after dropout": Weight → Dropout → LayerNorm → ReLU (Fig. 1). The view is that REDQ's random subset approximates an expectation over model uncertainty, and dropout gives a cheaper proposal distribution.
- **VERIFIED** (§3, Algorithm 2). DroQ trains **$M$ dropout Q-functions**, with $M$ equal to REDQ's subset size, so $M=2$. The target is $y = r+\gamma(\min_{i=1..M} Q_{\text{Dr},\bar\phi_i}(s',a') - \alpha\log\pi)$. The policy maximizes $\frac1M\sum_i Q_{\text{Dr},\phi_i} - \alpha\log\pi$, again the average.
- **VERIFIED** (§4.1 and Appendix H, Table 8):
  - UTD $G=20$, $M=2$, dropout rate **0.01** ("set through line search").
  - Other values follow REDQ: Adam, $\gamma=0.99$, $\rho=0.005$, 2×256 layers, batch 256, 5000 random steps.
  - The learning rate is printed as "$3\cdot10^{2}$" in Table 8, an obvious typo for $3\cdot10^{-4}$ (stated as "set according to Chen et al.").
- **VERIFIED** (§4.1–4.2, Tables 1–3, MuJoCo Hopper / Walker2d / Ant / Humanoid).
  - Sample efficiency is "almost the same level of performance as REDQ": better on Hopper, slightly worse on Humanoid.
  - Compute: "DroQ runs more than two times faster than REDQ". Process time per loop is ~900–990 ms for DroQ and SAC versus ~2330–2400 ms for REDQ, on a K80 + Xeon machine. Use the ratio, not the absolute numbers.
  - Parameter count is about one-fifth of REDQ (e.g. Ant: 152,578 vs 752,650).
  - Peak memory is about one-third.
- **VERIFIED** (§4.3, Appendix D). Removing dropout, LN, or both hurts, especially on Ant and Humanoid. The authors' explanation is that "layer normalization suppresses the learning instability caused by dropout".
- **VERIFIED** (Appendix A.3). A single dropout Q-function (Sin-DroQ / DUVN-like) is worse than $M=2$.
- **Small inconsistency (VERIFIED, §4.1).** DroQ defines its error metric with an absolute value, $|Q^\pi - \hat Q|/\mathbb E[Q^\pi]$, while REDQ uses a signed bias. Don't merge the two papers' bias plots without saying so.

---

## 4. "A Walk in the Park: Learning to Walk in 20 Minutes With Model-Free RL"

- **VERIFIED** (https://arxiv.org/html/2208.07860, Abstract, §III). A Unitree A1 quadruped learns to walk in the real world on several terrains, trained from scratch, with no simulator pre-training and no demos. The algorithm is "not novel, and is based on standard Q-function actor-critic methods, building most directly on DroQ". "For the task considered in this work, we only see significant improvement from adding Layer Normalization and increasing the update to data ratio (Section V)." The authors stress the result "is not enabled so much by any one algorithmic component… but rather careful implementation and task setup".
- **Training times (VERIFIED, §VI-B, Fig. 4).** "In all cases, the robot learns to walk in less than 20,000 samples (roughly 17 minutes' worth of data which amounts to 20 total minutes of wall-clock time due to various minor sources of overhead: jitting (about 1 minute), resetting and reorienting the robot, etc.)."
  - Flat ground was trained 4 times, giving mean ± std across runs.
  - Progression: "in 5 minutes… inch forward", "within 10 minutes… fairly large steps", "after 15 minutes… walk and remain balanced".
  - The other terrains (5 cm memory foam, about a foot of mulch, lawn, hiking trail) each took "roughly 20,000 samples (20 minutes)".
  - Table I lists the paper's own run as $20\cdot10^3$ real samples and $0.\overline3$ h.
- **UTD and loop (VERIFIED, §VI-A):**
  - Control runs at 20 Hz: 12 joint PD position targets in $[p-o, p+o]$ with $o=[0.2,0.4,0.4]$ per leg (§IV-A).
  - "We collect data for about 1 minute (1000 time-steps) by sampling from the action space uniformly at random. We then train synchronously, making a policy update (20 critic updates and an actor update) in between each action executed on the robot every 0.05 seconds."
  - Training ran on a laptop with an RTX 2070. The initial JAX DroQ managed 700 critic updates/s (~35 Hz). "For our final implementation, we jit 20 critic updates corresponding to one environment step, resulting in 2400 critic updates per second which corresponds to running training at 120 Hz." The best PyTorch version allowed only 7.5 Hz.
- **What made it work (VERIFIED, §IV–V, Fig. 2, all on a simulated A1 in MuJoCo):**
  1. **Algorithm.** SAC at UTD 1 is the baseline. SAC at UTD 20 "still requires roughly 30k samples". REDQ saves "roughly 5k fewer time-steps". "Dropout alone already performs similarly to REDQ, whereas layer norm (even without dropout) leads to even better performance." Conclusion: "the important thing is not any single specific regularization technique, but the use of any suitable regularization so as to enable SAC to effectively use higher UTD ratios."
  2. **Synchronous per-step updates beat between-episode updates.** This is why compute speed (JAX + jit) mattered.
  3. **Constrained action space.** "Cannot make any progress in the unconstrained action space."
  4. **PD damping.** $K_d$ was set to 10: $K_d=1$ is unstable and $K_d=20$ is too sluggish.
  5. **No low-pass action filter.** A filter "degrades learning efficiency… violates the Markovian assumption".
  6. **Reward and episodes.** A simple DM-Control-style velocity reward minus $0.1 v_{yaw}^2$, with forward velocity projected onto the ground plane (the robot-frame velocity rewarded diving forward). Reward is 0 while the robot is lifted. Episodes terminate at >30° roll or pitch, and a learned reset policy (Smith et al.) is used.
- **VERIFIED-CODE** (`WITP:configs/droq_config.py`, `README.md`, `rl/agents/sac/sac_learner.py`). The config sets `num_qs=2`, `critic_dropout_rate=0.01`, `critic_layer_norm=True`, `hidden_dims=(256,256)`, lr 3e-4 for all three, `discount=0.99`, `tau=0.005`, `init_temperature=0.1`, and `target_entropy=None`, which becomes $-|\mathcal A|/2 = -6$ for 12 joints (DERIVED). The entropy backup is on (`sampled_backup=True` default), and the actor uses the **mean** over critics. README: `--utd_ratio=20 --start_training=1000 --config=configs/droq_config.py`, with `--real_robot=True` for hardware. **PLAUSIBLE, not stated in the paper:** that the real-robot runs used exactly this config. The paper only says "we favor using the less computationally expensive DroQ variants… in the real world."

---

## 5. Primacy bias and resets (short)

- **VERIFIED** (https://arxiv.org/html/2205.07802, §3). The paper defines primacy bias as "a tendency to overfit initial experiences that damages the rest of the learning process".
  - *Heavy priming* (§3.1, Fig. 1): SAC on DMC quadruped-run gets $10^5$ updates on its first 100 transitions and "is unable to recover from the initial overfitting" even after "almost one million new transitions".
  - *Data is fine, learner is not* (§3.2, Fig. 2): SAC at 9 updates per step fails. A **fresh** agent trained on that failing agent's replay buffer "improve[s] rapidly". "The primacy bias is not a failure to collect proper data per se, but rather a failure to learn from it."
- **The fix (VERIFIED, §4, §5.1).** "Periodically re-initialize the parameters of its last few layers while preserving the replay buffer."
  - SAC: reset the **entire** networks every $2\times10^5$ steps, including both Q-nets, the targets, and optimizer state.
  - DrQ: reset the last 3 of 7 layers.
  - SPR (Atari): reset the final layer every $2\times10^4$ steps.
  - No pre-training after a reset.
- **Results (VERIFIED, Table 1 and Fig. 3).** IQM on DMC: SAC 501 → 656 with resets, DrQ 569 → 762. Atari 100k: SPR 0.380 → 0.478.
- **Why it ties to high UTD (VERIFIED, §5.4, Fig. 5).** "The higher the replay ratio is, the larger the effects from resets". For SAC, "at the high replay ratio of 32… adding resets increases performance by over 100%". Even at replay ratios 128 and 256, resets give "reasonable performance". Longer $n$-step targets also increase susceptibility. Resets also rescue TD collapse (sparse cartpole) and TD divergence (walker-stand, Fig. 7).
- **VERIFIED** (§5.3 and Appendix B). Keeping the buffer is essential: "periodically emptying the replay buffer is highly detrimental". Resetting the optimizer state "has almost no impact".
- **Relevance.** RLPD and REDQ fight the same high-UTD over-fitting with ensembles and LayerNorm. **RLPD itself does not use resets** (none in Algorithm 1 or the code).

---

## 6. SERL and HIL-SERL: learner-relevant facts only

### 6.1 SERL paper (VERIFIED, https://arxiv.org/html/2401.16013)

- **§4.1.** "The core reinforcement learning algorithm is derived from RLPD". The paper lists RLPD's three key changes as "(i) high update-to-data ratio training (UTD), (ii) symmetric sampling between prior data and on-policy data, such that half of each batch comes from prior data and half from the online replay buffer, and (iii) layer-norm regularization". The equations show a single $Q_\phi$ and a target network. **The paper gives no UTD number, ensemble size, or discount.**
- **§4.4.** Actor and learner run as separate processes, "beneficial in sample-efficient real-world learning problems with high UTD ratios… preserves the control frequency at a fixed rate".
- **§4.2.** Classifier rewards are $r(s)=\log p(e|s)$, or VICE.
- **§4.5.** The policy runs at 10 Hz into a 1 kHz impedance controller with reference limiting.
- **§5.** Vision is an ImageNet-pretrained ResNet-10 followed by a 2-layer MLP. Every task starts from 20 SpaceMouse demos.
- **Table 2.** Training times: PCB insertion 20 min, cable routing 31 min, object relocation (forward-backward) 105 min. Success is 100% on all three over 100 trials. The baseline is BC on 100 demos. Everything ran on a single RTX 4090.
- **Abstract.** "between 25 to 50 minutes of training per policy on average".

### 6.2 SERL code (VERIFIED-CODE)

- **`SERL:serl_launcher/serl_launcher/utils/launcher.py#L79-L116`, `make_drq_agent`:**
  - `critic_ensemble_size=10`, `critic_subsample_size=2`
  - `discount=0.96` (the class default is 0.95)
  - `backup_entropy=False`, `temperature_init=1e-2`
  - Critic and actor MLPs are `[256,256]`, **tanh** activations, **LayerNorm in both critic and actor**
  - tanh-squashed Gaussian with `std_parameterization="exp"`
- **`SERL:serl_launcher/serl_launcher/agents/continuous/sac.py#L150-L161,#L208`:**
  - The target min runs over the subsample.
  - The actor uses **`predicted_qs.mean(axis=0)`**.
  - Target entropy defaults to $-|\mathcal A|/2$.
  - **The subsample uses `jax.random.randint`, which samples with replacement.** Both indices can coincide (probability 1/10 for 2 of 10), which turns the target into a single critic. RLPD's code uses `replace=False`.
- **Encoder.** `resnet-pretrained` is a frozen ResNet-10 (`stop_gradient` on pre-pooling features, `vision/resnet_v1.py#L285-L286`).
- **Loop (`examples/async_pcb_insert_drq/async_drq_randomized.py#L323-L359`, `run_learner.sh`).** Each step draws `batch_size//2 = 128` from the replay buffer and 128 from the demo buffer. **`critic_actor_ratio=4`**: 3 critic-only updates, then 1 joint critic + actor + temperature update. Other values: `batch_size 256`, `random_steps 1000`, `training_starts 200`. **This is a critic-to-actor ratio, not an update-to-data ratio.** Because the learner runs asynchronously from the 10 Hz actor, updates per environment step are not fixed by any hyperparameter.

### 6.3 HIL-SERL paper (VERIFIED, https://arxiv.org/html/2410.21845)

- **§3.1.** "The core underlying RL algorithm that we build on is RLPD… At each training step, RLPD samples equally between prior data and on-policy data". Eq. (1) has no entropy term in the critic target. Eq. (2) has the actor maximize $Q + \alpha\mathcal H$ with adaptive $\alpha$. **The paper states no UTD, ensemble size, or LayerNorm** (searched the full text).
- **§3.2.** There is a demo buffer ("usually on the range of 20-30" demos) and an RL buffer. The learner "samples data equally from the demo and RL replay buffers".
- **§3.4.** "We store the intervention data in both the demonstration and RL data buffers. However, we add the policy's transitions (i.e., the states and actions before and after the intervention) only to the RL buffer."
- **§3.5.** Advice: "avoid persistently providing long sparse interventions that lead to task successes. Such an intervention strategy will cause the overestimation of the value function, particularly in the early stages of the training process."
- **§3.3 "Pretrained Vision Backbones".** ImageNet-pretrained ResNet-10, shared across cameras, with images cropped and resized to 128×128 (§3.5).
- **Gripper (§3.3 "Gripper Control", Eq. 3).** "A separate critic network to evaluate discrete grasping actions": open, close, stay. With two grippers that gives $3^2=9$ actions. It is trained with a DQN loss whose target picks the action with the online net and evaluates it with the target net, i.e. Double-DQN form:

$$\big(r + \gamma Q_{\theta'}(s', \arg\max_{a'} Q_\theta(s',a')) - Q_\theta(s,a)\big)^2.$$

  At run time the continuous action comes from the policy, the discrete one from argmax of the grasp critic, and the two are concatenated. §4.1 adds "a small negative penalty for gripper actions".
- **Discount (Appendix A tables, per task).** 0.97 for RAM, SSD, IKEA top panel, dashboard, handover, and timing belt. 0.98 for USB, cable clipping, and IKEA side panel. 0.985 for object flipping. 0.96 for Jenga. All use Adam at lr 3e-4. The policy MLP is 256×256, with a 256×256 grasp critic where relevant. The proprio encoder is 64. Augmentation is random crop. Environment rate is 10 Hz. Demos number 20, or 30 for Jenga. Total RL transitions range from 10k (Jenga) to 108k (timing belt).
- **Results (Table 1a).** All tasks reach 100% over 100 trials; the IKEA whole assembly is 10/10 over 10 trials. Training time is **1–2.5 h on all tasks except timing belt, which took 6 h**. The paper says "within 1 to 2.5 hours… on nearly all the tasks".
  - Baseline: HG-DAgger "with the same number of episodes and interventions as RL". For Jenga and flipping, flat BC on 50 and 200 demos instead.
  - Baseline average success 49.7% vs 100%, which is the "2× improvement". Cycle time 9.6 s → 5.4 s, i.e. 1.8× faster.
  - Training time includes "all scripted motion, policy rollouts, intended stops, as well as onboard computation" on one RTX 4090.
- **Ablations (Table 1b, RAM / dashboard / flipping).**
  - "HIL-SERL no demo no itv" scores **0 / 0 / 0**.
  - "no itv" (demos only) scores 48 / 0 / 100, average 49.
  - Full HIL-SERL scores 100 / 100 / 100.
  - IBRL, Residual RL and DAPG start from 200 demos and average 57 / 32 / 33. DP averages 34.
- **Intervention dynamics (§4.3, Fig. 5).** The intervention rate falls to 0% over training. Interventions shift from long and sparse early on to short later.

### 6.4 HIL-SERL code (VERIFIED-CODE)

- **`HIL:serl_launcher/serl_launcher/utils/launcher.py#L50-L92`, `make_sac_pixel_agent`, and the hybrid single-arm and dual-arm variants:**
  - **`critic_ensemble_size=2`, `critic_subsample_size=None`**: a plain clipped double-Q min over 2 critics, **not** SERL's 10/2.
  - `discount=0.97`, `backup_entropy=False`, `temperature_init=1e-2`
  - Critic and actor `[256,256]`, tanh, **LayerNorm**
- **Encoder (`agents/continuous/sac.py#L478-L495`, `vision/resnet_v1.py`).** A frozen ImageNet ResNet-10 (`stop_gradient`, line 288) feeds a trainable spatial-learned-embedding pooling (8 features), then Dropout(0.1), then a Dense 256 bottleneck with LayerNorm and tanh. Only the head trains.
- **Defaults (`examples/experiments/config.py`).** `batch_size=256` (128 demo + 128 RL, `examples/train_rlpd.py#L289-L300`), **`cta_ratio=2`** (critic-to-actor), `discount=0.97`, `random_steps=0`, `training_starts=100`, `replay_buffer_capacity=200000`, `encoder_type="resnet-pretrained"`.
  - Per-task overrides: USB has `discount=0.98`, `cta_ratio=2`, `setup_mode="single-arm-learned-gripper"`. Egg flip has `discount=0.985`.
- **Actor and gripper.** The actor uses the ensemble **mean** (`sac.py#L224`, `sac_hybrid_single.py#L307`). The grasp critic (`sac_hybrid_single.py#L233-L280`) has 3 outputs. Its action is mapped from {−1,0,1} to {0,1,2}. The target picks with the online net and evaluates with the target net. The reward is `rewards + grasp_penalty`. The penalty is **−0.05** in the USB wrapper (`examples/experiments/usb_pickup_insertion/wrapper.py#L103-L125`), charged when the commanded gripper action would change the gripper state.
- **Routing (`examples/train_rlpd.py#L178-L201`).** Every transition goes to the RL `data_store`. Intervened transitions also go to `intvn_data_store`, which the learner registers as the demo buffer (`#L267`).

### 6.5 Side-by-side: who uses what (verified sources as labeled)

| Setting | RLPD paper (state) | SERL code | HIL-SERL code | Lucas's LeRobot config (VERIFIED-LOCAL) |
|---|---|---|---|---|
| Critics $E$ / target subset | 10 / 2 (or 1) | 10 / 2 (with replacement) | 2 / all (min of 2) | `num_critics 2` / `num_subsample_critics null` |
| Actor uses | mean of $E$ | mean | mean | **min** of critics (`sac_algorithm.py#L405`) |
| Entropy in critic target | env-specific (Table 2) | off | off | **on** (`use_backup_entropy: true`) |
| Discount | 0.99 | 0.96 | 0.97 (per-task 0.96–0.985) | 0.97 |
| Initial $\alpha$ | 1.0 | 0.01 | 0.01 | 0.01 |
| Target entropy | $-|\mathcal A|/2$ | $-|\mathcal A|/2$ | $-|\mathcal A|/2$ | $-|\mathcal A|/2$ (+1 for discrete head, per config docstring) |
| Update ratio knob | UTD $G=20$ (per env step) | critic:actor 4 (async) | critic:actor 2 (async) | `utd_ratio 2`, `policy_update_freq 1` |
| Online : offline per batch | 128 : 128 | 128 : 128 | 128 : 128 | `online_ratio 0.5`, batch 256 |
| LayerNorm | critic only, ReLU | critic + actor, tanh | critic + actor, tanh | every MLP layer (Linear→[Dropout]→LN→act), SiLU default |
| Polyak weight | 0.005 | 0.005 | 0.005 | 0.005 |
| Grad clip | none | none (`make_optimizer` default `clip_grad_norm=None`) | none (same) | 10.0 (`grad_clip_norm`) |

Lucas's local facts are from `/mnt/Storage/projects/hil-serl/configs/{real,sim}/train_config*.json`, `vendor/lerobot/src/lerobot/rl/algorithms/sac/{configuration_sac.py,sac_algorithm.py}`, `rl/data_sources/data_mixer.py`, `policies/gaussian_actor/modeling_gaussian_actor.py#L300-L350`, and `rl/learner.py#L1037-L1043`. That learner file adds interventions to the offline buffer only when an offline dataset is configured. Each of LeRobot's UTD critic steps pulls a fresh batch from the iterator (`sac_algorithm.py#L201`).

**Two local differences from official HIL-SERL worth an "On your rig" box:** the entropy backup is on, and the actor maximizes the min rather than the mean over critics.

---

## 7. Offline-to-online alternatives, for "Where to go deeper"

**Cal-QL** (Nakamoto et al., NeurIPS 2023; https://arxiv.org/html/2303.05479, Abstract, §1, §5, §7.2). VERIFIED.
- *The problem it solves.* After offline pre-training with conservative methods (CQL), online fine-tuning first "unlearns" the initialization, because the conservative Q-values sit far below the true returns of any reasonable policy. Exploratory actions then look spuriously good.
- *The fix: calibration.* Q is kept below the learned policy's true value but **above a reference policy's value** $V^\mu$, e.g. the behavior policy, estimated from Monte Carlo return-to-go. In practice this is a "one-line" change to the CQL regularizer: replace the push-down term $\mathbb E_{a\sim\pi}[Q(s,a)]$ with $\mathbb E_{a\sim\pi}[\max(Q(s,a), V^\mu(s))]$ (§5, Eq. 5.1).
- *Results.* It "outperforms state-of-the-art methods on 9/11 fine-tuning benchmark tasks".
- *Link to RLPD.* At UTD 20 (§7.2, Fig. 7) the authors borrow RLPD's LayerNorm-plus-ensemble critic. Cal-QL (UTD 20) then attains "similar or higher asymptotic performance as RLPD, while also exhibiting a smaller cumulative regret". **Unlike RLPD, Cal-QL pre-trains offline first.**

**IQL fine-tuning** (Kostrikov, Nair, Levine, ICLR 2022; https://arxiv.org/html/2110.06169, §4, §5.3, Table 2, Appendix C). VERIFIED.
- *The idea.* IQL never queries Q at out-of-dataset actions. It fits $V$ by **expectile regression** on dataset actions, $L_V = \mathbb E[L_2^\tau(Q_{\hat\theta}(s,a)-V_\psi(s))]$, where $L_2^\tau(u)=|\tau-\mathbb 1(u<0)|u^2$ (§4.1). It fits $Q$ by MSE toward $r+\gamma V_\psi(s')$, and extracts the policy by **advantage-weighted regression**, $\exp(\beta(Q-V))\log\pi$. That last step is the same actor update as book Chapter 4's AWR/AWAC.
- *Fine-tuning protocol.* 1M offline gradient steps (25k for the hand tasks), then online collection at **1 gradient update per environment step**, with the same losses throughout. Hand tasks use $\tau=0.8$, $\beta=3$, and Gaussian exploration noise $\sigma=0.03$.
- *Results.* After 1M online steps the AntMaze total goes 370.1 → 473.7, against CQL 151.5 → 231.1 and AWAC 107.7 → 108.3. The overall total goes 408.2 → 597.7.
- *Link to RLPD.* RLPD's Appendix A.2 / Fig. 17 shows IQL+FT plateauing while RLPD overtakes it.

---

## 8. Notes for Lab 5 (DERIVED from the facts above plus rl-rover FACTS.md §5.2; no new results)

- **The dataset is "high-coverage, sub-optimal".** It holds 500 episodes and 182,658 transitions, with outcomes goal 15.4%, crash 37.2%, timeout 47.4% (FACTS.md §5.2). The closest RLPD precedent is sub-optimal locomotion and AntMaze data, where Fig. 11 shows symmetric sampling beating buffer pre-fill.
- **Lab 3 already pre-filled the AWAC replay buffer with those 182,658 transitions** (FACTS.md, Lab 3 implementation note). That is the SACfD-style "buffer initialization" baseline, which makes a natural Lab 5 ablation against symmetric sampling.
- **Target entropy.** The rover action space is `Box([-1,-1],[1,1])`, so $|\mathcal A|=2$ and RLPD's default target entropy is $-|\mathcal A|/2 = -1$. SAC's classic default would be $-2$.
- **Rover environment endings** (VERIFIED from `rl-rover/docs/generators/lab_guide/FACTS.md` §2, lines 80-91, added 2026-10-01): reaching the goal pays **+100** and sets `terminated`; a collision (obstacle or wall) pays **−100** and sets `terminated`; `max_episode_steps=500`, so a `TimeLimit` wrapper sets `truncated=True` after 500 steps (**100 simulated seconds**, dt = 0.2 s). Per-step shaping terms are added on every step, including the last.
- **Truncation vs termination.** The file stores 263 terminated and 237 truncated episodes, plus separate `terminated`/`truncated` flags. RLPD's code bootstraps through time-limit truncation (mask 1) and cuts only at true terminals. Lab 5 must map `masks = 1 - terminated`, not `1 - (terminated or truncated)`.
- **Things to state as RLPD defaults, not tuned values.** $E=10$, $Z=2$, UTD 20, batch 128+128, lr 3e-4, $\gamma=0.99$, $\tau=0.005$, $\alpha_0=1$, 5000 random-action steps before updates. Whether to keep the entropy backup, and whether to use $Z=1$, are exactly the "purple" choices the paper says to ablate first.

---

## 9. Statements a chapter must NOT make

1. "RLPD pre-trains offline and then fine-tunes." **No.** There is no offline pre-training. Offline data enters only through symmetric sampling (§2; code `pretrain_steps=0`).
2. "Symmetric sampling is the same as putting the demos in the replay buffer." **No.** That is SACfD buffer initialization, which RLPD beats (§5.1, Figs. 10–11).
3. "RLPD always uses clipped double-Q and the soft (entropy) backup." **No.** Both are per-environment choices (Table 2). The entropy backup is on only for dense locomotion, and the recommended starting point removes it.
4. "Turning off CDQ in RLPD means averaging the ensemble in the target." **No.** It means a subset of $Z=1$: one random target critic.
5. "The RLPD / REDQ / DroQ actor maximizes the minimum over critics." **No.** It maximizes the **mean** over all critics (RLPD Alg. 1, line 23; REDQ Alg. 1, line 12; DroQ Alg. 2, line 10; all three codebases). Lucas's LeRobot uses min. Present that as a local variant, not the paper's rule.
6. "LayerNorm bounds $|Q|$ by $\|w\|$." **Off by $\sqrt d$** (plus the LN gain and bias). Also, $w$ is learned. Say instead: LayerNorm makes the critic's output bounded independently of how far $(s,a)$ is from the data, so it cannot extrapolate linearly to huge values. Don't say "LayerNorm keeps the policy near the data". The paper's point is that it does *not* constrain the policy.
7. "Clipped double-Q targets sit one standard deviation below the true value" (RLPD §4.4 wording). For two i.i.d. Gaussian errors, $\mathbb E[\min] = \mu - \sigma/\sqrt\pi \approx \mu - 0.564\sigma$ (DERIVED; Monte Carlo −0.5643 vs −0.5642). Real critic errors are not i.i.d.
8. "RLPD is 2.5× better than prior methods" as an average. 2.5× is the best case (Adroit Door vs best reported). Use "up to 2.5×".
9. "RLPD uses UTD 20 everywhere." State-based runs use 20. The pixel code default is 1, with 10 in one experiment.
10. "Copy Algorithm 1 literally." Line 17 has a sign error (it should subtract $\gamma\alpha\log\pi$). Line 21's EMA reads backwards against Table 1's $\rho=0.005$. The **online** network gets weight 0.005.
11. "RLPD uses network resets." It does not. Resets come from the primacy-bias paper.
12. "The primacy-bias fix clears the replay buffer." **The opposite:** keep the buffer and reset the networks. Emptying the buffer is "highly detrimental".
13. "REDQ takes the min over the whole ensemble." No. It takes the min over a random subset $M=2$ of $N=10$. Min over all $N$ is Maxmin, which builds strongly negative bias in MuJoCo for $N>3$.
14. "A bigger REDQ ensemble lowers the overestimation bias." Under Theorem 1's assumptions, the expected bias depends only on $M$. A larger $N$ reduces variance.
15. "DroQ is a single dropout critic." It uses $M=2$ dropout critics with LayerNorm. A single one is worse.
16. "A Walk in the Park introduced a new algorithm" or "needed DroQ specifically." The authors say it is not novel. In their simulation LayerNorm alone did best, and "any suitable regularization" works. "20 minutes" means fewer than 20k samples, ≈17 min of data, ≈20 min wall-clock including jit and resets.
17. "HIL-SERL uses a 10-critic REDQ ensemble." The official HIL-SERL code uses **2 critics, no subsampling**. The 10/2 ensemble is in **SERL's** code. Neither paper states an ensemble size.
18. "HIL-SERL / SERL run at UTD 20." Neither paper gives a UTD. The code knob is a critic-to-actor ratio (2 in HIL-SERL, 4 in the SERL examples), with an asynchronous learner. Updates per environment step are not fixed.
19. "HIL-SERL reaches 100% within 1–2.5 h on every task." Timing belt took 6 h. The paper says "nearly all".
20. "HIL-SERL doubles success over behavior cloning on the same demos." The 49.7% baseline is **HG-DAgger** with matched episodes and interventions. Only Jenga and flipping used flat BC, on 50 and 200 demos.
21. "HIL-SERL interventions go only to the demo buffer." They go to **both** buffers. Non-intervened policy steps go only to the RL buffer.
22. "HIL-SERL uses $\gamma=0.99$" or "fine-tunes the ResNet." Per-task $\gamma$ is 0.96–0.985, with 0.97 as the code default. The ResNet-10 is frozen and only the pooling and bottleneck head train.
23. "The gripper is one more dimension of the SAC Gaussian in HIL-SERL." It is a separate 3-way (or 9-way) DQN grasp critic with a Double-DQN-style target and a −0.05 grasp-change penalty (USB wrapper).
24. "HIL-SERL works without the human." With neither demos nor interventions, its own ablation scored 0% on RAM, dashboard, and flipping. With demos but no interventions it averaged 49%.
25. "Cal-QL is a variant of RLPD." Cal-QL is calibrated CQL with offline pre-training. It only borrows RLPD's critic architecture at UTD 20.

---

## 10. Could not verify / open items

- **RLPD results are plots only.** There is no results table, so no per-task numbers (e.g. success at 100k steps) can be cited. Quote the paper's verbal claims instead (§1.8).
- **The real A1 runs' exact config** is inferred from the README (`droq_config`, UTD 20, 1000 random steps) and the paper's §VI-A text. The paper does not print the config.
- **Effective UTD of SERL / HIL-SERL on real hardware** is not reported anywhere. It depends on learner speed versus the 10 Hz actor.
- **DroQ's absolute timings** (≈900 ms vs ≈2300 ms "per overall loop") come with an unclear unit and scope. Only the ratio (>2×) is safe.
- **REDQ's target entropy** is not in the paper. The code uses MBPO's per-environment dictionary.
- **The SERL `randint` subsampling** may be an unintended departure from RLPD. Its effect on results is unmeasured.
