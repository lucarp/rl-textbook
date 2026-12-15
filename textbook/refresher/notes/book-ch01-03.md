# Notes for writers: Field Guide Ch1-3 (RL problem, policy gradients, PPO/GAE)

Sources: `chapters/ch01-rl-problem.html`, `ch02-policy-gradients.html`, `ch03-ppo-gae.html`. `ch0N:L` = file:line. "PW" = the book's "In plain words" box. Equations are copied verbatim.

---

## CHAPTER 1: The RL problem

### Credit assignment: why not supervised learning (§1.1)
- **Problem:** behavior cloning fails because "*your actions determine your future inputs*" (ch01:18).
- **Intuition:** feedback is **evaluative** (not instructive) and **delayed**, which gives the **credit assignment problem**. "Nearly everything technical in this book is a strategy for credit assignment." (ch01:20)
- **Toys:** *tipped cube* (gripper closes 2 cm early, cube rolls 4 cm, errors compound; ch01:18). A 3 s reach at 30 Hz = 90 decisions = 540 numbers (ch01:10). *Exam vs chess* analogy; its limit: chess has full state and deterministic moves (§1.1.2).

### MDP pieces, trajectory, episode (§1.2.1-1.2.2)
- **Intuition:** \(\mathcal{S}\) is continuous and includes things you can't measure. \(\mathcal{A}\): rover = 2 wheel commands, SO-101 = 6 joint targets, LeHome = 12. \(p(s_{t+1} \mid s_t, a_t)\) is a distribution, even in sim. Reward: "You write it, and the agent optimizes what you wrote rather than what you meant" (ch01:89). MDP = \((\mathcal{S}, \mathcal{A}, p, r, \gamma)\) (ch01:93).
- **Analogy:** Markov state = "a complete save file"; a camera image "is a screenshot" (ch01:99). *Crumpled shirt*: sleeve under vs free looks identical, so the image is not Markov (ch01:101).
- **Defs:** \(\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots)\); an episode is a trajectory that ends. "an episode boundary is a reset, and somebody has to perform it" (ch01:103).

### Return, discount γ, effective horizon (§1.2.3-1.2.4)
- **Problem:** a plain sum can be infinite and treats a reward 600 steps away as urgent as one now (ch01:107).
- **Intuition (PW ch01:116):** "\(G_t\) ... is the one number summarizing everything good that happens from timestep \(t\) onward." Read backward, the recursion "is an algorithm" (ch01:119; code ch01:121-127).
- **Toy:** 4-step gridworld (like rl-boarding), r=(0,0,−1,+10). At γ=0.9: G = 6.48, 7.2, 8.0, 10; collision vs goal seen from t=0 = 0.81 vs 7.29 (9:1). At γ=0.5: G₀=1.0, 5:1. Ratio = 10γ: "An impatient agent takes fewer risks" (ch01:147-179).
- **KEY (ch01:112):** \[ G_t \;=\; r_t + \gamma\, r_{t+1} + \gamma^2 r_{t+2} + \dots \;=\; \sum_{k=0}^{\infty} \gamma^k r_{t+k} \;=\; r_t + \gamma\, G_{t+1}. \]
- **Knob γ:** horizon \(N = 1/(1-\gamma)\), with about 63% of the weight inside N steps for any γ (ch01:129-133). Table (ch01:135-143), γ → horizon, weight at 600 steps: 0.9 → 10, \(4\times10^{-28}\); 0.95 → 20, \(4\times10^{-14}\); 0.99 → 100, 0.002; 0.999 → 1000, 0.55. LeHome used 0.999.
- **Pitfall (ch01:333):** "Setting \(\gamma\) by habit": 0.99 on a 600-step sparse task. "Match \(\gamma\) to the task's horizon before tuning anything else."

### Policy (§1.3)
- Policy \(\pi_\theta(a \mid s)\) is a distribution. Randomness is a feature (ch01:191): (1) exploration; (2) it makes J differentiable in θ (Ch2); (3) multimodality: a one-number policy "reaches for the middle, where there is no cloth" (Ch8).
- **Rover:** "a Gaussian over wheel commands: the network output a mean and a spread, and you sampled" (ch01:193).
- **Part III:** from Ch8 a generative model emits an **action chunk** \(a_{t:t+H}\).

### V, Q, advantage, Bellman, J (§1.3.1)
- **Problem:** ranking actions by raw return "is mostly a readout of which situation the agent happened to be in", so "you reinforce having been lucky rather than having chosen well" (ch01:203).
- **Intuition (PW ch01:212):** "is taking action \(a\) better or worse than what I would usually do here?" Keep the phrase "*how much better than my own average*" (ch01:217).
- **Toy (ch01:215):** V(s₀)=6.48; detour gives Q=7.2, A=+0.72. Near goal V(s₂)=8.0; dawdle gives Q=7.2, A=−0.8. Same raw 7.2, opposite signs.
- **KEY (ch01:208):** \[ A^\pi(s,a) \;=\; Q^\pi(s,a) - V^\pi(s). \]
- **Bellman (ch01:224):** \[ V^\pi(s) \;=\; \mathbb{E}_{a \sim \pi(\cdot \mid s),\; s' \sim p(\cdot \mid s, a)}\!\left[\, r(s,a) + \gamma\, V^\pi(s') \,\right]. \] It lets you learn V "from single transitions" (ch01:228). Objective \(J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[G_0]\) can only be estimated "by running the robot" (ch01:236-240).
- **Notation:** a hat = estimate from samples; AWR's β ≠ \(\pi_\beta\) (ch01:219).
- **Bridge (ch01:217, 243):** advantage = PPO's gradient scale (Ch3), AWR weight \(w_i = \exp(\hat{A}_i/\beta)\) (Ch4), RECAP input (Ch13), engineered (Ch14). Six strategies for climbing J: differentiate through sampling (2), bounded steps (3), weighted imitation (4), learn Q and climb its action-slope (5-7), what survives generative policies (12), condition on advantage (13).

### Why robot RL is hard (§1.4): five features
1. **Continuous, high-dim** (§1.4.1): LeHome chunk = 30×12 = 360 dims. Function approximation is mandatory, and the policy then optimizes against the critic's errors.
2. **Partial observability** (§1.4.2): you get \(o\), not \(s\), so the problem is a POMDP. Fixes: frame stacks, memory, sensors, multimodal policies. **§1.4.3 convention:** "On hardware, every \(s\) you see in a formula is really an \(o\)", and the cost is "the POMDP tax" (ch01:265-267). **Rig (ch01:270):** the rover sees a sonar sweep + velocities, never its pose. "Debugging a representation problem as a tuning problem costs weeks."
3. **Sparse rewards, long horizons** (§1.4.4): Fig 1.2: "600 steps = 7,200 numbers chosen, against 1 bit of feedback". This is both an exploration problem and a credit-assignment problem (Ch14).
4. **Sample cost and resets** (§1.4.5): PPO eats "tens of millions of simulator steps"; a real arm gives about 100k transitions/h; HIL-SERL hit a 99% intervention rate.
5. **Sim-to-real** (§1.4.6): LeHome zero-shot failed; even the resize path (640→224 vs 640→320→224) mattered (Ch17).
- **Pitfall (ch01:333):** "Treating observations as states ... tuning will not save you."

### Map of the field (§1.5): copy faithfully
- **Four binary distinctions** (ch01:341-347):
  - **Model-free vs model-based:** "Everything here is model-free". LeHome's keypoint head is near an exception (Ch11).
  - **On- vs off-policy** (\(\pi_\theta\) vs \(\pi_\beta\)): on-policy throws data away; off-policy reuses a replay buffer "and pay[s] in extra machinery".
  - **Online vs offline:** this is about robot access, not the math, and is often conflated with the previous axis. HIL-SERL is online **and** off-policy.
  - **RL vs imitation:** imitation is stable but capped by the demonstrator; RL can exceed it but needs a reward and more data.
- **Fig 1.3** (ch01:348-388). x = "where the training data comes from": offline (fixed dataset), off-policy (replayed data), on-policy (fresh rollouts). y = "objective: imitation → return". Orange = imitation, blue = RL, green = hybrid; all model-free. Chips:
  - BC·Ch4: orange, bottom-left.
  - DAgger·Ch16: orange, bottom, toward online.
  - HIL-SERL·Ch7,16: green, middle, "(trains from replay; collects online)".
  - PPO·Ch2-3: blue, top-right.
  - AWR/AWAC·Ch4: blue, high, far left.
  - RECAP·Ch13: green, high, off-policy column.
  - Red dots = PPO in rl-rover and HIL-SERL on the SO-101. The dashed "LeHome route (Ch 4 → 13)" "deliberately avoids the top-right corner".
- **Walk (ch01:390-394):** AWR is "*weighted* behavior cloning, which is the hinge of this book"; AWAC is its online sibling; RECAP uses the advantage "as a conditioning input rather than a sample weight". Ch5-7 = TD3, then SAC, then RLPD. For flow-matching policies "the top-right corner is effectively unreachable". LeHome: 1st of 62 at 79.63% (online round).

---

## CHAPTER 2: Policy gradients

### Score-function / log-derivative trick (§2.1-2.2)
- **Problem:** rewards are floats from `env.step()` with "no graph node connecting \(r_t\) back to \(\theta\)" (ch02:24). Differentiable sims don't help: contact gradients flip "between zero and huge across a knife-edge" (ch02:32).
- **Intuition:** "The one thing \(\theta\) genuinely controls is not the reward. It is *which trajectories you are likely to sample*." (ch02:34). The identity "converts a derivative you cannot compute into an average you can" (ch02:52). Dynamics drop out, so the method is model-free: "This is why policy gradients work on a physical arm at all" (ch02:84).
- **Toy, the book's centerpiece (§2.2.5-2.2.9):** *loaded 3-sided die*, A=$1, B=$2, C=$9, fair start, mean $4. You can't change payouts and can't read them. Each rolled face is pushed **up** by its payout, and the pushes compete because shares sum to one ("tug of war"). 300 rolls give pushes of 100:200:900. One round (×(1+0.05·payout)) gives A .292, B .306 (pushed up yet its share fell), C .403, and the mean goes **$4.00 → $4.53** (ch02:112-129). Die↔equation table (ch02:198-210). *Million-dollar die*: pushes become nearly equal, and centering gives −3, −2, +5 (ch02:214-216). Limits: infinitely many faces, no situations, immediate payout (§2.2.9).
- **KEY (ch02:63):** \[ \nabla_\theta J(\theta) \;=\; \mathbb{E}_{\tau \sim \pi_\theta}\!\big[\, R(\tau)\, \nabla_\theta \log p_\theta(\tau) \,\big]. \] PW (ch02:67): "sample episodes, and nudge the weights toward each one in proportion to the reward it earned." Identity: \(\nabla_\theta\, p_\theta(x) \;=\; p_\theta(x)\, \nabla_\theta \log p_\theta(x)\) (ch02:46).

### REINFORCE and reward-to-go (§2.3)
- **Problem:** "An action cannot cause a reward that was already banked" (ch02:230). Dropping past rewards is exact.
- **Intuition (PW ch02:243):** "make each action more likely in proportion to how well things went afterwards."
- **KEY (ch02:239):** \[ \nabla_\theta J(\theta) \;\approx\; \mathbb{E}_{\tau \sim \pi_\theta}\!\Big[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\; G_t \Big] \] The ≈ is because codebases drop \(\gamma^t\) (≈0.05 by t=300 at γ=0.99), a "deliberate, well-understood approximation" (ch02:234-236).
- **Needs exactly two things (ch02:246):** sample from \(\pi_\theta\), and compute \(\nabla_\theta \log \pi_\theta(a \mid s)\). It does not need a differentiable reward, a model, or a dense reward. Weakness: it pushes all 200 actions of a failed fold down "and waits for averaging" (ch02:248).
- **Pitfalls (ch02:282-284):** the reward need not be differentiable; all-positive returns give dreadful variance; "always detach the advantage or return".

### Baselines and variance (§2.4)
- **Problem:** unbiased but "so noisy that on a real robot it is worthless". "variance reduction, not bias correction, is what makes these methods run" (Fig 2.3).
- **Toy 100/101 (ch02:290-313):** \(g_A=(1.0,-0.4)\), \(g_B=(-0.8,1.2)\), update (9.6, 40.6). The common part (10.05, 40.20) has length ≈41.4; the signal part (−0.45, 0.40) has length ≈0.60, so the noise is **69×** the signal and has mean zero. Cost: 69² ≈ 4,800× episodes, so 100 episodes (<1 h) become 480,000 ≈ **167 days** (ch02:317-319).
- **Analogy (ch02:397):** *grading curve* ("3 points above the class average"). Limit: the curve must not depend on this student's answer (the baseline must be action-independent).
- **Toy bandit (§2.4.5):** softmax, a¹ pays 1, a² pays 0. No baseline: π(a¹) goes to 0.731 or stays put. With b=0.5, both draws give (0.25, −0.25) and π=0.622: same mean, **zero variance**, and it learns from a failure.
- **KEY, the PG theorem (ch02:420):** \[ \nabla_\theta J(\theta) \;\propto\; \mathbb{E}_{s \sim d^{\pi},\, a \sim \pi_\theta}\!\big[ \nabla_\theta \log \pi_\theta(a \mid s)\; Q^{\pi}(s,a) \big] \] Proof that the baseline is free ends in \(b(s)\, \nabla_\theta 1 = 0\) (ch02:403-411, a "control variate"). With b=V the weight \(G_t-V(s_t)\) is a one-sample advantage (ch02:415). Damped \(\alpha V\) preview (ch02:427).
- **Jargon (ch02:462):** VPG = REINFORCE + learned baseline, "the thing PPO improves on".

### Actor-critic (§2.5)
- **Intuition:** the critic \(V_\phi\) (own params φ) learns the baseline by regression to \(G_t\), or **bootstraps** toward \(r_t + \gamma V_\phi(s_{t+1})\). The actor \(\pi_\theta\) uses \(\hat{A}_t\). MC \(G_t - V\) (unbiased, noisy) vs TD \(\delta_t\) (quiet, biased); GAE sits between (ch02:467-469).
- **Knobs (ch02:471):** per-batch advantage normalization; entropy bonus, "In Stable-Baselines3 that is `ent_coef`". Pseudocode (ch02:473-481): `-(logp * adv.detach()).mean()` + 0.5·critic loss.
- **Bridge (ch02:542):** reused data is from \(\pi_{\theta_{old}}\), which needs \(\rho_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{old}}(a_t \mid s_t)\) (Ch3). The on-policy family is "cheap in a simulator ... brutal on one physical arm".
- **Library (rig ch02:545):** SB3 `ActorCriticPolicy` = diagonal-Gaussian actor + value head, "separate MLPs by default". `evaluate_actions()` → `distribution.log_prob(actions)`; `ppo.py`: `ratio = th.exp(log_prob - old_log_prob)`.

### The hidden requirement: log π must be computable (§2.6)
- Every estimator contains \(\nabla_\theta \log \pi_\theta(a \mid s)\). Gaussian/softmax make it "so cheaply ... that it becomes invisible" (Gaussian code ch02:554-560).
- Diffusion/flow chunk policies learn a denoiser or velocity field: "No line of code in such a model computes \(\log \pi_\theta(a_{t:t+H} \mid o)\)" (ch02:564).
- **Keep the nuance (ch02:566):** "unavailable in practice", not impossible. Divergence integration and DPPO/Flow-GRPO exist but are "expensive, high-variance". Ch5's actor-critic needs a differentiable sampler instead (§5.5.5).
- **Second obstacle (ch02:568):** pushing mass away from bad actions knocks a generative policy off its manifold (Ch12).
- **Thesis (ch02:570):** "The estimator is disposable. The advantage is not." The advantage reappears in Ch4, 13, 14, and 15.
- **LeHome (ch02:572):** "PPO was off the table from the first day". Advantages come from \(\hat{p}_{succ}\) + GAE + \(\alpha V\).

---

## CHAPTER 3: Trust regions, PPO, GAE

### Step size and collapse (§3.1)
- **Problem:** Ch2 gives "a direction, not a step size" (ch03:4). "The data *is* the policy" (ch03:16). "controlling how far each update moves the policy *is* the algorithm" (ch03:32).
- **Analogy:** *self-hosting compiler* (bugs compound). Limit: no known-good binary; "no diff, no stack trace" (ch03:18-20).
- **Collapse signature (ch03:24):** approx KL spikes 10× **first**; entropy cliff-drops or blows up; value loss explodes; `ep_rew_mean` hits the floor. Often unrecoverable: near-goal states vanish from batches, and the rover "spins near the spawn point" (§3.1.3).

### Importance ratio and surrogate (§3.2)
- **Problem:** one step per batch is wasteful, and 10 naive steps average over the wrong distribution. Rover toy (ch03:44): mean 0.30, σ 0.10, stored action 0.36; after drift the mean is 0.16 and the action sits 2σ out. "Set `n_epochs=10` on rl-rover ... with clipping turned off": reward climbs 2-3 rollouts, then floors.
- **Numbers:** old 0.20 → new 0.30 gives ρ=1.5; new 0.10 gives 0.5 (ch03:54).
- **Ratio (ch03:50):** \[ \rho_t(\theta) \;=\; \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}, \] computed in log-space (ch03:62). **KEY (ch03:69):** \[ L(\theta) \;=\; \mathbb{E}_t\!\left[\, \rho_t(\theta)\, \hat{A}_t \,\right] \] At θ_old its gradient is Ch2's: "PPO's first gradient step on a fresh batch and REINFORCE-with-a-baseline's step are the same step" (ch03:76).
- **"The lie" (ch03:78-82):** the ratio corrects the *actions*, not the visited *states* (A/B-test analogy). "the further \(\rho_t\) strays from 1, the bigger the lie".

### TRPO (§3.3)
- Maximize L subject to average KL < e.g. **0.01**; this gives a provable lower bound, "more than PPO can claim" (ch03:88-90).
- **KL (ch03:94):** \(D_{KL}(p \,\|\, q) = \mathbb{E}_{x \sim p}[\log p(x) - \log q(x)]\), "*how surprised is the old policy by the new one?*" Asymmetric; "KL measures behavior, not parameters" (ch03:96).
- **Why nobody runs it (ch03:100-102):** Fisher-vector products, conjugate gradient, backtracking. Its legacy is the framing.

### PPO clipped surrogate (§3.4)
- **Problem/idea:** "instead of forbidding large steps, what if we stop *paying* for them?" (ch03:108).
- **KEY (ch03:111):** \[ L^{\mathrm{CLIP}}(\theta) \;=\; \mathbb{E}_t\!\left[\, \min\!\Big( \rho_t(\theta)\, \hat{A}_t,\;\; \mathrm{clip}\big(\rho_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\, \hat{A}_t \Big) \right] \] The min takes whichever is "*worse* for us"; ε is "typically 0.1 to 0.3" (PW ch03:115).
- **How clipping works:**
  - **A>0** (§3.4.2): the objective is flat past 1+ε, so the gradient is zero. "With \(\epsilon = 0.2\): raise it by 20%, then stop."
  - **A<0** (§3.4.3): flat below 1−ε. If ρ rises on a bad action, it is "punished at full strength, with no ceiling" (ch03:130).
  - **Asymmetry (§3.4.4):** "The incentive to improve is capped; the penalty for getting worse is not". This is why it is called "pessimistic" (Fig 3.1).
- **Pitfall (ch03:136):** "an incentive structure, not a constraint". A high lr or many epochs can still escape the window, so monitor KL.
- **Full loss (ch03:180):** \[ L^{\mathrm{PPO}}(\theta,\phi) \;=\; -\,L^{\mathrm{CLIP}}(\theta) \;+\; c_v\, \mathbb{E}_t\!\left[\big(V_\phi(s_t) - \hat{G}_t\big)^2\right] \;-\; c_e\, \mathbb{E}_t\!\left[\mathcal{H}\big(\pi_\theta(\cdot \mid s_t)\big)\right] \] \(c_v, c_e\) "commonly 0.5 and 0.01". \(\hat{G}_t = \hat{A}_t + V(s_t)\) is SB3's `rollout_buffer.returns` (ch03:187).
- **Code (ch03:189-205):** n_envs=8, n_steps=2048 (16,384 steps), 4 epochs, minibatch 512, `rho = exp(logp - logp_old)`.
- **Why it won (ch03:207):** first-order, "roughly a dozen lines on top of an actor-critic", robust, scales with envs. **Bridge (ch03:209):** it needs an exact differentiable log π, which flow-matching VLAs lack (Ch10, Ch12).
- **Jargon (ch03:212):** clip fraction, `approx_kl`, explained variance \(1 - \mathrm{Var}(\hat{G}-V)/\mathrm{Var}(\hat{G})\), adaptive KL penalty \(\beta_{KL}\) ("Rarely used today").

### MC vs TD vs GAE, λ (§3.5)
- **Problem:** "The clipped objective consumes \(\hat{A}_t\) and does nothing to check it" (ch03:217).
- **MC (§3.5.1):** \(G_t - V(s_t)\), unbiased. Rover: the same first action scores +180 (clear lane) vs −20 (detour). Variance grows with episode length.
- **TD (§3.5.2):** \(\delta_t\), low variance, biased. A young critic gives δ = 0 + 0.99×0.01 − 0.02 = **−0.01** for a genuinely good turn: "the sign stays wrong". Analogy: stopwatch vs cached profiler model; limit: the critic is trained on the returns it estimates (ch03:235).
- **KEY (ch03:242):** \[ \hat{A}_t^{\mathrm{GAE}(\gamma,\lambda)} \;=\; \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}, \qquad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t). \] λ=0 is TD; λ=1 is \(G_t - V(s_t)\). λ≈0.95 means "trust the real rewards for roughly the next twenty steps, then hand off to the critic". It is computed as a backward pass \(\hat{A}_t = \delta_t + \gamma\lambda \hat{A}_{t+1}\) (ch03:249).
- **γ vs λ (§3.5.4), must keep:** γ defines the *problem* (it changes the optimal policy); λ is *estimator only* (it changes noise). "young critic or sparse reward, push it up".
- **Toy (§3.5.5):** γ=0.9, r=(0,0,1), V=(0.5,0.6,0.7,0), so δ=(0.04, 0.03, 0.30). Â₀ is 0.04 at λ=0, **0.285** at λ=0.95 (7.125×), and 0.31 = 0.81−0.5 at λ=1.
- **Part III (ch03:8, 397):** §3.5 "carries all the way to the LeHome capstone". LeHome runs GAE over checkpoint rewards with \(\hat{p}_{succ}\) as V and a damped αV: "The estimator outlived the algorithm that made it famous."

### PPO on the rover (§3.6)
- **Start config (ch03:374):** 8 envs × 2048 = **16,384** batch, **4 epochs**, γ=0.99, λ=0.95, ε=0.2, ≈**5M** steps, "numbers to start from, not numbers to tune first".
- **Four curves (§3.6.2):**
  - `ep_rew_mean`: "If it is going up, resist the urge to fix things."
  - KL **0.01-0.03** and clip fraction **0.1-0.3** are healthy. Clip fraction ≈0 means the lr is timid or training converged. KL spike + clip fraction **>0.4** means lower the lr or cut epochs.
  - Value loss falls, then tracks reward; if not, check explained variance.
  - Entropy decays smoothly. A cliff in the first **10%** means raise the entropy coefficient; rising entropy means a broken advantage.
- **SB3 (rig ch03:389):** knobs `n_envs, n_steps, n_epochs, clip_range, gae_lambda, ent_coef`; curves `approx_kl, clip_fraction, entropy_loss, value_loss, explained_variance`. Early entropy collapse means poor sim-to-real. hil-serl is off-policy, so it has no clip_fraction.
- **Pitfalls (ch03:393):** skip advantage normalization and the effective lr drifts. Rewards ×100 → value loss ×10,000; then rescale or lower \(c_v\).
- **WRITER CAUTION (checked outside the book):** 4 epochs / minibatch 512 / \(c_e\)=0.01 are **not SB3 defaults**. SB3 2.9.0 (rl-rover venv `stable_baselines3/ppo/ppo.py`) defaults: `n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, learning_rate=3e-4, target_kl=None`. The reader's `/mnt/Storage/projects/rl-rover/train_rover.py:9-14` ran `n_envs=8`, `PPO("MlpPolicy", ...)` with all defaults, and 5M steps, so 10 epochs with clipping on. Label the book's numbers "the book's suggested start", not "SB3 defaults".

---

## Section map
**Ch1:** 1.1 From supervised learning to decisions; 1.1.1 The obvious thing to try, and where it breaks; 1.1.2 An analogy, and its limit; 1.2 The MDP, built piece by piece; 1.2.1 The five pieces; 1.2.2 The Markov property, and a shirt that violates it; 1.2.3 Returns: why we discount, and by how much; 1.2.4 Worked example: returns by hand; 1.3 Policies and value functions; 1.3.1 Value, action-value, advantage; 1.4 Why robot RL is hard; 1.4.1 Continuous, high-dimensional spaces; 1.4.2 Partial observability; 1.4.3 Which letter, s or o? The book's convention; 1.4.4 Sparse rewards over long horizons; 1.4.5 Sample cost and resets; 1.4.6 The sim-to-real gap; 1.5 A map of the field.

**Ch2:** 2.1 The problem: the reward comes from the world; 2.1.1 What we want; 2.1.2 The obvious thing to try; 2.1.3 Why it fails, concretely; 2.2 The score-function trick, in slow motion; 2.2.1 The identity everything rests on; 2.2.2 Why that identity is worth anything; 2.2.3 The derivation, one step at a time; 2.2.4 The moment the dynamics disappear; 2.2.5 The loaded die: the whole method in one object; 2.2.6 The move, and the objection you should have; 2.2.7 Watching the average go up, in numbers; 2.2.8 Reading the analogy back into the equation; 2.2.9 Where the die breaks down; 2.3 REINFORCE and reward-to-go; 2.4 Variance, and why the naive version is unusable; 2.4.1 The 100/101 problem, worked out; 2.4.2 What that costs on real hardware; 2.4.3 The fix: subtract a baseline; 2.4.4 Why subtracting it is free; 2.4.5 A second worked example: one REINFORCE update by hand; 2.5 Actor-critic in one page; 2.6 The hidden requirement, and the bridge to Part III.

**Ch3:** 3.1 Why step size is the whole game; 3.1.1 Supervised learning forgives; reinforcement learning does not; 3.1.2 What a collapse actually looks like; 3.1.3 Why it is often unrecoverable; 3.2 Reusing a batch: importance sampling from scratch; 3.2.1 What we want, and the obvious thing to try; 3.2.2 The fix: reweight by how much more likely the new policy is; 3.2.3 The surrogate objective and the lie it tells; 3.3 TRPO in one section; 3.3.1 The constrained problem; 3.3.2 KL divergence in plain words; 3.3.3 Why almost nobody runs TRPO; 3.4 PPO: clip the surrogate; 3.4.1 The clipped objective; 3.4.2 Case one: the advantage was positive; 3.4.3 Case two: the advantage was negative; 3.4.4 The asymmetry is the entire point; 3.4.5 The full loss, and one iteration of code; 3.5 Advantage estimation: from Monte Carlo to TD to GAE; 3.5.1 Monte Carlo: unbiased and nearly unusable; 3.5.2 TD: low variance and wrong; 3.5.3 The dial between them; 3.5.4 γ and λ are not the same knob; 3.5.5 Worked example: three estimators, one three-step episode; 3.6 PPO in practice on the rover; 3.6.1 A configuration to start from; 3.6.2 The four curves.

## Notation used (frontmatter.html:101-107, 117)
- \(s, o, a\); \(t\); \(a_{t:t+H}\) (preview only)
- \(\pi_\theta, \pi_\beta, \pi_{\theta_{old}}\)
- \(\tau, r_t, \gamma, G_t=\sum_k \gamma^k r_{t+k}\)
- \(V^\pi, Q^\pi, A^\pi = Q^\pi - V^\pi, \hat{A}_t\)
- \(\delta_t\) (TD residual), \(\lambda\) (GAE)
- \(J(\theta), \rho_t(\theta), \epsilon\)
- \(\mathcal{H}\) (entropy, Ch3)
- Chapter-local symbols (not in the table): \(R(\tau), p_\theta(\tau), b(s), d^\pi, V_\phi\)/φ, \(c_v, c_e, \hat{G}_t, L^{\mathrm{CLIP}}, L^{\mathrm{PPO}}, D_{KL}, \beta_{KL}\).
- Overloads: β (AWR vs \(\pi_\beta\)); α (damped baseline here, SAC temperature in Ch6); \(\rho_t\) vs Ch6's \(\rho_\pi\); H = chunk length, not horizon (ch01:182). Nit: Ch1 writes γ∈[0,1) (ch01:91) and Ch2 writes [0,1] (ch02:18).
