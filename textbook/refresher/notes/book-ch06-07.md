# Writer notes: Field Guide Ch6 (SAC) + Ch7 (RLPD), App B E3–E4c, rig digest

Cites: C6 = `chapters/ch06-sac.html`, C7 = `chapters/ch07-rlpd.html`, B = `chapters/appB-experiments.html`, DG = `research/hil-serl-rig-digest.md` (all :line). ★ = the equation that matters most.

Thesis lines: SAC makes "randomness part of what the agent is paid for... inside the return itself" (C6:6). RLPD = SAC plus "a sampling rule, two regularizers for the critic, and a ratio"; it "uses your demonstrations without ever imitating them" (C7:8-10).

### Deterministic actor's cost  (§6.1, C6:12-44)
- **Problem:** TD3 explores with outside noise N(0, 0.1), same in every state, and its actor commits 100% to the argmax.
- **Intuition:** want a policy "random where it does not yet know what to do and decisive where it does" (§6.1.1). A stochastic actor that only climbs Q collapses: "Randomness is never free under this objective" (§6.1.4).
- **Toys:** noise of 0.1 = 2 mm (x/y), 0.8 mm (z) per step: useless 20 cm away, harmful above a 3 cm cube (§6.1.2). Left approach 0.80 vs right 0.82 with critic errors of a few hundredths: the actor goes 100% right and flip-flops; Boltzmann at α=0.05 gives 60/40 (§6.1.3). On Q(a)=−(a−3)², the gradient wrt σ is −2σ, so σ→0 (§6.1.4).
- **Eq:** `\mathbb{E}_{a \sim \mathcal{N}(\mu, \sigma^2)}\big[Q(a)\big] \;=\; -\big[(\mu - 3)^2 + \sigma^2\big]`
- **Bridge:** the objective must pay for randomness.

### Max-entropy objective, temperature α  (§6.2, C6:46-127)
- **Problem:** the collapse above. PPO's bonus (c_e≈0.01) pays only at the batch's current states.
- **Intuition:** "Collect reward, and at every step also collect α times how random the policy is in the state you are in"; α = "the price of one nat in reward units" (§6.2.2). It pays "for reaching states where it can stay random" (§6.2.4). Room = slack (gripper centred over the cube); corridor = knife edge.
- **Coin toy (§6.2.1):** fair coin ln2 = 0.693 nats; 0.9/0.1 coin 0.325; always-heads 0; fair 3-way 1.099. Gaussian: σ=1 → 1.419; σ=0.1 → −0.884 (negative; crosses 0 at σ=0.242). Halving σ always costs 0.693.
- **σ\* toy (§6.2.3):** σ\*=√(α/2): α=2→1, 0.5→0.5, 0.02→0.1. Rewards ×10 turns α=0.5 into σ=0.158. Analogy: an exchange rate (breaks: you set it, in task-specific reward units).
- **Corridor/room (§6.2.4), α=0.1:** plain reward makes a tie (both 1). Room = 1.110; corridor's best mix = 1.00001. Max-ent prefers the room by 0.110; a PPO-style bonus by only ~0.0001.
- **Eq:** ★ `J(\pi) \;=\; \sum_{t} \mathbb{E}_{(s_t, a_t) \sim \rho_\pi}\Big[\, r(s_t, a_t) \;+\; \alpha\, \mathcal{H}\big(\pi(\cdot \mid s_t)\big) \Big]`. ρ_π = state-action distribution of running π; α→0 recovers Ch1. Entropy `\mathcal{H}(\pi) \;=\; \mathbb{E}_{a \sim \pi}\big[-\log \pi(a)\big]`.
- **Knobs/pitfalls:** α too high → "fails to exploit the reward signal"; too low → "poor local minima" (§6.6.1). Continuous entropy depends on units; only differences carry meaning.
- **Bridge:** "multiple modes of near-optimal behavior" is tested in §6.4/§7.5.
- **Libs:** SB3 PPO's `ent_coef` = c_e; SB3 SAC's `ent_coef` = α. "Same name, different job" (§6.2.4).

### Soft Bellman backup  (§6.3, C6:129-198)
- **Problem:** Ch5's target counts reward only, so it can't value the room above the corridor.
- **Intuition:** reward + discounted soft value of s' (Q − α log π at one fresh sample). Still off-policy: π enters only at s' (§6.3.2). The surprise of one sample is an unbiased entropy estimate (§6.3.3). "A narrow policy at s' means little future randomness, and the soft value charges for it."
- **Toy (§6.3.4):** γ=0.97, α=0.2, next-state policy N(0.3, 0.2²), z=0.5 → log π=0.5655; min of target critics 0.58 → y=0.4529 (hard target 0.5626). Widen σ to 0.5 → y=0.6307.
- **Eq:** ★ `y \;=\; r \;+\; \gamma\,(1-d)\,\Big(\, \min_{j=1,2}\, Q_{\bar\phi_j}(s', a') \;-\; \alpha \log \pi_\theta(a' \mid s') \Big)`, a' drawn fresh from the current actor.
- **Pitfalls:** it must be a minus; RLPD's pseudocode prints a plus (§7.3.1). There is no target actor. The V-network was dropped in SAC v2.
- **Rig:** the same target; `use_backup_entropy: true` (LeRobot default; official HIL-SERL turns it off).

### Policy step: projection onto exp(Q/α); tie to AWR  (§6.4, C6:200-473)
- **Problem:** Z(s) is intractable for continuous actions, and Ch4's forward KL would need π_β's density and Z.
- **Intuition:** "The best policy under the soft objective tries every action, in proportion to the exponential of its soft value" (§6.4.1). **"At one state, an entropy term is a KL leash to the uniform distribution"** (§6.4.2). "Let the actor propose an action, ask the critics what it is worth, and prefer actions that are valuable and not too predictable" (§6.4.3). §6.4.5: AWR's target contains data, so it is fitted from data with no log π. SAC's contains none, so it must propose and score, and that needs log π.
- **Toy:** Ch4's SO-101 toy, Q=(−1, 0, +2), α=1 → **4.2/11.4/84.4%**, identical to AWR at β=1. V=2.170 beats greedy (2.000) and uniform (1.432). α=5 → 24.7/30.2/45.1%; α=0.5 → 98.0% on a3. Pathwise toy (§6.4.4): σ settles at √(α/2)=0.5. Fig 6.1: two-hump target (40/60); the reverse-KL Gaussian sits on one hump, while a forward-KL fit would put its mean in the valley.
- **Eqs:** ★ `\pi^*(a \mid s) \;=\; \frac{\exp\!\big(Q(s,a)/\alpha\big)}{Z(s)}`. Actor loss: `J_\pi(\theta) \;=\; \mathbb{E}_{s \sim \mathcal{D},\; z \sim \mathcal{N}(0, I)}\Big[\, \alpha \log \pi_\theta\big(a_\theta(s, z) \mid s\big) \;-\; \min_{j=1,2} Q_{\phi_j}\big(s,\, a_\theta(s, z)\big) \Big]`.
- **Knobs:** α is the same kind of temperature as AWR's β. The actor climbs the *min* of the critics (RLPD's climbs the mean).
- **Pitfalls:** the reverse KL is mode-seeking, "content to sit on one peak". It trusts the critic at untried actions, which is safe only online.
- **Bridge:** Ch8 starts from the one-hump gap. The shopping list (own samples, exact log π, differentiable sampler) is §7.5's bill. AWR tolerates any policy class, which Part III relies on.

### tanh squash + log-prob correction  (§6.5, C6:475-634)
- **Problem:** actions must lie in (−1,1). A clip (mean 0.8, σ 0.5) sends 34.5% of actions as exactly 1.0, with zero gradient and no meaningful log-prob (§6.5.1).
- **Intuition:** the log-prob is the Gaussian's at the raw draw "plus a correction for how much the squash compressed that draw". The squash only compresses, so the correction only raises density.
- **Toy (§6.5.3):** at ã=2 the squeeze is 14.2× and adds 2.650 nats. σ=1 already gives two humps near ±0.96. Analogy: a Mercator map (breaks: the policy can profit from misread distortion).
- **Gaming table (§6.5.4), σ=5:** the code believes 3.028 nats; the truth is −3.694, with **71%** of actions within 5% of a rail: "bang-bang control... dressed up as exploration". The true maximum is ≈0.684 nats per dimension (cf. ln2).
- **Eq:** ★ `\log \pi_\theta(a \mid s) \;=\; \sum_{i=1}^{|\mathcal{A}|} \Big[\, \log \mathcal{N}\big(\tilde a_i;\; \mu_{\theta,i}(s),\; \sigma_{\theta,i}(s)^2\big) \;-\; \log\big(1 - \tanh^2 \tilde a_i\big) \Big]`; stable form `2\big(\log 2 - \tilde a - \mathrm{softplus}(-2\tilde a)\big)`.
- **Pitfalls:** without the correction, α slides to 0. Rescaled actions need the scale inside the correction. atanh(±1) is infinite, so clip logged actions before any log π.
- **Libs:** PyTorch `TanhTransform` and Spinning Up use softplus; SB3 and CleanRL add 1e-6 (caps the correction at 13.8 nats). SB3 clamps log σ to [−20,2]; CleanRL to [−5,2]. Rig: σ ∈ [1e-5, 5]; `use_tanh_squash` is a dead flag. Lab 4 §L4.13: `lab4_sac.py --no-tanh-correction`.

### Automatic α  (§6.6, C6:636-707)
- **Problem:** fixed α is quoted in reward units. SAC v1 tuned a per-environment "reward scale" (5/20/10), "the only hyperparameter that requires tuning". The rover pays ±100 and the arm 0/1: a factor of 100.
- **Intuition:** "Lower the price of entropy when the policy is more random than you asked for, and raise it when the policy is less random." Fix an entropy floor and let the price float (dual gradient descent). Thermostat analogy (setpoint H_targ, heater α; breaks: noisy, laggy, the setpoint can be unreachable).
- **Toy (§6.6.3):** H_targ=−1, α₀=1, step 0.5: α goes 0.497 → 0.333 → 0.427 (the actor overshot to −1.5).
- **Eq:** ★ `J(\alpha) \;=\; \mathbb{E}_{s \sim \mathcal{D},\; a \sim \pi_\theta(\cdot \mid s)}\Big[\, -\alpha \log\pi_\theta(a \mid s) \;-\; \alpha\,\mathcal{H}_{\text{targ}} \Big], \qquad \frac{\partial J}{\partial \alpha} \;=\; \mathcal{H}(\pi_\theta) - \mathcal{H}_{\text{targ}}`
- **Knobs:** H_targ −|A| (SAC v2) or −|A|/2 (RLPD, LeRobot). α₀=1.0 (SB3 `"auto"`, CleanRL, LeRobot, RLPD); 0.01 in SERL/HIL-SERL. Step size 3e-4 (CleanRL 1e-3). Every library steps log α.
- **Pitfalls:** a target above 0.693·|A| can never be met, so α grows without limit. Detach log π inside the α loss.
- **Rover:** H_targ −2 (SAC rule) or −1 (RLPD rule).

### SAC assembled  (§6.7, C6:709-822)
- **Loop (§6.7.1):** collect with `actor.rsample` and store `terminated` only. Per batch of 256: α step → soft target from a fresh a' → MSE for both critics → actor `(alpha*logp - min Q)` → Polyak 0.005 on the critics. log π appears 3×.
- **Not TD3 + bonus (§6.7.2):** fresh stochastic a'; actor climbs the min of both critics; actor updated every step; learned noise instead of outside noise; a soft value; gradient through a sample.
- **Defaults (§6.7.3), SAC v2 / SB3 2.9.0 / CleanRL:** lr 3e-4 (CleanRL: critics and α 1e-3); batch 256; buffer 1e6; γ 0.99; τ 0.005; 1 update/step (CleanRL: actor every 2nd step, twice); [256,256] ReLU; H_targ −|A|; α₀ 1.0; warm-up —/100/5,000.
- **Watch (§6.7.4):** α (`train/ent_coef`, `losses/alpha`); entropy vs target (log it yourself); critic vs the realised *soft* return. On the rig the entropy terms are ~5% of a step-20 success's return and a third of a step-60 one, so a critic that matches the plain return is overestimating. Evaluate with tanh(μ); the rig's evaluation is stochastic.
- **Real robots (§6.7.5-6):** Minitaur needed 160k steps (~2 h), the valve hand 300k (~20 h from images). At 5–7 steps/s, 160k steps on the arm = **6.3–8.9 h**.
- **Bridge:** SAC has no special place for demos and makes 1 update per step → Ch7.

### Symmetric sampling  (§7.1, C7:14-96)
- **Problem:** buffer init dilutes the demos: share = 1,913/(1,913+N_on) (§7.1.2). Sparse reward means the demos hold most of the successes.
- **Intuition:** "Half of every batch is your prior data." No BC term; demo actions reach only the critic. The paper calls it "agnostic to the quality of the data".
- **Toy:** demo frames per 256 batch: 128 at 1,913 online steps, **41 (16%)** at 10k, **8.5 (3.3%)** at 55,824 (the whole lift run). Analogy: a study plan, half worked examples and half your own attempts (breaks: the data can be mediocre and is never copied).
- **Eq:** `\mathcal{B} \;=\; 128 \text{ transitions from } \mathcal{D}_{\text{on}} \;+\; 128 \text{ from } \mathcal{D}_{\text{off}}`
- **Knobs:** RLPD "is not very sensitive" to the 50% share. 100% offline is worse: "RLPD is not an offline method".
- **Pitfalls:** on plain SAC alone it "does not yield strong performance". It "does not work by simply increasing the reward density in a batch".
- **Rover:** Lab 2's dataset, 182,658 transitions from 500 episodes. Add 10k online and the online share is 5.2%: dilution the other way.

### UTD ratio  (§7.2.1, C7:102-110)
- **Problem:** robot steps are expensive and gradients cheap, so squeeze each transition harder.
- **What breaks:** the first 1,000 steps at UTD 20 reuse each transition ~5,000× (256× at UTD 1). Overestimation, then "possible divergence when the critic is trying to catch up with a constantly increasing value". REDQ: SAC "becomes much worse at 20". Primacy bias: 100k updates on 100 transitions and SAC is "unable to recover".
- **Knobs:** RLPD uses 20, counting critic updates only. **Pitfall:** high UTD from step one with no regularizer → "complete divergence".

### LayerNorm  (§7.2.2, C7:112-143)
- **Problem:** a ReLU critic extrapolates linearly: −0.10/−1.08/−11.0/−110.6 at input scales 1/10/100/1000.
- **Intuition:** "Rescale the last hidden layer to a fixed length, and the critic's output can never exceed a fixed number, however strange its input." Analogy: a microphone's automatic gain control.
- **Toy:** LN(1,2,3) = LN(10,20,30) = (−1.2247, 0, 1.2247). With LN the same network gives −0.30/−0.22/−0.21/−0.21.
- **Eq:** `|Q| \;=\; \big|\, w \cdot \mathrm{relu}\big(\mathrm{LN}(h)\big) \big| \;\le\; \lVert w \rVert\,\sqrt{n}`
- **Pitfalls:** it does "not explicitly constrain the policy"; "bounded and wrong is still wrong". Evidence: "crucial" on Adroit; "may be required for learning on real robots" at one update per step.

### Critic ensemble, random subset  (§7.2.3, C7:145-167)
- **Problem:** high-UTD errors are uneven ("highly non-uniform"). A min over all 10 critics is too pessimistic: the min of 2 sits 0.564σ_err below the truth, the min of 10 sits 1.539σ_err below.
- **Intuition:** M=2 sets the pessimism; N_Q=10 gives the actor a smoother mean to climb. Analogy: ask 2 of 10 judges at random and record the lower score (breaks: the critics are correlated).
- **Knobs:** M=1 is one random critic (not the mean), "crucial" on the hardest AntMaze. Cost: 10 × UTD 20 = 200 critic updates per step. DroQ (2 critics + dropout + LN) is the cheaper option.
- **Evidence:** "Ensembling is the strongest form of regularization." REDQ reached Hopper 3,500 in 116k samples vs SAC's 933k.

### RLPD assembled + evidence  (§7.3, C7:169-213)
- **Eq:** ★ `y \;=\; r + \gamma(1-d)\Big(\min_{j \in \mathcal{M}} Q_{\bar\phi_j}(s', a') \;-\; \alpha\log\pi_\theta(a' \mid s') \cdot \mathbb{1}[\text{backup}]\Big)`; actor `J_\pi(\theta) \;=\; \mathbb{E}_{s \sim \mathcal{B},\; a \sim \pi_\theta}\Big[\, \alpha\log\pi_\theta(a \mid s) \;-\; \frac{1}{N_Q}\sum_{j=1}^{N_Q} Q_{\phi_j}(s, a) \Big]`.
- **Knobs:** UTD 20; entropy backup per task (recommended start "Remove entropy"); H_targ −|A|/2; α₀ 1.0; γ 0.99; 5,000 random warm-up actions. Backup off keeps only the bonus and loses the corridor-and-room effect.
- **Pitfalls:** two misprints in the paper's pseudocode: the entropy sign, and the Polyak weight placed on the old copy.
- **Evidence:** "2.5×" is the best case (Sparse Adroit Door), not an average. Matches offline-pretrained methods in "just 10k online samples". Walk in the Park (§7.3.2): an A1 quadruped learned to walk in <20k samples (~20 min wall clock) at UTD 20, after JIT compilation (2,400 critic updates/s).

### Your rig is RLPD plus a human  (§7.4, C7:215-342)
- **Verdict:** symmetric sampling at **full** strength; regularized critic **partly** (LN, but 2 critics); high UTD **barely** (~2 vs 20). The rig's actor climbs the min; HIL-SERL's and RLPD's climb the mean. Entropy backup: rig on, HIL-SERL off.
- **UTD correction (§7.4.2):** "effective UTD 0.78" was the *actor* ratio. Wall clock gives **~2 critic + 1 actor update per collected transition** (1.83–2.89). RLPD's 20 would need 8–12× the learner's wall-clock rate.
- **HIL-SERL (§7.4.3):** 2 critics, plain min (the 10-critic ensemble is SERL's), `backup_entropy=False`.
- **Demo eviction (§7.4.4):** see Rig facts. Feedback loop: overall success read 90% while autonomous success was 0 → Ch16's intervention-rate metric.

### The bill → Part III  (§7.5, C7:344-366)
- **Three demands:** (1) an exact log π at the policy's own samples (target, actor, temperature); (2) a differentiable sampler `a = \tanh\big(\mu_\theta(s) + \sigma_\theta(s) \odot z\big)`; (3) actions in a box with log π still exact, one action per step.
- Normalizing flows still fit SAC. Flow matching does not: its log π is "an integral of a divergence along the whole sampling path" (§10.6). Chunks (LeHome 30×12 = a 360-dim action) would make it a different algorithm. AWR needed none of the three. Ch8: a Gaussian fitted to demos by imitation averages between the humps.

## Appendix B rungs
- **E3 PPO forensics** (B:42-44, ~5 h): read `approx_kl`/`clip_fraction`/`entropy_loss`/`value_loss`. Break it with `clip_range=10` (collapse) and `gae_lambda=0.0` (early starvation). Recompute Â at λ∈{0, 0.95}; 3–5 seeds. Gate: diagnose a broken PPO from curves alone.
- **E4 AWR on logged data** (B:48-57, Lab 2, ~7 h): 500 episodes from a mediocre `ppo_rover_v0*`; BC vs `w_i \;=\; \exp\!\left(\frac{\hat{A}_i}{\beta}\right)` with weights clipped at 20; 100 evaluation episodes each. Expected: weighted beats BC; β→0 shows dead data.
- **E4b SAC from scratch** (B:59-65, Lab 4, ~12 h): H_targ −2; forensics with one critic and with no tanh correction. Results (3 seeds): **54%** success at 300k steps. One critic reads 51–73 *above* the soft return; two critics read 10–29 *below*. Without the correction, >90% of wheel commands land beyond ±0.99 and α → 0.
- **E4c RLPD with logged data** (B:67-73, Lab 5, ~15 h): 50/50 sampling, LN, 10 critics with a random pair, H_targ −1. Variants: no data / uniform buffer / LN off; d from terminated only (263 terminated / 237 truncated). Results: the data bought a head start. At UTD 1 the gap closed by 50k; at UTD 10 the no-data run stayed behind. UTD 10 vs 1 with data = 5.6× compute for early points only. The uniform buffer starved the agent's own transitions. LN off: no divergence.

## Rig facts (research/hil-serl-rig-digest.md)
- **Algorithm:** LeRobot `"sac"` with policy `"gaussian_actor"`; a tanh-Gaussian over 3 end-effector deltas; stochastic in evaluation too (DG:58-87).
- **Critics:** 2 heads, min of both, LayerNorm + SiLU; the actor uses the min; target heads share the encoder (DG:105-118). γ 0.97, entropy backup on (DG:122-134).
- **Temperature:** α₀ 0.01, target −2.0 (counts the gripper), α ≈ 1.04e-3 at step 48,000 (DG:135-138, 330-341).
- **UTD:** `utd_ratio: 2` = critic steps per `update()` call; batch 256; grad clip 10 (DG:149-158). Delivered 1.83–2.89 per transition (DG:306-321).
- **Buffers:** 128 online + 128 offline (DG:158, 192). The lift run ran with an offline ring of **3,000** (the resume reloaded the checkpoint's config), so the last session's 5,745 interventions evicted all 1,913 demo frames (DG:207-218).
- **Reward source:** the operator's Y button; no classifier; 100-step limit (DG:256-265).
- **Interventions:** written to both buffers; the stored action is the executed one (DG:193-194).
- **Gripper:** 3-way Double-DQN critic, greedy (DG:169-184).
- **Outcome:** 63 low-input episodes, 39 successes (**62%**); 55,824 steps over 6 sessions; training-buffer numbers (DG:353-358).

## Section map
**Ch6:** 6.1 What a deterministic actor costs (.1 What we want; .2 Noise from outside; .3 One peak, fully committed; .4 The obvious repair collapses) · 6.2 Max-entropy objective (.1 Entropy by hand; .2 The objective; .3 What α buys; .4 A bonus is not an objective) · 6.3 Soft Bellman backup (.1 Critic that counts future entropy; .2 Soft value, soft Q; .3 One-sample entropy; .4 Soft target by hand) · 6.4 Projecting onto exp(Q/α) (.1 Best policy for one state; .2 Computed before (AWR); .3 The direction Ch4 could not use; .4 Pathwise gradient; .5 SAC vs AWR) · 6.5 tanh and its correction (.1 The clip; .2 tanh and density; .3 Where probability piles up; .4 Actor games the entropy; .5 Without overflow) · 6.6 Choosing α (.1 Why fixed α fails; .2 Constrain entropy, float the price; .3 Three steps; .4 Which target, which start) · 6.7 SAC assembled (.1 Algorithm; .2 Not TD3 + bonus; .3 Hyperparameters; .4 What to watch; .5 Real robots; .6 Cost on your arm).
**Ch7:** 7.1 Prior data in the online loop (.1 Demos that keep mattering; .2 Put demos in the buffer; .3 Symmetric sampling) · 7.2 UTD ratio and what breaks (.1 More gradient steps; .2 LayerNorm; .3 Ensemble + random pair) · 7.3 Rest of the recipe, evidence (.1 Remaining knobs; .2 A Walk in the Park) · 7.4 Your rig is RLPD plus a human (.1 Ingredient by ingredient; .2 Updates per transition, really; .3 Official HIL-SERL; .4 Textbook leaves the shelf) · 7.5 The bill, and the road to Part III.

## Notation (frontmatter.html:109-119)
α temperature, price of a nat; 𝓗 entropy; 𝓗_targ target entropy (fm:117) · ρ_π state-action distribution of running π; J_π(θ), J(α) actor and temperature losses, minimized (fm:118) · π\* ∝ e^{Q/α}, Z(s) normalizer (fm:109) · ã = μ+σ⊙z pre-squash draw, a = tanh(ã) (fm:116) · Q_{φ_j}, φ̄_j, τ_targ critics, slow copies, Polyak rate (fm:110) · y TD target, d termination flag, never for time-outs (fm:111) · 𝒟_on, 𝒟_off online and prior buffers (fm:112) · N_Q ensemble size, M subset size, 𝓜 the subset, UTD updates per transition (fm:119) · |𝒜| action dims.
