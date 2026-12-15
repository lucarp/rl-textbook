# Notes: Field Guide Ch4 (AWR/AWAC) + Ch5 (off-policy actor-critic → TD3)

Sources: `textbook/chapters/ch04-awr-awac.html`, `textbook/chapters/ch05-offpolicy-actor-critic.html`. Cites = `§x.y.z Lnnn` (line in that chapter file). "Rig" = reader's SO-101 HIL-SERL; "rover" = rl-rover labs. Equations verbatim from the HTML; ★ = the one that matters most.

One-liners: Ch4 = "clone the data, but weight each sample by how good its action turned out to be" (L4); AWR is "the load-bearing idea of this entire book" (L6). Ch5 = learn Q from every transition, then improve the actor "by asking the critic which way is uphill" (L6).

---

## CHAPTER 4

### Robot-data reality (Field Guide §4.1)
- **Problem it fixed:** PPO on hardware: on-policy data is used a few epochs then discarded (L16).
- **Core intuition:** "You are renting your data, not owning it." (L26). Off-policy = learn from others' data; offline = fixed dataset; π_β = whoever made the data (L30).
- **Toy:** 1M steps, 10 Hz, 20 s episodes + 15 s reset → 5,000 × 35 s ≈ **48.6 h** per run, **243 h** for 5 seeds (L20–22).
- **Key equation / knobs / failure:** none beyond the hours. **Bridge:** use the logged pile → §4.2.
- **Rover / library:** rl-rover saved rollouts at every checkpoint (L28, qualitative).

### Offline RL's failure mode (Field Guide §4.2)
- **Problem it fixed:** naive Q-learning actor-critic on a static pile (L41).
- **Core intuition:** "Search plus unpinned guesses equals the search finding the guesses. Offline, no feedback loop closes." (plain words L54). "extrapolation error is random in sign, but the optimizer *specifically hunts for the positive errors*" (L49). Bootstrapping spreads it: "the loss curves look fine, the values look great, the robot is nonsense" (L51).
- **Toy:** teleop wrist deltas all in [−10°, +10°]; critic says Q(s, +60°) = 8.5 while true returns lie in [0,1] → arm slams wrist (L45–49). Analogy: reading past a C array's end, but the garbage is smooth and flattering (L56).
- **Key equation:** inline TD target `r_t + \gamma \max_{a'} Q(s_{t+1}, a')` (L51).
- **Bridge:** fix = "**keep the policy close to the data**" (L60): KL penalty, CQL, IQL. AWR never queries its own action choices; AWAC does, survivably (L62). Ch5 builds the same machine online (L41).
- **Rover / library:** none.

### Behavior cloning (Field Guide §4.3)
- **Problem it fixed:** cannot fail the §4.2 way (no critic, no search).
- **Core intuition:** supervised learning on (o_i, a_i), "no reward anywhere" (L73); works with *any* architecture — "Hold on to that sentence; it is the one this chapter is ultimately about." (L77).
- **Toy:** 40 teleop grasps, 12 fumbled ~3 s → ~360 scrabble frames of ~4,000 → **9% scrabble rate baked in** (L83). Analogy: merging every git commit incl. reverted ones (L85).
- **Key equation ★:** `\max_\theta \; \sum_i \log \pi_\theta(a_i \mid o_i),` (L70); deterministic head → MSE (L75).
- **Failure modes:** "treats every action in the dataset as equally worth imitating" (L81); compounding error/covariate shift → Ch16 (L89).
- **Bridge:** "Can we keep the supervised loss … but make the data's quality matter?" (L91). BC = min KL(π_β‖π_θ) (L391).
- **Rover / library:** none.

### AWR — advantage-weighted regression (Field Guide §4.4; Peng et al. 2019, from RWR 2007, L460)
- **Problem it fixed:** BC's ceiling; filtered/top-k% BC (L147) is arbitrary, all-or-nothing, episode-grain (L151–156). Want "every sample stays, but each speaks with a volume proportional to how good it was" (L158).
- **Core intuition:** tilt π_β toward good actions on a KL leash → fit the network to the tilt → collapses to BC with one weight per frame (L95, Fig 4.1). "This tilt reweights; it never invents." (L309). "behavior cloning with one scalar multiplier per sample" (L458). "a reshuffling operator, not an exploration operator" (L325). Exponential "is not a modeling choice; it is what 'stay close to the data, measured in KL' turns into once you solve it" (L347).
- **Toy (§4.4.2 L166–174):** gripper 3 cm above cube, slightly left; 300 frames, 100 each: a₁ close now (miss, Â=−1), a₂ descend 1 cm (Â=0), a₃ shift right then descend (Â=+2). BC scores ⅓; greedy scores 2 at KL = ln 3 ≈ 1.10 nats; phantom a₄ (+60°, imagined Â≈+8, never logged) → KL = +∞ (L211).
  - β=1: π* = **4.2 / 11.4 / 84.4%**, KL 0.574 nats. β=5: **24.7 / 30.2 / 45.1%**, KL 0.032 (L273–298, L356–361).
  - Rare good data π_β=(0.6, 0.3, 0.1) → (0.175, 0.238, 0.587) (L321). a₄: 0 × e⁸ = 0, "structurally unreachable" (L323). Squared-distance leash gives (−⅓, ⅙, 7⁄6) and invents a₄ (L337–345). β→leash table L365–371.
  - Trajectory form (§4.4.5): w = 0.37 / 1.00 / 7.39 at β=1 (20× spread) vs 0.819 / 1.000 / 1.492 at β=5 (1.8×); lucky Â=+8 → w=2981 takes **99.71%** of the update (L600–626).
  - Analogies: GPU-hour price (L223); graphic equalizer, exp unbounded (L313).
- **Key equations:** problem (L195) `\max_{\pi} \; \mathbb{E}_{a \sim \pi(\cdot|s)}\!\left[ A^{\pi_\beta}(s,a) \right] \quad \text{s.t.} \quad D_{\mathrm{KL}}\!\left( \pi(\cdot|s) \,\|\, \pi_\beta(\cdot|s) \right) \le \delta .` → solution (L305) `\pi^*(a \mid s) \;\propto\; \pi_\beta(a \mid s)\, \exp\!\big( A^{\pi_\beta}(s,a) / \beta \big),`
  - ★ (L454) `\theta \;\leftarrow\; \arg\max_\theta \; \sum_i \, w_i \, \log \pi_\theta(a_i \mid o_i), \qquad w_i = \exp\!\big( \hat{A}_i / \beta \big).` i = logged frame; Â_i from Ch3 (G_t − V(s_t) or GAE, L460); β = temperature = Lagrange multiplier, tuned directly, δ never chosen (L309, L353).
  - Landmarks: projection min KL(π*‖π_θ) (L395); "The behavior density canceled — the most important sentence in the section." (L424); 1/Z(s) dropped (L447–449).
- **Knobs:** β: ∞ = BC, →0 = clone the winner (L458); larger β is conservative for noisy Â (L619). Standardize Â; clip w at 20 (code L634–635). LeHome clips Â to [−2, 2] (L592).
- **Failure modes (Pitfalls L646):** unnormalized Â → weights 0 or overflow; small β → **dead data**, ESS collapse, drift off-support. Log ESS = (Σw)²/Σw²: 1.38 at β=1, 2.81 at β=5, out of 3. Fig 4.3: β=0.25 gives the top bin 98% (L585).
- **Bridge:** cannot invent unseen recovery motions; improvement bounded by the pool (L325). Noisy Monte-Carlo Â → AWAC (L650). For Part III: the weight needs no density of π_β, π* or π_θ (L424–428).
- **Rover numbers:** Appendix B rung **E4** (L643): ~500 episodes from a mediocre rl-rover checkpoint; plain regression vs w_i = exp(Â_i/β), Â_i = G_i − V(s_i) from that checkpoint's critic; normalize, clip at 20; push β→0, watch ESS collapse; keep the weight histogram.
- **Library/code:** pseudo-code only (L632–640): `w = clip(exp(A / beta), max=20.0)`; `policy_loss` = −log π / MSE / flow-matching loss. **No AWR/AWAC library is named in Ch4** — source elsewhere.

### AWAC (Field Guide §4.5; Nair et al. 2020)
- **Problem it fixed:** AWR's Monte-Carlo Â is noisy, needs full episodes, describes π_β (L650).
- **Core intuition:** same weighted-regression actor; Â now from a Q critic trained by off-policy TD over the whole buffer (§5.2) (L652). Needs to *sample* π_θ, never an action probability (L656).
- **Key equation ★ (L654):** `\hat{A}(s,a) = Q(s,a) - \mathbb{E}_{a' \sim \pi_\theta}\big[Q(s,a')\big],` a = logged action; a' = fresh draws from π_θ; average ≈ V^{π_θ}(s).
- **Failure modes:** safety "conditional, not structural": low β or stale critic → drifts off support; plain AWR can't, "because it never asks a critic anything" (L658).
- **Bridge:** offline pretrain → online fine-tune without the handoff crash (L660). Rig box (L663): HIL-SERL = RLPD-family Q-learning à la SAC, relying on exact log-probs (§6.5); AWR trades sample efficiency for "total indifference to the policy's architecture"; Ch7 §7.4 maps it.
- **Rover / library:** none.

### The property that matters (Field Guide §4.6) — hinge to Part III
- **Problem it fixed:** which improvement rule survives generative policies.
- **Core intuition:** AWR consumes only samples (o_i, a_i), a supervised loss, one scalar w_i (L671–675); never log π_θ at self-chosen actions, never ρ_t (L677). So swap log π_θ for MSE, diffusion denoising (Ch9) or flow-matching loss (Ch10) (L679). Rule (L693): "**Any policy class you can train with supervised learning, you can improve with AWR.** Weight the per-sample loss and you are done."
- **Toy:** Fig 4.4 decision table (L697–729): fresh-vs-pool data × exact-vs-no log-prob → PPO/TRPO | AWR anyway; AWAC/SAC/RLPD (rig) | AWR then conditioning (Ch13 RECAP; LeHome pool ≈12,500 episodes).
- **Key equation (L687):** `\rho_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)},` — needs exact likelihoods diffusion/flow/VLA policies don't expose (L689).
- **Knobs:** loss-weighting vs **sampler weighting** (§4.6.3 L734–736): equal in expectation up to the mean weight; on a VLA, unsampled frames are never decoded. LeHome: draw ∝ e^{clip(Â,−2,2)}, plain MSE flow loss (L748).
- **Failure modes / honesty:** diffusion swap principled (variational bound); flow-matching swap "a well-tested heuristic rather than a theorem" (L681).
- **Bridge:** Ch8–11 policies sample but give no π_θ(a|o); chunking compounds it (L689). Ch12 compares; Ch13 RECAP makes the advantage a *conditioning input* (L695).
- **Rover / library:** none.

---

## CHAPTER 5

### Why PPO throws data away (Field Guide §5.1)
- **Problem it fixed:** robot time is scarce: rig 5–7 steps/s; lift run 55,824 steps / 911 episodes (L73).
- **Core intuition:** "**a transition is a fact about the world**" (L105): the world's reply to (s,a), whoever drove. Q^π takes the action as input; policy enters only at s' via an action you compute (L107). Analogy: lab notebook — only covers experiments actually run (L109).
- **Toy (rover, L83–97):** wheel mean 0.30, σ 0.10, stored 0.36; mean drifts to 0.16 → ρ = **0.162**, below [0.8, 1.2]: negative Â → no gradient; positive Â → 16% volume. Multi-step: 1.2²⁰ ≈ 38.3, 0.8²⁰ ≈ 0.0115. Stale V_φ.
- **Failure modes / bridge:** muting is by design (L91) → learn Q (§5.2).
- **Rover numbers:** ρ toy above; crash at 0.3 m, reward ≈ −100 (L103).
- **Library/code:** none. Rig (L112): ~2 critic updates per transition (1.8–2.9), 128 online + 128 demo per batch → ~256 draws per transition vs PPO's 4.

### Bellman target for Q, replay, terminated ≠ truncated (Field Guide §5.2)
- **Problem it fixed:** learn Q^π from stored transitions, no ratios.
- **Core intuition:** "Nothing asks how *a* itself was chosen." (L131). a' from the current policy, never the log (L234). Value flows backward one step per sweep (L207).
- **Toy (L139–205), γ=0.9:** s_A (6 cm) –advance→ s_B (2 cm above cube); grasp holds 80% (+1, end) / slips 20%; back off → s_A. Q(s_B,grasp) = 0.8/0.82 = **0.976**; Q(s_A,advance) = **0.878**; Q(s_B,back off) = **0.790**. Ten logged grasps (8 held) give the same update (L213–222). Reading a' off a 50/50 teleop log gives **0.713** (that's SARSA) instead of **0.878** (L252).
- **Key equations:** (L127) `Q^\pi(s,a) \;=\; \mathbb{E}_{s' \sim p(\cdot \mid s,a)}\Big[\, r(s,a) \;+\; \gamma\, \mathbb{E}_{a' \sim \pi(\cdot \mid s')}\big[\,Q^\pi(s', a')\,\big] \Big].`
  - ★ (L227–230) `y \;=\; r \;+\; \gamma\,(1-d)\,Q_\phi(s', a'), \qquad a' \text{ chosen by the current policy at } s',` / `L_Q(\phi) \;=\; \frac{1}{|\mathcal{B}|}\sum_{(s,a,r,s',d)\,\in\,\mathcal{B}} \big(Q_\phi(s,a) - y\big)^2, \qquad y \text{ held fixed.}`
- **Failure modes:** truncation stored as termination drops the toy to 0.879 (L264); target with gradient → 0.998 (Pitfalls L295). Rig: s' from next row → 1.4% of intervened frames bootstrap wrong (L292).
- **Bridge:** SARSA (log a') = on-policy; DQN/DDPG/TD3/SAC (current a') = off-policy (L254).
- **Rover numbers:** terminated = goal +100 / crash −100; 500-step (100 s) limit = truncated; **Lab 2 dataset: 500 episodes = 263 terminated (77 goals, 186 crashes) + 237 truncated** (L268).
- **Library/code:** Gymnasium `terminated`/`truncated` — store `terminated` only (L260, L295); SB3 `handle_timeout_termination` on by default; CleanRL stores terminations only (L270); `torch.no_grad()`/`.detach()` (L295). Rig γ=0.97 (LeRobot default 0.99) ≈ 33-step horizon (L275).

### Target networks + Polyak (Field Guide §5.3)
- **Problem it fixed:** Q(s,a) and Q(s',a') share weights, so fitting moves the target (L305).
- **Core intuition:** "You moved toward the target, and the target moved away twice as fast." (L324). Frozen copy → plain regression between copies (L337). Analogy: grading against a photocopied answer key — stable, not correct (L339).
- **Toy (L309–351):** Q(s₁)=φ, Q(s₂)=2φ, rewards 0, γ=0.99, step 0.5. Live target: gap ×1.49 per step. Frozen: gap halves. Across copies still 1 → 1.98 → 3.92 → 7.76 → 15.37; add s₂'s own transition → φ → 0.
- **Key equation ★ (L389):** `\bar\phi \;\leftarrow\; (1-\tau_{\text{targ}})\,\bar\phi \;+\; \tau_{\text{targ}}\,\phi` ; target becomes `y = r + \gamma(1-d)\,Q_{\bar\phi}(s', a')` (L337).
- **Knobs:** τ_targ (`tau` in SB3/labs, `critic_target_update_weight` in LeRobot, L393): 0.005 (TD3, SAC) → half-life **138 updates**; 693 at DDPG's 0.001 (L397–399). SAC found the range "relatively wide" (L401). DQN: hard copy every 10,000 (L337).
- **Failure modes:** **deadly triad** = function approximation + bootstrapping + off-policy data; remove any one and the toy behaves (L353–363). Offline = extreme off-policy (L365). Fast targets + learning actor diverge (L492).
- **Bridge:** DQN ablation: replay matters most; target net makes reuse stable (L380).
- **Library/code:** rig (L404): τ=0.005 → ≈69 transitions ≈ 10–14 s; shared encoder not lagged ("Only half of the network is a real target network").

### The max you cannot take → DPG/DDPG (Field Guide §5.4)
- **Problem it fixed:** max_{a'} is a scan for discrete actions (DQN) but an optimization per transition for continuous ones (L422).
- **Core intuition:** amortize the argmax into an actor μ_θ(s) (L434). "Ask the critic which way is uphill at the actor's own action, and move the actor's output that way." (L474). It "climbs the *critic*, not the truth" (L465). Analogy: memoization that generalizes, lags, and can sit on a lesser peak (L438).
- **Toy:** greedy argmax lifts teleop value 0.792 → 0.976 (L418). Discretizing: LeHome's 12 joints × 3 values = 531,441 cells (L424); QT-Opt's CEM = 128 critic calls per max (L428). tanh actor on Q(a) = 1 − (a − 0.6)²: θ → 0.6931, a → 0.6; a wrong peak at 0.9 is climbed "with the same confidence" (L450–465).
- **Key equations:** `J_{\mathcal{D}}(\theta) \;=\; \mathbb{E}_{s \sim \mathcal{D}}\big[\, Q_\phi(s, \mu_\theta(s)) \,\big].` (L446). ★ (L470) `\nabla_\theta J(\theta) \;\approx\; \nabla_\theta J_{\mathcal{D}}(\theta) \;=\; \mathbb{E}_{s \sim \mathcal{D}}\Big[\, \nabla_\theta\, \mu_\theta(s)\;\; \nabla_a Q_\phi(s,a)\big|_{a=\mu_\theta(s)} \Big]` — "≈" = critic is an estimate, buffer states, a dropped term (L480–484).
- **Knobs:** DDPG: Polyak 0.001 on critic and actor copies; Ornstein–Uhlenbeck noise (L488–490).
- **Failure modes / bridge:** deterministic actor doesn't explore by itself (L488); off-policy end to end, no importance sampling (L478); μ_θ = Gaussian mean with σ→0 (L436) → §5.5.
- **Library/code:** actor loss `-Q(s, actor(s)).mean()` (L476).

### Pathwise vs score-function gradient (Field Guide §5.5)
- **Problem it fixed:** a stochastic actor needs ∇_θ E_{a~π_θ}[Q_φ(s,a)] (L503).
- **Core intuition:** score function sees only values, infers slope across samples; pathwise reads the critic's slope at each sample. "Draw the noise first, build the action from it, and differentiate the critic's value through that construction." (L678). Partners: score function ↔ real-world rewards; pathwise ↔ learned critic (table L653–661).
- **Toy (L509–557):** Gaussian μ=1, σ=1, Q(a) = −(a − 3)², true gradient **4**; z = ±0.5, ±1.5. Score function avg **5.0** (per-sample 18.4 to −1.1); pathwise slopes **7, 5, 3, 1 → 4.0**. Single-sample variance **87 / 42 (baseline) / 4** → ~22× more samples (L645). Counterexample cos(5a): pathwise 12.5 vs 0.50 (L649). σ-gradient −2 → climbing Q shrinks σ to 0 (L686).
- **Key equations:** `\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}\big[Q(a)\, \nabla_\mu \log \pi(a)\big]` (L527). ★ `\tilde a \;=\; \mu_\theta(s) + \sigma_\theta(s) \odot z,` (L669) with (L674) `\nabla_\theta\, \mathbb{E}_{z \sim \mathcal{N}(0,I)}\big[\,Q_\phi(s, \tilde a)\,\big] \;=\; \mathbb{E}_{z}\Big[\, \sum_{i=1}^{|\mathcal{A}|} \frac{\partial Q_\phi(s, \tilde a)}{\partial \tilde a_i}\, \Big( \nabla_\theta\, \mu_{\theta,i}(s) \;+\; z_i\, \nabla_\theta\, \sigma_{\theta,i}(s) \Big) \Big]`
- **Failure modes:** pathwise "will not always have lower variance" (spiky critics, L649); score-function variance grows ~|𝒜|² (L647).
- **Bridge:** pathwise needs a differentiable sampler, no log-density; Ch6's entropy term brings log π back (L663). Collapse to deterministic → Ch6 entropy (L686). z = the noise Ch10 flow matching starts from (L671).
- **Rover numbers:** none; lab guide §L4.3 / `lab4_sac.py` call ã "u" (L671).
- **Library/code:** PyTorch `rsample` on the rig's actor (L686).

### Overestimation (Field Guide §5.6.1–5.6.5)
- **Problem it fixed:** belief that zero-mean critic errors wash out (L695).
- **Core intuition:** the max picks the lucky estimate; it "does not preserve the zero-mean property of the errors" (Thrun & Schwartz, L710). The actor *is* a hidden max (L784). "Section 4.2's errors were few, large, and off the data. These are small, everywhere, and self-reinforcing." (L796). Analogy: hiring the top interview scorer (L778).
- **Toy — coin flip (L701–708):** two actions worth 5.0, errors ±1 → average max **5.5**. Bias ε(m−1)/(m+1): 0.33ε (m=2) … 0.98ε (m=100) (L752–758). Measured: DDPG Hopper ≈350 vs true ≈272, Walker2d ≈435 vs ≈307 (L800–806).
- **Key equations:** `\varepsilon\,\tfrac{m-1}{m+1}` (L750); fails unless `\gamma \;\lt\; \frac{1}{1+c} .` (L772).
- **Failure modes:** uneven inflation + bootstrapping (uniform is harmless, L780). Double Q-learning (pick with A, read with B) can underestimate (5 & 4 example: 4.75 vs single 5.25) and is too weak in actor-critic form (L814–816).
- **Bridge:** → clipped double-Q (TD3).

### TD3 (Field Guide §5.6.6–5.7; Fujimoto, van Hoof & Meger 2018)
- **Problem it fixed:** DDPG overestimates; actor exploits narrow peaks and an unsettled critic.
- **Core intuition:** "Ask both slow critics what the next state is worth, believe the more pessimistic one" (L827). Underestimated actions are "simply avoided" and never enter a target (L883). Smoothing: "similar actions should have similar value" (L894); delay: aim at a less wrong critic (L904). Fixes "work as a set" (L908).
- **Toy:** coin flip, two critics (L831–840): max **5.50**, double **5.00**, clipped **4.75**. Spike +3 within ±0.05, σ=0.2 → contributes 0.59 (L894–898).
- **Key equations:** ★ (L823) `y \;=\; r \;+\; \gamma\,(1-d)\, \min_{j=1,2}\, Q_{\bar\phi_j}(s', a'), \qquad a' = \mu_{\bar\theta}(s') \;\text{ plus smoothing noise (5.6.7)}` ; (L900) `a' \;=\; \mathrm{clip}\Big(\, \mu_{\bar\theta}(s') + \mathrm{clip}\big(\sigma_{\text{sm}}\, z,\; -\kappa,\; \kappa\big),\;\; a_{\text{low}},\; a_{\text{high}} \Big), \qquad \sigma_{\text{sm}} = 0.2,\quad \kappa = 0.5 ,` Actor climbs Q_{φ₁} only; paper swaps θ/φ names (L827).
- **Knobs (paper / SB3 2.9.0 `TD3("MlpPolicy", env)`, L966–980):** lr 1e-3 both; batch 100 / 256; tau 0.005; γ 0.99; exploration Gaussian 0.1 / **none unless `action_noise`**; smoothing 0.2 clip 0.5; `policy_delay=2`; warm-up 1,000 / `learning_starts=100`; nets 400-300. Authors' repo and CleanRL warm up 25,000 (L982).
- **Failure modes:** SB3 TD3 has no exploration noise by default (`NormalActionNoise`); tiny-buffer learning; clip actions to the box (Pitfalls L960). Min is "a strong habit, not a guarantee" (L885). Watch (L986–994): critic's Q(s,μ(s)) vs realized discounted return is the one plot that catches overestimation; critic loss "useless for judging correctness" (rig ≈ 1e-3 "whether learning or not"); plot every seed.
- **Bridge (L998–1002):** exploration bolted on (fixed 0.1 noise); deterministic actor. Ch6 SAC puts entropy in the value with a self-tuning temperature; twin critics, min, Polyak, replay, pathwise gradient carry over. Ch7 RLPD: N_Q = 10 critics, min over random M = 2 (L887). Ablation: no clipped double-Q → Ant 4185 → 850 (L887). 
- **Rover numbers:** rewards ±100 → targets in the hundreds (L992). Lab 4 `overestimation_probe` (lab guide §L4.8; one vs two critics §L4.11) (L986).
- **Library/code:** TD3 step pseudo-code (L938–955): truncation resets the episode, stored d stays 0. Rig (L911): gripper = 3-way Double-DQN head; continuous actor climbs the min of both heads (SAC habit). Real-robot probe: 63 lift episodes with < 5% intervention (L986).

---

## Section map

**Ch4 — RL as weighted behavior cloning:** 4.1 The robot-data reality (4.1.1 What we want, and the obvious thing to try; 4.1.2 How it fails, and the fix) · 4.2 Offline RL's failure mode (4.2.1 The obvious thing to try, again; 4.2.2 Exactly how it fails; 4.2.3 The fix, and why it works) · 4.3 Behavior cloning as the base case (4.3.1 The obvious thing to try, one more time; 4.3.2 Exactly how it falls short; 4.3.3 What a fix has to preserve) · 4.4 AWR derived in slow motion (4.4.1 The obvious thing to try: throw the bad data away; 4.4.2 The constrained problem, on one state of one grasp; 4.4.3 Solving it by hand: why the answer is an exponential; 4.4.4 The projection step: from a formula to a network; 4.4.5 Worked examples: making the temperature tangible) · 4.5 AWAC in one section · 4.6 The property that matters (4.6.1 The shopping list; 4.6.2 Why PPO cannot follow; 4.6.3 The same weight, applied at the sampler).

**Ch5 — Off-policy actor-critic: a critic you can climb:** 5.1 Why PPO throws its data away (5.1.1 What we want; 5.1.2 The obvious thing to try; 5.1.3 Exactly how it fails; 5.1.4 The fix: a transition is a fact about the world) · 5.2 Learning Q from transitions: the Bellman target in slow motion (5.2.1 From V's equation to Q's; 5.2.2 The toy: one approach, one grasp; 5.2.3 From probabilities to stored transitions; 5.2.4 The next action is yours, not the log's; 5.2.5 Terminated is not truncated; 5.2.6 The replay buffer, and exactly why this is off-policy) · 5.3 Chasing your own tail: target networks (5.3.1 What the table hid; 5.3.2 A network with one weight; 5.3.3 The fix: freeze the target; 5.3.4 What a frozen copy cannot fix: the deadly triad; 5.3.5 Soft updates: Polyak averaging) · 5.4 The max you cannot take (5.4.1 What we want: the best action's value, and the best action; 5.4.2 Exactly how it fails for continuous actions; 5.4.3 Sample and pick: it works, and it costs; 5.4.4 The fix: learn the argmax; 5.4.5 Climbing the critic: the deterministic policy gradient) · 5.5 Two ways to get a gradient through randomness (5.5.1 What we want: a stochastic actor; 5.5.2 The toy: one Gaussian, one critic; 5.5.3 The score function, by hand; 5.5.4 The pathwise gradient, by hand; 5.5.5 How much better, and when it is not; 5.5.6 The reparameterized Gaussian actor) · 5.6 The critic lies upward: overestimation (5.6.1 What we want, and why it looks safe; 5.6.2 Exactly how it fails: the max of honest estimates is dishonest; 5.6.3 It compounds: bootstrapping copies the lie backward; 5.6.4 With an actor, the max is hidden in plain sight; 5.6.5 First repair: a second opinion; 5.6.6 The fix: clipped double-Q; 5.6.7 Two more fixes: smooth the target, slow the actor) · 5.7 TD3, assembled (5.7.1 Three algorithms, one lineage; 5.7.2 The algorithm; 5.7.3 Hyperparameters: the paper and the library; 5.7.4 What to watch; 5.7.5 What TD3 leaves on the table).

## Notation used (frontmatter.html notation table, L96–124)

- Ch4: π_β behavior policy; π*, δ, Z(s) = KL-problem solution, leash radius, normalizer (star unrelated to π*_{0.6}; Ch6's π* ∝ e^{Q/α} has the same form); w_i = exp(Â_i/β), β temperature, i = logged sample. KL in nats. Local only: Lagrangian 𝓛, multiplier λ (not GAE's, L225); ESS (Σw)²/Σw² (L463).
- Ch5: Q_{φ_j}, φ̄_j, τ_targ (`tau`); y, L_Q, d (termination flag, never for time-limit cuts); 𝒟, ℬ; μ_θ(s), θ̄, J_𝒟(θ); |𝒜| action dims (index i), critics indexed j; σ_sm, κ; ã = μ_θ(s) + σ_θ(s) ⊙ z (papers' "u"), squashed a = tanh(ã) in Ch6. Local: ε error half-width (not PPO's ε), σ_err, m, c (Thrun–Schwartz, not Ch13's c), Φ normal CDF.
- **Traps for writers:** β = AWR temperature *and* the subscript of π_β (L460), unrelated to Ch9's β_k; δ (leash) ≠ δ_t (L201); d = termination flag here but action dims in Ch8/10 (L272); "temperature" also names SAC's α (L35); the +60° example uses Q = 8.5 in §4.2.2 but imagined advantage +8 in §4.4.2 — don't merge; bare τ = trajectory.
