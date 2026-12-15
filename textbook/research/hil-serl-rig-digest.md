# Research Digest: Lucas's own HIL-SERL learner (SO-101) — facts for "On your rig" boxes

Compiled 2026-10-01 for the new Part II chapters (Ch 5 "Off-policy actor-critic", Ch 6 "Soft
actor-critic and RLPD") and Labs 4-5. Everything below comes from files on disk; nothing in the
hil-serl repo was modified.

## Conventions

Path abbreviations used in every citation:

| Tag | Path |
|---|---|
| `HS/` | `/mnt/Storage/projects/hil-serl/` |
| `LR/` | `HS/vendor/lerobot/src/lerobot/` — submodule branch `local/hilserl`, HEAD `4cec234f` (2026-08-30) |
| `CUBE` | `HS/configs/real/train_config.json` — the cube task config (current file = clean run 2) |
| `LIFT` | `HS/configs/real/train_config_lift.json` — the cube-lift run whose results are in the README |
| `CKPT` | `HS/outputs/hilserl_lift_run1/checkpoints/0048000/` (= `checkpoints/last`, the final lift checkpoint) |
| `TORCH` | `HS/.venv/lib/python3.12/site-packages/torch/` (torch 2.11.0+cu128) |

Labels:

- **VFF** = VERIFIED-FROM-FILE, followed by `path:line`.
- **VFF-computed** = I computed it from a log/dump/checkpoint on disk; the method is stated. Reproducible.
- **DERIVED** = arithmetic on VFF facts, shown inline.
- In the hyperparameter tables, **Source** says whether the value is Lucas's **OVERRIDE** (his config
  sets it and it differs from LeRobot's class default), **=DEFAULT** (his config sets it, equal to
  the default), or **DEFAULT-ONLY** (not in his config; LeRobot's default applies).

`CUBE` and `LIFT` have identical `algorithm` blocks and identical line numbers for every algorithm
and policy key (VFF: `git diff` of the two files shows only output_dir/resume/dataset/state stats/
storage/capacities/crops/time/EE bounds differ). Line numbers below are `CUBE`'s unless `LIFT` is named.

Caution for anyone reusing `HS/docs/2026-08-22-hilserl-study-plan.md`: its code line numbers were taken
at submodule HEAD `1667afc2` (VFF `HS/docs/2026-08-22-hilserl-study-plan.md:4`). Four fix commits
landed since (`600c6f63`…`4cec234f`), so some of its `learner.py`/`buffer.py` line numbers have shifted.
The line numbers in this digest are for the current HEAD `4cec234f`.

---

## 0. Which runs exist

| Run | What | Key facts |
|---|---|---|
| cube run 1 | cube-in-hole (dataset first named `ball`) | 2026-08-24: 34 episodes, 29 rewarded, 7.8 opt steps/s (VFF `HS/NEXT.md:54-55`). 2026-08-26 morning: 121 episodes, 94 rewarded, 14,000 steps, 9.0 Hz (VFF `HS/NEXT.md:168`). Afternoon: 230 episodes, 24,000 steps, intervention 65.9% (was 99.1%) (VFF `HS/NEXT.md:253-255`). Resumed to 36,000 steps by 2026-08-29 (VFF `HS/RESUME_COMMANDS.md:3`). |
| cube run 2 | fresh restart with the 92-episode demo set | 43 episodes, 5,253 env steps, 5,389 learner loops (VFF-computed from `HS/outputs/hilserl_cube_run2_actor/logs/actor_cube_run2.log` and the wandb summary `HS/outputs/hilserl_cube_run2/wandb/run-20260830_125733-pgnqqj1q/files/wandb-summary.json`). |
| **lift run 1** | pick a 3 cm cube and lift it | 30 demos, 1,913 frames (VFF `HS/README.md:22-23`). Final checkpoint 48,000 steps (VFF `CKPT/training_state/training_step.json`). This is the run the README reports. |

Demo datasets: `lucarp/so101_cube_session2_clean` 92 episodes, 10,347 frames, 92/92 success
(VFF `HS/NEXT.md:217`); original ball/cube set 24 episodes, 3,472 frames (VFF `HS/configs/real/DEMOS.md:8`);
lift set `lucarp/so101_cube_lift_cropped` (VFF `LIFT:18`), 30 demos / 1,913 frames (VFF `HS/README.md:22`).

---

## 1. Policy class and config

| Fact | Value | Citation |
|---|---|---|
| Algorithm type | `"sac"` | VFF `CUBE:22`; registered at `LR/rl/algorithms/sac/configuration_sac.py:28` |
| Policy type | `"gaussian_actor"` (class `GaussianActorPolicy`, config `GaussianActorConfig`) | VFF `CUBE:57`; `LR/policies/gaussian_actor/configuration_gaussian_actor.py:84-86`; `LR/policies/gaussian_actor/modeling_gaussian_actor.py:35-39` |
| Split of responsibilities | policy = actor + observation encoder + discrete (gripper) critic; algorithm = continuous critics, targets, temperature, losses | VFF `configuration_gaussian_actor.py:87-97`; `LR/rl/algorithms/sac/sac_algorithm.py:47-48` |
| Mixer | `"online_offline"`, `online_ratio: 0.5` | VFF `CUBE:54-55` (=DEFAULT, `LR/rl/train_rl.py:39,41`) |

Naming trap worth one sentence in the book: `--policy.type=sac` fails; the policy is `gaussian_actor`
while the algorithm stays `sac` (VFF `HS/docs/2026-08-01-hilserl-so101-protocol.md:363-364`).

---

## 2. Actor architecture

| Fact | Value | Citation |
|---|---|---|
| Continuous action dim | **3** (EE dx, dy, dz) | VFF `CUBE:90-97`; read as `continuous_action_dim` at `modeling_gaussian_actor.py:50` |
| Full stored action | **4** = 3 continuous + 1 discrete gripper index | VFF-computed: action vectors in `HS/outputs/hilserl_lift_run1/dataset` have length 4; neutral action `[0,0,0,1]` (VFF `HS/CLAUDE.md:17-18`) |
| Trunk | MLP hidden `[256, 256]`, each layer Linear → **LayerNorm** → **SiLU** (activate_final true) | VFF `CUBE:168-174`; MLP at `modeling_gaussian_actor.py:323-353` (Linear `:339`, LayerNorm `:346`, SiLU default `:327`) |
| Input to trunk | 192-dim encoder output (2 cameras × 64 + state 64) | VFF `CKPT/pretrained_model/model.safetensors`: `actor.network.net.0.weight` shape (256, 192) |
| Mean head | Linear 256→3, uniform init ±0.05 | VFF `modeling_gaussian_actor.py:430-433`; `init_final 0.05` at `CUBE:179` |
| Std | **state-dependent**: separate Linear 256→3 (`std_layer`), uniform init ±0.05 | VFF `modeling_gaussian_actor.py:438-443` |
| Std transform | `std = clamp(exp(log_std), std_min, std_max)` — the clamp is on **σ itself, not on log σ** | VFF `modeling_gaussian_actor.py:461-463` |
| Std bounds | σ ∈ [1e-5, **5**] ⇔ log σ ∈ [−11.5, 1.61] (DERIVED: ln 1e-5, ln 5) | `std_min 1e-5` (`CUBE:177`, =DEFAULT `configuration_gaussian_actor.py:79`); `std_max 5` (`CUBE:178`, **OVERRIDE** of default 10.0 at `configuration_gaussian_actor.py:80`) |
| Initial σ | ≈ 1 (DERIVED: std_layer weights/bias ≈ 0 at init ⇒ log σ ≈ 0) | from `modeling_gaussian_actor.py:440-442, 461-462` |
| Distribution | `TanhMultivariateNormalDiag`: a diagonal `MultivariateNormal` pushed through `TanhTransform(cache_size=1)`; no rescale (low/high are None) so actions lie in (−1, 1) | VFF `modeling_gaussian_actor.py:468, 633-646` |
| Tanh squash | **always applied.** `use_tanh_squash: true` is set (`CUBE:176`) but the flag is only stored (`modeling_gaussian_actor.py:421`) and never read; `forward` builds the tanh distribution unconditionally (`:468`). Dead config, also noted at `HS/docs/2026-08-22-hilserl-study-plan.md:360`. | VFF |
| Sampling | reparameterized: `actions = dist.rsample()` | VFF `modeling_gaussian_actor.py:471` |
| Encoder gradient from actor | **none**: the actor detaches encoder features when the encoder is shared, and the actor optimizer excludes `encoder.*` params | VFF `modeling_gaussian_actor.py:451-453`; `:55-63` |
| Action → robot | actor output (−1,1) → MIN_MAX unnormalize with action min/max ≈ [−1, 1] → × `end_effector_step_sizes` {x 0.02 m, y 0.02 m, z 0.008 m} per 0.1 s step | VFF `CUBE:141-152, 295-299`; `LR/robots/so_follower/robot_kinematic_processor.py:128-130` |
| Action chunking | not supported: `predict_action_chunk` raises; `action_delta_indices` is None ("SAC typically predicts one action at a time") | VFF `modeling_gaussian_actor.py:69-74`; `configuration_gaussian_actor.py:220-222` |
| Behaviour at collection time | **stochastic**: the actor's `select_action` returns a sampled action (no mean/mode path); `eval_policy.py` calls the same `select_action` | VFF `modeling_gaussian_actor.py:77-84`; `LR/rl/actor.py:333`; `LR/rl/eval_policy.py:44` |

## 3. How the log-prob is computed

- `log_probs = dist.log_prob(actions)` on the `TransformedDistribution` (VFF `modeling_gaussian_actor.py:474`).
- PyTorch's `TransformedDistribution.log_prob` inverts each transform and subtracts its
  `log_abs_det_jacobian`, then adds the base log-density (VFF `TORCH/distributions/transformed_distribution.py:168-190`).
- The tanh Jacobian term is the numerically stable form
  `log|d tanh(x)/dx| = 2·(log 2 − x − softplus(−2x))`
  (VFF `TORCH/distributions/transforms.py:738`), i.e. log(1 − tanh²x) without evaluating 1 − tanh² near ±1.
- `cache_size=1` (VFF `modeling_gaussian_actor.py:637`) means the inverse of a just-sampled action returns
  the cached pre-tanh x, so `atanh(±1)` is never evaluated on the training path.
- Result: **yes, the tanh change-of-variables correction is included**, summed over the 3 continuous
  dimensions (event shape 3 of the MultivariateNormal). The discrete gripper contributes **no** log-prob
  and no entropy term anywhere.

## 4. Critics

| Fact | Value | Source | Citation |
|---|---|---|---|
| Continuous critic heads | **2** | =DEFAULT | `CUBE:29`; default `configuration_sac.py:62` |
| Subset for the target min | `num_subsample_critics: null` ⇒ **no subsampling; min over all 2** | =DEFAULT | `CUBE:30`; default `configuration_sac.py:64`; code `sac_algorithm.py:297-303` |
| Head architecture | input = encoder(192) ⊕ action(3) = 195 → [256, 256] each Linear → **LayerNorm** → SiLU → Linear 256→1 (orthogonal init, since no `init_final` is passed) | =DEFAULT dims | `CUBE:31-38`; `sac_algorithm.py:75-81, 597-625`; MLP LayerNorm at `modeling_gaussian_actor.py:346` |
| LayerNorm in critics | **yes**, after every hidden Linear (inside the shared MLP builder) | code | `modeling_gaussian_actor.py:343-349` |
| Ensemble mechanics | one shared encoder pass, then a Python loop over heads, stacked to `[num_critics, batch]` | code | `sac_algorithm.py:651-672` |
| Head size | 117,249 params per head; 234,498 for both (target heads another 234,498) | VFF-computed | `CKPT/algorithm/model.safetensors`: `critic_ensemble.critics` 234,498, `critic_target.critics` 234,498 |
| Target network | separate target **heads**, but `critic_target` is built with the **same encoder object** as `critic_ensemble`, so the encoder is not lagged (Polyak on shared params is p ← p) | code | `sac_algorithm.py:82, 90`; also documented in `HS/docs/hilserl-so101-guide.md:365` |
| Critic loss | sum over heads of each head's batch-mean MSE to the shared TD target | code | `sac_algorithm.py:324-332` |
| Actor loss uses | `min` over **all** heads (no subsampling here, whatever the config) | code | `sac_algorithm.py:405` |

So on his rig the "ensemble" is **clipped double-Q (TD3/SAC style), not an RLPD ensemble**
(RLPD: E=10, subset Z=2; his own docs: `HS/docs/2026-08-22-hilserl-study-plan.md:79-80, 195`).

## 5. Bellman target, entropy term, temperature

Target, exactly as coded (VFF `sac_algorithm.py:282-307`):

    a', logπ(a'|s')  ~ current actor at s'            (:283-285)   — no target actor
    Q̄ = target heads at (s', a')                       (:288-293)
    m  = min over heads of Q̄                           (:303)
    m  = m − α · logπ(a'|s')    if use_backup_entropy   (:304-305)
    y  = r + (1 − done) · γ · m                         (:307)

| Fact | Value | Source | Citation |
|---|---|---|---|
| Entropy term in the target | **yes** (`use_backup_entropy: true`) | =DEFAULT | `CUBE:27`; default `configuration_sac.py:56`. Reference HIL-SERL disables it, per his own notes `HS/docs/hilserl-so101-guide.md:460`, `HS/docs/2026-08-01-hilserl-so101-protocol.md:558-559` |
| Bootstrap mask | `done` only; `truncated` is never used in the target | code | `sac_algorithm.py:307` |
| Discount γ | **0.97** | **OVERRIDE** (default 0.99) | `CUBE:26`; default `configuration_sac.py:54` |
| Temperature init α₀ | **0.01** | **OVERRIDE** (default 1.0) | `CUBE:47`; default `configuration_sac.py:72`; stored as `log_alpha = log(0.01)` at `sac_algorithm.py:118` |
| α learned? | **yes**, Adam on `log_alpha`, lr 3e-4 | =DEFAULT lr | `CUBE:25`; `sac_algorithm.py:490` |
| Temperature loss | `−exp(log_alpha) · (logπ + H̄)`, batch mean, logπ under no_grad | code | `sac_algorithm.py:416-419` |
| Target entropy H̄ | `target_entropy: null` ⇒ `−(|A_cont| + 1[discrete head])/2 = −(3+1)/2 = −2.0` | =DEFAULT (null) | `CUBE:48`; formula `sac_algorithm.py:120-125`; comment `configuration_sac.py:73-76` |
| Actor loss | `mean(α·logπ(a|s) − min_i Q_i(s,a))`, a = rsample | code | `sac_algorithm.py:397-407` |

Note for Ch 6: the H̄ formula counts the gripper's discrete dimension (+1) although the discrete head has
no entropy term in any loss; the target therefore applies −2.0 to a 3-D continuous log-density. Half of
the usual −dim(A) heuristic (his guide says the same: `HS/docs/hilserl-so101-guide.md:448`).

## 6. Update loop: UTD, policy updates, Polyak, clipping, LRs, batch

| Knob | His value | Source | Citation |
|---|---|---|---|
| `utd_ratio` | **2** | **OVERRIDE** (default 1) | `CUBE:49`; default `configuration_sac.py:80` |
| What UTD means *in this code* | critic steps **per `update()` call**: `utd_ratio − 1` critic-only steps on fresh batches, then one more critic step + actor + temperature on the last batch. **Not tied to env steps** — the learner loop is free-running. | code | `sac_algorithm.py:201-227`; free-running loop `LR/rl/learner.py:386-417` |
| `policy_update_freq` | 1 ⇒ actor:critic = 1:2 per update() | =DEFAULT | `CUBE:50`; default `configuration_sac.py:82`; code `sac_algorithm.py:245-259` |
| τ (Polyak) | **0.005**, `target ← τ·online + (1−τ)·target` | =DEFAULT | `CUBE:28`; default `configuration_sac.py:58`; code `sac_algorithm.py:422-440` |
| Polyak cadence | after **every** critic step ⇒ 2 Polyak updates per update() at UTD 2 | code | `sac_algorithm.py:218, 267` |
| Grad clip | **10.0** (all four optimizers) | **OVERRIDE** (default 40.0) | `CUBE:51`; default `configuration_sac.py:84`; code `sac_algorithm.py:208, 215, 226, 238-240, 250-252, 258` |
| actor / critic / temperature LR | 3e-4 / 3e-4 / 3e-4 (discrete critic uses critic_lr) | =DEFAULT | `CUBE:23-25`; defaults `configuration_sac.py:46-50`; `sac_algorithm.py:487-495` |
| Optimizer | Adam, no weight decay, no scheduler | code | `sac_algorithm.py:487-491` |
| Batch size | **256** | **OVERRIDE** (pipeline default 8) | `CUBE:7`; default `LR/configs/train.py:102` |
| Batch split | 128 online + 128 offline (DERIVED: `n_online = max(1, int(256·0.5))`) | code | `LR/rl/data_sources/data_mixer.py:62-63, 77-97` |
| `online_step_before_learning` | 100: learner idles until the **online** buffer holds ≥ 100 transitions | =DEFAULT | `CUBE:163`; default `configuration_gaussian_actor.py:161`; code `learner.py:411-412` |
| torch.compile | off on the real rig (sim example: on) | =DEFAULT | `CUBE:52`; sim `HS/configs/sim/train_config.json:46`; default `configuration_sac.py:88` |

Step counter (added 2026-10-01 during the Ch 6 revision, VFF): `self._optimization_step += 1` runs once at the end of
each `update()` call (`sac_algorithm.py:268`), and the learner logs it as "Optimization step" and checkpoints by it
(`learner.py:427-432` and the save test that follows). So a "learner step" (checkpoint 48,000, wandb step 18,838) is one
`update()` call. DERIVED: checkpoint 48,000 = 48,000 calls = about 96,000 critic steps and 48,000 actor steps at UTD 2.

## 7. Gripper handling

- **Discrete gripper critic: yes.** `num_discrete_actions: 3` (VFF `CUBE:154`; default None at
  `configuration_gaussian_actor.py:141`, so this is an **OVERRIDE**). A `DiscreteCritic` (same encoder,
  MLP [256,256] LN+SiLU, Linear 256→3) lives on the policy (VFF `modeling_gaussian_actor.py:133-145, 359-398`;
  `CUBE:181-188`), with its own Polyak target on the algorithm side (VFF `sac_algorithm.py:103-113, 431-440`).
- Gripper is always the **last** action dimension (VFF `modeling_gaussian_actor.py:32`); the continuous
  critics see only `actions[:, :-1]` (VFF `sac_algorithm.py:310-314`).
- Index meaning: `{0 = close, 1 = stay, 2 = open}` → velocity `−(g − 1)·clip_max`, wired with
  `discrete_gripper=True`, `speed_factor=1.0`, `clip_max = max_gripper_pos = 100` (VFF
  `LR/robots/so_follower/robot_kinematic_processor.py:414-418`; `LR/rl/gym_manipulator.py:519-522`;
  `CUBE:236`). DERIVED: one "close" step commands the gripper fully closed.
- Discrete target is **double-DQN style**, no entropy: argmax from the online discrete critic, value from
  its target, `y = r + penalty + (1−done)·γ·Q̄(s', a*)`, MSE loss (VFF `sac_algorithm.py:356-390`).
- Acting: **greedy argmax** for the gripper while the arm deltas are sampled (VFF `modeling_gaussian_actor.py:86-89`).
- Gripper penalty: **0.0** on the real rig (VFF `CUBE:265`, `LIFT:265`); the sim example uses −0.02
  (VFF `HS/configs/sim/train_config.json:187`). Even when non-zero it only reaches the loss in the UTD inner
  loop (`include_complementary_info=True` at `sac_algorithm.py:203` vs `False` at `:221`).
- Gripper action mix in the final lift online buffer: open 5,612, stay 8,059, close 1,329 frames
  (VFF-computed from `HS/outputs/hilserl_lift_run1/dataset`, last action dimension rounded).

## 8. Replay data: buffers, symmetric sampling, interventions

| Fact | Value | Citation |
|---|---|---|
| Symmetric sampling | **yes**, 50/50 every batch (`online_ratio 0.5`), uniform within each buffer | VFF `CUBE:55`; `data_mixer.py:58-67`; uniform `torch.randint` at `LR/rl/buffer.py:265` |
| Where interventions go | **both** buffers: every transition → online; transitions with `is_intervention` → also offline (demo) buffer | VFF `learner.py:1037-1043`; stated as design in `HS/README.md:54-56` |
| What is stored as the action | the **executed** action (human's during intervention, policy's otherwise) | VFF `actor.py:363-365, 391`; override at `LR/processor/hil_processor.py:494-511` |
| Buffer type | FIFO ring, overwrite oldest | VFF `buffer.py:253-254` |
| `optimize_memory=True` | next_state is **not stored**; it is reconstructed as `states[idx+1]` | VFF `learner.py:866, 886, 924`; `buffer.py:275-279` |
| Image augmentation | DrQ random shift, pad 4, on by default at sampling | VFF `buffer.py:74-78, 110, 151-154, 294-312` |
| Image dtype on load | normalized to float [0,1] on the way into the buffer (fix commit `4cec234f`, 2026-08-30) | VFF `buffer.py:81-100, 509`; landmine history `HS/NEXT.md:14-30`, `HS/README.md:99-109` |

Capacities (LeRobot defaults 100,000 / 100,000 at `configuration_gaussian_actor.py:155-157` — all
**OVERRIDES**):

| Config | online | offline | storage | Citation |
|---|---|---|---|---|
| CUBE (current) | 12,000 | 12,000 | cuda | VFF `CUBE:155, 161-162` |
| LIFT file (current) | 15,000 | 15,000 | cpu | VFF `LIFT:155, 161-162` (raised by commit `4bf99da`, 2026-09-02) |
| LIFT **as actually run** | 15,000 | **3,000** | cuda | VFF `CKPT/pretrained_model/train_config.json:351, 361-362` |

**The 15,000 offline fix never took effect on the lift run.** Resume replaces the CLI config with the
checkpoint's stored config (VFF `learner.py:178, 756-766`; landmine documented at `HS/NEXT.md:36-40`).
Evidence it stayed 3,000: the final `dataset_offline` dump has exactly 3,000 frames (VFF
`HS/outputs/hilserl_lift_run1/dataset_offline/meta/info.json`), and the wandb summary of the last
session (step 48,333) logs `offline_replay_buffer_size = 3000`
(VFF `HS/outputs/hilserl_lift_run1/wandb/run-20260902_173533-v0sxt1i8/files/wandb-summary.json`).
**Consequence (VFF-computed):** the last actor session (2026-09-02 17:39, 11,701 env steps per the actor log)
wrote 5,745 intervened frames, counted in the last 11,701 rows of the chronological online dump (dump
order: `buffer.py:588-589`). That is more than the 3,000-slot ring, so at the end of the run the offline half of every batch
held **only that session's interventions; none of the 30 original demos (1,913 frames) remained.**
The 3,000 value was Lucas's own (`git show c8db7fe` adds `"offline_buffer_capacity": 3000`), not a
LeRobot default. The feedback-loop write-up says "defaulted to 3 000"
(`HS/docs/2026-09-02-intervention-feedback-loop.md:59`), which is loose wording.

Minor, quantified: because next_state is reconstructed as `states[idx+1]`, an intervention segment that
ends mid-episode bootstraps from the first frame of the *next* intervention segment in the offline buffer.
In the final lift online dump: 198 intervention segments, 105 ending with done=0 = **1.4%** of intervened
frames (VFF-computed from `HS/outputs/hilserl_lift_run1/dataset`). Small, but it is a concrete example of
"where does s' come from?" for Ch 5.

Same mechanism in the online buffer (VFF, added 2026-10-01 after the Ch 5 review: `buffer.py:276-279`
computes `next_idx = (idx + 1) % capacity` with no done/truncated check; the online buffer is built with
`optimize_memory=True` at `learner.py:866`; the target masks with `done` only, `sac_algorithm.py:307`):
the last transition of an episode that ended by **time limit** (done = 0) bootstraps from the row that
follows it, which is the first frame of the *next* episode, after the reset. The mask is right (a time-out
does not zero the future); the s' it bootstraps from is the wrong frame. Not quantified.

## 9. Image encoder

| Fact | Value | Source | Citation |
|---|---|---|---|
| Backbone | `lerobot/resnet10`, loaded with HF `AutoModel.from_pretrained` (pretrained) | **OVERRIDE** (default None ⇒ small from-scratch conv net) | `CUBE:156`; default `configuration_gaussian_actor.py:133`; `modeling_gaussian_actor.py:164-167, 534-556` |
| Frozen? | **yes**, `requires_grad=False` | =DEFAULT | `CUBE:157`; default `configuration_gaussian_actor.py:135`; `modeling_gaussian_actor.py:169-170, 528-531` |
| Feature caching | frozen backbone features computed once per batch and reused by all heads | code | `sac_algorithm.py:560-584` |
| Per-camera head | 512×4×4 feature map → learned spatial embedding (kernel 512×4×4×8) → Dropout 0.1 → Linear 4096→64 → LayerNorm → Tanh | dims VFF-computed | `CKPT/pretrained_model/model.safetensors` shapes; code `modeling_gaussian_actor.py:176-195` |
| State encoder | Linear 6→64 → LayerNorm → Tanh | | `modeling_gaussian_actor.py:207-213`; `CKPT` shape (64, 6) |
| latent_dim | **64** | **OVERRIDE** (default 256) | `CUBE:165`; default `configuration_gaussian_actor.py:149` |
| Shared encoder | yes (actor and critics); only the critic and discrete-critic losses train its non-frozen part | =DEFAULT | `CUBE:159`; `modeling_gaussian_actor.py:114-120, 453`; two optimizers step it: `HS/docs/2026-08-22-hilserl-study-plan.md:45` |
| Inputs | wrist + scene, 128×128 crops, ImageNet mean/std | | `CUBE:66-82, 99-122, 243-261` |
| Unused knobs | `state_encoder_hidden_dim` (256) is never read by the model; `image_encoder_hidden_dim` (32) only affects the unused default conv encoder | code | grep: only `modeling_gaussian_actor.py:495-516` reads the latter |

Parameter counts (lift run): policy-side learnable **891,081**, total policy params 5,796,873 (VFF
`HS/outputs/hilserl_lift_run1/logs/learner_lift_run1.log:464-465`; counted over `policy.parameters()` at
`learner.py:836-837`). That count **excludes** the two critic heads (234,498, algorithm-owned, VFF `CKPT/algorithm/model.safetensors`),
so trainable total ≈ 1.13 M (DERIVED: 891,081 + 234,498 = 1,125,579). The README's "about 891K parameters
are actually learned" (`HS/README.md:51-52`) therefore undercounts by the critic heads.

## 10. Reward

- **No reward classifier** in any real config (VFF: no `reward_classifier` key in `HS/configs/real/*`;
  default `reward_classifier: None` at `LR/envs/configs.py:300`; the classifier step is only built when
  configured, `LR/rl/gym_manipulator.py:470-478`).
- Reward = the operator's **Y button**: `REWARD = float(success)`, `DONE = terminate_episode or (terminate_on_success and success)`
  (VFF `LR/processor/hil_processor.py:513-517`; `terminate_on_success: true` at `CUBE:278`;
  "you are the reward function" `HS/NEXT.md:150`). Binary, sparse, terminal.
- Episode time limit: `control_time_s` 20 s (CUBE) / 10 s (LIFT) at `fps 10` ⇒ 200 / 100 steps, enforced
  by `TimeLimitProcessorStep` as truncation (VFF `CUBE:203, 277`; `LIFT:277`; `gym_manipulator.py:393, 452`).
- His docs: with this reward `loss_critic` "sits near 1e-3 whether learning or not"
  (VFF `HS/docs/2026-09-02-intervention-feedback-loop.md:51-52`); wandb summaries agree (0.9e-3 to 2.0e-3, §12).

## 11. Actor–learner plumbing

| Fact | Value | Citation |
|---|---|---|
| Control rate | 10 Hz, actor sleeps to `1/fps` each step | VFF `CUBE:203`; `actor.py:444-446` |
| Transitions sent | once per episode, at episode end | VFF `actor.py:403-413` |
| Weight push | learner pushes every `policy_parameters_push_frequency` **seconds** = 2 s (**OVERRIDE**; default 4, sim example 50) | VFF `CUBE:192`; default `configuration_gaussian_actor.py:59`; sim `HS/configs/sim/train_config.json:168`; time test `learner.py:420` |
| Weight pull | actor loads the latest pushed weights **only at episode boundaries** (plus one blocking pull before the first action) | VFF `actor.py:307-318, 406, 717-721` |
| Policy inference speed | wandb "Policy frequency [Hz]" ≈ 60–73 (far above the 10 Hz control rate) | VFF wandb summaries listed in §12 |

The README says the actor "pulls fresh weights back every 2 gradient steps" (`HS/README.md:47-48`). The code says
2 **seconds**, consumed at episode ends. The protocol doc has it right (`HS/docs/2026-08-01-hilserl-so101-protocol.md:347`).

---

## 12. Empirical facts

### 12.1 Throughput and what "UTD 2" really delivers

As written in NEXT.md (VFF `HS/NEXT.md:89-91`):

    actor collects 10 env steps/s; utd_ratio 2 wants 20 optimization steps/s
    run of 2026-08-24 delivered ~7.8  ->  effective UTD 0.78, not 2

Measured learner rates (VFF `HS/NEXT.md:283-287`): CPU buffers 7.8 Hz; GPU buffers sharing the GPU with
the LLM 9.0 Hz; GPU buffers, GPU free 10.0 Hz. "The learner is compute-bound" (`:287`).

**Correction from the code and logs.** Each logged "Optimization frequency loop [Hz]" tick is one
`update()` call (`learner.py:414-442`), and each call does `utd_ratio` = 2 critic steps (§6). So 7.8 Hz
means about 15.6 critic steps/s and 7.8 actor steps/s. Measured against the nominal 10 env steps/s, that is
**1.56 critic and 0.78 actor updates per env step**. NEXT.md's "0.78" is the actor-update ratio (equivalently
update() calls per step), not the critic UTD.

Measured against env steps actually collected over wall-clock time (VFF-computed: for each actor session,
learner loop ticks logged between the session's first and last episode end ÷ env steps in that window;
logs `HS/outputs/hilserl_*_actor/logs/*.log` and `HS/outputs/hilserl_*/logs/learner_*.log`):

| Session | env steps | wall-clock env steps/s | learner loops/s (wall-clock) | loops per env step | ⇒ critic updates per env step |
|---|---|---|---|---|---|
| cube run 1, 2026-08-26 | 21,893 | 6.26 | 6.87 | 1.10 | 2.19 |
| cube run 2, 2026-08-30 | 5,146 | 6.79 | 6.78 | 1.00 | 2.00 |
| lift, 2026-08-30 #1 | 9,691 | 5.09 | 7.35 | 1.44 | 2.89 |
| lift, 2026-08-30 #2 | 3,703 | 5.41 | 6.15 | 1.14 | 2.28 |
| lift, 2026-08-30 #3 | 13,838 | 5.54 | 5.37 | 0.97 | 1.94 |
| lift, 2026-09-02 #1 | 6,942 | 5.07 | 5.50 | 1.09 | 2.17 |
| lift, 2026-09-02 #2 | 9,528 | 5.24 | 5.35 | 1.02 | 2.04 |
| lift, 2026-09-02 #3 | 11,602 | 5.26 | 4.81 | 0.91 | 1.83 |

Two effects cancel. (a) The actor averages only about 5–7 env steps/s over wall-clock time, not 10, because
resets (`reset_time_s 5.0`, `CUBE:276`) and operator pauses count. (b) The logged Hz (median 8.36 over 62,877
lift ticks, 9.15 on 08-30 and 8.25 on 09-02, VFF-computed from `learner_lift_run1.log`) is higher than the
wall-clock loop rate because the timer excludes transition ingestion and checkpointing (`learner.py:394-414`).
**Net effect: the configured critic UTD of 2 is roughly what the rig delivered (1.8–2.9), with about one
actor update per collected transition.** The 2026-08-24 run has no surviving logs (its output dir was
`rm -rf`'d, `HS/NEXT.md:122`), so its exact wall-clock ratio cannot be recomputed.

Related: his guide's "roughly 6 to 7 Hz" learner figure (`HS/docs/hilserl-so101-guide.md:520`) is a
little below the logged medians but in line with the wall-clock column above.

### 12.2 Temperature trajectory (α₀ = 0.01, learned)

| Run / point | α | Citation |
|---|---|---|
| cube run 1, step 24,000 | 5.4e-4 | VFF `HS/outputs/hilserl_cube_run1/wandb/run-20260828_173450-opp47yi6/files/wandb-summary.json` |
| cube run 1, step 36,557 | 8.3e-4 | VFF `.../hilserl_cube_run1/wandb/run-20260829_092248-opp47yi6/files/wandb-summary.json` |
| cube run 2, step 5,389 | 2.7e-3 | VFF `.../hilserl_cube_run2/wandb/run-20260830_125733-pgnqqj1q/files/wandb-summary.json` |
| lift, step 18,838 | 7.0e-4 | VFF `.../hilserl_lift_run1/wandb/run-20260830_133236-v0sxt1i8/files/wandb-summary.json` |
| lift, step 30,000 | 1.08e-3 | VFF `.../run-20260902_132701-v0sxt1i8/files/wandb-summary.json` |
| lift, step 48,000 (checkpoint) | **1.04e-3** (log α = −6.8637) | VFF-computed `CKPT/algorithm/model.safetensors` key `log_alpha` |

So α drops by about 10× from its 0.01 start within the first ~20k steps and then hovers near 1e-3. His
study plan's red-flag threshold is α < 1e-4 within the first hour (`HS/docs/2026-08-22-hilserl-study-plan.md:313`),
and it was not crossed.

Loss magnitudes at those points: `loss_critic` 3.4e-4 to 2.0e-3; `loss_actor` −0.30 to −0.61 (same wandb files).

### 12.3 Intervention rates and outcomes

| Fact | Value | Citation |
|---|---|---|
| Cube, 2026-08-24 | 34 episodes, 29 rewarded (85%), "includes interventions … not autonomous yet" | VFF `HS/NEXT.md:54, 58` |
| Cube, 2026-08-26 session 1 | 99.1% of frames human-guided | VFF `HS/NEXT.md:213` |
| Cube, 2026-08-26 session 2 | 230 episodes, intervention 65.9%, 4,090 autonomous frames; success fell 74% → 30% across the session, tracking RB-hold time | VFF `HS/NEXT.md:253-261` |
| Sim reference | 100% after ~1,900 episodes / 32,000 steps; hardware ~200 episodes/hour | VFF `HS/NEXT.md:301-303` |
| Lift, final online buffer (step 48,000) | 240 episodes, 15,000 frames, **50.4%** of frames intervened | VFF-computed `HS/outputs/hilserl_lift_run1/dataset` (`complementary_info.is_intervention`) |
| Lift headline | episodes with < 5% human input: **63**; of those reached reward: **39 (62%)**; best 20-episode window 7/8 autonomous successes | VFF `HS/README.md:29-34`; 63/39 re-verified from the dump (VFF-computed) |
| Lift, all sessions | 911 episodes, 641 with reward 1 (operator-rescued included), 55,824 env steps over 6 actor sessions | VFF-computed from `HS/outputs/hilserl_lift_run1_actor/logs/actor_lift_run1.log` "Episode reward" lines |
| Feedback loop (lift, ep 188–247) | intervention 31% → 44% → 63% → 65%; autonomous episodes 7 → 3 → 2 → **0**; overall success read 90% while autonomous success was 0% | VFF `HS/docs/2026-09-02-intervention-feedback-loop.md:14-19, 45-47` |
| Same shape on cube insertion | success peaked 80% (ep 75–99), fell to 44% while intervention rose 50% → 60% | VFF `HS/docs/2026-09-02-intervention-feedback-loop.md:22-24` |
| Caveats | numbers come from the training buffer, not a held-out evaluation; cube start position roughly fixed | VFF `HS/README.md:36-40` |

---

## 13. Discrepancies found while verifying (for the authors, not the reader)

1. `HS/NEXT.md:89-91`: "effective UTD 0.78" compares update() calls with the nominal 10 Hz. Each call
   is 2 critic steps, and the wall-clock data rate is about 5–7 steps/s, so the measured critic UTD is about 2 (§12.1).
2. `HS/README.md:47-48`: the weight pull is every 2 seconds, consumed at episode end (§11), not "every 2 gradient steps".
3. `HS/README.md:51-52`: 891K is policy-side only; the critic heads add 234K (§9).
4. `HS/docs/2026-09-02-intervention-feedback-loop.md:59`: 3,000 was his config value, not a default. Also,
   commit `4bf99da`'s raise to 15,000 never reached the resumed lift run (§8).
5. `use_tanh_squash` is dead config: tanh is always on (§2).
6. `HS/docs/2026-08-22-hilserl-study-plan.md` line anchors are for submodule HEAD `1667afc2` and some have shifted.

---

## What this means for the chapters

- **Ch 6, SAC actor ("On your rig")**: Lucas's actor is exactly the textbook SAC actor. It is a
  state-dependent diagonal Gaussian over 3 end-effector deltas, sampled with `rsample`, always
  tanh-squashed, with the log-prob corrected by `2(log 2 − x − softplus(−2x))` per dimension. The σ
  clamp is on σ itself, [1e-5, 5], not on log σ (`modeling_gaussian_actor.py:461-474`;
  `torch/distributions/transforms.py:738`).
- **Ch 6, soft backup**: his target is `y = r + (1−done)·0.97·(min(Q̄₁,Q̄₂)(s',a') − α·logπ(a'|s'))`, with a'
  drawn from the **current** actor (there is no target actor) and the entropy term **on**
  (`use_backup_entropy: true`). That is the textbook SAC backup with clipped double-Q
  (`sac_algorithm.py:282-307`; `CUBE:26-27`).
- **Ch 6, temperature**: α starts at 0.01 (LeRobot default 1.0), is learned against a target entropy of
  −2.0 = −(3 continuous + 1 gripper)/2, and settled near 1e-3 by step 48,000 (log α = −6.86) on the lift
  run (`CUBE:47-48`; `sac_algorithm.py:115-125`; `CKPT/algorithm/model.safetensors`).
- **Ch 5, target networks / clipped double-Q**: 2 critic heads, min over both, τ = 0.005 applied after
  every critic step, so twice per update at UTD 2. The heads lag, but the encoder is the **same object**
  in online and target critics, so only half of the network is a real target network
  (`sac_algorithm.py:82, 90, 218, 267, 422-440`).
- **Ch 6, RLPD ingredients on the rig**: symmetric sampling is on (256 = 128 online + 128 offline),
  LayerNorm is in every critic layer, critic UTD = 2, and the ensemble is **2 critics with no subset**
  (RLPD: 10 with a random subset of 2). His rig runs a pared-down RLPD: one ingredient at full strength,
  one partly, one barely (`CUBE:7, 29-30, 49, 55`; `modeling_gaussian_actor.py:346`).
- **Ch 6, the UTD reality check**: the actor steps at 10 Hz within an episode but delivers about 5–7
  env steps/s over wall-clock time once resets are included. The learner logs about 8.4 update()/s (each =
  2 critic steps). Measured over whole sessions, that is **about 2 critic updates and about 1 actor update per
  collected transition** (range 1.8–2.9). The often-quoted "effective UTD 0.78" counts update() calls
  against the nominal 10 Hz (§12.1).
- **Ch 6, HIL-SERL = RLPD + a human**: interventions are written to **both** buffers
  (`learner.py:1037-1043`), the human's Y button is the reward (`hil_processor.py:517`; no classifier),
  and the gripper is a separate 3-way double-DQN critic (close/stay/open) acted on greedily
  (`sac_algorithm.py:356-390`; `modeling_gaussian_actor.py:86-89`).
- **Ch 6, result to quote**: lift task: from 30 demos (1,913 frames, about 3 minutes of robot time), at 48,000
  gradient steps, 63 episodes ran with < 5% human input and 39 of them (62%) succeeded. These are
  training-buffer numbers, not a held-out evaluation (`HS/README.md:19-40`, re-verified from the buffer dump).
- **Ch 6, a failure worth a box**: symmetric sampling only anchors on the demos if the demos stay in the
  buffer. On the lift run the offline ring held 3,000 frames. Every intervention was also written to it, so by
  the end it contained **only the last session's interventions and none of the 30 demos**. The fix to
  15,000 was silently ignored because a resumed run uses the checkpoint's stored config. Separately, the
  operator-rescue loop drove autonomous episodes from 7 to 0 per 15-episode window while overall success read
  90% (§8; `HS/docs/2026-09-02-intervention-feedback-loop.md:14-19, 45-47`).
- **Ch 6, why SAC cannot train a flow-matching VLA (rig anchor)**: his SAC needs a closed-form logπ(a|s)
  in three places: the backup (`sac_algorithm.py:304-305`), the actor loss (`:407`) and the temperature loss
  (`:419`). The tanh-Gaussian provides it by change of variables. Its policy emits exactly one 3-D action per
  step and refuses to produce chunks (`modeling_gaussian_actor.py:69-74`), and its whole trainable model is about 1.13 M
  parameters on top of a frozen ≈4.9 M-parameter ResNet-10 (DERIVED: 5,796,873 total − 891,081 learnable;
  `learner_lift_run1.log:464-465`; `CKPT/algorithm/model.safetensors`).
