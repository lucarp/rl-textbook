# Libraries notes (for refresher writers): which library trains which algorithm

Notes for writers, not reader prose. Everything verified 2026-12-14 unless a line says otherwise. Independently re-verified the same day by a second agent: corrections are inline, list in "## Verification log" at the end.
"(B)" = beyond the book. "rover venv" = /mnt/Storage/projects/rl-rover/.venv (SB3 2.9.0, gymnasium 1.3.0, torch 2.13.0).
Snippets live in /mnt/Storage/projects/rl/textbook/refresher/notes/snippets/ (header of each file = version + result).

**Source keys** (used in brackets below):
- [PYPI] `https://pypi.org/pypi/<pkg>/json`, latest version + upload date, queried 2026-12-14.
- [GH] `https://api.github.com/repos/<owner>/<repo>` (last push, archived flag) and `/contents/<dir>` listings, 2026-12-14.
- [SB3-SRC] rover venv `site-packages/stable_baselines3/...` (2.9.0), read + `inspect.signature`.
- [LR] vendored LeRobot `/mnt/Storage/projects/hil-serl/vendor/lerobot` @ 4cec234f (2026-08-30, v0.6.1); `src/lerobot/...` paths are relative to it. Upstream main diffed for the 4 SAC files, defaults unchanged (only import paths and doc config paths changed).
- [IL3] local Isaac Lab 3.0.0 checkout `/mnt/Storage/projects/anymald/IsaacLab` @ e3f7d9f (2026-10-19): `docs/source/concepts/reinforcement_learning.rst`.
- [IL-MIG] `/mnt/Storage/projects/isaaclab/IsaacLab` @ ffff603ea (2026-06-30): `docs/source/migration/migrating_to_isaaclab_3-0.rst:46-51`.
- [IL-CL] Isaac Lab main `source/isaaclab_rl/docs/CHANGELOG.rst` (raw GitHub, top entry 5.8.0 dated 2026-12-12).
- [C7] Context7 ids: `/dlr-rm/rl-baselines3-zoo`, `/huggingface/lerobot` (queried 2026-12-14).
- [README:x] the repo's README on its default branch, fetched raw 2026-12-14.
- [RUN] executed by me 2026-12-14, CPU, `CUDA_VISIBLE_DEVICES=""`.

---

## 1. Algorithm -> where to get it

Cells: name of the class/file, or "-" = not there. IL = Isaac Lab wrapper libraries. Sources in the cards (section 2).

| Algorithm | SB3 / contrib / SBX | CleanRL | LeRobot | IL: rsl_rl / skrl / rl_games | Brax / Playground | TorchRL | d3rlpy / CORL | Official / reference repo |
|---|---|---|---|---|---|---|---|---|
| REINFORCE (vanilla PG) | - | - | - | - | - | `ReinforceLoss` + `reinforce_trainer` | - | (Tianshou `PG`) |
| A2C | SB3 `A2C` | - | - | skrl `a2c` (standalone). NOT rl_games: IL3 docs list "A2C" for RL-Games, but rl_games' `a2c_continuous`/`a2c_discrete` are its PPO agents (README l.276); its true A2C was TF1-only and removed (README l.164-167) | - | `A2CLoss` | - | - |
| TRPO | contrib `TRPO` | - | - | skrl `trpo` (standalone) | - | - | - | (Tianshou `TRPO`) |
| PPO (+GAE) | SB3 `PPO`, SBX `PPO` | `ppo_continuous_action.py` (+ `_isaacgym`) | - | rsl_rl PPO (IL default), skrl PPO, rl_games PPO; IL also wraps SB3 PPO + TorchRL PPO | Brax `ppo` (unmaintained); Playground 1.x trains with rsl_rl PPO | `ClipPPOLoss`, GAE | - | - |
| AWR | - | - | - | - | - | - | - (d3rlpy `CRR` is a cousin) | xbpeng/awr (TensorFlow <2.0 + mujoco-py per its requirements.txt; last push 2020-05-30); RLlib `MARWIL` is the closest maintained relative |
| AWAC | - | - | - | - | - | - | d3rlpy `AWAC` [RUN]; CORL `offline/awac.py`, `finetune/awac.py` | not checked |
| IQL | - | - | - | - | - | `IQLLoss` | d3rlpy `IQL` [RUN]; CORL offline + finetune | not checked; also RLlib `IQL` |
| CQL | - | - | - | - | - | `CQLLoss` | d3rlpy `CQL`; CORL offline + finetune | also Tianshou, RLlib |
| TD3+BC | - | - | - | - | - | `TD3BCLoss` | d3rlpy `TD3PlusBC`; CORL `offline/td3_bc.py` | also Tianshou |
| Cal-QL | - | - | - | - | - | - | d3rlpy `CalQL`; CORL `finetune/cal_ql.py` | - |
| DDPG | SB3 `DDPG`, SBX `DDPG` | `ddpg_continuous_action.py` | - | skrl `ddpg` (standalone) | - | `DDPGLoss` | d3rlpy `DDPG` | - |
| TD3 | SB3 `TD3`, SBX `TD3` | `td3_continuous_action.py` | - | skrl `td3` (standalone) | - | `TD3Loss` | d3rlpy `TD3` | (FastTD3, below) |
| SAC | SB3 `SAC`, SBX `SAC` | `sac_continuous_action.py` | `gaussian_actor` policy + `sac` algorithm | rsl_rl SAC (>=6.0.0, 2026-11-20; IL main only); rl_games SAC; skrl `sac` (standalone) | Brax `sac` (unmaintained) | `SACLoss` | d3rlpy `SAC` | - |
| RLPD | - | - | HIL-SERL learner is RLPD-style (50/50 mix, LayerNorm; 2 critics) | - | - | `offline_to_online/train.py` = SAC with *annealed* offline share (not RLPD's fixed 50/50) | - | ikostrikov/rlpd (JAX) |
| SERL / HIL-SERL | - | - | `python -m lerobot.rl.learner` / `.actor` | - | - | - | - | rail-berkeley/serl (deprecated), rail-berkeley/hil-serl (JAX, Franka) |
| (B) TQC | contrib `TQC` [RUN], SBX `TQC` | - | - | - | - | `TQCLoss` | - | - |
| (B) CrossQ | contrib `CrossQ` [RUN], SBX `CrossQ` [RUN] | - | - | - | - | `CrossQLoss` | - | - |
| (B) DroQ / SimBa | SBX (DroQ = SAC config; `SimbaPolicy`) | - | - | - | - | - | - | - |
| (B) REDQ (RLPD's ensemble trick) | - | - | `num_subsample_critics` knob | - | - | `REDQLoss` | - | also Tianshou |
| (B) FastTD3 | - | (LeanRL = CleanRL+torch.compile, archived) | - | own repo runs on Isaac Lab (pins isaacsim 4.5.0) | own repo runs on Playground | - | - | younggyoseo/FastTD3 |
| (B) FlashSAC-style SAC | - | - | - | rsl_rl 6.x SAC "Inspired by FlashSAC" (`rsl_rl/algorithms/sac.py:37`); rl_games `algos_torch/flash_sac_network.py` + "FlashSAC options" for SAC (README l.468) | - | - | - | arXiv 2604.04539 (cited in rsl_rl docstring `sac.py:43-44`; paper not read) |

Excluded (B): BRO (naumix/BiggerRegularizedOptimistic, last push 2025-01-29 [GH]) and SimBa's own repo (SonyResearch/simba, last push 2025-02-25 [GH]): no maintained library ships them (SimBa only as SBX policy).

Book cross-refs that already compare libraries: §5.2.5 (SB3 `handle_timeout_termination=True` vs CleanRL storing only terminations; verified `common/buffers.py:193`), §5.7.3 (TD3 paper vs SB3 2.9.0 table, matches section 3 below), §6.5.5 (SB3 clamps log sigma to [-20, 2], `sac/policies.py:21-22`; LeRobot std_max 10), §6.7.3 (SAC paper vs SB3 vs CleanRL table), §7.4.1-7.4.3 (RLPD paper vs official HIL-SERL vs the reader's LeRobot config).

---

## 2. Library cards

### Stable-Baselines3 (SB3)
- What: reliable PyTorch implementations, one API (`Algo("MlpPolicy", env).learn(n)`).
- Algorithms (in `stable_baselines3/`: a2c ddpg dqn her ppo sac td3) [SB3-SRC].
- Version: 2.9.2 (2026-10-26) [PYPI]; rover venv has 2.9.0. Default arguments of PPO/SAC/TD3/A2C/DDPG are identical in 2.9.0 and 2.9.2 (signature diff, [RUN]). Requires Python >=3.10, torch >=2.8, gymnasium <2.0,>=0.29.1 (dist-info METADATA).
- Maintenance: "development is now focused on bug fixes and maintenance"; new algorithms go to sb3-contrib, faster variants to SBX [README:DLR-RM/stable-baselines3 l.49-51]; last push 2026-12-11 [GH].
- Install: `pip install stable-baselines3` (or `'stable-baselines3[extra]'`, which adds tensorboard, tqdm, rich plus opencv-python, pygame-ce, psutil, ale-py, pillow, pandas, matplotlib: 2.9.0 METADATA).
- Use when: single env or a few CPU envs (the rover: `make_vec_env(..., n_envs=8)` + `PPO("MlpPolicy", ...)`, `/mnt/Storage/projects/rl-rover/train_rover.py:9-14`; Lab 1 `labs/ppo-awr-awac/lab1_train_ppo.py`, SB3 defaults, 8 envs, 1M steps). Lab anchor: SB3 PPO defaults on rover, 3 seeds, final ep_rew_mean 66.4 / 65.6 / 74.4, median approx_kl ~0.006; `clip10` (`--clip-range 10`) runs blew up: median approx_kl 0.86 / 1.38 / 1.31, final ep_rew_mean 11.3 / -75.3 / -28.8 (`labs/ppo-awr-awac/results/lab1_summary.json`).
- Not for: thousands of GPU envs (use rsl_rl); offline RL (none); RLPD-style mixing (not built in).
- Snippets [RUN]: `sb3_ppo_pendulum.py`, `sb3_sac_pendulum.py`, `sb3_td3_pendulum.py` (2k steps each = call-path check only).
- Gotcha worth a box: SB3 `TD3` adds no exploration noise unless you pass `action_noise` (default `None`, `td3/td3.py:92`; book §5.7.2).

### sb3-contrib
- What: experimental algorithms with the SB3 API.
- Algorithms: ARS, CrossQ, MaskablePPO, QRDQN, RecurrentPPO, TQC, TRPO (`dir(sb3_contrib)`, [RUN]).
- Version 2.9.2 (2026-10-26) [PYPI]; last push 2026-10-26 [GH]. Install `pip install sb3-contrib`.
- Use when: the book's TRPO; or (B) TQC/CrossQ as drop-in SAC upgrades on the rover. Defaults: CrossQ lr 1e-3, `policy_delay=3`, no `tau` (no target nets); TQC `top_quantiles_to_drop_per_net=2`; TRPO lr 1e-3, `target_kl=0.01`, `n_steps=2048`, `batch_size=128` ([RUN] `inspect.signature`).
- Snippet [RUN]: `sb3contrib_tqc_crossq_pendulum.py` (2k steps, seed 0: TQC -1067, CrossQ -165; one seed, not a benchmark).

### SBX (Stable-Baselines3 in JAX)
- What: SB3 API, JAX backend, "proof of concept" with recent algorithms [README:DLR-RM/stable-baselines3 l.104].
- Algorithms: SAC (+SAC-N), TQC, DroQ (SAC config), PPO, DQN, TD3, DDPG, CrossQ, SimBa (`policy="SimbaPolicy"`); off-policy parameter resets via `param_resets=[...]` [README:araffin/sbx l.12-24, 138-150].
- Version: sbx-rl 0.28.0 (2026-07-24) [PYPI]; last push 2026-10-27 [GH]. Install `pip install sbx-rl` (pulled jax 0.11.2 CPU, [RUN]).
- Use when: same code as SB3 but faster single-env off-policy training. Not for: massively parallel sims.
- Snippet [RUN]: `sbx_sac_crossq_pendulum.py` (SAC 5.4 s train time for 2k steps; CrossQ 27-29 s incl. JIT: 27.4 s first run, 28.7 s on re-run; returns identical across runs).

### RL Baselines3 Zoo (rl_zoo3)
- What: training/tuning/benchmark CLI + tuned hyperparameter YAMLs for SB3 (and SBX via a registration file).
- Version 2.9.2 (2026-10-26) [PYPI]; last push 2026-11-14 [GH]. Install `pip install rl_zoo3`.
- Command: `python -m rl_zoo3.train --algo ppo --env CartPole-v1 --eval-freq 10000 --save-freq 50000` [C7 /dlr-rm/rl-baselines3-zoo].
- Use when: you want known-good hyperparameters. Example: Pendulum-v1 tuned budgets are SAC/TD3/TQC/CrossQ 20,000 steps, PPO 1e5 steps with `n_envs: 4` (`hyperparams/{sac,td3,tqc,crossq,ppo}.yml`, raw GitHub).

### CleanRL (and LeanRL)
- What: single-file implementations, one algorithm variant per file; for reading and hacking.
- Continuous-control files: `ppo_continuous_action.py`, `ppo_continuous_action_isaacgym/`, `rpo_continuous_action.py`, `sac_continuous_action.py`, `td3_continuous_action.py`, `ddpg_continuous_action.py` (+ `_jax` variants for TD3/DDPG); no A2C, TRPO, REINFORCE, offline files [GH contents `cleanrl/`].
- Version: PyPI `cleanrl` 1.2.0 is from 2023-05-22 and requires Python <3.11 [PYPI]; the repo is the product: `git clone https://github.com/vwxyzjn/cleanrl.git && cd cleanrl && uv pip install .` then `uv run python cleanrl/ppo.py ...` [README:vwxyzjn/cleanrl l.51-56]. Last push 2026-04-20 [GH]: alive but slow.
- Use when: re-reading an algorithm line by line (book §6.7.3 already tabulates its SAC defaults). Not for: a maintained dependency.
- LeanRL: real (fork of CleanRL with `torch.compile` + cudagraphs for PPO, SAC, TD3 `*_torchcompile.py`) [README:meta-pytorch/LeanRL], but **archived** on 2026-10-01 (repo banner "archived by the owner on Oct 1, 2026"); last push 2025-08-22 [GH]. Mention only as "speed tricks reference".

### LeRobot (SAC + HIL-SERL)
- What: Hugging Face robot-learning library; its RL stack is an actor/learner SAC over gRPC with human interventions.
- Structure at the vendored commit and on upstream main: policy = `gaussian_actor` (`src/lerobot/policies/gaussian_actor/`), algorithm = `sac` (`src/lerobot/rl/algorithms/sac/`), entry points `src/lerobot/rl/learner.py`, `actor.py`, `gym_manipulator.py` [LR]; same layout upstream [GH contents `src/lerobot/rl`]. Only RL algorithm: SAC (`rl/algorithms/` holds just `sac`).
- Version: vendored 0.6.1 (pyproject.toml:28); PyPI 0.7.1 (2026-12-10), Python >=3.12 [PYPI]; main says 0.7.2. Install `pip install -e ".[hilserl]"` (docs `hilserl.mdx:58`); extra = transformers, dataset, gym-hil, grpcio, placo (+pygame upstream).
- Launch (documented): learner first, then actor, same config:
  `python -m lerobot.rl.learner --config_path rl/train_config.json` / `python -m lerobot.rl.actor --config_path rl/train_config.json` [C7 /huggingface/lerobot; upstream hilserl.mdx:888, 903]. Vendored docs use `src/lerobot/configs/train_config_hilserl_so100.json` (`learner.py:28`, `actor.py:27`); upstream now downloads configs with `hf download lerobot/config_examples rl/env_config.json rl/train_config.json --repo-type dataset --local-dir .` (upstream hilserl.mdx:367). Config keys: `policy.type="gaussian_actor"`, top-level `algorithm.type="sac"` (hilserl.mdx:825-826).
- Docs' tuning advice: `temperature_init` start at 1e-2 ("too high can make human interventions ineffective"); `policy_parameters_push_frequency` default 4 s, try 1-2 s; `storage_device="cuda"` if GPU memory allows (vendored hilserl.mdx:932-934).
- Sim sandbox: `gym_hil` Franka PandaPickCube envs (`docs/source/hilserl_sim.mdx:47-49`).
- Use when: the real SO-101 arm with gamepad interventions (the reader's rig; his configs in `/mnt/Storage/projects/hil-serl/configs/real/`).

### Isaac Lab RL wrappers
- Isaac Lab: PyPI `isaaclab` 3.0.0 (2026-10-19), Python >=3.12,<3.13 [PYPI].
- Libraries Isaac Lab 3.0 wraps (docs table) [IL3]: **RSL-RL** ("start with RSL-RL"; PPO, teacher-student distillation, symmetry augmentation, RND, recurrent/CNN policies; included by default), **skrl** (PPO, AMP, IPPO, MAPPO; PyTorch or JAX), **RL-Games** (PPO, SAC, A2C, population-based training), **Stable-Baselines3** (PPO; "best suited to smaller experiments"), **RLinf** (RL fine-tuning of VLAs: GR00T, OpenVLA), **TorchRL** (PPO reference runner). Backend list in code: model_based, rl_games, rlinf, rsl_rl, sb3, skrl, torchrl (`isaaclab_rl/entrypoints/api.py:15`, main); the 3.0.0 checkout's `api.py:15` has six (no `model_based`).
- Command form depends on version:
  - 2.x: `./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Cartpole-v0` [IL-MIG l.47-48] (add `--headless`: an AppLauncher flag, `source/isaaclab/isaaclab/app/app_launcher.py:489` in the [IL-MIG] checkout).
  - 3.0: `./isaaclab.sh train --rl_library rsl_rl --task Isaac-Cartpole-v0` [IL-MIG l.50-51]; 3.0 docs use `uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole` (headless by default, logs in `logs/rsl_rl/`), extras `uv run --extra skrl|rl-games|sb3|torchrl isaaclab train --rl_library <lib> --task ...`; smoke test `--num_envs 64 --max_iterations 10` [IL3].
  - LeIsaac (local `/mnt/Storage/projects/leisaac`, commit 24d3bcd 2026-04-15) pins `isaaclab[isaacsim,all]==2.3.0` in its optional extra `isaaclab` (`source/leisaac/pyproject.toml:41`, under `[project.optional-dependencies]`), so a LeIsaac-based stack uses the 2.x form.
- SAC inside Isaac Lab: RL-Games SAC (docs table). RSL-RL SAC configs landed on main in isaaclab_rl 5.5.0 (2026-12-03), with `--agent sac` short names in 5.7.0 (2026-12-10) [IL-CL]: newer than the 3.0.0 release. Treat as bleeding edge.
- rsl_rl itself: `rsl-rl-lib` 6.1.0 (2026-12-07) [PYPI]; README: "PPO, SAC, and Student-Teacher Distillation"; install `pip install rsl-rl-lib` [README:leggedrobotics/rsl_rl l.16, 38]; v6.0.0 (2026-11-20) "adds Soft Actor-Critic ... incorporates many ideas from FlashSAC ... CUDA graph acceleration" [GH releases]. Algorithms dir: `distillation.py ppo.py sac.py` [GH].
- skrl: 2.1.2 (2026-11-14) [PYPI]; rl_games: PyPI 1.6.5 (2026-02-20) but repo active (latest master commit 2026-12-06, `commits.atom`) and README "PPO and SAC in PyTorch, thousands of environments per GPU" [README:Denys88/rl_games l.4]. Its PyTorch agents are PPO (`a2c_continuous`, `a2c_discrete`, README l.276) and SAC (`sac_agent.py`); no separate A2C.

### MuJoCo Playground / Brax
- **Brax is unmaintained**: "`brax` is no longer being maintained ... MuJoCo Warp is the successor to MJX-JAX and brax" [README:google/brax l.4]. Last PyPI 0.14.2 (2026-03-15) [PYPI]. Agents dir: apg, ars, bc, es, ppo, sac [GH]. (The repo still receives commits, latest 2026-12-05 via `commits.atom`; it is not archived. Use the README's word, "no longer maintained", not "archived".)
- **Playground 1.x changed stack**: built on reaf-sim, MuJoCo, MuJoCo Warp; trains with **RSL-RL (PyTorch)**; the JAX/MJX/Brax envs live in `rss2025/` and "are no longer uploaded to PyPI after `playground==0.2.0`" [README:google-deepmind/mujoco_playground l.10, 54]. `mujoco_playground/rl/` contains only `rsl_rl`; `rss2025/learning/` keeps `train_jax_ppo.py` (Brax PPO) and `train_rsl_rl.py` [GH].
- Version: `playground` 1.1.0 (2026-11-23), Python >=3.12,<3.15 [PYPI]; `mujoco` / `mujoco-mjx` 4.1.0 (2026-12-01) [PYPI].
- Relevant to the reader: an **SO-101** pick-cube task with real-arm deploy:
  `uvx --default-index https://pypi.org/simple --python 3.14 "playground[rl]>=1.1" train rsl_rl --env=SO101PickCube --logdir=/tmp/rslrl_logs/so101_pick_cube --overrides='{"nworld": 64}'` (CPU form, README l.93-97). GPU: on a CUDA 13 driver the same command without the override runs 8,192 parallel envs (l.139-143); on a CUDA 12 driver add `--index https://download.pytorch.org/whl/cu129 -f https://github.com/NVIDIA/warp/releases/expanded_assets/v1.18.0 --with "warp-lang==1.18.0+cu12"` (l.113-120). Real-arm deploy in the README is for the wrist-camera policy: train `--env=SO101PickCubeVision`, then `uvx ... "playground[so101,rl]>=1.1" deploy so101_pick_cube --mode=real --checkpoint=<vision logdir>` (l.160-173). Not executed.

### TorchRL
- What: PyTorch-native RL components (TensorDict, collectors, losses) + "SOTA implementations" scripts.
- Version 0.15.0 (2026-11-10) [PYPI]; last push 2026-12-14 [GH]. Install `pip install torchrl`.
- Losses in `torchrl/objectives/`: a2c, cql, crossq, ddpg, iql, ppo, redq, reinforce, sac, td3, td3_bc, tqc, plus bc, gail, dqn, dreamer, decision_transformer, fql, tdmpc2 (no AWAC, no Cal-QL) [GH]. Scripts in `sota-implementations/` include iql, cql, td3_bc, sac, td3, crossq, redq, tqc, ppo, a2c, ddpg, `offline_to_online` [GH].
- `offline_to_online/train.py`: "Warm-starts SAC on an offline dataset (D4RL/Minari) and fine-tunes it online ... offline fraction is annealed to zero" (docstring, raw GitHub main).
- 0.15 adds `buffer.export(...)` to exchange trajectory data with LeRobot / HF Datasets [README:pytorch/rl "What's new in 0.15"].
- Use when: building a custom algorithm in maintained PyTorch; Isaac Lab ships a TorchRL PPO runner [IL3].

### d3rlpy
- What: offline (and online) RL library with a uniform `Config().create(); fit(dataset)` API.
- Continuous offline algorithms: BC, AWAC, BCQ, BEAR, CQL, CRR, PLAS, TD3+BC, PRDC, IQL, Cal-QL, ReBRAC, Decision Transformer, QDT, TACR; online DDPG, TD3, SAC [README:takuseno/d3rlpy l.88-112; `dir(d3rlpy.algos)`, RUN].
- Offline-to-online: train with `fit(dataset)`, then `fit_online(env, buffer=..., n_steps=...)` (signature [RUN]); README shows `sac.fit_online(env, buffer, n_steps=1000000, eval_env=eval_env)`.
- Version 2.8.1, released 2025-03-02 [PYPI]; last push 2025-09-10 [GH]: slow maintenance. **Pins `gymnasium==1.0.0` and pulls old `gym` 0.26.2** (dist-info METADATA, [RUN]): do not install into the rover venv (gymnasium 1.3.0); use its own venv.
- Defaults read [RUN]: IQL batch 256, expectile 0.7, weight_temp 3.0, max_weight 100; AWAC batch 1024, `lam` 1.0, 2 critics, lr 3e-4.
- Snippet [RUN]: `d3rlpy_iql_awac_tiny.py` (both fit + predict). AWAC actor loss ~4e4 is NOT a temperature effect: d3rlpy's AWAC weights are `softmax(A/lam) * N` over the batch (Q - V, not standardized) and `actor_loss = -(log_probs * weights).sum()`, a sum over the batch (`algos/qlearning/torch/awac_impl.py:61, 104-106`, 2.8.1). Its size barely moves with lam (4.2e4 / 5.4e4 / 5.5e4 / 5.6e4 at lam 1 / 10 / 100 / 1e4, re-run 2026-12-15). Read its trend, not its size.

### CORL
- What: single-file offline and offline-to-online implementations (CleanRL style), D4RL benchmarks.
- Offline + offline-to-online: CQL, AWAC, IQL, ReBRAC; offline-to-online only: SPOT, Cal-QL; offline only: BC, BC-10%, TD3+BC, DT, SAC-N, EDAC, LB-SAC [README:corl-team/CORL l.46-61].
- Install: `pip install -r requirements/requirements_dev.txt` or the Dockerfile [README l.34-38]. Not on PyPI.
- Maintenance: corl-team/CORL last push 2024-02-10; original tinkoff-ai/CORL archived [GH]. Not installed/tested.
- Use when: reading clean AWAC/IQL/Cal-QL fine-tuning code next to the book. Not for: a dependency.

### Official RLPD repo (ikostrikov/rlpd)
- JAX code for "Efficient Online Reinforcement Learning with Offline Data"; install via conda Python 3.9 + `pip install -r requirements.txt` [README:ikostrikov/rlpd].
- Command: `XLA_PYTHON_CLIENT_PREALLOCATE=false python train_finetuning.py --env_name=halfcheetah-expert-v0 --utd_ratio=20 --start_training 5000 --max_steps 250000 --config=configs/rlpd_config.py --project_name=rlpd_locomotion`; antmaze (`antmaze-umaze-v2`) uses `--max_steps 300000` and adds `--config.backup_entropy=False --config.hidden_dims="(256, 256, 256)" --config.num_min_qs=1` [README l.23-42]. Stack: `jax[cuda]>=0.3.13`, flax, `gym[mujoco]>=0.21,<0.24` (requirements.txt).
- Last push 2023-02-13 [GH]: frozen reference. Not tested.

### SERL / HIL-SERL (rail-berkeley)
- SERL: "This repo is being deprecated. Please check out ... HIL-SERL" [README:rail-berkeley/serl l.14]; agents DRQ, SAC, BC; actor/learner over agentlace.
- HIL-SERL: JAX (`jax[cuda12_pip]==0.4.35`), conda Python 3.10, `serl_launcher` agents SAC, BC; Franka robot infra [README:rail-berkeley/hil-serl l.26-84]. Both last pushed 2025-10-27 [GH].
- Use as: the reference the book's §7.4.3 compares against; for an SO-101, LeRobot's port is the practical route.

### FastTD3 (B)
- younggyoseo/FastTD3, last push 2026-05-16 [GH]. "Similar or better wall-time-efficiency to PPO" on IsaacLab and MuJoCo Playground tasks; options SimbaV2 (2025-06-15), SimNorm (2026-05-15) [README]. Its Isaac Lab env pins `isaacsim[all,extscache]==4.5.0` and Playground env pins `jax==0.4.35` + a customized Playground [README l.75-89]: not aligned with Isaac Lab 3.0 or Playground 1.x. Not tested.

### One-liners
- **Tianshou** 2.1.0 (2026-12-04) [PYPI], "version 2 is a complete overhaul"; PG, NPG, A2C, TRPO, PPO, DDPG, TD3, SAC, REDQ, BCQ, CQL, TD3+BC, GAIL, GAE, HER [README:thu-ml/tianshou l.13-69]. Among the libraries surveyed here, the only one with plain PG (REINFORCE) and TRPO and offline RL in one place (TorchRL has REINFORCE + offline but no TRPO; skrl has TRPO but neither PG nor offline).
- **RLlib** (ray 2.61.0, 2026-12-05) [PYPI]: PPO, APPO, IMPALA, DQN/Rainbow, SAC, DreamerV3, BC, CQL, IQL, MARWIL, plus a curiosity-exploration entry (docs.ray.io/en/latest/rllib/rllib-algorithms.html via WebFetch, re-fetched by verifier). Cluster-scale; overkill for the reader.
- **skrl standalone** 2.1.2 [PYPI]: PyTorch, JAX and NVIDIA Warp backends [README:Toni-SM/skrl l.25]; torch agents a2c, amp, cem, ddpg, ddqn, dqn, ppo, q_learning, rpo, sac, sarsa, td3, trpo [GH contents `skrl/agents/torch`].

---

## 3. Defaults tables

### SB3 2.9.0 (= 2.9.2), from [SB3-SRC] (paths under `site-packages/stable_baselines3/`)

| | PPO (`ppo/ppo.py:84-100`) | SAC (`sac/sac.py:95-113`) | TD3 (`td3/td3.py:84-99`) |
|---|---|---|---|
| learning rate | 3e-4 | 3e-4 (actor, critics, alpha) | 1e-3 |
| batch | 64 minibatch | 256 | 256 |
| rollout / buffer | `n_steps` 2048 per env | 1,000,000 | 1,000,000 |
| epochs / updates | `n_epochs` 10 | `train_freq` 1, `gradient_steps` 1 (UTD 1) | same; `policy_delay` 2 |
| gamma; lambda | 0.99; `gae_lambda` 0.95 | 0.99 | 0.99 |
| clip / tau | `clip_range` 0.2, `clip_range_vf` None | `tau` 0.005 | `tau` 0.005 |
| entropy | `ent_coef` 0.0 | `ent_coef="auto"` (init 1.0, `sac.py:182`), `target_entropy="auto"` = -dim(A) (`sac.py:169-171`) | n/a |
| other | `vf_coef` 0.5, `max_grad_norm` 0.5, `normalize_advantage` True, `target_kl` None | `learning_starts` 100, `n_steps` 1 (n-step return off; the option exists since SB3 2.7.0, 2025-07-25, `docs/misc/changelog.md`) | `learning_starts` 100, `target_policy_noise` 0.2, `target_noise_clip` 0.5, `action_noise` None |
| networks | pi [64,64], vf [64,64], Tanh, `ortho_init` True, `log_std_init` 0.0 (`common/policies.py:454-457, 500`) | [256,256] ReLU, `n_critics` 2 (`sac/policies.py:220, 230, 245`); log sigma clamped [-20, 2] (`:21-22`) | [400,300] ReLU, `n_critics` 2 (`td3/policies.py:120, 126, 145`) |

A2C (`a2c/a2c.py:70-78`): lr 7e-4, `n_steps` 5, gamma 0.99, `gae_lambda` 1.0, `ent_coef` 0.0, `vf_coef` 0.5, `max_grad_norm` 0.5, RMSprop (`use_rms_prop` True, eps 1e-5), `normalize_advantage` False. DDPG (`ddpg/ddpg.py:61-73`): lr 1e-3, buffer 1e6, batch 256, tau 0.005, gamma 0.99, `learning_starts` 100; implemented as TD3 with `policy_delay=1` (`:104`).

### LeRobot SAC (vendored 4cec234f, confirmed by instantiating `SACAlgorithmConfig()` in `/mnt/Storage/projects/hil-serl/.venv`, [RUN])

| setting | library default (file:line) | reader's lift config (`hil-serl/configs/real/train_config_lift.json:line`) |
|---|---|---|
| actor / critic / temperature lr | 3e-4 each (`rl/algorithms/sac/configuration_sac.py:46-50`) | - |
| discount | 0.99 (`:54`) | 0.97 (`:26`) |
| entropy in target (`use_backup_entropy`) | True (`:56`) | true (`:27`) |
| target update weight (tau) | 0.005 (`:58`) | - |
| critics; subsample | 2; None = min over all (`:62, :64`; min at `sac_algorithm.py:303`) | 2 (`:29`) |
| temperature_init | 1.0 (`:72`) | 0.01 (`:47`) |
| target entropy | None -> -abs(A)/2, gripper counts 1 (`:76`; `sac_algorithm.py:120-125`) | null (`:48`) |
| UTD ratio | 1 (`:80`); counts critic steps per `update()` call (`sac_algorithm.py:201`) | 2 (`:49`) |
| policy_update_freq | 1 (`:82`) | - |
| grad clip norm | 40.0 (`:84`) | 10.0 (`:51`) |
| actor objective | min over critics (`sac_algorithm.py:405`) | - |
| batch; online share | `batch_size` 8 in base `TrainPipelineConfig` (`configs/train.py:102`); `online_ratio` 0.5 (`rl/train_rl.py:41`) | 256 (`:7`); 0.5 (`:55`) |
| hidden layers | actor and critic [256,256] (dataclasses `CriticNetworkConfig` / `ActorNetworkConfig` at `policies/gaussian_actor/configuration_gaussian_actor.py:65, 72`; the critic's instance is `critic_network_kwargs` on the SAC algorithm config, `configuration_sac.py:66`) | - |
| LayerNorm | every MLP layer: Linear -> (Dropout) -> LayerNorm -> activation; activation SiLU by default (`policies/gaussian_actor/modeling_gaussian_actor.py:327, 346`; `CriticHead` `sac_algorithm.py:602`) | - |
| actor head | tanh-squashed Gaussian, std in [1e-5, 10] (`policies/gaussian_actor/configuration_gaussian_actor.py:78-80`) | - |
| buffers | online 100,000, offline 100,000, learning starts after 100 steps (`configuration_gaussian_actor.py:155, 157, 161`) | 15,000 / 15,000 (`:161-162`) |
| vision encoder | None, frozen if set; docs suggest `lerobot/resnet10` for HIL-SERL (`configuration_gaussian_actor.py:132-135`) | `lerobot/resnet10` (`:156`) |
| weight push | every 4 s, gRPC port 50051 (`configuration_gaussian_actor.py:58-59`) | 2 s (`:192`) |

Book §7.4.1 has the as-run picture (e.g. offline ring "3,000 frames, as run", measured ~2 critic and ~1 actor update per transition, §7.4.2); use the book for what ran, this table for what the library defaults are.

### rsl_rl PPO
- Class defaults (upstream main `rsl_rl/algorithms/ppo.py:47-63`, raw GitHub): `num_learning_epochs` 5, `num_mini_batches` 4, `clip_param` 0.2, gamma 0.99, lam 0.95, `value_loss_coef` 1.0, `entropy_coef` 0.01, lr 1e-3, `max_grad_norm` 1.0, `use_clipped_value_loss` True, `schedule="adaptive"`, `desired_kl` 0.01.
- Isaac Lab's `RslRlPpoAlgorithmCfg` leaves these MISSING (`isaaclab_rl/rsl_rl/rl_cfg.py:171-207` [IL3 checkout]); each task sets them. Two typical tasks [IL3 checkout, `source/isaaclab_tasks/isaaclab_tasks/core/`]:
  - ANYmal-D rough (`velocity/config/anymal_d/agents/rsl_rl_ppo_cfg.py:21-50`): `num_steps_per_env` 24, actor/critic [512,256,128] ELU, init std 1.0, epochs 5, minibatches 4, lr 1e-3 adaptive, gamma 0.99, lam 0.95, entropy 0.005, desired_kl 0.01, max_grad_norm 1.0, clip 0.2.
  - Franka lift (`lift/config/franka/agents/rsl_rl_ppo_cfg.py:18-51`): same except gamma 0.995, lam 0.90, `num_steps_per_env` 32, obs normalization on, 15,000 iterations.
- Contrast for writers: SB3 PPO = 2048 steps/env, 10 epochs, fixed lr 3e-4, entropy 0, small [64,64] Tanh nets; rsl_rl = 24-32 steps/env x thousands of envs, 5 epochs, KL-adaptive lr 1e-3, bigger ELU nets.

---

## 4. Recommendation draft (per situation)

1. **Re-read an algorithm**: CleanRL single files (`ppo_continuous_action.py`, `sac_continuous_action.py`, `td3_continuous_action.py`), CORL (`offline/awac.py`, `offline/iql.py`, `finetune/cal_ql.py`), and his own labs (Labs 2-5 are hand-built PyTorch: `rl-rover/labs/ppo-awr-awac/lab2_awr.py`, `lab3_awac.py`, `lab4_sac.py`, `lab5_rlpd.py`). AWR has no maintained library home; the lab is the best reference.
2. **Rover-like single env on CPU**: SB3 (already in the rover venv; PPO as now). For sample efficiency try SB3 SAC, then sb3-contrib CrossQ/TQC (same API, one import). RL Zoo for tuned starting points. Small MLPs: keep `device="cpu"` (the Lab 1 script does, with one torch thread per run).
3. **Isaac Lab, thousands of GPU envs, PPO**: rsl_rl (Isaac Lab's own advice [IL3]; core tasks default to RSL-RL when `--rl_library` is omitted, `source/isaaclab_tasks/docs/CHANGELOG.rst:1080` in the IL3 checkout). Check the Isaac Lab version first: LeIsaac pins 2.3.0 (per-library script form); 3.0 uses `isaaclab train --rl_library rsl_rl`. Off-policy there: RL-Games SAC (stable) or rsl_rl SAC (main only, Dec 2026). For the LeHome VLA side, Isaac Lab lists RLinf (VLA RL fine-tuning) but that is a different method family from PPO/SAC.
4. **Offline from logs, then online**: d3rlpy in its own venv (IQL or AWAC offline, then `fit_online`; Cal-QL if fine-tuning collapses). If a maintained PyTorch stack matters more: TorchRL IQL/CQL/TD3+BC + its offline-to-online SAC trainer, and its LeRobot dataset export. CORL to read, not to depend on.
5. **Real SO-101 with interventions (HIL-SERL)**: LeRobot (`lerobot.rl.learner` + `lerobot.rl.actor`, `gaussian_actor` + `sac`). It is the only maintained PyTorch implementation of the HIL-SERL loop found; official HIL-SERL/SERL/RLPD are JAX references (Franka-centric, older pins). Upgrade note: PyPI is at 0.7.1; SAC defaults on main match the vendored copy.
6. **JAX speed**: SBX for single-env off-policy (runs on CPU JAX, [RUN]). Do not start new work on Brax (unmaintained) or Playground's JAX/MJX envs (frozen in `rss2025/`, PyPI <=0.2.0). Playground 1.x is now MuJoCo Warp + RSL-RL PyTorch, and has a ready SO-101 pick-cube task with real deploy, a strong candidate for an SO-101 sim-to-real side project. For massively parallel off-policy, FastTD3 is the known recipe, but its pinned stacks are older.

---

## 5. Uncertain / could not verify

- (Resolved by verifier, kept for traceability) **rl_games "A2C"**: no distinct A2C. README l.164-167: A2C was "Implemented in Tensorflow 1.x (was removed in this version)"; README l.276 calls `a2c_continuous`/`a2c_discrete` "the PPO agents". Write "rl_games: PPO and SAC".
- **rl_games last push 2026-12-12**: the first agent's GitHub-API value could not be re-read (API rate limit); the default branch's newest commit is 2026-12-06 (`commits.atom`). The push may have been to another branch. Use "active in Dec 2026", not an exact date.
- **rsl_rl SAC in Isaac Lab**: only in the main-branch changelog (isaaclab_rl 5.5.0+, Dec 2026), not in the 3.0.0 release; not run. FlashSAC paper (arXiv 2604.04539) not read; claims come from rsl_rl's docstring and v6.0.0 release notes.
- **Which Isaac Lab version the LeHome capstone uses**: LeIsaac pins 2.3.0; the LeHome digest (`textbook/research/lehome-digest.md`) does not state a version. Writers should show both command forms.
- **Isaac Lab SB3 wrapper**: docs table lists PPO only; SAC via SB3 inside Isaac Lab not tested.
- **CORL, RLPD, SERL, HIL-SERL, FastTD3, Playground, rsl_rl, skrl, rl_games, TorchRL, Tianshou, RLlib**: not installed or run here; facts come from READMEs, PyPI, GitHub listings.
- **Official AWAC / IQL reference repos**: not checked (left "-" / "not checked" in the table).
- **LeRobot 0.7.1 vs vendored 0.6.1**: only `configuration_sac.py`, `configuration_gaussian_actor.py`, `train_rl.py`, `data_mixer.py` and `hilserl.mdx` were diffed against main; other RL files (learner, actor, buffer) may have changed.
- **RLlib**: the algorithm list comes from a WebFetch summary of the docs page (re-fetched independently, same list); which API stack each uses was not confirmed.
- (Resolved by verifier) **SB3 `n_steps` (n-step returns) for SAC/TD3/DDPG**: introduced in SB3 2.7.0 (2025-07-25), "n-step returns for all off-policy algorithms" (`DLR-RM/stable-baselines3` `docs/misc/changelog.md`); same release added it to sb3-contrib and SBX.
- **Snippet results** are 2k-step smoke tests with one seed; they show the call path works, not performance. The CrossQ-vs-SAC gap at 2k steps on Pendulum is one seed and must not be presented as a benchmark.
- **d3rlpy future**: no release since 2025-03-02; it still ran on torch 2.15.0 CPU, but its `gymnasium==1.0.0` pin may conflict with newer stacks.

---

## Verification log

Independent re-check, 2026-12-14. Method: each claim was re-read from a primary source, not from this file. Sources: the installed code (rover venv SB3 2.9.0; a fresh scratch venv built with `uv` containing SB3 2.9.2, sb3-contrib 2.9.2, sbx-rl 0.28.0, jax 0.11.2, d3rlpy 2.8.1, torch 2.15.0+cpu; the hil-serl venv for LeRobot); the vendored LeRobot @ 4cec234f; the local Isaac Lab and LeIsaac checkouts; the PyPI JSON API; raw GitHub READMEs and files on default branches; the GitHub HTML (tree listings, `commits.atom`, release pages, archived banner); Context7 (`/dlr-rm/rl-baselines3-zoo`, `/huggingface/lerobot`); one WebFetch (RLlib docs). The GitHub REST API rate limit (60/h, unauthenticated) ran out after 11 repos. For the other 13, the "last push" dates were re-checked against the newest default-branch commit in `commits.atom`. They agree with the stated dates except rl_games (see below).

**Snippets re-run** (all outputs went to the scratchpad only, CPU, `CUDA_VISIBLE_DEVICES=""`):
- Rover venv (SB3 2.9.0): `sb3_ppo_pendulum.py` -1098 +/- 303 (2.7 s), `sb3_sac_pendulum.py` -1087 +/- 56 (9.6 s), `sb3_td3_pendulum.py` -1272 +/- 22 (7.8 s). All three match the headers exactly (seeded).
- Fresh venv: `sb3contrib_tqc_crossq_pendulum.py` TQC -1067 +/- 55, CrossQ -165 +/- 85 (68 s), exact match. `sbx_sac_crossq_pendulum.py` SAC -1076 +/- 59 (5.4 s), CrossQ -170 +/- 92 (28.7 s vs 27.4 s stated), returns match. `d3rlpy_iql_awac_tiny.py` IQL critic_loss 6.99, AWAC actor_loss 4.13e4, both predict, 7.2 s wall (header says 6 s). Match.
- SB3 2.9.0 vs 2.9.2: all 156 constructor defaults of PPO/SAC/TD3/A2C/DDPG/DQN are identical (`inspect.signature` diff).
- A fresh `uv pip install d3rlpy` again resolved `gymnasium==1.0.0` and `gym==0.26.2`. d3rlpy METADATA: `gymnasium ==1.0.0`, `gym >=0.26.0`. Confirmed.

**Claims changed (old -> new, source):**
1. LeanRL "archived (2025-08-22)" -> archived 2026-10-01; 2025-08-22 is the last push. Source: github.com/meta-pytorch/LeanRL banner "archived by the owner on Oct 1, 2026"; API `pushed_at` 2025-08-22.
2. rl_games "repo active (push 2026-12-12)" -> "latest master commit 2026-12-06". The 12-12 value moved to Uncertain. Source: `github.com/Denys88/rl_games/commits.atom`; API not available (rate-limited).
3. Table A2C cell "rl_games listed 'A2C' by IL3 docs (see Uncertain)" -> "NOT rl_games: `a2c_*` are its PPO agents; true A2C was TF1-only and removed". The Uncertain item is marked resolved. Source: rl_games README l.164-167, l.276; `rl_games/algos_torch/` listing (a2c_continuous, a2c_discrete, sac_agent, flash_sac_network).
4. "rl_games `flash_sac` network" -> `algos_torch/flash_sac_network.py` + README "FlashSAC options" (l.468). Added the rsl_rl docstring line refs (`sac.py:37, 43-44`).
5. Isaac Lab backend list "(main)" -> kept, and added that the 3.0.0 checkout's `api.py:15` has six backends (no `model_based`). Source: local checkout e3f7d9f vs raw main.
6. 2.x `--headless` had no source -> AppLauncher flag, `app_launcher.py:489` in the ffff603ea checkout.
7. LeIsaac "pins isaaclab==2.3.0" -> the pin is in the optional extra `isaaclab` under `[project.optional-dependencies]`. Source: `source/leisaac/pyproject.toml:40-41`.
8. Playground "GPU form drops the override (8,192 envs); deploy `--mode=real` with `playground[so101,rl]`" -> the 8,192-env form is the CUDA 13 one; CUDA 12 needs the extra index, warp `-f` and `--with` flags; the README's real deploy is for the `SO101PickCubeVision` checkpoint and needs `--checkpoint`. Source: mujoco_playground README l.93-173.
9. RLPD antmaze "adds backup_entropy=False, num_min_qs=1" -> also `--config.hidden_dims="(256, 256, 256)"` and `--max_steps 300000`. Added the JAX/flax/gym pins. Source: ikostrikov/rlpd README l.33-42, requirements.txt.
10. Lab 1 "clip10 median approx_kl 0.86 and 1.38" (2 of 3 seeds) -> 0.86 / 1.38 / 1.31, with the final returns 11.3 / -75.3 / -28.8, and "clip10" glossed as `--clip-range 10`. Source: `rl-rover/labs/ppo-awr-awac/results/lab1_summary.json`, `lab1_train_ppo.py:18, 42`.
11. SB3 `[extra]` "for tensorboard, tqdm, rich" -> full list. Source: `stable_baselines3-2.9.0.dist-info/METADATA`.
12. SB3 n-step returns (Uncertain: "release not checked") -> introduced in 2.7.0 (2025-07-25). Added to the defaults table and the Uncertain item marked resolved. Source: SB3 `docs/misc/changelog.md`.
13. LeRobot "hidden layers ... configuration_gaussian_actor.py:65, 72" -> clarified that these lines are the dataclass defaults; the critic's instance lives on `SACAlgorithmConfig.critic_network_kwargs` (`configuration_sac.py:66`). Source: vendored files + instantiation in the hil-serl venv.
14. d3rlpy continuous list -> added BC and QDT (both in the README table). Source: d3rlpy README l.91, 110.
15. Tianshou "Only mainstream library with PG + TRPO + offline" -> scoped to "among the libraries surveyed here", with the reason. README line ref l.10-66 -> l.13-69. Source: tianshou README; TorchRL objectives listing; skrl `agents/torch` listing.
16. Brax: added that the repo is "no longer maintained" but not archived (commits through 2026-12-05). Source: `google/brax` README l.4, `commits.atom`, HTML `isArchived:false`.
17. SBX CrossQ snippet time "27.4 s" -> "27-29 s" (re-run 28.7 s; timing noise, returns identical).

**Confirmed unchanged (highlights):** every PyPI version, date and Python bound (18 packages). GitHub push dates and archived flags for 23 of 24 repos (tinkoff-ai/CORL archived; corl-team/CORL a non-archived fork). All SB3 defaults and every file:line in section 3, including `buffers.py:193`, `td3.py:92`, `sac.py:169-171, 182, 190` (alpha shares the lr), and `policies.py` arch lines. sb3-contrib exports and the CrossQ/TQC/TRPO defaults (CrossQ has no `tau`). SBX algorithms, `param_resets`, and DroQ = SAC config (since SBX 0.16.0 `DroQ` raises ImportError). RL Zoo command and the Pendulum-v1 budgets. The CleanRL file list and install lines. All LeRobot defaults and line refs (vendored and the reader's `train_config_lift.json`). Upstream LeRobot 0.7.2 has the same SAC and gaussian_actor defaults and the same layout; `hilserl.mdx` l.58/367/888/903 checked. Isaac Lab 3.0 docs table, commands, smoke test, `rl_cfg.py:171-207` MISSING, ANYmal-D and Franka-lift configs, `CHANGELOG.rst:1080`, and isaaclab_rl 5.5.0/5.7.0/5.8.0 entries. rsl_rl PPO defaults (`ppo.py:47-59`), algorithms dir, v6.0.0 release text (2026-11-20). TorchRL losses, sota dirs, offline_to_online docstring, 0.15 `buffer.export`. d3rlpy defaults and `fit_online` signature. CORL table and install. SERL deprecation and HIL-SERL pins. FastTD3 quotes and pins. AWR TF<2 + mujoco-py. skrl backends and agents. Book refs §5.2.5, §5.7.2 (the "No exploration by default" pitfall sits there), §5.7.3, §6.5.5, §6.7.3, §7.4.1-7.4.3. Rover `train_rover.py:9-14`, Lab 1 baseline numbers, Labs 2-5 hand-built in PyTorch (no RL-library imports).

**Correction, 2026-12-15 (Card 9 review):** the d3rlpy AWAC snippet note said the ~4e4 actor loss came from "unnormalized exp-advantage weights with lam=1.0" ("temperature matters"). Wrong: the weights are softmax-normalized over the batch (times N) and the loss is a batch sum, so its size does not depend on lam (sweep above; source `awac_impl.py:61, 104-106`). Fixed in section 2 and in the snippet header; Card 9 now says so.

**Not re-checkable here (left as stated, flagged):** GitHub API `pushed_at` for rl_games (see Uncertain), and the items the original Uncertain section already lists (CORL/RLPD/SERL/FastTD3/Playground/rsl_rl/skrl/rl_games/TorchRL/Tianshou/RLlib not installed or run). No snippet file was modified.

**Counts (approximate; each version, date, default value, file:line and command counted as one claim):** ~325 claims checked; ~308 confirmed as written; 17 fixed or made more precise (items 1-17; items 1, 3, 8, 9, 10 were substantive errors or omissions, the rest added precision); 0 deleted; 1 moved to Uncertain (rl_games push date); 2 Uncertain items resolved (rl_games A2C, SB3 n-step release).
