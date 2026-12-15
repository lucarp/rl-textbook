# Rover facts for the refresher (notes for writers, not prose for the reader)

Sources. **F§x** = `/mnt/Storage/projects/rl-rover/docs/generators/lab_guide/FACTS.md` section x (the single
source of truth; copy numbers from it, never re-round). **LN** = `rl-rover/labs/ppo-awr-awac/LAB45_NOTES.md`.
**RM** = `rl-rover/labs/ppo-awr-awac/README.md`. **CM** = `rl-rover/CLAUDE.md`.

Binding precision rules (F§7, F§8.13, F§9.15): one 50-episode evaluation is ±~14 points, 100 episodes ±~10,
150 pooled ±~8, 300 pooled ±~5–6. Pooled intervals leave out seed-to-seed spread (every seed drives the
same maps), so quote them WITH per-seed values. "Success" = deterministic (mean-action) evaluation on
episode seeds 1,000,000+, the same maps in every lab (F§8.1, F§8.7). Everything ran on CPU.

---

## 1. The rover in five lines (F§2; env code `rover-v0/rover_env/envs/rover.py`)

1. **Obs**: 15 floats in [-1, 1]: 5 swept ultrasonic distances (/1.5 m), 5 per-beam "ages", believed
   distance to goal / diagonal, sin & cos of believed goal bearing, last action (2). ONE beam measured per
   step (it sweeps; ±90° arc in code, CM), pose dead-reckoned with noise: partially observable.
2. **Action**: `Box([-1,-1],[1,1])` = normalized left / right wheel speeds; env clips to [-1, 1].
3. **Reward**: `33 × (prev true distance − current)` − 0.05/step − 0.01 × |Δaction| − clearance penalty
   `1.5 × max(0, 1 − clearance/0.25)` − 0.1 if driving backwards; **+100** + terminated within 0.15 m of
   goal; **−100** + terminated on collision (obstacle or wall).
4. **Outcome** (`outcome_of`, common.py): terminated & not colliding = "goal" (success); terminated &
   colliding = "crash"; truncated = "timeout".
5. **Episode**: `max_episode_steps=500`, dt = 0.2 s → 100 simulated s. 5 m × 5 m arena, 5 obstacles
   r = 0.30 m placed randomly each episode, random start & goal ≥ 1.0 m apart; per-episode domain
   randomization (motor lag, action delay 1–2 steps, wheel gains ±20 %, sensor noise, 5 % dropouts …).

Anchors: random policy 0 % [0 %, 4 %] success, 33 % crash, 67 % timeout. The reader's deployed 5M-step SB3
PPO (`ppo_rover_v0.2_wheel_randomization`): **76 % [67 %, 83 %]** deterministic, 77 % stochastic (F§2b).
Raw env speed ~12,000 random steps/s (F§4).

---

## 2. Per algorithm: headline verified numbers

### PPO — Lab 1 "PPO forensics" (SB3 `PPO("MlpPolicy")`, 8 envs) — F§4, F§5.1, F§8.7
- Config = SB3 defaults: n_steps 2048 × 8 envs = 16,384/rollout, batch 64, 10 epochs (→ 2,560 gradient
  steps per rollout, F§2c), lr 3e-4, γ 0.99, λ 0.95, clip 0.2, ent_coef 0, net [64, 64] tanh, no VecNormalize (F§2).
- 1M-step baselines, deterministic success at 1M: 70 / 64 / 62 → **65.3 % [57.4, 72.5]** (F§8.7).
  "**PPO on this rover plateaus around 60–70 % success, crash rates 20–40 % even at 1M steps**" (F§5.1).
- Mean-action success jumps to ~55–60 % by 100k–150k and stays ~50–70 %; the sampled-action curve climbs
  ~28 % → ~66–74 %: much of PPO's late "improvement" is action noise shrinking (F§5.1).
- `clip_range=10`: learns FASTER early (≈ 40 reward by ~0.15M vs baseline ≈ −50), then chaotic; finals 11.3 /
  −75.3 / −28.8 vs baseline 66.4 / 65.6 / 74.4; approx_kl 0.5–2 (100× baseline), spikes 10–87;
  **clip_fraction ≈ 0.003 the whole run: the alarm is blind**. MUST NOT say it "never learns" (F§7).
- `gae_lambda=0`: keeps pace for ~0.4M, then plateaus lower (final −16 to +22); its critic LOOKS better
  (value_loss ~100 vs ~400, expl. var. 0.84–0.87) because it is graded against its own bootstrap. Do not
  say "learns slower" (corrected in F§4).
- His healthy 5M run (PPO_9): value_loss RISES ~100 → ~500 early (returns grow −140 → +100), so "value
  loss should fall early" does not hold on this env.
- Baseline PPO (SB3 defaults) median approx_kl per seed: 0.0062 / 0.0059 / 0.0061, so about 0.006 (F§4) (added 2026-12-15 by fix F1, audit facts2).

### BC and AWR — Lab 2 (hand-written PyTorch `GaussianPolicy`, on logged PPO data) — F§5
- Data: SB3 PPO **100k** checkpoint, 500 stochastic episodes, **182,658 steps**, goal 15.4 %, crash 37.2 %,
  timeout 47.4 % (F§5.2). Collector deterministic 33 % [25 %, 43 %], stochastic 17 % (F§5.3).
- Story: the script's automatic pick (200k checkpoint) was wrong for the question; piloting showed it (F§5.1).
- **BC 24.0 % [20, 29]**, below the collector's mean action (33 %): 30.6 % / 30.2 % of logged actions sit
  exactly at ±1 (clipped); BC copies the clipped samples → timid → 62 % timeouts (F§5.4).
- **AWR β = 1: 36.7 % [31, 42]; β = 0.3: 37.3 % [32, 43]** (cap 20): ~13 points over BC, non-overlapping.
  Trade: timeouts 41 % vs 62 %, crashes 22 % vs 14 % (F§5.6 item 1). β = 3 ≈ BC (ESS 90.2 %).
- With the cap, small β → "filtered BC", ESS goes back UP (β = 0.1 28.3 %, β = 0.03 25.7 %). Without the
  cap the dead-data collapse appears: β = 0.03 uncapped **3.7 % [2, 6], 78 % crashes** (interval: F§5.6 table); β = 0.3 uncapped is the
  best number (47.3 %) at the cliff edge (ESS 0.8 %, crash 38 %) (F§5.6 items 3–5).
- Why AWR's advantage is weak here: **69 %** of the variance of Â = G − V is explained by which episode a
  step is in ("lucky episode", not "better action") (F§2d, F§6.2 item 3).
- MUST NOT: dead data with the cap in place (F§7).

### AWAC — Lab 3 (hand-written; no book rung) — F§6
- Same 182,658 rows. After 10,000 offline updates 66 / 56 / 52 %; end of offline (50k updates) 58 / 56 /
  48 % → 54.0 % [46.0, 61.8] (F§6.1, F§9.13).
- **Final after +100k online steps: 48 / 65 / 62 % → 58.3 % [52.7, 63.8]** (175/300) (F§6.1).
- Ablation (identical actor update, Monte-Carlo advantage instead of learned Q): 34.0 % [28.9, 39.5] vs
  ~54 %: "on this data the advantage source accounts for the gap". One dataset, one env (F§6.2 item 2b).
- Offline → online handoff did not crash (58→60, 56→48, 48→50); online fine-tuning did not measurably
  improve it within 100k (F§6.2 items 4–5).
- Robot-time honesty: offline result cost 100k + 182,658 = **282,658 env steps**; PPO from scratch has
  ~54–60 % by 150k. "On a cheap simulator, PPO from scratch is the better deal in total steps." (F§6.2 item 6)
- MUST NOT: AWR/AWAC beat PPO in sample efficiency on this sim; online AWAC improved (F§7).

### SAC — Lab 4 (hand-written `lab4_sac.py`, NOT SB3) — F§8
- Built: tanh-Gaussian actor 256×256, 2 critics (min), learned α (init 1.0, target entropy −2), UTD 1,
  batch 256, lr 3e-4, τ 0.005, 5,000 random steps first; 300k env steps × 3 seeds (F§8.1).
- **Pooled final 161/300 = 53.7 % [48.0, 59.2]** (60 / 48 / 53), crash 37.0 %, timeout 9.3 % (F§8.6).
  Mean of seeds first reached 30 / 40 / 50 % at 40k / 80k / 130k.
- **α is a thermostat**: 1 → 0.296 (10k) → minimum 0.026–0.041 (30k) → 0.069–0.074 (300k), while the
  entropy estimate sits at −2.00 ± 0.01 from 40k (F§8.12 item 8).
- **1 critic** (100k × 3): probe bias ≥ +52.9 at every one of 21 evaluations in 40k–100k vs ≤ +9.5 for 2
  critics (mean difference 66.9). Success pooled 36.7 % [31.4, 42.3]. **2 critics overshoot into
  underestimation**: 110k–300k mean −19.3 (F§8.8, F§8.12 items 5–6). MUST NOT: 1 critic "makes SAC fail" or
  costs a stated amount of success; 2 critics are unbiased (F§8.13).
- **α = 0** (2 seeds × 100k): 43.5 % [36.8, 50.4]; did not break SAC here; policy nearly deterministic
  (std ≈ 1e−4). MUST NOT say α = 0 is better or entropy is useless.
- **α = 1** (2 × 100k): **2.0 % [0.8, 5.0]**, never above 6 %. Arithmetic: entropy term up to 121.2 per
  episode > the +100 goal bonus: "pays about as much for wandering as for arriving" (plausible) (F§8.12 item 10).
- **No tanh correction** (2 × 30k): 93–94 % of sampled action components at |a| > 0.99 by 10k, 97–98 % by
  30k; entropy estimate pinned at 6.84 (log_std ceiling); α slides ×3.06 per 5,000 updates to 0.0033;
  bang-bang control; pooled 17.0 % [12.4, 22.8] (F§8.10, F§8.12 item 11). Its probe is unreadable.

### RLPD — Lab 5 (hand-written `lab5_rlpd.py`, imports Lab 4) — F§9
- Built: symmetric 50/50 batches (128 logged rows + 128 own), **10 LayerNorm critics**, target = min of a
  random pair, actor on the mean of 10, **UTD 10** (paper: 20, halved for CPU), target entropy −1, learning
  starts 1,000 steps with data / 5,000 without; 50k ONLINE env steps × 3 seeds (F§9.1). Logged file not
  counted in env steps (it cost 282,658 once).
- **RLPD final 135/300 = 45.0 % [39.5, 50.7]** (47 / 40 / 48) (F§9.6).
- **Head start**: 22.7 % at 2.5k, 32.0 % at 5k vs 0 % without the file; every data seed beat every no-data
  seed at 2.5k–10k (UTD 10). Mean of seeds ≥ 30 % at 5k vs Lab 4 SAC 40k ("8× fewer env steps, both read on
  coarse grids") (F§9.8, F§9.13). Still leads when lined up by learning steps (F§9.8).
- **Data × UTD finals**: `rlpd` 45.0 %; `rlpd_nooff` 35.3 % [30.1, 40.9]; `rlpd_utd1` 44.7 %;
  `rlpd_utd1_nooff` 45.7 %. At UTD 1 the no-data run caught up by 15k. Only UTD 10 WITHOUT data lagged
  (plausibly primacy bias; not isolated) (F§9.8, F§9.14 items 2, 4).
- **UTD 10 vs 1 (with data)**: window means 31.83 vs 26.67 % early, finals 45.0 vs 44.7 %, for **5.6×** the
  compute (F§9.14 item 3).
- **Intervals and per-seed values for the Lab 5 finals and head start** (added 2026-12-15 by revise g3, copied from
  FACTS.md's Lab 5 results table, lines ~1473-1477, and head-start table, lines ~1550-1551): `rlpd` 45.0 % [39.5, 50.7]
  (47 / 40 / 48); `rlpd_nooff` 35.3 % [30.1, 40.9] (32 / 38 / 36); `rlpd_utd1` 44.7 % [39.1, 50.3] (44 / 41 / 49);
  `rlpd_utd1_nooff` 45.7 % [40.1, 51.3] (54 / 38 / 45); `rlpd_utd1_uniform` 40.3 % [34.9, 46.0] (42 / 37 / 42);
  head start 2.5k 22.7 % [16.7, 30.0] (32 / 12 / 24), 5k 32.0 % [25.1, 39.8] (42 / 36 / 18); no-file runs 0 % at
  both (warm-up at 2.5k, first update at 5k).
- **Uniform one-buffer vs symmetric** (UTD 1): finals 40.3 vs 44.7 % (p = 0.21). On the rover the uniform
  pool gives the logged data MORE weight (94.81 % at 10k; own rows 13 of 256), so no "dilution" to observe
  (F§9.9).
- **LayerNorm off** (30k): no divergence; success without 41.3 % vs with 40.7 % at 30k; largest |Q|
  ≤ 118 without vs ≤ 126 with (F§9.10, F§9.14 item 6).
- **Rig settings** (2 critics, min, actor on min, UTD 2): **44.3 % [38.8, 50.0]** vs 45.0 %; 20.7 vs 280 ms
  per env step = **13.6× less compute** (0.28 vs 3.81 CPU-hours) (F§9.11). Say "your rig's critic, ensemble
  and UTD settings", not "your rig".
- Critics at UTD 10 end up underestimating (32.5k–50k gap −25.7 / −32.8); UTD 1–2 between −3.6 and +9.7
  (F§9.12). Cause not isolated.
- No Lab 5 configuration's mean of seeds reached 50 % in 50k (F§9.7).
- MUST NOT (F§9.15, abridged): data made the final policy better in general; head start is entirely the
  data (warm-up 1,000 vs 5,000 confound); UTD 10 better than UTD 1 here; lag caused by primacy bias; RLPD
  beats AWAC or AWAC beats RLPD in general; LayerNorm unnecessary / paper wrong; uniform buffer diluted
  the data; rig settings as good as RLPD on the real robot; "17 min to 30 %" without the file's 15.7 h cost;
  a fixed ms/step for RLPD.

---

## 3. Cross-algorithm comparisons at matched env steps

### PPO vs SAC (F§8.7; deterministic, 50 episodes × 3 seeds, same maps)
| env steps | SAC pooled | PPO det. pooled |
|---|---|---|
| 50k | 23.3 % [17.3, 30.7] (10 / 22 / 38) | 6.0 % [3.2, 11.0] (2 / 6 / 10) |
| 100k | 44.0 % | 46.0 % |
| 150k | 44.0 % | 57.3 % |
| 200k | 46.0 % | 58.0 % |
| 250k | 54.0 % | 50.7 % |
| 300k | 52.0 % | 52.0 % |
- **Intervals and per-seed values for every row** (added 2026-12-15 by the r08 writer, copied from FACTS.md §8.7
  table, lines 873–880; SAC s0/s1/s2 | SAC pooled [95 %] | PPO det. s0/s1/s2 | PPO det. pooled [95 %]):
  50k 10/22/38 | 23.3 [17.3, 30.7] | 2/6/10 | 6.0 [3.2, 11.0] · 100k 44/46/42 | 44.0 [36.3, 52.0] | 30/54/54 |
  46.0 [38.2, 54.0] · 150k 44/46/42 | 44.0 [36.3, 52.0] | 58/60/54 | 57.3 [49.3, 65.0] · 200k 54/44/40 |
  46.0 [38.2, 54.0] | 58/60/56 | 58.0 [50.0, 65.6] · 250k 60/52/50 | 54.0 [46.0, 61.8] | 52/60/40 | 50.7 [42.7, 58.6] ·
  300k 54/50/52 | 52.0 [44.1, 59.8] | 52/56/48 | 52.0 [44.1, 59.8]. (Identical SAC rows at 100k and 150k are real.)
  These evaluations are 50 episodes per seed; SAC's 300k row (52.0 %) is not the 100-episode final (53.7 %, F§8.6).
  Pooled intervals leave out seed-to-seed spread (same 50 maps for every seed).
Reading (F§8.12 item 2): "ahead at 50k, by an amount three seeds cannot pin down" (Welch p ≈ 0.16); level
at 100k; PPO ahead at 150k–200k; level at 250k–300k; PPO reaches 65.3 % at 1M, SAC not run past 300k.
MUST NOT: SAC more sample-efficient than PPO in general; SAC cheaper (it is ~30–50× PPO's compute per env step).
Robot time: 50k env steps = 2.8 h of driving; 300k = 16.7 h (F§8.7).

### RLPD vs SAC vs AWAC (F§9.13; mean of 3 seeds, %)
| env steps | Lab 4 SAC | `rlpd` | `rlpd_nooff` | `rlpd_utd1_nooff` | `rlpd_rig` |
|---|---|---|---|---|---|
| 10k | 10.0 | 41.3 | 21.3 | 13.3 | 28.7 |
| 30k | 26.0 | 40.7 | 32.0 | 40.0 | 34.7 |
| 50k | 23.3 | 43.3 | 33.3 | 46.7 | 42.7 |
- AWAC beat every Lab 5 configuration: final 58.3 % [52.7, 63.8] vs best Lab 5 final 45.7 % [40.1, 51.3];
  AWAC's offline-only 54.0 % is above every Lab 5 final's point estimate (F§9.14 item 8). Not like for like
  (AWAC: 50k offline updates + 100k online; RLPD: 50k online). Present as "the lab's honest surprise", not
  "AWAC is better than RLPD".
- SAC vs AWAC: 53.7 % vs 58.3 %, overlapping; different data and budgets. MUST NOT claim either wins (F§8.13).
- `rlpd_utd1_nooff` vs SAC: 14–23 points ahead at 20k–50k, but differs in five ways at once (10 critics,
  LayerNorm, random pair, mean actor, target entropy −1); cause NOT isolated (F§9.13).

### One-line ladder of finals (pooled, deterministic)
PPO 1M 65.3 % · AWAC 58.3 % (382,658 env steps in all, F§8.7) · SAC 300k 53.7 % · RLPD 50k online 45.0 % ·
AWR β=0.3 capped 37.3 % · collector 33 % · BC 24.0 % · random 0 %. Different budgets: never rank them as
"algorithm quality".

---

## 4. Timings and compute worth remembering

| what | cost | source |
|---|---|---|
| PPO, 1M env steps, 8 envs | 4.7–5.1 min/run (~0.28–0.31 ms/env step); 9-run grid ~10 min | F§4, F§8.3 |
| AWR one run / 30-run sweep | 10–25 s / ~2 min | F§5.5 |
| AWAC per seed | ~1,170 s (19.5 min), ~5 ms/update | F§6 |
| SAC 300k | 72.3 min training (~75 min wall); "about 10–15 ms per env step on one busy core" | F§8.3 |
| SAC vs PPO per env step | ~30–50× more compute | F§8.3 |
| RLPD UTD 10, 50k | ~280 ms/env step, 3.81 CPU-h/run (3.8 h wall) | F§9.3 |
| RLPD UTD 1 / rig UTD 2 | ~50 ms (0.68 CPU-h) / ~21 ms (0.28 CPU-h) | F§9.3 |
| UTD 10 / UTD 1 | 5.6×; RLPD / rig 13.6×; RLPD / Lab 4 SAC 19× | F§9.3 |
| All Lab 4 runs / all Lab 5 runs | ~1.5 h six at a time (6.1 core-h) / ~6 h (35.6 core-h) | RM, F§10 |
- Real-time framing (arithmetic, not an experiment): rover control period 200 ms; UTD 10 measured ~280 ms
  with six jobs sharing the CPU (183–200 ms in pilots/benchmark, at or just under the period). UTD 1 and
  rig settings keep up either way. MUST NOT say UTD 10 "cannot run in real time" (F§9.3, F§9.15).
- Quote ms/step as "on one busy core", never as a property of the algorithm (F§8.13, F§9.15).

---

## 5. File map and rerun commands

All in `/mnt/Storage/projects/rl-rover/labs/ppo-awr-awac/`; run from there with `../../.venv/bin/python`
(or `source ../../.venv/bin/activate`). Libraries: SB3 2.9.0 (PPO only), torch 2.13.0, gymnasium 1.3.0 (F header).

| lab / algorithm | code (library) | headline command (RM, F§8.2, F§9.2) |
|---|---|---|
| 0 smoke | `lab0_smoke.py` (SB3 `PPO.load`) | `python lab0_smoke.py` |
| 1 PPO | `lab1_train_ppo.py`, `lab1_run_all.py`, `lab1_plot_curves.py`, `lab1_gae_by_hand.py` (**SB3 PPO**) | `python lab1_run_all.py --parallel 6`; one run: `python lab1_train_ppo.py --tag clip10 --seed 0 --clip-range 10` |
| 2 BC/AWR | `lab2_pick_checkpoint.py`, `lab2_collect.py` (SB3 collector), `lab2_awr.py`, `lab2_sweep.py`, `lab2_plot.py` (**hand-written torch**; BC = `--beta inf`) | `python lab2_collect.py --checkpoint runs/baseline_s0/checkpoints/ppo_100000_steps.zip`; `python lab2_awr.py --beta 1.0`; `python lab2_sweep.py --checkpoint runs/baseline_s0/checkpoints/ppo_100000_steps.zip` |
| 3 AWAC | `lab3_awac.py`, `lab3_plot.py` (**hand-written**) | `for s in 0 1 2; do python -u lab3_awac.py --seed $s > runs/awac_s$s.log 2>&1 & done; wait` |
| 4 SAC | `lab4_sac.py`, `check_lab4.py`, `lab4_plot.py`, `lab4_visited.py` (**hand-written**) | `python -u lab4_sac.py --tag sac --seed 0 --steps 300000 > runs/sac_s0.log 2>&1`; ablations add `--n-critics 1`, `--alpha 0`, `--alpha 1.0`, `--no-tanh-correction --steps 30000 --eval-every 5000` |
| 5 RLPD | `lab5_rlpd.py`, `lab5_plot.py` (**hand-written**, imports `lab4_sac`, `lab3_awac.ReplayBuffer`) | `python -u lab5_rlpd.py --tag rlpd --seed 0 --steps 50000 --eval-every 2500 > runs/rlpd_s0.log 2>&1`; variants `--offline-ratio 0`, `--utd 1`, `--offline-ratio uniform`, `--no-layer-norm --steps 30000`, `--n-critics 2 --subset 2 --actor-q min --utd 2` |
| 4–5 checks | `lab45_checks.py` | `python lab45_checks.py` (~3–4 s, "ALL CHECKS PASSED") |
Shared: `common.py` (`make_env`, `evaluate`, `wilson_interval`, `GaussianPolicy`). Design notes: `LAB45_NOTES.md`.

Gotchas for a "rerun it" box: Labs 4–5 refuse to start if `results/lab{4,5}/<tag>_s<seed>.json` exists
(answer-key results already do): use a NEW `--tag` (not starting like a main tag) or `--overwrite` (RM).
Use `python -u` or logs stay empty until the end (F§3, F§6). Every script sets `CUDA_VISIBLE_DEVICES=""`
first (torch 2.13's Adam otherwise grabs a CUDA context) (F§3).
Note for the libraries chapter: the labs used SB3 only for PPO; SAC/AWAC/RLPD were written by hand. CM
lists "PPO or SAC" via `stable_baselines3` for the rover, but no SB3-SAC rover result exists: quote none.
