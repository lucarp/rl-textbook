# sb3-contrib TQC and CrossQ on Pendulum-v1, 2,000 steps each (smoke test, defaults).
# Library: sb3-contrib 2.9.2 + stable-baselines3 2.9.2, torch 2.15.0+cpu, gymnasium 1.0.0 (throwaway venv), CPU.
# Result (ran OK, 2026-12-14): TQC -1067 +/- 55, CrossQ -165 +/- 85 (mean return, 5 eps, seed 0, one seed only); 68 s wall for both. CrossQ default lr is 1e-3 and it already swings up at 2k steps; one seed, not a benchmark.
import gymnasium as gym
from sb3_contrib import TQC, CrossQ
from stable_baselines3.common.evaluation import evaluate_policy

for Algo in (TQC, CrossQ):  # TQC = SAC + distributional critics; CrossQ = SAC with BatchNorm critics, no target nets
    env = gym.make("Pendulum-v1")
    model = Algo("MlpPolicy", env, seed=0, device="cpu").learn(total_timesteps=2_000)
    print(Algo.__name__, "mean/std return over 5 eps:", evaluate_policy(model, env, n_eval_episodes=5))
