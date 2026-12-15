# SBX (Stable-Baselines3 in JAX) SAC and CrossQ on Pendulum-v1, 2,000 steps each (smoke test, defaults). Same API as SB3.
# Library: sbx-rl 0.28.0, jax 0.11.2 (CPU), stable-baselines3 2.9.2, gymnasium 1.0.0 (throwaway venv), CPU.
# Result (ran OK, 2026-12-14): SAC -1076 +/- 59 in 5.4 s train time (SB3 torch SAC: 9.7 s wall incl. imports, not a like-for-like timing); CrossQ -170 +/- 92 in 27.4 s (includes JIT compile). One seed; smoke test, not a benchmark.
import time, gymnasium as gym
from sbx import SAC, CrossQ
from stable_baselines3.common.evaluation import evaluate_policy

for Algo in (SAC, CrossQ):
    env, t0 = gym.make("Pendulum-v1"), time.time()
    model = Algo("MlpPolicy", env, seed=0).learn(total_timesteps=2_000)
    print(Algo.__name__, f"{time.time()-t0:.1f}s", "mean/std return over 5 eps:", evaluate_policy(model, env, n_eval_episodes=5))
