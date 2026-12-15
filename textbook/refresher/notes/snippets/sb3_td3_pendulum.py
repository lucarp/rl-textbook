# SB3 TD3 on Pendulum-v1, ~2,000 steps (smoke test).
# Library: stable-baselines3 2.9.0, gymnasium 1.3.0, torch 2.13.0 (rover venv), CPU only.
# Result (ran OK, 2026-12-14): TD3 mean return -1272 +/- 22 over 5 eps, 7.9 s wall incl. imports. 2k steps is too few (RL Zoo tunes TD3 Pendulum-v1 for 20,000 steps, hyperparams/td3.yml); this only proves the call path.
import gymnasium as gym, numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.evaluation import evaluate_policy

env = gym.make("Pendulum-v1")
noise = NormalActionNoise(np.zeros(1), 0.1 * np.ones(1))  # SB3 TD3 adds NO exploration noise by default
model = TD3("MlpPolicy", env, action_noise=noise, seed=0, device="cpu", verbose=0)
model.learn(total_timesteps=2_000)
print("TD3 mean/std return over 5 eps:", evaluate_policy(model, env, n_eval_episodes=5))
