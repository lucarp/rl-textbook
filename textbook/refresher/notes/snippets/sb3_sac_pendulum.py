# SB3 SAC on Pendulum-v1, ~2,000 steps (smoke test with all SB3 defaults).
# Library: stable-baselines3 2.9.0, gymnasium 1.3.0, torch 2.13.0 (rover venv), CPU only.
# Result (ran OK, 2026-12-14): SAC mean return -1087 +/- 56 over 5 eps, 9.7 s wall incl. imports. 2k steps is too few (RL Zoo tunes SAC Pendulum-v1 for 20,000 steps, hyperparams/sac.yml); this only proves the call path.
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy

env = gym.make("Pendulum-v1")
model = SAC("MlpPolicy", env, seed=0, device="cpu", verbose=0)  # defaults: lr 3e-4, batch 256, tau 0.005, ent_coef="auto"
model.learn(total_timesteps=2_000)
print("SAC mean/std return over 5 eps:", evaluate_policy(model, env, n_eval_episodes=5))
