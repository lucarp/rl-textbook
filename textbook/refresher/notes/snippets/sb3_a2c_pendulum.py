# SB3 A2C on Pendulum-v1, ~2,000 steps (smoke test, not a tuned run): the actor-critic form of Card 2.
# Library: stable-baselines3 2.9.0, gymnasium 1.3.0, torch 2.13.0 (rover venv), CPU only.
# Defaults (a2c/a2c.py:70-78): lr 7e-4, n_steps 5, gae_lambda 1.0, RMSprop, normalize_advantage False.
# Result (ran OK, 2026-12-14): A2C mean return -1251 +/- 58 over 5 eps, 2.8 s wall incl. imports
# (only the usual evaluate_policy Monitor warning). 2k steps only proves the call path.
import gymnasium as gym
from stable_baselines3 import A2C
from stable_baselines3.common.evaluation import evaluate_policy

env = gym.make("Pendulum-v1")
model = A2C("MlpPolicy", env, seed=0, device="cpu", verbose=0)   # SB3 defaults
model.learn(total_timesteps=2_000)
print("A2C mean/std return over 5 eps:", evaluate_policy(model, env, n_eval_episodes=5))
