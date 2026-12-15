# SB3 PPO on Pendulum-v1, ~2,000 steps (smoke test, not a tuned run).
# Library: stable-baselines3 2.9.0, gymnasium 1.3.0, torch 2.13.0 (rover venv), CPU only.
# Result (ran OK, 2026-12-14): PPO mean return -1098 +/- 303 over 5 eps, 3.0 s wall incl. imports. 2k steps is far too few (RL Zoo tunes PPO Pendulum-v1 for 1e5 total steps with n_envs=4, hyperparams/ppo.yml); this only proves the call path.
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

env = gym.make("Pendulum-v1")
model = PPO("MlpPolicy", env, n_steps=1024, seed=0, device="cpu", verbose=0)  # n_steps lowered from 2048 so 2k steps = 2 updates
model.learn(total_timesteps=2_000)
print("PPO mean/std return over 5 eps:", evaluate_policy(model, env, n_eval_episodes=5))
