# SB3 env checker + the Gymnasium reset/step interface, on the reader's rover env.
# Library: stable-baselines3 2.9.0, gymnasium 1.3.0 (rover venv /mnt/Storage/projects/rl-rover/.venv), CPU only.
# Run from /mnt/Storage/projects/rl-rover with the rover venv's python (rover_env is installed there).
# Result (ran OK, 2026-12-14): check_env passes with no warning; obs (15,) float32 in [-1, 1],
# action Box(-1, 1, (2,)); one random step returns terminated=False, truncated=False; max_episode_steps 500.
import gymnasium as gym
import rover_env                                   # registers rover_env/RoverEnv-v0
from stable_baselines3.common.env_checker import check_env

env = gym.make("rover_env/RoverEnv-v0")
check_env(env.unwrapped)                           # raises or warns if the API is off
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print("check_env OK;", env.observation_space, env.action_space, terminated, truncated, env.spec.max_episode_steps)
