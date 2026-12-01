"""
Drone RL Gymnasium Environments
================================
Custom environments for PX4 SITL drone reinforcement learning.

Registration follows official Gymnasium docs:
  https://gymnasium.farama.org/tutorials/gymnasium_basics/environment_creation/
"""

from gymnasium.envs.registration import register

# Stage 1: Hover Stabilization (PX4 SITL)
register(
    id="DroneHover-v0",
    entry_point="envs.drone_hover_env:DroneHoverEnv",
    max_episode_steps=3000,  # 60 seconds at 50Hz control
)

# Stage 1: Hover Stabilization (Fast MuJoCo)
register(
    id="MujocoDroneHover-v0",
    entry_point="envs.mujoco_drone_env:MujocoDroneEnv",
    max_episode_steps=1200,  # 60 seconds at 20Hz control
)
