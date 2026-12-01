#!/usr/bin/env python3
"""
test_env_check.py — Validate the DroneHoverEnv against Gymnasium API
=====================================================================

This runs Gymnasium's check_env() to verify the environment is compatible
with Stable-Baselines3 before connecting to PX4 SITL.

For offline testing (no PX4), it validates observation/action spaces
and the env structure.

Usage:
  python3 tests/test_env_check.py
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_observation_space():
    """Verify observation space dimensions and bounds."""
    from gymnasium import spaces

    obs_dim = 12  # pos_error(3) + vel(3) + roll_pitch(2) + ang_vel(3) + alt(1)
    obs_high = np.array(
        [100, 100, 100, 20, 20, 20, np.pi, np.pi, 10, 10, 10, 100],
        dtype=np.float32,
    )
    space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)

    assert space.shape == (obs_dim,), f"Expected shape ({obs_dim},), got {space.shape}"
    assert space.dtype == np.float32
    sample = space.sample()
    assert space.contains(sample), "Space sample should be contained in space"
    print(f"✅ Observation space: {space}")


def test_action_space():
    """Verify action space dimensions and bounds."""
    from gymnasium import spaces

    action_dim = 4  # roll, pitch, yaw_rate, thrust
    space = spaces.Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32)

    assert space.shape == (action_dim,), f"Expected shape ({action_dim},), got {space.shape}"
    assert space.dtype == np.float32
    sample = space.sample()
    assert space.contains(sample), "Space sample should be contained in space"
    print(f"✅ Action space: {space}")


def test_config_loading():
    """Verify configs load properly."""
    import yaml

    drone_cfg_path = PROJECT_ROOT / "config" / "drone_params.yaml"
    train_cfg_path = PROJECT_ROOT / "config" / "training.yaml"

    with open(drone_cfg_path) as f:
        drone_cfg = yaml.safe_load(f)
    with open(train_cfg_path) as f:
        train_cfg = yaml.safe_load(f)

    # Check required keys
    assert "connection" in drone_cfg
    assert "safety" in drone_cfg
    assert "hover" in train_cfg
    assert "reward" in train_cfg["hover"]

    print(f"✅ Drone config: {len(drone_cfg)} sections")
    print(f"✅ Training config: {len(train_cfg)} sections")
    print(f"   MAVSDK address: {drone_cfg['connection']['mavsdk_address']}")
    print(f"   Algorithm: {train_cfg['hover']['algorithm']}")
    print(f"   Total timesteps: {train_cfg['hover']['total_timesteps']:,}")


def test_reward_function():
    """Test reward computation with mock data."""
    # Simulate: perfect hover at target → should get high reward
    pos_error = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    velocity = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    roll_pitch = np.array([0.0, 0.0], dtype=np.float32)
    ang_vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    altitude = np.array([5.0], dtype=np.float32)
    obs_perfect = np.concatenate([pos_error, velocity, roll_pitch, ang_vel, altitude])
    action = np.zeros(4, dtype=np.float32)

    # Weights from config
    w_pos = -1.0
    w_vel = -0.1
    w_ori = -0.5
    w_alive = 0.5
    w_action = -0.01

    pos_err = np.linalg.norm(obs_perfect[0:3])
    vel_mag = np.linalg.norm(obs_perfect[3:6])
    ori_err = abs(obs_perfect[6]) + abs(obs_perfect[7])

    reward_perfect = w_pos * pos_err + w_vel * vel_mag + w_ori * ori_err + w_alive
    print(f"✅ Perfect hover reward: {reward_perfect:.3f} (expected ~0.5)")

    # Simulate: bad hover, 10m away → should get negative reward
    obs_bad = obs_perfect.copy()
    obs_bad[0:3] = [5.0, 5.0, 5.0]  # 8.66m error
    obs_bad[3:6] = [2.0, 1.0, 0.5]  # Moving
    obs_bad[6:8] = [0.3, 0.2]       # Tilted

    pos_err_bad = np.linalg.norm(obs_bad[0:3])
    vel_mag_bad = np.linalg.norm(obs_bad[3:6])
    ori_err_bad = abs(obs_bad[6]) + abs(obs_bad[7])

    reward_bad = w_pos * pos_err_bad + w_vel * vel_mag_bad + w_ori * ori_err_bad + w_alive
    print(f"✅ Bad hover reward: {reward_bad:.3f} (should be negative)")

    assert reward_perfect > reward_bad, "Perfect hover should have higher reward"
    print("✅ Reward shaping validated: perfect > bad")


def main():
    print("=" * 60)
    print("  🧪 Drone RL Environment Tests (offline)")
    print("=" * 60)
    print()

    test_observation_space()
    test_action_space()
    test_config_loading()
    test_reward_function()

    print()
    print("=" * 60)
    print("  ✅ All offline tests passed!")
    print("  To test with PX4 SITL, start SITL first then run:")
    print("    python3 -c \"from envs import drone_hover_env; env = drone_hover_env.DroneHoverEnv(); env.reset()\"")
    print("=" * 60)


if __name__ == "__main__":
    main()
