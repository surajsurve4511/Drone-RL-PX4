#!/usr/bin/env python3
"""
eval_policy.py — Evaluate a trained drone RL policy
=====================================================

Loads a trained SB3 model and runs it against PX4 SITL.

Usage:
  # Terminal 1: Start PX4 SITL + Gazebo
  cd ../PX4-Autopilot && make px4_sitl gz_x500

  # Terminal 2: Evaluate
  source ../.venv/bin/activate
  python3 eval_policy.py --model ../checkpoints/hover_PPO_final.zip
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained drone RL policy")
    parser.add_argument(
        "--model", type=str, required=True, help="Path to trained SB3 model .zip file"
    )
    parser.add_argument(
        "--episodes", type=int, default=10, help="Number of evaluation episodes"
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=True,
        help="Use deterministic actions (default: True)",
    )
    parser.add_argument(
        "--render", action="store_true", help="Enable rendering (Gazebo already renders)"
    )
    parser.add_argument(
        "--drone-config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "drone_params.yaml"),
    )
    parser.add_argument(
        "--training-config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "training.yaml"),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    from stable_baselines3 import PPO, SAC, TD3

    from envs.drone_hover_env import DroneHoverEnv

    print("=" * 60)
    print("  🚁 Drone RL — Policy Evaluation")
    print("=" * 60)
    print(f"  Model:         {args.model}")
    print(f"  Episodes:      {args.episodes}")
    print(f"  Deterministic: {args.deterministic}")
    print("=" * 60)
    print()

    # Build environment
    env = DroneHoverEnv(
        config_path=args.drone_config,
        training_config_path=args.training_config,
    )

    # Load model (auto-detect algorithm)
    model_path = Path(args.model)
    for AlgoClass in [PPO, SAC, TD3]:
        try:
            model = AlgoClass.load(str(model_path), env=env)
            print(f"✅ Loaded {AlgoClass.__name__} model from {model_path}")
            break
        except Exception:
            continue
    else:
        print(f"❌ Could not load model from {model_path}")
        sys.exit(1)

    # Run evaluation episodes
    all_rewards = []
    all_lengths = []
    all_final_errors = []

    for ep in range(args.episodes):
        obs, info = env.reset()
        total_reward = 0.0
        step_count = 0
        done = False

        while not done:
            action, _states = model.predict(obs, deterministic=args.deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1
            done = terminated or truncated

        pos_error = np.linalg.norm(obs[0:3])
        all_rewards.append(total_reward)
        all_lengths.append(step_count)
        all_final_errors.append(pos_error)

        status = "CRASH" if terminated else "TIMEOUT"
        print(
            f"  Episode {ep+1:3d}/{args.episodes}: "
            f"Reward={total_reward:8.1f} | "
            f"Steps={step_count:5d} | "
            f"Final Err={pos_error:5.2f}m | "
            f"{status}"
        )

    # Summary statistics
    print()
    print("─" * 60)
    print("  Evaluation Summary")
    print("─" * 60)
    print(f"  Mean Reward:     {np.mean(all_rewards):8.1f} ± {np.std(all_rewards):6.1f}")
    print(f"  Mean Length:     {np.mean(all_lengths):8.1f} ± {np.std(all_lengths):6.1f}")
    print(
        f"  Mean Final Error:{np.mean(all_final_errors):7.2f}m ± {np.std(all_final_errors):5.2f}m"
    )
    print(f"  Max Reward:      {np.max(all_rewards):8.1f}")
    print(f"  Min Reward:      {np.min(all_rewards):8.1f}")
    print("─" * 60)

    env.close()
    print("✅ Evaluation complete.")


if __name__ == "__main__":
    main()
