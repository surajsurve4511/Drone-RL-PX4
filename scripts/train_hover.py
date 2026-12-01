#!/usr/bin/env python3
"""
train_hover.py — Train a PPO agent for drone hover stabilization
=================================================================

Stage 1 of the Drone RL curriculum.
Uses Stable-Baselines3 (official: https://stable-baselines3.readthedocs.io/)

Usage:
  # Terminal 1: Start PX4 SITL + Gazebo
  cd ../PX4-Autopilot && make px4_sitl gz_x500

  # Terminal 2: (Optional) Launch QGroundControl for monitoring
  ../tools/QGroundControl.AppImage

  # Terminal 3: Train
  source ../.venv/bin/activate
  python3 train_hover.py [--timesteps 500000] [--algo PPO]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train drone hover stabilization RL agent"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "training.yaml"),
        help="Path to training config YAML",
    )
    parser.add_argument(
        "--drone-config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "drone_params.yaml"),
        help="Path to drone parameters YAML",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total training timesteps",
    )
    parser.add_argument(
        "--algo",
        type=str,
        choices=["PPO", "SAC", "TD3"],
        default=None,
        help="Override RL algorithm",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Experiment name (for logging)",
    )
    return parser.parse_args()


def build_env(drone_config: str, training_config: str):
    """Build the Gymnasium environment."""
    from envs.drone_hover_env import DroneHoverEnv

    return DroneHoverEnv(
        config_path=drone_config,
        training_config_path=training_config,
    )


def build_agent(algo_name: str, env, config: dict, resume_path: str = None, total_timesteps: int = None):
    """
    Build the SB3 agent.

    Following SB3 official docs:
      https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
      https://stable-baselines3.readthedocs.io/en/master/modules/sac.html
    """
    import torch
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.callbacks import (
        CheckpointCallback,
        EvalCallback,
    )

    algo_map = {"PPO": PPO, "SAC": SAC, "TD3": TD3}
    AlgoClass = algo_map[algo_name]

    hover_cfg = config["hover"]

    # Build policy_kwargs from config
    net_arch = hover_cfg.get("policy_kwargs", {}).get("net_arch", None)
    policy_kwargs = {}
    if net_arch:
        policy_kwargs["net_arch"] = net_arch
    activation = hover_cfg.get("policy_kwargs", {}).get("activation_fn", "ReLU")
    if hasattr(torch.nn, activation):
        policy_kwargs["activation_fn"] = getattr(torch.nn, activation)

    # Common kwargs
    kwargs = {
        "policy": hover_cfg["policy"],
        "env": env,
        "learning_rate": hover_cfg["learning_rate"],
        "gamma": hover_cfg["gamma"],
        "verbose": config.get("logging", {}).get("verbose", 1),
        "tensorboard_log": str(
            PROJECT_ROOT / config.get("logging", {}).get("tensorboard_log", "logs/")
        ),
        "device": "auto",
    }

    if policy_kwargs:
        kwargs["policy_kwargs"] = policy_kwargs

    # Algorithm-specific kwargs
    if algo_name == "PPO":
        n_steps = hover_cfg["n_steps"]
        if total_timesteps is not None and total_timesteps < n_steps:
            n_steps = max(8, total_timesteps)
        batch_size = min(hover_cfg["batch_size"], n_steps)
        kwargs.update(
            {
                "n_steps": n_steps,
                "batch_size": batch_size,
                "n_epochs": hover_cfg["n_epochs"],
                "gae_lambda": hover_cfg["gae_lambda"],
                "clip_range": hover_cfg["clip_range"],
                "ent_coef": hover_cfg["ent_coef"],
                "vf_coef": hover_cfg["vf_coef"],
                "max_grad_norm": hover_cfg["max_grad_norm"],
            }
        )

    if resume_path:
        print(f"📂 Resuming from checkpoint: {resume_path}")
        model = AlgoClass.load(resume_path, env=env, **kwargs)
    else:
        model = AlgoClass(**kwargs)

    return model


def main():
    args = parse_args()

    # Load training config
    with open(args.config, "r") as f:
        training_config = yaml.safe_load(f)

    hover_cfg = training_config["hover"]
    algo_name = args.algo or hover_cfg.get("algorithm", "PPO")
    total_timesteps = args.timesteps or hover_cfg.get("total_timesteps", 500_000)
    exp_name = args.name or f"hover_{algo_name}_{int(time.time())}"

    print("=" * 60)
    print(f"  🚁 Drone RL — Hover Stabilization Training")
    print("=" * 60)
    print(f"  Algorithm:      {algo_name}")
    print(f"  Timesteps:      {total_timesteps:,}")
    print(f"  Learning Rate:  {hover_cfg['learning_rate']}")
    print(f"  Experiment:     {exp_name}")
    print(f"  Drone Config:   {args.drone_config}")
    print(f"  Training Config: {args.config}")
    print("=" * 60)
    print()

    # Ensure output directories exist
    log_dir = PROJECT_ROOT / training_config.get("logging", {}).get(
        "tensorboard_log", "logs/"
    )
    ckpt_dir = PROJECT_ROOT / training_config.get("logging", {}).get(
        "checkpoint_dir", "checkpoints/"
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Build environment
    print("🔧 Building environment...")
    env = build_env(args.drone_config, args.config)
    print(f"   Observation space: {env.observation_space}")
    print(f"   Action space:      {env.action_space}")
    print()

    # Build agent
    print(f"🤖 Building {algo_name} agent...")
    model = build_agent(algo_name, env, training_config, args.resume, total_timesteps)
    total_params = sum(p.numel() for p in model.policy.parameters())
    print(f"   Total parameters: {total_params:,}")
    print()

    # Callbacks
    from stable_baselines3.common.callbacks import CheckpointCallback

    checkpoint_callback = CheckpointCallback(
        save_freq=training_config.get("logging", {}).get("save_freq", 50_000),
        save_path=str(ckpt_dir),
        name_prefix=exp_name,
        verbose=1,
    )

    # Train!
    print("🏋️ Starting training...")
    print(f"   Monitor with: tensorboard --logdir {log_dir}")
    print()

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=checkpoint_callback,
            progress_bar=True,
            tb_log_name=exp_name,
        )
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user.")
    finally:
        # Save final model
        final_path = str(ckpt_dir / f"{exp_name}_final")
        model.save(final_path)
        print(f"\n💾 Final model saved to: {final_path}")

        # Clean up
        env.close()
        print("🧹 Environment closed.")

    print()
    print("=" * 60)
    print("  ✅ Training Complete!")
    print(f"  Model: {final_path}")
    print(f"  Logs:  {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
