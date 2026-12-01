#!/usr/bin/env python3
"""
train_mujoco.py — High-speed 8-drone parallel RL training in MuJoCo
===================================================================

Trains an X500-matched quadrotor policy in MuJoCo using SubprocVecEnv
(default: 8 parallel environments) and Stable-Baselines3 PPO.

Usage:
  # Fast 8-drone parallel headless training (~2-3 min for 500k steps)
  python3 scripts/train_mujoco.py

  # Live 3D MuJoCo viewer during single-drone training (slower, visual)
  python3 scripts/train_mujoco.py --render --n-envs 1
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def make_env(rank: int, seed: int, render_mode: str | None = None):
    def _init():
        from envs.mujoco_drone_env import MujocoDroneEnv

        env = MujocoDroneEnv(render_mode=render_mode)
        env.reset(seed=seed + rank)
        return env

    return _init


def parse_args():
    parser = argparse.ArgumentParser(description="Train drone hover in MuJoCo")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--algo", type=str, choices=["PPO", "SAC"], default="PPO")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Show live 3D MuJoCo viewer (forces n_envs=1)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.render:
        args.n_envs = 1

    with open(PROJECT_ROOT / "config" / "training.yaml", "r") as f:
        training_config = yaml.safe_load(f)
    hover_cfg = training_config["hover"]

    exp_name = args.name or f"mujoco_hover_{args.algo}_{int(time.time())}"
    log_dir = PROJECT_ROOT / "logs"
    ckpt_dir = PROJECT_ROOT / "checkpoints"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

    print("=" * 60)
    print("  🚁 MuJoCo Parallel Drone RL Training")
    print("=" * 60)
    print(f"  Algorithm:   {args.algo}")
    print(f"  Parallel Envs: {args.n_envs}")
    print(f"  Timesteps:   {args.timesteps:,}")
    print(f"  Render Live: {args.render}")
    print(f"  Experiment:  {exp_name}")
    print("=" * 60)

    if args.n_envs > 1:
        vec_env = SubprocVecEnv(
            [make_env(i, args.seed, None) for i in range(args.n_envs)]
        )
    else:
        render_mode = "human" if args.render else None
        vec_env = DummyVecEnv([make_env(0, args.seed, render_mode)])

    vec_env = VecMonitor(vec_env)

    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256])
        if args.algo == "PPO"
        else [256, 256],
        activation_fn=torch.nn.ReLU,
    )

    if args.algo == "PPO":
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=hover_cfg["learning_rate"],
            n_steps=max(256, 2048 // args.n_envs),
            batch_size=128,
            n_epochs=10,
            gamma=hover_cfg["gamma"],
            gae_lambda=hover_cfg["gae_lambda"],
            clip_range=hover_cfg["clip_range"],
            ent_coef=hover_cfg["ent_coef"],
            vf_coef=hover_cfg["vf_coef"],
            max_grad_norm=hover_cfg["max_grad_norm"],
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(log_dir),
            verbose=1,
            device="auto",
        )
    else:
        model = SAC(
            "MlpPolicy",
            vec_env,
            learning_rate=hover_cfg["learning_rate"],
            gamma=hover_cfg["gamma"],
            batch_size=256,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(log_dir),
            verbose=1,
            device="auto",
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(10_000, 100_000 // args.n_envs),
        save_path=str(ckpt_dir),
        name_prefix=exp_name,
        verbose=1,
    )

    t0 = time.time()
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=checkpoint_cb,
            progress_bar=True,
            tb_log_name=exp_name,
        )
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted by user.")
    finally:
        final_path = str(ckpt_dir / f"{exp_name}_final")
        model.save(final_path)
        vec_env.close()
        elapsed = time.time() - t0
        print(f"\n💾 Saved: {final_path}.zip (elapsed: {elapsed:.1f}s)")


if __name__ == "__main__":
    main()
