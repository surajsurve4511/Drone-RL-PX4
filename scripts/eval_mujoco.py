#!/usr/bin/env python3
"""
eval_mujoco.py — Watch a trained drone RL policy fly live in 3D MuJoCo viewer
==============================================================================

Usage:
  python3 scripts/eval_mujoco.py --model checkpoints/mujoco_hover_PPO_final.zip
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(description="Live 3D MuJoCo drone evaluation")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--realtime", action="store_true", default=True)
    args = parser.parse_args()

    from stable_baselines3 import PPO, SAC

    from envs.mujoco_drone_env import MujocoDroneEnv

    env = MujocoDroneEnv(render_mode="human")
    model = None
    for cls in (PPO, SAC):
        try:
            model = cls.load(args.model, env=env)
            print(f"✅ Loaded {cls.__name__} from {args.model}")
            break
        except Exception:
            continue
    if model is None:
        raise RuntimeError(f"Could not load model: {args.model}")

    dt = 1.0 / env.control_freq
    for ep in range(args.episodes):
        ep_seed = (args.seed + ep) if args.seed is not None else None
        obs, _ = env.reset(seed=ep_seed)
        ep_rew = 0.0
        steps = 0
        done = False
        while not done:
            t_start = time.time()
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, term, trunc, info = env.step(action)
            ep_rew += rew
            steps += 1
            done = term or trunc
            if args.realtime:
                rem = dt - (time.time() - t_start)
                if rem > 0:
                    time.sleep(rem)
        print(
            f"Episode {ep + 1}/{args.episodes}: "
            f"Reward={ep_rew:7.1f} | Steps={steps:4d} | "
            f"Final Err={info['pos_error']:.2f}m | "
            f"{'CRASH' if term else 'SUCCESS/TIMEOUT'}"
        )

    env.close()


if __name__ == "__main__":
    main()
