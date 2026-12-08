"""Run seeds 43 & 44 of PPO-BodyFrame (300k) and fast 8-env SAC-BodyFrame (80k) for Paper #2."""
import json
import time
import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from paper.run_bodyframe_ppo import BodyFrameDroneEnv, eval_policy, make_env


def train_ppo_seed(seed, timesteps=300_000):
    t0 = time.time()
    vec = VecMonitor(SubprocVecEnv([make_env(BodyFrameDroneEnv, i, seed) for i in range(8)]))
    model = PPO(
        "MlpPolicy", vec, learning_rate=3e-4, n_steps=256, batch_size=128, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.ReLU),
        verbose=0, seed=seed, device="cpu",
    )
    model.learn(total_timesteps=timesteps)
    vec.close()
    res = eval_policy(model, BodyFrameDroneEnv, 20)
    res["elapsed_s"] = round(time.time() - t0, 1)
    model.save(str(PROJECT_ROOT / "paper" / f"ppo_body_seed{seed}"))
    print(f"PPO-BodyFrame seed={seed}: {res}", flush=True)
    return res


def train_sac_seed(seed=42, timesteps=80_000):
    t0 = time.time()
    vec = VecMonitor(SubprocVecEnv([make_env(BodyFrameDroneEnv, i, seed) for i in range(8)]))
    model = SAC(
        "MlpPolicy", vec, learning_rate=3e-4, gamma=0.99, batch_size=256,
        train_freq=(1, "step"), gradient_steps=2, learning_starts=2000,
        policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.ReLU),
        verbose=0, seed=seed, device="cpu",
    )
    model.learn(total_timesteps=timesteps)
    vec.close()
    res = eval_policy(model, BodyFrameDroneEnv, 20)
    res["elapsed_s"] = round(time.time() - t0, 1)
    model.save(str(PROJECT_ROOT / "paper" / f"sac_body_80k_seed{seed}"))
    print(f"SAC-BodyFrame (80k) seed={seed}: {res}", flush=True)
    return res


if __name__ == "__main__":
    results = {}
    results["ppo_seed43"] = train_ppo_seed(43, 300_000)
    results["ppo_seed44"] = train_ppo_seed(44, 300_000)
    results["sac_seed42"] = train_sac_seed(42, 80_000)
    with open(PROJECT_ROOT / "paper" / "multiseed_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("DONE multiseed_results.json", flush=True)
