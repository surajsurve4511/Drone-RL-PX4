"""Benchmark Body-Frame Observation Rotation (yaw-invariant 12-D state) + SAC baseline."""
import time
import json
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from envs.mujoco_drone_env import MujocoDroneEnv, _quat_to_euler


class BodyFrameWrapper(gym.ObservationWrapper):
    """Rotates NED position error and velocity into the heading-aligned body frame (keeps 12-D)."""
    def observation(self, obs: np.ndarray) -> np.ndarray:
        _, _, yaw_enu = _quat_to_euler(self.unwrapped.data.qpos[3:7])
        yaw_ned = -yaw_enu
        c, s = np.cos(yaw_ned), np.sin(yaw_ned)
        out = obs.copy()
        out[0] = c * obs[0] + s * obs[1]
        out[1] = -s * obs[0] + c * obs[1]
        out[3] = c * obs[3] + s * obs[4]
        out[4] = -s * obs[3] + c * obs[4]
        return out


def BodyFrameDroneEnv(**kwargs):
    return BodyFrameWrapper(MujocoDroneEnv(**kwargs))


def eval_policy(model, env_fn, n_ep=20):
    env = env_fn(render_mode=None)
    rews, errs, lens, crashes = [], [], [], 0
    for ep in range(n_ep):
        obs, _ = env.reset(seed=100 + ep)
        ep_r, ep_errs = 0.0, []
        term = trunc = False
        steps = 0
        while not (term or trunc):
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            ep_r += r
            ep_errs.append(info["pos_error"])
            steps += 1
        rews.append(ep_r)
        errs.append(np.mean(ep_errs[-100:]) if len(ep_errs) >= 100 else np.mean(ep_errs))
        lens.append(steps)
        if term:
            crashes += 1
    env.close()
    return dict(
        ret_mean=float(np.mean(rews)), ret_std=float(np.std(rews)),
        err_mean=float(np.mean(errs)), err_std=float(np.std(errs)),
        len_mean=float(np.mean(lens)), crashes=crashes, n_ep=n_ep,
    )


def make_env(env_fn, rank, seed):
    def _init():
        env = env_fn(render_mode=None)
        env.reset(seed=seed + rank)
        return env
    return _init


if __name__ == "__main__":
    t0 = time.time()
    vec = VecMonitor(SubprocVecEnv([make_env(BodyFrameDroneEnv, i, 42) for i in range(8)]))
    model = PPO(
        "MlpPolicy", vec, learning_rate=3e-4, n_steps=256, batch_size=128, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
        max_grad_norm=0.5, policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.ReLU),
        verbose=0, seed=42, device="cpu",
    )
    model.learn(total_timesteps=300_000)
    vec.close()
    res = eval_policy(model, BodyFrameDroneEnv, 20)
    model.save(str(PROJECT_ROOT / "paper" / "ppo_body_seed42"))
    print(f"PPO-BodyFrame (300k, seed 42) in {time.time()-t0:.1f}s -> {res}")
