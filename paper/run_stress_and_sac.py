"""Stress-test Classical PD vs PPO-BodyFrame under mass & wind perturbations, plus 100k SAC-BodyFrame."""
import time
import json
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from envs.mujoco_drone_env import MujocoDroneEnv, _quat_to_euler
from paper.run_bodyframe_ppo import BodyFrameWrapper, BodyFrameDroneEnv, eval_policy


class PerturbedBodyEnv(gym.Wrapper):
    def __init__(self, env, mass_scale=1.0, wind_force=(0.0, 0.0, 0.0)):
        super().__init__(env)
        self.mass_scale = mass_scale
        self.wind_force = np.array(wind_force, dtype=np.float64)
        self._orig_mass = env.unwrapped.model.body_mass[1]
        env.unwrapped.model.body_mass[1] = self._orig_mass * mass_scale
        self._wind_applied = False

    def step(self, action):
        # Apply constant lateral wind force to quadrotor body (id=1) before substeps
        self.unwrapped.data.xfrc_applied[1, 0:3] = self.wind_force
        return self.env.step(action)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.unwrapped.data.xfrc_applied[1, 0:3] = self.wind_force
        return obs, info


def pd_action(obs):
    pe_fwd, pe_right, pe_d = obs[0:3]
    v_fwd, v_right, vd = obs[3:6]
    pitch_cmd = np.clip(-(0.25 * pe_fwd - 0.20 * v_fwd), -1.0, 1.0)
    roll_cmd = np.clip((0.25 * pe_right - 0.20 * v_right), -1.0, 1.0)
    thrust_norm = np.clip(0.4328 - 0.35 * pe_d + 0.25 * vd, 0.0, 1.0)
    return np.array([roll_cmd, pitch_cmd, 0.0, 2.0 * thrust_norm - 1.0], dtype=np.float32)


def run_stress(policy_fn, label):
    print(f"\n=== Stress Test: {label} ===")
    configs = [
        ("Nominal (1.5kg, 0N)", 1.0, (0.0, 0.0, 0.0)),
        ("Mass -20% (1.2kg)", 0.8, (0.0, 0.0, 0.0)),
        ("Mass +20% (1.8kg)", 1.2, (0.0, 0.0, 0.0)),
        ("Wind +1.0N X", 1.0, (1.0, 0.0, 0.0)),
        ("Wind +2.0N X", 1.0, (2.0, 0.0, 0.0)),
        ("Wind +3.0N X", 1.0, (3.0, 0.0, 0.0)),
    ]
    out = {}
    for name, ms, wf in configs:
        env = PerturbedBodyEnv(BodyFrameDroneEnv(render_mode=None), mass_scale=ms, wind_force=wf)
        rews, errs, crashes = [], [], 0
        for ep in range(20):
            obs, _ = env.reset(seed=200 + ep)
            ep_r, ep_errs = 0.0, []
            term = trunc = False
            while not (term or trunc):
                act = policy_fn(obs)
                obs, r, term, trunc, info = env.step(act)
                ep_r += r
                ep_errs.append(info["pos_error"])
            rews.append(ep_r)
            errs.append(np.mean(ep_errs[-100:]) if len(ep_errs) >= 100 else np.mean(ep_errs))
            if term:
                crashes += 1
        env.close()
        res = dict(ret_mean=float(np.mean(rews)), ret_std=float(np.std(rews)),
                   err_mean=float(np.mean(errs)), err_std=float(np.std(errs)), crashes=crashes)
        out[name] = res
        print(f"  {name:22s}: ret={res['ret_mean']:7.1f}±{res['ret_std']:5.1f} | err={res['err_mean']:.3f}±{res['err_std']:.3f}m | crash={crashes}/20")
    return out


if __name__ == "__main__":
    ppo_model = PPO.load(str(PROJECT_ROOT / "paper" / "ppo_body_seed42.zip"), device="cpu")
    stress_pd = run_stress(pd_action, "Classical PD (Body-Frame)")
    stress_ppo = run_stress(lambda o: ppo_model.predict(o, deterministic=True)[0], "PPO-BodyFrame (seed 42)")

    # Train 100k SAC-BodyFrame (off-policy comparison)
    t0 = time.time()
    vec_sac = VecMonitor(DummyVecEnv([lambda: BodyFrameDroneEnv(render_mode=None)]))
    sac_model = SAC(
        "MlpPolicy", vec_sac, learning_rate=3e-4, gamma=0.99, batch_size=256,
        policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.ReLU),
        verbose=0, seed=42, device="cpu",
    )
    sac_model.learn(total_timesteps=100_000)
    vec_sac.close()
    sac_res = eval_policy(sac_model, BodyFrameDroneEnv, 20)
    sac_model.save(str(PROJECT_ROOT / "paper" / "sac_body_100k_seed42"))
    print(f"\nSAC-BodyFrame (100k, seed 42) in {time.time()-t0:.1f}s -> {sac_res}")
    with open(PROJECT_ROOT / "paper" / "stress_and_sac.json", "w") as f:
        json.dump({"stress_pd": stress_pd, "stress_ppo": stress_ppo, "sac_100k": sac_res}, f, indent=2)
