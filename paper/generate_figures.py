"""Generate publication-grade matplotlib figures for Drone-RL-PX4 paper."""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from envs.mujoco_drone_env import MujocoDroneEnv
from paper.run_ablation_pilot import YawAugmentedDroneEnv
from paper.run_bodyframe_ppo import BodyFrameDroneEnv
from paper.run_stress_and_sac import pd_action


def rollout_err(env, model=None, use_pd=False, seed=100):
    obs, _ = env.reset(seed=seed)
    errs, alts = [], []
    term = trunc = False
    while not (term or trunc):
        if use_pd:
            act = pd_action(obs)
        else:
            act, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(act)
        errs.append(info["pos_error"])
        alts.append(float(obs[11]))
    t = np.arange(1, len(errs) + 1) / 20.0
    return t, np.array(errs), np.array(alts)


def make_trajectory_fig():
    env_ned = MujocoDroneEnv(render_mode=None)
    env_yaw = YawAugmentedDroneEnv(render_mode=None)
    env_body = BodyFrameDroneEnv(render_mode=None)

    m_ned = PPO.load(str(PROJECT_ROOT / "checkpoints" / "mujoco_hover_run3_final.zip"), device="cpu")
    m_yaw = PPO.load(str(PROJECT_ROOT / "paper" / "ppo_yaw_seed42.zip"), device="cpu")
    m_body = PPO.load(str(PROJECT_ROOT / "paper" / "ppo_body_seed42.zip"), device="cpu")

    # Seed 100 (yaw0 = +34.0 deg) where unrotated NED fails, vs Seed 102 (yaw0 = -13.2 deg)
    t_ned_fail, e_ned_fail, _ = rollout_err(env_ned, model=m_ned, seed=100)
    t_yaw_ok, e_yaw_ok, _ = rollout_err(env_yaw, model=m_yaw, seed=102)
    t_pd, e_pd, _ = rollout_err(env_body, use_pd=True, seed=100)
    t_body, e_body, _ = rollout_err(env_body, model=m_body, seed=100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=220)
    fig.patch.set_facecolor("white")

    # Left: Seed 100 (+34 deg yaw) position error trajectory
    ax1.plot(t_ned_fail, e_ned_fail, color="#dc2626", lw=1.8, linestyle="--", label="PPO 12-D NED (geofence fail @ 2.0s)")
    ax1.plot(t_pd, e_pd, color="#2563eb", lw=1.6, alpha=0.85, label="Classical PD (Body-Frame)")
    ax1.plot(t_body, e_body, color="#059669", lw=2.0, label="PPO Body-Frame (Ours)")
    ax1.set_title("Hover Convergence (Seed 100, $\\psi_0 = +34^\\circ$)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Time (s)", fontsize=9.5)
    ax1.set_ylabel("3D Position Error (m)", fontsize=9.5)
    ax1.set_xlim(0, 15)
    ax1.set_ylim(0, 12.8)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8, loc="upper right")

    # Right: Zoomed steady-state (0-15s) log-scale error
    ax2.semilogy(t_pd, np.maximum(e_pd, 1e-4), color="#2563eb", lw=1.6, label="Classical PD (Body-Frame)")
    ax2.semilogy(t_body, np.maximum(e_body, 1e-4), color="#059669", lw=2.0, label="PPO Body-Frame (6.6 mm steady)")
    ax2.semilogy(t_yaw_ok, np.maximum(e_yaw_ok, 1e-4), color="#d97706", lw=1.5, linestyle=":", label="PPO + Yaw (Seed 102)")
    ax2.set_title("Steady-State Tracking Precision (Log Scale)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Time (s)", fontsize=9.5)
    ax2.set_ylabel("3D Position Error (m, log)", fontsize=9.5)
    ax2.set_xlim(0, 30)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout(pad=1.2)
    fig.savefig(PROJECT_ROOT / "paper" / "fig_trajectory.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    env_ned.close(); env_yaw.close(); env_body.close()


def make_robustness_fig():
    labels = ["Nominal\n(1.5 kg)", "Mass -20%\n(1.2 kg)", "Mass +20%\n(1.8 kg)", "Wind\n+1.0 N", "Wind\n+2.0 N", "Wind\n+3.0 N"]
    pd_errs = [0.000, 0.247, 0.247, 0.518, 1.032, 1.538]
    ppo_errs = [0.007, 0.014, 0.113, 0.084, 0.173, 0.278]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 3.5), dpi=220)
    fig.patch.set_facecolor("white")
    b1 = ax.bar(x - w/2, pd_errs, width=w, color="#64748b", label="Classical PD (Body-Frame)")
    b2 = ax.bar(x + w/2, ppo_errs, width=w, color="#059669", label="PPO Body-Frame (Ours, zero-shot)")

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + 0.025, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#065f46")

    ax.set_ylabel("Steady-State Position Error (m)", fontsize=9.5)
    ax.set_title("Zero-Shot Mass & Lateral Wind Disturbance Rejection (20 Episodes Each, 0/20 Crashes)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.78)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "paper" / "fig_robustness.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_trajectory_fig()
    make_robustness_fig()
    print("Generated fig_trajectory.png and fig_robustness.png")
