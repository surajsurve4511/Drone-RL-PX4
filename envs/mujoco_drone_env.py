"""
mujoco_drone_env.py — Fast X500-matched MuJoCo Quadrotor Hover Environment
===========================================================================

Uses the exact same 12-D NED observation space and 4-D normalized action space
as DroneHoverEnv (PX4 SITL) so policies trained here at 1,000+ FPS transfer
directly to PX4 + Gazebo Harmonic for visual verification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo quaternion [w, x, y, z] to (roll, pitch, yaw) radians."""
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = float(np.arctan2(sinr_cosp, cosr_cosp))

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = float(np.arcsin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = float(np.arctan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


class MujocoDroneEnv(gym.Env):
    """High-speed MuJoCo quadrotor hover environment with PX4-like inner loop."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        config_path: str = str(PROJECT_ROOT / "config" / "drone_params.yaml"),
        training_config_path: str = str(PROJECT_ROOT / "config" / "training.yaml"),
        model_path: str = str(PROJECT_ROOT / "models" / "x500_quadrotor.xml"),
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.render_mode = render_mode

        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        with open(training_config_path, "r") as f:
            self.training_config = yaml.safe_load(f)

        hover_cfg = self.training_config["hover"]
        safety = self.config["safety"]

        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

        # Control timing: 250 Hz physics (dt=0.004), 20 Hz RL step -> 12 or 13 substeps
        self.control_freq = hover_cfg["env"]["control_freq"]
        self.substeps = max(1, int(round(1.0 / (self.control_freq * self.model.opt.timestep))))
        self.max_steps = int(safety["max_episode_time"] * self.control_freq)

        # Target in NED [N, E, D]; D = -5.0 means 5m above ground
        self.target_ned = np.array(hover_cfg["env"]["target_position"], dtype=np.float32)
        self.position_tolerance = hover_cfg["env"]["position_tolerance"]

        # Safety bounds
        self.min_altitude = safety["min_altitude"]
        self.max_altitude = safety["max_episode_altitude"]
        self.max_velocity = safety["max_velocity_magnitude"]
        self.max_tilt = np.radians(safety["max_tilt"])
        self.geofence_radius = safety["geofence_radius"]

        # Reward weights (identical to DroneHoverEnv)
        rw = hover_cfg["reward"]
        self.w_position = rw["position_weight"]
        self.w_velocity = rw["velocity_weight"]
        self.w_orientation = rw["orientation_weight"]
        self.w_alive = rw["alive_bonus"]
        self.w_action = rw["action_penalty"]

        # Action scaling (identical to DroneHoverEnv)
        self.max_tilt_cmd = np.radians(30.0)
        self.max_yaw_rate = np.radians(60.0)

        # Spaces (identical to DroneHoverEnv)
        obs_high = np.array(
            [100, 100, 100, 20, 20, 20, np.pi, np.pi, 10, 10, 10, 100],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        self._step_count = 0
        self._prev_action = np.zeros(4, dtype=np.float32)
        self._consecutive_success_steps = 0
        self._viewer = None

    def _get_obs(self) -> np.ndarray:
        """Convert MuJoCo (x=N, y=W, z=Up) state to NED observation vector."""
        # In MuJoCo body frame: +X forward (North), +Y left (West -> East = -Y), +Z up (Down = -Z)
        pos_mj = self.data.qpos[0:3]
        quat_mj = self.data.qpos[3:7]
        vel_mj = self.data.qvel[0:3]
        ang_vel_body = self.data.qvel[3:6]

        pos_ned = np.array([pos_mj[0], -pos_mj[1], -pos_mj[2]], dtype=np.float32)
        vel_ned = np.array([vel_mj[0], -vel_mj[1], -vel_mj[2]], dtype=np.float32)

        roll_enu, pitch_enu, _ = _quat_to_euler(quat_mj)
        # Convert ENU/FLU roll, pitch to NED/FRD signs
        roll_ned = roll_enu
        pitch_ned = -pitch_enu

        ang_vel_ned = np.array(
            [ang_vel_body[0], -ang_vel_body[1], -ang_vel_body[2]], dtype=np.float32
        )

        pos_error = self.target_ned - pos_ned
        altitude_agl = float(pos_mj[2])

        obs = np.concatenate(
            [pos_error, vel_ned, [roll_ned, pitch_ned], ang_vel_ned, [altitude_agl]]
        ).astype(np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _apply_attitude_thrust(self, action: np.ndarray):
        """Inner PD attitude/rate loop + X-frame motor mixing at 250 Hz."""
        roll_des = float(action[0] * self.max_tilt_cmd)
        pitch_des = float(action[1] * self.max_tilt_cmd)
        yaw_rate_des = float(action[2] * self.max_yaw_rate)
        thrust_norm = float(np.clip((action[3] + 1.0) / 2.0, 0.0, 1.0))

        # Total vertical thrust (hover is ~1.5 * 9.81 = 14.715 N; max = 4 * 8.5 = 34 N)
        total_thrust = thrust_norm * 34.0
        base_f = total_thrust / 4.0

        roll_enu, pitch_enu, _ = _quat_to_euler(self.data.qpos[3:7])
        ang_vel = self.data.qvel[3:6]  # body frame: [wx, wy, wz] (FLU)

        # Convert desired NED roll/pitch/yaw_rate to FLU body frame
        # Roll (+X) same sign; Pitch (+Y left) opposite to NED pitch; Yaw (+Z up) opposite to NED yaw
        roll_err = roll_des - roll_enu
        pitch_err = (-pitch_des) - pitch_enu
        yaw_rate_err = (-yaw_rate_des) - ang_vel[2]

        # PD attitude + rate torques
        kp_att, kd_att = 6.0, 1.2
        kp_yaw = 1.5
        tau_roll = kp_att * roll_err - kd_att * ang_vel[0]
        tau_pitch = kp_att * pitch_err - kd_att * ang_vel[1]
        tau_yaw = kp_yaw * yaw_rate_err

        # X-mixer for motors [FR(+x,-y), FL(+x,+y), BR(-x,-y), BL(-x,+y)]
        # +roll (right wing down): increase left (+y), decrease right (-y) -> -FR, +FL, -BR, +BL
        # +pitch_flu (nose down, +y): increase back (-x), decrease front (+x) -> -FR, -FL, +BR, +BL
        # +yaw_flu (CCW): FR(+0.015), FL(-0.015), BR(-0.015), BL(+0.015)
        f_fr = base_f - tau_roll - tau_pitch + tau_yaw
        f_fl = base_f + tau_roll - tau_pitch - tau_yaw
        f_br = base_f - tau_roll + tau_pitch - tau_yaw
        f_bl = base_f + tau_roll + tau_pitch + tau_yaw

        self.data.ctrl[:] = np.clip([f_fr, f_fl, f_br, f_bl], 0.0, 8.5)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Spawn near target height (4m..6m) with small random perturbation for fast, robust learning
        self.data.qpos[0] = self.np_random.uniform(-1.5, 1.5)
        self.data.qpos[1] = self.np_random.uniform(-1.5, 1.5)
        self.data.qpos[2] = self.np_random.uniform(3.5, 6.5)

        roll0 = self.np_random.uniform(-0.15, 0.15)
        pitch0 = self.np_random.uniform(-0.15, 0.15)
        yaw0 = self.np_random.uniform(-np.pi, np.pi)
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.array([roll0, pitch0, yaw0]), "xyz")
        # Convert scalar-first euler2Quat? mju_euler2Quat returns [w, x, y, z]
        self.data.qpos[3:7] = quat

        self.data.qvel[0:3] = self.np_random.uniform(-0.5, 0.5, size=3)
        self.data.qvel[3:6] = self.np_random.uniform(-0.2, 0.2, size=3)

        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._prev_action = np.zeros(4, dtype=np.float32)
        self._consecutive_success_steps = 0

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._step_count += 1
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        for _ in range(self.substeps):
            self._apply_attitude_thrust(action)
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()

        pos_err = float(np.linalg.norm(obs[0:3]))
        vel_mag = float(np.linalg.norm(obs[3:6]))
        ori_err = float(abs(obs[6]) + abs(obs[7]))
        action_change = float(np.linalg.norm(action - self._prev_action))
        self._prev_action = action.copy()

        # Tight hover geofence during training (prevents drifting away)
        self.hover_geofence = min(float(self.geofence_radius), 12.0)

        # Multi-scale proximity + distance penalty so drifting away is never rewarded
        pos_reward = 2.5 * float(np.exp(-0.5 * pos_err)) + 1.5 * float(np.exp(-0.15 * pos_err))
        dist_penalty = -0.1 * pos_err
        vel_penalty = -0.15 * vel_mag
        ori_penalty = -0.3 * ori_err
        action_penalty = self.w_action * action_change

        reward = 0.5 + pos_reward + dist_penalty + vel_penalty + ori_penalty + action_penalty

        if pos_err < self.position_tolerance:
            reward += 1.5
            self._consecutive_success_steps += 1
        else:
            self._consecutive_success_steps = 0

        if self._consecutive_success_steps > 50:
            reward += 2.0

        alt = float(obs[11])
        tilt_bad = abs(obs[6]) > self.max_tilt or abs(obs[7]) > self.max_tilt
        terminated = (
            alt < self.min_altitude
            or alt > self.max_altitude
            or tilt_bad
            or pos_err > self.hover_geofence
            or vel_mag > self.max_velocity
        )
        if terminated:
            reward -= 50.0
        truncated = self._step_count >= self.max_steps

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), bool(terminated), bool(truncated), {"pos_error": pos_err}

    def render(self):
        if self.render_mode != "human":
            return
        if self._viewer is None:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        if self._viewer.is_running():
            self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
