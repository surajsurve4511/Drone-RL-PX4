"""
drone_hover_env.py — Stage 1: Hover Stabilization
===================================================

Task: Hold the drone at a fixed 3D position (NED frame).

Observation Space (12-dim continuous):
  [0:3]  - Position error (target - current) in NED [m]
  [3:6]  - Velocity NED [m/s]
  [6:8]  - Roll, Pitch angles [rad]
  [8:11] - Angular velocities (roll_rate, pitch_rate, yaw_rate) [rad/s]
  [11]   - Altitude AGL [m]

Action Space (4-dim continuous, normalized [-1, 1]):
  [0] - Roll command      (mapped to ±max_tilt)
  [1] - Pitch command     (mapped to ±max_tilt)
  [2] - Yaw rate command  (mapped to ±max_yaw_rate)
  [3] - Thrust command    (mapped to [0, 1] throttle via (action+1)/2)

Reward:
  - Negative L2 distance from target position (weighted)
  - Negative velocity magnitude (want to hover still)
  - Negative orientation error (want level flight)
  - Alive bonus (reward for not crashing)
  - Action smoothness penalty

Termination:
  - Crash (altitude < min_altitude)
  - Excessive tilt (> max_tilt)
  - Out of geofence
  - Excessive velocity

Official References:
  - PX4 Offboard Attitude: https://docs.px4.io/main/en/flight_modes/offboard.html
  - MAVSDK Offboard API:   https://mavsdk.mavlink.io/main/en/python/
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.base_drone_env import BaseDroneEnv

logger = logging.getLogger(__name__)


class DroneHoverEnv(BaseDroneEnv):
    """
    Gymnasium environment for drone hover stabilization using PX4 SITL.

    The agent learns to hold the drone at a target 3D position by
    commanding attitude (roll, pitch, yaw rate) and thrust.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        config_path: str = "config/drone_params.yaml",
        training_config_path: str = "config/training.yaml",
        render_mode: Optional[str] = None,
    ):
        super().__init__(config_path=config_path, render_mode=render_mode)

        # Load training config
        import yaml

        with open(training_config_path, "r") as f:
            self.training_config = yaml.safe_load(f)

        hover_cfg = self.training_config["hover"]

        # Target hover position (NED: North, East, Down)
        # Down is negative altitude, so -5.0 = 5m above ground
        self.target_position = np.array(
            hover_cfg["env"]["target_position"], dtype=np.float32
        )
        self.position_tolerance = hover_cfg["env"]["position_tolerance"]
        self.control_freq = hover_cfg["env"]["control_freq"]

        # Reward weights
        rw = hover_cfg["reward"]
        self.w_position = rw["position_weight"]
        self.w_velocity = rw["velocity_weight"]
        self.w_orientation = rw["orientation_weight"]
        self.w_alive = rw["alive_bonus"]
        self.w_action = rw["action_penalty"]

        # Action scaling parameters
        self.max_tilt_cmd = np.radians(30.0)    # Max roll/pitch command
        self.max_yaw_rate = np.radians(60.0)    # Max yaw rate command

        # ─── Gymnasium Spaces ───

        # Observation: 12-dim
        # [pos_error(3), velocity(3), roll_pitch(2), ang_vel(3), altitude(1)]
        obs_high = np.array(
            [
                100, 100, 100,          # Position error (m)
                20, 20, 20,             # Velocity (m/s)
                np.pi, np.pi,           # Roll, Pitch (rad)
                10, 10, 10,             # Angular velocities (rad/s)
                100,                    # Altitude AGL (m)
            ],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-obs_high, high=obs_high, dtype=np.float32
        )

        # Action: 4-dim normalized [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        # Previous action for smoothness penalty
        self._prev_action = np.zeros(4, dtype=np.float32)
        self._consecutive_success_steps = 0

    # ─────────────────────────────────────────────────────────
    # Core RL Interface
    # ─────────────────────────────────────────────────────────

    def _compute_obs(self) -> np.ndarray:
        """
        Build observation vector from PX4 telemetry.

        Returns 12-dim vector:
          [pos_error_n, pos_error_e, pos_error_d,
           vel_n, vel_e, vel_d,
           roll, pitch,
           roll_rate, pitch_rate, yaw_rate,
           altitude_agl]
        """
        # Position error relative to target
        # For Stage 1, we use relative NED from home
        # Approximate position from telemetry
        pos_error = self.target_position - self._position_ned

        # Velocity
        vel = self._velocity_ned

        # Attitude
        roll = self._attitude_euler[0]
        pitch = self._attitude_euler[1]

        # Angular velocity (approximated from attitude change)
        ang_vel = self._attitude_rate

        # Altitude AGL (Down axis is negative of altitude)
        altitude = -self._position_ned[2]

        obs = np.concatenate(
            [
                pos_error,                     # [0:3]
                vel,                           # [3:6]
                [roll, pitch],                 # [6:8]
                ang_vel,                       # [8:11]
                [altitude],                    # [11]
            ]
        ).astype(np.float32)

        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _compute_reward(self, obs: np.ndarray, action: np.ndarray) -> float:
        """
        Compute shaped reward for hover stabilization.

        Components:
          1. Position error: penalize distance from target
          2. Velocity: penalize speed (want to hover still)
          3. Orientation: penalize excessive tilt
          4. Alive bonus: reward for surviving
          5. Action smoothness: penalize jerky controls
        """
        # Position error (L2 norm)
        pos_error = np.linalg.norm(obs[0:3])

        # Velocity magnitude
        vel_magnitude = np.linalg.norm(obs[3:6])

        # Orientation error (roll + pitch from level)
        orientation_error = abs(obs[6]) + abs(obs[7])

        # Action smoothness (penalize change from previous action)
        action_change = np.linalg.norm(action - self._prev_action)
        self._prev_action = action.copy()

        # Shaped reward
        reward = (
            self.w_position * pos_error
            + self.w_velocity * vel_magnitude
            + self.w_orientation * orientation_error
            + self.w_alive
            + self.w_action * action_change
        )

        # Bonus for being close to target
        if pos_error < self.position_tolerance:
            reward += 1.0
            self._consecutive_success_steps += 1
        else:
            self._consecutive_success_steps = 0

        # Extra bonus for sustained hovering
        if self._consecutive_success_steps > 50:
            reward += 2.0

        return float(reward)

    def _check_terminated(self, obs: np.ndarray) -> bool:
        """
        Check termination conditions (episode failure).

        Terminate if:
          - Crashed (altitude too low)
          - Flipped (tilt too large)
          - Left geofence
          - Moving too fast
        """
        altitude = obs[11]
        roll = abs(obs[6])
        pitch = abs(obs[7])
        vel = np.linalg.norm(obs[3:6])
        pos_error = np.linalg.norm(obs[0:3])

        # Crash check
        if altitude < self.min_altitude:
            logger.debug("TERMINATED: Altitude too low (crashed)")
            return True

        # Excessive tilt (drone flipping)
        if roll > self.max_tilt or pitch > self.max_tilt:
            logger.debug("TERMINATED: Excessive tilt")
            return True

        # Geofence violation
        if pos_error > self.geofence_radius:
            logger.debug("TERMINATED: Geofence violation")
            return True

        # Excessive velocity
        if vel > self.max_velocity:
            logger.debug("TERMINATED: Excessive velocity")
            return True

        return False

    def _check_truncated(self) -> bool:
        """Check if episode should be truncated (time limit)."""
        import time

        elapsed = time.time() - self._episode_start_time
        return elapsed > self.max_episode_time

    async def _apply_action(self, action: np.ndarray):
        """
        Send attitude + thrust command to PX4 via MAVSDK offboard control.

        Following PX4 official offboard docs:
          https://docs.px4.io/main/en/flight_modes/offboard.html

        Action mapping (all normalized [-1, 1]):
          action[0] → roll    [-max_tilt, +max_tilt] radians
          action[1] → pitch   [-max_tilt, +max_tilt] radians
          action[2] → yaw_rate [-max_yaw_rate, +max_yaw_rate] rad/s
          action[3] → thrust  [0, 1] (mapped from [-1,1] via (a+1)/2)
        """
        from mavsdk.offboard import Attitude

        # Scale actions
        roll_deg = float(np.degrees(action[0] * self.max_tilt_cmd))
        pitch_deg = float(np.degrees(action[1] * self.max_tilt_cmd))
        yaw_rate = float(np.degrees(action[2] * self.max_yaw_rate))
        thrust = float(np.clip((action[3] + 1.0) / 2.0, 0.0, 1.0))

        # Send attitude command
        await self._drone.offboard.set_attitude(
            Attitude(roll_deg, pitch_deg, yaw_rate, thrust)
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict]:
        """Reset with hover-specific initialization."""
        self._prev_action = np.zeros(4, dtype=np.float32)
        self._consecutive_success_steps = 0
        return super().reset(seed=seed, options=options)
