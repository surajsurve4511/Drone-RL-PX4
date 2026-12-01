"""
base_drone_env.py — Base Gymnasium wrapper for PX4 SITL via MAVSDK-Python
==========================================================================

This provides the communication bridge between a Gymnasium RL loop and
PX4-Autopilot running in Software-In-The-Loop (SITL) mode with Gazebo.

Official references:
  - MAVSDK-Python:  https://mavsdk.mavlink.io/main/en/python/
  - PX4 Offboard:   https://docs.px4.io/main/en/flight_modes/offboard.html
  - Gymnasium API:  https://gymnasium.farama.org/api/env/

Architecture:
  ┌──────────────┐     MAVLink/UDP      ┌──────────────┐
  │  Gymnasium   │ ◄──────────────────► │  PX4 SITL    │
  │  Environment │    MAVSDK-Python      │  + Gazebo    │
  └──────────────┘                       └──────────────┘
        ▲                                       ▲
        │ step() / reset()                      │
        ▼                                       │
  ┌──────────────┐                     ┌──────────────┐
  │  SB3 Agent   │                     │ QGroundControl│
  │  (PPO/SAC)   │                     │  (Monitoring) │
  └──────────────┘                     └──────────────┘
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import abstractmethod
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import yaml

logger = logging.getLogger(__name__)


class BaseDroneEnv(gym.Env):
    """
    Base Gymnasium environment for PX4 SITL drone control.

    Provides:
      - Async MAVSDK connection management
      - Arming / disarming / offboard mode switching
      - Telemetry subscription (position, velocity, attitude)
      - Safe episode reset via PX4 SITL reset or reposition
      - Synchronous step() wrapper around async MAVSDK calls

    Subclasses implement:
      - _compute_obs()     → observation vector from telemetry
      - _compute_reward()  → scalar reward
      - _check_terminated() → bool (crash, out of bounds, etc.)
      - _check_truncated()  → bool (max time, etc.)
      - _apply_action()     → send action to PX4
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        config_path: str = "config/drone_params.yaml",
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.render_mode = render_mode

        # Load configuration
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # Connection parameters (official MAVSDK default)
        self.mavsdk_address = self.config["connection"]["mavsdk_address"]

        # Safety limits
        safety = self.config["safety"]
        self.max_altitude = safety["max_episode_altitude"]
        self.min_altitude = safety["min_altitude"]
        self.max_velocity = safety["max_velocity_magnitude"]
        self.max_tilt = np.radians(safety["max_tilt"])
        self.geofence_radius = safety["geofence_radius"]
        self.max_episode_time = safety["max_episode_time"]

        # State tracking
        self._drone = None
        self._connected = False
        self._armed = False
        self._offboard_active = False
        self._event_loop = None
        self._telemetry_tasks = []
        self._step_count = 0
        self._episode_start_time = 0.0

        # Telemetry state (updated asynchronously)
        self._position_ned = np.zeros(3, dtype=np.float32)  # North, East, Down
        self._velocity_ned = np.zeros(3, dtype=np.float32)
        self._attitude_euler = np.zeros(3, dtype=np.float32)  # Roll, Pitch, Yaw (rad)
        self._attitude_rate = np.zeros(3, dtype=np.float32)   # Angular velocities
        self._is_armed = False
        self._flight_mode = "UNKNOWN"

    # ─────────────────────────────────────────────────────────
    # Async Event Loop Management
    # ─────────────────────────────────────────────────────────

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        """Get or create the asyncio event loop for MAVSDK calls."""
        if self._event_loop is None or self._event_loop.is_closed():
            self._event_loop = asyncio.new_event_loop()
        return self._event_loop

    def _run_async(self, coro):
        """Run an async coroutine synchronously (for Gymnasium interface)."""
        loop = self._get_loop()
        return loop.run_until_complete(coro)

    # ─────────────────────────────────────────────────────────
    # MAVSDK Connection (Official: https://mavsdk.mavlink.io)
    # ─────────────────────────────────────────────────────────

    async def _connect(self):
        """
        Connect to PX4 SITL via MAVSDK.

        Official connection pattern from MAVSDK-Python docs:
          drone = System()
          await drone.connect(system_address="udpin://0.0.0.0:14540")
        """
        if self._connected and self._drone is not None:
            return

        try:
            from mavsdk import System

            self._drone = System()
            await self._drone.connect(system_address=self.mavsdk_address)

            # Wait for connection
            logger.info("Waiting for drone connection...")
            async for state in self._drone.core.connection_state():
                if state.is_connected:
                    logger.info("Connected to PX4 SITL!")
                    self._connected = True
                    break

            # Allow headless arming without QGC or RC stick
            for param_name, param_val in [("NAV_DLL_ACT", 0), ("COM_RCL_EXCEPT", 4)]:
                try:
                    await self._drone.param.set_param_int(param_name, param_val)
                except Exception as e:
                    logger.debug(f"Could not set {param_name}={param_val}: {e}")

            # Wait for position estimate
            logger.info("Waiting for global position estimate...")
            async for health in self._drone.telemetry.health():
                if health.is_global_position_ok and health.is_home_position_ok:
                    logger.info("Global position estimate OK")
                    break

            # Start telemetry subscriptions
            await self._start_telemetry()

        except ImportError:
            logger.error(
                "mavsdk not installed. Run: pip install mavsdk\n"
                "Official docs: https://mavsdk.mavlink.io/main/en/python/"
            )
            raise
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            raise

    async def _start_telemetry(self):
        """Subscribe to PX4 telemetry streams."""
        drone = self._drone

        await drone.telemetry.set_rate_position_velocity_ned(50.0)
        await drone.telemetry.set_rate_attitude_euler(50.0)

        # Position + Velocity NED (in meters / m/s relative to home)
        self._telemetry_tasks = [
            asyncio.ensure_future(self._pos_vel_loop()),
            asyncio.ensure_future(self._attitude_loop()),
            asyncio.ensure_future(self._ang_vel_loop()),
        ]

    async def _pos_vel_loop(self):
        """Background loop updating NED position (m) and velocity (m/s)."""
        async for pv in self._drone.telemetry.position_velocity_ned():
            self._position_ned = np.array(
                [pv.position.north_m, pv.position.east_m, pv.position.down_m],
                dtype=np.float32,
            )
            self._velocity_ned = np.array(
                [pv.velocity.north_m_s, pv.velocity.east_m_s, pv.velocity.down_m_s],
                dtype=np.float32,
            )

    async def _attitude_loop(self):
        """Background loop updating attitude from telemetry."""
        async for att in self._drone.telemetry.attitude_euler():
            self._attitude_euler = np.array(
                [
                    np.radians(att.roll_deg),
                    np.radians(att.pitch_deg),
                    np.radians(att.yaw_deg),
                ],
                dtype=np.float32,
            )

    async def _ang_vel_loop(self):
        """Background loop updating body angular velocities (rad/s)."""
        async for ang in self._drone.telemetry.attitude_angular_velocity_body():
            self._attitude_rate = np.array(
                [ang.roll_rad_s, ang.pitch_rad_s, ang.yaw_rad_s],
                dtype=np.float32,
            )

    # ─────────────────────────────────────────────────────────
    # Arming & Offboard Control
    # (Official: https://docs.px4.io/main/en/flight_modes/offboard.html)
    # ─────────────────────────────────────────────────────────

    async def _arm_and_takeoff(self, altitude: float = 5.0):
        """
        Arm the drone and take off to target altitude.

        Following PX4 official offboard mode requirements:
          1. Must send setpoint BEFORE entering offboard mode
          2. Must maintain setpoint stream at ≥2Hz (MAVSDK handles this)
        """
        from mavsdk.offboard import OffboardError, PositionNedYaw

        drone = self._drone

        # Ensure we are not stuck in AUTO.LAND from a previous episode
        try:
            await drone.action.hold()
            await asyncio.sleep(0.5)
        except Exception:
            pass

        # Send initial setpoint before starting offboard (PX4 requirement)
        await drone.offboard.set_position_ned(
            PositionNedYaw(0.0, 0.0, 0.0, 0.0)
        )

        # Arm
        logger.info("Arming...")
        await drone.action.arm()
        self._armed = True

        # Start offboard mode
        logger.info("Starting offboard mode...")
        try:
            await drone.offboard.start()
            self._offboard_active = True
        except OffboardError as e:
            logger.error(f"Offboard start failed: {e}")
            await drone.action.disarm()
            raise

        # Command takeoff to target altitude (NED: negative = up)
        logger.info(f"Taking off to {altitude}m...")
        await drone.offboard.set_position_ned(
            PositionNedYaw(0.0, 0.0, -altitude, 0.0)
        )

        # Wait for approximate altitude reached
        await asyncio.sleep(5.0)

    async def _disarm_and_land(self):
        """Safely land and disarm the drone."""
        drone = self._drone
        if drone is None:
            return

        try:
            if self._offboard_active:
                from mavsdk.offboard import OffboardError

                try:
                    await drone.offboard.stop()
                except OffboardError:
                    pass
                self._offboard_active = False

            await drone.action.land()
            # Wait for touchdown (PX4 auto-disarms on landing)
            async for in_air in drone.telemetry.in_air():
                if not in_air:
                    break
            await asyncio.sleep(1.0)
            try:
                await drone.action.disarm()
            except Exception:
                pass  # Already auto-disarmed on landing
            self._armed = False
        except Exception as e:
            logger.warning(f"Disarm/land warning: {e}")

    async def _reset_sitl(self):
        """
        Reset the PX4 SITL simulation state.

        For training, we land → disarm → re-arm → takeoff each episode.
        Alternative: Use Gazebo's /world/reset service for faster resets.
        """
        # Method 1: Kill and re-arm (slower but reliable)
        await self._disarm_and_land()
        await asyncio.sleep(2.0)
        await self._arm_and_takeoff(
            altitude=abs(self.config.get("drone", {}).get("cruise_altitude", 5.0))
        )

    # ─────────────────────────────────────────────────────────
    # Gymnasium Interface
    # ─────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict]:
        """Reset environment for a new episode."""
        super().reset(seed=seed)
        self._step_count = 0
        self._episode_start_time = time.time()

        # Connect if first reset
        if not self._connected:
            self._run_async(self._connect())
            self._run_async(self._arm_and_takeoff())
        else:
            self._run_async(self._reset_sitl())

        # Allow telemetry to stabilize
        time.sleep(0.5)

        obs = self._compute_obs()
        info = self._get_info()
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one RL step."""
        self._step_count += 1

        # Apply action to PX4
        self._run_async(self._apply_action(action))

        # Wait for simulation to advance
        time.sleep(1.0 / self.config.get("connection", {}).get("sitl_speedup", 1.0) / 20.0)

        # Compute outputs
        obs = self._compute_obs()
        reward = self._compute_reward(obs, action)
        terminated = self._check_terminated(obs)
        truncated = self._check_truncated()
        info = self._get_info()

        return obs, reward, terminated, truncated, info

    async def _shutdown_telemetry(self):
        """Cancel and await all background telemetry tasks cleanly."""
        for task in self._telemetry_tasks:
            task.cancel()
        if self._telemetry_tasks:
            await asyncio.gather(*self._telemetry_tasks, return_exceptions=True)
        self._telemetry_tasks.clear()

    def close(self):
        """Clean up: land, disarm, cancel telemetry tasks, close connection."""
        if self._connected and self._drone:
            try:
                self._run_async(self._disarm_and_land())
            except Exception:
                pass
        if self._event_loop and not self._event_loop.is_closed():
            try:
                self._run_async(self._shutdown_telemetry())
            except Exception:
                pass
            self._event_loop.close()

    def _get_info(self) -> dict:
        """Return auxiliary info dict."""
        return {
            "position_ned": self._position_ned.copy(),
            "velocity_ned": self._velocity_ned.copy(),
            "attitude_euler": self._attitude_euler.copy(),
            "step_count": self._step_count,
            "episode_time": time.time() - self._episode_start_time,
        }

    # ─────────────────────────────────────────────────────────
    # Abstract methods (implement in subclasses)
    # ─────────────────────────────────────────────────────────

    @abstractmethod
    def _compute_obs(self) -> np.ndarray:
        """Compute observation vector from current telemetry state."""
        ...

    @abstractmethod
    def _compute_reward(self, obs: np.ndarray, action: np.ndarray) -> float:
        """Compute scalar reward for the current step."""
        ...

    @abstractmethod
    def _check_terminated(self, obs: np.ndarray) -> bool:
        """Check if episode should end (crash, out of bounds, etc.)."""
        ...

    @abstractmethod
    def _check_truncated(self) -> bool:
        """Check if episode should be truncated (max time, etc.)."""
        ...

    @abstractmethod
    async def _apply_action(self, action: np.ndarray):
        """Send action to PX4 via MAVSDK offboard control."""
        ...
