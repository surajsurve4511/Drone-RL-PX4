# Drone-RL-PX4 — Free Open-Source Autonomous Drone Reinforcement Learning Stack

[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![RL: Stable-Baselines3](https://img.shields.io/badge/RL-Stable--Baselines3-green.svg)](https://stable-baselines3.readthedocs.io/)
[![Sim: PX4 + Gazebo + MuJoCo](https://img.shields.io/badge/Sim-PX4%20%7C%20Gazebo%20%7C%20MuJoCo-orange.svg)](https://px4.io/)

![Drone-RL-PX4 Architecture](docs/architecture.png)

**Drone-RL-PX4** is a **free, open-source, end-to-end Deep Reinforcement Learning (DRL) framework for autonomous quadrotor UAV control**. It bridges **PX4-Autopilot Software-In-The-Loop (SITL)**, **Gazebo Harmonic**, **MuJoCo (`x500_quadrotor.xml`)**, **MAVSDK-Python**, **Gymnasium**, and **Stable-Baselines3 (PPO/SAC)** into one reproducible, containerized research and engineering stack.

---

## Problem Statement & Societal Impact

### The Problem
1. **High Cost & Fragility of UAV RL Tooling:** Setting up PX4 SITL, Gazebo Harmonic, MAVLink bridges, and Gymnasium wrappers from scratch takes weeks of brittle dependency debugging, while commercial UAV simulation suites are prohibitively expensive for students, labs, and open-source robotics teams.
2. **Sim-to-Flight Gap:** Purely kinematic toy environments lack realistic flight-controller dynamics, whereas full Gazebo SITL runs slower for early policy iteration.

### The Open-Source Solution
**Drone-RL-PX4** provides a **dual-fidelity, one-shot open-source UAV RL pipeline**:
- **Fast MuJoCo Physics (`MujocoDroneEnv`)** for rapid PPO/SAC policy prototyping (`train_mujoco.py`, `eval_mujoco.py`).
- **Full PX4 SITL + Gazebo Harmonic (`BaseDroneEnv`, `DroneHoverEnv`)** for realistic flight-controller-in-the-loop training (`train_hover.py`, `eval_policy.py`).
- **One-Shot Installer & Docker (`install_stack.sh`, `docker/Dockerfile`)** eliminating manual environment setup overhead.

---

## Theoretical Foundations & Control Architecture

1. **Markov Decision Process (MDP) Formulation for Quadrotor Stabilization:**
   - **State Space ($\mathcal{S}$):** Position error, linear velocity, attitude orientation, and angular rates.
   - **Action Space ($\mathcal{A}$):** Continuous body-rate / thrust or velocity setpoints transmitted via MAVSDK offboard control or MuJoCo actuators.
   - **Reward Shaping:** Combines dense Euclidean position/altitude tracking penalties, velocity damping, survival bonuses, and safety-envelope termination (`config/drone_params.yaml`).
2. **Off-Policy & On-Policy Deep RL (`Stable-Baselines3`):**
   Supports **PPO** (Proximal Policy Optimization) and **SAC** (Soft Actor-Critic) configured declaratively via `config/training.yaml` with TensorBoard logging (`logs/`).
3. **Curriculum Learning Progression:**
   Designed as a 5-stage progressive curriculum: *Hover Stabilization → Waypoint Navigation → LiDAR Obstacle Avoidance → Vision Target Tracking → Multi-Drone Swarm*.

```mermaid
flowchart LR
    A[RL Agent: PPO / SAC] -->|Action Setpoints| B[Gymnasium Wrapper: BaseDroneEnv / MujocoDroneEnv]
    B -->|MAVSDK Offboard / Actuators| C[PX4 SITL + Gazebo Harmonic / MuJoCo x500]
    C -->|Telemetry & Odometry| B
    B -->|State + Shaped Reward| A
```

---

## Feature Map & Implemented Components

| Component | Capabilities | Status | File |
| :--- | :--- | :--- | :--- |
| **Gymnasium Envs** | `BaseDroneEnv` (PX4/MAVSDK), `DroneHoverEnv` (Stage 1 Hover), `MujocoDroneEnv` | Implemented | [`envs/`](envs/) |
| **Training & Eval Scripts** | `train_hover.py`, `eval_policy.py`, `train_mujoco.py`, `eval_mujoco.py` | Implemented | [`scripts/`](scripts/) |
| **Stack & SITL Automation** | `install_stack.sh`, `start_sitl.sh` (headless & GUI modes) | Implemented | [`scripts/`](scripts/) |
| **Quadrotor Physics Model** | `x500_quadrotor.xml` MuJoCo MJCF model | Implemented | [`models/x500_quadrotor.xml`](models/x500_quadrotor.xml) |
| **Declarative Configs** | Flight dynamics, safety limits (`drone_params.yaml`), RL hyperparameters (`training.yaml`) | Implemented | [`config/`](config/) |
| **Docker Environment** | Reproducible containerized stack | Implemented | [`docker/Dockerfile`](docker/Dockerfile) |
| **Unit Tests** | Config loading & reward function tests pass; space tests require `gymnasium` | Implemented (`2 passed` without `gymnasium`) | [`tests/test_env_check.py`](tests/test_env_check.py) |

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/surajsurve4511/Drone-RL-PX4.git
cd Drone-RL-PX4

# 2. Install PX4 SITL + Gazebo Harmonic + QGroundControl (or use Docker)
bash scripts/install_stack.sh --skip-python

# 3. Activate your Python/Conda environment with PyTorch, SB3, Gymnasium, MAVSDK
conda activate mujoco

# 4a. Train with MuJoCo (fast physics)
python3 scripts/train_mujoco.py

# 4b. Or train with PX4 SITL + Gazebo (Headless)
bash scripts/start_sitl.sh --headless
python3 scripts/train_hover.py
```

---

## Pending Work & Roadmap (Call for Contributors)

- [ ] **Stage 2–5 Environments:** Waypoint navigation, LiDAR obstacle avoidance, camera target tracking, and multi-drone swarm coordination.
- [ ] **Sim-to-Real Domain Randomization:** Wind gusts, mass/inertia perturbation, and sensor noise injection.
- [ ] **CI Mocked Tests:** Mock `gymnasium` and `mavsdk` in `tests/` so full suite runs in lightweight CI containers.

See [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

---

## Legal, Licensing & Attribution

- **Open-Source License:** Original environments, scripts, and configs are licensed under **GNU AGPL-3.0-or-later** — see [LICENSE](LICENSE). *(External tools such as PX4-Autopilot retain their respective upstream licenses and are excluded from this repository's source tree.)*
- **Research & Prior Art Citation:** See [CITATION.cff](CITATION.cff).
- **Commercial / Proprietary Licensing:** For closed-source commercial UAV autonomy integrations or consulting without AGPL-3.0 obligations, contact **Suraj Prakash Surve** (`@surajsurve4511` / [surajsurve4511.github.io](https://surajsurve4511.github.io)).

---

**Topics & Tags:** `#drone-rl` `#px4-sitl` `#gazebo-harmonic` `#mujoco` `#reinforcement-learning` `#stable-baselines3` `#gymnasium` `#mavsdk` `#autonomous-uav` `#quadrotor` `#robotics`
