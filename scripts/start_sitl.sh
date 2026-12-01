#!/usr/bin/env bash
###############################################################################
# start_sitl.sh — Launch PX4 SITL + Gazebo Harmonic for RL training
#
# Official PX4 SITL targets:
#   https://docs.px4.io/main/en/sim_gazebo_gz/
#
# Automatically uses native `gz` if available, or falls back to the
# `drone_rl_px4:harmonic` Docker container (Ubuntu 24.04 + official gz-harmonic)
# on Ubuntu 26.04 hosts.
#
# Usage:
#   bash start_sitl.sh [--headless] [--speed FACTOR] [--vehicle MODEL]
#
# Examples:
#   bash start_sitl.sh                     # Normal (with Gazebo GUI)
#   bash start_sitl.sh --headless          # No GUI (faster training, 0.0% diff)
#   bash start_sitl.sh --speed 2           # 2x speed
#   bash start_sitl.sh --vehicle gz_x500   # Specific vehicle model
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PX4_DIR="$PROJECT_DIR/PX4-Autopilot"
DOCKER_IMAGE="drone_rl_px4:harmonic"

# Defaults
HEADLESS=false
SPEED=1
VEHICLE="gz_x500"  # Default PX4 Gazebo Harmonic quadrotor

# Parse args
while [[ $# -gt 0 ]]; do
  case "$1" in
    --headless) HEADLESS=true; shift ;;
    --speed)    SPEED="$2"; shift 2 ;;
    --vehicle)  VEHICLE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Check PX4 exists
if [ ! -d "$PX4_DIR" ] || [ ! -f "$PX4_DIR/Makefile" ]; then
  echo "❌ PX4-Autopilot not found at $PX4_DIR"
  echo "   Run: bash scripts/install_stack.sh"
  exit 1
fi

echo "============================================================"
echo "  🚁 Starting PX4 SITL + Gazebo Harmonic"
echo "============================================================"
echo ""
echo "  PX4 Directory: $PX4_DIR"
echo "  Vehicle Model: $VEHICLE"
echo "  Headless:      $HEADLESS"
echo "  Speed Factor:  ${SPEED}x"
echo ""
echo "  MAVSDK connects: udpin://0.0.0.0:14540"
echo "  QGC connects:    udp://0.0.0.0:14550"
echo ""
echo "============================================================"
echo ""

if command -v gz &>/dev/null; then
  cd "$PX4_DIR"
  export PX4_SIM_SPEED_FACTOR="$SPEED"
  if [ "$HEADLESS" = true ]; then
    export HEADLESS=1
    echo "🖥️  Running native headless (no Gazebo GUI)"
  fi
  echo "🔨 Building and launching: make px4_sitl $VEHICLE"
  exec make px4_sitl "$VEHICLE"
fi

# Fallback: Run in official Ubuntu 24.04 + Gazebo Harmonic Docker container
if ! docker image inspect "$DOCKER_IMAGE" &>/dev/null; then
  echo "❌ Neither native 'gz' nor Docker image '$DOCKER_IMAGE' found."
  echo "   Build the Docker image with:"
  echo "     cd $PROJECT_DIR && docker build -t $DOCKER_IMAGE -f docker/Dockerfile ."
  exit 1
fi

TTY_FLAG="-i"
if [ -t 0 ] && [ -t 1 ]; then
  TTY_FLAG="-it"
fi

DOCKER_ARGS=(
  --rm "$TTY_FLAG"
  --network host
  --user "$(id -u):$(id -g)"
  -v "$PX4_DIR:/workspace/PX4-Autopilot"
  -w /workspace/PX4-Autopilot
  -e "PX4_SIM_SPEED_FACTOR=$SPEED"
  -e "HOME=/tmp"
)

if [ "$HEADLESS" = true ]; then
  DOCKER_ARGS+=(-e "HEADLESS=1")
  echo "🖥️  Running in Docker headless mode (zero GUI overhead, identical physics)"
else
  # Allow local X11 connections for Gazebo GUI
  xhost +local:docker &>/dev/null || true
  DOCKER_ARGS+=(
    -e "DISPLAY=${DISPLAY:-:0}"
    -v "/tmp/.X11-unix:/tmp/.X11-unix:rw"
  )
  if [ -d /dev/dri ]; then
    DOCKER_ARGS+=(--device /dev/dri)
  fi
  echo "🖥️  Running in Docker with Gazebo GUI (DISPLAY=${DISPLAY:-:0})"
fi

echo "🔨 Building and launching inside $DOCKER_IMAGE: make px4_sitl $VEHICLE"
echo ""
exec docker run "${DOCKER_ARGS[@]}" "$DOCKER_IMAGE" make px4_sitl "$VEHICLE"
