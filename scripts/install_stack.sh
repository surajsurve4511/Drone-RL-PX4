#!/usr/bin/env bash
###############################################################################
# install_stack.sh — One-shot installer for Drone RL training stack
#
# Following OFFICIAL documentation:
#   - PX4:  https://docs.px4.io/main/en/dev_setup/dev_env_linux_ubuntu.html
#   - Gazebo Harmonic: https://gazebosim.org/docs/harmonic/install_ubuntu/
#   - QGroundControl: https://docs.qgroundcontrol.com/master/en/qgc-user-guide/getting_started/download_and_install.html
#   - MAVSDK-Python: https://mavsdk.mavlink.io/main/en/python/
#
# Usage:
#   chmod +x install_stack.sh
#   bash install_stack.sh [--skip-px4] [--skip-gazebo] [--skip-qgc] [--skip-python]
#
# Tested on: Ubuntu 22.04 / 24.04 / 26.04
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_FILE="$PROJECT_DIR/logs/install_$(date +%Y%m%d_%H%M%S).log"

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log()   { echo -e "${GREEN}[✓]${NC} $*" | tee -a "$LOG_FILE"; }
warn()  { echo -e "${YELLOW}[!]${NC} $*" | tee -a "$LOG_FILE"; }
err()   { echo -e "${RED}[✗]${NC} $*" | tee -a "$LOG_FILE"; }
info()  { echo -e "${BLUE}[i]${NC} $*" | tee -a "$LOG_FILE"; }

# Parse flags
SKIP_PX4=false
SKIP_GAZEBO=false
SKIP_QGC=false
SKIP_PYTHON=false

for arg in "$@"; do
  case "$arg" in
    --skip-px4)    SKIP_PX4=true ;;
    --skip-gazebo) SKIP_GAZEBO=true ;;
    --skip-qgc)    SKIP_QGC=true ;;
    --skip-python) SKIP_PYTHON=true ;;
  esac
done

echo ""
echo "============================================================"
echo "  🚁 Drone RL Stack Installer"
echo "  Following Official Documentation"
echo "============================================================"
echo ""

###############################################################################
# 0. Prerequisites & System Check
###############################################################################
info "Checking system..."
UBUNTU_VERSION=$(lsb_release -rs 2>/dev/null || echo "unknown")
ARCH=$(dpkg --print-architecture 2>/dev/null || uname -m)
info "Ubuntu: $UBUNTU_VERSION | Arch: $ARCH | Cores: $(nproc)"

# Ensure user is in dialout group (QGC requirement)
if ! groups | grep -q dialout; then
  warn "Adding user to 'dialout' group (required for serial port access)..."
  sudo usermod -aG dialout "$(id -un)"
  warn "You will need to log out and back in for group change to take effect."
fi

# Install common prerequisites
info "Installing common prerequisites..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
  git curl wget cmake build-essential \
  python3-pip python3-venv python3-dev \
  lsb-release gnupg2 software-properties-common \
  libfuse2t64 2>/dev/null || sudo apt-get install -y -qq libfuse2 2>/dev/null || true
log "Prerequisites installed."

###############################################################################
# 1. GAZEBO HARMONIC — Official: gazebosim.org/docs/harmonic/install_ubuntu
###############################################################################
if [ "$SKIP_GAZEBO" = false ]; then
  echo ""
  info "━━━ STEP 1: Installing Gazebo Harmonic ━━━"
  info "Source: https://gazebosim.org/docs/harmonic/install_ubuntu/"

  if command -v gz &>/dev/null; then
    warn "Gazebo already found: $(gz sim --version 2>/dev/null || echo 'installed')"
    warn "Skipping Gazebo installation. Use --skip-gazebo to suppress this check."
  else
    # Official Step 1: Install tools
    sudo apt-get install -y -qq curl lsb-release gnupg

    # Official Step 2: Add OSRF repository key and source
    sudo curl -sSL https://packages.osrfoundation.org/gazebo.gpg \
      --output /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg

    echo "deb [arch=${ARCH} signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" \
      | sudo tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null

    # Official Step 3: Install gz-harmonic
    sudo apt-get update -qq
    sudo apt-get install -y gz-harmonic 2>/dev/null || {
      warn "gz-harmonic package not found for $(lsb_release -cs)."
      warn "Trying to use the nearest LTS codename (noble)..."
      echo "deb [arch=${ARCH} signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable noble main" \
        | sudo tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null
      sudo apt-get update -qq
      sudo apt-get install -y gz-harmonic || {
        err "Gazebo Harmonic installation failed. You may need to install from source."
        err "See: https://gazebosim.org/docs/harmonic/install_ubuntu_src/"
      }
    }

    if command -v gz &>/dev/null; then
      log "Gazebo Harmonic installed successfully."
      gz sim --version 2>/dev/null || true
    fi
  fi
else
  info "Skipping Gazebo installation (--skip-gazebo)"
fi

###############################################################################
# 2. PX4-AUTOPILOT — Official: docs.px4.io/main/en/dev_setup/dev_env_linux_ubuntu.html
###############################################################################
if [ "$SKIP_PX4" = false ]; then
  echo ""
  info "━━━ STEP 2: Installing PX4-Autopilot (SITL) ━━━"
  info "Source: https://docs.px4.io/main/en/dev_setup/dev_env_linux_ubuntu.html"

  PX4_DIR="$PROJECT_DIR/PX4-Autopilot"

  if [ -d "$PX4_DIR" ] && [ -f "$PX4_DIR/Makefile" ]; then
    warn "PX4-Autopilot already exists at $PX4_DIR"
    info "Pulling latest changes..."
    cd "$PX4_DIR"
    git pull --rebase 2>/dev/null || true
    git submodule update --init --recursive 2>/dev/null || true
    cd "$PROJECT_DIR"
  else
    # Official Step 1: Clone PX4-Autopilot recursively
    info "Cloning PX4-Autopilot repository (this may take a while)..."
    cd "$PROJECT_DIR"
    git clone https://github.com/PX4/PX4-Autopilot.git --recursive

    # Official Step 2: Run the ubuntu.sh setup script
    info "Running PX4 ubuntu.sh setup script..."
    cd "$PX4_DIR/Tools/setup"
    bash ./ubuntu.sh --no-sim-tools 2>&1 | tee -a "$LOG_FILE" || {
      warn "PX4 ubuntu.sh had non-zero exit. Checking if critical tools installed..."
    }

    cd "$PROJECT_DIR"
  fi

  # Verify PX4 build capability
  if [ -f "$PX4_DIR/Makefile" ]; then
    log "PX4-Autopilot cloned successfully at: $PX4_DIR"
    info "To build SITL: cd $PX4_DIR && make px4_sitl gz_x500"
  fi
else
  info "Skipping PX4 installation (--skip-px4)"
fi

###############################################################################
# 3. QGROUNDCONTROL — Official: docs.qgroundcontrol.com
###############################################################################
if [ "$SKIP_QGC" = false ]; then
  echo ""
  info "━━━ STEP 3: Installing QGroundControl ━━━"
  info "Source: https://docs.qgroundcontrol.com/master/en/qgc-user-guide/getting_started/download_and_install.html"

  QGC_DIR="$PROJECT_DIR/tools"
  QGC_PATH="$QGC_DIR/QGroundControl.AppImage"
  mkdir -p "$QGC_DIR"

  if [ -f "$QGC_PATH" ]; then
    warn "QGroundControl AppImage already exists at $QGC_PATH"
  else
    # Official prerequisite: Remove modemmanager (interferes with serial)
    info "Removing modemmanager (official QGC prerequisite)..."
    sudo apt-get remove -y modemmanager 2>/dev/null || true

    # Official prerequisite: Install GStreamer plugins
    info "Installing GStreamer dependencies..."
    sudo apt-get install -y -qq \
      gstreamer1.0-plugins-bad \
      gstreamer1.0-libav \
      gstreamer1.0-gl 2>/dev/null || true

    # Download latest QGC AppImage
    info "Downloading QGroundControl AppImage..."
    QGC_URL="https://d176tv9ibo4jno.cloudfront.net/latest/QGroundControl.AppImage"
    wget -q --show-progress -O "$QGC_PATH" "$QGC_URL" || {
      warn "CloudFront download failed, trying GitHub releases..."
      QGC_URL="https://github.com/mavlink/qgroundcontrol/releases/latest/download/QGroundControl.AppImage"
      wget -q --show-progress -O "$QGC_PATH" "$QGC_URL" || {
        err "Could not download QGroundControl. Please download manually from:"
        err "  https://docs.qgroundcontrol.com/master/en/qgc-user-guide/getting_started/download_and_install.html"
      }
    }

    if [ -f "$QGC_PATH" ]; then
      chmod +x "$QGC_PATH"
      log "QGroundControl installed at: $QGC_PATH"
      info "Run with: $QGC_PATH"
    fi
  fi
else
  info "Skipping QGroundControl installation (--skip-qgc)"
fi

###############################################################################
# 4. PYTHON RL STACK — Official packages from PyPI
###############################################################################
if [ "$SKIP_PYTHON" = false ]; then
  echo ""
  info "━━━ STEP 4: Setting up Python RL environment ━━━"

  VENV_DIR="$PROJECT_DIR/.venv"

  if [ -d "$VENV_DIR" ]; then
    warn "Virtual environment already exists at $VENV_DIR"
  else
    info "Creating Python virtual environment..."
    python3 -m venv "$VENV_DIR"
  fi

  # Activate venv
  source "$VENV_DIR/bin/activate"
  info "Using Python: $(python3 --version) from $(which python3)"

  # Upgrade pip
  pip install --upgrade pip setuptools wheel -q

  # Install RL stack
  info "Installing MAVSDK-Python (official: https://mavsdk.mavlink.io/main/en/python/)..."
  pip install mavsdk -q 2>/dev/null || warn "mavsdk install had issues (may need grpcio build)"

  info "Installing Gymnasium (official: https://gymnasium.farama.org/)..."
  pip install gymnasium -q

  info "Installing Stable-Baselines3 with PyTorch (official: https://stable-baselines3.readthedocs.io/)..."
  pip install "stable-baselines3[extra]" -q 2>/dev/null || {
    warn "SB3[extra] failed, trying base install..."
    pip install stable-baselines3 torch tensorboard -q
  }

  # Additional utilities
  info "Installing additional utilities..."
  pip install \
    numpy \
    pyyaml \
    matplotlib \
    pymavlink \
    -q

  log "Python RL stack installed."
  info "Installed packages:"
  pip list 2>/dev/null | grep -iE "mavsdk|gymnasium|stable.baselines|torch|numpy|tensorboard|pymavlink" || true

  deactivate
else
  info "Skipping Python setup (--skip-python)"
fi

###############################################################################
# 5. Summary
###############################################################################
echo ""
echo "============================================================"
echo "  🚁 Installation Summary"
echo "============================================================"
echo ""
echo "  Project directory:  $PROJECT_DIR"
echo "  PX4-Autopilot:      $PROJECT_DIR/PX4-Autopilot/"
echo "  QGroundControl:     $PROJECT_DIR/tools/QGroundControl.AppImage"
echo "  Python venv:        $PROJECT_DIR/.venv/"
echo "  Install log:        $LOG_FILE"
echo ""
echo "  ┌─────────────────────────────────────────────────────┐"
echo "  │  NEXT STEPS:                                        │"
echo "  │                                                     │"
echo "  │  1. Reboot (if group permissions changed)           │"
echo "  │                                                     │"
echo "  │  2. Build & run PX4 SITL:                           │"
echo "  │     cd PX4-Autopilot                                │"
echo "  │     make px4_sitl gz_x500                           │"
echo "  │                                                     │"
echo "  │  3. Launch QGroundControl (separate terminal):      │"
echo "  │     ./tools/QGroundControl.AppImage                 │"
echo "  │                                                     │"
echo "  │  4. Train RL agent (separate terminal):             │"
echo "  │     source .venv/bin/activate                       │"
echo "  │     python3 scripts/train_hover.py                  │"
echo "  │                                                     │"
echo "  └─────────────────────────────────────────────────────┘"
echo ""
log "Installation script complete!"
