# Official PX4 SITL + Gazebo Harmonic on Ubuntu 24.04 (Noble)
# Follows:
#   - https://docs.px4.io/main/en/dev_setup/dev_env_linux_ubuntu.html
#   - https://gazebosim.org/docs/harmonic/install_ubuntu/
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Core tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo git curl wget lsb-release gnupg2 ca-certificates \
    python3 python3-pip python3-venv cmake ninja-build build-essential \
    mesa-utils libgl1 libglx-mesa0 \
    && rm -rf /var/lib/apt/lists/*

# Official Gazebo Harmonic installation (Ubuntu 24.04 Noble)
RUN curl -sSL https://packages.osrfoundation.org/gazebo.gpg \
      --output /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable noble main" \
      > /etc/apt/sources.list.d/gazebo-stable.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends gz-harmonic && \
    rm -rf /var/lib/apt/lists/*

# Copy PX4 setup scripts and run official ubuntu.sh (--no-sim-tools since gz-harmonic is installed above)
COPY PX4-Autopilot/Tools/setup /tmp/px4_setup
RUN cd /tmp/px4_setup && \
    bash ./ubuntu.sh --no-sim-tools && \
    rm -rf /tmp/px4_setup /var/lib/apt/lists/*

# OpenCV & cppzmq dev required by PX4 gz_plugins / gz_bridge
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopencv-dev \
    cppzmq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/PX4-Autopilot
