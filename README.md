<div align="center">

# DriveRL — Vision-Based Autonomous Driving

### CARLA Simulator × Deep Reinforcement Learning (DQN / DDQN)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![CARLA](https://img.shields.io/badge/CARLA-0.9.16-1a1a2e?style=for-the-badge&logo=unrealengine&logoColor=white)](https://carla.org)
[![License](https://img.shields.io/badge/License-MIT-00C853?style=for-the-badge)](LICENSE)

**An end-to-end autonomous driving agent that learns to navigate urban environments through visual perception and reward-driven reinforcement learning.**

</div>

---

## Overview

**DriveRL** is a vision-based autonomous driving system built with the [CARLA Simulator](https://carla.org/) and Deep Reinforcement Learning. The agent learns **lane following**, **steering control**, and **obstacle avoidance** directly from raw camera observations — no hand-crafted perception rules.

The system implements **Deep Q-Networks (DQN)** and **Double Deep Q-Networks (DDQN)**, combining learned steering control with PID-based speed regulation inside a high-fidelity simulated urban environment.

### Key Features

- **Deep RL Control** — DQN/DDQN agents learn steering from 128×128 grayscale camera frames
- **Hybrid Control** — RL-based steering + PID longitudinal speed controller at 30 km/h target
- **Multi-Sensor Suite** — RGB, semantic segmentation, depth, LiDAR, radar, GPS, and IMU sensors
- **Safety Systems** — Collision detection, traffic light compliance, obstacle proximity braking
- **Route Planning** — Global route planning with waypoint-following across the CARLA map
- **Performance Grading** — Automated evaluation reports with A+ through F grading
- **Interactive Visualization** — 9 switchable camera views with real-time AI dashboard overlay
- **Experience Replay** — 10,000-experience circular buffer for stable off-policy learning

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        DriveRL Training Loop                            │
│                                                                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────────────┐  │
│  │  CARLA    │───▶│  Camera   │───▶│  CNN     │───▶│  DQN / DDQN     │  │
│  │ Simulator │    │ 128×128  │    │ Feature  │    │  Agent          │  │
│  │           │◀───│ Grayscale│    │ Extractor│    │  (ε-greedy)     │  │
│  └──────────┘    └──────────┘    └──────────┘    └────────┬─────────┘  │
│       ▲                                                    │            │
│       │           ┌──────────────────┐                     │            │
│       │           │ Experience Replay │◀────────────────────┘            │
│       │           │ Buffer (10,000)   │                                  │
│       │           └──────────────────┘                                  │
│       │                                                                  │
│       └──── Reward: Lane Alignment + Centering − Collision Penalty      │
└─────────────────────────────────────────────────────────────────────────┘
```

### Neural Network

```
Input: 128 × 128 × 1 (Grayscale Frame)
  │
  ├─ Conv2D(1→32, 8×8, stride=4) + BatchNorm + ReLU
  ├─ Conv2D(32→64, 4×4, stride=3) + BatchNorm + ReLU
  ├─ Conv2D(64→64, 3×3, stride=1) + BatchNorm + ReLU
  │
  ├─ Flatten: 64 × 8 × 8 = 4,096
  │
  ├─ Dense(4096 → 256) + BatchNorm + ReLU
  ├─ Dense(256 → 32)   + BatchNorm + ReLU
  └─ Dense(32 → 13)    ← Q-values for 13 steering actions
```

### Action Space

13 discrete steering actions spanning `[-0.75, +0.75]`:

| Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|:------|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:--:|:--:|:--:|
| **Steer** | -0.75 | -0.50 | -0.25 | -0.15 | -0.10 | -0.05 | 0.00 | +0.05 | +0.10 | +0.15 | +0.25 | +0.50 | +0.75 |

---

## DQN vs DDQN

| Aspect | DQN | DDQN |
|:-------|:----|:-----|
| **Q-Target** | max Q(s', a; θ⁻) | Q(s', argmax Q(s', a; θ); θ⁻) |
| **Overestimation** | Prone to overestimation bias | Decouples selection and evaluation |
| **Stability** | Can oscillate during training | More stable convergence |

Both use the same CNN backbone and are trained with **Huber Loss** (smooth L1).

---

## Reward Engineering

```python
# Primary: Road alignment and centering
reward  = 10.0 × cos(yaw_vehicle − yaw_road)
reward += 20.0 / (1.0 + road_distance)

# Penalties
if road_distance > 2.0:
    reward -= 100.0 × (road_distance − 2.0)       # Off-road penalty

reward -= 10.0 × (1 − obstacle_dist / 10.0)       # Proximity penalty (< 10m)
reward -= 500.0 × pedestrian_collision              # Pedestrian penalty
reward -= 20.0 × running_red_light                  # Traffic violation

# Bonuses
reward += 10.0 × route_progress                    # Route completion
reward += 500.0 × goal_reached                      # Destination arrival
```

---

## Training Configuration

| Parameter | Value |
|:----------|:------|
| State Dimension | 128 × 128 grayscale |
| Action Space | 13 discrete steering actions |
| Replay Buffer | 10,000 experiences |
| Batch Size | 32 |
| Discount Factor (γ) | 0.9 |
| Learning Rate | 0.01 (Adam) |
| Epsilon | 1.0 → 0.05 (linear decay) |
| Target Network Update | Every 10,000 iterations |
| Target Speed | 30 km/h (PID controlled) |
| Loss Function | Smooth L1 (Huber Loss) |
| Simulation FPS | 30 (synchronous mode) |
| Map | Town02_Opt |

---

## Quick Start

### Prerequisites

- [CARLA Simulator 0.9.16](https://github.com/carla-simulator/carla/releases/tag/0.9.16)
- Python 3.12
- CUDA 11.8+ (optional, for GPU training)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/DriveRL-CARLA-Autonomous-Driving.git
cd DriveRL-CARLA-Autonomous-Driving

# Create virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate          # Windows

# Install dependencies
pip install -r requirements.txt

# Install CARLA Python API
pip install "<CARLA_ROOT>/PythonAPI/carla/dist/carla-0.9.16-cp312-cp312-win_amd64.whl"

# Initialize workspace
cd self_driving_agent
python initial_setup.py
```

### Usage

> **Start the CARLA Simulator server before running any script.**

```bash
cd self_driving_agent

# Evaluate pre-trained agent
python main.py --start 0 --goal 83 --loop

# Train from scratch
python train.py --start 0 --goal 83 --loop

# PID baseline drive (no ML)
python drive.py --start 0 --goal 83

# Force cleanup (if simulator gets stuck)
python force_cleanup.py
```

### Command-Line Arguments

| Flag | Type | Default | Description |
|:-----|:-----|:--------|:------------|
| `--start` | int | None | Spawn point index for start position |
| `--goal` | int | None | Spawn point index for destination |
| `--loop` | flag | False | Random new goal after reaching current one |
| `--once` | flag | False | Stop after first episode |

### Camera Controls

| Key | View |
|:---:|:-----|
| `1` | Front Camera (AI input) |
| `2` | Third-Person |
| `3` | Top-Down |
| `4` | Side View |
| `5` | Semantic Segmentation |
| `6` | Depth View |
| `7` | LiDAR Scan |
| `8` | Radar View |
| `9` | GPS / IMU |
| `ESC` | Quit |

---

## Project Structure

```
DriveRL-CARLA-Autonomous-Driving/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
└── self_driving_agent/
    ├── DQN_Control/
    │   ├── model.py              # CNN Q-Network (ConvNet) + DQN agent
    │   ├── replay_buffer.py      # Experience replay buffer
    │   └── process_img.py        # Image preprocessing test
    ├── weights/                   # Saved model checkpoints
    ├── config.py                  # Hyperparameters & action space
    ├── controllers.py             # PID longitudinal controller
    ├── drive.py                   # PID baseline navigation
    ├── environment.py             # CARLA simulation environment (SimEnv)
    ├── force_cleanup.py           # Orphaned actor cleanup
    ├── initial_setup.py           # Workspace initialization
    ├── main.py                    # Evaluation entry point
    ├── synch_mode.py              # CARLA synchronous frame manager
    ├── train.py                   # Training entry point
    └── utils.py                   # Image processing, HUD, helpers
```

---

## Technologies

| Technology | Purpose |
|:-----------|:--------|
| CARLA 0.9.16 | High-fidelity driving simulator |
| Python 3.12 | Core language |
| PyTorch 2.2+ | Deep learning framework |
| OpenCV 4.9+ | Image processing |
| NumPy 1.26+ | Numerical computing |
| Pygame 2.5+ | Real-time visualization |

---

## Future Work

- **PPO Implementation** — Continuous action spaces
- **Multi-Sensor Fusion** — Combine camera, LiDAR, radar in policy network
- **Traffic Signal Handling** — RL-based traffic light recognition
- **Dynamic Traffic** — Training with NPC vehicles
- **Pedestrian Awareness** — Dedicated avoidance policy
- **Real-World Transfer** — Sim-to-real domain adaptation

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgments

- [CARLA Simulator](https://carla.org/) — Open-source driving simulator
- [PyTorch](https://pytorch.org/) — Deep learning framework
- Mnih et al., *"Human-level control through deep reinforcement learning"*, Nature 2015
- Van Hasselt et al., *"Deep Reinforcement Learning with Double Q-learning"*, AAAI 2016

---

<div align="center">

`carla` · `autonomous-driving` · `reinforcement-learning` · `deep-learning` · `computer-vision` · `pytorch` · `python` · `dqn` · `ddqn` · `self-driving-car`

</div>
