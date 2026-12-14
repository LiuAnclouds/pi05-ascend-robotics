<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="Pi0.5 Ascend Robotics" src="assets/logo-light.svg" width="360">
</picture>

<p><strong>Real-time Pi0.5 Vision-Language-Action quantization, Ascend 310P1 NPU inference, and ROS2 Humble control for 6-DoF Piper manipulators.</strong></p>

<p>
  <img src="https://img.shields.io/badge/Hardware-Ascend_310P1-1D4ED8?style=flat-square" alt="Ascend 310P1"/>
  <img src="https://img.shields.io/badge/CANN-8.5.0-0284C7?style=flat-square" alt="CANN 8.5.0"/>
  <img src="https://img.shields.io/badge/ROS2-Humble-0D9488?style=flat-square" alt="ROS2 Humble"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-334155?style=flat-square" alt="License"/>
</p>

<p>
  <strong>English</strong> | <a href="./README_CN.md">简体中文</a>
</p>

</div>

---

## Highlights

- **Sub-190 ms End-to-End Inference**: Split-graph `ACT-W16A16` execution (`W8A8` vision-language prefix + FP16 device-resident Euler action loop) reaches **189.97 ms** on Orange Pi AI Pro (Ascend 310P1), cutting action denoising latency by **8.48%** and full inference by **3.79%** versus `FULL-W8A8`.
- **High-Fidelity Hybrid Quantization**: Preserves `99.7938%` action cosine similarity and `1.214 mm` gripper MAE (`2.051 mm` P95) against FP16 across 144 real robot observations (`63.44%` total parameters and `84.22%` Linear weights in INT8).
- **Decoupled Core & ROS2 Runtime**: Pure Python runtime (`pi05_ascend`) cleanly separated from ROS2 Humble transport nodes (`pi05_inference`, `pi05_interfaces`), with zero shell wrapper black boxes.
- **Safety-First Hardware Bridge**: `robot.enabled: false` by default, zero auto-recovery of emergency/teach states without explicit operator service confirmation, and smooth minimum-jerk serial trajectory fitting (`60 Hz`).

---

## Benchmarks

<div align="center">
  <img src="assets/benchmark.png" alt="Orange Pi AI Pro Ascend 310P1 Latency Breakdown and Quantization Fidelity" width="95%"/>
</div>

Measured on Orange Pi AI Pro (Ascend 310P1, `224x224` dual camera views, `64` specialization text slots, `50`-point action horizon, `10` denoising steps; 3 warmup rounds + 30 timed runs; `1.214 mm` gripper MAE / `2.051 mm` P95 vs FP16 across 144 real observations):

| Platform | Precision Policy | Prefix (ms) | Action (ms) | Full Inference (ms) | Comparison |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Orange Pi AI Pro (Ascend 310P1)** | **`ACT-W16A16`** | **106.112** | **80.545** | **189.967** | **Recommended (`-8.48%` action vs `FULL-W8A8`)** |
| Orange Pi AI Pro (Ascend 310P1) | `FULL-W8A8` | 106.116 | 88.010 | 197.444 | `+3.94%` full latency vs `ACT-W16A16` |

---

## Architecture

<div align="center">
  <img src="assets/architecture.png" alt="Pi0.5 Ascend Robotics System Architecture" width="95%"/>
</div>

---

## Quick Start (Orange Pi Ascend 310P1)

### 1. Activate Environment & Install Checkout Package

Prerequisites: pre-configured `pi05_humble` Conda environment (`Python 3.11`, `rclpy`, `numpy`, `opencv-python-headless`, `pillow`, `sentencepiece`, `PyYAML`) and Huawei `CANN 8.5.0` toolkit installed on the Orange Pi host.

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
conda activate pi05_humble
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

# Editable install keeps configuration and model resolution anchored to this checkout
python -m pip install --no-deps --no-build-isolation -e .
```

### 2. Validate Configuration & Run Inference-Only NPU Smoke Test

> [!NOTE]
> `robot.enabled` stays `false` in [`config/config.yaml`](config/config.yaml). `--check` validates configuration and asset presence, while `--smoke-test` executes an **inference-only** dual-OM pass on dummy inputs (`(240, 320, 3)` zero frames) and never opens cameras, ROS2 topics, SocketCAN, or Piper hardware.

```bash
python -m pi05_ascend --config config/config.yaml --check
python -m pi05_ascend --config config/config.yaml --smoke-test
```

Verified Ascend 310P1 output (paths reflect the local checkout):

```text
00:02:00 | INFO     | cli            | Config verified | path=/root/moonxkj/pi05-ascend-robotics/config/config.yaml mode=serial robot.enabled=false log_level=INFO
00:02:00 | INFO     | cli            | Asset ready | part1_om   /root/moonxkj/pi05-ascend-robotics/config/models/om/part1.om (3.14 GiB)
00:02:00 | INFO     | cli            | Asset ready | part2_om   /root/moonxkj/pi05-ascend-robotics/config/models/om/part2.om (601.8 MiB)
00:02:00 | INFO     | cli            | Asset ready | tokenizer  /root/moonxkj/pi05-ascend-robotics/config/models/tokenizer.model (4.1 MiB)
00:02:00 | INFO     | cli            | Asset ready | stats      /root/moonxkj/pi05-ascend-robotics/config/norm_stats.json (1.8 KiB)
00:02:01 | INFO     | cli            | Runtime modules | present=[numpy, yaml, PIL, cv2, sentencepiece, acl, rclpy] optional_absent=[]
00:02:01 | INFO     | cli            | Config valid; NPU inference ready | next: ros2 launch pi05_inference inference.launch.py config:=/root/moonxkj/pi05-ascend-robotics/config/config.yaml
00:02:02 | INFO     | cli            | Starting NPU smoke test | mode=serial device_euler=True robot.enabled=false (CAN closed)
00:02:31 | INFO     | cli            | OM pair loaded | euler=FP16 on NPU prefix_inputs=6
00:02:32 | INFO     | cli            | NPU smoke test passed | prefix=104.84ms total=184.93ms shape=(50, 7) finite=True
```

### 3. Build & Launch ROS2 Inference Nodes

```bash
colcon build --base-paths ros2
source install/setup.bash

# Prediction-only launch (robot.enabled: false; expects /joint_states from an external publisher)
ros2 launch pi05_inference inference.launch.py config:=config/config.yaml
```

Send task instructions from a second terminal:

```bash
source install/setup.bash
ros2 run pi05_inference prompt_node --ros-args -p config_file:=config/config.yaml
```

For physical Piper arm operation, bring up host SocketCAN at `1 Mbps` natively first, then set `robot.enabled: true` in `config/config.yaml`:

```bash
sudo python3 -m pi05_ascend.motion.can_interface can0
# Or using standard iproute2 directly:
# sudo ip link set dev can0 type can bitrate 1000000 && sudo ip link set dev can0 up
```

---

## Configuration

Essential runtime parameters live in [`config/config.yaml`](config/config.yaml); internal ROS2 topic endpoints, joint ordering, and service paths have built-in defaults in [`src/pi05_ascend/config.py`](src/pi05_ascend/config.py) and can still be overridden in YAML when needed.

| Section | Key | Default | Description |
| :--- | :--- | :--- | :--- |
| `logging` | `level` | `INFO` | Terminal severity (`DEBUG` enables full 7-axis joint tables) |
| `model` | `part1_om`, `part2_om` | `config/models/om/*.om` | Split Ascend OM graph paths |
| `camera` | `front_device`, `wrist_device` | `/dev/video0`, `/dev/video2` | V4L2 camera device paths (`320x240 @ 30 Hz`) |
| `robot` | `enabled` | `false` | Safety lock; must be `true` only with arm supervision |
| `robot` | `can_interface`, `motion_speed` | `can0`, `80` | SocketCAN device and Piper speed percentage (`1-100`) |
| `execution` | `mode` | `serial` | Schedule mode: `serial` (`60 Hz`) or `rtc` (`100 Hz`) |

CLI flags (`pi05-ascend` / `python -m pi05_ascend`):

| Flag | Description |
| :--- | :--- |
| `--config PATH` | Path to YAML configuration (default: `config/config.yaml`) |
| `--check` | Validate YAML schema, model assets, and Python/ROS modules |
| `--smoke-test` | Load dual OM graphs on Ascend NPU and run one dummy inference |
| `--debug` | Override log verbosity to `DEBUG` |
| `--no-color` | Disable ANSI colors (`NO_COLOR` env var also supported) |
| `--version` | Print installed package version |

---

## Model Export & Quantization Pipeline

Use a separate PyTorch export environment (`requirements-export.txt`, Python 3.10) to regenerate ONNX graphs and compile CANN OM binaries with the custom Ascend C/C++ operators in `src/pi05_ascend/quantization/om/kernels/`:

```bash
python -m pip install -r requirements-export.txt
python -m pi05_ascend.download_models --repo <owner/model-bundle> --weights
pi05-export-onnx --part 1 --precision w8a8 --input data/part1.pt --output outputs/part1.onnx
pi05-export-onnx --part 2 --precision w8a8 --action-precision fp16 --serial-euler-state --input data/part2.pt --output outputs/part2.onnx
pi05-export-om --part 1 --input outputs/part1.onnx --output config/models/om/part1.om
pi05-export-om --part 2 --input outputs/part2_serial_euler.onnx --output config/models/om/part2.om
```

---

## Project Layout

```text
pi05-ascend-robotics/
├── assets/                   # Project logo, benchmark plots, and system architecture diagram
├── config/
│   ├── config.yaml           # Grouped user configuration (robot.enabled: false)
│   ├── norm_stats.json       # Action/state quantile normalization bounds
│   └── models/               # Runtime OM graphs & SentencePiece tokenizer (gitignored)
├── src/pi05_ascend/          # Pure Python runtime & quantization core
│   ├── cli.py                # Unified CLI (--check / --smoke-test / --debug)
│   ├── config.py             # Typed YAML validator & built-in defaults
│   ├── constants.py          # Dynamic workspace root & contract constants
│   ├── logger.py             # ANSI-colored leveled stderr logger
│   ├── backends/             # ACL executor & paired OM policy
│   ├── motion/               # Minimum-jerk trajectory fit, Piper controller, CAN setup
│   ├── observation/          # Camera streams & SentencePiece preprocessing
│   ├── rtc/                  # On-device Euler & VJP guidance helpers
│   ├── streaming/            # Action timeline & shared-memory worker
│   ├── telemetry/            # Single-line log formatters & JSONL journal
│   └── quantization/         # PyTorch/ONNX/CANN OM export & custom kernels
├── ros2/
│   ├── pi05_interfaces/      # Typed RTC ROS2 message definitions
│   └── pi05_inference/       # Thin ROS2 nodes & launch entry point
├── tests/                    # Offline unit tests (config, logger, trajectory, safety)
├── third_party/              # Retained OpenPI & acllite dependencies
├── README.md                 # English documentation (default)
├── README_CN.md              # Simplified Chinese documentation
├── CHANGELOG.md
└── pyproject.toml
```

---

## License & Third-Party Notices

Licensed under the [Apache License 2.0](LICENSE). Upstream dependencies and attributions are documented in [THIRD_PARTY.md](THIRD_PARTY.md).
