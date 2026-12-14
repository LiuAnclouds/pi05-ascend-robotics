<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="Pi0.5 Ascend Robotics" src="assets/logo-light.svg" width="360">
</picture>

<p><strong>面向 6 自由度 Piper 机械臂的 Pi0.5 视觉-语言-动作（VLA）模型量化、昇腾 Ascend 310P1 NPU 推理与 ROS2 Humble 控制系统。</strong></p>

<p>
  <img src="https://img.shields.io/badge/Hardware-Ascend_310P1-1D4ED8?style=flat-square" alt="Ascend 310P1"/>
  <img src="https://img.shields.io/badge/CANN-8.5.0-0284C7?style=flat-square" alt="CANN 8.5.0"/>
  <img src="https://img.shields.io/badge/ROS2-Humble-0D9488?style=flat-square" alt="ROS2 Humble"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-334155?style=flat-square" alt="License"/>
</p>

<p>
  <a href="./README.md">English</a> | <strong>简体中文</strong>
</p>

</div>

---

## 核心亮点

- **190 ms 以内端到端推理**：采用拆分计算图的 `ACT-W16A16` 策略（视觉-语言 Prefix 使用 `W8A8`，NPU 片上连续 Euler 动作去噪循环保留 FP16），在 Orange Pi AI Pro（Ascend 310P1）实测总耗时 **189.97 ms**；相较 `FULL-W8A8`，动作去噪延迟降低 **8.48%**，端到端总延迟降低 **3.79%**。
- **高保真混合精度量化**：在 144 组真机观测样本上，相对 FP16 基线保持 `99.7938%` 动作余弦相似度与 `1.214 mm` 夹爪平均绝对误差（MAE，P95 为 `2.051 mm`），同时将 `63.44%` 总参数与 `84.22%` 线性层权重压缩至 INT8。
- **核心引擎与 ROS2 运行时解耦**：纯 Python 核心包（`pi05_ascend`）与 ROS2 Humble 通信节点（`pi05_inference`、`pi05_interfaces`）职责分离，直接通过 Python 模块或原生命令启动，不含黑盒 Shell 包装脚本。
- **安全优先的硬件控制桥接**：默认配置 `robot.enabled: false`，急停与示教状态须由人工通过 ROS2 服务显式解除而不自动恢复，并在串口执行模式下采用 `60 Hz` 最小加加速度（minimum-jerk）轨迹平滑。

---

## 性能基准

<div align="center">
  <img src="assets/benchmark.png" alt="Orange Pi AI Pro Ascend 310P1 延迟拆解与量化保真率" width="95%"/>
</div>

实测平台为 Orange Pi AI Pro（Ascend 310P1，`224x224` 双视角图像、`64` 文本槽位、`50` 步动作预测视野、`10` 步去噪迭代；3 次预热 + 30 次计时；基于 144 组真机观测相对 FP16 测得夹爪 `1.214 mm` MAE / `2.051 mm` P95）：

| 运行平台 | 精度策略 | Prefix (ms) | Action (ms) | 端到端耗时 (ms) | 对比结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Orange Pi AI Pro (Ascend 310P1)** | **`ACT-W16A16`** | **106.112** | **80.545** | **189.967** | **默认推荐（Action 耗时较 `FULL-W8A8` 降低 `8.48%`）** |
| Orange Pi AI Pro (Ascend 310P1) | `FULL-W8A8` | 106.116 | 88.010 | 197.444 | 端到端耗时较 `ACT-W16A16` 高 `+3.94%` |

---

## 系统架构

<div align="center">
  <img src="assets/architecture.png" alt="Pi0.5 Ascend Robotics 系统架构图" width="95%"/>
</div>

---

## 快速开始（Orange Pi Ascend 310P1）

### 1. 激活环境并安装当前仓库包

运行前提：Orange Pi 主机已预配置 `pi05_humble` Conda 环境（包含 `Python 3.11`、`rclpy`、`numpy`、`opencv-python-headless`、`pillow`、`sentencepiece`、`PyYAML`）并安装华为 `CANN 8.5.0` 工具链。

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
conda activate pi05_humble
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

# 采用可编辑安装，使配置文件与模型路径随当前仓库目录自动解析
python -m pip install --no-deps --no-build-isolation -e .
```

### 2. 校验配置并运行纯推理 NPU 冒烟测试

> [!NOTE]
> [`config/config.yaml`](config/config.yaml) 默认将 `robot.enabled` 设为 `false`。`--check` 仅检查配置与模型资产完整性，`--smoke-test` 使用 `(240, 320, 3)` 全零空帧执行双 OM 图纯推理校验，不会打开摄像头、ROS2 话题、SocketCAN 或机械臂硬件。

```bash
python -m pi05_ascend --config config/config.yaml --check
python -m pi05_ascend --config config/config.yaml --smoke-test
```

Ascend 310P1 实测输出示例（路径随本地仓库所在位置变化）：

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

### 3. 编译并启动 ROS2 推理节点

```bash
colcon build --base-paths ros2
source install/setup.bash

# 纯推理预测启动（robot.enabled: false；需由外部节点发布 /joint_states）
ros2 launch pi05_inference inference.launch.py config:=config/config.yaml
```

在第二个终端发布任务语言指令：

```bash
source install/setup.bash
ros2 run pi05_inference prompt_node --ros-args -p config_file:=config/config.yaml
```

如需控制 Piper 实体机械臂，请先使用主机原生命令将 SocketCAN 接口设置为 `1 Mbps` 并拉起，再将 `config/config.yaml` 中的 `robot.enabled` 修改为 `true`：

```bash
sudo python3 -m pi05_ascend.motion.can_interface can0
# 或直接使用系统标准 iproute2 命令：
# sudo ip link set dev can0 type can bitrate 1000000 && sudo ip link set dev can0 up
```

---

## 配置说明

核心运行参数统一保存在 [`config/config.yaml`](config/config.yaml)；内部 ROS2 话题名称、关节排序与服务路径已在 [`src/pi05_ascend/config.py`](src/pi05_ascend/config.py) 中内置默认值，需要定制时同样可在 YAML 中覆盖。

| 分组 | 参数键 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `logging` | `level` | `INFO` | 终端日志级别（设为 `DEBUG` 可查看完整 7 轴关节数值表） |
| `model` | `part1_om`, `part2_om` | `config/models/om/*.om` | 拆分后的双 Ascend OM 模型路径 |
| `camera` | `front_device`, `wrist_device` | `/dev/video0`, `/dev/video2` | V4L2 摄像头设备路径（`320x240 @ 30 Hz`） |
| `robot` | `enabled` | `false` | 硬件使能安全锁；仅在人工看护实体机械臂时设为 `true` |
| `robot` | `can_interface`, `motion_speed` | `can0`, `80` | SocketCAN 接口名称与机械臂运动速度百分比（`1-100`） |
| `execution` | `mode` | `serial` | 调度模式：`serial`（`60 Hz`）或 `rtc`（`100 Hz`） |

命令行开关（`pi05-ascend` / `python -m pi05_ascend`）：

| 开关 | 说明 |
| :--- | :--- |
| `--config PATH` | 指定 YAML 配置文件路径（默认：`config/config.yaml`） |
| `--check` | 校验 YAML 格式、模型资产及 Python / ROS2 依赖模块 |
| `--smoke-test` | 在 Ascend NPU 上加载双 OM 图并执行一次空输入推理校验 |
| `--debug` | 临时将终端日志级别覆写为 `DEBUG` |
| `--no-color` | 关闭终端 ANSI 颜色输出（同样支持 `NO_COLOR` 环境变量） |
| `--version` | 打印当前安装版本号 |

---

## 模型导出与量化流水线

如需重新导出 ONNX 计算图并编译包含 `src/pi05_ascend/quantization/om/kernels/` 自定义算子的 CANN OM 离线模型，请在独立的 PyTorch 导出环境（`requirements-export.txt`，`Python 3.10`）中执行：

```bash
python -m pip install -r requirements-export.txt
python -m pi05_ascend.download_models --repo <owner/model-bundle> --weights
pi05-export-onnx --part 1 --precision w8a8 --input data/part1.pt --output outputs/part1.onnx
pi05-export-onnx --part 2 --precision w8a8 --action-precision fp16 --serial-euler-state --input data/part2.pt --output outputs/part2.onnx
pi05-export-om --part 1 --input outputs/part1.onnx --output config/models/om/part1.om
pi05-export-om --part 2 --input outputs/part2_serial_euler.onnx --output config/models/om/part2.om
```

---

## 目录结构

```text
pi05-ascend-robotics/
├── assets/                   # 项目 Logo、性能基准图与系统架构图
├── config/
│   ├── config.yaml           # 分组运行配置（默认 robot.enabled: false）
│   ├── norm_stats.json       # 动作与状态分位数归一化参数
│   └── models/               # 运行时 OM 计算图与 SentencePiece 分词器（已忽略提交）
├── src/pi05_ascend/          # 纯 Python 核心运行时与量化导出工具链
│   ├── cli.py                # 统一命令行入口（--check / --smoke-test / --debug）
│   ├── config.py             # 类型化 YAML 解析器与内置默认配置
│   ├── constants.py          # 动态工作区根路径与契约常量
│   ├── logger.py             # 英文分级彩色标准错误流日志器
│   ├── backends/             # AscendCL 执行器与双 OM 策略封装
│   ├── motion/               # 最小加加速度插值、Piper 控制器与 CAN 配置
│   ├── observation/          # 双视角相机流与 SentencePiece 预处理
│   ├── rtc/                  # NPU 片上 Euler 与 VJP 实时引导辅助
│   ├── streaming/            # 动作时间线与共享内存工作线程
│   ├── telemetry/            # 单行运行日志格式化与 JSONL 记录器
│   └── quantization/         # PyTorch / ONNX / CANN OM 导出与自定义算子
├── ros2/
│   ├── pi05_interfaces/      # RTC 与推理过程类型化 ROS2 消息定义
│   └── pi05_inference/       # 轻量 ROS2 封装节点与 Launch 启动入口
├── tests/                    # 离线单元测试（配置、日志、轨迹与安全锁）
├── third_party/              # 保留的 OpenPI 与 acllite 上游依赖代码
├── README.md                 # 英文主文档（默认）
├── README_CN.md              # 简体中文完整镜像文档
├── CHANGELOG.md
└── pyproject.toml
```

---

## 开源协议与第三方声明

本项目基于 [Apache License 2.0](LICENSE) 协议开源，上游代码与第三方依赖说明请参见 [THIRD_PARTY.md](THIRD_PARTY.md)。
