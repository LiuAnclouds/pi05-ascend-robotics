from __future__ import annotations

import os
import sys
from pathlib import Path

PIPER_STATE_DIM = 7

# 固定模型与控制契约参数，改动后需重新导出对应 OM 模型
ACTION_HORIZON = 50
ACTION_DIM = 32
IMAGE_SIZE = 224
TOKEN_SLOTS = 200
TEXT_SPECIALIZATION_SLOTS = 64
DEFAULT_DENOISING_STEPS = 10
DEFAULT_SEED = 0

# 运行时流控与安全保护常量，不作为终端冗余参数暴露
COTANGENT_SCALE = 4096.0
MAX_FRAME_AGE_SECONDS = 0.5
MAX_FRAME_SKEW_SECONDS = 0.1
ROBOT_STATUS_INTERVAL_SECONDS = 0.05
PIPER_FEEDBACK_TIMEOUT_SECONDS = 1.0
CAMERA_WIDTH = 320
CAMERA_HEIGHT = 240
CAMERA_FPS = 30.0
CAMERA_FRAME_TIMEOUT_SECONDS = 2.0
POLL_INTERVAL_SECONDS = 0.005
INPUT_SHARED_MEMORY_BYTES = 8 * 1024 * 1024
IMAGE_RESIZE_WORKERS = 2
LATENCY_WINDOW_SIZE = 256
LATENCY_REPORT_INTERVAL_SECONDS = 5.0
STATUS_REPORT_INTERVAL_SECONDS = 5.0

# 量化导出内部常量
DEFAULT_ACTION_DIM = ACTION_DIM
DEFAULT_ACTION_HORIZON = ACTION_HORIZON
DEFAULT_ONNX_OPSET = 17
DEFAULT_PART2_ONNX_OPSET = 14
DEFAULT_SOC = "Ascend310P1"
DEFAULT_WEIGHT_BITS = 8
DEFAULT_CHANNEL_CHUNK = 4096
DEFAULT_RTC_MAX_GUIDANCE = 5.0
PART1_INPUT_NAMES = (
    "image0",
    "image1",
    "image2",
    "mask0",
    "mask1",
    "mask2",
    "tokens",
    "token_mask",
)
PART2_INPUT_NAMES = ("past_kv_tensor", "prefix_pad_masks", "noise", "timestep")

# 内置 ROS2 节点连接默认值，避免用户每次手写样板配置
DEFAULT_JOINT_NAMES = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6")
DEFAULT_GRIPPER_NAME = "gripper"
DEFAULT_PREPARE_SERVICE = "/pi05_robot/prepare"
DEFAULT_STOP_SERVICE = "/pi05_robot/stop"
DEFAULT_TOPICS = {
    "prompt": "/pi05/prompt",
    "front_image": "/pi05/video/front",
    "wrist_image": "/pi05/video/wrist",
    "state": "/joint_states",
    "action": "/pi05/action_chunk",
    "latency": "/pi05/input_latency",
    "robot_status": "/pi05/robot_status",
    "rtc_request": "/pi05/rtc_request",
    "rtc_action": "/pi05/rtc_action",
    "model_status": "/pi05/model_status",
}


def find_project_root(start: Path | None = None) -> Path:
    """Resolve the repository root dynamically without hardcoded machine paths."""
    override = os.environ.get("PI05_PROJECT_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()

    search_roots = []
    if start is not None:
        search_roots.append(Path(start).resolve())
    search_roots.append(Path(__file__).resolve().parent)
    search_roots.append(Path.cwd().resolve())

    for root in search_roots:
        for candidate in (root, *root.parents):
            if (candidate / "pyproject.toml").is_file() and (candidate / "config").is_dir():
                return candidate

    package_parent = Path(__file__).resolve().parents[2]
    if (package_parent / "src" / "pi05_ascend").is_dir():
        return package_parent
    return Path.cwd().resolve()


PROJECT_ROOT = find_project_root()
DATA_ROOT = PROJECT_ROOT / "data"
CONFIG_ROOT = PROJECT_ROOT / "config"
MODELS_ROOT = CONFIG_ROOT / "models"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
DEFAULT_CONFIG = CONFIG_ROOT / "config.yaml"
DEFAULT_WEIGHTS = MODELS_ROOT / "weights"
DEFAULT_TOKENIZER = MODELS_ROOT / "tokenizer.model"
DEFAULT_STATS = CONFIG_ROOT / "norm_stats.json"
DEFAULT_PART1_INPUT = DATA_ROOT / "part1.pt"
DEFAULT_PART2_INPUT = DATA_ROOT / "part2.pt"
OPENPI_SOURCE = PROJECT_ROOT / "third_party" / "openpi" / "src"


def add_official_source() -> None:
    """Register bundled OpenPI PyTorch source path for export utilities."""
    source = str(OPENPI_SOURCE)
    if source not in sys.path:
        sys.path.insert(0, source)
