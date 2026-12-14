from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from pi05_ascend.constants import (
    ACTION_HORIZON,
    DEFAULT_CONFIG,
    DEFAULT_GRIPPER_NAME,
    DEFAULT_JOINT_NAMES,
    DEFAULT_PREPARE_SERVICE,
    DEFAULT_SEED,
    DEFAULT_STOP_SERVICE,
    DEFAULT_TOPICS,
    find_project_root,
)
from pi05_ascend.logger import normalize_level


@dataclass(frozen=True)
class LoggingConfig:
    """Terminal logging verbosity setting."""

    level: str = "INFO"


@dataclass(frozen=True)
class CameraConfig:
    """Camera devices and requested capture geometry."""

    front_device: str
    wrist_device: str
    width: int = 320
    height: int = 240
    fps: float = 30.0


@dataclass(frozen=True)
class ModelConfig:
    """Model artifacts, tokenizer, and action normalization statistics."""

    part1_om: Path
    part2_om: Path
    tokenizer: Path
    stats: Path


@dataclass(frozen=True)
class InferenceConfig:
    """Initial noise seed and joint ordering shared across execution modes."""

    seed: int = DEFAULT_SEED
    joint_names: tuple[str, ...] = DEFAULT_JOINT_NAMES
    gripper_name: str = DEFAULT_GRIPPER_NAME


@dataclass(frozen=True)
class SerialTrajectoryFitConfig:
    """Serial trajectory smoothing and per-step joint displacement ceiling."""

    jerk_penalty_weight: float
    max_joint_step_deg: float
    terminal_preserve_points: int = 10
    jitter_range_deg: tuple[float, ...] = (0.1,) * 6
    jitter_net_ratio: float = 0.25


@dataclass(frozen=True)
class SerialConfig:
    """Serial command rate and trajectory smoothing options."""

    command_hz: float
    trajectory_fit: SerialTrajectoryFitConfig


@dataclass(frozen=True)
class RTCReplanningConfig:
    """Replanning trigger cadence and initial latency estimate for RTC."""

    request_after_points: int
    initial_latency_seconds: float


@dataclass(frozen=True)
class RTCGuidanceConfig:
    """RTC guidance model asset folder and scale ceiling."""

    model_directory: Path
    max_guidance: float


@dataclass(frozen=True)
class RTCConfig:
    """RTC command clock, replanning window, and guidance configuration."""

    command_hz: float
    replanning: RTCReplanningConfig
    guidance: RTCGuidanceConfig


@dataclass(frozen=True)
class TopicConfig:
    """ROS2 topic endpoints connecting camera, inference, and robot nodes."""

    prompt: str = DEFAULT_TOPICS["prompt"]
    front_image: str = DEFAULT_TOPICS["front_image"]
    wrist_image: str = DEFAULT_TOPICS["wrist_image"]
    state: str = DEFAULT_TOPICS["state"]
    action: str = DEFAULT_TOPICS["action"]
    latency: str = DEFAULT_TOPICS["latency"]
    robot_status: str = DEFAULT_TOPICS["robot_status"]
    rtc_request: str = DEFAULT_TOPICS["rtc_request"]
    rtc_action: str = DEFAULT_TOPICS["rtc_action"]
    model_status: str = DEFAULT_TOPICS["model_status"]


@dataclass(frozen=True)
class RobotConfig:
    """Opt-in Piper hardware bridge settings (default disabled for safety)."""

    enabled: bool
    can_interface: str = "can0"
    motion_speed: int = 80
    state_publish_hz: float = 50.0
    prepare_service: str = DEFAULT_PREPARE_SERVICE
    stop_service: str = DEFAULT_STOP_SERVICE


@dataclass(frozen=True)
class ExecutionConfig:
    """Selected control schedule mode."""

    mode: str = "rtc"


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated YAML runtime configuration decoupled from ROS2."""

    path: Path
    _values: dict[str, Any] = field(repr=False)

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG) -> RuntimeConfig:
        """Load YAML configuration mapping from disk without opening hardware."""
        config_path = Path(path).expanduser().resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"Runtime config file not found: {config_path}")
        with config_path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict):
            raise ValueError(f"Runtime config must be a YAML mapping: {config_path}")
        return cls(config_path, raw)

    def _base_root(self) -> Path:
        """Infer workspace root from PI05_PROJECT_ROOT, <root>/config/*.yaml, or package checkout."""
        override = os.environ.get("PI05_PROJECT_ROOT", "").strip()
        if override:
            return Path(override).expanduser().resolve()
        if self.path.parent.name == "config":
            return self.path.parent.parent
        return find_project_root(self.path.parent)

    @property
    def project_root(self) -> Path:
        """Return resolved workspace root associated with this configuration file."""
        return self._base_root()

    def resolve_path(self, value: str | Path) -> Path:
        """Resolve an asset path either as absolute or relative to the workspace root."""
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("Model asset paths must be nonempty strings")
        candidate = Path(str(value).strip()).expanduser()
        return (candidate if candidate.is_absolute() else self._base_root() / candidate).resolve()

    def _section(self, name: str, settings_type: type, *, optional: bool = False) -> Any:
        raw_section = self._values.get(name)
        if raw_section is None:
            if not optional:
                raise ValueError(f"Missing required '{name}' section in {self.path}")
            raw_section = {}
        if not isinstance(raw_section, dict):
            raise ValueError(f"Invalid '{name}' settings in {self.path}: expected a mapping")
        try:
            return settings_type(**raw_section)
        except TypeError as error:
            raise ValueError(f"Invalid '{name}' settings in {self.path}: {error}") from error

    @cached_property
    def logging(self) -> LoggingConfig:
        """Validate optional terminal logging settings."""
        cfg = self._section("logging", LoggingConfig, optional=True)
        if not isinstance(cfg.level, str):
            raise ValueError("logging.level must be a string")
        normalize_level(cfg.level)
        return LoggingConfig(level=cfg.level.strip().upper())

    @cached_property
    def camera(self) -> CameraConfig:
        """Return validated dual-camera configuration."""
        camera = self._section("camera", CameraConfig)
        for name, value in (("camera.width", camera.width), ("camera.height", camera.height)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(camera.fps) not in (int, float) or not math.isfinite(camera.fps) or camera.fps <= 0:
            raise ValueError("camera.fps must be finite and positive")
        if not all(
            isinstance(value, str) and value.strip() for value in (camera.front_device, camera.wrist_device)
        ):
            raise ValueError("Camera device names must be nonempty strings")
        return CameraConfig(
            camera.front_device.strip(),
            camera.wrist_device.strip(),
            camera.width,
            camera.height,
            float(camera.fps),
        )

    @cached_property
    def model(self) -> ModelConfig:
        """Resolve OM model, tokenizer, and stats paths without loading weights."""
        model = self._section("model", ModelConfig)
        return ModelConfig(
            self.resolve_path(model.part1_om),
            self.resolve_path(model.part2_om),
            self.resolve_path(model.tokenizer),
            self.resolve_path(model.stats),
        )

    @cached_property
    def inference(self) -> InferenceConfig:
        """Return seed and joint naming settings, falling back to Piper defaults."""
        inference = self._section("inference", InferenceConfig, optional=True)
        if type(inference.seed) is not int:
            raise ValueError("inference.seed must be an integer")
        names = list(inference.joint_names) if isinstance(inference.joint_names, tuple) else inference.joint_names
        if not isinstance(names, list) or len(names) != 6:
            raise ValueError("inference.joint_names must contain six names")
        if not all(isinstance(value, str) and value.strip() for value in (inference.gripper_name, *names)):
            raise ValueError("Joint and gripper names must be nonempty strings")
        joint_names = tuple(name.strip() for name in names)
        gripper_name = inference.gripper_name.strip()
        if len(set((*joint_names, gripper_name))) != 7:
            raise ValueError("Joint and gripper names must be distinct")
        return InferenceConfig(inference.seed, joint_names, gripper_name)

    @cached_property
    def serial(self) -> SerialConfig:
        """Return validated serial execution rate and trajectory smoothing bounds."""
        execution = self._values.get("execution", {})
        values = execution.get("serial") if isinstance(execution, dict) else None
        if not isinstance(values, dict):
            raise ValueError(f"Missing execution.serial settings in {self.path}")
        try:
            command_hz = values["command_hz"]
            fit_values = dict(values["trajectory_fit"])
            fit_values["jitter_range_deg"] = tuple(fit_values.get("jitter_range_deg", (0.1,) * 6))
            trajectory_fit = SerialTrajectoryFitConfig(**fit_values)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid execution.serial settings in {self.path}: {error}") from error
        if type(command_hz) not in (int, float) or not math.isfinite(command_hz) or command_hz <= 0:
            raise ValueError("execution.serial.command_hz must be finite and positive")
        if (
            type(trajectory_fit.jerk_penalty_weight) not in (int, float)
            or not math.isfinite(trajectory_fit.jerk_penalty_weight)
            or trajectory_fit.jerk_penalty_weight < 0
        ):
            raise ValueError("execution.serial.trajectory_fit.jerk_penalty_weight must be finite and nonnegative")
        if (
            type(trajectory_fit.max_joint_step_deg) not in (int, float)
            or not math.isfinite(trajectory_fit.max_joint_step_deg)
            or trajectory_fit.max_joint_step_deg <= 0
        ):
            raise ValueError("execution.serial.trajectory_fit.max_joint_step_deg must be finite and positive")
        if (
            type(trajectory_fit.terminal_preserve_points) is not int
            or not 5 <= trajectory_fit.terminal_preserve_points <= ACTION_HORIZON
        ):
            raise ValueError(
                "execution.serial.trajectory_fit.terminal_preserve_points must be between 5 and the action horizon"
            )
        if len(trajectory_fit.jitter_range_deg) != 6 or any(
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            for value in trajectory_fit.jitter_range_deg
        ):
            raise ValueError(
                "execution.serial.trajectory_fit.jitter_range_deg must contain six positive finite values in J1-J6 order"
            )
        if (
            type(trajectory_fit.jitter_net_ratio) not in (int, float)
            or not math.isfinite(trajectory_fit.jitter_net_ratio)
            or not 0 < trajectory_fit.jitter_net_ratio < 1
        ):
            raise ValueError("execution.serial.trajectory_fit.jitter_net_ratio must be between zero and one")
        return SerialConfig(float(command_hz), trajectory_fit)

    @cached_property
    def rtc(self) -> RTCConfig:
        """Return validated RTC clock, replanning, and guidance options."""
        execution = self._values.get("execution", {})
        values = execution.get("rtc") if isinstance(execution, dict) else None
        if not isinstance(values, dict):
            raise ValueError(f"Missing execution.rtc settings in {self.path}")
        try:
            command_hz = values["command_hz"]
            replanning = RTCReplanningConfig(**values["replanning"])
            guidance_values = dict(values["guidance"])
            guidance_values["model_directory"] = self.resolve_path(guidance_values["model_directory"])
            guidance = RTCGuidanceConfig(**guidance_values)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid execution.rtc settings in {self.path}: {error}") from error
        if type(command_hz) not in (int, float) or not math.isfinite(command_hz) or command_hz <= 0:
            raise ValueError("execution.rtc.command_hz must be finite and positive")
        if (
            type(replanning.request_after_points) is not int
            or not 0 < replanning.request_after_points < ACTION_HORIZON
        ):
            raise ValueError(
                f"execution.rtc.replanning.request_after_points must be between 1 and {ACTION_HORIZON - 1}"
            )
        if (
            type(replanning.initial_latency_seconds) not in (int, float)
            or not math.isfinite(replanning.initial_latency_seconds)
            or replanning.initial_latency_seconds < 0
        ):
            raise ValueError("execution.rtc.replanning.initial_latency_seconds must be finite and nonnegative")
        if (
            type(guidance.max_guidance) not in (int, float)
            or not math.isfinite(guidance.max_guidance)
            or guidance.max_guidance <= 0
        ):
            raise ValueError("execution.rtc.guidance.max_guidance must be finite and positive")
        return RTCConfig(float(command_hz), replanning, guidance)

    @cached_property
    def topics(self) -> TopicConfig:
        """Return ROS2 topic endpoints, using built-in defaults unless overridden."""
        topics = self._section("topics", TopicConfig, optional=True)
        if not all(isinstance(value, str) and value.strip() for value in vars(topics).values()):
            raise ValueError("Topic names must be nonempty strings")
        return TopicConfig(**{name: value.strip() for name, value in vars(topics).items()})

    @cached_property
    def robot(self) -> RobotConfig:
        """Return validated Piper hardware settings without opening CAN."""
        robot = self._section("robot", RobotConfig)
        if type(robot.enabled) is not bool:
            raise ValueError("robot.enabled must be boolean")
        if not isinstance(robot.can_interface, str) or not robot.can_interface.strip():
            raise ValueError("robot.can_interface must be nonempty")
        if type(robot.motion_speed) is not int or not 1 <= robot.motion_speed <= 100:
            raise ValueError("robot.motion_speed must be an integer from 1 to 100")
        if (
            type(robot.state_publish_hz) not in (int, float)
            or not math.isfinite(robot.state_publish_hz)
            or robot.state_publish_hz <= 0
        ):
            raise ValueError("robot.state_publish_hz must be finite and positive")
        services = (robot.prepare_service, robot.stop_service)
        if not all(isinstance(value, str) and value.strip() for value in services):
            raise ValueError("Robot service names must be nonempty strings")
        return RobotConfig(
            robot.enabled,
            robot.can_interface.strip(),
            robot.motion_speed,
            float(robot.state_publish_hz),
            robot.prepare_service.strip(),
            robot.stop_service.strip(),
        )

    @cached_property
    def execution(self) -> ExecutionConfig:
        """Return normalized control schedule mode ('serial' or 'rtc')."""
        execution = self._values.get("execution", {})
        if not isinstance(execution, dict):
            raise ValueError(f"Invalid execution settings in {self.path}: expected a mapping")
        mode = execution.get("mode", "rtc")
        if mode == "rtc_async":
            mode = "rtc"
        if mode not in ("serial", "rtc"):
            raise ValueError("execution.mode must be 'serial' or 'rtc'")
        return ExecutionConfig(mode)
