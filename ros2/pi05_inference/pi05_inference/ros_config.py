from __future__ import annotations

from typing import Any

from rcl_interfaces.msg import ParameterDescriptor
from rclpy.logging import LoggingSeverity, set_logger_level

from pi05_ascend.config import RuntimeConfig
from pi05_ascend.constants import DEFAULT_CONFIG
from pi05_ascend.logger import configure_logging

_ROS_LEVELS = {
    "DEBUG": LoggingSeverity.DEBUG,
    "INFO": LoggingSeverity.INFO,
    "WARNING": LoggingSeverity.WARN,
    "ERROR": LoggingSeverity.ERROR,
    "CRITICAL": LoggingSeverity.FATAL,
}


def load_node_config(node: Any) -> RuntimeConfig:
    """Declare read-only config_file ROS parameter and sync ROS/package logging level."""
    node.declare_parameter("config_file", str(DEFAULT_CONFIG), ParameterDescriptor(read_only=True))
    cfg = RuntimeConfig.from_yaml(node.get_parameter("config_file").value)
    level = cfg.logging.level
    configure_logging(level)
    set_logger_level(node.get_logger().name, _ROS_LEVELS[level])
    return cfg


__all__ = ["DEFAULT_CONFIG", "RuntimeConfig", "load_node_config"]
