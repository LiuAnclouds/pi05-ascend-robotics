from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pi05_ascend.config import RuntimeConfig
from pi05_ascend.constants import DEFAULT_CONFIG, DEFAULT_JOINT_NAMES, DEFAULT_TOPICS


class RuntimeConfigTests(unittest.TestCase):
    """Validate grouped YAML configuration loading, defaults, and safety invariants."""

    def test_default_repo_config_preserves_safety_and_benchmarks(self) -> None:
        cfg = RuntimeConfig.from_yaml(DEFAULT_CONFIG)
        self.assertFalse(cfg.robot.enabled)
        self.assertEqual(cfg.robot.can_interface, "can0")
        self.assertEqual(cfg.robot.motion_speed, 80)
        self.assertEqual(cfg.logging.level, "INFO")
        self.assertEqual(cfg.execution.mode, "serial")
        self.assertEqual(cfg.serial.command_hz, 60.0)
        self.assertEqual(cfg.serial.trajectory_fit.jerk_penalty_weight, 0.20)
        self.assertEqual(cfg.serial.trajectory_fit.terminal_preserve_points, 10)
        self.assertEqual(
            cfg.serial.trajectory_fit.jitter_range_deg, (0.06, 0.07, 0.10, 0.12, 0.11, 0.10)
        )
        self.assertEqual(cfg.serial.trajectory_fit.jitter_net_ratio, 0.25)
        self.assertEqual(cfg.serial.trajectory_fit.max_joint_step_deg, 1.75)
        self.assertEqual(cfg.rtc.command_hz, 100.0)
        self.assertEqual(cfg.rtc.replanning.request_after_points, 25)
        self.assertEqual(cfg.rtc.guidance.max_guidance, 5.0)
        # 验证内置样板字段已自动补全
        self.assertEqual(cfg.inference.seed, 0)
        self.assertEqual(cfg.inference.joint_names, DEFAULT_JOINT_NAMES)
        self.assertEqual(cfg.topics.prompt, DEFAULT_TOPICS["prompt"])
        self.assertEqual(cfg.robot.prepare_service, "/pi05_robot/prepare")

    def test_workspace_relative_resolution_inside_config_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "custom_ws"
            cfg_dir = ws / "config"
            cfg_dir.mkdir(parents=True)
            cfg_path = cfg_dir / "config.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "model:",
                        "  part1_om: config/models/p1.om",
                        "  part2_om: config/models/p2.om",
                        "  tokenizer: config/models/tok.model",
                        "  stats: config/norm_stats.json",
                        "camera:",
                        "  front_device: /dev/video0",
                        "  wrist_device: /dev/video2",
                        "robot:",
                        "  enabled: false",
                        "execution:",
                        "  mode: rtc_async",
                        "  serial:",
                        "    command_hz: 60.0",
                        "    trajectory_fit:",
                        "      jerk_penalty_weight: 0.2",
                        "      max_joint_step_deg: 1.75",
                        "  rtc:",
                        "    command_hz: 100.0",
                        "    replanning:",
                        "      request_after_points: 25",
                        "      initial_latency_seconds: 0.3",
                        "    guidance:",
                        "      model_directory: config/models/rtc",
                        "      max_guidance: 5.0",
                    ]
                ),
                encoding="utf-8",
            )
            cfg = RuntimeConfig.from_yaml(cfg_path)
            self.assertEqual(cfg.execution.mode, "rtc")
            self.assertEqual(cfg.model.part1_om, (ws / "config/models/p1.om").resolve())
            self.assertEqual(cfg.rtc.guidance.model_directory, (ws / "config/models/rtc").resolve())

    def test_invalid_values_rejected(self) -> None:
        base = DEFAULT_CONFIG.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            bad_log = Path(tmp) / "bad_log.yaml"
            bad_log.write_text(base.replace("level: INFO", "level: VERBOSE"), encoding="utf-8")
            with self.assertRaises(ValueError):
                _ = RuntimeConfig.from_yaml(bad_log).logging

            bad_bool = Path(tmp) / "bad_bool.yaml"
            bad_bool.write_text(base.replace("enabled: false", 'enabled: "false"'), encoding="utf-8")
            with self.assertRaises(ValueError):
                _ = RuntimeConfig.from_yaml(bad_bool).robot

            bad_speed = Path(tmp) / "bad_speed.yaml"
            bad_speed.write_text(base.replace("motion_speed: 80", "motion_speed: 120"), encoding="utf-8")
            with self.assertRaises(ValueError):
                _ = RuntimeConfig.from_yaml(bad_speed).robot

            bad_mode = Path(tmp) / "bad_mode.yaml"
            bad_mode.write_text(base.replace("mode: serial", "mode: hybrid"), encoding="utf-8")
            with self.assertRaises(ValueError):
                _ = RuntimeConfig.from_yaml(bad_mode).execution


if __name__ == "__main__":
    unittest.main()
