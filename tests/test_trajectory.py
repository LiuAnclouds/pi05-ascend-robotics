from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np

from pi05_ascend.motion.trajectory import fit_serial_trajectory, limit_serial_joint_steps

_DEFAULT_BASELINE = Path(
    r"C:\Users\徐康杰\.gemini\antigravity\brain\6ede6c39-22d3-4834-b67c-b0f7e7cadd7e\scratch\pi05_trajectory_baseline.json"
)


class TrajectoryTests(unittest.TestCase):
    """Verify minimum-jerk trajectory smoothing, jitter suppression, step limiting, and parity."""

    def test_deterministic_smoothing_and_step_limit(self) -> None:
        rng = np.random.default_rng(7)
        t = np.linspace(0.0, 1.0, 50)[:, None]
        action = np.zeros((50, 7), dtype=np.float32)
        action[:, :6] = 10.0 + 12.0 * t
        action[:, 6] = 40.0
        # 在 J1 静止段注入五点高频微抖动以验证展平逻辑
        action[10:15, 0] = np.array([15.0, 15.02, 14.98, 15.02, 15.0], dtype=np.float32)
        # 在第 0 点构造大跳变以验证单步增量限幅
        action[0, 1] = 25.0
        current = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 40.0], dtype=np.float32)

        fitted, fit_info = fit_serial_trajectory(
            action,
            current,
            jerk_penalty_weight=0.20,
            terminal_preserve_points=10,
            jitter_range_deg=(0.06, 0.07, 0.10, 0.12, 0.11, 0.10),
            jitter_net_ratio=0.25,
        )
        self.assertEqual(fitted.shape, (50, 7))
        self.assertEqual(fitted.dtype, np.float32)
        self.assertGreater(fit_info["jitter_flattened_points"], 0)
        np.testing.assert_allclose(fitted[:, 6], action[:, 6], atol=1e-6)

        limited, limit_info = limit_serial_joint_steps(fitted, current, max_joint_step_deg=1.75)
        self.assertEqual(limited.shape, (50, 7))
        self.assertLessEqual(max(limit_info["max_joint_step_after_limit_deg"]), 1.7501)
        np.testing.assert_allclose(limited[:, 6], fitted[:, 6], atol=1e-6)

        # 未开启平滑权重时保留原轨迹结构
        no_jerk, _ = fit_serial_trajectory(action + rng.normal(0, 0, size=action.shape), current, 0.0)
        self.assertEqual(no_jerk.shape, (50, 7))

    def test_baseline_parity_if_present(self) -> None:
        baseline_file = Path(os.environ.get("PI05_BASELINE_JSON", str(_DEFAULT_BASELINE)))
        if not baseline_file.is_file():
            return
        baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
        jitter_range = (0.06, 0.07, 0.10, 0.12, 0.11, 0.10)
        for case_name, record in baseline.items():
            action = np.asarray(record["input_action"], dtype=np.float32)
            state = np.asarray(record["current_state"], dtype=np.float32)
            fitted, fit_info = fit_serial_trajectory(
                action,
                state,
                jerk_penalty_weight=0.20,
                terminal_preserve_points=10,
                jitter_range_deg=jitter_range,
                jitter_net_ratio=0.25,
            )
            np.testing.assert_allclose(
                fitted, np.asarray(record["fitted"], dtype=np.float32), atol=1e-6, err_msg=case_name
            )
            self.assertEqual(
                fit_info["jitter_flattened_points"], record["fit_info"]["jitter_flattened_points"]
            )
            limited, limit_info = limit_serial_joint_steps(fitted, state, max_joint_step_deg=1.75)
            np.testing.assert_allclose(
                limited, np.asarray(record["limited"], dtype=np.float32), atol=1e-6, err_msg=case_name
            )
            np.testing.assert_allclose(
                limit_info["max_joint_step_after_limit_deg"],
                record["limit_info"]["max_joint_step_after_limit_deg"],
                atol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
