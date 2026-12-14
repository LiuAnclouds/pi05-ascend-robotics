from __future__ import annotations

import io
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pi05_ascend.motion.chunk_dispatcher import AsyncChunkSender
from pi05_ascend.motion.piper_controller import (
    MotionNotReady,
    PiperController,
    RecoveryConfirmationRequired,
    connect_piper,
    motion_recovery_required,
    prepare_motion,
    send_motion_chunk,
    send_motion_timeline,
    validate_motion_feedback,
)
from pi05_ascend.streaming.action_timeline import AuthorRTCTimeline


class _FakePiper:
    def __init__(self, *, arm_status: int = 0, control_mode: int = 1, enabled: bool = True) -> None:
        self.arm_status = arm_status
        self.control_mode = control_mode
        self.move_mode = 1
        self.teach_status = 0
        self.err_code = 0
        self.enabled = [enabled] * 6
        self.joint_cmds = []
        self.gripper_cmds = []

    def GetArmJointMsgs(self):
        return SimpleNamespace(
            time_stamp=time.time(),
            joint_state=SimpleNamespace(
                joint_1=1000, joint_2=2000, joint_3=3000, joint_4=0, joint_5=0, joint_6=0
            ),
        )

    def GetArmGripperMsgs(self):
        return SimpleNamespace(
            time_stamp=time.time(),
            gripper_state=SimpleNamespace(grippers_angle=40000),
        )

    def GetArmStatus(self):
        return SimpleNamespace(
            time_stamp=time.time(),
            arm_status=SimpleNamespace(
                ctrl_mode=self.control_mode,
                arm_status=self.arm_status,
                mode_feed=self.move_mode,
                motion_status=0,
                teach_status=self.teach_status,
                err_code=self.err_code,
            ),
        )

    def GetArmLowSpdInfoMsgs(self):
        motors = {
            f"motor_{i}": SimpleNamespace(foc_status_code=0x40 if self.enabled[i - 1] else 0x00)
            for i in range(1, 7)
        }
        return SimpleNamespace(time_stamp=time.time(), **motors)

    def JointCtrl(self, *joints: int) -> None:
        self.joint_cmds.append(joints)

    def GripperCtrl(self, angle: int, effort: int, code: int, set_zero: int) -> None:
        self.gripper_cmds.append((angle, effort, code, set_zero))


class PiperControllerTests(unittest.TestCase):
    """Verify Piper safety checks, controller class behavior, and timeline regression fix."""

    def test_safety_gates_block_emergency_stop_and_stale_feedback(self) -> None:
        stale = {
            "status_timestamp": time.time() - 5.0,
            "driver_timestamp": time.time(),
            "arm_status": 0,
            "error_code": 0,
            "driver_faults": [0] * 6,
            "control_mode": 1,
            "move_mode": 1,
            "teach_status": 0,
            "motion_status": 0,
            "enabled": [True] * 6,
            "control_mode_name": "1",
            "arm_status_name": "0",
        }
        with self.assertRaises(MotionNotReady):
            validate_motion_feedback(stale)

        estop_piper = _FakePiper(arm_status=1, control_mode=0, enabled=False)
        status = PiperController(estop_piper).read_motion_status()
        self.assertTrue(motion_recovery_required(status))
        with self.assertRaises(RecoveryConfirmationRequired):
            prepare_motion(estop_piper, speed=80)

    def test_send_motion_chunk_records_telemetry_without_hardware(self) -> None:
        piper = _FakePiper()
        chunk = np.zeros((3, 7), dtype=np.float32)
        chunk[:, 0] = [1.0, 2.0, 3.0]
        chunk[:, 6] = 45.0
        progress = send_motion_chunk(piper, chunk, speed=80, fps=500.0, prepared=True)
        self.assertEqual(progress["points_sent"], 3)
        self.assertEqual(len(piper.joint_cmds), 3)
        self.assertEqual(piper.joint_cmds[-1][0], 3000)
        self.assertEqual(piper.gripper_cmds[-1][0], 45000)

    def test_send_motion_timeline_does_not_raise_name_error_and_records_samples(self) -> None:
        piper = _FakePiper()
        timeline = AuthorRTCTimeline(fps=100.0, horizon=50, initial_latency=0.05, replan_after=25)
        targets = np.zeros((50, 7), dtype=np.float32)
        targets[:, 1] = 12.5
        timeline.prime(targets)

        replans = []
        progress = {}

        def check_pending() -> None:
            if progress.get("points_sent", 0) >= 3:
                raise _StopLoop("done")

        class _StopLoop(Exception):
            pass

        with self.assertRaises(_StopLoop):
            send_motion_timeline(
                piper,
                timeline,
                speed=80,
                fps=500.0,
                progress=progress,
                check_pending=check_pending,
                on_replan=lambda req, fb: replans.append((req, fb)),
            )

        self.assertEqual(progress["points_sent"], 3)
        self.assertEqual(len(progress["feedback_samples"]), 3)
        self.assertNotIn("controller", progress["feedback_samples"][0])

    def test_connect_piper_logs_to_stderr_without_stdout_json(self) -> None:
        class _DummySDK:
            def __init__(self, can, **_kwargs):
                self.can = can

            def ConnectPort(self):
                pass

            def DisconnectPort(self):
                pass

        out, err = io.StringIO(), io.StringIO()
        with patch("pi05_ascend.motion.piper_controller.C_PiperInterface_V2", _DummySDK):
            with patch("pi05_ascend.motion.piper_controller.time.sleep", return_value=None):
                with redirect_stdout(out), redirect_stderr(err):
                    sdk = connect_piper("can0", announce=True)
        self.assertEqual(sdk.can, "can0")
        self.assertEqual(out.getvalue(), "")
        self.assertIn("Connected to Piper CAN interface can0", err.getvalue())

    def test_async_sender_emits_no_commands_after_stop_boundary(self) -> None:
        piper = _FakePiper()
        first_sent = threading.Event()
        original_joint_ctrl = piper.JointCtrl

        def gated_joint_ctrl(*joints: int) -> None:
            original_joint_ctrl(*joints)
            first_sent.set()

        piper.JointCtrl = gated_joint_ctrl  # type: ignore[method-assign]
        sender = AsyncChunkSender(piper, speed=80, fps=20.0)
        chunk = np.zeros((20, 7), dtype=np.float32)
        sender.start(chunk)
        self.assertTrue(first_sent.wait(timeout=1.0))
        sender.stop_event.set()
        sender.thread.join(timeout=2.0)
        self.assertFalse(sender.thread.is_alive())
        count_at_stop = len(piper.joint_cmds)
        time.sleep(0.08)
        self.assertEqual(len(piper.joint_cmds), count_at_stop)
        self.assertLess(count_at_stop, 20)
        self.assertIsNotNone(sender.error)


if __name__ == "__main__":
    unittest.main()
