from __future__ import annotations

import time
from contextlib import nullcontext
from threading import RLock
from typing import Callable

import numpy as np

from pi05_ascend.constants import PIPER_FEEDBACK_TIMEOUT_SECONDS, PIPER_STATE_DIM
from pi05_ascend.logger import setup_logger

try:
    from piper_sdk import C_PiperInterface_V2
except ModuleNotFoundError:
    C_PiperInterface_V2 = None

_logger = setup_logger(__name__)


class MotionNotReady(RuntimeError):
    """Carry controller feedback snapshot when motion must remain blocked."""

    def __init__(self, reason: str, feedback: dict):
        self.feedback = feedback
        super().__init__(
            f"{reason}: {feedback['control_mode_name']} / "
            f"{feedback['arm_status_name']}; enabled={sum(feedback['enabled'])}/6; "
            f"error={feedback['error_code']}; driver_faults={feedback['driver_faults']}"
        )


class RecoveryConfirmationRequired(MotionNotReady):
    """Separate recoverable startup stops from non-recoverable controller faults."""


def parse_state(value: str) -> np.ndarray:
    """Parse seven comma- or space-separated raw Piper axis values."""
    values = [float(item.strip()) for item in value.replace(" ", ",").split(",") if item.strip()]
    state = np.asarray(values, dtype=np.float32)
    if state.shape != (PIPER_STATE_DIM,):
        raise ValueError(f"--state must contain exactly {PIPER_STATE_DIM} values")
    return state


def validate_motion_feedback(state: dict, startup: bool = False, recovering: bool = False) -> None:
    """Validate freshness and fault registers of a Piper controller snapshot."""
    ages = [time.time() - state[key] for key in ("status_timestamp", "driver_timestamp")]
    if not all(0 <= age <= PIPER_FEEDBACK_TIMEOUT_SECONDS for age in ages):
        raise MotionNotReady("Controller feedback is missing or older than 1 second", state)
    allowed = (0, 1, 11, 12, 13) if startup else (0,)
    reset_transition = recovering and state["arm_status"] in (1, 5) and state["error_code"] in (0, 63)
    if (not reset_transition and (state["arm_status"] not in allowed or state["error_code"])) or any(
        state["driver_faults"]
    ):
        raise MotionNotReady("Controller stopped or faulted; automatic fault reset is disabled", state)
    if (
        state["control_mode"] not in range(8)
        or state["move_mode"] not in range(6)
        or state["teach_status"] not in range(8)
        or state["motion_status"] not in (0, 1)
    ):
        raise MotionNotReady("Unknown controller mode", state)


def motion_recovery_required(state: dict) -> bool:
    """Return True if startup recovery confirmation is needed before enabling CAN control."""
    return (
        state["arm_status"] in (1, 11, 12, 13)
        or state["control_mode"] in (2, 6, 7)
        or state["teach_status"] != 0
        or state["move_mode"] == 4
    )


def _is_can_ready(state: dict) -> bool:
    return (
        state["control_mode"] == 1
        and state["arm_status"] == 0
        and state["move_mode"] == 1
        and state["teach_status"] == 0
        and all(state["enabled"])
    )


def _validate_speed(speed: int) -> None:
    if type(speed) is not int or not 1 <= speed <= 100:
        raise ValueError("Piper motion speed must be an integer from 1 to 100")


def _init_progress(progress: dict | None, *, include_waiting: bool = False) -> dict:
    target = progress if progress is not None else {}
    target.update(
        points_sent=0,
        commands_attempted=False,
        joint_calls_completed=0,
        gripper_calls_completed=0,
        first_command_time=None,
        last_command_time=None,
        max_command_interval_ms=0.0,
        feedback_samples=[],
    )
    if include_waiting:
        target["waiting_for_prediction"] = False
    return target


def _dispatch_point(
    piper,
    point: np.ndarray,
    index: int,
    progress: dict,
    check_pending: Callable | None,
    command_lock: RLock | None,
    first_command: float | None,
    last_command: float | None,
    max_interval: float,
) -> tuple[float, float, float, float]:
    """Transmit one 7-axis joint/gripper command pair under the session lock."""
    joints = np.rint(point[:6] * 1000.0).astype(np.int32)
    command_started = time.perf_counter()
    if first_command is None:
        first_command = command_started
    if last_command is not None:
        max_interval = max(max_interval, command_started - last_command)
    last_command = command_started
    with command_lock if command_lock is not None else nullcontext():
        if check_pending is not None:
            check_pending()
        # 在发送 CAN 多帧指令前先记录已尝试标记，防止异常吞掉部分帧发送状态
        progress["commands_attempted"] = True
        piper.JointCtrl(*[int(value) for value in joints])
        progress["joint_calls_completed"] = index + 1
        if check_pending is not None:
            check_pending()
        piper.GripperCtrl(int(round(float(point[6]) * 1000.0)), 1000, 0x01, 0x00)
    progress.update(
        points_sent=index + 1,
        gripper_calls_completed=index + 1,
        first_command_time=first_command,
        last_command_time=last_command,
        max_command_interval_ms=max_interval * 1000.0,
    )
    return command_started, first_command, last_command, max_interval


def _sleep_or_cancel(
    delay: float,
    cancel_wait: Callable[[float], bool] | None,
    check_pending: Callable | None,
    cancel_message: str,
) -> None:
    if cancel_wait is None:
        time.sleep(delay)
    elif cancel_wait(delay):
        if check_pending is not None:
            check_pending()
        raise RuntimeError(cancel_message)


class PiperController:
    """Stateful wrapper around the Piper SDK session, safety guards, and command streaming."""

    def __init__(self, piper, *, command_lock: RLock | None = None):
        self.piper = piper
        self.command_lock = command_lock if command_lock is not None else RLock()

    @classmethod
    def connect(
        cls,
        can: str,
        announce: bool = True,
        *,
        joint_limits: bool = False,
        gripper_limits: bool = False,
        command_lock: RLock | None = None,
    ) -> PiperController:
        """Open a Piper SDK connection with motion disabled."""
        if C_PiperInterface_V2 is None:
            raise RuntimeError("Install the Piper SDK before using Piper hardware control")
        piper = C_PiperInterface_V2(
            can,
            start_sdk_joint_limit=joint_limits,
            start_sdk_gripper_limit=gripper_limits,
        )
        try:
            piper.ConnectPort()
        except BaseException:
            piper.DisconnectPort()
            raise
        time.sleep(0.3)
        if announce:
            _logger.info("Connected to Piper CAN interface %s (motion disabled)", can)
        return cls(piper, command_lock=command_lock)

    def read_state(self) -> np.ndarray:
        """Read current joint degrees and gripper millimetre opening."""
        joints = self.piper.GetArmJointMsgs().joint_state
        gripper = self.piper.GetArmGripperMsgs()
        raw = np.asarray(
            [
                joints.joint_1,
                joints.joint_2,
                joints.joint_3,
                joints.joint_4,
                joints.joint_5,
                joints.joint_6,
                gripper.gripper_state.grippers_angle,
            ],
            dtype=np.float32,
        )
        return raw / 1000.0

    def read_feedback(self) -> dict:
        """Read 7-axis physical state together with SDK timestamps and host ages."""
        message = self.piper.GetArmJointMsgs()
        joints = message.joint_state
        joint_stamp = float(message.time_stamp)
        values = [getattr(joints, f"joint_{index}") for index in range(1, 7)]
        gripper = self.piper.GetArmGripperMsgs()
        values.append(gripper.gripper_state.grippers_angle)
        gripper_stamp = float(gripper.time_stamp)
        now = time.time()
        return {
            "host_time": now,
            "state_raw": (np.asarray(values, dtype=np.float32) / 1000.0).tolist(),
            "joint_timestamp": joint_stamp,
            "gripper_timestamp": gripper_stamp,
            "joint_age_ms": (now - joint_stamp) * 1000.0,
            "gripper_age_ms": (now - gripper_stamp) * 1000.0,
        }

    def read_motion_status(self) -> dict:
        """Read controller status flags and six motor driver fault/enable words."""
        message = self.piper.GetArmStatus()
        arm = message.arm_status
        result = {
            "control_mode": int(arm.ctrl_mode),
            "control_mode_name": str(arm.ctrl_mode),
            "arm_status": int(arm.arm_status),
            "arm_status_name": str(arm.arm_status),
            "move_mode": int(arm.mode_feed),
            "motion_status": int(arm.motion_status),
            "teach_status": int(arm.teach_status),
            "error_code": int(arm.err_code),
            "status_timestamp": float(message.time_stamp),
        }
        driver_msg = self.piper.GetArmLowSpdInfoMsgs()
        codes = [int(getattr(driver_msg, f"motor_{i}").foc_status_code) for i in range(1, 7)]
        result.update(
            driver_timestamp=float(driver_msg.time_stamp),
            enabled=[bool(code & 0x40) for code in codes],
            driver_faults=[code & 0xBF for code in codes],
        )
        return result

    def require_feedback(self) -> dict:
        """Ensure joint/gripper feedback is finite and within the timeout window."""
        feedback = self.read_feedback()
        state = np.asarray(feedback["state_raw"], dtype=np.float32)
        ages = (feedback["joint_age_ms"], feedback["gripper_age_ms"])
        if (
            state.shape != (PIPER_STATE_DIM,)
            or not np.isfinite(state).all()
            or not all(0 <= age <= PIPER_FEEDBACK_TIMEOUT_SECONDS * 1000.0 for age in ages)
        ):
            raise MotionNotReady(
                "Joint/gripper feedback is missing, invalid or stale", self.read_motion_status()
            )
        return feedback

    def require_ready(self) -> dict:
        """Verify CAN/MOVE_J mode, normal status, and six enabled drivers."""
        state = self.read_motion_status()
        validate_motion_feedback(state)
        if not _is_can_ready(state):
            raise MotionNotReady("Controller mode or enable state changed", state)
        return state

    def prepare(
        self,
        speed: int,
        *,
        confirm_recovery: Callable[[dict], bool] | None = None,
        on_event: Callable | None = None,
        cancel_requested: Callable[[], bool] | None = None,
    ) -> dict:
        """Execute safety-gated recovery, motor enable, and CAN/MOVE_J activation."""
        return prepare_motion(
            self.piper,
            speed,
            confirm_recovery=confirm_recovery,
            on_event=on_event,
            cancel_requested=cancel_requested,
            command_lock=self.command_lock,
        )

    def stop(self, speed: int, timeout: float = 2.0) -> dict:
        """Transition controller safely back to standby mode."""
        return stop_motion(self.piper, speed, timeout=timeout, command_lock=self.command_lock)


def connect_piper(
    can: str,
    announce: bool = True,
    *,
    joint_limits: bool = False,
    gripper_limits: bool = False,
):
    """Return raw connected Piper SDK object without enabling motion."""
    return PiperController.connect(
        can,
        announce=announce,
        joint_limits=joint_limits,
        gripper_limits=gripper_limits,
    ).piper


def read_piper_state(piper) -> np.ndarray:
    """Read raw Piper joints (deg) and gripper opening (mm)."""
    return PiperController(piper).read_state()


def read_piper_feedback(piper) -> dict:
    """Read raw Piper state and timing telemetry without issuing CAN commands."""
    return PiperController(piper).read_feedback()


def read_motion_status(piper) -> dict:
    """Read Piper controller mode and driver enable/fault bitmasks."""
    return PiperController(piper).read_motion_status()


def require_piper_feedback(piper) -> dict:
    """Return finite recent joint/gripper feedback or raise MotionNotReady."""
    return PiperController(piper).require_feedback()


def require_motion_ready(piper) -> dict:
    """Validate that the arm controller is enabled in CAN/MOVE_J mode."""
    return PiperController(piper).require_ready()


def prepare_motion(
    piper,
    speed: int,
    *,
    confirm_recovery: Callable[[dict], bool] | None = None,
    on_event: Callable | None = None,
    cancel_requested: Callable[[], bool] | None = None,
    command_lock: RLock | None = None,
) -> dict:
    """Prepare the controller through confirmed recovery, enable, and CAN/MOVE_J stages."""
    _validate_speed(speed)
    initial = read_motion_status(piper)
    validate_motion_feedback(initial, startup=True)
    emit = on_event or (lambda _name, _data: None)
    emit("motion_prepare", {"feedback": initial})

    def send(command, *, startup: bool = False) -> None:
        with command_lock if command_lock is not None else nullcontext():
            state = read_motion_status(piper)
            if cancel_requested is not None and cancel_requested():
                raise MotionNotReady("Startup cancelled before command", state)
            validate_motion_feedback(state, startup=startup)
            emit("motion_command_started", {})
            command()

    def wait_for(phase: str, predicate: Callable[[dict], bool], command=None, recovery=False, stable_for=0.2):
        started = time.perf_counter()
        requested_at = time.time()
        last_send, last_stamp, stable_since = -float("inf"), 0.0, None
        emit("motion_stage_started", {"stage": phase})
        state = read_motion_status(piper)
        while time.perf_counter() - started < 6.0:
            if cancel_requested is not None and cancel_requested():
                raise MotionNotReady(f"Startup {phase} cancelled", read_motion_status(piper))
            state = read_motion_status(piper)
            transient_reset = (
                recovery
                and state["arm_status"] in (1, 5)
                and state["error_code"] in (0, 63)
                and not any(state["driver_faults"])
            )
            validate_motion_feedback(state, recovering=recovery)
            stamp = min(state["status_timestamp"], state["driver_timestamp"])
            now = time.perf_counter()
            if not transient_reset and predicate(state) and stamp > requested_at:
                if stamp > last_stamp:
                    stable_since = now if stable_since is None else stable_since
                    if now - stable_since >= stable_for:
                        emit(
                            "motion_stage_ready",
                            {"stage": phase, "feedback": state, "duration_ms": (now - started) * 1000.0},
                        )
                        return state
                    last_stamp = stamp
            else:
                stable_since = None
                if command is not None and now - last_send >= 0.1:
                    send(command)
                    last_send = now
            time.sleep(0.05)
        raise MotionNotReady(f"Timed out during startup {phase}", state)

    teaching = (
        initial["control_mode"] in (2, 6)
        or initial["arm_status"] in (11, 12, 13)
        or initial["teach_status"] != 0
    )
    reset = motion_recovery_required(initial)
    if reset and (confirm_recovery is None or not confirm_recovery(initial)):
        emit("startup_recovery_declined", {"feedback": initial})
        raise RecoveryConfirmationRequired("Startup recovery requires on-site operator confirmation", initial)
    if initial["control_mode"] not in (0, 1) and not reset:
        raise MotionNotReady("Another control mode owns the arm; automatic takeover is disabled", initial)
    if teaching or initial["control_mode"] == 7:
        teach_command = (
            (2 if initial["teach_status"] == 1 or initial["arm_status"] == 11 else 6) if teaching else 0
        )
        send(lambda: piper.MotionCtrl_1(0, 6, teach_command), startup=True)
        emit("teaching_trajectory_terminated", {})
        time.sleep(0.05)
    if reset:
        emit("startup_recovery", {"note": "SDK reset may briefly remove motor torque"})
        send(lambda: piper.MotionCtrl_1(2, 0, 0), startup=True)
        wait_for("recovery_disabled", lambda s: not any(s["enabled"]), recovery=True, stable_for=0.5)
    wait_for("enabled", lambda s: all(s["enabled"]), command=piper.EnablePiper)

    def set_mode() -> None:
        piper.ModeCtrl(1, 1, speed, 0)

    send(set_mode)
    state = wait_for("can_mode", _is_can_ready, command=set_mode, stable_for=0.5)
    result = {"before": initial, "after": state, "reset_requested": reset}
    emit("motion_ready", result)
    return result


def stop_motion(piper, speed: int, timeout: float = 2.0, *, command_lock: RLock | None = None) -> dict:
    """Request normal standby and verify six enabled standby drivers."""
    _validate_speed(speed)
    if timeout <= 0:
        raise ValueError("Stop timeout must be positive")
    requested_at = time.time()
    with command_lock if command_lock is not None else nullcontext():
        piper.MotionCtrl_1(0, 6, 0)
        piper.ModeCtrl(0, 1, speed, 0)
    deadline = time.perf_counter() + timeout
    last_stamp = requested_at
    stable_since = None
    state = read_motion_status(piper)
    while time.perf_counter() < deadline:
        state = read_motion_status(piper)
        validate_motion_feedback(state)
        stamp = min(state["status_timestamp"], state["driver_timestamp"])
        stopped = state["control_mode"] == 0 and state["teach_status"] == 0 and all(state["enabled"])
        now = time.perf_counter()
        if stopped and stamp > last_stamp:
            stable_since = now if stable_since is None else stable_since
            last_stamp = stamp
            if now - stable_since >= 0.1:
                return state
        elif not stopped:
            stable_since = None
            with command_lock if command_lock is not None else nullcontext():
                piper.ModeCtrl(0, 1, speed, 0)
        time.sleep(0.02)
    raise MotionNotReady("Normal stop was not confirmed; caller must escalate safely", state)


def send_motion_chunk(
    piper,
    action: np.ndarray,
    speed: int,
    fps: float,
    prepared: bool = False,
    progress: dict | None = None,
    check_pending: Callable | None = None,
    command_lock: RLock | None = None,
    cancel_wait: Callable[[float], bool] | None = None,
) -> dict:
    """Stream one complete 7-axis trajectory chunk at a fixed command frequency."""
    trajectory = np.asarray(action, dtype=np.float32)
    if trajectory.ndim != 2 or trajectory.shape[1] != PIPER_STATE_DIM or not np.isfinite(trajectory).all():
        raise ValueError(f"invalid Piper action shape/value: {trajectory.shape}")
    if len(trajectory) == 0:
        raise ValueError("motion trajectory must contain at least one point")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("action fps must be positive")
    _validate_speed(speed)
    if not prepared:
        prepare_motion(piper, speed)

    progress = _init_progress(progress, include_waiting=False)
    interval = 1.0 / fps
    next_tick = time.perf_counter()
    first_command = last_command = None
    max_interval = 0.0
    for index, point in enumerate(trajectory):
        if check_pending is not None:
            check_pending()
        sample = {"point": index, **read_piper_feedback(piper), "target_raw": point.tolist()}
        progress["feedback_samples"].append(sample)
        cmd_started, first_command, last_command, max_interval = _dispatch_point(
            piper, point, index, progress, check_pending, command_lock, first_command, last_command, max_interval
        )
        sample["send_elapsed_seconds"] = cmd_started - first_command
        next_tick += interval
        delay = max(0.0, next_tick - time.perf_counter())
        _sleep_or_cancel(delay, cancel_wait, check_pending, "Trajectory sender cancelled during wait")
    progress["state_after_raw"] = read_piper_state(piper).tolist()
    return progress


def send_motion_timeline(
    piper,
    timeline,
    speed: int,
    fps: float,
    *,
    progress: dict | None = None,
    check_pending: Callable | None = None,
    on_replan: Callable | None = None,
    command_lock: RLock | None = None,
    timeline_lock=None,
    cancel_wait: Callable[[float], bool] | None = None,
) -> dict:
    """Stream an asynchronous RTC action timeline while triggering replans on schedule."""
    if not np.isfinite(fps) or fps <= 0 or type(speed) is not int or not 1 <= speed <= 100:
        raise ValueError("Invalid Piper timeline speed or frequency")
    if on_replan is None:
        raise ValueError("RTC timeline sending requires an on_replan callback")

    progress = _init_progress(progress, include_waiting=True)
    interval = 1.0 / fps
    next_deadline = time.perf_counter()
    first_command = last_command = None
    max_interval = 0.0
    while True:
        if check_pending is not None:
            check_pending()
        measured = read_piper_feedback(piper)
        with timeline_lock if timeline_lock is not None else nullcontext():
            request = timeline.begin_request(measured["state_raw"], time.monotonic()) if timeline.should_request() else None
            command = timeline.consume()
        if request is not None:
            on_replan(request, measured)
        command_started = time.perf_counter()
        progress["waiting_for_prediction"] = command is None
        if command is not None:
            point, source_request = command
            index = progress["points_sent"]
            sample = {
                "tick": timeline.tick - 1,
                "source_request": source_request,
                **measured,
                "target_raw": point.tolist(),
            }
            samples = progress["feedback_samples"]
            samples.append(sample)
            if len(samples) > 64:
                del samples[:32]
            command_started, first_command, last_command, max_interval = _dispatch_point(
                piper, point, index, progress, check_pending, command_lock, first_command, last_command, max_interval
            )
            progress["last_timeline_tick"] = timeline.tick - 1
        next_deadline = max(next_deadline + interval, command_started + interval)
        delay = max(0.0, next_deadline - time.perf_counter())
        _sleep_or_cancel(delay, cancel_wait, check_pending, "RTC trajectory sender cancelled during wait")
