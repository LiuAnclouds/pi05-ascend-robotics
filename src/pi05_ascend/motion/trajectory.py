from __future__ import annotations

import numpy as np

from pi05_ascend.constants import PIPER_STATE_DIM


def _smooth_interior_jerk(
    model_joints: np.ndarray, start_joints: np.ndarray, weight: float
) -> np.ndarray:
    """Solve closed-form minimum-jerk adjustment while anchoring endpoints."""
    point_count = len(model_joints)
    if weight <= 0 or point_count < 3:
        return model_joints.copy()
    waypoints = np.vstack((start_joints, model_joints))
    jerk = np.diff(np.eye(len(waypoints), dtype=np.float64), n=3, axis=0)
    interior_jerk = jerk[:, 1:-1]
    fixed_endpoints = jerk[:, [0, -1]] @ np.vstack((start_joints, model_joints[-1]))
    system = np.eye(point_count - 1) + weight * (interior_jerk.T @ interior_jerk)
    rhs = model_joints[:-1] - weight * (interior_jerk.T @ fixed_endpoints)
    interior = np.linalg.solve(system, rhs)
    return np.vstack((start_joints, interior, model_joints[-1]))[1:]


def _preserve_terminal_trend(
    model_joints: np.ndarray, fitted_joints: np.ndarray, preserve_points: int
) -> int:
    """Blend fitted tail back toward raw coherent motion near the end of chunk."""
    point_count = len(model_joints)
    preserve_count = min(preserve_points, point_count) if point_count >= 5 else 0
    preserve_start = point_count - preserve_count
    for point_index in range(preserve_start, point_count):
        left = min(max(point_index - 2, 0), point_count - 5)
        window = model_joints[left : left + 5]
        path_length = np.sum(np.abs(np.diff(window, axis=0)), axis=0)
        coherence = np.divide(
            np.abs(window[-1] - window[0]),
            path_length,
            out=np.zeros(6, dtype=np.float64),
            where=path_length > 0,
        )
        progress = (point_index - preserve_start + 1) / preserve_count
        ramp = progress * progress * (3 - 2 * progress)
        fitted_joints[point_index] += (ramp * coherence) * (
            model_joints[point_index] - fitted_joints[point_index]
        )
    return preserve_count


def _flatten_local_jitter(
    model_joints: np.ndarray,
    fitted_joints: np.ndarray,
    jitter_range: np.ndarray,
    jitter_net_ratio: float,
) -> int:
    """Suppress alternating small-amplitude micro-jitter across five-point windows."""
    point_count = len(model_joints)
    flattened_points = 0
    for joint_index in range(6):
        threshold = jitter_range[joint_index]
        epsilon = threshold / 10
        centers = []
        for center in range(2, point_count - 2):
            window = model_joints[center - 2 : center + 3, joint_index]
            deltas = np.diff(window)
            significant = deltas[np.abs(deltas) > epsilon]
            path_length = np.sum(np.abs(deltas))
            if (
                np.ptp(window) <= threshold
                and len(significant) >= 3
                and np.count_nonzero(np.diff(np.sign(significant))) >= 2
                and abs(window[-1] - window[0]) <= jitter_net_ratio * path_length
            ):
                centers.append(center)

        segment_start = segment_end = None
        for center in (*centers, None):
            if center is not None:
                start_index, end_index = center - 1, center + 1
                joins_segment = segment_end is not None and start_index <= segment_end + 1
                combined_start = segment_start if joins_segment else start_index
                combined_end = max(segment_end, end_index) if joins_segment else end_index
                segment = model_joints[combined_start : combined_end + 1, joint_index]
                if joins_segment and np.ptp(segment) <= threshold:
                    segment_end = combined_end
                    continue
            if segment_start is not None:
                segment_values = fitted_joints[segment_start : segment_end + 1, joint_index]
                plateau = np.median(segment_values)
                flattened_points += int(np.count_nonzero(segment_values != plateau))
                fitted_joints[segment_start : segment_end + 1, joint_index] = plateau
            if center is None:
                segment_start = segment_end = None
            else:
                segment_start, segment_end = start_index, end_index
    return flattened_points


def fit_serial_trajectory(
    action: np.ndarray,
    current_state: np.ndarray,
    jerk_penalty_weight: float,
    terminal_preserve_points: int = 10,
    jitter_range_deg: tuple[float, ...] = (0.1,) * 6,
    jitter_net_ratio: float = 0.25,
) -> tuple[np.ndarray, dict]:
    """Smooth serial arm targets while preserving coherent tail motion and flattening jitter."""
    source = np.asarray(action, dtype=np.float64)
    start = np.asarray(current_state, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != PIPER_STATE_DIM or len(source) == 0:
        raise ValueError("Expected a nonempty serial action with seven axes")
    if start.shape != (PIPER_STATE_DIM,):
        raise ValueError("Expected seven measured Piper axes")
    if not np.isfinite(source).all() or not np.isfinite(start).all():
        raise ValueError("Serial action and measured state must be finite")
    if (
        type(jerk_penalty_weight) not in (int, float)
        or not np.isfinite(jerk_penalty_weight)
        or jerk_penalty_weight < 0
    ):
        raise ValueError("Trajectory jerk penalty weight must be finite and nonnegative")
    jitter_range = np.asarray(jitter_range_deg, dtype=np.float64)
    if jitter_range.shape != (6,) or not np.isfinite(jitter_range).all() or np.any(jitter_range <= 0):
        raise ValueError("Expected six positive finite per-joint jitter ranges")
    if type(terminal_preserve_points) is not int or terminal_preserve_points < 5:
        raise ValueError("Terminal preservation must cover at least five action points")
    if (
        type(jitter_net_ratio) not in (int, float)
        or not np.isfinite(jitter_net_ratio)
        or not 0 < jitter_net_ratio < 1
    ):
        raise ValueError("Jitter net ratio must be finite and between zero and one")

    model_joints = source[:, :6]
    point_count = len(source)
    fitted_joints = _smooth_interior_jerk(model_joints, start[:6], jerk_penalty_weight)
    preserve_count = _preserve_terminal_trend(model_joints, fitted_joints, terminal_preserve_points)
    jitter_flattened_points = _flatten_local_jitter(
        model_joints, fitted_joints, jitter_range, jitter_net_ratio
    )

    fitted = source.copy()
    fitted[:, :6] = fitted_joints
    adjustment = fitted_joints - model_joints
    joint_steps = np.diff(np.vstack((start[:6], fitted_joints)), axis=0)
    return np.ascontiguousarray(fitted, dtype=np.float32), {
        "source_points": point_count,
        "command_points": point_count,
        "jerk_penalty_weight": float(jerk_penalty_weight),
        "terminal_preserve_points": preserve_count,
        "jitter_flattened_points": jitter_flattened_points,
        "max_joint_adjustment_deg": np.max(np.abs(adjustment), axis=0).tolist(),
        "rms_joint_adjustment_deg": np.sqrt(np.mean(adjustment**2, axis=0)).tolist(),
        "max_joint_step_deg": np.max(np.abs(joint_steps), axis=0).tolist(),
    }


def limit_serial_joint_steps(
    action: np.ndarray,
    current_state: np.ndarray,
    max_joint_step_deg: float,
) -> tuple[np.ndarray, dict]:
    """Clamp consecutive arm-joint target increments while preserving gripper values."""
    source = np.asarray(action, dtype=np.float64)
    start = np.asarray(current_state, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != PIPER_STATE_DIM or len(source) == 0:
        raise ValueError("Expected a nonempty serial action with seven axes")
    if start.shape != (PIPER_STATE_DIM,) or not np.isfinite(source).all() or not np.isfinite(start).all():
        raise ValueError("Expected finite seven-axis action and measured state")
    if not np.isfinite(max_joint_step_deg) or max_joint_step_deg <= 0:
        raise ValueError("Maximum joint target step must be finite and positive")

    limited = source.copy()
    previous = start[:6].copy()
    for point in limited:
        point[:6] = previous + np.clip(point[:6] - previous, -max_joint_step_deg, max_joint_step_deg)
        previous = point[:6].copy()
    original_steps = np.diff(np.vstack((start[:6], source[:, :6])), axis=0)
    limited_steps = np.diff(np.vstack((start[:6], limited[:, :6])), axis=0)
    return np.ascontiguousarray(limited, dtype=np.float32), {
        "max_joint_step_before_limit_deg": np.max(np.abs(original_steps), axis=0).tolist(),
        "max_joint_step_after_limit_deg": np.max(np.abs(limited_steps), axis=0).tolist(),
        "max_joint_step_deg": np.max(np.abs(limited_steps), axis=0).tolist(),
    }
