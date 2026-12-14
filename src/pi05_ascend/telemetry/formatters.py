from __future__ import annotations

from collections.abc import Sequence


def format_ms(value: object) -> str:
    """Format an optional millisecond value cleanly for runtime summaries."""
    return "--" if value is None else f"{float(value):.1f}"


def format_prediction_summary(
    *,
    prediction_id: int,
    mode: str,
    horizon: int,
    camera_to_model_ms: float,
    preprocess_ms: float,
    inference_ms: float,
    publish_ms: float,
) -> str:
    """Render a compact single-line English summary for one completed policy step."""
    return (
        f"Prediction #{prediction_id:04d} | mode={mode} pts={horizon} | "
        f"cam->model={camera_to_model_ms:.1f}ms pre={preprocess_ms:.1f}ms "
        f"npu={inference_ms:.1f}ms e2e={publish_ms:.1f}ms"
    )


def format_chunk_summary(
    *,
    chunk_id: int,
    points_sent: int,
    expected_points: int,
    elapsed_ms: float,
    command_hz: float,
    max_interval_ms: float,
    max_adjustment_deg: float,
    max_joint_step_deg: float,
    jitter_flattened: int,
) -> str:
    """Render a compact single-line English summary for one dispatched robot trajectory."""
    return (
        f"Chunk #{chunk_id:04d} sent | {points_sent}/{expected_points} pts in {elapsed_ms:.1f}ms "
        f"({command_hz:g}Hz, gap={max_interval_ms:.1f}ms) | "
        f"fit_adj={max_adjustment_deg:.2f}deg max_step={max_joint_step_deg:.2f}deg "
        f"jitter_flat={jitter_flattened}"
    )


def format_rtc_update(result: dict) -> str:
    """Render a single-line English status string when RTC splices a new trajectory."""
    return (
        f"RTC queue updated | tick={result['received_tick']} obs={result['observation_tick']} | "
        f"skipped={result['skipped_points']} installed={result['installed_points']} "
        f"overlap={result['overlap_at_switch']} rtt={result['latency_ms']:.1f}ms"
    )


def format_joint_debug(rows: Sequence[tuple[str, Sequence[float]]]) -> str:
    """Format a compact multi-line 7-axis joint table strictly for DEBUG inspection."""
    columns = ("J1", "J2", "J3", "J4", "J5", "J6", "G(mm)")
    header = "  " + f"{'Stage':<12} " + " ".join(f"{col:>8}" for col in columns)
    lines = [header]
    for label, values in rows:
        formatted = " ".join(f"{float(v):8.2f}" for v in values)
        lines.append(f"  {label:<12} {formatted}")
    return "\n".join(lines)
